---
title: Hybrid Attention & Gated DeltaNet
date: 2026-12-29
tags:
  - architecture
  - deltanet
  - attention
  - rope
  - qwen35
  - kv-cache
---

# Hybrid Attention & Gated DeltaNet (`qwen35`)

Ternary-Bonsai-2.5-27B uses Alibaba's Qwen3.5 hybrid backbone: **75% Gated DeltaNet linear attention** (48 layers: `(il + 1) % 4 != 0`) and **25% Full Causal GQA Attention** (16 layers: `blk.3, 7, 11, ..., 63`).

Back to [[Home]] | See also: [[Hadamard & Fused Kernels]], [[MTP Speculative Decoding & HIP Graphs]]

---

## 1. Gated DeltaNet Layers (48 Layers)

Each GDN layer maintains constant-size recurrent state independent of context length:
- **Conv1D state**: `[10240, 3]` FP32 (`122.9 KB`/layer $\rightarrow$ `5.9 MB` across 48 layers)
- **Recurrent matrix state $M$**: `[48, 128, 128]` stored transposed ($M[j, i] = S[i, j]$ so row $j$ is contiguous along K-dim $i$):
  - **Default `--fp32-ssm` (Lossless FP32)**: `3.15 MB`/layer $\rightarrow$ `151.0 MB` across 48 layers (`gated_delta_net_step_f32` / `gated_delta_net_prefill_f32`, `VGPR=38/69`, `SCRATCH=0`).
  - **Opt-in `--fp16-ssm` / `--fp16-ssdm` (Factorized FP16 $S = c \cdot U$)**: Per-row FP32 absmax scale $c_j$ (`[48, 128]` FP32) × normalized FP16 unit matrix $U_j$ (`[48, 128, 128]` FP16, `75.5 MB` across 48 layers) preventing underflow/overflow across long horizons while cutting state bandwidth 2× (`gated_delta_net_step` / `gated_delta_net_prefill`).

### Exact Forward Equations & Kernel Fusions
1. **Projections**:
   - `rmsnorm_sign_fwht_5120(x, attn_norm)` (`grid = (5, M)`) outputs both `x_rot_f16` (for PQ2_0) and unrotated `x_norm` (for `alpha+beta`).
   - `qkv_z = [attn_qkv (10240), attn_gate (6144)] @ x_rot_f16` (PQ2_0, fused `5120 -> 16384`).
2. **Fused Conv1D + SiLU + Q/K L2-Norm + FP16 `ssm_alpha_beta` (`gdn_conv1d_and_alpha_beta` / `_prefill`)**:
   - **176 blocks in 1 launch** (eliminates 48 separate `alpha_beta` dispatches + barriers per step):
     - Blocks `0..79` (80 × 128 threads = `10240` channels): causal depthwise Conv1D (`k = 4`), SiLU, and per-128-dim L2-norm on Q (`0..15`) and K (`16..31`) with $\text{rsqrt}(\max(\sum x^2, \epsilon^2))$, $\epsilon = 10^{-6}$. During speculative verify, writes per-step Conv1D snapshots into `gdn_snap_conv[0..M-1]`.
     - Blocks `80..175` (96 blocks): computes fused FP16 `[alpha (48), beta (48)] = [ssm_alpha, ssm_beta] @ x_norm` (unrotated; halved weight bandwidth `94 -> 47 MB` across 48 layers). In prefill (`M > 5`), `_prefill` uses a 4-wave × 8-token register-tiled GEMM (`138 -> 14.5 ms`, **9.5× faster**!).
3. **Gated DeltaNet State Update (`gated_delta_net_step_f32` / `_prefill_f32` or FP16 variants)**:
   - Decode/verify (`M <= 5`): **192 workgroups `(48, 4, 1)` × 128 threads** (4 blocks/V-head, 32 rows/block, LDS-preloaded `q, k, v, decay, beta`). Each row stays resident in 4 VGPRs across all `M` tokens.
   - Prefill (`M > 5`): **384 workgroups `(48, 8, 1)` × 128 threads** processing 8-token LDS tiles × 4 rows/wave in registers (`414 -> 41.8 ms`, **10× faster**!).
   - Tiled K/Q head index: $h_k = h \bmod 16$; gates: $\beta = \sigma(\text{beta}[h])$, $\text{decay} = \exp\big(\text{ssm\_a}[h] \cdot \text{softplus}(\alpha[h] + \text{ssm\_dt.bias}[h])\big)$.
   - Per-token recurrence on row $j \in [0, 128)$:
     $$M_j \leftarrow \text{decay} \cdot M_j, \quad \delta_j = (v_j - M_j \cdot k) \cdot \beta, \quad M_j \leftarrow M_j + \delta_j \cdot k, \quad o_{h, j} = (M_j \cdot q) / \sqrt{128}$$
   - **Zero-Snapshot Double-Buffered Verify (`S_before` / `S_after`)**: Speculative verify reads `active_ssm_ptr` (`S_before`) and writes final post-batch state to `alt_ssm_ptr` (`S_after`) with **zero intermediate SSM snapshots** (freeing `~590 MB` VRAM vs 5× snapshots!). Also saves `(gdn_verify_qkv, gdn_verify_ab)` (`9.9 MB` across 48 layers). On full accept (`n_commit == k_draft`), `finish_verify_gdn` executes an $O(1)$ pointer flip (`gdn_parity ^= 1`); on partial accept, it launches graphed `graph_gdn_replay[parity][n_commit]` to restore Conv1D + replay `1 + n_commit` steps in-place on untouched `S_before`.
4. **Gated RMSNorm + Output Projection**:
   - `gdn_norm_gate_perm_fwht_6144` applies per-head RMSNorm (`ssm_norm`), multiplies `silu(z)`, permutes tiled$\rightarrow$grouped (`gdn_v_grouped = true`), applies `signs_6144` + `FWHT-1024`, then `ssm_out` adds into residual `state.x`.

---

## 2. Full Attention Layers (16 Trunk Layers + MTP `blk.64`)

Every 4th layer uses gated GQA attention (`24` Q heads, `4` KV heads = 6:1 GQA, `head_dim = 256`):

### Head-Major Padded SoA Q8_0 KV Cache
Instead of FP16 (`~70 MB`/1K tok) or interleaved 34-byte Q8_0 structs, every full-attention layer stores K and V in **16-byte-aligned head-major Structure-of-Arrays (SoA) Q8_0** buffers (`kv_stride = max_ctx + 17` padded):
- `k_caches` / `v_caches`: `[4, kv_stride, 256]` `int8_t` (`256 B` contiguous per head per token $\rightarrow$ 1 coalesced `uint2` / `uint4` fetch per lane!)
- `k_scales` / `v_scales`: `[4, kv_stride, 8]` `fp16` (1 scale per 32-element block, 8 scales per 256-dim head)
- **Total VRAM**: `17 layers × 2 (K+V) × 4 heads × 272 B = 36,992 B/tok` (`3.64 GB` at default `ctx=98304`, `4.85 GB` at full `ctx=131072` — fits 128K cleanly inside 16 GB VRAM!).

### Exact Forward Pipeline & 4 Attention Regimes
1. **Fused QKV (`5120 -> 14336`)** + **Fused Q/K RMSNorm + IMROPE + SoA Q8_0 KV Write (`full_attn_qknorm_imrope_kvwrite`)**:
   - 28 blocks × 256 threads. Applies per-head RMSNorm, **IMROPE** on dims `0..63` (`sections = [11, 11, 10, 0]`, `freq_base = 1e7`, NEOX pairs `(d, d+32)`), quantizes K & V per-32 elements to `int8_t` + `fp16` scales, writes to head-major SoA caches at `kv_pos_dev[0]`, and optionally outputs pre-scaled FP16 Q for prefill.
2. **Adaptive 60-CU-Aligned Attention Dispatch** (`splitk_tier_and_splits` in `src/model.rs`):
   - **Short context (`kv_pos < 256`, `M <= 5`)**: `full_attn_flash` (single-kernel 8-wave online softmax, zero reduce launch).
   - **Single-token decode (`M = 1`, `kv_pos >= 256`)**: `full_attn_gqa_splitk` + `full_attn_gqa_splitk_reduce` with `15 / 30 / 60` splits (`60 / 120 / 240` blocks = exact multiples of RX 7800 XT's 60 CUs).
     - Quantizes Q once in VGPRs to per-32 int8 via DPP quad-perm (`0x0B1`, `0x04E`), double-buffers 12-token KV tiles with VGPR `uint4` prefetch, evaluates $Q K^T$ via `2× __builtin_amdgcn_sudot4`, reduces quads with DPP + `ds_swizzle(0x101F, 0x201F)` + `__shfl_xor(16)`, uses `readfirstlane(score)` scalar softmax branch, and accumulates 2-token `v_dot2_f32_f16` V-unpack (`VGPR=59`, `SCRATCH=0`, **`408.7 GB/s` / `5.58 ms`** cold at 65K!).
   - **Speculative verify (`M = 2..5`, `kv_pos >= 256`)**: `full_attn_gqa_splitk_wmma_g1` (`M = 2`, 128 thr) and **3-barrier software-pipelined `full_attn_gqa_splitk_wmma_g2`** (`M = 3..5`, 256 thr, `VGPR=163`, `LDS=28.4 KB`, `SCRATCH=0`, **capped at `splits = 30`** = `120` blocks = exact 2 blocks/CU max occupancy):
     - Shares each KV head across all `6 × M` queries (`18–30` queries/KV head) using D-split FP16 WMMA (4 waves × 64 D-dims).
     - Each thread issues a single coalesced `global_load_b128` (`uint4`) for K and V, pipelined across 3 barriers (`K_next` unpacked during `P*V`, `V` unpacked during Softmax), writing `s_vt[16][324]` (`16 × 20 + 4` halfs) via paired `__shfl_xor(16)` + `ds_store_b32` (eliminating 16-way bank conflicts) and branchless batched `s_alpha` rescaling.
     - True 16-layer cold speed: **`1.92 ms` (`334.8 GB/s`)** at 18K, **`3.17 ms` (`360.4 GB/s`)** at 32K, and **`6.27 ms` (`363.8 GB/s`)** at 65K (`M=4/5`).
   - **Prefill (`M > 5`, chunks of `M = 480`)**: `full_attn_flash_prefill_q8` (6-wave `BK=16` Full-D GQA 6:1 FP16 WMMA FlashAttention-2, `VGPR=192`, `LDS=21.2 KB`, `SCRATCH=0`, `v_perm_b32` Q8_0$\rightarrow$FP16 bit-trick, **`12.8–13.6 TFLOPS`**).
3. **Output Gate + Projection**:
   - `attn_gate_sign_fwht_6144` fuses `out * sigmoid(gate)` + `signs_6144` + `FWHT-1024` $\rightarrow$ `attn_output` with fused residual add.
