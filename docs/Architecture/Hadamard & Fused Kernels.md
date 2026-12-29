---
title: Hadamard & Fused Kernels
date: 2026-12-29
tags:
  - architecture
  - hadamard
  - fwht
  - kernel-fusion
  - gfx1101
---

# Blockwise Hadamard Rotation & Fused Kernel Suite

Ternary-Bonsai-2.5 folds a normalized Sylvester Walsh-Hadamard transform $H_{1024}$ and explicit $\pm 1$ sign flips $D$ into all 401 `PQ2_0` matmul weights ($W_f = W D H$), and stores `token_embd.weight` in the rotated basis. Since $H^2 = I$ and $D^2 = I$:

- **Forward linear layer**: $W x = W_f \cdot \big(H (D x)\big)$ — multiply by signs $D$, then apply $H_{1024}$.
- **Inverse embedding lookup**: $h = D \cdot (H z)$ — apply $H_{1024}$ first, then multiply by signs $D$.

Back to [[Home]] | See also: [[PQ2_0 Quantization & Tile Layout]], [[Hybrid Attention & Gated DeltaNet]]

---

## 1. $O(N \log N)$ In-Register / Wave32 FWHT-1024

Whereas `llama.cpp` materializes a dense `1024 × 1024` FP32 matrix (4 MB) and runs a generic GEMM (`2M` FLOPs per 1024 elements), `bonsai-gfx1101` implements `fwht_1024_block` directly in registers + Wave32 shuffles + 4 KB LDS (`blockDim.x = 256`, 4 elements/thread):

| Stages | Strides | Execution Mechanism | Syncs |
|---|---|---|---|
| Stages `0–1` | `1, 2` | In-register butterflies on `(v0, v1, v2, v3)` | 0 |
| Stages `2–6` | `4, 8, 16, 32, 64` | Wave32 `__shfl_xor(v, s, 32)` across 32 lanes | 0 |
| Store | — | Write `1024` floats into `smem[1024]` | 1 `__syncthreads()` |
| Stages `7–9` | `128, 256, 512` | `128` threads run 8-point WHT in registers + scale by $1/\sqrt{1024} = 0.03125$ | 1 `__syncthreads()` |

Total arithmetic: $10 \times 1024 = 10{,}240$ adds/subs (~200× fewer FLOPs than dense GEMM) with **zero global memory round-trips** because it is fused directly into the producer kernel.

---

## 2. Critical PrismML Contract: `gdn_v_grouped = true`

> [!important] Value-Head Permutation Before `ssm_out`
> In the 48 Gated DeltaNet layers, the recurrent state produces 48 value heads in **tiled** order (`h_tiled = rep * 16 + nk`, where `nk ∈ 0..15`, `rep ∈ 0..2`). However, `Ternary-Bonsai-2.5` folded its Hadamard rotation into `blk.*.ssm_out.weight` in **grouped** order (`h_grouped = nk * 3 + rep`).
>
> Failing to permute `[128, 16, 3] -> [128, 3, 16]` before applying `signs_6144` and `FWHT-1024` silently corrupts all 48 DeltaNet layers!

In `gdn_norm_gate_perm_fwht_6144`, this permutation costs **zero extra memory traffic**: each Wave32 owns one grouped output head `h_grouped = blk * 8 + wave`, computes `h_tiled = (h_grouped % 3) * 16 + (h_grouped / 3)`, reads `gdn_out[h_tiled]` and `z[h_tiled]` directly, applies per-head RMSNorm + `silu(z)` + `signs_6144[h_grouped]`, and runs `fwht_1024_block` across the 8 waves in the workgroup.

---

## 3. Fused & Specialized Kernel Catalog (43 Kernels, 0 Spills)

| Family | Kernels | Fused Operations & Specialization |
|---|---|---|
| **PQ2_0 Matmul** (10) | `pq2_0_gemv_m1`, `m2..m5`, `sk3_m4/m5`, `sk3_reduce`, `wmma_m16`, `wmma` | 2-bit bit-trick unpack + matmul + optional fused residual add; SMEM-`x` `s_load` for `M=2..5`; Split-K=3 for `ffn_down`; `64×128` 49 TFLOPS WMMA for prefill |
| **Q4_0 / F16 Matmul** (2) | `q4_0_gemv_batch`, `f16_gemv_batch` | `blk.64` MTP Q4_0 projections (FP16 bit-trick unpack + residual epilogue) and FP16 `alpha+beta` helper |
| **Hadamard & Norm Fusion** (8) | `embed_pq2_0_inv_hadamard`, `rmsnorm_sign_fwht_5120`, `rmsnorm_f32`, `swiglu_sign_fwht_f16`, `sign_fwht_f16`, `swiglu_f32`, `attn_gate_sign_fwht_6144`, `attn_gate_f32` | 5-block parallel `rmsnorm_sign_fwht_5120` (`grid = (5, M)`, outputs FP16 rotated + optional FP32 unrotated); fused SwiGLU+FWHT and AttnGate+FWHT eliminate standalone rotation dispatches |
| **Gated DeltaNet** (7) | `gdn_conv1d_and_alpha_beta`, `_prefill`, `gated_delta_net_step_f32`, `_prefill_f32`, `gated_delta_net_step`, `_prefill`, `gdn_norm_gate_perm_fwht_6144` | 176-block fused Conv1D + SiLU + Q/K L2-norm + FP16 `ssm_alpha_beta` (80 Conv1D + 96 AlphaBeta blocks in 1 launch, saving 48 barriers/step); register-resident FP32 & factorized FP16 ($S = c \cdot U$) recurrent updates with double-buffered verify; tiled$\rightarrow$grouped norm+gate+FWHT |
| **Full Attention Q8_0** (9) | `full_attn_qknorm_imrope_kvwrite`, `full_attn_kvwrite_only`, `full_attn_qnorm_imrope_only`, `full_attn_flash`, `full_attn_gqa_splitk`, `_reduce`, `_wmma_g1`, `_wmma_g2`, `full_attn_flash_prefill_q8` | Per-32 Q8_0 head-major KV write + IMROPE; split MTP `kvwrite_only` / `qnorm_imrope_only`; `sudot4`+DPP scalar Split-K (`408.7 GB/s`); 3-barrier pipelined WMMA Split-K (`335–373 GB/s`); 6-wave `BK=16` FA2 prefill (`13 TFLOPS`) |
| **MTP & Logit Heads** (3) | `concat_2_5120`, `argmax_vocab_f32`, `topk32_vocab_f32` | MTP `[enorm \|\| hnorm]` concat; single-pass GPU argmax; exact sorted GPU top-32 over 248,320 logits (`256 B/row` pinned DMA, captured directly inside non-greedy HIP Graphs) |
| **Vision (mmproj-BF16)** (4) | `bf16_gemm_wmma`, `vit_layernorm_f32`, `vit_rope_2d_qkv`, `vit_attention_f32` | 64×64 BF16 WMMA with fused GELU/residual epilogue, ViT LayerNorm, 2D RoPE, bidirectional ViT attention |
| **Load-Time Matrix Fusion** | `src/repack.rs` | Fuses `Q+K+V` (14336), `QKV+Gate` (16384), `Gate+Up` (34816), and FP16 `Alpha+Beta` (96) at load time |
