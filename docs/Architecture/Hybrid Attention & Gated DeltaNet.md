---
title: Hybrid Attention & Gated DeltaNet
date: 2026-12-28
tags:
  - architecture
  - deltanet
  - attention
  - rope
  - qwen35
---

# Hybrid Attention & Gated DeltaNet (`qwen35`)

Ternary-Bonsai-2.5-27B uses Alibaba's Qwen3.5 hybrid backbone: **75% Gated DeltaNet linear attention** (48 layers: `(il + 1) % 4 != 0`) and **25% Full Causal GQA Attention** (16 layers: `blk.3, 7, 11, ..., 63`).

Back to [[Home]] | See also: [[Hadamard & Fused Kernels]], [[MTP Speculative Decoding & HIP Graphs]]

---

## 1. Gated DeltaNet Layers (48 Layers)

Each GDN layer maintains constant-size recurrent state independent of context length:
- **Conv1D state**: `[10240, 3]` FP32 (`122.9 KB`/layer $\rightarrow$ `5.9 MB` across 48 layers)
- **Recurrent matrix state $M$**: `[48, 128, 128]` FP32 (`3.0 MB`/layer $\rightarrow$ `144 MB` across 48 layers), stored transposed so row $j$ is contiguous along K-dim $i$ ($M[j, i] = S[i, j]$).

### Exact Forward Equations
1. **Projections**:
   - `x_rot_f16` + unrotated `x_norm` from `rmsnorm_sign_fwht_5120(x, attn_norm)`.
   - `qkv_z = [attn_qkv (10240), attn_gate (6144)] @ x_rot_f16` (PQ2_0, fused `5120 -> 16384`).
   - `[alpha (48), beta (48)] = [ssm_alpha, ssm_beta] @ x_norm` (F32, **unrotated**, fused `5120 -> 96`).
2. **Fused Conv1D + SiLU + Q/K L2-Norm (`gdn_conv1d_silu_l2norm`)**:
   - 80 blocks × 128 threads (`10240` channels): blocks `0..15` = Q heads, `16..31` = K heads, `32..79` = V heads.
   - Depthwise causal conv (`k = 4`, weights `ssm_conv1d.weight`): shifts `[s0, s1, s2, x]`, applies `silu`.
   - Q and K heads (`head < 32`) are L2-normalized per 128-dim head with $\text{rsqrt}(\max(\sum x^2, \epsilon^2))$, $\epsilon = 10^{-6}$ (matching PrismML's exact Qwen3.5 normalization contract).
3. **Gated DeltaNet State Update (`gated_delta_net_step`)**:
   - 48 workgroups (1 per V-head $h \in [0, 48)$), 128 threads = 4 Wave32s.
   - Tiled K/Q head index: $h_k = h \bmod 16$.
   - Gates: $\beta = \sigma(\text{beta}[h])$, $g = \text{ssm\_a}[h] \cdot \text{softplus}(\alpha[h] + \text{ssm\_dt.bias}[h])$ (note: `ssm_a` is already $-\exp(A_{\log}) < 0$ in the GGUF), $\text{decay} = \exp(g)$.
   - Per-token recurrence on row $j \in [0, 128)$:
     $$M_j \leftarrow \text{decay} \cdot M_j$$
     $$\delta_j = (v_j - M_j \cdot k) \cdot \beta$$
     $$M_j \leftarrow M_j + \delta_j \cdot k$$
     $$o_{h, j} = (M_j \cdot q) / \sqrt{128}$$
   - **Single-pass Wave32 execution**: For `M = 1`, each wave processes 32 rows (`float4` per lane = 128 floats) reading and writing $M$ once. For `M > 1` (prefill or MTP verify), each row $M_j$ stays **resident in 4 VGPRs across all `M` tokens**, cutting global state traffic by $M\times$.
4. **Gated RMSNorm + Output Projection**:
   - `gdn_norm_gate_perm_fwht_6144` applies per-head RMSNorm (`ssm_norm`), multiplies `silu(z)`, permutes tiled$\rightarrow$grouped (`gdn_v_grouped = true`), applies `signs_6144` + `FWHT-1024`, then `ssm_out` adds into residual `state.x`.

---

## 2. Full Attention Layers (16 Layers + MTP `blk.64`)

Every 4th layer uses gated GQA attention (`24` Q heads, `4` KV heads, `head_dim = 256`):
- **Fused QKV (`5120 -> 14336`)**: `[0..12288)` is 24 interleaved `[Q(256), gate(256)]` pairs; `[12288..13312)` is K (`4×256`); `[13312..14336)` is V (`4×256`).
- **Fused Q/K RMSNorm + IMROPE + FP16 KV Write (`full_attn_qknorm_imrope_kvwrite`)**:
  - 28 blocks (`0..23` Q heads, `24..27` K+V heads) × 256 threads.
  - Per-head RMSNorm on Q and K (`attn_q_norm`, `attn_k_norm`).
  - **Interleaved Multi-Modal RoPE (IMROPE)** on the first `n_rot = 64` dimensions (NEOX half-split pairs `(d, d + 32)` for `d ∈ 0..31`; dims `64..255` pass through unchanged):
    - `sections = [11, 11, 10, 0]`: `d % 3 == 0` uses $t$, `d % 3 == 1` uses $h$, `d % 3 == 2` uses $w$.
    - Frequencies: $\theta_d = 10{,}000{,}000^{-d / 32}$.
    - Text tokens use `(p, p, p)`; image tokens use `(p_base, p_base + ty, p_base + tx)`.
  - Writes K and V as FP16 into `[max_ctx, 4, 256]` caches (reading `kv_start_pos` from `kv_pos_dev` for HIP Graph compatibility).
- **Online-Softmax FlashAttention (`full_attn_flash`)**:
  - 24 blocks × 256 threads (8 Wave32s per `(q_head, m)`).
  - Each lane holds 8 dims of Q (`2 × float4`) and 8 dims of output accumulator in registers; 8 waves stride KV positions `t += 8` with `uint4` FP16 K/V loads (`1/sqrt(256) = 0.0625`), then merge their `(m_w, l_w, o_w)` in LDS.
- **Output Gate + Projection**:
  - `attn_gate_sign_fwht_6144` fuses `out * sigmoid(gate)` + `signs_6144` + `FWHT-1024` $\rightarrow$ `attn_output` with fused residual add.

> [!warning] Long-Context Attention Bottleneck
> `full_attn_flash` currently launches `grid = (24, M)` without Split-K or GQA KV-sharing across the 6 Q heads per KV head. See [[Bugs & Known Limitations#Full Attention Decode Lacks Split-K and GQA KV Sharing]].
