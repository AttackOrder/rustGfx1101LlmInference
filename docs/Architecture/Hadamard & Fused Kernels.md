---
title: Hadamard & Fused Kernels
date: 2026-12-28
tags:
  - architecture
  - hadamard
  - fwht
  - kernel-fusion
  - gfx1101
---

# Blockwise Hadamard Rotation & Kernel Fusion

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

## 3. Fused Kernel Catalog

| Kernel | Fused Operations | Output | Used In |
|---|---|---|---|
| `embed_pq2_0_inv_hadamard` | PQ2_0 row dequant + `FWHT-1024` + `signs_5120` | FP32 `[M, 5120]` | Trunk & MTP embedding |
| `rmsnorm_sign_fwht_5120` | Full 5120-d RMSNorm + optional unrotated FP32 save + `signs_5120` + 5× `FWHT-1024` | FP16 `[M, 5120]` (+ optional FP32) | Every layer's `attn_norm`, `post_attention_norm`, `output_norm`, MTP `shared_head_norm` |
| `swiglu_sign_fwht_f16` | `silu(gate) * up` + `signs_17408` + 17× `FWHT-1024` | FP16 `[M, 17408]` | All 64 trunk FFNs before `ffn_down` |
| `gdn_norm_gate_perm_fwht_6144` | Per-head RMSNorm + `silu(z)` + tiled$\rightarrow$grouped permute + `signs_6144` + 6× `FWHT-1024` | FP16 `[M, 6144]` | All 48 GDN layers before `ssm_out` |
| `attn_gate_sign_fwht_6144` | `attn_out * sigmoid(gate)` + `signs_6144` + 6× `FWHT-1024` | FP16 `[M, 6144]` | All 16 Full Attn layers before `attn_output` |
| `pq2_0_gemv_*` / `pq2_0_gemm_wmma` | Matmul + optional `residual` add epilogue | FP32 `[M, N]` | Eliminates 128 standalone residual-add launches per token |
| Weight concatenation at load | `Q+K+V` (14336), `QKV+Gate` (16384), `Gate+Up` (34816), `Alpha+Beta` (96) | Single fused matrix | Cuts projection kernel count in half |
