---
title: PQ2_0 Quantization & Tile Layout
date: 2026-12-29
tags:
  - architecture
  - quantization
  - pq2_0
  - gfx1101
  - kernels
---

# PQ2_0 Quantization & `gfx1101` Tile Layout

`PQ2_0` (GGML type `142`, PrismML-private) stores ternary weights $\{-1, 0, +1\}$ in 2-bit slots with one FP16 scale per 128 weights (`2.125 bpw`). Because GGUF stores `block_pq2_0` sequentially in 34-byte structs, reading it raw on GPU causes misaligned loads and cache-line splits. `bonsai-gfx1101` repacks every matmul weight at load time into a `gfx1101` Wave32 tile-major format that serves all 4 matmul regimes (`M = 1`, `M = 2..5`, `M = 6..16`, and `M > 16`) with **0 scratch spills**.

Back to [[Home]] | See also: [[Hadamard & Fused Kernels]], [[Design Decisions]], [[Benchmarks & Profiling History]]

---

## 1. On-Disk GGUF Layout (`block_pq2_0`)

```c
#define QK_PQ2_0 128
typedef struct {
    ggml_half d;               // 2 bytes: FP16 group scale
    uint8_t   qs[32];          // 32 bytes: 4 weights/byte, 2 bits each
} block_pq2_0;                 // 34 bytes total (NOT 4-byte aligned!)
```

- Weight `j` (`0..127`) is decoded as `q = (qs[j/4] >> ((j%4)*2)) & 3`, yielding $w_j = (q - 1) \cdot d$.
- Code mapping: `00 -> -1`, `01 -> 0`, `10 -> +1`, `11 -> +2`.
- Empirically in `Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf`, code `11` (`+2`) never occurs (~33.6% `-1`, ~32.8% `0`, ~33.6% `+1`), though dequantization supports all 4 codes at zero extra cost.

---

## 2. Pair-Packing & Branchless 2-Bit Unshuffle

Inside every `uint32_t` word (16 sequential 2-bit codes `q0..q15`), `src/repack.rs` applies a 4-stage branchless unshuffle (`pack_pq2_word`):

- **Low 16 bits (`0..15`)**: even codes `[q0, q2, q4, q6, q8, q10, q12, q14]`
- **High 16 bits (`16..31`)**: odd codes `[q1, q3, q5, q7, q9, q11, q13, q15]`

This positions every `(even, odd)` pair at bit offsets `0..1` and `16..17` after shifting right by `2 * k`, directly matching `half2` lane geometry for the FP16 bit-trick below.

---

## 3. The `0x64006400` FP16 Bit-Trick + `v_dot2_f32_f16`

In IEEE-754 binary16, exponent `25` (`0x6400`) represents $2^{25-15} = 1024.0$, where the 10-bit mantissa has ULP = **1.0**:

| Hex (`fp16`) | Value | After adding `-1025.0h` |
|---|---|---|
| `0x6400` | `1024.0` | **`-1.0`** |
| `0x6401` | `1025.0` | **`0.0`** |
| `0x6402` | `1026.0` | **`+1.0`** |
| `0x6403` | `1027.0` | **`+2.0`** |

Unpacking **2 weights** into an exact `half2` and dot-accumulating into FP32 takes just 3 `gfx1101` VALU instructions:

```cpp
uint32_t bits = (p & 0x00030003u) | 0x64006400u;            // v_and_or_b32 (1 op)
__half2 w = __hadd2(u32_to_h2(bits), {-1025.0h, -1025.0h}); // v_pk_add_f16 (1 op)
acc = __builtin_amdgcn_fdot2(w, x_h2, acc, false);          // v_dot2_f32_f16 (FP32 acc!)
```

> [!tip] Why this beats integer `v_dot4_i32_i8` here
> No dynamic activation quantization (`Q8_1` absmax scan + quantize kernel) is needed, no extra activation quantization error is introduced, and the exact same unpacked `half2` values feed `v_dot2_f32_f16` / `v_dual_dot2acc_f32_f16` (decode GEMV) and `v_wmma_f32_16x16x16_f16_w32` (prefill GEMM).

---

## 4. Wave32 Tile-Major Layout: `[N/16, nb, 2, 16, 4]`

Every matmul `PQ2_0` matrix in `Ternary-Bonsai-2.5-27B` has `N % 16 == 0` and `K % 1024 == 0`. `upload_pq2_fused(..., tile_major=true)` repacks weights into two 16-byte-aligned SoA buffers:

- **`qs`**: `[N/16, K/128, 2, 16, 4]` as `u32` (equivalently `[N/16, nb, 32]` `uint4`s)
  - `tile = row / 16`, `blk = k / 128`, `half = (k % 128) / 64`, `r16 = row % 16`, innermost `4 u32 = 1 uint4` (64 weights).
- **`scales`**: `[N/16, K/128, 16]` as `fp16` (`u16`).

*(Exception: `token_embd.weight` stays row-major `[N, nb, 8]` because embedding lookup only gathers individual rows by token ID.)*

### How One Layout Unifies All 5 Matrix Kernel Paths

1. **`pq2_0_gemv_m1` (Decode `M = 1`, `VGPR=98`, `SCRATCH=0`)**:
   - Grid `N / 16`, Block `128` (4 waves split `nb` blocks, 2-block software prefetch, dual accumulators `a0, a1` breaking 4-cycle `v_dot2` RAW hazards, `__shfl_xor(16)` + 256 B LDS reduce).
   - `lane = half * 16 + r16` issues a single **512-byte coalesced `uint4` load** per wave.
   - Measured: **545–590.9 GB/s** on cold `lm_head` (337.7 MB) and **840–1000 GB/s** on Infinity-Cache-hot shapes.
2. **`pq2_0_gemv_m2..m5` (MTP/Lookup Verify `M = 2..5`, `VGPR=22–25`, `SCRATCH=0`)**:
   - **Wave-Uniform SMEM-`x` 2-Tile GEMV**: Grid `N / 32`, Block `256` (8 waves). Lanes `0..15` compute `tile0`, lanes `16..31` compute `tile1` on the **exact same `(blk, half_id)`** forced wave-uniform via `__builtin_amdgcn_readfirstlane`.
   - LLVM lowers ALL `x[0..M-1]` loads into scalar K-cache `s_load` instructions into SGPRs (**0 VMEM loads and 0 VGPRs spent on `x`**!), guarded by one `s_dcache_inv` at kernel entry so the scalar cache sees fresh VMEM-written activations. Splitting each word into `xlo` (`w0..w3`) and `xhi` (`w4..w7`) keeps SGPRs $\le 106$ and VGPRs at `22–25` (max 16 waves/SIMD occupancy) while enabling dual-issue `v_dual_dot2acc_f32_f16`.
   - Measured (`M = 4`): **`554.8–557.9 GB/s` / `16.8 TFLOPS`** on cold `lm_head` (`605.4 µs` — actually slightly *faster* than `M = 1`!) and **`605–609 GB/s`** on `ffn_gate_up`.
3. **`pq2_0_gemv_sk3_m4` / `m5` + `pq2_0_gemv_sk3_reduce` (Deterministic Split-K=3 `ffn_down` at `M = 4..5`, `SCRATCH=0`)**:
   - For `ffn_down (17408 -> 5120)`, `N / 32 = 160` blocks across 60 CUs leaves a 33% CU tail (40 CUs run 3 blocks, 20 CUs run 2).
   - `launch_pq2_ffn_down` splits K into 3 deterministic slices: `grid = (160, 3) = 480` blocks = **exact `8 × 60` CUs** at 4 waves/block (`32` waves/CU = 100% occupancy, 0% CU tail), reusing unused `state.logits` as the `307 KB` partial buffer (**0 extra VRAM**), followed by deterministic `pq2_0_gemv_sk3_reduce`.
   - Cuts `ffn_down` across 64 layers from `3.23 -> 2.93 ms` (`468.9 -> 517.0 GB/s`, **`-0.30 ms/verify`** at `M=4`, `-0.27 ms/verify` at `M=5`).
4. **`pq2_0_gemm_wmma_m16` (Small-Batch `M = 6..16`, `VGPR=76`, `SCRATCH=0`)**:
   - Grid `ceil(N / 64)`, Block `128` (4 waves × 16 columns, `s_a[16][128]` LDS).
5. **`pq2_0_gemm_wmma` (Prefill `M > 16`, `VGPR=124`, `SCRATCH=0`)**:
   - **`64 × 128` 8-wave (`4 × 2`? `2 × 4` -> 4 M-tiles × 2 N-tiles per wave) FP16 WMMA**: Grid `(ceil(N/128), ceil(M/64))`, Block `256`, `s_a[64][136]` (`17.4 KB` LDS, `+8` padding for minimal bank conflicts).
   - **Zero LDS for weights**: each wave loads 1 `uint4` (half 0 on lanes `0..15`, half 1 on lanes `16..31`), exchanges via 4 `__shfl_xor(16)` shuffles, unpacks directly into `f16x16_t` via value-returning `unpack_pq2_f16x16` (zero scratch spills), and reuses each unpacked weight across **4 M-tiles** (`M = 480` prefill chunks).
   - Measured (`M = 480`): **`46.7–51.2 TFLOPS`** across `ffn_gate_up`, `ffn_down`, `gdn_qkv_z`, `attn_qkv`, and `out_proj` (**2.7× faster** than the earlier `64×64` `18.7 TFLOPS` kernel!).
