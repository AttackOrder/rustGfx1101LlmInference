---
title: PQ2_0 Quantization & Tile Layout
date: 2026-12-28
tags:
  - architecture
  - quantization
  - pq2_0
  - gfx1101
  - kernels
---

# PQ2_0 Quantization & `gfx1101` Tile Layout

`PQ2_0` (GGML type `142`, PrismML-private) stores ternary weights $\{-1, 0, +1\}$ in 2-bit slots with one FP16 scale per 128 weights (`2.125 bpw`). Because GGUF stores `block_pq2_0` sequentially in 34-byte structs, reading it raw on GPU causes misaligned loads and cache-line splits. `bonsai-gfx1101` repacks every matmul weight at load time into a `gfx1101` Wave32 tile-major format.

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
- Empirically in `Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf`, code `11` (`+2`) never occurs (~33.6% `-1`, ~32.8% `0`, ~33.6% `+1`), though our dequantization supports all 4 codes at zero extra cost.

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
uint32_t bits = (p & 0x00030003u) | 0x64006400u;     // v_and_or_b32 (1 op)
__half2 w = __hadd2(u32_to_h2(bits), {-1025.0h, -1025.0h}); // v_pk_add_f16 (1 op)
acc = __builtin_amdgcn_fdot2(w, x_h2, acc, false);   // v_dot2_f32_f16 (1 op, FP32 acc!)
```

> [!tip] Why this beats integer `v_dot4_i32_i8` here
> No dynamic activation quantization (`Q8_1` absmax scan + quantize kernel) is needed, no extra activation quantization error is introduced, and the exact same unpacked `half2` values feed both `v_dot2_f32_f16` (decode GEMV) and `v_wmma_f32_16x16x16_f16_w32` (prefill GEMM).

---

## 4. Wave32 Tile-Major Layout: `[N/16, nb, 2, 16, 4]`

Every matmul `PQ2_0` matrix in `Ternary-Bonsai-2.5-27B` has `N % 16 == 0` and `K % 1024 == 0`. `upload_pq2_fused(..., tile_major=true)` repacks weights into two 16-byte-aligned SoA buffers:

- **`qs`**: `[N/16, K/128, 2, 16, 4]` as `u32` (equivalently `[N/16, nb, 32]` `uint4`s)
  - `tile = row / 16`, `blk = k / 128`, `half = (k % 128) / 64`, `r16 = row % 16`, innermost `4 u32 = 1 uint4` (64 weights).
- **`scales`**: `[N/16, K/128, 16]` as `fp16` (`u16`).

*(Exception: `token_embd.weight` stays row-major `[N, nb, 8]` because embedding lookup only gathers individual rows by token ID.)*

### Why `[N/16, nb, 2, 16, 4]` Unifies All 3 Matrix Kernels

In a `gfx1101` Wave32 (`lane = 0..31`), define `r16 = lane & 15` and `half = lane >> 4`. Then `half * 16 + r16 == lane`, so **every wave loads `qs4[(tile * nb + blk) * 32 + lane]` = 512 contiguous bytes in a single coalesced 128-bit vector load**:

1. **`pq2_0_gemv_m1` (Decode `M = 1`)**:
   - Grid `N / 16`, Block `128` (4 waves split `nb` blocks, then reduce via 1 `__shfl_xor(..., 16)` + 256 B LDS).
   - Lanes `0..15` share the exact same 64 activations (L1 broadcast $\rightarrow$ 16× activation reuse); dual accumulators break 4-cycle `v_dot2` RAW hazards.
   - Measured: **545–589 GB/s** on cold `lm_head` (337 MB) and **762–865 GB/s** on Infinity-Cache-hot layers.
2. **`pq2_0_gemv_m2..m5` (MTP Verify `M = 2..5`)**:
   - Same 512-byte coalesced weight load, unpacked once per word into 8 scalar `__half2` registers (`w0..w7`), dotted across `M` tokens with interleaved accumulators `acc[0..M-1]` (eliminating 4-cycle RAW stalls).
   - Measured (`M = 4`): **468 GB/s / 14.1 TFLOPS** on `lm_head` (`721.5 µs` vs `619.6 µs` for `M = 1` — verifying 4 tokens takes only `1.16×` the time of 1 token).
3. **`pq2_0_gemm_wmma` (Prefill `M > 16`) & `pq2_0_gemm_wmma_m16` (`M = 6..16`)**:
   - **Zero LDS needed for weights**: each wave loads 1 `uint4` (half 0 on lanes `0..15`, half 1 on lanes `16..31`) and exchanges the other half via 4 single-cycle `__shfl_xor(..., 16)` shuffles.
   - Unpacks directly into `f16x16_t` register fragments (zero scratch spill) and feeds `v_wmma_f32_16x16x16_f16_w32` (`~18.7 TFLOPS`).
