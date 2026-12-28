---
title: Design Decisions
date: 2026-12-28
tags:
  - engineering
  - design-decisions
  - gfx1101
  - rust
---

# Design Decisions

Every major architectural choice in `bonsai-gfx1101` optimizes for **maximum inference throughput on `gfx1101` (RDNA3)** with minimal toolchain friction on Windows, intentionally discarding generality across other GGUF models or GPUs.

Back to [[Home]] | See also: [[Tradeoffs]], [[Benchmarks & Profiling History]], [[Bugs & Known Limitations]]

---

## 1. Pure Rust Host + AOT `clang++` HSACO + Dynamic `amdhip64_7.dll` FFI

- **Decision**: Compile `kernels/bonsai_gfx1101.hip` ahead-of-time in `build.rs` using `clang++.exe -x hip --cuda-device-only --offload-arch=gfx1101` into an embedded `.hsaco` binary, and load `amdhip64_7.dll` dynamically at runtime via `libloading` in `src/hip.rs`.
- **Why**:
  - Avoids MSVC/hipcc C++ host-linker incompatibilities on Windows and eliminates `bindgen` / CMake / C++ host glue.
  - Zero runtime JIT compilation latency (`hiprtc`) at startup.
  - Full access to native `gfx1101` LLVM intrinsics (`__builtin_amdgcn_fdot2`, `__builtin_amdgcn_wmma_f32_16x16x16_{f16,bf16}_w32`, `__shfl_xor`).
- **Alternatives rejected**:
  - *Vulkan / `wgpu` / SPIR-V*: Higher dispatch overhead, weaker Wave32 WMMA/intrinsic control, harder HIP-Graph-equivalent batching on Windows.
  - *`hipBLAS` / `rocBLAS`*: Cannot compute fused on-the-fly `PQ2_0` dequantization (would require dequantizing 7 GB weights into 54 GB FP16, which cannot fit in 16 GB VRAM).

---

## 2. Load-Time Repacking into Wave32 Tile-Major `[N/16, nb, 2, 16, 4]` SoA

- **Decision**: Split 34-byte `block_pq2_0` structs on CPU (parallelized via `rayon`, ~2.3 s) into 16-byte-aligned SoA buffers (`qs` as `u32` pair-packed `[N/16, nb, 2, 16, 4]`, `scales` as `fp16` `[N/16, nb, 16]`), while also fusing sibling projections (`Q+K+V`, `QKV+Gate`, `Gate+Up`, `Alpha+Beta`).
- **Why**:
  - Eliminates misaligned 34-byte strides completely.
  - Aligns `qs` directly to `gfx1101` Wave32 geometry: `lane = half * 16 + r16` issues a single **512-byte contiguous `uint4` load** covering 16 rows × 128 weights.
  - Allows the **exact same VRAM weight layout** to serve `M=1` GEMV (`545–589 GB/s`), `M=2..5` MTP verify (`468 GB/s`), and `M>5` WMMA prefill (`~18.7 TFLOPS`) with zero LDS staging for weights.
- **Evidence**: Switching from row-major to tile-major increased `M=1` cold `lm_head` bandwidth from `439 GB/s` $\rightarrow$ `588.7 GB/s` and end-to-end single-token decode from `53.8` $\rightarrow$ `60.1 tok/s`. See [[Benchmarks & Profiling History]].

---

## 3. IEEE-754 `0x64006400` FP16 Unpack + `v_dot2_f32_f16` (Instead of INT8 `v_dot4`)

- **Decision**: Keep Hadamard-rotated activations in FP16 (`__half2`) and unpack 2-bit ternary codes directly into exact `half2` values `{-1, 0, +1, +2}` via `(p & 0x00030003u) | 0x64006400u` + `v_pk_add_f16(-1025.0h)`, feeding `v_dot2_f32_f16` (FP32 accumulation).
- **Why**:
  - Hadamard rotation smooths activation outliers across 1024 channels, so FP16 dynamic range is ample with `< 1e-3` max element error.
  - Eliminates dynamic `Q8_1` activation quantization kernels and integer absmax reductions.
  - Shares the exact same `x_rot_f16` representation between `v_dot2_f32_f16` decode GEMV and FP16 WMMA prefill.

---

## 4. Direct L1 Cache + Interleaved Accumulators Over LDS `x`-Staging in GEMV

- **Decision**: In `pq2_0_gemv_m1..m5`, read activations `x` directly from L1 cache via `uint4` loads (no LDS copy of `x`), and interleave `fdot2` instructions across `M` tokens (or dual accumulators `a0, a1` for `M = 1`).
- **Why**:
  - Empirical profiling on RX 7800 XT showed that staging `x` in LDS + `__builtin_amdgcn_wave_barrier()` *regressed* `M=1` decode from `59.25` $\rightarrow$ `55.52 tok/s` and `M=4` bandwidth from `203` $\rightarrow$ `174 GB/s`, because RDNA3's L1 cache already broadcasts uniform lane addresses cleanly without barrier stalls.
  - Conversely, `clang++ -S` ISA analysis revealed that back-to-back `fdot2`s targeting the same `acc[m]` hit 4-cycle RAW dependency stalls; interleaving across `m = 0..M-1` with `uint4` loads jumped `M = 4` `lm_head` from `1663 µs` (`203 GB/s`) $\rightarrow$ `721.5 µs` (`468 GB/s` — **2.3× faster**!).

---

## 5. `1×2` 8-Wave WMMA (`wave_m ∈ 0..3, wave_n ∈ 0..1`) & Zero-Address-Of Fragments

- **Decision**: Construct `f16x16_t` and `bf16x16_t` WMMA fragments strictly via value-returning register helpers (`load_f16x16`, `unpack_pq2_f16x16` using `__builtin_bit_cast`), never taking `&a_frag` / `&b_frag`. Use 8 waves (`256` threads) per 64×64 tile with `1×2` (`wave_m ∈ 0..3`, `wave_n ∈ 0..1`).
- **Why**:
  - Taking `&a_frag` / `&b_frag` caused AMDGCN LLVM to spill fragments to private scratch memory (VRAM), tanking WMMA throughput. Eliminating address-of reduced `private_segment_fixed_size` to **`0` bytes** across all kernels.
  - 4-wave `2×2` WMMA used `149 VGPRs` (1 wave/SIMD occupancy); 8-wave `1×2` cut VGPR pressure roughly in half and increased `ffn_gate_up` prefill from `13.3` $\rightarrow$ `18.7 TFLOPS`.
  - Testing `2×1` (`wave_m ∈ 0..1, wave_n ∈ 0..3`) regressed prefill (`18.7` $\rightarrow$ `7.8 TFLOPS`) because 4 waves loaded 4 distinct weight tiles concurrently and doubled per-WG global weight traffic; therefore `1×2` was kept.

---

## 6. Fused In-Register FWHT-1024 Instead of Dense `1024×1024` GEMM

- **Decision**: Fuse `FWHT-1024` directly into `rmsnorm_sign_fwht_5120`, `swiglu_sign_fwht_f16`, `gdn_norm_gate_perm_fwht_6144`, `attn_gate_sign_fwht_6144`, and `embed_pq2_0_inv_hadamard`.
- **Why**: Replaces 4 MB dense Hadamard matrices and ~257 separate GEMM launches per token with ~10× fewer global memory accesses and ~200× fewer FLOPs.

---

## 7. HIP Graph Capture with Device-Side `kv_pos_dev`

- **Decision**: Pass `const int32_t* kv_pos_dev` (4-byte GPU buffer) instead of a scalar `int kv_start_pos` argument to attention kernels, capturing the entire 64-layer decode or verify pass into a `HipGraphExec`.
- **Why**: Collapses ~692 WDDM kernel launches per pass into 1 graph launch without ever re-capturing as sequence position advances.

---

## 8. Deferred True-`h_nextn` MTP Catch-Up + GDN Rollback Snapshots

- **Decision**: Keep `blk.64` KV cache synchronized with true trunk `h_nextn` via KV-only prompt catch-up and deferred verify catch-up (computing full attention + FFN + LM head only on the final anchor row of a lead batch), paired with per-token GDN state snapshots (`gdn_snap_conv`, `gdn_snap_ssm`).
- **Why**: Guarantees **bit-identical greedy outputs** between `--no-mtp` and `--mtp 1..4` while achieving `80–100%` MTP acceptance on code and structured outputs.
