---
title: Benchmarks & Profiling History
date: 2026-12-28
tags:
  - engineering
  - benchmarks
  - profiling
  - gfx1101
---

# Benchmarks & Profiling History (`gfx1101` / RX 7800 XT)

All measurements were taken on the target hardware: **AMD Radeon RX 7800 XT (`gfx1101`)**, 60 CUs (30 WGPs), 16 GB GDDR6 (`624 GB/s` peak), 64 MB Infinity Cache, ROCm 7.2 on Windows.

Back to [[Home]] | See also: [[Design Decisions]], [[PQ2_0 Quantization & Tile Layout]]

---

## 0. Decode vs. Prefill Benchmark Suite (vs. PrismML ROCm/HIP `llama.cpp`)

Baseline reference: PrismML's ROCm/HIP `llama.cpp` build on Bonsai 2 27B `PQ2_0` measures **`~41.9–46.8 tok/s`** for token generation (decode) and **`~316.3 tok/s`** for short prompt processing (prefill), dipping to **`~191–256 tok/s`** during deeper prefills.

### 0.1 Decode (Token Generation, 128 tokens, Greedy + HIP Graph)

| Workload | Context | `--no-mtp` | `--mtp 2` | `--mtp 3` | Speedup vs. `llama.cpp` (`41.9–46.8 tok/s`) |
|---|---|---|---|---|---|
| **Technical Prose** | `48 tok` | **`59.69 tok/s`** | ==**`78.25 tok/s`**== (`59.5%` acc, `2.19` tok/v) | `76.35 tok/s` (`50.3%` acc, `2.51` tok/v) | **1.28–1.42×** (`--no-mtp`) / **1.67–1.87×** (`--mtp 2`) |
| **Rust Code** | `52 tok` | **`59.18 tok/s`** *(peak `60.07`)* | `89.39 tok/s` (`74.5%` acc, `2.49` tok/v) | ==**`90.01 tok/s`**== (`63.6%` acc, `2.91` tok/v)<br>*(up to `107.0 tok/s` on repetitive code)* | **1.26–1.41×** (`--no-mtp`) / **1.92–2.15×** (`--mtp 3`) |
| **Deep-Context Summary** | `2,024 tok` | **`54.51 tok/s`** | — | ==**`80.41 tok/s`**== (`60.9%` acc, `2.83` tok/v) | **1.16–1.30×** (`--no-mtp`) / **1.72–1.92×** (`--mtp 3`) |
| **Vision + Text (512×512)** | `281 tok` | `~59–60 tok/s` | — | ==**`117.98 tok/s`**== (`92.1%` acc) | **2.52–2.82×** (`--mtp 3`) |

> [!note] Deep-Context Decode Scaling (`48 -> 2,024 tok`)
> Single-token decode dips `-8.7%` (`59.69 -> 54.51 tok/s`) at `2K` context due to single-wave `full_attn_flash` KV reads across the 16 Full-Attention layers (no Split-K or GQA KV sharing yet — see [[Bugs & Known Limitations]]). Even at `2K` context, `--no-mtp` remains **1.16–1.30×** faster than `llama.cpp`, and `--mtp 3` sustains **`80.41 tok/s`**.

### 0.2 Prefill (Prompt Processing) Depth Sweep

| Prompt Length | `--no-mtp` (Trunk WMMA) | `--mtp 3` (Trunk + `blk.64` Catch-Up) | MTP Catch-Up Overhead | Comparison vs. PrismML `llama.cpp` |
|---|---|---|---|---|
| `48–52 tok` | `161.2–163.4 tok/s` (`298–318 ms`) | `152.6–172.8 tok/s` (`301–315 ms`) | `~0–5%` | Sub-chunk (`< 128`), under-fills 64×64 WMMA |
| `153 tok` | `197.4 tok/s` (`774.9 ms`) | `194.9 tok/s` (`784.9 ms`) | `-1.3%` | 1×128 chunk + 25-tok tail |
| `612 tok` | ==**`243.1 tok/s`**== (`2,517.8 ms`) | `229.1 tok/s` (`2,671.6 ms`) | `-5.8%` | **~23% slower** than `llama.cpp` short peak (`~316.3 tok/s`) |
| `1,224 tok` | `238.1 tok/s` (`5,141.6 ms`) | `230.3 tok/s` (`5,313.8 ms`) | `-3.3%` | Flat scaling across depth |
| `2,024 tok` | ==**`241.3 tok/s`**== (`8,386.2 ms`) | `233.7 tok/s` (`8,659.5 ms`) | `-3.1%` | Upper end of `llama.cpp` deep prefill (`~191–256 tok/s`) |
| `2,448 tok` | `238.0 tok/s` (`10,284.8 ms`) | `231.4 tok/s` (`10,577.2 ms`) | `-2.8%` | Upper end of `llama.cpp` deep prefill (`~191–256 tok/s`) |
| `3,978 tok` (`-c 8192`) | ==**`235.3 tok/s`**== (`16,907.1 ms`) | `225.2 tok/s` (`17,666.8 ms`) | `-4.3%` | Only `-3.2%` drop from `612 -> 3,978` tokens |

> [!tip] Why Prefill Stays Nearly Flat Out to 4K Context
> Although `bonsai-gfx1101`'s `M = 128` WMMA kernel (`~18.7 TFLOPS`) peaks ~23% below `llama.cpp`'s short-prompt prefill (`243.1` vs `316.3 tok/s`), throughput drops by only **3.2%** from `612` to `3,978` tokens (`243.1 -> 235.3 tok/s`). Because 48/64 layers are linear-time Gated DeltaNet with register-resident recurrence and the 16 Full-Attention layers run tiled FlashAttention, deeper prefills sit squarely in the top half of `llama.cpp`'s `191–256 tok/s` deep-prefill range.

---

## 1. Optimization Progression (27B Model End-to-End)

| Iteration | Key Change | Decode `--no-mtp` | Decode `--mtp 2/3` | Vision + Prefill (281 tok) |
|---|---|---|---|---|
| **v1 (Baseline)** | Row-major SoA PQ2_0, 2 rows/wave GEMV, eager dispatch, uncoalesced 32×32 WMMA, no MTP prompt catch-up | `46.0 – 52.1 tok/s` | `44.5 tok/s` (`31.4%` acc) | `621.7 ms` (load+enc), `199.8 tok/s` |
| **v2 (HIP Graph + 64×64 WMMA)** | Captured 64-layer HIP Graph (`kv_pos_dev`), coalesced LDS 64×64 BF16/PQ2_0 WMMA, MTP prompt catch-up | `53.76 tok/s` | `26.05 tok/s` *(regressed due to `m4` spill)* | `376 ms` load + `259 ms` enc, `224.8 tok/s` |
| **v3 (Tile-Major `[N/16,nb,2,16,4]`)** | Repacked PQ2_0 to Wave32 tile-major (512B coalesced loads), fixed MTP `p + 1` RoPE, zero-LDS-weight WMMA | `59.25 tok/s` | `44.2 tok/s` (prose) / `71.7 tok/s` (vision, `100%` acc) | `232.5 tok/s` |
| **v4 (LDS `x`-broadcast test)** | Tested staging `x` in LDS + `wave_barrier` + 8-wave `1×2` WMMA | `55.52 tok/s` *(reverted)* | `45.2 tok/s` / `73.4 tok/s` | `18.7 TFLOPS` prefill GEMM |
| **v5 (Final — Interleaved `uint4` + `1×2` 8-wave WMMA)** | Direct L1 `uint4` loads, dual acc (`M=1`), interleaved `acc[0..M-1]` (`M=2..5`, zero RAW stalls), 8-wave `1×2` WMMA | ==**`60.07 tok/s`**== | ==**`100.4 tok/s`**== (`--mtp 2` code)<br>==**`107.0 tok/s`**== (`--mtp 3` code)<br>==**`117.98 tok/s`**== (`--mtp 3` vision) | `259.6 ms` enc, `216.0 tok/s` prefill |

---

## 2. Kernel Microbenchmarks (`--profile` on Real Bonsai-27B Shapes)

Measured in `v5` (final `pq2_0_gemv_m1`, interleaved `pq2_0_gemv_m4`, and 8-wave `1×2` `pq2_0_gemm_wmma`):

| Matrix Shape (Size) | `M = 1` (`pq2_0_gemv_m1`) | `M = 4` (`pq2_0_gemv_m4`) | `M = 128` (`pq2_0_gemm_wmma`) |
|---|---|---|---|
| `gdn_qkv_z` (`5120 → 16384`, 22.3 MB) | `25.8 µs` \| **865.3 GB/s** \| `6.52 TFLOPS` | `50.6 µs` \| **440.5 GB/s** \| `13.27 TFLOPS` | `1205 µs` \| **17.82 TFLOPS** |
| `ffn_down` (`17408 → 5120`, 23.7 MB) | `31.1 µs` \| **762.2 GB/s** \| `5.74 TFLOPS` | `59.8 µs` \| **395.6 GB/s** \| `11.91 TFLOPS` | `1311 µs` \| **17.41 TFLOPS** |
| `ffn_gate_up` (`5120 → 34816`, 47.3 MB) | `97.3 µs` \| **486.7 GB/s** \| `3.66 TFLOPS` | `195.5 µs` \| **242.2 GB/s** \| `7.30 TFLOPS` | `2444 µs` \| **18.68 TFLOPS** |
| `lm_head` (`5120 → 248320`, 337.7 MB) | `619.6 µs` \| **545.1 GB/s** \| `4.10 TFLOPS` | `721.5 µs` \| **468.1 GB/s** \| `14.10 TFLOPS` | `17479 µs` \| **18.62 TFLOPS** |

*(Note: `gdn_qkv_z` and `ffn_down` exceed the 624 GB/s GDDR6 ceiling in isolated microbenchmarks because 22–24 MB fits inside the RX 7800 XT's 64 MB Infinity Cache. `lm_head` at 337.7 MB reflects true cold GDDR6 bandwidth — peaking up to `588.7 GB/s`, or **94.3%** of hardware theoretical peak!)*

---

## 3. Hard-Won `gfx1101` Microarchitectural Lessons

> [!tip] Lesson 1: Never Take the Address of an `ext_vector_type` in AMDGCN
> Writing `reinterpret_cast<__half2*>(&b_frag)` forced LLVM to lower WMMA fragments into private scratch memory (VRAM). Replacing address-of with `__builtin_bit_cast` and value-returning helpers eliminated **100% of scratch spills** (`private_segment_fixed_size: 0` across all kernels).

> [!tip] Lesson 2: Break 4-Cycle `v_dot2_f32_f16` RAW Dependency Chains
> Issuing 8 sequential `v_dot2_f32_f16` instructions into the same `acc[m]` capped `pq2_0_gemv_m4` at `~6 TFLOPS` (`200 GB/s`). Interleaving `acc[0..M-1]` across `w0..w7` with `uint4` loads doubled throughput overnight to **`14.1 TFLOPS` / `468 GB/s`**, making 4-token MTP verification take only **`1.16×`** the time of a 1-token `lm_head` pass!

> [!tip] Lesson 3: Direct L1 Broadcast Beats Manual LDS Staging for Small `x` Vectors
> Staging `x` in LDS + `__builtin_amdgcn_wave_barrier()` hurt both `M=1` and `M=4` GEMV because all 16 lanes already read identical addresses from RDNA3's L1 cache without barrier overhead.

> [!tip] Lesson 4: Match Weight Layout to Wave32 Load Granularity
> In row-major `[N, K/16]`, WMMA tiles read 16 non-contiguous rows per wave (16× cache-line amplification $\rightarrow$ `45–88 GB/s`). Repacking to `[N/16, nb, 2, 16, 4]` turned every wave's weight read into a single **512-byte contiguous `uint4` load** plus 4 single-cycle `__shfl_xor(..., 16)` shuffles.

> [!tip] Lesson 5: Watch VGPR Occupancy & Weight Amplification in WMMA Tiles
> - 4-wave `2×2` WMMA (`149 VGPRs`) was occupancy-limited (`13.3 TFLOPS` on `ffn_gate_up`).
> - 8-wave `1×2` (`wave_m ∈ 0..3, wave_n ∈ 0..1`) hit `18.7 TFLOPS` (+40%).
> - 8-wave `2×1` (`wave_m ∈ 0..1, wave_n ∈ 0..3`) regressed to `7.8 TFLOPS` due to doubling per-workgroup global weight traffic across `wave_m = 0, 1`.

---

## 4. End-to-End Verification Results (Final Build)

- **Self-Test (`--self-test`)**:
  - `pq2_0_matmul(M=1)`: `1.91e-6` max abs error
  - `pq2_0_matmul(M=2, 3)`: `2.86e-6`
  - `pq2_0_matmul(M=4, 5)`: `4.77e-6`
  - `pq2_0_matmul(M=72)`: `7.63e-6`
  - `bf16_gemm_wmma(64×64, K=80)`: `7.63e-6`
- **Greedy Exactness**: `--no-mtp`, `--mtp 2`, and `--mtp 3` produce **character-for-character identical** 150-token outputs on both prose and Rust code prompts.
- **Multimodal Accuracy**: On a synthetic 512×512 PNG containing a red square (upper-left), blue circle (upper-right), and green triangle (bottom), the engine accurately identified all three shapes, their exact colors, and spatial positions.
