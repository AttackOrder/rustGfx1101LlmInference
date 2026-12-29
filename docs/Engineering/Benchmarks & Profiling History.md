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

### 0.1 Decode (Token Generation, Greedy + HIP Graph)

| Workload | Context | `--no-mtp` | `--no-mtp --lookup 4` | `--mtp 2/3` | Speedup vs. `llama.cpp` (`41.9–46.8 tok/s`) |
|---|---|---|---|---|---|
| **Technical Prose** | `48 tok` | ==**`66.08–66.38 tok/s`**== | `~66 tok/s` | **`88.63 tok/s`** (`--mtp 3`, `23.69 ms/v`) | **1.41–1.58×** (`--no-mtp`) / **1.89–2.12×** (`--mtp 3`) |
| **Greenfield Rust Code** | `52 tok` | **`66.00 tok/s`** | — | ==**`141.16 tok/s`**== (`--mtp 3`, `78.4%` acc, `23.73 ms/v`) | **3.02–3.37×** (`--mtp 3`, SMEM-`x` GEMV + 192-blk GDN) |
| **Deep Context (`2K`)** | `2,017 tok` | ==**`62.67–63.07 tok/s`**== | `63.63 tok/s` | `81.25 tok/s` (`--mtp 3`) | **1.34–1.51×** (`--no-mtp`) / **1.74–1.94×** (`--mtp 3`) |
| **Deep Context (`4K`)** | `3,853 tok` | ==**`60.15–61.22 tok/s`**== | — | — | **1.29–1.46×** (`--no-mtp`) |
| **Long Context (`10K`)** | `9,989 tok` | ==**`57.64 tok/s`**== | — | — | **1.23–1.38×** (`-c 131072`, SoA Q8_0 KV + `sudot4`) |
| **30K Context** | `29,950 tok` | ==**`51.92 tok/s`**== | — | — | **1.11–1.24×** (**+19%** over v6 `43.75 tok/s`); 1/1 needle |
| **65K Context** | `65,388 tok` | ==**`38.7–40.2 tok/s`**== | — | ==**`59.2–79.5 tok/s`**== (`--mtp 3`, D-split WMMA Split-K!) | **1.26–1.90×** (`--mtp 3` @ 65K, **bit-exact** 2/2 needles!) |
| **126K Context (128K)** | `126,520 tok` | ==**`30.19 tok/s`**== | — | — | **+39.4%** over v6 (`21.66 tok/s`); **3/3 multi-needle recall** (`~12.4 GB` VRAM!) |
| **Code Edit (CLI)** | `321 tok` | **`65.46 tok/s`** | ==**`187.82 tok/s`**== (`80.1%` acc, `4.20` tok/v, `22.36 ms/v`) | ==**`166.08 tok/s`**== (`97.9%` acc, `23.72 ms/v`) | **4.01–4.48×** (`--lookup 4`, bit-exact greedy!) |
| **HTTP Server Agent** | `320 → 551 tok` | **`64.9–65.3 tok/s`** | ==**`142.3–150.1 tok/s`**== | — | **3.04–3.58×** (`500/551` prefix cached) |
| **Vision + Text (512×512)** | `281 tok` | `~65 tok/s` | — | ==**`117.98 tok/s`**== (`92.1%` acc) | **2.52–2.82×** (`--mtp 3`) |

### 0.3 Decode Optimization A/B Log (v5 → v6 on RX 7800 XT, Bit-Exact Greedy Verified)

| Experiment | Change | Short (48t) | 2K (2017t) | 4K (3853t) | Outcome |
|---|---|---|---|---|---|
| **v5 Baseline** | 4-wave `pq2_0_gemv_m1`, FP32 `ssm_alpha_beta`, FP32 GDN state, 24-block `full_attn_flash` | `60.35 tok/s` | `54.54 tok/s` | `50.31 tok/s` | Baseline |
| **Exp 1** | Split-K (16 splits) + GQA 6:1 KV-sharing `full_attn_gqa_splitk` (64 blocks, LDS K/V reuse) | `58.30 tok/s` | `57.80 tok/s` (+6.0%) | `56.11 tok/s` (+11.5%) | **Kept** (gated on `kv_pos >= 256` to avoid short-ctx reduce overhead) |
| **Exp 2a** | 2-block prefetch + `__builtin_bit_cast` in `pq2_0_gemv_m1` | `lm_head`: `547 → 590.9 GB/s` | — | — | **Kept** (`ffn_down`: `767 → 840.7 GB/s`) |
| **Exp 2b** | Paired `gate+up` fused `pq2_0_gemv_swiglu_m1` | `58.31 tok/s` | `56.18 tok/s` | `54.82 tok/s` | **Reverted** (23.65 MB stride hurt DRAM row locality & doubled VGPRs) |
| **Exp 3a** | FP16 `ssm_alpha_beta` (94→47 MB/tok, 96 blocks) + 96-block `gated_delta_net_step` | `62.61 tok/s` (+3.7%) | `60.21 tok/s` (+10.4%) | `58.16 tok/s` (+15.6%) | **Kept** (100% bit-exact SHA256) |
| **Exp 3b** | 2-wave `pq2_0_gemv_m1_2w` (64 threads) + 192-block GDN | `60.90 tok/s` | `57.58 tok/s` | `56.60 tok/s` | **Reverted** (4-wave matches RDNA3's 4 SIMD32/CU better) |
| **Exp 3c** | FP16 GDN SSM state storage (FP32 inner math; `302→151 MB/tok`, frees `453 MB` VRAM) | `63.85 tok/s` (+5.8%) | `60.79 tok/s` (+11.5%) | `58.95 tok/s` (+17.2%) | **Kept** (100% bit-exact SHA256 even at 4K ctx!) |
| **Exp 3d (v6 Final)** | 5-block parallel `rmsnorm_sign_fwht_5120` (`grid = (5, M)`) across 129 calls/tok | ==**`65.96 tok/s`**== (**+9.3%**) | ==**`63.07 tok/s`**== (**+15.6%**) | ==**`61.22 tok/s`**== (**+21.7%**) | **Kept** (100% bit-exact SHA256!) |
| **Exp 4** | Zero-weight Prompt-Lookup n-gram drafting (`--lookup 4`, works w/ `--no-mtp`) + per-size verify HIP Graphs | `152.24 tok/s` (code edit) | `63.63 tok/s` (prose) | — | **Kept** (`142–150 tok/s` over HTTP server, bit-exact greedy) |
| **Exp 5 (128K Q8 KV + FA2)** | Per-32 Q8_0 KV cache (`8.59→4.56 GB` at 128K), adaptive 16/32 Split-K, zero-spill `<32KB` LDS 4-wave WMMA FA2 prefill, `M=256` chunks | `66.38 tok/s` | `62.67 tok/s` | `60.15 tok/s`<br>(`56.7` @ 10K, `43.8` @ 30K, `32.9` @ 65K, `21.7` @ 125K) | **Kept** — **+35.8%** 30K prefill (`131.5→178.6 tok/s`), **3/3 needle recall at 125K** in 16 GB VRAM! |
| **Exp 6 (MTP v2 + Fused GDN)** | Fused `gdn_conv1d_and_alpha_beta` (176 blocks, -48 barriers/tok), FP16 bit-trick `q4_0_gemv_batch`, split `mtp.q_proj`/`kv_proj`, HIP-Graphed `m=1` `blk.64` | `66.38` (`--no-mtp`)<br>`81.6` prose / `97.4` code / `131.4` edit (`--mtp 3`) | `242.5 tok/s` prefill (`--mtp 3`, **0.1%** overhead!) | — | **Kept** (bit-exact greedy across all modes!) |
| **Exp 7 (WMMA M=3..5)** | Tested `pq2_0_gemm_wmma_m16` and Zero-LDS 4-wave WMMA for `M=2..5` verify | `26.4–42.7 tok/s` (`35.9 ms` GEMV) | — | — | **Reverted** (WMMA wastes 75% of M=16 tile & doubles PQ2 unpack; `116 VGPRs`) |
| **Exp 8 (`sudot4` + DPP Split-K v7)** | Per-32 int8 Q quant in VGPRs, `2× __builtin_amdgcn_sudot4`, DPP `0x0B1/0x04E`, `ds_swizzle(0x101F/0x201F)`, `readfirstlane(score)` scalar rescale skip, **60-CU-aligned `15/30/60` splits** (`43 VGPRs`, 0 spills) | `66.08 tok/s` | `57.64` @ 10K<br>`51.92` @ 30K (+19%) | **`40.17`** @ 65K (+22%)<br>==**`30.19`**== @ 126.5K (**+39.4%**) | **Kept** — `125K` attention cut from `29.15 → 13.48 ms` (`323.8 GB/s` profiled / `244.9 GB/s` real); **3/3 needle recall** |
| **Exp 9 (192-blk GDN + SMEM-`x` M=2..5 v7)** | `gated_delta_net_step` (`M<=5`): 192 blocks `(48,4,1)`, LDS preload, skip last snapshot (`2.96→1.01 ms` @ `M=4`, `3.60→1.17 ms` @ `M=5`); `pq2_0_gemv_m2..m5`: 8-wave 2-tile wave-uniform SMEM-`x` (`s_load_b256` + `v_dual_dot2acc_f32_f16` + `s_dcache_inv`, `22–25 VGPRs`), pinned `verify_batch_mtp` H2D | `lm_head M=4`: `468→554.8 GB/s`<br>`M=4` verify: `30.5→23.7 ms` | **`141.16 tok/s`** Rust (`--mtp 3`)<br>**`166.08 tok/s`** edit (`--mtp 3`) | ==**`187.82 tok/s`**== edit (`--lookup 4`, `22.36 ms/v`) | **Kept** — 0/33 spilling kernels, 15/15 bit-exact SHA256 stress test! |
| **Exp 10 (64K Overhaul v8)** | **Head-major padded KV** `[4, max_ctx+17, 256]`; 1-barrier double-buffered `uint4` Split-K (`6.41 ms` / `356 GB/s` true 16L cold @ 65K); **D-split FP16 WMMA Split-K** (`g1/g2`, `M=4`: `26.4→12.07 ms`, `M=5`: `33.0→12.06 ms`!); **`64×128` 4×1-wave `pq2_0_gemm_wmma`** (`17.6→49.8 TFLOPS`, `124 VGPR`, `s_a[64][136]`); **6-wave `BK=16` FA2** (`4.0→11.8 TFLOPS`, `M=480` chunks); **`gated_delta_net_prefill`** (`414→41 ms`, 10×!) + **4-wave×8-tok `alpha_beta`** (`138→16 ms`, 8.6×!) | 30K cold prefill:<br>==**`481.6 tok/s`**== (`62.2 s`, **2.63×**) | 65K cold prefill:<br>==**`367.6–389.2 tok/s`**== (`168–178 s`, **2.85×**) | 65K `--mtp 3` decode:<br>==**`79.50 tok/s`**== (recall) / **`59.15 tok/s`** (prose) | **Kept** — **0/37 spilling kernels**, 100% bit-exact parity at short & 65K, 2/2 needles! |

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
| `9,989 tok` (`-c 131072`) | **`230.4 tok/s`** (`43,364.2 ms`) | — | — | Cold prefill, inside `llama.cpp` deep-prefill range (`~191–256 tok/s`) |
| `29,950 tok` (`-c 131072`, v8 `M=480`) | ==**`481.6 tok/s`**== (`62,182.4 ms`) | — | — | **2.63× faster** than v7 (`182.9 tok/s`); **1.52× faster than `llama.cpp` short peak!** |
| `65,388 tok` (`-c 131072`, cold, v8 `M=480`) | ==**`367.6–389.2 tok/s`**== (`168.0–177.9 s`) | ==**`358.2 tok/s`**== (`182.5 s`) | `-2.6%` | **2.85× faster** than v7 (`136.5 tok/s` / `479.0 s`), **>5 min saved**, 2/2 needle recall |
| **`126,520 tok`** (`-c 131072`, cold, v7) | `96.2 tok/s` (`1,314,726.5 ms`) | — | — | Pre-v8 baseline (`3/3` needle recall) |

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

> [!tip] Lesson 6: Wave-Uniform SMEM-`x` (`s_load_b256`) + `s_dcache_inv` Unlocks Dual-Issue `v_dual_dot2acc_f32_f16`
> Mapping `lane 0..15` to `tile0` and `lane 16..31` to `tile1` on the exact same uniform `(blk, half_id)` (via `__builtin_amdgcn_readfirstlane`) moves 100% of activation `x[0..M-1]` loads off VMEM/VGPRs onto RDNA 3's scalar K-cache (`s_load_b256` -> SGPRs). That dropped `pq2_0_gemv_m2..m5` to **22–25 VGPRs**, enabled hardware `v_dual_dot2acc_f32_f16`, and lifted cold `lm_head M=4` from `468.6 → 554.8 GB/s` (**faster than `M=1`**!). Issuing a single `s_dcache_inv` per wave at kernel entry keeps the K-cache coherent with VMEM-written activations from the preceding RMSNorm/SwiGLU dispatch.

> [!tip] Lesson 7: Never Bypass Compiler `TRANS32_DEP` Tracking with Inline `v_exp_f32` Asm
> Wrapping `v_exp_f32` in inline assembly hides the transcendental pipeline latency from LLVM's RDNA 3 hazard pass, emitting `s_delay_alu(VALU_DEP_1)` instead of `TRANS32_DEP_1` and causing intermittent read-before-write `NaN`s under high wave occupancy. Using compiler-tracked `__expf()` paired with `__builtin_amdgcn_readfirstlane(score)` emits safe hardware `v_exp_f32` with `TRANS32_DEP` AND lets LLVM lower `score > m_max` into a zero-overhead scalar branch (`323.8 GB/s` at 125K!).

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
