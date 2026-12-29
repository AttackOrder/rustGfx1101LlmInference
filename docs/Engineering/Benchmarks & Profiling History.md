---
title: Benchmarks & Profiling History
date: 2026-12-29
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

## 0. Current Headline Benchmarks (vs. PrismML ROCm/HIP `llama.cpp`)

Baseline reference: PrismML's ROCm/HIP `llama.cpp` build on Bonsai 2 27B `PQ2_0` measures **`~41.9–46.8 tok/s`** for decode and **`~316.3 tok/s`** for short prefill, dipping to **`~191–256 tok/s`** during deeper prefills.

### 0.1 Decode (Token Generation, `--fp32-ssm` + HIP Graphs)

| Workload | Context | `--no-mtp` | `--no-mtp --lookup 4` | `--mtp 3` (default) | Speedup vs. `llama.cpp` (`41.9–46.8 tok/s`) |
|---|---|---|---|---|---|
| **Technical Prose (greedy)** | `48 tok` | ==**`66.15–66.76 tok/s`**== | `~66 tok/s` | **`89.11–89.80 tok/s`** (`23.39–23.57 ms/v`) | **1.41–1.59×** (`--no-mtp`) / **1.90–2.14×** (`--mtp 3`) |
| **Server Prose (`temp=0.7`, GPU Top-32)** | `38 tok` | — | — | ==**`95.92–96.31 tok/s`**== (`2.33 t/v`) | **2.05–2.30×** (lossless rejection sampling) |
| **Greenfield Rust Code (greedy / `temp=0.7`)** | `33–52 tok` | **`65.81–66.18 tok/s`** | — | ==**`142.30–151.69 tok/s`**== (`75–78%` acc, `3.29–3.82 t/v`) | **3.04–3.62×** (`22.97–23.12 ms/v` greedy) |
| **Live Agent Tool Call (`--serve`)** | `4.4K–11.5K tok` | — | — | ==**`139.19–175.74 tok/s`**== (`80–97%` acc, `3.89–4.88 t/v`) | **2.97–4.19×** (`27.95 ms/v` @ 11.5K, `60` tools) |
| **Live Agent Web Summary (`--serve`, 10 src)** | `18.8K tok` | — | — | ==**`114.55 tok/s`**== (`115` UI, `63%` acc, `3.17 t/v`, `27.67 ms/v`) | **2.45–2.73×** (`1.92 ms` 18K cold WMMA Split-K!) |
| **Long Context (`10K`)** | `10K tok` | ==**`57.18–57.64 tok/s`**== | — | — | **1.22–1.38×** (needle PASS) |
| **30K Context** | `30K–31K tok` | ==**`50.15–51.92 tok/s`**== | — | — | **1.07–1.24×** (**faster at 30K than `llama.cpp` short!**) |
| **65K Context** | `65K–66K tok` | ==**`38.66–47.26 tok/s`**== | — | ==**`59.15–79.50+ tok/s`**== (`6.27 ms` cold WMMA Split-K!) | **1.26–1.90×+** (`47.26` w/ `--fp16-ssm`; 2/2 needles) |
| **126K Context (`-c 131072`)** | `126,520 tok` | ==**`30.19 tok/s`**== | — | — | **+39.4%** over v6; **3/3 multi-needle recall** |
| **Code Edit (CLI)** | `321 tok` | **`65.61–65.77 tok/s`** | ==**`192.27–192.66 tok/s`**== (`21.80 ms/v`, `4.20 t/v`) | ==**`188.27–188.64 tok/s`**== (`21.80 ms/v`, `4.11 t/v`) | **4.02–4.60×** (bit-exact greedy SHA-256!) |
| **Vision + Text (`512×512`)** | `281 tok` | `~65 tok/s` | — | ==**`117.98 tok/s`**== (`92.1%` acc) | **2.52–2.82×** (`259.6 ms` ViT encode) |

### 0.2 Prefill (Prompt Processing) Scaling (`M = 480` Chunks, `64×128` WMMA + 6-Wave FA2)

| Prompt Length | `--no-mtp` | `--mtp 3` (default) | Notes / vs. PrismML `llama.cpp` (`~316.3` short, `191–256` deep) |
|---|---|---|---|
| `48–52 tok` *(sub-chunk)* | `176.2–206.5 tok/s` | `172.8–177.1 tok/s` | Sub-chunk under-fills `M = 480` WMMA chunk |
| **`511 tok` (`--serve`)** | ==**`626.7 tok/s`**== (`0.82 s`) | — | **1.98× faster** than `llama.cpp` short peak |
| **`4,414 tok` (`--serve`)** | — | ==**`667.4–669.7 tok/s`**== (`6.59 s`) | **2.12× faster** than `llama.cpp` short peak |
| **`10.3K–11.5K tok` (`--serve`)** | ==**`603.8 tok/s`**== (`17.08 s`) | ==**`600.8–603.7 tok/s`**== (`18.98 s`) | **2.35–3.16× faster** than `llama.cpp` deep prefill |
| **`18,564 tok` (`--serve`)** | — | ==**`577.6–578.5 tok/s`**== (`32.09 s`) | **1.83× faster at 18.6K** than `llama.cpp` short peak |
| **`30K–31K tok` (`-c 131072`)** | ==**`481.6–489.1 tok/s`**== (`62.2–63.3 s`) | — | **2.67×** over v7 (`182.9 tok/s`); **1.55×** over `llama.cpp` short |
| **`65K–66K tok` (`-c 131072`, cold)** | ==**`367.6–434.0 tok/s`**== (`152.1–177.9 s`) | ==**`358.2 tok/s`**== (`182.5 s`) | **Up to 3.18×** over v7 (`136.5 tok/s` / `479 s`); `434.0` w/ `--fp16-ssm` |
| `126,520 tok` (`-c 131072`, cold, v7) | `96.2 tok/s` (`1,314.7 s`) | — | Pre-v8 baseline (`3/3` needle recall) |

---

## 1. Optimization Progression & A/B Experiment Log (v1 → v10)

| Version / Exp | Key Change | Measured Impact | Outcome |
|---|---|---|---|
| **v1–v5** | Tile-major `[N/16,nb,2,16,4]`, HIP Graphs (`kv_pos_dev`), interleaved `fdot2`, zero-spill WMMA | `46.0 -> 60.07 tok/s` (`--no-mtp`); `107–118 tok/s` (`--mtp 3`) | **Kept** |
| **v6 (Exp 1–4)** | Split-K GQA attention, 2-block `m1` prefetch (`590.9 GB/s`), FP16 `alpha+beta`, 5-block `rmsnorm_sign_fwht_5120`, standalone `--lookup 4` | `60.35 -> 66.38 tok/s` short, `50.3 -> 61.2 tok/s` @ 4K, `152.2 tok/s` lookup | **Kept** (reverted paired SwiGLU GEMV & 2-wave `m1`) |
| **v7 (Exp 5–9)** | SoA Q8_0 KV (128K in 16 GB), `sudot4`+DPP 60-CU Split-K, fused `gdn_conv1d_and_alpha_beta`, split `mtp.q_proj`/`kv_proj`, wave-uniform SMEM-`x` `m2..m5` (`22–25 VGPR`, `555 GB/s`), 192-blk GDN | `30.19 tok/s` @ 126.5K (**+39.4%**), `M=4` verify `30.5 -> 23.7 ms`, `187.8 tok/s` lookup | **Kept** (reverted `M=2..5` WMMA) |
| **v8 (Exp 10)** | Head-major padded Q8_0 KV, D-split WMMA Split-K (`g1/g2`), `64×128` 49 TFLOPS `pq2_0_gemm_wmma`, 6-wave `BK=16` FA2 (`M=480`), 10× faster GDN prefill | 30K prefill `182.9 -> 481.6 tok/s`, 65K prefill `136.5 -> 389.2 tok/s`, 65K `--mtp 3` `59.2–79.5 tok/s` | **Kept** |
| **v9 (Server & Sampling)** | Lossless Leviathan rejection sampling (`temp>0`), GPU `topk32_vocab_f32` (`256 B/row`), greedy hybrid 4-gram+MTP (`188.6 tok/s`), lazy `ctx=2048` side slot, prompt-end GDN ckpt, WDDM auto-ctx (`ctx=98304`), default `--fp32-ssm` + vision ON | Tool turn wait `28–35 s -> 7–16 s` (`cached=11528`), `temp=0.7` Rust `151.7 tok/s`, `>= 1.5 GiB` free VRAM in Task Manager | **Kept** |
| **v10a (Ping-Pong GDN & Pre-Warm)** | Zero-snapshot double-buffered FP32 GDN (`S_before`/`S_after`, `~590 MB` freed, `38 VGPR`) + graphed `graph_gdn_replay` + graphed `m=1..=5` MTP lead + startup pre-warmer | `-0.7–0.8 ms/verify`, `code_edit` `188.6 / 192.7 tok/s` (`21.80 ms/v`), 0 first-turn stalls | **Kept** |
| **v10b (3-Barrier WMMA Split-K + SK3 `ffn_down` + In-Graph `topk32`)** | Single-`uint4` KV prefetch + 3 barriers/tile + paired `__shfl_xor(16)` `ds_store_b32` into `s_vt[16][324]` + `splits=30` cap for `M=3..5` WMMA; Split-K=3 `ffn_down` (`480` blocks = `8×60` CUs, `-0.30 ms/v`); in-graph `topk32_vocab_f32` (`88` pre-warmed graphs in `46 ms`, `0.00 GB` extra VRAM); default `--mtp 3` | **18K WMMA: `3.07 -> 1.92 ms` (-37.5%)**, **32K: `5.33 -> 3.17 ms` (-40.5%)**, **65K `M=4`: `9.78 -> 6.27 ms` (`363.8 GB/s`)**, **65K `M=5`: `10.17 -> 6.26 ms` (`364.7 GB/s`)**; live 18.8K summary ==**`114.55 tok/s` (`115` UI)**== | **Kept** (reverted `m2..m5` WMMA/`__hfma2`/VMEM-`x`/`w4`-prefetch, `out_proj` SK3, and `s_vt[256][24]`) |

---

## 2. Current Kernel Microbenchmarks (`--profile`, 0/43 Spilling Kernels)

### 2.1 PQ2_0 Matrix Kernels (Real Bonsai-27B Shapes)

| Shape | `M = 1` (`pq2_0_gemv_m1`) | `M = 4` (`m4` / `sk3_m4`) | `M = 5` (`m5` / `sk3_m5`) | `M = 480` (`pq2_0_gemm_wmma`) |
|---|---|---|---|---|
| `ffn_gate_up (5120 -> 34816)` | `47.3 µs` \| `1000.7 GB/s` (L3) | `78.3 µs` \| **`604.9 GB/s`** (`5.01 ms` ×64) | `89.1 µs` \| `531.4 GB/s` (`5.70 ms`) | `3652 µs` \| **`46.86 TFLOPS`** |
| `ffn_down (17408 -> 5120)` | `27.9 µs` \| `850.1 GB/s` (L3) | **`45.8 µs` [SK3]** \| **`517.0 GB/s`** (`2.93 ms` ×64) | **`50.5 µs` [SK3]** \| `468.9 GB/s` (`3.23 ms`) | `1728 µs` \| **`49.53 TFLOPS`** |
| `gdn_qkv_z (5120 -> 16384)` | `24.9 µs` \| `896.4 GB/s` (L3) | `40.3 µs` \| **`552.8 GB/s`** (`1.93 ms` ×48) | `45.2 µs` \| `493.4 GB/s` (`2.17 ms`) | `1596 µs` \| **`50.47 TFLOPS`** |
| `attn_qkv (5120 -> 14336)` | `22.4 µs` \| `870.0 GB/s` (L3) | `35.3 µs` \| **`551.8 GB/s`** (`0.57 ms` ×16) | `39.0 µs` \| `499.5 GB/s` (`0.62 ms`) | `1375 µs` \| **`51.24 TFLOPS`** |
| `out_proj (6144 -> 5120)` | `12.9 µs` \| `648.2 GB/s` | `20.6 µs` \| `406.1 GB/s` (`1.32 ms` ×64) | `22.1 µs` \| `377.4 GB/s` (`1.42 ms`) | `623 µs` \| **`48.49 TFLOPS`** |
| `lm_head (5120 -> 248320)` | `618.5 µs` \| **`546.0 GB/s`** (cold) | `605.4 µs` \| **`557.9 GB/s`** (cold) | `658.3 µs` \| `513.0 GB/s` (cold) | `27220 µs` \| **`44.84 TFLOPS`** |

### 2.2 TRUE 16-Layer COLD Q8_0 Split-K Decode Attention (Zero L2 Reuse)

| Context | Mode | `splits` | Per-Layer | 16-Layer Total | Cold KV Bandwidth |
|---|---|---|---|---|---|
| `18,432` | `M = 4` WMMA (`g2`) | `30` | `119.8 µs` | **`1.92 ms`** | **`334.8 GB/s`** (`0.48 ms/q`) |
| `18,432` | `M = 5` WMMA (`g2`) | `30` | `120.9 µs` | **`1.93 ms`** | **`331.9 GB/s`** (`0.39 ms/q`) |
| `32,768` | `M = 4` WMMA (`g2`) | `30` | `197.9 µs` | **`3.17 ms`** | **`360.4 GB/s`** (`0.79 ms/q`) |
| `65,536` | `M = 1` Scalar (`sudot4`) | `60` | `348.9 µs` | **`5.58 ms`** | **`408.7 GB/s`** |
| `65,536` | `M = 4` WMMA (`g2`) | `30` | `392.0 µs` | **`6.27 ms`** | **`363.8 GB/s`** (`1.57 ms/q`) |
| `65,536` | `M = 5` WMMA (`g2`) | `30` | `391.0 µs` | **`6.26 ms`** | **`364.7 GB/s`** (`1.25 ms/q`) |

---

## 3. Hard-Won `gfx1101` Microarchitectural Lessons

> [!tip] Lesson 1: Never Take the Address of an `ext_vector_type` in AMDGCN
> Writing `reinterpret_cast<__half2*>(&b_frag)` forced LLVM to spill WMMA fragments to private scratch VRAM. Value-returning helpers + `__builtin_bit_cast` eliminated **100% of spills** (`0/43` kernels spilling).

> [!tip] Lesson 2: Wave-Uniform SMEM-`x` (`s_load`) + `s_dcache_inv` Beats Every VMEM/WMMA Alternative for `M = 2..5`
> Mapping `lane 0..15` to `tile0` and `lane 16..31` to `tile1` on wave-uniform `(blk, half_id)` moves `x[0..M-1]` onto RDNA 3's scalar K-cache (`VGPR = 22–25`, dual-issue `v_dual_dot2acc_f32_f16`, **`558–609 GB/s`**). Moving `x` back to VMEM or using 4-wave WMMA regressed by `2.4×`.

> [!tip] Lesson 3: Eliminate 16-Way LDS Bank Conflicts & Un-Unrolled VMEM Stalls in Split-K WMMA
> In `full_attn_gqa_splitk_wmma_g2`, an un-unrolled 2-iter `global_load_b64` loop serialized two GDDR6 round-trips, and writing `s_vt[l*16 + c][kt]` hit 16-way LDS bank conflicts (`16 × ds_store_b16`). Switching to single-`uint4` prefetch, a 3-barrier pipeline, and paired `__shfl_xor(16)` `ds_store_b32` into `s_vt[16][324]` (8B-aligned, 0-conflict loads, 2-way stores) jumped cold KV bandwidth from **`209–233 -> 335–373 GB/s`** (-35% to -40% latency)!

> [!tip] Lesson 4: Match Grid Size to RX 7800 XT's 60 CUs
> `N = 5120` (`ffn_down`) launches `160` blocks on `60` CUs = 33% CU tail; deterministic Split-K=3 (`480` blocks = `8 × 60` CUs) cuts `-0.30 ms/verify`. Similarly, `4 KV heads × (15, 30, 60)` = `(60, 120, 240)` blocks eliminates Split-K CU tails, with `splits = 30` (`120` blocks = 2 blocks/CU) optimal for `256`-thread WMMA Split-K.

> [!tip] Lesson 5: Never Bypass Compiler `TRANS32_DEP` Tracking with Inline `v_exp_f32` Asm
> Inline `v_exp_f32` hides transcendental latency from LLVM's hazard pass and causes intermittent `NaN`s at high occupancy. Compiler-tracked `__expf()` paired with `__builtin_amdgcn_readfirstlane(score)` emits safe `TRANS32_DEP` waits AND scalar branch elision.

---

## 4. End-to-End Verification Checklist (Latest Build)

- **HSACO Spill Audit (`llvm-readobj --notes`)**: `43/43` kernels checked, **`0` spilling kernels**.
- **Self-Test (`--self-test`)**: `pq2_0_matmul(M=1..72)` (`1.91e-6` to `7.63e-6`), `pq2_0_sk3(M=4,5)` (`4.77e-6`), `bf16_gemm_wmma` (`7.63e-6`), `topk32_vocab_f32` (`fast + LDS fallback + >1024 fallback`: **EXACT BIT MATCH**).
- **Greedy Exactness (`bench_spec.py`)**: **100% `[EXACT]` SHA-256** parity between `--no-mtp`, `--mtp 3`, and `--no-mtp --lookup 4` across prose, Rust, and code edits.
- **Server & Long-Context Checks**: `test_topk_and_sidecache.py` ALL PASSED; `bench_18k_timing.py` verified; 3/3 multi-needle recall at 126.5K (`-c 131072`).
