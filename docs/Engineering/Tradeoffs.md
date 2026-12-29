---
title: Tradeoffs
date: 2026-12-29
tags:
  - engineering
  - tradeoffs
  - architecture
---

# Engineering Tradeoffs

Because the design mandate prioritized **maximum `gfx1101` speed for exactly two GGUF files**, `bonsai-gfx1101` deliberately makes sharp tradeoffs across generality, memory, precision, and server concurrency.

Back to [[Home]] | See also: [[Design Decisions]], [[Bugs & Known Limitations]]

---

## Summary Matrix

| Axis | Choice Made | Benefit | Cost / Downside |
|---|---|---|---|
| **Model Generality** | Hardcoded `qwen35` 27B + `qwen3vl_merger` geometry | Zero graph-scheduler overhead; 43 fused kernels tailored to exact dims (`5120`, `6144`, `10240`, `17408`) | Cannot run any other model, quantization (e.g. `Q4_K_M`, `PTQ1_0`), or layer count |
| **Hardware Portability** | `--offload-arch=gfx1101` + `amdhip64_7.dll` | Native Wave32 shuffles, `fdot2`, `sudot4`, DPP, `s_load` SMEM-`x`, RDNA 3 WMMA, HIP Graphs | Locked to Windows + ROCm 7.x + RDNA 3 (`gfx1101`; minor edit for `gfx1100`/`gfx1102`) |
| **Weight Layout** | Load-time CPU repack to `[N/16, nb, 2, 16, 4]` | Up to `590.9 GB/s` cold GDDR6, `609 GB/s` M=4 GEMV, and `51 TFLOPS` prefill from one unified layout | `~2.3–2.6 s` startup repack on launch (no on-disk repacked cache yet) |
| **Activation Precision** | FP16 (`x_rot_f16`) inputs to `PQ2_0` matmuls, FP32 accumulation | Enables `v_dot2_f32_f16` & FP16 WMMA at 2× bandwidth/ALU vs FP32 | `~1e-3` FP16 rounding after FWHT-1024 vs pure FP32 `llama.cpp`; rare argmax tie-break flips possible |
| **Compiler Math Flags** | `-O3 -ffast-math` in `build.rs` | Fast `__expf`, `__sincosf`, FMA contraction | Non-IEEE strict NaN/Inf handling and slight associativity differences |
| **GDN SSM Precision** | Default lossless FP32 (`--fp32-ssm`), opt-in factorized FP16 ($S=c \cdot U$, `--fp16-ssm`) | Zero recurrent drift on long coding/reasoning turns by default | Costs `~151 MB` extra per SSM copy and `~1.0–1.5 ms/verify` vs opt-in `--fp16-ssm` |
| **GDN Verify Rollback** | Zero-snapshot double-buffered ping-pong (`S_before`/`S_after`) + graphed replay | Frees `~590 MB` VRAM vs 5× snapshots; $O(1)$ pointer flip on full accept | Partial accept (`n_commit < k_draft`) replays `1 + n_commit` GDN steps (`~0.8–1.0 ms`) instead of O(1) D2D copy |
| **KV Cache Precision** | Head-major SoA Q8_0 (`272 B/head/tok`, `3.64 GB` @ 96K / `4.85 GB` @ 128K) | Fits full **128K context (`-c 131072`)** inside 16 GB VRAM with 3/3 needle recall & `364–409 GB/s` Split-K | Minor per-32 int8 quantization noise vs FP16 KV (negligible in practice, 3/3 needles pass at 126.5K) |
| **Default Context (`--serve`)** | WDDM-aware auto-sizing (defaults to `ctx=98304` w/ vision ON) | Prevents Windows WDDM shared-memory spillover (which cuts decode in half) and keeps `>= 1.5 GiB` Task Manager headroom | Requires explicit `-c 131072` (or `--no-vision`) to unlock full 128K in `--serve` |
| **GPU Top-32 Sampling** | In-graph `topk32_vocab_f32` (`256 B/row`) for `1 <= top_k <= 32` | Eliminates `4 MB` full-logit PCIe downloads on every verify & draft step | Requests with `top_k == 0` or `top_k > 32` fall back to full CPU logits download (`~5%` slower) |
| **Hybrid 4-Gram Lookup** | Enabled in greedy `--mtp`, disabled when `temp > 0` | Lifts greedy code edits to **`188.6 tok/s`** (`21.8 ms/verify`) | Disabled under `temp > 0` because deterministic lookup lacks draft probabilities $q$, which hurts Leviathan rejection acceptance vs `blk.64` |
| **Default `--mtp 3` & Vision ON** | `--mtp 3` and auto-loaded `mmproj-BF16` enabled by default | Best out-of-the-box speed (`89–188 tok/s`, `115 tok/s` live @ 18.8K) and multimodal support | Reserves `~0.93 GB` for ViT (`--no-vision` opts out) and `~0.23 GB` for `blk.64` (`--no-mtp` opts out) |
| **Server Concurrency** | Single-threaded synchronous `TcpListener` + 1 primary slot + 1 lazy `ctx=2048` side slot | Zero async runtime overhead, deterministic HIP Graph execution, immune to background title/follow-up evictions | Serves one active generation at a time (no continuous batching across multiple concurrent users) |
| **ViT Patch Weights** | Pre-summed `w0 + w1` quantized from F32 $\rightarrow$ BF16 | Reuses `bf16_gemm_wmma` (`259.6 ms` total 512×512 ViT encode) | Still images only (cannot ingest 2-frame video `n_batch == 2`) |

---

## Detailed Tradeoff Notes

### 1. Memory Bandwidth vs. Compute in Verify (`M = 2..5`)
- For `M = 2..5`, wave-uniform SMEM-`x` `pq2_0_gemv_m2..m5` (`VGPR = 22–25`, `555–609 GB/s`) beats WMMA `pq2_0_gemm_wmma_m16` by `2.4×` because WMMA pads `M = 4` to `16` (75% wasted compute) and explodes VGPRs (`189` VGPRs when K-split).
- Only `ffn_down (17408->5120)` benefits from Split-K=3 (`480` blocks = `8 × 60` CUs, `-0.30 ms/verify`); `out_proj (6144->5120)` has too small a `K` for the reduce kernel to pay off (`+0.06 ms`), so `launch_pq2_ffn_down` gates Split-K=3 strictly to `w.n == 5120 && w.k >= 16384`.

### 2. Split-K Tier Caps (`M = 1` Scalar `60` Splits vs. `M = 3..5` WMMA `30` Splits)
- `full_attn_gqa_splitk` (`M = 1`, 192 threads, `VGPR=59`) peaks at `60` splits (`240` blocks = `4` blocks/CU, **`408.7 GB/s`** at 65K).
- `full_attn_gqa_splitk_wmma_g2` (`M = 3..5`, 256 threads, `VGPR=163`, `LDS=28.4 KB`) saturates all 60 CUs at `2` blocks/CU = `120` blocks (`30` splits); going to `60` splits adds extra `part_o`/`part_ml` reduction traffic with zero occupancy gain, so `enqueue_trunk_body` caps `M = 3..5` WMMA at `attn_splits.min(30)` (**`335–373 GB/s`** across 18K–65K).

### 3. MTP Depth Tradeoffs (`--mtp 3` Default vs. `--no-mtp` / `--lookup 4`)
- Because `M = 4` verify (`~22–28 ms`) is only `~1.45–1.65×` of `M = 1` (`~15–18 ms`), **`--mtp 3` wins across every workload** — even low-acceptance technical prose (`36.6%` acc -> `89.8 tok/s` vs `66.8 tok/s` `--no-mtp`, **+34% faster**!), live 18.8K web summaries (**`114.6 tok/s`**), Rust code (**`142–152 tok/s`**), and code edits (**`188.6 tok/s`**).
- `--no-mtp --lookup 4` remains valuable when VRAM is tight or you want zero `blk.64` weight overhead on pure code-editing workflows (**`192.7 tok/s`**).
