---
title: Design Decisions
date: 2026-12-29
tags:
  - engineering
  - design-decisions
  - gfx1101
  - rust
---

# Design Decisions

Every major architectural choice in `bonsai-gfx1101` optimizes for **maximum inference throughput and lossless quality on `gfx1101` (RDNA 3 / RX 7800 XT)** with minimal toolchain friction on Windows, intentionally discarding generality across other GGUF models or GPUs.

Back to [[Home]] | See also: [[Tradeoffs]], [[Benchmarks & Profiling History]], [[Bugs & Known Limitations]]

---

## 1. Pure Rust Host + AOT `clang++` HSACO + Dynamic `amdhip64_7.dll` FFI

- **Decision**: Compile `kernels/bonsai_gfx1101.hip` ahead-of-time in `build.rs` using `clang++.exe -x hip --cuda-device-only --offload-arch=gfx1101` into an embedded `.hsaco` binary (`43` kernels, **0 scratch spills** verified via `llvm-readobj --notes`), and load `amdhip64_7.dll` dynamically via `libloading` in `src/hip.rs`.
- **Why**: Avoids MSVC/hipcc C++ host-linker friction on Windows, eliminates `hiprtc` startup JIT latency, and exposes native `gfx1101` LLVM intrinsics (`__builtin_amdgcn_fdot2`, `__builtin_amdgcn_sudot4`, `__builtin_amdgcn_mov_dpp`, `__builtin_amdgcn_ds_swizzle`, `__builtin_amdgcn_perm`, `__builtin_amdgcn_readfirstlane`, and `v_wmma_f32_16x16x16_{f16,bf16}_w32`).

---

## 2. Wave32 Tile-Major `[N/16, nb, 2, 16, 4]` SoA + Wave-Uniform SMEM-`x` GEMV + Split-K=3 `ffn_down`

- **Decision**: Repack 34-byte `block_pq2_0` structs on CPU (`rayon`, `~2.3 s`) into 16-byte-aligned SoA buffers (`qs` + `scales`) while fusing sibling projections (`Q+K+V`, `QKV+Gate`, `Gate+Up`, FP16 `Alpha+Beta`).
- **Why**: One unified layout feeds all 4 matmul regimes:
  - `M = 1` (`pq2_0_gemv_m1`): 4-wave L1-broadcast `v_dot2_f32_f16` with 2-block prefetch & dual accumulators (`545–590.9 GB/s` cold `lm_head`).
  - `M = 2..5` (`pq2_0_gemv_m2..m5`): 8-wave 2-tile **wave-uniform SMEM-`x`** (`__builtin_amdgcn_readfirstlane` forces `x[0..M-1]` onto RDNA 3's scalar K-cache via `s_load` + `s_dcache_inv`, keeping **`VGPR = 22–25`** and unlocking dual-issue `v_dual_dot2acc_f32_f16` -> **`555–609 GB/s`**!).
  - `ffn_down (17408->5120)` at `M = 4..5` (`pq2_0_gemv_sk3_m4/m5` + `_reduce`): `5120 / 32 = 160` blocks leaves a 33% tail on 60 CUs; deterministic Split-K=3 (`480` blocks = exact `8 × 60` CUs, reusing `state.logits` as `307 KB` scratch) lifts `ffn_down` from `469 -> 517 GB/s` (`-0.30 ms/verify`, 0 extra VRAM). Kept single-pass on `out_proj` (`K=6144`) where reduce overhead exceeded the tail win.
  - `M > 16` (`pq2_0_gemm_wmma`): `64×128` 8-wave zero-LDS-weight FP16 WMMA (`s_a[64][136]`, `VGPR=124`, **`46.7–51.2 TFLOPS`** at `M = 480`, reusing each unpacked PQ2_0 weight across 4 M-tiles).
- **Evidence**: Tested and reverted 4-wave WMMA for `M=2..5` (`189 VGPR`, 2.4× slower), dual-acc `__hfma2` (`8.4e-3` FP16 error), 16-row VMEM-`x` (2.4× slower), and 1-step `w4` VGPR prefetch (+30% slower).

---

## 3. Head-Major SoA Q8_0 KV Cache + 3-Barrier Pipelined WMMA Split-K (`splits=30`)

- **Decision**: Store K and V in head-major padded SoA Q8_0 arrays (`[4, max_ctx+17, 256]` `int8_t` + `[4, max_ctx+17, 8]` `fp16`), paired with three context-specialized kernels:
  - `M = 1` (`full_attn_gqa_splitk`): 60-CU-aligned `15/30/60` splits, VGPR int8 Q quant, `2× sudot4` + DPP quad-perm + `ds_swizzle` + `readfirstlane(score)` scalar softmax branch (**`408.7 GB/s` / `5.58 ms`** cold at 65K).
  - `M = 3..5` (`full_attn_gqa_splitk_wmma_g2`): 256-thread D-split FP16 WMMA with single-`uint4` KV prefetch, **3 barriers/tile** (`K_next` unpacked during `P*V`, `V` unpacked during Softmax), paired `__shfl_xor(16)` `ds_store_b32` into `s_vt[16][324]` (eliminating 16-way LDS bank conflicts), branchless `s_alpha` rescale, and **`splits` capped at `30`** (`120` blocks = exact 2 blocks/CU max occupancy -> **`335–373 GB/s`**, cutting 18K/32K/65K attention by **35–40%**!).
  - `M > 5` (`full_attn_flash_prefill_q8`): 6-wave `BK=16` Full-D GQA 6:1 FP16 WMMA FA2 (`VGPR=192`, `LDS=21.2 KB`, **`12.8–13.6 TFLOPS`**).

---

## 4. Lossless FP32 GDN Default (`--fp32-ssm`) + Ping-Pong Double Buffering + Opt-In Factorized FP16

- **Decision**: Make **lossless FP32 GDN SSM state** the default (`--fp32-ssm`) while keeping **per-row factorized FP16 ($S = c \cdot U$)** as opt-in (`--fp16-ssm` / `--fp16-ssdm`). Replace 5× per-token SSM snapshots (`755 MB`) with **1× ping-pong alternate bank (`151 MB`)** + `(gdn_verify_qkv, gdn_verify_ab)` (`9.9 MB`) + graphed `graph_gdn_replay[parity][n_commit]`.
- **Why**: Plain round-to-nearest FP16 SSM state can drift across multi-thousand-token coding/reasoning horizons; FP32 guarantees bit-exact recurrent stability while ping-pong double buffering reclaims `~590 MB` VRAM, drops `gated_delta_net_step_f32` VGPRs (`46 -> 38`), makes full-accept an $O(1)$ pointer flip, and cuts `~0.7–0.8 ms/verify`.

---

## 5. In-Graph GPU `topk32_vocab_f32` + 88 Startup Pre-Warmed HIP Graphs

- **Decision**: Capture `LogitTail::Argmax` (greedy) and `LogitTail::TopK32` (`temp > 0`, `1 <= top_k <= 32`) directly inside the `decode_m1`, `verify_batch`, `mtp_draft_m1`, and `mtp_lead` HIP Graphs, and pre-warm all **88 graphs** at server startup (`44–55 ms`, `0.00 GB` extra GPU VRAM).
- **Why**: Eliminates `4 MB` full-logit PCIe downloads (`256 B/row` pinned DMA), avoids redundant `argmax_vocab_f32` scans on `temp > 0` turns, and removes cold graph-capture stalls on Turn 1 and Split-K tier crossings.

---

## 6. Agent Server Cache Isolation, Prompt-End Checkpoints & WDDM-Aware Auto-Context

- **Decision** (`src/server.rs`, `src/main.rs`):
  - **Lazy `ctx=2048` Side Slot (`chat:side`)**: Routes unrelated short background requests (UI title generation, follow-up suggestions) onto a separate `~0.50 GB` slot so they never evict the primary long-context KV + GDN + MTP prefix cache.
  - **Prompt-End GDN + MTP Checkpoint (`157 MB`)**: Saves GDN + MTP anchor state right after prefill so Turn 2 preserves the cached prompt even if the client re-orders assistant tool-call JSON keys or stops mid-batch on `max_tokens`.
  - **Windows WDDM-Aware Auto-Context**: Omitting `-c` in `--serve` sizes KV cache (8192-aligned, up to 131072) after subtracting desktop WDDM VRAM (`~1.35 GB` unseen by `hipMemGetInfo`), GDN state, scratch, side slot, and `>= 1.5 GiB` free Task Manager headroom (auto-selects `ctx=98304` with vision ON), preventing silent WDDM shared-memory spillover (`~2×` slowdown).
- **Evidence**: Cut multi-turn web-search agent wait times from `28–35 s` down to **`7–16 s`** (`cached=11528`) while sustaining **`114.6 tok/s` (`115` UI)** at `18.8K` context.
