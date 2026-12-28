---
title: Tradeoffs
date: 2026-12-28
tags:
  - engineering
  - tradeoffs
  - architecture
---

# Engineering Tradeoffs

Because the design mandate prioritized **maximum `gfx1101` speed for exactly two GGUF files**, `bonsai-gfx1101` deliberately makes sharp tradeoffs across generality, memory, precision, and ergonomics.

Back to [[Home]] | See also: [[Design Decisions]], [[Bugs & Known Limitations]]

---

## Summary Matrix

| Axis | Choice Made | Benefit | Cost / Downside |
|---|---|---|---|
| **Model Generality** | Hardcoded `qwen35` 27B + `qwen3vl_merger` geometry | Zero graph-scheduler overhead; fused kernels tailored to exact dims (`5120`, `6144`, `10240`, `17408`) | Cannot run any other model, quantization (e.g. `Q4_K_M`, `PTQ1_0`), or layer count |
| **Hardware Portability** | `--offload-arch=gfx1101` + `amdhip64_7.dll` | Native Wave32 shuffles, `fdot2`, RDNA3 WMMA, HIP Graphs, zero C++ host build issues | Locked to Windows + ROCm 7.x + RDNA3 (`gfx1101`; minor edit for `gfx1100`/`gfx1102`) |
| **Weight Layout** | Load-time CPU repack to `[N/16, nb, 2, 16, 4]` | Up to `589 GB/s` cold GDDR6 & `468 GB/s` M=4 verify from one unified layout | `~2.3 s` startup repack on every invocation (no on-disk repacked cache yet); temporarily allocates host staging Vecs per tensor |
| **Activation Precision** | FP16 (`x_rot_f16`) inputs to `PQ2_0` matmuls, FP32 accumulation | Enables `v_dot2_f32_f16` & FP16 WMMA at 2× bandwidth/ALU vs FP32 | `~1e-3` FP16 rounding after FWHT-1024 vs pure FP32 `llama.cpp`; rare argmax tie-break flips possible |
| **Compiler Math Flags** | `-O3 -ffast-math` in `build.rs` | Fast `__expf`, `__sincosf`, FMA contraction | Non-IEEE strict NaN/Inf handling and slight associativity differences |
| **GDN MTP Rollback** | Full per-token snapshots (`gdn_snap_ssm`, `gdn_snap_conv`) | Simple, O(1) async D2D rollback (`~0.1 ms`), zero recomputation on rejection | Consumes **`755 MB` VRAM** (`48 layers × 5 slots × 3 MB`) when MTP is enabled |
| **KV Cache Precision** | FP16 KV cache (`[max_ctx, 4, 256]`) | Fast coalesced `uint4` loads, zero dequant math in attention | `~70 MB` per 1K context tokens across 17 full-attn layers (~4.56 GB at 64K ctx); limits max context on 16 GB VRAM to ~70–80K without KV quantization |
| **MTP Draft Strategy** | Greedy-only MTP (`--temp 0.0`) with full 248K LM head | Simple verification, exact greedy match, `100–118 tok/s` | Disabled when `--temp > 0`; each draft step runs the full 337 MB `output.weight` (~0.6 ms/step) |
| **ViT Patch Weights** | Pre-summed `w0 + w1` quantized from F32 $\rightarrow$ BF16 | Reuses `bf16_gemm_wmma` (0.1 ms patch embed) | Still images only (cannot take 2-frame video `n_batch == 2`); tiny BF16 rounding on patch conv |
| **Tokenizer & Chat Template** | Hand-written pure-Rust state machine + hardcoded Qwen3.5 template | Zero regex crate bloat, fast compile & execution | Doesn't evaluate arbitrary GGUF Jinja2 templates (tool calls, multi-image, video tags) |
| **Execution Mode** | One-shot CLI binary | Simple, scriptable, clean benchmarking | Pays `2.3 s` weight load/repack per prompt (no interactive REPL or OpenAI-compatible HTTP server yet) |

---

## Detailed Tradeoff Notes

### 1. Memory Bandwidth vs. Compute in MTP Verification (`M = 2..5`)
- For `M = 2..5`, we use `pq2_0_gemv_m2..m5` (interleaved `v_dot2_f32_f16`) rather than `pq2_0_gemm_wmma_m16`.
- **Why**: `pq2_0_gemm_wmma_m16` pads `M = 4` up to a `16`-row WMMA tile (75% wasted compute) and incurred higher VGPR/LDS overhead (`88 GB/s` initially), whereas interleaved `pq2_0_gemv_m4` reaches **`468 GB/s` / `14.1 TFLOPS`**.
- **Tradeoff**: Above `M = 5` (specifically `M = 6..16`), `pq2_0_gemv_m` register pressure would grow linearly with `M`, so `model.rs` switches to `pq2_0_gemm_wmma_m16` for `M = 6..16` and 8-wave `pq2_0_gemm_wmma` for `M > 16`.

### 2. Full Attention Simplicity vs. Long-Context Scaling
- `full_attn_flash` uses one 256-thread block per `(q_head, token)` (`grid = (24, M)`), prioritizing simplicity and zero extra scratch buffers for reductions.
- **Tradeoff**: Great at `ctx < 4K` (where attention is < 2% of step time), but underutilizes 60 CUs at `M = 1` (`24/60 = 40%` CUs) and reads each KV head 6× instead of sharing K/V across the 6 Q heads per KV group. At `32K+` context, Split-K GQA FlashDecoding would be a large win.

### 3. MTP `draft_k` Sweet Spot (`--mtp 2` vs `--mtp 3` vs `--no-mtp`)
- Because verifying `M = 4` takes `~1.2–1.5×` of `M = 1` plus `3 × (~0.9 ms)` for `blk.64` drafting:
  - On **high-predictability** outputs (code, structured lists, image descriptions: `80–100%` acceptance), `--mtp 3` is fastest (**107–118 tok/s**, **1.8–2.0×** over `--no-mtp`).
  - On **high-entropy prose** (~30–40% acceptance, `avg_tokens/verify ≈ 1.8–1.9`), `--no-mtp` (**59–60 tok/s**) can beat `--mtp 3` because drafting + `M=4` verify overhead exceeds the `1.89×` token gain.
  - Defaulting CLI to `--mtp 2` gives a balanced middle ground, with `--mtp 3` best for code/structured tasks and `--no-mtp` best for high-entropy prose.
