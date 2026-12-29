---
title: System Overview
date: 2026-12-29
tags:
  - architecture
  - overview
  - qwen35
---

# System Overview

`bonsai-gfx1101` is a standalone, zero-C++-host-code Rust inference engine that compiles **43 custom AMD RDNA 3 (`gfx1101`) GPU kernels** ahead-of-time into a raw HSACO binary (with **0 scratch spills**) and executes **Ternary-Bonsai-2.5-27B** (both text and vision-language inputs) directly via dynamic bindings to AMD's ROCm HIP runtime (`amdhip64_7.dll`).

Back to [[Home]] | Visual map: [[Architecture.canvas]]

---

## What the Software Does

1. **Zero-copy GGUF v3 loading** (`src/gguf.rs`): Memory-maps the 7.49 GB LLM GGUF and optional 931 MB BF16 mmproj GGUF, extracting PrismML Hadamard sign vectors (`prism.hadamard.sign_values`), tokenizer vocabulary/merges, and tensor descriptors.
2. **Parallel `gfx1101` weight repacking** (`src/repack.rs`): Uses `rayon` across all CPU cores to fuse projection matrices (`Q+K+V`, `QKV+Gate`, `Gate+Up`, `Alpha+Beta` as FP16) and repack misaligned 34-byte `PQ2_0` blocks into 16-byte-aligned Wave32 tile-major GPU buffers (`~2.3–2.6 s` total). Splits `blk.64` MTP `Q` (`12288`) and `KV` (`2048`) so KV-only prompt catch-up skips `Q`.
3. **Multimodal image encoding** (`src/vision.rs`): Auto-loaded by default in `--serve` when `Ternary-Bonsai-2.5-27B-mmproj-BF16.gguf` is found (`--no-vision` opts out). Loads PNG/JPEG/BMP/WebP images (CLI path or HTTP `image_url` data URLs), runs Qwen3-VL `smart_resize` (multiples of 32), executes the 27-layer BF16 ViT + `2×2` spatial merger on `gfx1101` BF16 WMMA units (`~260 ms` for 512×512), and writes `5120`-dim visual embeddings directly in VRAM.
4. **Qwen3.5 BPE tokenization & 3D M-RoPE scheduling** (`src/tokenizer.rs`, `src/main.rs`, `src/server.rs`): Formats prompts in Qwen3.5 `<|im_start|>` chat format (including native `<tools>` / `<tool_call>` schemas in `--serve`), expands `<|image_pad|>` into the visual token grid, and computes `(t, h, w)` 3D M-RoPE coordinates.
5. **Hybrid 64-layer inference** (`src/model.rs`, `kernels/bonsai_gfx1101.hip`): Executes 48 Gated DeltaNet recurrent layers (**lossless FP32 SSM state by default** via `--fp32-ssm`, or opt-in factorized FP16 $S = c \cdot U$ via `--fp16-ssm`) and 16 Full Attention layers with fused Fast Walsh-Hadamard Transforms, **head-major SoA Q8_0 KV caches** (enabling 128K context inside 16 GB VRAM), 60-CU-aligned Split-K decode (`sudot4` scalar for `M=1` + 3-barrier software-pipelined WMMA for `M=2..5`), 6-wave FA2 prefill (`M=480` chunks), and HIP Graph capture/replay.
6. **Multi-Token Prediction (MTP) & Prompt-Lookup speculative decoding**: Defaults to **`--mtp 3`** (`--mtp 0..4` / `--no-mtp` / `--lookup 1..4` opt-in). Supports both bit-exact greedy verification (including greedy hybrid 4-gram prompt-lookup) and lossless Leviathan stochastic rejection sampling (`--temp > 0`) with **in-graph GPU `topk32_vocab_f32`**, zero-snapshot double-buffered ping-pong GDN verify + graphed replay, and **88 startup pre-warmed HIP Graphs** (`greedy + topk32`) in `~46 ms` with `0.00 GB` extra GPU VRAM.
7. **OpenAI-compatible agent HTTP server** (`src/server.rs`): Exposes `/v1/chat/completions`, `/v1/completions`, `/v1/models`, and `/health` over `std::net::TcpListener`, with UTF-8-buffered SSE streaming, Qwen3.5 `<think>` + `<tool_call>` XML/JSON parsing with JSON-schema type coercion, multimodal `image_url` data URLs, **Windows WDDM-aware auto-context sizing** (default `ctx=98304` leaving `>= 1.5 GiB` free in Task Manager), **in-place KV + GDN + MTP prefix caching**, **prompt-end GDN checkpointing** (surviving re-ordered tool-call JSON keys or early `max_tokens` cutoffs), and a **lazy `ctx=2048` short-context side slot (`chat:side`)** protecting the primary cache from background UI title/follow-up requests.
8. **Verification & profiling**: Includes `--self-test` (checks `pq2_0_matmul`, `pq2_0_sk3`, `bf16_gemm_wmma` to `< 1e-5` and `topk32_vocab_f32` exact bit match across all 3 paths) and `--profile` (microbenchmarks real 27B shapes, 64-layer verify/prefill breakdown, true 16-layer cold Q8_0 Split-K at 18K/32K/65K, and FA2 prefill).

---

## Repository & Module Map

| File | Role | Key Responsibilities |
|---|---|---|
| `Cargo.toml` | Crate manifest | Minimal deps: `memmap2`, `rayon`, `libloading`, `half`, `image`, `serde`, `serde_json`, `base64` |
| `build.rs` | AOT kernel build | Invokes ROCm `clang++.exe --cuda-device-only --offload-arch=gfx1101 -O3 -ffast-math` to emit `$OUT_DIR/bonsai_gfx1101.hsaco` |
| `kernels/bonsai_gfx1101.hip` | GPU ISA kernels | **43 hand-tuned Wave32 kernels (0 spills)**: `PQ2_0` GEMV/SK3/WMMA, `Q4_0`/`F16` GEMV, `BF16` WMMA, FWHT-1024, fused GDN, SoA Q8_0 Split-K/WMMA/FA2, `topk32_vocab_f32`, ViT |
| `src/hip.rs` | HIP FFI wrapper | Dynamic `amdhip64_7.dll` loader, RAII `DeviceBuf` / `PinnedBuf` / `HipGraphExec`, async H2D/D2H/D2D, graph capture/launch |
| `src/gguf.rs` | GGUF v3 parser | `mmap`-backed metadata & tensor reader supporting F32 (0), F16 (1), Q4_0 (2), BF16 (30), PQ2_0 (142) |
| `src/repack.rs` | Weight repacker | Branchless 2-bit unshuffle, tile-major `[N/16, nb, 2, 16, 4]` PQ2_0 packing, matrix fusion, FP16 `alpha+beta`, split MTP `Q`/`KV` |
| `src/model.rs` | LLM engine | `BonsaiModel`, `BonsaiState`, ping-pong GDN + prompt checkpoints, Split-K tier dispatch, `LogitTail` (`None`/`Argmax`/`TopK32`) HIP Graphs, `prewarm_graphs`, `blk.64` MTP & 4-gram lookup |
| `src/vision.rs` | Vision encoder | `VisionEncoder` (`qwen3vl_merger`), smart resize, pre-summed temporal patch conv, bilinear pos-embd, 27-layer BF16 WMMA ViT |
| `src/tokenizer.rs` | Tokenizer | Qwen3.5 pre-tokenizer state machine, GPT-2 byte-level BPE, special tokens, chat template |
| `src/sampler.rs` | Sampler | Greedy, temperature/top-k/top-p/min-p, GPU top-32 + CPU fallback, Leviathan stochastic speculative rejection sampling |
| `src/server.rs` | HTTP server | OpenAI-compatible `/v1/chat/completions` & `/v1/completions`, UTF-8-safe SSE, `<think>`/`<tool_call>` parser, prefix cache + prompt-end ckpt + `chat:side` slot |
| `src/main.rs` | CLI & driver | Defaults (`--mtp 3`, `--fp32-ssm`, vision auto-load, WDDM-aware auto-ctx), prefill `M=480` chunking, MTP/lookup loop, `--self-test`, `--profile`, `--bench` |

---

## Hardcoded Model Geometry

### LLM (`Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf`)
- **Architecture**: `qwen35` (64 trunk layers + 1 MTP layer `blk.64`)
- **Hidden / FFN / Vocab**: `5120` / `17408` / `248320`
- **Full Attention** (every 4th layer: `blk.3, 7, 11, ..., 63` — 16 layers): `24` Q heads, `4` KV heads (6:1 GQA), `head_dim = 256`, Q+gate interleaved (`12288` output), Q/K RMSNorm, IMROPE (`n_rot = 64`, `freq_base = 1e7`, sections `[11, 11, 10, 0]`), head-major SoA Q8_0 KV cache
- **Gated DeltaNet** (other 48 layers): `16` K/Q heads × `128`, `48` V heads × `128` (`head_ratio = 3`, tiled mapping `hk = hv % 16`), causal depthwise Conv1D (`k = 4`, `10240` channels), Gated RMSNorm, `gdn_v_grouped = true`, lossless FP32 SSM state (default) or factorized FP16 $S = c \cdot U$
- **Hadamard Basis**: Block size `1024`, normalized Sylvester WHT, explicit `±1` signs for widths `[5120, 6144, 17408]`, inverse transform on `token_embd.weight`

### Vision (`Ternary-Bonsai-2.5-27B-mmproj-BF16.gguf`)
- **Architecture**: `qwen3vl_merger`, `27` ViT blocks, `dim = 1152`, `ffn = 4304`, `16` heads (`head_dim = 72`), `patch_size = 16`, `spatial_merge_size = 2`, LayerNorm (`eps = 1e-6`), GELU, `48×48` learned position embedding grid, no DeepStack layers
- **Merger MLP**: `mm.0` (`4608 -> 4608`, GELU) $\rightarrow$ `mm.2` (`4608 -> 5120`)

---

## Related Notes
- Deep dive on weights & kernels: [[PQ2_0 Quantization & Tile Layout]], [[Hadamard & Fused Kernels]]
- Deep dive on sequence mechanics: [[Hybrid Attention & Gated DeltaNet]], [[MTP Speculative Decoding & HIP Graphs]]
- Engineering rationale & issues: [[Design Decisions]], [[Tradeoffs]], [[Bugs & Known Limitations]]
