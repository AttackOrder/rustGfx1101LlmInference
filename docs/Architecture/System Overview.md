---
title: System Overview
date: 2026-12-28
tags:
  - architecture
  - overview
  - qwen35
---

# System Overview

`bonsai-gfx1101` is a standalone, zero-C++-host-code Rust inference engine that compiles custom AMD RDNA3 (`gfx1101`) GPU kernels ahead-of-time into a raw HSACO binary and executes **Ternary-Bonsai-2.5-27B** (both text and vision-language inputs) directly via dynamic bindings to AMD's ROCm HIP runtime (`amdhip64_7.dll`).

Back to [[Home]] | Visual map: [[Architecture.canvas]]

---

## What the Software Does

1. **Zero-copy GGUF v3 loading** (`src/gguf.rs`): Memory-maps the 7.49 GB LLM GGUF and optional 931 MB BF16 mmproj GGUF, extracting PrismML Hadamard sign vectors (`prism.hadamard.sign_values`), tokenizer vocabulary/merges, and tensor descriptors.
2. **Parallel `gfx1101` weight repacking** (`src/repack.rs`): Uses `rayon` across all CPU cores to fuse projection matrices (`Q+K+V`, `QKV+Gate`, `Gate+Up`, `Alpha+Beta`) and repack misaligned 34-byte `PQ2_0` blocks into 16-byte-aligned Wave32 tile-major GPU buffers (`~2.3 s` total).
3. **Multimodal image encoding** (`src/vision.rs`): Loads PNG/JPEG/BMP/WebP images, applies Qwen3-VL `smart_resize` (multiples of 32), runs the 27-layer BF16 Vision Transformer + `2×2` spatial merger on `gfx1101` BF16 WMMA units, and produces `5120`-dim visual embeddings directly in VRAM.
4. **Qwen3.5 BPE tokenization & 3D M-RoPE scheduling** (`src/tokenizer.rs`, `src/main.rs`): Formats prompts in Qwen3.5 `<|im_start|>` chat format, expands `<|image_pad|>` into the visual token grid, and computes `(t, h, w)` 3D M-RoPE coordinates.
5. **Hybrid 64-layer inference** (`src/model.rs`, `kernels/bonsai_gfx1101.hip`): Executes 48 Gated DeltaNet recurrent layers and 16 Full Attention layers with fused Fast Walsh-Hadamard Transforms, FP16 KV caches, and HIP Graph capture/replay.
6. **Multi-Token Prediction (MTP) speculative decoding**: Uses `blk.64` (`Q4_0` dense attention drafter) to propose `1–4` draft tokens per step, verifies `[anchor, d_0, ..., d_{k-1}]` in a single batched trunk HIP Graph pass, and rolls back Gated DeltaNet + KV state cleanly on partial acceptance.
7. **OpenAI-compatible HTTP server** (`src/server.rs`): Exposes `/v1/chat/completions`, `/v1/completions`, `/v1/models`, and `/health` over `std::net::TcpListener`, with SSE streaming, exact Qwen3.5 `<think>` + `<tool_call>` parsing, multimodal `image_url` support, and in-place KV + Gated DeltaNet + MTP prefix caching across multi-turn agent loops.
8. **Verification & profiling**: Includes `--self-test` (checks every custom `gfx1101` kernel against CPU FP32 reference to `10^-6`) and `--profile` (microbenchmarks real 27B shapes in µs, GB/s, and TFLOPS).

---

## Repository & Module Map

| File | Role | Key Responsibilities |
|---|---|---|
| `Cargo.toml` | Crate manifest | Minimal deps: `memmap2`, `rayon`, `libloading`, `half`, `image`, `serde`, `serde_json`, `base64` |
| `build.rs` | AOT kernel build | Invokes ROCm `clang++.exe --cuda-device-only --offload-arch=gfx1101 -O3 -ffast-math` to emit `$OUT_DIR/bonsai_gfx1101.hsaco` |
| `kernels/bonsai_gfx1101.hip` | GPU ISA kernels | 22 hand-tuned Wave32 kernels: `PQ2_0` GEMV/WMMA, `Q4_0` GEMV, `BF16` WMMA, FWHT-1024, GDN, FlashAttention, ViT |
| `src/hip.rs` | HIP FFI wrapper | Dynamic `amdhip64_7.dll` loader, RAII `DeviceBuf` / `PinnedBuf` / `HipGraphExec`, kernel launch helpers |
| `src/gguf.rs` | GGUF v3 parser | `mmap`-backed metadata & tensor reader supporting F32 (0), F16 (1), Q4_0 (2), BF16 (30), PQ2_0 (142) |
| `src/repack.rs` | Weight repacker | Branchless 2-bit unshuffle, tile-major `[N/16, nb, 2, 16, 4]` PQ2_0 packing, matrix fusion, Q4_0 SoA |
| `src/model.rs` | LLM engine | `BonsaiModel`, `BonsaiState`, trunk forward pass, HIP Graph decode/verify, `blk.64` MTP draft step |
| `src/vision.rs` | Vision encoder | `VisionEncoder` (`qwen3vl_merger`), smart resize, temporal patch sum, bilinear pos-embd, 27-layer ViT |
| `src/tokenizer.rs` | Tokenizer | Qwen3.5 pre-tokenizer state machine, GPT-2 byte-level BPE, special tokens, chat template |
| `src/sampler.rs` | Sampler | Greedy argmax, temperature, top-k, top-p, min-p, Xorshift64 RNG |
| `src/server.rs` | HTTP server | OpenAI-compatible `/v1/chat/completions` & `/v1/completions`, SSE streaming, `<tool_call>` parser, in-place KV+GDN+MTP prefix cache |
| `src/main.rs` | CLI & driver | Argument parsing, `--serve` launch, prefill chunking, MTP loop, `--self-test`, `--profile`, `--bench` |

---

## Hardcoded Model Geometry

### LLM (`Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf`)
- **Architecture**: `qwen35` (64 trunk layers + 1 MTP layer `blk.64`)
- **Hidden / FFN / Vocab**: `5120` / `17408` / `248320`
- **Full Attention** (every 4th layer: `blk.3, 7, 11, ..., 63` — 16 layers): `24` Q heads, `4` KV heads (6:1 GQA), `head_dim = 256`, Q+gate interleaved (`12288` output), Q/K RMSNorm, IMROPE (`n_rot = 64`, `freq_base = 1e7`, sections `[11, 11, 10, 0]`)
- **Gated DeltaNet** (other 48 layers): `16` K/Q heads × `128`, `48` V heads × `128` (`head_ratio = 3`, tiled mapping `hk = hv % 16`), causal depthwise Conv1D (`k = 4`, `10240` channels), Gated RMSNorm, `gdn_v_grouped = true`
- **Hadamard Basis**: Block size `1024`, normalized Sylvester WHT, explicit `±1` signs for widths `[5120, 6144, 17408]`, inverse transform on `token_embd.weight`

### Vision (`Ternary-Bonsai-2.5-27B-mmproj-BF16.gguf`)
- **Architecture**: `qwen3vl_merger`, `27` ViT blocks, `dim = 1152`, `ffn = 4304`, `16` heads (`head_dim = 72`), `patch_size = 16`, `spatial_merge_size = 2`, LayerNorm (`eps = 1e-6`), GELU, `48×48` learned position embedding grid, no DeepStack layers
- **Merger MLP**: `mm.0` (`4608 -> 4608`, GELU) $\rightarrow$ `mm.2` (`4608 -> 5120`)

---

## Related Notes
- Deep dive on weights & kernels: [[PQ2_0 Quantization & Tile Layout]], [[Hadamard & Fused Kernels]]
- Deep dive on sequence mechanics: [[Hybrid Attention & Gated DeltaNet]], [[MTP Speculative Decoding & HIP Graphs]]
- Engineering rationale & issues: [[Design Decisions]], [[Tradeoffs]], [[Bugs & Known Limitations]]
