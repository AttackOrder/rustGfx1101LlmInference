# bonsai-gfx1101

A `gfx1101`-native (AMD RDNA 3 / Radeon RX 7800 XT) LLM & VLM inference engine written in Rust with ahead-of-time compiled HIP Wave32 kernels, built exclusively for:

- `Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf` (7.49 GB — 64-layer hybrid Gated DeltaNet + Full Attention + `blk.64` Q4_0 MTP draft head)
- `Ternary-Bonsai-2.5-27B-mmproj-BF16.gguf` (931 MB — 27-layer BF16 Vision Transformer + 2×2 spatial merger)

No other GGUF models or GPU architectures are supported; every layout, kernel, and buffer is specialized for maximum throughput on `gfx1101`.

---

## Performance (RX 7800 XT, ROCm 7.2)

All benchmarks below were measured on an **AMD Radeon RX 7800 XT (`gfx1101`, 16 GB GDDR6, `624 GB/s` peak)** running ROCm 7.2 on Windows against `Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf` (greedy decoding, HIP Graphs enabled).

For reference, PrismML's ROCm/HIP `llama.cpp` build on Bonsai 2 27B `PQ2_0` measures roughly **`41.9–46.8 tok/s`** for token generation (decode) and **`~316.3 tok/s`** for short prompt processing (prefill), dipping to **`~191–256 tok/s`** during deeper prefills.

### Decode (Token Generation, 128 tokens)

| Workload / Mode | Context | `bonsai-gfx1101` | vs. PrismML `llama.cpp` (`41.9–46.8 tok/s`) | Notes |
| --- | --- | --- | --- | --- |
| Technical Prose (`--no-mtp`) | `48 tok` | **`59.69 tok/s`** | **1.28–1.42×** | Single-token decode (~94% of cold GDDR6 peak) |
| Technical Prose (`--mtp 2`) | `48 tok` | **`78.25 tok/s`** | **1.67–1.87×** | `59.5%` acceptance, `2.19` tok/verify (`--mtp 3`: `76.35 tok/s`) |
| Rust Code (`--no-mtp`) | `52 tok` | **`59.18 tok/s`** | **1.26–1.41×** | Single-token decode (peaks up to `60.07 tok/s`) |
| Rust Code (`--mtp 3`) | `52 tok` | **`90.01 tok/s`** | **1.92–2.15×** | `63.6%` acceptance, `2.91` tok/verify (up to `107.0 tok/s` on repetitive code) |
| Deep-Context Summary (`--no-mtp`) | `2,024 tok` | **`54.51 tok/s`** | **1.16–1.30×** | `-8.7%` vs. short context from 16 Full-Attn KV reads |
| Deep-Context Summary (`--mtp 3`) | `2,024 tok` | **`80.41 tok/s`** | **1.72–1.92×** | `60.9%` acceptance, `2.83` tok/verify |
| Multimodal Vision + Text (`--mtp 3`) | `281 tok` | **`117.98 tok/s`** | **2.52–2.82×** | `512×512` image (`259.6 ms` ViT encode, `92.1%` acceptance) |

### Prefill (Prompt Processing) Scaling

| Prompt Length | `--no-mtp` (Trunk WMMA) | `--mtp 3` (Trunk + `blk.64` Catch-Up) | vs. PrismML `llama.cpp` |
| --- | --- | --- | --- |
| `48–52 tok` *(sub-chunk)* | `161.2–163.4 tok/s` (`298–318 ms`) | `152.6–172.8 tok/s` (`301–315 ms`) | Under-fills `M = 128` WMMA tile |
| `153 tok` | `197.4 tok/s` (`775 ms`) | `194.9 tok/s` (`785 ms`) | 1×128 chunk + 25-tok tail |
| `612 tok` | **`243.1 tok/s`** (`2.52 s`) | `229.1 tok/s` (`2.67 s`) | **~23% slower** than `llama.cpp` peak (`~316.3 tok/s`) |
| `1,224 tok` | `238.1 tok/s` (`5.14 s`) | `230.3 tok/s` (`5.31 s`) | Flat scaling across depth |
| `2,024 tok` | **`241.3 tok/s`** (`8.39 s`) | `233.7 tok/s` (`8.66 s`) | Upper end of `llama.cpp` deep prefill (`~191–256 tok/s`) |
| `2,448 tok` | `238.0 tok/s` (`10.28 s`) | `231.4 tok/s` (`10.58 s`) | Upper end of `llama.cpp` deep prefill (`~191–256 tok/s`) |
| `3,978 tok` (`-c 8192`) | **`235.3 tok/s`** (`16.91 s`) | `225.2 tok/s` (`17.67 s`) | Only `-3.2%` drop from 612 → 3,978 tokens |

- **Cold Load + Tile-Major Repack**: `2.30–2.34 s` (`7.44 GB` VRAM trunk / `7.67 GB` with `blk.64` MTP).
- **Vision Encode (`mmproj-BF16`, 512×512)**: `259.6 ms` (27-layer BF16 WMMA ViT + 2×2 spatial merger).

> **Takeaway:** `bonsai-gfx1101` substantially outperforms `llama.cpp` on **decode** (**1.3–1.4×** single-token, **1.7–2.8×** with MTP) by saturating GDDR6 bandwidth via Wave32 tile-major `PQ2_0` repacking, zero-spill FP16 bit-trick dequantization, and HIP Graph replay. On **short prefill**, its `M = 128` WMMA kernel (`243.1 tok/s`, `~18.7 TFLOPS`) trails `llama.cpp`'s peak (`~316.3 tok/s`) by ~23%, but holds **nearly flat at `235–241 tok/s` out to 4K tokens** — matching or exceeding `llama.cpp`'s deeper-prefill throughput (`~191–256 tok/s`). Enabling `--mtp 3` adds only **~3–6%** prefill overhead for `blk.64` KV catch-up.

---

## Highlights

- **Pure Rust + AOT `gfx1101` HSACO**: `build.rs` compiles `kernels/bonsai_gfx1101.hip` with ROCm `clang++ --offload-arch=gfx1101` into an embedded Wave32 HSACO binary loaded dynamically via `amdhip64_7.dll` (`libloading`). Zero C++ host wrapper, zero AMDGCN scratch spills.
- **Wave32 Tile-Major `PQ2_0` Layout & FP16 Bit-Trick**: Repacks PrismML `block_pq2_0` ternary weights into `[N/16, nb, 2, 16, 4]` on load using Rayon, enabling coalesced 64-bit loads and branchless `0x64006400` FP16 bit-trick dequantization directly into `v_pk_fma_f16` / RDNA 3 `1×2` 8-wave FP16 WMMA.
- **In-Register FWHT-1024 & Kernel Fusion**: Wave32 Fast Walsh-Hadamard Transform fused with RMSNorm, SiLU×Gate, and `gdn_v_grouped` head permutations.
- **Hybrid 48 Gated DeltaNet + 16 Full Attention Trunk**: Single-pass register-resident GDN recurrence, IMROPE (`[11, 11, 10, 0]`), fused Conv1D+SiLU+L2Norm, and FP16 KV cache.
- **Native MTP Speculative Decoding + HIP Graphs**: `blk.64` Q4_0 drafter with `p + 1` RoPE alignment, GDN rollback snapshots, and full decode-step HIP Graph capture/replay using a device-side `kv_pos_dev` pointer.
- **Multimodal BF16 Vision Encoder**: 27-layer BF16 WMMA ViT, temporal patch fusion, bilinear `48×48` positional embedding resize, 2D RoPE, 2×2 spatial merger, and 3D M-RoPE injection.
- **OpenAI-Compatible Agent HTTP Server (`--serve`)**: Zero-async `TcpListener` server exposing `/v1/chat/completions`, `/v1/completions`, `/v1/models`, and `/health`, with SSE streaming, exact Qwen3.5 `<think>` + `<tool_call>` XML/JSON parsing, multimodal `image_url` data URLs, and **in-place KV + Gated DeltaNet + MTP prefix caching** across multi-turn agent loops.

---

## Requirements

- **OS**: Windows (64-bit)
- **GPU**: AMD Radeon `gfx1101` (RDNA 3, e.g., Radeon RX 7800 XT, 16 GB VRAM)
- **ROCm SDK**: AMD ROCm 7.2 for Windows (set `HIP_PATH` or `ROCM_PATH` if not installed in `C:\Program Files\AMD\ROCm\7.2`)
- **Rust**: Rust 1.85+ (`edition = "2024"`)
- **Model Files**: Place `Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf` (and optionally `Ternary-Bonsai-2.5-27B-mmproj-BF16.gguf` for vision) in the repository root, or pass custom paths via `-m` and `--mmproj`.

---

## Build & Usage

```powershell
cargo build --release
```

### Text Generation
```powershell
# Default greedy decode with MTP (2 draft steps) and HIP Graphs
.\target\release\bonsai-gfx1101.exe -p "Explain RDNA3 Wave32 in 3 sentences."

# Higher MTP draft depth (best for structured/code output)
.\target\release\bonsai-gfx1101.exe --mtp 3 --bench -p "Write a Rust ring buffer."

# Disable MTP (single-token decode) or enable thinking mode
.\target\release\bonsai-gfx1101.exe --no-mtp -p "Hello!"
.\target\release\bonsai-gfx1101.exe --think -p "Solve 17 * 23."
```

### Multimodal (Vision + Text)
```powershell
.\target\release\bonsai-gfx1101.exe --image path\to\photo.png --mtp 3 -p "Describe this image in detail."
```

### OpenAI-Compatible HTTP Server (For Agents)
```powershell
# Start server on 127.0.0.1:8080 (default ctx=8192, max_tokens=2048, MTP=2)
.\target\release\bonsai-gfx1101.exe --serve 127.0.0.1:8080 --mtp 3

# With multimodal vision support enabled
.\target\release\bonsai-gfx1101.exe --serve 127.0.0.1:8080 --mtp 3 --mmproj Ternary-Bonsai-2.5-27B-mmproj-BF16.gguf
```
Point any OpenAI-compatible agent harness (Cline, Roo Code, OpenCode, Aider, Python `openai` SDK, etc.) at `http://127.0.0.1:8080/v1` with model `Ternary-Bonsai-2.5-27B`:
- **Endpoints**: `GET /health`, `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/completions`
- **Tool Calling**: Formats `tools` in Ternary-Bonsai-2.5's native Qwen3.5 XML `<tool_call>` template and parses emitted tool calls back into standard OpenAI `tool_calls` (streaming SSE and non-streaming) with JSON-schema type coercion.
- **Prefix Caching**: Reuses KV cache, Gated DeltaNet recurrent states, and MTP KV cache in-place whenever a new turn extends the previous prompt prefix (eliminating reload and history re-prefill between tool steps).

### Verification & Profiling
```powershell
# Verify GPU PQ2_0 GEMV/WMMA, FWHT, and kernel math against CPU references
.\target\release\bonsai-gfx1101.exe --self-test

# Microbenchmark PQ2_0 and BF16 kernels on gfx1101
.\target\release\bonsai-gfx1101.exe --profile
```

### CLI Options

| Flag | Default | Description |
| --- | --- | --- |
| `-m, --model <path>` | `Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf` | Path to the PQ2_0 GGUF model |
| `--mmproj <path>` | `Ternary-Bonsai-2.5-27B-mmproj-BF16.gguf` | Path to the BF16 vision projector (auto-set when `--image` is given) |
| `--image <path>` | — | Input image (`png`, `jpeg`, `bmp`, `webp`) |
| `--max-pixels <N>` | `589824` (`768×768`) | Max resized pixel budget for vision encoding |
| `-p, --prompt <text>` | *(built-in)* | User prompt |
| `--system <text>` | — | Optional system prompt |
| `-n, --max-tokens <N>` | `256` (`2048` server) | Maximum tokens to generate |
| `-c, --ctx-len <N>` | `4096` (`8192` server) | KV cache capacity |
| `--temp <F>` | `0.0` | Sampling temperature (`0.0` = greedy; MTP currently requires greedy) |
| `--top-k`, `--top-p`, `--min-p`, `--seed` | `20`, `0.95`, `0.05`, `42` | Sampling parameters when `--temp > 0` |
| `--mtp <K>` / `--no-mtp` | `2` | MTP speculative draft steps (`0..4`) |
| `--no-graph` | enabled | Disable HIP Graph capture/replay |
| `--think` | off | Enable `<think>` reasoning block |
| `--raw` | off | Send prompt verbatim without chat template |
| `--serve [HOST:PORT]` | `127.0.0.1:8080` | Start OpenAI-compatible HTTP server (`--host` / `--port` also supported) |
| `--self-test` / `--profile` / `--bench` | off | Kernel tests, microbenchmarks, and detailed timing breakdown |

---

## Documentation (Obsidian Vault)

Detailed architecture notes, kernel math, design decisions, tradeoffs, known bugs, and profiling history live in [`docs/`](docs/Home.md), formatted as an Obsidian vault (open the `docs` folder via **Open folder as vault**):

- [`docs/Home.md`](docs/Home.md) — Knowledge base index & pipeline overview
- [`docs/Architecture.canvas`](docs/Architecture.canvas) — Interactive visual architecture canvas
- [`docs/Engineering/Design Decisions.md`](docs/Engineering/Design%20Decisions.md) — Why each architectural and `gfx1101` kernel choice was made
- [`docs/Engineering/Tradeoffs.md`](docs/Engineering/Tradeoffs.md) — Speed vs. generality, VRAM, precision, and long-context tradeoffs
- [`docs/Engineering/Bugs & Known Limitations.md`](docs/Engineering/Bugs%20%26%20Known%20Limitations.md) — Code-referenced audit of known edge cases and limitations
- [`docs/Engineering/Benchmarks & Profiling History.md`](docs/Engineering/Benchmarks%20%26%20Profiling%20History.md) — Optimization log from `46 tok/s` to `118 tok/s`

---

## License

Licensed under the **MIT + NO CLAUDE License (MITNC-1.0)** (`LicenseRef-MITNC-1.0`), a source-available license. See [`LICENSE`](LICENSE) for full terms.
