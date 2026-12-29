# bonsai-gfx1101

A `gfx1101`-native (AMD RDNA 3 / Radeon RX 7800 XT) LLM & VLM inference engine written in Rust with ahead-of-time compiled HIP Wave32 kernels, built exclusively for:

- `Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf` (7.49 GB — 64-layer hybrid Gated DeltaNet + Full Attention + `blk.64` Q4_0 MTP draft head)
- `Ternary-Bonsai-2.5-27B-mmproj-BF16.gguf` (931 MB — 27-layer BF16 Vision Transformer + 2×2 spatial merger)

No other GGUF models or GPU architectures are supported; every layout, kernel, and buffer is specialized for maximum throughput on `gfx1101`.

---

## Performance (RX 7800 XT, ROCm 7.2)

All benchmarks below were measured on an **AMD Radeon RX 7800 XT (`gfx1101`, 16 GB GDDR6, `624 GB/s` peak)** running ROCm 7.2 on Windows against `Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf` (greedy decoding, HIP Graphs enabled).

For reference, PrismML's ROCm/HIP `llama.cpp` build on Bonsai 2 27B `PQ2_0` measures roughly **`41.9–46.8 tok/s`** for token generation (decode) and **`~316.3 tok/s`** for short prompt processing (prefill), dipping to **`~191–256 tok/s`** during deeper prefills.

### Decode (Token Generation)

| Workload / Mode | Context | `bonsai-gfx1101` | vs. PrismML `llama.cpp` (`41.9–46.8 tok/s`) | Notes |
| --- | --- | --- | --- | --- |
| Technical Prose (`--no-mtp`) | `48 tok` | **`66.08–66.38 tok/s`** | **1.41–1.58×** | Single-token decode (`15.13 ms/tok`, `590.9 GB/s` peak GDDR6) |
| Deep Context (`--no-mtp`) | `2,017 tok` | **`62.67–63.07 tok/s`** | **1.34–1.51×** | Split-K GQA 6:1 KV-sharing (SoA Q8_0 KV + `sudot4`) |
| Deep Context (`--no-mtp`) | `3,853 tok` | **`60.15–61.22 tok/s`** | **1.29–1.46×** | Adaptive 60-CU-aligned Split-K (`15 / 30 / 60` splits) |
| Long Context (`--no-mtp`) | `9,989 tok` | **`57.64 tok/s`** | **1.23–1.38×** | Faster at 10K than `llama.cpp` at 48 tok (`17.35 ms/tok`) |
| 30K Context (`--no-mtp`) | `29,950 tok` | **`50.15–51.92 tok/s`** | **1.07–1.24×** | **Faster at 30K than `llama.cpp` at short ctx**; 1/1 needle |
| 65K Context (`--no-mtp`) | `65,388 tok` | **`38.66–40.17 tok/s`** | **0.83–0.96×** | `6.41 ms` true 16-layer cold Split-K (`356.0 GB/s`); 2/2 needles |
| **65K Context (`--mtp 3`)** | **`65,388 tok`** | **`59.15–79.50 tok/s`** | **1.26–1.90×** | **D-split FP16 WMMA Split-K (`12.07 ms` for `M=4`, 2.2× faster!)**; **bit-exact** 2/2 needles |
| **126K Context (`--no-mtp`)** | **`126,520 tok`** | **`30.19 tok/s`** | — | **+39.4%** faster (`21.66 → 30.19 tok/s`); **3/3 multi-needle recall** (`~12.4 GB` VRAM!) |
| Technical Prose (`--mtp 3`) | `48 tok` | **`89.80 tok/s`** | **1.92–2.14×** | **`23.39 ms/verify`** (down from `30.8 ms`; `2.10 tok/v`, bit-exact) |
| Greenfield Rust Code (`--mtp 3`) | `52 tok` | **`143.22 tok/s`** | **3.06–3.42×** | `75.2%` acc, `3.29 tok/v`, **`22.97 ms/verify`** (zero-snapshot GDN + graphed MTP lead) |
| Code Edit (`--mtp 3`, hybrid 4-gram+MTP) | `321 tok` | **`188.03 tok/s`** | **4.02–4.49×** | `84.1%` acc, `4.11 tok/v`, **`21.86 ms/verify`** (bit-exact greedy; up from `166.1 tok/s`) |
| Code Edit (`--no-mtp --lookup 4`) | `321 tok` | **`192.57 tok/s`** | **4.11–4.60×** | Zero-weight n-gram drafting (`80.1%` acc, `4.20 tok/v`, **`21.81 ms/verify`**) |
| Multimodal Vision + Text (`--mtp 3`) | `281 tok` | **`117.98 tok/s`** | **2.52–2.82×** | `512×512` image (`259.6 ms` ViT encode, `92.1%` acceptance) |

### Prefill (Prompt Processing) Scaling (Head-Major Q8_0 KV + 64×128 WMMA + 6-Wave FA2, `M = 480` Chunks)

| Prompt Depth | `--no-mtp` | `--mtp 3` | Notes / vs. PrismML `llama.cpp` |
| --- | --- | --- | --- |
| `48–52 tok` *(sub-chunk)* | `176.2–206.5 tok/s` | `172.8–177.1 tok/s` | Sub-chunk under-fills `M = 480` WMMA chunk |
| `2,017–3,853 tok` *(v7 `M=256`)* | `242.8 tok/s` | `242.5 tok/s` | Previous `18.7 TFLOPS` `64×64` WMMA baseline (`~191–256 tok/s` `llama.cpp`) |
| **`29,950 tok` (`-c 131072`)** | **`481.6 tok/s`** (`62.2 s`) | — | **2.63× faster** than v7 (`182.9 tok/s` / `163.7 s`); **1.52× faster than `llama.cpp` short peak!** |
| **`65,388 tok` (`-c 131072`, cold)** | **`367.6–389.2 tok/s`** (`168.0–177.9 s`) | **`358.2 tok/s`** (`182.5 s`) | **2.85× faster** than v7 (`136.5 tok/s` / `479.0 s`, **>5 min saved!**); 2/2 needle recall |
| `126,520 tok` (`-c 131072`, cold, v7) | `96.2 tok/s` (`1,314.7 s`) | — | Pre-v8 baseline (`3/3` needle recall); v8 `49 TFLOPS` WMMA + `11.8 TFLOPS` FA2 accelerates this ~2.7× |

- **Cold Load + Tile-Major Repack**: `2.27–2.55 s` (`7.37 GB` VRAM trunk / `7.60 GB` with `blk.64` MTP).
- **128K Context VRAM (`-c 131072`)**: `~12.4 GB` (`--no-mtp`) / `~13.3 GB` (`--mtp 3`) out of 16 GB RX 7800 XT VRAM (**0/37 spilling kernels**).
- **Vision Encode (`mmproj-BF16`, 512×512)**: `259.6 ms` (27-layer BF16 WMMA ViT + 2×2 spatial merger).

> **Takeaway:** `bonsai-gfx1101` leads PrismML `llama.cpp` across **both decode and prefill**: **1.4–1.6×** on single-token `--no-mtp` decode (`66.1–66.4 tok/s` short, **`50–52 tok/s` at 30K**, **`38.7–40.2 tok/s` at 65K**, **`30.2 tok/s` at 126.5K**), **1.9–4.0×** with `--mtp 3` (`88.6–166.1 tok/s` short, **`59.2–79.5 tok/s` at 65K** via D-split FP16 WMMA Split-K!), and up to **4.5× (`187.8 tok/s`)** on code edits via `--lookup 4`. On **prefill**, its `64×128` `44–49.8 TFLOPS` PQ2_0 WMMA + 6-wave `11.8 TFLOPS` FA2 + register-tiled GDN prefill hits **`481.6 tok/s` cold at 30K (`62.2 s`)** and **`367.6–389.2 tok/s` cold at 65K (`168–178 s`)** — **2.85× faster** than v7 and faster at 65K than `llama.cpp` at short context!

---

## Highlights

- **Pure Rust + AOT `gfx1101` HSACO**: `build.rs` compiles `kernels/bonsai_gfx1101.hip` with ROCm `clang++ --offload-arch=gfx1101` into an embedded Wave32 HSACO binary loaded dynamically via `amdhip64_7.dll` (`libloading`). Zero C++ host wrapper, zero AMDGCN scratch spills.
- **Wave32 Tile-Major `PQ2_0` Layout & FP16 Bit-Trick**: Repacks PrismML `block_pq2_0` ternary weights into `[N/16, nb, 2, 16, 4]` on load using Rayon, enabling coalesced 64-bit loads and branchless `0x64006400` FP16 bit-trick dequantization directly into `v_pk_fma_f16` / RDNA 3 `1×2` 8-wave FP16 WMMA.
- **In-Register FWHT-1024 & Kernel Fusion**: Wave32 Fast Walsh-Hadamard Transform fused with RMSNorm, SiLU×Gate, and `gdn_v_grouped` head permutations.
- **Hybrid 48 Gated DeltaNet + 16 Full Attention Trunk**: Single-pass register-resident FP16-state GDN recurrence, fused Conv1D + FP16 `ssm_alpha_beta`, IMROPE (`[11, 11, 10, 0]`), **Q8_0 KV cache** (enabling full **128K context (`-c 131072`)** inside 16 GB VRAM), adaptive Split-K GQA 6:1 decode, and zero-spill `< 32 KB` LDS RDNA 3 FP16 WMMA FlashAttention-2 prefill.
- **Native Speculative Decoding + GPU Top-32 + Zero-Snapshot Double-Buffered GDN + HIP Graphs**: `blk.64` Q4_0 drafter with 100% HIP-Graphed `m = 1..=5` lead & chained steps, confidence-gated adaptive MTP depth (`k = 1..4` at `temp > 0`), greedy hybrid 4-gram prompt-lookup + standalone `--lookup`, exact GPU `topk32_vocab_f32` kernel (`256 B` pinned DMA), and zero-snapshot ping-pong `S_before`/`S_after` FP32 GDN verify with graphed Conv1D+GDN replay on rejection.
- **Multimodal BF16 Vision Encoder**: 27-layer BF16 WMMA ViT, temporal patch fusion, bilinear `48×48` positional embedding resize, 2D RoPE, 2×2 spatial merger, and 3D M-RoPE injection.
- **OpenAI-Compatible Agent HTTP Server (`--serve`)**: Zero-async `TcpListener` server exposing `/v1/chat/completions`, `/v1/completions`, `/v1/models`, and `/health`, with SSE streaming, exact Qwen3.5 `<think>` + `<tool_call>` XML/JSON parsing, multimodal `image_url` data URLs, **in-place KV + Gated DeltaNet + MTP prefix caching** across multi-turn agent loops, and a **lazy `ctx=2048` short-context side slot (`chat:side`)** so background title/follow-up calls never evict the primary long-context cache.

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
# Default greedy decode with MTP (3 draft steps) and HIP Graphs
.\target\release\bonsai-gfx1101.exe -p "Explain RDNA3 Wave32 in 3 sentences."

# Benchmark decode/prefill/MTP timings
.\target\release\bonsai-gfx1101.exe --bench -p "Write a Rust ring buffer."

# Opt-in overrides: other MTP depths (--mtp 1/2/4), single-token decode (--no-mtp), or thinking mode
.\target\release\bonsai-gfx1101.exe --no-mtp -p "Hello!"
.\target\release\bonsai-gfx1101.exe --mtp 2 -p "Hello!"
.\target\release\bonsai-gfx1101.exe --think -p "Solve 17 * 23."
```

### Multimodal (Vision + Text)
```powershell
.\target\release\bonsai-gfx1101.exe --image path\to\photo.png -p "Describe this image in detail."
```

### OpenAI-Compatible HTTP Server (For Agents)

Run from **Windows Command Prompt (`cmd`)** in the repository folder:

```bat
rem Start server on 127.0.0.1:8080 (defaults: mtp=3, vision=on, FP32 GDN SSM, auto-sized ctx leaving >=1.5 GiB free in Task Manager)
target\release\bonsai-gfx1101.exe -m Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf --serve 127.0.0.1:8080

rem Explicitly force full 128K context inside 16 GB VRAM
target\release\bonsai-gfx1101.exe -m Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf --serve 127.0.0.1:8080 -c 131072

rem Coding-agent mode without MTP weights: fast ~66 tok/s fallback + 142-192 tok/s prompt-lookup edits
target\release\bonsai-gfx1101.exe -m Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf --serve 127.0.0.1:8080 --no-mtp --lookup 4

rem Disable multimodal vision auto-loading to save ~0.93 GB VRAM
target\release\bonsai-gfx1101.exe -m Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf --serve 127.0.0.1:8080 --no-vision
```
*(In PowerShell, prefix the executable with `.\`, e.g. `.\target\release\bonsai-gfx1101.exe ...`.)*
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
| `--mmproj <path>` | `Ternary-Bonsai-2.5-27B-mmproj-BF16.gguf` | Path to the BF16 vision projector (auto-loaded by `--serve` and `--image` if present) |
| `--no-vision` | off | Opt-out of automatic vision encoder loading in `--serve` mode |
| `--image <path>` | — | Input image (`png`, `jpeg`, `bmp`, `webp`) |
| `--max-pixels <N>` | `589824` (`768×768`) | Max resized pixel budget for vision encoding |
| `-p, --prompt <text>` | *(built-in)* | User prompt |
| `--system <text>` | — | Optional system prompt |
| `-n, --max-tokens <N>` | `256` (`2048` server) | Maximum tokens to generate |
| `-c, --ctx-len <N>` | `4096` (auto up to `131072` server) | KV cache capacity (`--serve` auto-sizes to leave `>= 1.5 GiB` free VRAM in Task Manager incl. WDDM + side slot) |
| `--temp <F>` | `0.0` | Sampling temperature (`0.0` = greedy; `--mtp` and `--lookup` also support lossless rejection sampling for `--temp > 0`) |
| `--top-k`, `--top-p`, `--min-p`, `--seed` | `20`, `0.95`, `0.05`, `42` | Sampling parameters when `--temp > 0` |
| `--mtp <K>` / `--no-mtp` | `3` | MTP speculative draft steps (`0..4`; pass `--mtp 1/2/4` or `--no-mtp` to override) |
| `--lookup [K]` | off | Zero-weight prompt-lookup n-gram drafting (`1..4`, works with `--no-mtp`) |
| `--no-graph` | enabled | Disable HIP Graph capture/replay |
| `--fp32-ssm` / `--fp16-ssm` | `--fp32-ssm` | Lossless FP32 GDN SSM state (default) or opt-in factorized FP16 ($S = c \cdot U$; alias `--fp16-ssdm`) |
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
