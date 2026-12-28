# bonsai-gfx1101

A `gfx1101`-native (AMD RDNA 3 / Radeon RX 7800 XT) LLM & VLM inference engine written in Rust with ahead-of-time compiled HIP Wave32 kernels, built exclusively for:

- `Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf` (7.49 GB — 64-layer hybrid Gated DeltaNet + Full Attention + `blk.64` Q4_0 MTP draft head)
- `Ternary-Bonsai-2.5-27B-mmproj-BF16.gguf` (931 MB — 27-layer BF16 Vision Transformer + 2×2 spatial merger)

No other GGUF models or GPU architectures are supported; every layout, kernel, and buffer is specialized for maximum throughput on `gfx1101`.

---

## Performance (RX 7800 XT, ROCm 7.2)

| Workload | Throughput / Time | Notes |
| --- | --- | --- |
| Cold Load + Tile-Major Repack | `2.27–2.33 s` | `7.44 GB` VRAM trunk (`7.67 GB` with MTP) |
| Single-Token Decode (`--no-mtp`) | **`60.07 tok/s`** | `545–589 GB/s` cold GDDR6 (~94% of hardware peak) |
| Speculative Decode (`--mtp 3`, Code) | **`107.00 tok/s`** | `79.5%` draft acceptance (`3.39` tok/verify) |
| Multimodal Vision + Text (`--image` + `--mtp 3`) | **`117.98 tok/s`** | `259.6 ms` ViT encode, `216.0 tok/s` prefill, `92.1%` acceptance |

---

## Highlights

- **Pure Rust + AOT `gfx1101` HSACO**: `build.rs` compiles `kernels/bonsai_gfx1101.hip` with ROCm `clang++ --offload-arch=gfx1101` into an embedded Wave32 HSACO binary loaded dynamically via `amdhip64_7.dll` (`libloading`). Zero C++ host wrapper, zero AMDGCN scratch spills.
- **Wave32 Tile-Major `PQ2_0` Layout & FP16 Bit-Trick**: Repacks PrismML `block_pq2_0` ternary weights into `[N/16, nb, 2, 16, 4]` on load using Rayon, enabling coalesced 64-bit loads and branchless `0x64006400` FP16 bit-trick dequantization directly into `v_pk_fma_f16` / RDNA 3 `1×2` 8-wave FP16 WMMA.
- **In-Register FWHT-1024 & Kernel Fusion**: Wave32 Fast Walsh-Hadamard Transform fused with RMSNorm, SiLU×Gate, and `gdn_v_grouped` head permutations.
- **Hybrid 48 Gated DeltaNet + 16 Full Attention Trunk**: Single-pass register-resident GDN recurrence, IMROPE (`[11, 11, 10, 0]`), fused Conv1D+SiLU+L2Norm, and FP16 KV cache.
- **Native MTP Speculative Decoding + HIP Graphs**: `blk.64` Q4_0 drafter with `p + 1` RoPE alignment, GDN rollback snapshots, and full decode-step HIP Graph capture/replay using a device-side `kv_pos_dev` pointer.
- **Multimodal BF16 Vision Encoder**: 27-layer BF16 WMMA ViT, temporal patch fusion, bilinear `48×48` positional embedding resize, 2D RoPE, 2×2 spatial merger, and 3D M-RoPE injection.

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
| `-n, --max-tokens <N>` | `256` | Maximum tokens to generate |
| `-c, --ctx-len <N>` | `4096` | KV cache capacity |
| `--temp <F>` | `0.0` | Sampling temperature (`0.0` = greedy; MTP currently requires greedy) |
| `--top-k`, `--top-p`, `--min-p`, `--seed` | `20`, `0.95`, `0.05`, `42` | Sampling parameters when `--temp > 0` |
| `--mtp <K>` / `--no-mtp` | `2` | MTP speculative draft steps (`0..4`) |
| `--no-graph` | enabled | Disable HIP Graph capture/replay |
| `--think` | off | Enable `<think>` reasoning block |
| `--raw` | off | Send prompt verbatim without chat template |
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
