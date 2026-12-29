---
title: Bonsai-gfx1101 Knowledge Base
date: 2026-12-28
tags:
  - moc
  - rust
  - gfx1101
  - llm-inference
aliases:
  - Home
  - Index
---

# Bonsai-gfx1101 — Documentation Vault

A specialized, `gfx1101`-native (AMD RDNA3 / Radeon RX 7800 XT) Rust LLM & VLM inference engine built exclusively for:

- `Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf` (7.49 GB, `qwen35` 64-layer hybrid Gated DeltaNet + Full Attention + `blk.64` Q4_0 MTP draft head)
- `Ternary-Bonsai-2.5-27B-mmproj-BF16.gguf` (931 MB, `qwen3vl_merger` 27-layer BF16 Vision Transformer)

> [!abstract] Headline Performance (RX 7800 XT, ROCm 7.2) vs. PrismML `llama.cpp`
> - **Cold Load + 128K VRAM (`-c 131072`)**: `2.27–2.55 s` (`7.37 GB` trunk; **`~12.4 GB` total at 128K** with head-major Q8_0 KV / `~13.3 GB` w/ `--mtp 3`; **0/37 scratch spills**)
> - **Decode — Single-Token (`--no-mtp`)**: ==`66.1–66.4 tok/s`== short · ==`62.7–63.1`== @ 2K · ==`57.6`== @ 10K · ==`50.2–51.9`== @ 30K · ==`38.7–40.2`== @ 65K (`6.41 ms` / `356 GB/s` cold Split-K) · ==`30.2 tok/s`== @ **126.5K** (3/3 needle recall!)
> - **Decode — Speculative (`--mtp 3` / `--lookup 4`)**: ==`88.6`== prose · ==`141.2`== Rust · ==`166.1`== edit (`--mtp 3`, `23.7 ms/v`) · ==`187.8 tok/s`== edit (`--lookup 4`, `22.4 ms/v`) · ==`59.2–79.5 tok/s`== @ **65K** (`--mtp 3`, D-split WMMA Split-K, **bit-exact** 2/2 needles!)
> - **Prefill (`64×128` 49 TFLOPS WMMA + 6-Wave FA2 + Register-Tiled GDN, `M=480`)**: ==`481.6 tok/s`== @ **30K** (`62.2 s`, 2.63×!) · ==`367.6–389.2 tok/s`== @ **65K cold** (`168–178 s`, **2.85×**, >5 min saved!) · ==`358.2 tok/s`== @ **65K `--mtp 3`**
> - **Vision Encode (`mmproj-BF16`, 512×512)**: `259.6 ms`

---

## Navigation

### Architecture & Internals
- [[Architecture.canvas]] — Interactive visual system diagram
- [[System Overview]] — What the engine does, module map, and end-to-end execution flow
- [[PQ2_0 Quantization & Tile Layout]] — PrismML type-142 format, branchless 2-bit unshuffle, `[N/16, nb, 2, 16, 4]` Wave32 layout, and the `0x64006400` FP16 bit-trick
- [[Hadamard & Fused Kernels]] — Block-1024 Sylvester FWHT, `gdn_v_grouped` head permutation, and fused activation kernels
- [[Hybrid Attention & Gated DeltaNet]] — 48 Gated DeltaNet layers + 16 Full Attention layers, IMROPE `[11, 11, 10, 0]`, and recurrent state management
- [[MTP Speculative Decoding & HIP Graphs]] — `blk.64` Q4_0 draft head, `p + 1` RoPE alignment, KV catch-up, GDN rollback, and HIP Graph capture/replay
- [[Vision Encoder (mmproj-BF16)]] — 27-layer BF16 ViT (`qwen3vl_merger`), temporal patch fusion, bilinear pos-embd resize, 2D RoPE, and 3D M-RoPE

### Engineering Analysis
- [[Design Decisions]] — Why every major architectural and kernel choice was made
- [[Tradeoffs]] — Explicit speed vs. generality, precision, VRAM, and maintainability tradeoffs
- [[Bugs & Known Limitations]] — Honest, file-referenced audit of current bugs, edge cases, and missing features
- [[Benchmarks & Profiling History]] — Optimization progression from `46 tok/s` to `118 tok/s` and microarchitectural lessons learned on `gfx1101`

---

## High-Level Pipeline

```mermaid
flowchart LR
    A["GGUF Files (mmap)"] --> B["Rayon Tile-Major Repack"]
    B --> C["RX 7800 XT VRAM (7.67 GB)"]
    D["Image Input (optional)"] --> E["BF16 WMMA ViT (27 layers)"]
    E --> F["2x2 Spatial Merger (5120-d)"]
    G["Prompt Text"] --> H["Qwen3.5 BPE Tokenizer"]
    H --> I["PQ2_0 Embed + Inv FWHT-1024"]
    F --> J["3D M-RoPE Sequence"]
    I --> J
    J --> K["64-Layer Trunk (48 GDN + 16 Full Attn)"]
    K --> L["LM Head (PQ2_0) + GPU Argmax"]
    K -. "h_nextn" .-> M["blk.64 MTP Q4_0 Drafter"]
    M -. "draft tokens d0..dk" .-> K
```
