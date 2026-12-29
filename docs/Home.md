---
title: Bonsai-gfx1101 Knowledge Base
date: 2026-12-29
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

A specialized, `gfx1101`-native (AMD RDNA 3 / Radeon RX 7800 XT) Rust LLM & VLM inference engine built exclusively for:

- `Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf` (7.49 GB, `qwen35` 64-layer hybrid Gated DeltaNet + Full Attention + `blk.64` Q4_0 MTP draft head)
- `Ternary-Bonsai-2.5-27B-mmproj-BF16.gguf` (931 MB, `qwen3vl_merger` 27-layer BF16 Vision Transformer — auto-loaded by default in `--serve`)

> [!abstract] Headline Performance (RX 7800 XT, ROCm 7.2, Default `--mtp 3` + `--fp32-ssm`)
> - **Cold Load + Graph Pre-Warm**: `2.32–2.64 s` repack (`7.60 GB` w/ MTP) + `~385 ms` auto-loaded vision + **`88` pre-warmed HIP Graphs (`greedy + topk32`) in `44–55 ms`** (`0.00 GB` extra GPU VRAM; **0/43 spilling kernels**)
> - **VRAM & Auto-Context (`--serve`)**: Auto-selects `ctx=98304` (`96K`) with vision + FP32 GDN + MTP (`13.37 GB` used, `3.79 GB` free HIP VRAM / `>= 1.5 GiB` free in Task Manager incl. `ctx=2048` side slot); `-c 131072` fits full 128K in 16 GB VRAM
> - **Decode — Single-Token (`--no-mtp`)**: ==`66.2–66.8 tok/s`== short · ==`62.1`== @ 500 · ==`57.2–57.6`== @ 10K · ==`50.2–51.9`== @ 30K · ==`38.7–47.3`== @ 65K (`5.58 ms` / `408.7 GB/s` cold Split-K) · ==`30.2 tok/s`== @ **126.5K** (3/3 needles)
> - **Decode — Default `--mtp 3` / `--lookup 4`**: ==`89.8`== greedy prose · ==`96.3`== `temp=0.7` prose · ==`142.3–151.7`== Rust · ==`139.2–175.7`== live agent tool calls (`4.4K–11.5K`) · ==`114.6 tok/s`== (`115` UI) live 18.8K web summary · ==`188.6`== code edit (`--mtp 3`, `21.8 ms/v`) · ==`192.7 tok/s`== code edit (`--lookup 4`) · ==`6.27 ms` (`363.8 GB/s`)== 16-layer cold 65K WMMA Split-K
> - **Prefill (`64×128` 46–51 TFLOPS WMMA + 6-Wave `13 TFLOPS` FA2, `M=480`)**: ==`626.7 tok/s`== @ 511 · ==`667–670 tok/s`== @ 4.4K · ==`601–604 tok/s`== @ 10K–11.5K · ==`578 tok/s`== @ 18.6K · ==`489 tok/s`== @ 31K · ==`368–434 tok/s`== @ 65K–66K cold
> - **Vision Encode (`mmproj-BF16`, 512×512)**: `259.6 ms`

---

## Navigation

### Architecture & Internals
- [[Architecture.canvas]] — Interactive visual system diagram
- [[System Overview]] — What the engine does, 12-file module map, defaults, and HTTP server architecture
- [[PQ2_0 Quantization & Tile Layout]] — PrismML type-142 format, branchless 2-bit unshuffle, `[N/16, nb, 2, 16, 4]` Wave32 layout, SMEM-`x` GEMV, Split-K=3 `ffn_down`, and `64×128` WMMA
- [[Hadamard & Fused Kernels]] — Block-1024 Sylvester FWHT, `gdn_v_grouped` head permutation, fused GDN Conv1D+AlphaBeta, and full 43-kernel catalog
- [[Hybrid Attention & Gated DeltaNet]] — 48 Gated DeltaNet layers (default FP32 + opt-in factorized FP16 $S=c \cdot U$, ping-pong double buffering), 16 Full Attention layers (head-major SoA Q8_0 KV, `sudot4` scalar Split-K, 3-barrier pipelined WMMA Split-K, 6-wave FA2)
- [[MTP Speculative Decoding & HIP Graphs]] — Default `--mtp 3` `blk.64` Q4_0 drafter, Leviathan rejection sampling + in-graph GPU `topk32_vocab_f32`, greedy hybrid 4-gram lookup, ping-pong GDN replay, and 88 pre-warmed HIP Graphs
- [[Vision Encoder (mmproj-BF16)]] — 27-layer BF16 ViT (`qwen3vl_merger`), temporal patch fusion, bilinear pos-embd resize, 2D RoPE, 3D M-RoPE, and auto-loading in `--serve`

### Engineering Analysis
- [[Design Decisions]] — Why every major architectural and `gfx1101` kernel choice was made
- [[Tradeoffs]] — Explicit speed vs. generality, precision, VRAM, and maintainability tradeoffs
- [[Bugs & Known Limitations]] — Code-referenced audit of remaining bugs, resolved issues, and limitations
- [[Benchmarks & Profiling History]] — Optimization progression from `46 tok/s` to `192.7 tok/s` (`115 tok/s` live at 18.8K) and microarchitectural lessons learned on `gfx1101`

---

## High-Level Pipeline

```mermaid
flowchart LR
    A["GGUF Files (mmap)"] --> B["Rayon Tile-Major Repack"]
    B --> C["RX 7800 XT VRAM (7.60 GB + 0.93 GB ViT)"]
    D["Image Input (CLI / SSE data URL)"] --> E["BF16 WMMA ViT (27 layers)"]
    E --> F["2x2 Spatial Merger (5120-d)"]
    G["Prompt / OpenAI HTTP Server"] --> H["Qwen3.5 BPE + Tool Parser"]
    H --> I["PQ2_0 Embed + Inv FWHT-1024"]
    F --> J["3D M-RoPE + Prefix Cache / Side Slot"]
    I --> J
    J --> K["64-Layer Trunk (48 FP32 GDN + 16 Q8_0 Full Attn)"]
    K --> L["LM Head + In-Graph Argmax / TopK32"]
    K -. "h_nextn" .-> M["blk.64 MTP Drafter (MTP=3 default) / 4-Gram Lookup"]
    M -. "draft tokens d0..dk" .-> K
```
