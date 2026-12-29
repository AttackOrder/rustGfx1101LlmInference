---
title: Bugs & Known Limitations
date: 2026-12-29
tags:
  - engineering
  - bugs
  - limitations
  - audit
---

# Bugs, Edge Cases & Known Limitations

An honest, code-referenced audit of remaining bugs, architectural limitations, and previously reported issues that have now been resolved in `bonsai-gfx1101`.

Back to [[Home]] | See also: [[Tradeoffs]], [[Design Decisions]]

---

## Remaining Open Bugs & Edge Cases

### 1. CLI Empty-Prompt Panic (`n_prefill == 0`)
> [!bug] `src/main.rs` (`main`, line 1214)
> Passing `--raw -p ""` in CLI mode produces `n_prefill == 0` (`last_chunk_len == 0`). With MTP enabled (now default `--mtp 3`), `state.h_nextn.ptr_at((last_chunk_len - 1) * N_EMBD * 4)` underflows and panics. *(Note: `--serve` in `src/server.rs` already rejects empty `messages` with HTTP 400.)*

### 2. CLI Context-Length Overflow Asserts Instead of Clean Error
> [!bug] `src/model.rs` (`forward_trunk_from_x`, `decode_step_m1`, `verify_batch_mtp`, `forward_mtp_step`)
> All four functions assert `state.kv_pos + m <= state.max_ctx` (and `mtp_kv_pos + m <= max_ctx`). In `--serve` mode, `src/server.rs` checks `prompt_tokens.len() >= state.max_ctx` upfront and returns HTTP `400`, but in one-shot CLI mode a prompt + image exceeding `-c` (CLI default `4096`) hits a hard abort panic instead of returning `Err`.

### 3. Pre-Tokenizer Omits Unicode Combining Marks (`\p{M}`)
> [!bug] `src/tokenizer.rs` (`is_letter`, line 265)
> Qwen3.5's official pre-tokenizer regex matches `[\p{L}\p{M}]+`, whereas `is_letter(c)` uses `c.is_alphabetic()`, which excludes Unicode General Category `M` (combining diacritical marks such as NFD accents). Precomposed UTF-8 (NFC), ASCII, and CJK tokenize identically, but decomposed combining marks split differently from `llama.cpp`.

### 4. Split Multi-Byte UTF-8 Characters in CLI Streaming
> [!bug] `src/main.rs` (`emit_token`, line 1224)
> `out_lock.write_all(&bytes)` flushes raw BPE byte chunks per token in CLI mode. When a 3- or 4-byte UTF-8 sequence spans two BPE tokens, Windows console output may briefly show replacement glyphs. *(Note: `--serve` mode already solves this cleanly via `Utf8StreamBuf` before emitting SSE chunks.)*

### 5. `q4_0_gemv_batch` in MTP Long-Prompt Catch-Up Is Not Tiled GEMM
> [!warning] `kernels/bonsai_gfx1101.hip` (`q4_0_gemv_batch`)
> While `blk.64` `q_proj` (`12288`) and `kv_proj` (`2048`) are now split (so KV-only prompt catch-up skips `q_proj` completely), `eh_proj` (`10240 -> 5120`) and `kv_proj` (`5120 -> 2048`) still use `q4_0_gemv_batch` looping sequentially over `m = 0..M-1` per row rather than a tiled Q4_0 WMMA GEMM. At 65K context this adds only `~2.6%` to total prefill time (`367.6` vs `358.2 tok/s`), so it is minor.

---

## Architectural Limitations

### Single-Request Synchronous Server (`src/server.rs`)
- `std::net::TcpListener` handles one active generation at a time (plus the lazy `ctx=2048` side slot to protect primary prefix cache from sequential background UI calls). There is no continuous batching across simultaneous multi-user streams.

### ViT Attention Is Unfused $O(N^2)$ (`kernels/bonsai_gfx1101.hip`)
- `vit_attention_f32` is unfused $O(N^2)$ and `vit_rope_2d_qkv` launches `block = (36, 1, 1)` (4 active lanes in the 2nd Wave32). Fast at default `512×512` (`259.6 ms`) and `768×768`, but scales quadratically if `--max-pixels` is raised much higher.

### $O(L^2)$ BPE Merge Loop (`src/tokenizer.rs`)
- `encode_ordinary` scans all adjacent symbol pairs on every merge iteration with `String` cloning — instant on normal text/code, slow on pathological single multi-kilobyte unspaced blobs (e.g. raw base64 text).

### Still Images Only (No 2-Frame Video) & Hardcoded Qwen3.5 Templates
- Supports multiple still images per request and across multi-turn chat history in `--serve` (`image_url` data URLs or file paths), and 1 image in one-shot CLI (`--image`), but not 2-frame video (`n_batch == 2`).
- Does not interpret arbitrary GGUF Jinja2 templates; uses exact hardcoded Qwen3.5 chat + XML `<tool_call>` templates (`src/server.rs`).

### Windows + ROCm 7.x + `gfx1101` Lock-In
- `build.rs` invokes `clang++.exe --offload-arch=gfx1101` and `src/hip.rs` loads `amdhip64_7.dll`.

---

## Previously Reported Issues — Now Resolved

- [x] **MTP disabled when `temperature > 0`** → Resolved via lossless Leviathan stochastic rejection sampling (`src/sampler.rs`), in-graph GPU `topk32_vocab_f32`, and full-logit CPU fallback (`top_k == 0 || top_k > 32`).
- [x] **MTP prompt catch-up computes unused Q+Gate** → Resolved by splitting `mtp.q_proj` (`12288`) and `mtp.kv_proj` (`2048`) with `full_attn_kvwrite_only` + `full_attn_qnorm_imrope_only`.
- [x] **Full attention lacks Split-K / GQA sharing / long-context scaling** → Resolved with head-major SoA Q8_0 KV, 60-CU-aligned `15/30/60` splits, `sudot4`+DPP scalar Split-K (`408.7 GB/s`), 3-barrier software-pipelined WMMA Split-K (`335–373 GB/s`, `splits=30`), and 6-wave FA2 prefill (`13 TFLOPS`).
- [x] **No OpenAI HTTP server / no `<tool_call>` support / reload per turn** → Resolved in `src/server.rs` with persistent VRAM, Qwen3.5 `<tool_call>` + `<think>` SSE streaming, prefix caching, prompt-end GDN checkpoints, and `ctx=2048` side-slot cache protection.
- [x] **755 MB VRAM spent on 5× GDN snapshots** → Resolved by zero-snapshot double-buffered ping-pong FP32 GDN + graphed `graph_gdn_replay` (freed `~590 MB` VRAM).
- [x] **128K context exceeded 16 GB VRAM / WDDM spillover** → Resolved via head-major SoA Q8_0 KV (`-c 131072` fits in 16 GB with 3/3 needles) + WDDM-aware server auto-context (`ctx=98304` leaving `>= 1.5 GiB` free in Task Manager).

## Remaining Cleanup Checklist
- [ ] Guard `n_prefill == 0` and return graceful `Err` on CLI `ctx_len` overflow in `src/main.rs`
- [ ] Reuse `Utf8StreamBuf` in CLI `emit_token` (`src/main.rs`)
- [ ] Include Unicode `\p{M}` combining marks in `src/tokenizer.rs` `is_letter`
