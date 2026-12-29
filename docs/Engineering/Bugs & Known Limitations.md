---
title: Bugs & Known Limitations
date: 2026-12-28
tags:
  - engineering
  - bugs
  - limitations
  - audit
---

# Bugs, Edge Cases & Known Limitations

An honest, code-referenced audit of real bugs, subtle edge cases, and unimplemented capabilities currently present in `bonsai-gfx1101`.

Back to [[Home]] | See also: [[Tradeoffs]], [[Design Decisions]]

---

## Confirmed Bugs & Edge Cases

### 1. Empty Prompt Panic (`n_prefill == 0`)
> [!bug] `src/main.rs` (`main`, lines 625 & 662)
> Passing `--raw -p ""` produces `n_prefill == 0`. Both `state.h_nextn.ptr_at((last_chunk_len - 1) * N_EMBD * 4)` and `prefill_positions[n_prefill - 1]` will underflow and panic (`usize` subtraction overflow). Guarding `if n_prefill == 0 { return Err("Prompt tokenized to 0 tokens"); }` fixes this cleanly.

### 2. Context Length Exceeded Causes Hard Panic Instead of Graceful Stop/Error
> [!bug] `src/model.rs` (`forward_trunk_from_x`, `decode_step_m1`, `verify_batch_mtp`, `forward_mtp_step`)
> All four functions assert `state.kv_pos + m <= state.max_ctx` (and `mtp_kv_pos + m <= max_ctx`). If a prompt + image exceeds `--ctx-len` (default `4096`), the binary panics (`panic = "abort"` in release profile) rather than returning a clean `Err` or auto-sizing `max_ctx`.

### 3. MTP Silently Disabled When `temperature > 0`
> [!warning] `src/main.rs` (`main`, line 508)
> `let active_mtp = if model.mtp.is_some() && args.mtp_draft > 0 && args.temperature <= 1e-6 { args.mtp_draft } else { 0 };`
>
> Passing `--temp 0.7 --mtp 3` silently disables MTP (doesn't even log a warning) because stochastic rejection sampling ($u < \min(1, p_{\text{target}}(d) / p_{\text{draft}}(d))$) is not implemented yet.

### 4. Pre-Tokenizer Omits Unicode Combining Marks (`\p{M}`)
> [!bug] `src/tokenizer.rs` (`is_letter`, line 253)
> Qwen3.5's official pre-tokenizer regex matches `[\p{L}\p{M}]+`, whereas `is_letter(c)` uses `c.is_alphabetic()`, which excludes Unicode General Category `M` (combining diacritical marks such as NFD accents). Precomposed UTF-8 (NFC), ASCII, and CJK tokenize identically, but decomposed combining marks split differently from `llama.cpp`.

### 5. Split Multi-Byte UTF-8 Characters During Token Streaming
> [!bug] `src/main.rs` (`emit_token`, lines 641–643)
> `out_lock.write_all(&bytes)` flushes raw BPE byte chunks per token. When a 3- or 4-byte UTF-8 character (e.g. certain emoji or rare CJK characters) spans two BPE tokens, Windows console output may briefly display replacement glyphs (``) if the console decodes each `WriteFile` call independently instead of buffering incomplete UTF-8 sequences until valid.

### 6. MTP Prompt Catch-Up Computes Unused Q+Gate Projections
> [!warning] `src/model.rs` (`forward_mtp_step`, lines 1236–1245)
> Even when `compute_draft_token == false` (KV-only prompt catch-up), `forward_mtp_step` runs the fused `mtp.qkv` (`5120 -> 14336`) projection and computes `Q` (`12288` rows) + `Q` RMSNorm + `Q` IMROPE, then immediately discards `Q`! For long prompts (`> 512` tokens), splitting `K+V` (`2048` rows) from `Q` (`12288` rows) in `blk.64` would cut MTP prompt catch-up time by **~6×**.
>
> Additionally, `q4_0_gemv_batch` loops sequentially over `m = 0..M-1` per row rather than using a tiled GEMM, making large-prompt MTP catch-up noticeably slower (`~50 ms` per 128 tokens) than trunk WMMA prefill.

### 7. One-Shot CLI Mode Still Reloads Per Invocation
> [!note] Resolved in `--serve` mode (`src/server.rs`, `BonsaiState::reset()`)
> `BonsaiState::reset()` and persistent OpenAI HTTP serving (`--serve`) with in-place KV + GDN + MTP prefix caching are now implemented. Standalone one-shot CLI invocations without `--serve` still pay the `~2.3 s` load + repack per run.

---

## Performance & Architectural Limitations

### Full Attention Prefill vs. Decode
- **Location**: `kernels/bonsai_gfx1101.hip` (`full_attn_gqa_splitk` + `full_attn_gqa_splitk_reduce`)
- **Resolved for Decode (`kv_pos >= 256`)**: Decode/verify now uses 16-split GQA 6:1 KV-sharing (`64` workgroups loading each K/V head once into LDS across all 6 Q heads), lifting 4K-context `--no-mtp` decode from `50.31` → `61.22 tok/s`. At ultra-long contexts (`32K+`), adaptive `N_SPLITS` (> 16) could further improve scaling.

### ViT Attention Is Unfused $O(N^2)$ Without FlashAttention Tiling
- **Location**: `kernels/bonsai_gfx1101.hip` (`vit_attention_f32`)
- Also `vit_rope_2d_qkv` launches `block = (36, 1, 1)` (4 active lanes in the 2nd Wave32).
- **Impact**: Fast at `512×512` (`259 ms` total encode) and `768×768`, but scales quadratically if `--max-pixels` is raised significantly (e.g. `1536×1536`).

### $O(L^2)$ BPE Merge Loop
- **Location**: `src/tokenizer.rs` (`encode_ordinary`, lines 166–182)
- Scans all adjacent symbol pairs on every merge iteration with `String` cloning. Instant on normal prompts, slow on pathological huge unspaced tokens (e.g. 50 KB base64 blobs).

### Single Still Image Only & Hardcoded Chat Template
- **Location**: `src/vision.rs`, `src/tokenizer.rs` (`format_chat_prompt`)
- Supports 1 still image per prompt (`--image`), not multi-image prompts or 2-frame video (`n_batch == 2` temporal merge).
- Does not interpret the full GGUF Jinja2 `tokenizer.chat_template` (e.g. `<tool_call>` formatting).

### Windows + ROCm 7.x + `gfx1101` Lock-In
- **Location**: `build.rs`, `src/hip.rs`
- `build.rs` hardcodes `clang++.exe` and `--offload-arch=gfx1101`; `hip.rs` searches Windows DLL names (`amdhip64_7.dll`).

---

## Suggested Next Fixes (Priority Order)

- [ ] Guard `n_prefill == 0` and return graceful `Err` on `ctx_len` overflow
- [ ] Buffer incomplete UTF-8 byte sequences in `emit_token`
- [ ] Split `blk.64` `Q` vs `K+V` projections so KV-only MTP catch-up skips `Q` (6× faster catch-up)
- [x] Implement Split-K GQA-grouped `full_attn_gqa_splitk` for long-context decode speed
- [x] Add OpenAI-compatible HTTP server (`--serve`) with persistent VRAM weights, `BonsaiState::reset()`, `<tool_call>` parsing, and in-place KV + GDN + MTP prefix caching
- [ ] Implement stochastic rejection sampling so MTP works with `--temp > 0`
