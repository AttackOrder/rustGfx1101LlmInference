---
title: Vision Encoder (mmproj-BF16)
date: 2026-12-29
tags:
  - architecture
  - vision
  - mmproj
  - bf16
  - qwen3vl
---

# Vision Encoder (`Ternary-Bonsai-2.5-27B-mmproj-BF16.gguf`)

`src/vision.rs` implements the complete `qwen3vl_merger` Vision Transformer on `gfx1101`, encoding arbitrary PNG/JPEG/BMP/WebP images directly into the LLM's `5120`-dim primal embedding space in VRAM (`~259.6 ms` for a `512×512` image, `~375–395 ms` load time).

In `--serve` mode, **vision is enabled by default**: `src/main.rs` automatically discovers and loads `Ternary-Bonsai-2.5-27B-mmproj-BF16.gguf` from the model directory or current working directory (`--no-vision` opts out to save `~0.93 GB` VRAM, or `--mmproj <path>` overrides the path). OpenAI `image_url` data URLs (`data:image/...;base64,...`) are decoded directly in `src/server.rs`.

Back to [[Home]] | See also: [[System Overview]], [[Hybrid Attention & Gated DeltaNet]]

---

## Pipeline Stages

1. **Smart Resize & Normalization (`VisionEncoder::smart_resize`)**:
   - Rounds width & height to multiples of `patch_size * spatial_merge_size = 16 * 2 = 32`, bounded between `min_pixels = 3136` (`56×56`) and `--max-pixels` (default `768×768 = 589,824`).
   - Resizes via Catmull-Rom bicubic (`image` crate) and normalizes RGB pixels: $p' = (p / 255.0 - 0.5) / 0.5 = p / 127.5 - 1.0$.
2. **Spatial-Merge Patch Extraction (`2×2` Macro-Block Order)**:
   - Extracts `3 × 16 × 16 = 768` pixel values per patch in `(ty, tx, dy, dx)` order so every group of 4 adjacent patches is already contiguous for the final `2×2` spatial merger (`[n_pos, 1152]` $\rightarrow$ `[n_pos/4, 4608]` with zero GPU permute!).
3. **Fused Temporal Patch Embedding + Bilinear Position Embedding**:
   - In GGUF, Qwen3-VL splits its `Conv3D(kt=2)` into two `F32` kernels `v.patch_embd.weight` and `v.patch_embd.weight.1` (`(16, 16, 3, 1152)` each).
   - For still images, both kernels convolve the identical frame and sum — `VisionEncoder::load` pre-sums `w0 + w1` into a single `BF16` `[1152, 768]` matrix once at load time.
   - Learned `48×48` position embeddings (`v.position_embd.weight`) are bilinearly interpolated with `align_corners = true` to `(pw, ph)` in `(ty, tx, dy, dx)` order and preloaded into `x_dev`.
   - One `bf16_gemm_wmma` call computes `patches @ (w0 + w1)^T + patch_bias + pos_embd` in a single fused launch.
4. **27 ViT Transformer Blocks (`v.blk.0 .. v.blk.26`)**:
   - `vit_layernorm_f32`: Full LayerNorm (mean subtraction + variance, `eps = 1e-6`).
   - `bf16_gemm_wmma`: Coalesced LDS-staged 64×64 tile GEMM using native `gfx1101` `__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32` (handles K=1152, 4304, 4608 — all multiples of 16, including `K % 32 == 16` tail for `4304`).
   - `vit_rope_2d_qkv`: 2D Vision RoPE (`16` heads, `head_dim = 72`, `n_dims = 36`, sections `[18, 18]`, `freq_base = 10000.0`): first 18 pairs rotate by patch `y`, next 18 pairs by patch `x`.
   - `vit_attention_f32`: Bidirectional online-softmax multi-head attention (`scale = 1/sqrt(72)`).
   - FFN: `1152 -> 4304` (fused tanh-approx GELU in WMMA epilogue) $\rightarrow$ `4304 -> 1152` (fused residual add).
   - *(All 27 entries of `clip.vision.is_deepstack_layers` are `false` in this model, so no DeepStack branches exist.)*
5. **Post-LayerNorm & 2×2 Spatial Merger**:
   - `v.post_ln` (`1152`) $\rightarrow$ reinterpret `[n_pos, 1152]` as `[n_vis_tokens, 4608]` $\rightarrow$ `mm.0` (`4608 -> 4608`, GELU) $\rightarrow$ `mm.2` (`4608 -> 5120`, BF16).
6. **3D M-RoPE Injection into LLM (Multi-Image Supported)**:
   - In `--serve` mode, supports multiple images in a single message or across multi-turn history: each `<|image_pad|>` between `<|vision_start|>` and `<|vision_end|>` is expanded in exact message order with its own `n_vis_tokens = grid_h * grid_w` GPU vectors via contiguous D2D copies from `encoded_imgs[img_idx].embd_gpu`.
   - Assigns independent 3D M-RoPE coordinates `(p, p + ty, p + tx)` to each image's visual grid, then advances `cur_mrope_pos` by `max(grid_h, grid_w)`.
   - Multimodal turns bypass text-only prefix caching in `src/server.rs` (`!has_images` guard) so visual embeddings never alias text token IDs.
