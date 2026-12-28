//! Ternary-Bonsai-2.5-27B-mmproj-BF16.gguf (`qwen3vl_merger`) GPU Vision Encoder on gfx1101.

#![allow(dead_code)]

use crate::gguf::{GGML_TYPE_BF16, GgufFile};
use crate::hip::{DeviceBuf, HipContext, arg_ptr};
use crate::repack::upload_f32;
use image::imageops::FilterType;
use std::path::Path;
use std::ptr;

pub const VIT_DIM: usize = 1152;
pub const VIT_FFN: usize = 4304;
pub const VIT_HEADS: usize = 16;
pub const VIT_HEAD_DIM: usize = 72;
pub const VIT_LAYERS: usize = 27;
pub const VIT_PATCH_SIZE: usize = 16;
pub const VIT_MERGE: usize = 2;
pub const VIT_EPS: f32 = 1e-6;
pub const VIT_POS_GRID: usize = 48; // 48 * 48 = 2304
pub const LLM_DIM: usize = 5120;

struct VitLayer {
    ln1_w: DeviceBuf,
    ln1_b: DeviceBuf,
    qkv_w: DeviceBuf,      // [3456, 1152] bf16
    qkv_b: DeviceBuf,      // [3456] f32
    attn_out_w: DeviceBuf, // [1152, 1152] bf16
    attn_out_b: DeviceBuf, // [1152] f32
    ln2_w: DeviceBuf,
    ln2_b: DeviceBuf,
    ffn_up_w: DeviceBuf,   // [4304, 1152] bf16
    ffn_up_b: DeviceBuf,   // [4304] f32
    ffn_down_w: DeviceBuf, // [1152, 4304] bf16
    ffn_down_b: DeviceBuf, // [1152] f32
}

pub struct VisionEncoder {
    patch_w_bf16: DeviceBuf, // [1152, 768] bf16 = bf16(patch_embd.weight + patch_embd.weight.1)
    patch_bias: DeviceBuf,   // [1152] f32
    pos_embd_host: Vec<f32>, // [2304, 1152] f32 on host for fast dynamic bilinear resize
    layers: Vec<VitLayer>,   // 27 layers
    post_ln_w: DeviceBuf,    // [1152] f32
    post_ln_b: DeviceBuf,    // [1152] f32
    mm0_w: DeviceBuf,        // [4608, 4608] bf16
    mm0_b: DeviceBuf,        // [4608] f32
    mm2_w: DeviceBuf,        // [5120, 4608] bf16
    mm2_b: DeviceBuf,        // [5120] f32
}

pub struct EncodedImage {
    pub embd_gpu: DeviceBuf, // [n_vis_tokens, 5120] f32
    pub n_vis_tokens: usize,
    pub grid_h: usize,       // ph / 2 (merged height)
    pub grid_w: usize,       // pw / 2 (merged width)
}

fn upload_bf16(hip: &HipContext, gguf: &GgufFile, name: &str) -> Result<DeviceBuf, String> {
    let info = gguf.tensor_info(name)?;
    if info.ggml_type != GGML_TYPE_BF16 {
        return Err(format!("Expected BF16 (30) for '{name}', got {}", info.ggml_type));
    }
    let raw = gguf.tensor_bytes(name)?;
    let buf = hip.alloc(raw.len())?;
    hip.upload(&buf, raw)?;
    Ok(buf)
}

#[inline]
fn f32_to_bf16(f: f32) -> u16 {
    let u = f.to_bits();
    let round = 0x7FFFu32 + ((u >> 16) & 1);
    ((u.wrapping_add(round)) >> 16) as u16
}

impl VisionEncoder {
    pub fn load<P: AsRef<Path>>(hip: &HipContext, mmproj_path: P) -> Result<Self, String> {
        let gguf = GgufFile::open(mmproj_path)?;

        // Fuse v.patch_embd.weight + v.patch_embd.weight.1 for still images -> BF16 [1152, 768]
        let w0 = gguf.tensor_f32("v.patch_embd.weight")?;
        let w1 = gguf.tensor_f32("v.patch_embd.weight.1")?;
        assert_eq!(w0.len(), VIT_DIM * 3 * VIT_PATCH_SIZE * VIT_PATCH_SIZE);
        assert_eq!(w1.len(), w0.len());
        let w_sum_bf16: Vec<u16> = w0
            .iter()
            .zip(w1.iter())
            .map(|(&a, &b)| f32_to_bf16(a + b))
            .collect();
        let patch_w_bf16 = hip.alloc(w_sum_bf16.len() * 2)?;
        hip.upload(&patch_w_bf16, &w_sum_bf16)?;

        let patch_bias = upload_f32(hip, &gguf, "v.patch_embd.bias")?;
        let pos_embd_host = gguf.tensor_f32("v.position_embd.weight")?;
        assert_eq!(pos_embd_host.len(), VIT_POS_GRID * VIT_POS_GRID * VIT_DIM);

        let mut layers = Vec::with_capacity(VIT_LAYERS);
        for il in 0..VIT_LAYERS {
            let p = |s: &str| format!("v.blk.{il}.{s}");
            layers.push(VitLayer {
                ln1_w: upload_f32(hip, &gguf, &p("ln1.weight"))?,
                ln1_b: upload_f32(hip, &gguf, &p("ln1.bias"))?,
                qkv_w: upload_bf16(hip, &gguf, &p("attn_qkv.weight"))?,
                qkv_b: upload_f32(hip, &gguf, &p("attn_qkv.bias"))?,
                attn_out_w: upload_bf16(hip, &gguf, &p("attn_out.weight"))?,
                attn_out_b: upload_f32(hip, &gguf, &p("attn_out.bias"))?,
                ln2_w: upload_f32(hip, &gguf, &p("ln2.weight"))?,
                ln2_b: upload_f32(hip, &gguf, &p("ln2.bias"))?,
                ffn_up_w: upload_bf16(hip, &gguf, &p("ffn_up.weight"))?,
                ffn_up_b: upload_f32(hip, &gguf, &p("ffn_up.bias"))?,
                ffn_down_w: upload_bf16(hip, &gguf, &p("ffn_down.weight"))?,
                ffn_down_b: upload_f32(hip, &gguf, &p("ffn_down.bias"))?,
            });
        }

        let post_ln_w = upload_f32(hip, &gguf, "v.post_ln.weight")?;
        let post_ln_b = upload_f32(hip, &gguf, "v.post_ln.bias")?;
        let mm0_w = upload_bf16(hip, &gguf, "mm.0.weight")?;
        let mm0_b = upload_f32(hip, &gguf, "mm.0.bias")?;
        let mm2_w = upload_bf16(hip, &gguf, "mm.2.weight")?;
        let mm2_b = upload_f32(hip, &gguf, "mm.2.bias")?;

        Ok(Self {
            patch_w_bf16,
            patch_bias,
            pos_embd_host,
            layers,
            post_ln_w,
            post_ln_b,
            mm0_w,
            mm0_b,
            mm2_w,
            mm2_b,
        })
    }

    /// Qwen3-VL smart_resize: rounds image dimensions to multiples of 32 (patch_size * merge),
    /// clamping pixel count between min_pixels and max_pixels.
    pub fn smart_resize(w: u32, h: u32, min_pixels: usize, max_pixels: usize) -> (u32, u32) {
        let factor = (VIT_PATCH_SIZE * VIT_MERGE) as f64; // 32.0
        let mut h_bar = ((h as f64 / factor).round() * factor) as usize;
        let mut w_bar = ((w as f64 / factor).round() * factor) as usize;
        if h_bar * w_bar > max_pixels {
            let beta = ((h as f64 * w as f64) / max_pixels as f64).sqrt();
            h_bar = ((h as f64 / beta / factor).floor() * factor) as usize;
            w_bar = ((w as f64 / beta / factor).floor() * factor) as usize;
        } else if h_bar * w_bar < min_pixels {
            let beta = (min_pixels as f64 / (h as f64 * w as f64)).sqrt();
            h_bar = ((h as f64 * beta / factor).ceil() * factor) as usize;
            w_bar = ((w as f64 * beta / factor).ceil() * factor) as usize;
        }
        let f = VIT_PATCH_SIZE * VIT_MERGE;
        (w_bar.max(f) as u32, h_bar.max(f) as u32)
    }

    /// Load, preprocess, and encode an image file on gfx1101 -> `[n_vis_tokens, 5120]` F32 on GPU.
    pub fn encode_image<P: AsRef<Path>>(
        &self,
        hip: &HipContext,
        img_path: P,
        max_pixels: usize,
    ) -> Result<EncodedImage, String> {
        let img = image::open(img_path.as_ref())
            .map_err(|e| format!("Failed to open image {}: {e}", img_path.as_ref().display()))?;
        self.encode_dynamic_image(hip, img, max_pixels)
    }

    /// Decode, preprocess, and encode in-memory image bytes (e.g. from OpenAI data URLs).
    pub fn encode_image_bytes(
        &self,
        hip: &HipContext,
        bytes: &[u8],
        max_pixels: usize,
    ) -> Result<EncodedImage, String> {
        let img = image::load_from_memory(bytes)
            .map_err(|e| format!("Failed to decode image bytes: {e}"))?;
        self.encode_dynamic_image(hip, img, max_pixels)
    }

    fn encode_dynamic_image(
        &self,
        hip: &HipContext,
        img: image::DynamicImage,
        max_pixels: usize,
    ) -> Result<EncodedImage, String> {
        let (orig_w, orig_h) = (img.width(), img.height());
        let (target_w, target_h) = Self::smart_resize(orig_w, orig_h, 56 * 56, max_pixels);
        let rgb = img
            .resize_exact(target_w, target_h, FilterType::CatmullRom)
            .to_rgb8();

        let pw = (target_w as usize) / VIT_PATCH_SIZE;
        let ph = (target_h as usize) / VIT_PATCH_SIZE;
        let n_pos = pw * ph;
        let grid_w = pw / VIT_MERGE;
        let grid_h = ph / VIT_MERGE;
        let n_vis_tokens = grid_w * grid_h;

        // 1. Extract patches in 2x2 spatial-merge order: (ty, tx, dy, dx)
        //    Each patch is [3, 16, 16] = 768 floats normalized: (px/255 - 0.5)/0.5 = px/127.5 - 1.0
        let mut patches_host = vec![0.0f32; n_pos * 768];
        let mut pos_yx_host = vec![0i32; n_pos * 2];
        let mut pos_embd_resized = vec![0.0f32; n_pos * VIT_DIM];

        let mut p_idx = 0usize;
        for ty in 0..grid_h {
            for tx in 0..grid_w {
                for dy in 0..VIT_MERGE {
                    for dx in 0..VIT_MERGE {
                        let py = ty * VIT_MERGE + dy;
                        let px = tx * VIT_MERGE + dx;
                        pos_yx_host[p_idx * 2] = py as i32;
                        pos_yx_host[p_idx * 2 + 1] = px as i32;

                        // Extract 3x16x16 patch
                        let dst = &mut patches_host[p_idx * 768..(p_idx + 1) * 768];
                        for ky in 0..VIT_PATCH_SIZE {
                            let img_y = (py * VIT_PATCH_SIZE + ky) as u32;
                            for kx in 0..VIT_PATCH_SIZE {
                                let img_x = (px * VIT_PATCH_SIZE + kx) as u32;
                                let pix = rgb.get_pixel(img_x, img_y).0;
                                let idx_hw = ky * VIT_PATCH_SIZE + kx;
                                dst[0 * 256 + idx_hw] = pix[0] as f32 * (1.0 / 127.5) - 1.0;
                                dst[1 * 256 + idx_hw] = pix[1] as f32 * (1.0 / 127.5) - 1.0;
                                dst[2 * 256 + idx_hw] = pix[2] as f32 * (1.0 / 127.5) - 1.0;
                            }
                        }

                        // Bilinear interpolate learned 48x48 pos_embd (align_corners = true)
                        let fy = if ph > 1 {
                            py as f32 * (VIT_POS_GRID - 1) as f32 / (ph - 1) as f32
                        } else {
                            0.0
                        };
                        let fx = if pw > 1 {
                            px as f32 * (VIT_POS_GRID - 1) as f32 / (pw - 1) as f32
                        } else {
                            0.0
                        };
                        let y0 = (fy.floor() as usize).min(VIT_POS_GRID - 1);
                        let x0 = (fx.floor() as usize).min(VIT_POS_GRID - 1);
                        let y1 = (y0 + 1).min(VIT_POS_GRID - 1);
                        let x1 = (x0 + 1).min(VIT_POS_GRID - 1);
                        let wy = fy - y0 as f32;
                        let wx = fx - x0 as f32;

                        let w00 = (1.0 - wy) * (1.0 - wx);
                        let w01 = (1.0 - wy) * wx;
                        let w10 = wy * (1.0 - wx);
                        let w11 = wy * wx;

                        let r00 = &self.pos_embd_host[(y0 * VIT_POS_GRID + x0) * VIT_DIM..];
                        let r01 = &self.pos_embd_host[(y0 * VIT_POS_GRID + x1) * VIT_DIM..];
                        let r10 = &self.pos_embd_host[(y1 * VIT_POS_GRID + x0) * VIT_DIM..];
                        let r11 = &self.pos_embd_host[(y1 * VIT_POS_GRID + x1) * VIT_DIM..];
                        let pe_dst = &mut pos_embd_resized[p_idx * VIT_DIM..(p_idx + 1) * VIT_DIM];
                        for d in 0..VIT_DIM {
                            pe_dst[d] = w00 * r00[d] + w01 * r01[d] + w10 * r10[d] + w11 * r11[d];
                        }

                        p_idx += 1;
                    }
                }
            }
        }

        // Upload patch inputs, resized pos_embd, and 2D RoPE coordinates
        let patches_dev = hip.alloc(patches_host.len() * 4)?;
        hip.upload_async(&patches_dev, &patches_host)?;
        let pos_yx_dev = hip.alloc(pos_yx_host.len() * 4)?;
        hip.upload_async(&pos_yx_dev, &pos_yx_host)?;

        let x_dev = hip.alloc(n_pos * VIT_DIM * 4)?;
        hip.upload_async(&x_dev, &pos_embd_resized)?; // preload pos_embd so patch_embed adds into it!
        let ln_dev = hip.alloc(n_pos * VIT_DIM * 4)?;
        let qkv_dev = hip.alloc(n_pos * (3 * VIT_DIM) * 4)?;
        let attn_out_dev = hip.alloc(n_pos * VIT_DIM * 4)?;
        let ffn_mid_dev = hip.alloc(n_pos * VIT_FFN * 4)?;

        // Helper for BF16 WMMA GEMM
        let launch_bf16 = |w: &DeviceBuf,
                           x: *mut std::ffi::c_void,
                           b: *mut std::ffi::c_void,
                           res: *mut std::ffi::c_void,
                           out: *mut std::ffi::c_void,
                           k: usize,
                           n: usize,
                           m: usize,
                           gelu: bool|
         -> Result<(), String> {
            let mut wp = w.ptr();
            let mut xp = x;
            let mut bp = b;
            let mut rp = res;
            let mut op = out;
            let mut ki = k as i32;
            let mut ni = n as i32;
            let mut mi = m as i32;
            let mut gi = if gelu { 1i32 } else { 0i32 };
            let gx = ((n + 63) / 64) as u32;
            let gy = ((m + 63) / 64) as u32;
            let mut args = [
                arg_ptr(&mut wp),
                arg_ptr(&mut xp),
                arg_ptr(&mut bp),
                arg_ptr(&mut rp),
                arg_ptr(&mut op),
                arg_ptr(&mut ki),
                arg_ptr(&mut ni),
                arg_ptr(&mut mi),
                arg_ptr(&mut gi),
            ];
            hip.launch(hip.kernel("bf16_gemm_wmma"), (gx, gy, 1), (128, 1, 1), 0, &mut args)
        };

        let launch_ln = |x: *mut std::ffi::c_void,
                         w: &DeviceBuf,
                         b: &DeviceBuf,
                         out: *mut std::ffi::c_void,
                         m: usize|
         -> Result<(), String> {
            let mut xp = x;
            let mut wp = w.ptr();
            let mut bp = b.ptr();
            let mut op = out;
            let mut d = VIT_DIM as i32;
            let mut eps = VIT_EPS;
            let mut args = [
                arg_ptr(&mut xp),
                arg_ptr(&mut wp),
                arg_ptr(&mut bp),
                arg_ptr(&mut op),
                arg_ptr(&mut d),
                arg_ptr(&mut eps),
            ];
            hip.launch(
                hip.kernel("vit_layernorm_f32"),
                (m as u32, 1, 1),
                (256, 1, 1),
                0,
                &mut args,
            )
        };

        // 2. Patch embedding + bias + pos_embd (fused in one BF16 WMMA!)
        launch_bf16(
            &self.patch_w_bf16,
            patches_dev.ptr(),
            self.patch_bias.ptr(),
            x_dev.ptr(), // residual = pos_embd_resized
            x_dev.ptr(),
            768,
            VIT_DIM,
            n_pos,
            false,
        )?;

        // 3. 27 ViT Transformer blocks
        for layer in &self.layers {
            // LN1
            launch_ln(x_dev.ptr(), &layer.ln1_w, &layer.ln1_b, ln_dev.ptr(), n_pos)?;
            // QKV projection (1152 -> 3456)
            launch_bf16(
                &layer.qkv_w,
                ln_dev.ptr(),
                layer.qkv_b.ptr(),
                ptr::null_mut(),
                qkv_dev.ptr(),
                VIT_DIM,
                3 * VIT_DIM,
                n_pos,
                false,
            )?;
            // 2D Vision RoPE in-place on Q & K
            {
                let mut qkv_p = qkv_dev.ptr();
                let mut pos_p = pos_yx_dev.ptr();
                let mut args = [arg_ptr(&mut qkv_p), arg_ptr(&mut pos_p)];
                hip.launch(
                    hip.kernel("vit_rope_2d_qkv"),
                    (32, n_pos as u32, 1),
                    (36, 1, 1),
                    0,
                    &mut args,
                )?;
            }
            // Bidirectional Multi-Head Attention (16 heads, d=72)
            {
                let mut qkv_p = qkv_dev.ptr();
                let mut out_p = attn_out_dev.ptr();
                let mut np = n_pos as i32;
                let mut args = [arg_ptr(&mut qkv_p), arg_ptr(&mut out_p), arg_ptr(&mut np)];
                hip.launch(
                    hip.kernel("vit_attention_f32"),
                    (VIT_HEADS as u32, n_pos as u32, 1),
                    (128, 1, 1),
                    0,
                    &mut args,
                )?;
            }
            // Output projection + residual add into x_dev
            launch_bf16(
                &layer.attn_out_w,
                attn_out_dev.ptr(),
                layer.attn_out_b.ptr(),
                x_dev.ptr(),
                x_dev.ptr(),
                VIT_DIM,
                VIT_DIM,
                n_pos,
                false,
            )?;
            // LN2
            launch_ln(x_dev.ptr(), &layer.ln2_w, &layer.ln2_b, ln_dev.ptr(), n_pos)?;
            // FFN Up + bias + GELU (1152 -> 4304)
            launch_bf16(
                &layer.ffn_up_w,
                ln_dev.ptr(),
                layer.ffn_up_b.ptr(),
                ptr::null_mut(),
                ffn_mid_dev.ptr(),
                VIT_DIM,
                VIT_FFN,
                n_pos,
                true,
            )?;
            // FFN Down + bias + residual add into x_dev (4304 -> 1152)
            launch_bf16(
                &layer.ffn_down_w,
                ffn_mid_dev.ptr(),
                layer.ffn_down_b.ptr(),
                x_dev.ptr(),
                x_dev.ptr(),
                VIT_FFN,
                VIT_DIM,
                n_pos,
                false,
            )?;
        }

        // 4. Post-LN (1152)
        launch_ln(x_dev.ptr(), &self.post_ln_w, &self.post_ln_b, ln_dev.ptr(), n_pos)?;

        // 5. Spatial Merger: reshape [n_pos, 1152] -> [n_vis_tokens, 4608] (already contiguous in 2x2 order!)
        //    mm.0 (4608 -> 4608, GELU) -> mm.2 (4608 -> 5120)
        let mm0_out = hip.alloc(n_vis_tokens * 4608 * 4)?;
        let embd_gpu = hip.alloc(n_vis_tokens * LLM_DIM * 4)?;

        launch_bf16(
            &self.mm0_w,
            ln_dev.ptr(),
            self.mm0_b.ptr(),
            ptr::null_mut(),
            mm0_out.ptr(),
            4608,
            4608,
            n_vis_tokens,
            true,
        )?;
        launch_bf16(
            &self.mm2_w,
            mm0_out.ptr(),
            self.mm2_b.ptr(),
            ptr::null_mut(),
            embd_gpu.ptr(),
            4608,
            LLM_DIM,
            n_vis_tokens,
            false,
        )?;

        hip.sync()?;

        Ok(EncodedImage {
            embd_gpu,
            n_vis_tokens,
            grid_h,
            grid_w,
        })
    }
}
