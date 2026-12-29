//! Parallel CPU weight repacking from GGUF block formats into gfx1101-optimal
//! 16-byte-aligned Structure-of-Arrays (SoA) GPU tensors.

use crate::gguf::{GGML_TYPE_F32, GGML_TYPE_PQ2_0, GGML_TYPE_Q4_0, GgufFile};
use crate::hip::{DeviceBuf, HipContext};
use rayon::prelude::*;

pub struct Pq2GpuMatrix {
    pub qs: DeviceBuf,     // [N, K/16] u32 (pair-packed for v_dot2_f32_f16 & WMMA)
    pub scales: DeviceBuf, // [N, K/128] u16 (fp16)
    pub k: usize,
    pub n: usize,
}

pub struct Q4GpuMatrix {
    pub qs: DeviceBuf,     // [N, K/32] uint4 (16 bytes per 32 weights)
    pub scales: DeviceBuf, // [N, K/32] u16 (fp16)
    pub k: usize,
    pub n: usize,
}

/// Branchless 2-bit unshuffle:
/// Raw 32-bit word holds 16 2-bit codes [q0, q1, q2, ..., q15] sequentially.
/// Output packs even codes [q0, q2, ..., q14] into bits 0..15 and odd codes [q1, q3, ..., q15] into bits 16..31.
#[inline(always)]
pub fn pack_pq2_word(raw: u32) -> u32 {
    let mut e = raw & 0x3333_3333;
    let mut o = (raw >> 2) & 0x3333_3333;
    e = (e | (e >> 2)) & 0x0F0F_0F0F;
    o = (o | (o >> 2)) & 0x0F0F_0F0F;
    e = (e | (e >> 4)) & 0x00FF_00FF;
    o = (o | (o >> 4)) & 0x00FF_00FF;
    e = (e | (e >> 8)) & 0x0000_FFFF;
    o = (o | (o >> 8)) & 0x0000_FFFF;
    e | (o << 16)
}

/// Repack one or more PQ2_0 tensors concatenated along N (output rows), all sharing the same K.
/// - `tile_major = false`: row-major `[N, nb, 8]` u32 + `[N, nb]` u16 (used for token_embd row lookups).
/// - `tile_major = true`:  gfx1101 wave32 tile-major `[N/16, nb, 2, 16, 4]` u32 + `[N/16, nb, 16]` u16,
///   so every Wave32 reads 512 contiguous bytes (32 x uint4) per 16x128 block with 100% coalescing!
pub fn upload_pq2_fused(
    hip: &HipContext,
    gguf: &GgufFile,
    names: &[&str],
    tile_major: bool,
) -> Result<Pq2GpuMatrix, String> {
    assert!(!names.is_empty());
    let first = gguf.tensor_info(names[0])?;
    if first.ggml_type != GGML_TYPE_PQ2_0 {
        return Err(format!(
            "Expected PQ2_0 (142) for '{}', got {}",
            names[0], first.ggml_type
        ));
    }
    let k = first.dims[0] as usize;
    assert!(k % 128 == 0);
    let nb = k / 128;
    let words_per_row = k / 16;

    let mut total_n = 0usize;
    let mut slices: Vec<(&[u8], usize)> = Vec::with_capacity(names.len());
    for &name in names {
        let info = gguf.tensor_info(name)?;
        if info.ggml_type != GGML_TYPE_PQ2_0 {
            return Err(format!("Expected PQ2_0 for '{name}', got {}", info.ggml_type));
        }
        assert_eq!(info.dims[0] as usize, k, "K mismatch fusing '{name}'");
        let n_i = info.dims[1] as usize;
        slices.push((gguf.tensor_bytes(name)?, n_i));
        total_n += n_i;
    }

    if tile_major {
        assert!(total_n % 16 == 0, "tile_major requires N % 16 == 0 (got {total_n})");
    }

    let mut qs_host = vec![0u32; total_n * words_per_row];
    let mut sc_host = vec![0u16; total_n * nb];

    if !tile_major {
        let mut row_offset = 0usize;
        for (raw, n_i) in slices {
            let row_bytes = nb * 34;
            let qs_dst =
                &mut qs_host[row_offset * words_per_row..(row_offset + n_i) * words_per_row];
            let sc_dst = &mut sc_host[row_offset * nb..(row_offset + n_i) * nb];

            qs_dst
                .par_chunks_exact_mut(words_per_row)
                .zip(sc_dst.par_chunks_exact_mut(nb))
                .enumerate()
                .for_each(|(r, (q_out, s_out))| {
                    let row_src = &raw[r * row_bytes..(r + 1) * row_bytes];
                    for b in 0..nb {
                        let blk = &row_src[b * 34..(b + 1) * 34];
                        s_out[b] = u16::from_le_bytes([blk[0], blk[1]]);
                        let q_src = &blk[2..34];
                        for u in 0..8 {
                            let raw_w = u32::from_le_bytes([
                                q_src[u * 4],
                                q_src[u * 4 + 1],
                                q_src[u * 4 + 2],
                                q_src[u * 4 + 3],
                            ]);
                            q_out[b * 8 + u] = pack_pq2_word(raw_w);
                        }
                    }
                });

            row_offset += n_i;
        }
    } else {
        // Build flat row lookup table across fused slices so each 16-row tile repacks in parallel!
        let tile_q_words = nb * 128; // nb * 2 * 16 * 4 = nb * 128 u32s per 16-row tile
        let tile_s_elems = nb * 16;
        let row_bytes = nb * 34;

        // Prefix sums of slice row counts
        let mut slice_starts = Vec::with_capacity(slices.len() + 1);
        let mut acc = 0usize;
        for &(_, n_i) in &slices {
            slice_starts.push(acc);
            acc += n_i;
        }
        slice_starts.push(acc);

        let get_row = |global_row: usize| -> &[u8] {
            for (si, &(raw, _)) in slices.iter().enumerate() {
                if global_row < slice_starts[si + 1] {
                    let lr = global_row - slice_starts[si];
                    return &raw[lr * row_bytes..(lr + 1) * row_bytes];
                }
            }
            unreachable!()
        };

        qs_host
            .par_chunks_exact_mut(tile_q_words)
            .zip(sc_host.par_chunks_exact_mut(tile_s_elems))
            .enumerate()
            .for_each(|(tile, (q_tile, s_tile))| {
                for r16 in 0..16 {
                    let row_src = get_row(tile * 16 + r16);
                    for b in 0..nb {
                        let blk = &row_src[b * 34..(b + 1) * 34];
                        s_tile[b * 16 + r16] = u16::from_le_bytes([blk[0], blk[1]]);
                        let q_src = &blk[2..34];
                        // half = 0 (words 0..3) at offset b*128 + r16*4
                        // half = 1 (words 4..7) at offset b*128 + 64 + r16*4
                        let dst0 = b * 128 + r16 * 4;
                        let dst1 = b * 128 + 64 + r16 * 4;
                        for u in 0..4 {
                            let raw0 = u32::from_le_bytes([
                                q_src[u * 4],
                                q_src[u * 4 + 1],
                                q_src[u * 4 + 2],
                                q_src[u * 4 + 3],
                            ]);
                            q_tile[dst0 + u] = pack_pq2_word(raw0);

                            let u1 = u + 4;
                            let raw1 = u32::from_le_bytes([
                                q_src[u1 * 4],
                                q_src[u1 * 4 + 1],
                                q_src[u1 * 4 + 2],
                                q_src[u1 * 4 + 3],
                            ]);
                            q_tile[dst1 + u] = pack_pq2_word(raw1);
                        }
                    }
                }
            });
    }

    let qs = hip.alloc(qs_host.len() * 4)?;
    hip.upload(&qs, &qs_host)?;
    let scales = hip.alloc(sc_host.len() * 2)?;
    hip.upload(&scales, &sc_host)?;

    Ok(Pq2GpuMatrix {
        qs,
        scales,
        k,
        n: total_n,
    })
}

/// Repack one or more Q4_0 tensors concatenated along N (for blk.64 MTP layer).
pub fn upload_q4_fused(
    hip: &HipContext,
    gguf: &GgufFile,
    names: &[&str],
) -> Result<Q4GpuMatrix, String> {
    assert!(!names.is_empty());
    let first = gguf.tensor_info(names[0])?;
    if first.ggml_type != GGML_TYPE_Q4_0 {
        return Err(format!(
            "Expected Q4_0 (2) for '{}', got {}",
            names[0], first.ggml_type
        ));
    }
    let k = first.dims[0] as usize;
    assert!(k % 32 == 0);
    let nb = k / 32;

    let mut total_n = 0usize;
    let mut slices: Vec<(&[u8], usize)> = Vec::with_capacity(names.len());
    for &name in names {
        let info = gguf.tensor_info(name)?;
        if info.ggml_type != GGML_TYPE_Q4_0 {
            return Err(format!("Expected Q4_0 for '{name}', got {}", info.ggml_type));
        }
        assert_eq!(info.dims[0] as usize, k);
        let n_i = info.dims[1] as usize;
        slices.push((gguf.tensor_bytes(name)?, n_i));
        total_n += n_i;
    }

    let mut qs_host = vec![0u8; total_n * nb * 16];
    let mut sc_host = vec![0u16; total_n * nb];

    let mut row_offset = 0usize;
    for (raw, n_i) in slices {
        let row_bytes = nb * 18;
        let qs_dst = &mut qs_host[row_offset * nb * 16..(row_offset + n_i) * nb * 16];
        let sc_dst = &mut sc_host[row_offset * nb..(row_offset + n_i) * nb];

        qs_dst
            .par_chunks_exact_mut(nb * 16)
            .zip(sc_dst.par_chunks_exact_mut(nb))
            .enumerate()
            .for_each(|(r, (q_out, s_out))| {
                let row_src = &raw[r * row_bytes..(r + 1) * row_bytes];
                for b in 0..nb {
                    let blk = &row_src[b * 18..(b + 1) * 18];
                    s_out[b] = u16::from_le_bytes([blk[0], blk[1]]);
                    q_out[b * 16..(b + 1) * 16].copy_from_slice(&blk[2..18]);
                }
            });
        row_offset += n_i;
    }

    let qs = hip.alloc(qs_host.len())?;
    hip.upload(&qs, &qs_host)?;
    let scales = hip.alloc(sc_host.len() * 2)?;
    hip.upload(&scales, &sc_host)?;

    Ok(Q4GpuMatrix {
        qs,
        scales,
        k,
        n: total_n,
    })
}

/// Upload an F32 tensor directly to GPU.
pub fn upload_f32(hip: &HipContext, gguf: &GgufFile, name: &str) -> Result<DeviceBuf, String> {
    let info = gguf.tensor_info(name)?;
    if info.ggml_type != GGML_TYPE_F32 {
        return Err(format!("Expected F32 for '{name}', got {}", info.ggml_type));
    }
    let raw = gguf.tensor_bytes(name)?;
    let buf = hip.alloc(raw.len())?;
    hip.upload(&buf, raw)?;
    Ok(buf)
}

/// Upload two F32 matrices concatenated along N, converting to FP16 on load
/// (halves ssm_alpha + ssm_beta GDDR6 traffic from 94 MB/tok -> 47 MB/tok).
pub fn upload_f16_fused(
    hip: &HipContext,
    gguf: &GgufFile,
    names: &[&str],
) -> Result<DeviceBuf, String> {
    let mut total_elems = 0usize;
    for &name in names {
        let info = gguf.tensor_info(name)?;
        if info.ggml_type != GGML_TYPE_F32 {
            return Err(format!("Expected F32 for '{name}', got {}", info.ggml_type));
        }
        total_elems += info.byte_size / 4;
    }
    let mut f16_host = Vec::with_capacity(total_elems);
    for &name in names {
        let raw = gguf.tensor_bytes(name)?;
        for chunk in raw.chunks_exact(4) {
            let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            f16_host.push(half::f16::from_f32(v).to_bits());
        }
    }
    let buf = hip.alloc(f16_host.len() * 2)?;
    hip.upload(&buf, &f16_host)?;
    Ok(buf)
}
