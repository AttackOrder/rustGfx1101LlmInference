//! Parallel CPU weight repacking from GGUF block formats into gfx1101-optimal
//! 16-byte-aligned Structure-of-Arrays (SoA) GPU tensors.
//!
//! Supports both:
//!   - GGML_TYPE_PQ2_0  (type 142): 34 bytes per 128 weights -> 544 B/tile (PQ2_0) or 448 B/tile (PTQ1_0)
//!   - GGML_TYPE_PTQ1_0 (type 143): 28 bytes per 128 weights -> 448 B/tile (PTQ1_0) or 544 B/tile (PQ2_0)

use crate::gguf::{GGML_TYPE_F32, GGML_TYPE_PQ2_0, GGML_TYPE_PTQ1_0, GGML_TYPE_Q4_0, GgufFile};
use crate::hip::{DeviceBuf, HipContext};
use rayon::prelude::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightPack {
    Pq2_0,
    Ptq1_0,
}

impl WeightPack {
    pub fn as_str(self) -> &'static str {
        match self {
            WeightPack::Pq2_0 => "pq2_0",
            WeightPack::Ptq1_0 => "ptq1_0",
        }
    }
}

pub struct Pq2GpuMatrix {
    pub qs: DeviceBuf,     // PQ2_0: [N/16, nb, 2, 16, 4] u32 (512B/tile); PTQ1_0: [N/16, nb, 416] u8 (26 uint4s/tile)
    pub scales: DeviceBuf, // [N/16, nb, 16] u16 (fp16, 32B/tile) or [N, nb] for row-major embd
    pub k: usize,
    pub n: usize,
    pub pack: WeightPack,
}

pub struct Q4GpuMatrix {
    pub qs: DeviceBuf,     // [N, K/32] uint4 (16 bytes per 32 weights)
    pub scales: DeviceBuf, // [N, K/32] u16 (fp16)
    pub k: usize,
    pub n: usize,
}

/// Compile-time lookup table: base-3 index q in 0..243 -> ceil(256 * q / 243) in 0..255.
/// Guarantees exact branchless multiply-shift extraction: ((byte * 3^n) & 0xFF) * 3 >> 8 == trit_n.
const ENC5_LUT: [u8; 243] = {
    let mut lut = [0u8; 243];
    let mut q = 0usize;
    while q < 243 {
        lut[q] = ((q * 256 + 242) / 243) as u8;
        q += 1;
    }
    lut
};

/// Compile-time lookup table: base-3 index q in 0..81 -> ceil(256 * q / 81) in 0..255 (4 trits).
const ENC4_LUT: [u8; 81] = {
    let mut lut = [0u8; 81];
    let mut q = 0usize;
    while q < 81 {
        lut[q] = ((q * 256 + 80) / 81) as u8;
        q += 1;
    }
    lut
};

#[inline(always)]
pub fn encode_5trits(t0: u8, t1: u8, t2: u8, t3: u8, t4: u8) -> u8 {
    let q = (t0 as usize) * 81
        + (t1 as usize) * 27
        + (t2 as usize) * 9
        + (t3 as usize) * 3
        + (t4 as usize);
    ENC5_LUT[q]
}

#[inline(always)]
pub fn encode_4trits(t0: u8, t1: u8, t2: u8, t3: u8) -> u8 {
    let q = (t0 as usize) * 27
        + (t1 as usize) * 9
        + (t2 as usize) * 3
        + (t3 as usize);
    ENC4_LUT[q]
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

/// Decode one 34-byte GGML_TYPE_PQ2_0 block (128 weights) into (fp16_scale_bits, 128 trits in {0, 1, 2}).
#[inline(always)]
pub fn decode_pq2_block_128(blk: &[u8]) -> (u16, [u8; 128]) {
    let d = u16::from_le_bytes([blk[0], blk[1]]);
    let mut trits = [0u8; 128];
    let q = &blk[2..34];
    for i in 0..32 {
        let b = q[i];
        trits[i * 4 + 0] = b & 3;
        trits[i * 4 + 1] = (b >> 2) & 3;
        trits[i * 4 + 2] = (b >> 4) & 3;
        trits[i * 4 + 3] = (b >> 6) & 3;
    }
    (d, trits)
}

/// Decode one 28-byte native GGML_TYPE_PTQ1_0 block (type 143, 128 weights: qs[24], qh[2], fp16 d)
/// into (fp16_scale_bits, 128 trits in {0, 1, 2}).
#[inline(always)]
pub fn decode_ptq1_gguf_block_128(blk: &[u8]) -> (u16, [u8; 128]) {
    const POW3: [u16; 5] = [1, 3, 9, 27, 81];
    let qs = &blk[0..24];
    let qh = &blk[24..26];
    let d = u16::from_le_bytes([blk[26], blk[27]]);
    let mut trits = [0u8; 128];
    // Upstream TQ1_0/PTQ1_0 SIMD-friendly ordering:
    //   qs[0..16]: 16-byte chunk -> 5 passes x 16 = 80 trits (elements 0..79)
    for n in 0..5 {
        for m in 0..16 {
            let q = ((qs[m] as u16) * POW3[n]) & 0xFF;
            trits[n * 16 + m] = ((q * 3) >> 8) as u8;
        }
    }
    //   qs[16..24]: 8-byte tail -> 5 passes x 8 = 40 trits (elements 80..119)
    for n in 0..5 {
        for m in 0..8 {
            let q = ((qs[16 + m] as u16) * POW3[n]) & 0xFF;
            trits[80 + n * 8 + m] = ((q * 3) >> 8) as u8;
        }
    }
    //   qh[0..2]: 2-byte high -> 4 passes x 2 = 8 trits (elements 120..127)
    for n in 0..4 {
        for m in 0..2 {
            let q = ((qh[m] as u16) * POW3[n]) & 0xFF;
            trits[120 + n * 2 + m] = ((q * 3) >> 8) as u8;
        }
    }
    (d, trits)
}

/// Encode 128 trits (in {0,1,2}) into 8 pair-packed PQ2_0 u32 words.
#[inline(always)]
fn pack_trits_to_pq2_words(trits: &[u8; 128]) -> [u32; 8] {
    let mut out = [0u32; 8];
    for u in 0..8 {
        let base = u * 16;
        let mut raw = 0u32;
        for j in 0..16 {
            raw |= (trits[base + j] as u32) << (j * 2);
        }
        out[u] = pack_pq2_word(raw);
    }
    out
}

/// Remap canonical ternary trit (0 -> -1, 1 -> 0, 2 -> +1) into zero-bias GPU v_perm_b32 code:
///   0 -> 0.0h (0x00), 1 -> +1.0h (0x3C), 2 -> -1.0h (0xBC)
/// so gfx1101 unpacks directly via `v_perm_b32(0, 0x00BC3C00, v & 0x03000300)` with ZERO `v_pk_add_f16`!
#[inline(always)]
fn trit_to_perm_code(t: u8) -> u8 {
    const MAP: [u8; 4] = [2, 0, 1, 0];
    MAP[(t & 3) as usize]
}

#[inline(always)]
fn perm_code_to_trit(c: u8) -> u8 {
    const INV: [u8; 4] = [1, 2, 0, 1];
    INV[(c & 3) as usize]
}

/// Pack 128 canonical trits (0->-1, 1->0, 2->+1) for row `r16` (0..15) into a 416-byte (26 exact uint4s)
/// coalesced gfx1101 PTQ1_0 tile-block (using zero-bias perm codes {0->0.0h, 1->+1.0h, 2->-1.0h}):
///   - Offset   0..256 (16 x uint4):  k =   0..79  (4 x u32 per row, 20 trits/u32 = [b_e0, b_e1, b_o0, b_o1])
///   - Offset 256..384 (16 x uint2):  k =  80..119 (2 x u32 per row, 20 trits/u32 = [b_e0, b_e1, b_o0, b_o1])
///   - Offset 384..416 (16 x uint16): k = 120..127 (1 x u16 per row,  8 trits/u16 = [b_e4, b_o4])
#[inline(always)]
pub fn pack_ptq1_tile_blk_row(trits: &[u8; 128], dst_tile_blk: &mut [u8], r16: usize) {
    let mut c = [0u8; 128];
    for i in 0..128 {
        c[i] = trit_to_perm_code(trits[i]);
    }
    // Part 0: 4 u32s (16 bytes) -> k = 0..79
    let p0 = r16 * 16;
    for u in 0..4 {
        let base = u * 20;
        let be0 = encode_5trits(c[base + 0], c[base + 2], c[base + 4], c[base + 6], c[base + 8]);
        let be1 = encode_5trits(c[base + 10], c[base + 12], c[base + 14], c[base + 16], c[base + 18]);
        let bo0 = encode_5trits(c[base + 1], c[base + 3], c[base + 5], c[base + 7], c[base + 9]);
        let bo1 = encode_5trits(c[base + 11], c[base + 13], c[base + 15], c[base + 17], c[base + 19]);
        dst_tile_blk[p0 + u * 4 + 0] = be0;
        dst_tile_blk[p0 + u * 4 + 1] = be1;
        dst_tile_blk[p0 + u * 4 + 2] = bo0;
        dst_tile_blk[p0 + u * 4 + 3] = bo1;
    }
    // Part 1: 2 u32s (8 bytes) -> k = 80..119
    let p1 = 256 + r16 * 8;
    for u in 0..2 {
        let base = 80 + u * 20;
        let be0 = encode_5trits(c[base + 0], c[base + 2], c[base + 4], c[base + 6], c[base + 8]);
        let be1 = encode_5trits(c[base + 10], c[base + 12], c[base + 14], c[base + 16], c[base + 18]);
        let bo0 = encode_5trits(c[base + 1], c[base + 3], c[base + 5], c[base + 7], c[base + 9]);
        let bo1 = encode_5trits(c[base + 11], c[base + 13], c[base + 15], c[base + 17], c[base + 19]);
        dst_tile_blk[p1 + u * 4 + 0] = be0;
        dst_tile_blk[p1 + u * 4 + 1] = be1;
        dst_tile_blk[p1 + u * 4 + 2] = bo0;
        dst_tile_blk[p1 + u * 4 + 3] = bo1;
    }
    // Part 2: 1 u16 (2 bytes) -> k = 120..127 (4 even + 4 odd trits)
    let p2 = 384 + r16 * 2;
    dst_tile_blk[p2 + 0] = encode_4trits(c[120], c[122], c[124], c[126]);
    dst_tile_blk[p2 + 1] = encode_4trits(c[121], c[123], c[125], c[127]);
}

/// Pack 128 canonical trits into 26 bytes row-major for token_embd lookup (zero-bias perm codes):
///   - Bytes  0..24: 12 pairs of (b_e, b_o) covering k = 0..119 (10 trits/pair)
///   - Bytes 24..26:  1 pair  of (b_e4, b_o4) covering k = 120..127 (8 trits/pair)
#[inline(always)]
pub fn pack_ptq1_row_blk_26(trits: &[u8; 128], dst26: &mut [u8]) {
    let mut c = [0u8; 128];
    for i in 0..128 {
        c[i] = trit_to_perm_code(trits[i]);
    }
    for p in 0..12 {
        let base = p * 10;
        dst26[p * 2 + 0] = encode_5trits(c[base + 0], c[base + 2], c[base + 4], c[base + 6], c[base + 8]);
        dst26[p * 2 + 1] = encode_5trits(c[base + 1], c[base + 3], c[base + 5], c[base + 7], c[base + 9]);
    }
    dst26[24] = encode_4trits(c[120], c[122], c[124], c[126]);
    dst26[25] = encode_4trits(c[121], c[123], c[125], c[127]);
}

/// Exact CPU mirror of the GPU SWAR base-3 unpacker for `--self-test` bit-exact parity verification.
pub fn unpack_ptq1_tile_blk_row(src_tile_blk: &[u8], r16: usize) -> [u8; 128] {
    let mut trits = [0u8; 128];
    let mut unpack_word20 = |w: u32, base: usize| {
        let mut v0 = w & 0x00FF_00FF;
        for t in 0..5 {
            v0 = v0.wrapping_mul(3);
            trits[base + t * 2 + 0] = perm_code_to_trit(((v0 >> 8) & 0xFF) as u8);
            trits[base + t * 2 + 1] = perm_code_to_trit(((v0 >> 24) & 0xFF) as u8);
            v0 &= 0x00FF_00FF;
        }
        let mut v1 = (w >> 8) & 0x00FF_00FF;
        for t in 0..5 {
            v1 = v1.wrapping_mul(3);
            trits[base + 10 + t * 2 + 0] = perm_code_to_trit(((v1 >> 8) & 0xFF) as u8);
            trits[base + 10 + t * 2 + 1] = perm_code_to_trit(((v1 >> 24) & 0xFF) as u8);
            v1 &= 0x00FF_00FF;
        }
    };
    let p0 = r16 * 16;
    for u in 0..4 {
        let w = u32::from_le_bytes(src_tile_blk[p0 + u * 4..p0 + u * 4 + 4].try_into().unwrap());
        unpack_word20(w, u * 20);
    }
    let p1 = 256 + r16 * 8;
    for u in 0..2 {
        let w = u32::from_le_bytes(src_tile_blk[p1 + u * 4..p1 + u * 4 + 4].try_into().unwrap());
        unpack_word20(w, 80 + u * 20);
    }
    let p2 = 384 + r16 * 2;
    let be = src_tile_blk[p2 + 0] as u32;
    let bo = src_tile_blk[p2 + 1] as u32;
    let mut v = be | (bo << 16);
    for t in 0..4 {
        v = v.wrapping_mul(3);
        trits[120 + t * 2 + 0] = perm_code_to_trit(((v >> 8) & 0xFF) as u8);
        trits[120 + t * 2 + 1] = perm_code_to_trit(((v >> 24) & 0xFF) as u8);
        v &= 0x00FF_00FF;
    }
    trits
}

/// Repack one or more ternary tensors (GGML_TYPE_PQ2_0 or GGML_TYPE_PTQ1_0) concatenated along N,
/// all sharing the same K, into either PQ2_0 (544 B/tile) or dense 5-trit PTQ1_0 (448 B/tile).
pub fn upload_pq2_fused(
    hip: &HipContext,
    gguf: &GgufFile,
    names: &[&str],
    tile_major: bool,
    pack: WeightPack,
) -> Result<Pq2GpuMatrix, String> {
    assert!(!names.is_empty());
    let first = gguf.tensor_info(names[0])?;
    if first.ggml_type != GGML_TYPE_PQ2_0 && first.ggml_type != GGML_TYPE_PTQ1_0 {
        return Err(format!(
            "Expected PQ2_0 (142) or PTQ1_0 (143) for '{}', got {}",
            names[0], first.ggml_type
        ));
    }
    let k = first.dims[0] as usize;
    assert!(k % 128 == 0);
    let nb = k / 128;

    let mut total_n = 0usize;
    let mut slices: Vec<(&[u8], usize, u32)> = Vec::with_capacity(names.len());
    for &name in names {
        let info = gguf.tensor_info(name)?;
        if info.ggml_type != GGML_TYPE_PQ2_0 && info.ggml_type != GGML_TYPE_PTQ1_0 {
            return Err(format!(
                "Expected PQ2_0 (142) or PTQ1_0 (143) for '{name}', got {}",
                info.ggml_type
            ));
        }
        assert_eq!(info.dims[0] as usize, k, "K mismatch fusing '{name}'");
        let n_i = info.dims[1] as usize;
        slices.push((gguf.tensor_bytes(name)?, n_i, info.ggml_type));
        total_n += n_i;
    }

    if tile_major {
        assert!(total_n % 16 == 0, "tile_major requires N % 16 == 0 (got {total_n})");
    }

    let mut slice_starts = Vec::with_capacity(slices.len() + 1);
    let mut acc = 0usize;
    for &(_, n_i, _) in &slices {
        slice_starts.push(acc);
        acc += n_i;
    }
    slice_starts.push(acc);

    let get_row = |global_row: usize| -> (&[u8], u32) {
        for (si, &(raw, _, gtype)) in slices.iter().enumerate() {
            if global_row < slice_starts[si + 1] {
                let lr = global_row - slice_starts[si];
                let blk_bytes = if gtype == GGML_TYPE_PQ2_0 { 34 } else { 28 };
                let row_bytes = nb * blk_bytes;
                return (&raw[lr * row_bytes..(lr + 1) * row_bytes], gtype);
            }
        }
        unreachable!()
    };

    match pack {
        WeightPack::Pq2_0 => {
            let words_per_row = k / 16;
            let mut qs_host = vec![0u32; total_n * words_per_row];
            let mut sc_host = vec![0u16; total_n * nb];

            if !tile_major {
                qs_host
                    .par_chunks_exact_mut(words_per_row)
                    .zip(sc_host.par_chunks_exact_mut(nb))
                    .enumerate()
                    .for_each(|(r, (q_out, s_out))| {
                        let (row_src, gtype) = get_row(r);
                        if gtype == GGML_TYPE_PQ2_0 {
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
                        } else {
                            for b in 0..nb {
                                let blk = &row_src[b * 28..(b + 1) * 28];
                                let (d, trits) = decode_ptq1_gguf_block_128(blk);
                                s_out[b] = d;
                                let words = pack_trits_to_pq2_words(&trits);
                                q_out[b * 8..b * 8 + 8].copy_from_slice(&words);
                            }
                        }
                    });
            } else {
                let tile_q_words = nb * 128;
                let tile_s_elems = nb * 16;
                qs_host
                    .par_chunks_exact_mut(tile_q_words)
                    .zip(sc_host.par_chunks_exact_mut(tile_s_elems))
                    .enumerate()
                    .for_each(|(tile, (q_tile, s_tile))| {
                        for r16 in 0..16 {
                            let (row_src, gtype) = get_row(tile * 16 + r16);
                            if gtype == GGML_TYPE_PQ2_0 {
                                for b in 0..nb {
                                    let blk = &row_src[b * 34..(b + 1) * 34];
                                    s_tile[b * 16 + r16] = u16::from_le_bytes([blk[0], blk[1]]);
                                    let q_src = &blk[2..34];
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
                            } else {
                                for b in 0..nb {
                                    let blk = &row_src[b * 28..(b + 1) * 28];
                                    let (d, trits) = decode_ptq1_gguf_block_128(blk);
                                    s_tile[b * 16 + r16] = d;
                                    let words = pack_trits_to_pq2_words(&trits);
                                    let dst0 = b * 128 + r16 * 4;
                                    let dst1 = b * 128 + 64 + r16 * 4;
                                    q_tile[dst0..dst0 + 4].copy_from_slice(&words[0..4]);
                                    q_tile[dst1..dst1 + 4].copy_from_slice(&words[4..8]);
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
                pack: WeightPack::Pq2_0,
            })
        }

        WeightPack::Ptq1_0 => {
            let mut sc_host = vec![0u16; total_n * nb];
            let qs_host = if !tile_major {
                // Row-major [N, nb, 26] u8 for token_embd lookup
                let row_q_bytes = nb * 26;
                let mut buf = vec![0u8; total_n * row_q_bytes];
                buf.par_chunks_exact_mut(row_q_bytes)
                    .zip(sc_host.par_chunks_exact_mut(nb))
                    .enumerate()
                    .for_each(|(r, (q_out, s_out))| {
                        let (row_src, gtype) = get_row(r);
                        for b in 0..nb {
                            let (d, trits) = if gtype == GGML_TYPE_PQ2_0 {
                                decode_pq2_block_128(&row_src[b * 34..(b + 1) * 34])
                            } else {
                                decode_ptq1_gguf_block_128(&row_src[b * 28..(b + 1) * 28])
                            };
                            s_out[b] = d;
                            pack_ptq1_row_blk_26(&trits, &mut q_out[b * 26..(b + 1) * 26]);
                        }
                    });
                buf
            } else {
                // Coalesced tile-major [N/16, nb, 416] u8 (26 exact uint4s per 16x128 tile-block!)
                let tile_q_bytes = nb * 416;
                let tile_s_elems = nb * 16;
                let mut buf = vec![0u8; (total_n / 16) * tile_q_bytes];
                buf.par_chunks_exact_mut(tile_q_bytes)
                    .zip(sc_host.par_chunks_exact_mut(tile_s_elems))
                    .enumerate()
                    .for_each(|(tile, (q_tile, s_tile))| {
                        for r16 in 0..16 {
                            let (row_src, gtype) = get_row(tile * 16 + r16);
                            for b in 0..nb {
                                let (d, trits) = if gtype == GGML_TYPE_PQ2_0 {
                                    decode_pq2_block_128(&row_src[b * 34..(b + 1) * 34])
                                } else {
                                    decode_ptq1_gguf_block_128(&row_src[b * 28..(b + 1) * 28])
                                };
                                s_tile[b * 16 + r16] = d;
                                pack_ptq1_tile_blk_row(
                                    &trits,
                                    &mut q_tile[b * 416..(b + 1) * 416],
                                    r16,
                                );
                            }
                        }
                    });
                buf
            };

            let qs = hip.alloc(qs_host.len())?;
            hip.upload(&qs, &qs_host)?;
            let scales = hip.alloc(sc_host.len() * 2)?;
            hip.upload(&scales, &sc_host)?;

            Ok(Pq2GpuMatrix {
                qs,
                scales,
                k,
                n: total_n,
                pack: WeightPack::Ptq1_0,
            })
        }
    }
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
