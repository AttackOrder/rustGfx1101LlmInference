//! Ternary-Bonsai-2.5-27B (qwen35 hybrid Gated DeltaNet + Full Attention + MTP)
//! gfx1101-native GPU inference engine with HIP Graph capture & replay.

#![allow(dead_code)]

use crate::gguf::{GgufFile, MetaValue};
use crate::hip::{DeviceBuf, HipContext, HipGraphExec, PinnedBuf, arg_ptr};
use crate::repack::{
    Pq2GpuMatrix, Q4GpuMatrix, WeightPack, upload_f16_fused, upload_f32, upload_pq2_fused,
    upload_q4_fused,
};
use crate::sampler::{PRESENCE_BITMAP_WORDS, SamplerConfig};
use std::ffi::c_void;
use std::ptr;

pub const N_LAYERS: usize = 64;
pub const N_EMBD: usize = 5120;
pub const N_FF: usize = 17408;
pub const N_VOCAB: usize = 248320;
pub const N_HEAD: usize = 24;
pub const N_HEAD_KV: usize = 4;
pub const HEAD_DIM: usize = 256;
pub const SSM_STATE_SIZE: usize = 128;
pub const SSM_N_GROUP: usize = 16;
pub const SSM_DT_RANK: usize = 48;
pub const SSM_INNER: usize = 6144;
pub const SSM_CONV_DIM: usize = 10240;
pub const SSM_CONV_K: usize = 4;
pub const FULL_ATTN_INTERVAL: usize = 4;
pub const RMS_EPS: f32 = 1e-6;
pub const MAX_MTP_DRAFT: usize = 6; // max verify batch = 1 + MAX_MTP_DRAFT = 7
pub const TOPK_GPU: usize = 32;
/// Grid for host-RAM checkpoint positions. Measured: splitting a prefill at a multiple of 8 leaves
/// GDN state, KV and logits bit-identical to an unsplit prefill, while any other position drifts in
/// the low-order bits. This holds below 4096 tokens; deeper, Split-KV prefill picks its split count
/// from the chunk size, so where a prefill was split does show in the low-order bits.
pub const CKPT_ALIGN: usize = 8;
/// Trunk hidden rows stored per checkpoint: the smallest MTP catch-up batch that runs on the same
/// `q4_0_gemm_wmma` kernel as full prefill chunks (`m > 16`), so MTP KV is reproduced exactly too.
pub const CKPT_MTP_ROWS: usize = 17;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct SamplingParamsDev {
    pub inv_temp: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub presence_penalty: f32,
    pub top_k: i32,
    pub seed_lo: u32,
    pub seed_hi: u32,
    pub counter_base: u32,
}

impl SamplingParamsDev {
    pub fn from_config(cfg: &SamplerConfig, counter_base: u32) -> Self {
        let seed = if cfg.seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { cfg.seed };
        Self {
            inv_temp: if cfg.temperature > 1e-6 { 1.0 / cfg.temperature } else { 0.0 },
            top_p: cfg.top_p,
            min_p: cfg.min_p,
            presence_penalty: cfg.presence_penalty,
            top_k: cfg.top_k.clamp(1, TOPK_GPU) as i32,
            seed_lo: seed as u32,
            seed_hi: (seed >> 32) as u32,
            counter_base,
        }
    }
}

pub struct MtpDraftResult {
    pub tokens: Vec<u32>,
    pub p_max: Vec<f32>,
    pub q_chosen: Vec<f32>,
    pub q_probs: Vec<Vec<(u32, f32)>>,
}

/// Confidence-gated Stage 2 draft extension count (+0, +1 -> M=5, +2 -> M=6, +3 -> M=7)
/// based on Stage 1's 3-step cumulative confidence `cum_p3 = c0 * c1 * c2`.
/// Calibrated to gfx1101 marginal verify cost (M=5: +13%, M=6: +29%, M=7: +52%) so extensions
/// boost high-confidence code/edits without regressing medium/low-acceptance prose.
#[inline]
pub fn choose_stage2_ext(max_verify_m: usize, avail_after_3: usize, cum_p3: f32) -> usize {
    let max_ext = max_verify_m.saturating_sub(4).min(3).min(avail_after_3);
    if max_ext >= 3 && cum_p3 >= 0.97 {
        3
    } else if max_ext >= 2 && cum_p3 >= 0.92 {
        2
    } else if max_ext >= 1 && cum_p3 >= 0.72 {
        1
    } else {
        0
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LogitTail {
    None,
    Argmax,
    TopK32,
}

pub enum LayerWeights {
    GatedDeltaNet {
        attn_norm: DeviceBuf,
        qkv_gate: Pq2GpuMatrix,
        ssm_alpha_beta: DeviceBuf,
        ssm_conv1d: DeviceBuf,
        ssm_dt_bias: DeviceBuf,
        ssm_a: DeviceBuf,
        ssm_norm: DeviceBuf,
        ssm_out: Pq2GpuMatrix,
        post_attn_norm: DeviceBuf,
        ffn_gate_up: Pq2GpuMatrix,
        ffn_down: Pq2GpuMatrix,
    },
    FullAttention {
        attn_norm: DeviceBuf,
        qkv: Pq2GpuMatrix,
        q_norm: DeviceBuf,
        k_norm: DeviceBuf,
        attn_output: Pq2GpuMatrix,
        post_attn_norm: DeviceBuf,
        ffn_gate_up: Pq2GpuMatrix,
        ffn_down: Pq2GpuMatrix,
        full_attn_idx: usize,
    },
}

pub struct MtpLayerWeights {
    pub enorm: DeviceBuf,
    pub hnorm: DeviceBuf,
    pub eh_proj: Q4GpuMatrix,
    pub attn_norm: DeviceBuf,
    pub q_proj: Q4GpuMatrix,
    pub kv_proj: Q4GpuMatrix,
    pub q_norm: DeviceBuf,
    pub k_norm: DeviceBuf,
    pub attn_output: Q4GpuMatrix,
    pub post_attn_norm: DeviceBuf,
    pub ffn_gate_up: Q4GpuMatrix,
    pub ffn_down: Q4GpuMatrix,
    pub shared_head_norm: DeviceBuf,
}

pub struct BonsaiModel {
    pub token_embd: Pq2GpuMatrix,
    pub output: Pq2GpuMatrix,
    pub output_norm: DeviceBuf,
    pub signs_5120: DeviceBuf,
    pub signs_6144: DeviceBuf,
    pub signs_17408: DeviceBuf,
    pub layers: Vec<LayerWeights>,
    pub mtp: Option<MtpLayerWeights>,
}

pub struct BonsaiState {
    pub max_ctx: usize,
    pub kv_stride: usize,
    pub max_batch: usize,
    pub fp32_ssm: bool,
    pub kv_pos: usize,
    pub mtp_kv_pos: usize,
    pub gdn_parity: usize, // 0 => gdn_ssm_states active, 1 => gdn_ssm_alt active

    pub k_caches: Vec<DeviceBuf>,
    pub k_scales: Vec<DeviceBuf>,
    pub v_caches: Vec<DeviceBuf>,
    pub v_scales: Vec<DeviceBuf>,
    pub mtp_k_cache: DeviceBuf,
    pub mtp_k_scale: DeviceBuf,
    pub mtp_v_cache: DeviceBuf,
    pub mtp_v_scale: DeviceBuf,

    pub gdn_conv_states: Vec<DeviceBuf>,
    pub gdn_ssm_states: Vec<DeviceBuf>,
    pub gdn_ssm_scales: Vec<DeviceBuf>,
    pub gdn_ssm_alt: Vec<DeviceBuf>,
    pub gdn_ssm_scales_alt: Vec<DeviceBuf>,
    pub gdn_snap_conv: Vec<DeviceBuf>,
    pub gdn_verify_qkv: Vec<DeviceBuf>,
    pub gdn_verify_ab: Vec<DeviceBuf>,
    pub gdn_prompt_conv: Vec<DeviceBuf>,
    pub gdn_prompt_ssm: Vec<DeviceBuf>,
    pub gdn_prompt_ssm_scales: Vec<DeviceBuf>,

    // Activation scratch
    pub x: DeviceBuf,
    pub x_norm: DeviceBuf,
    pub x_rot_f16: DeviceBuf,
    pub qkv_buf: DeviceBuf,
    pub gdn_qkv_conv: DeviceBuf,
    pub gdn_alpha_beta: DeviceBuf,
    pub attn_q: DeviceBuf,
    pub attn_q_f16: DeviceBuf,
    pub attn_out: DeviceBuf,
    pub attn_split_o: DeviceBuf,
    pub attn_split_ml: DeviceBuf,
    pub rot_6144_f16: DeviceBuf,
    pub ffn_gate_up: DeviceBuf,
    pub ffn_mid_rot_f16: DeviceBuf,
    pub ffn_mid_f32: DeviceBuf,
    pub h_nextn: DeviceBuf,
    pub logits: DeviceBuf,
    pub tokens_dev: DeviceBuf,
    pub pos_3d_dev: DeviceBuf,
    pub kv_pos_dev: DeviceBuf,
    pub mtp_kv_pos_dev: DeviceBuf,
    pub mtp_last_kv_pos_dev: DeviceBuf,
    pub argmax_dev: DeviceBuf,
    pub topk_vals_dev: DeviceBuf,
    pub topk_ids_dev: DeviceBuf,

    // GPU stochastic sampling, presence penalty, and chained MTP draft buffers
    pub presence_bitmap_dev: DeviceBuf, // [PRESENCE_BITMAP_WORDS] u32 (31 KB)
    pub sampling_params_dev: DeviceBuf, // SamplingParamsDev (32 B)
    pub spec_tokens_dev: DeviceBuf,     // [8] i32 temporary round draft tokens
    pub mtp_chain_tok_dev: DeviceBuf,   // [1] i32 on-device chained next draft token
    pub mtp_chain_pos_dev: DeviceBuf,   // [MAX_MTP_DRAFT * 3] i32 pre-staged chain 3D positions
    pub draft_out_tokens_dev: DeviceBuf, // [MAX_MTP_DRAFT] i32
    pub draft_out_pmax_dev: DeviceBuf,   // [MAX_MTP_DRAFT] f32
    pub draft_out_qchosen_dev: DeviceBuf, // [MAX_MTP_DRAFT] f32
    pub draft_q_probs_dev: DeviceBuf,    // [MAX_MTP_DRAFT * TOPK_GPU] f32
    pub draft_q_ids_dev: DeviceBuf,      // [MAX_MTP_DRAFT * TOPK_GPU] i32
    pub draft_q_len_dev: DeviceBuf,      // [MAX_MTP_DRAFT] i32

    // MTP scratch (sized for max_batch so prompt catch-up works in one batch!)
    pub mtp_e: DeviceBuf,
    pub mtp_enorm: DeviceBuf,
    pub mtp_hnorm: DeviceBuf,
    pub mtp_eh_cat: DeviceBuf,
    pub mtp_x: DeviceBuf,
    pub mtp_h_out: DeviceBuf,
    pub mtp_h_saved: DeviceBuf, // [MAX_MTP_DRAFT+1, 5120] holds committed trunk h_nextn rows!
    pub mtp_h_prompt_saved: DeviceBuf, // [1, 5120] holds prefill-end trunk h_nextn for prefix rollback

    // Cached HIP graphs for zero-launch-overhead decode & MTP/Lookup verify
    // Outer [2] = gdn_parity (ping-pong S_before/S_after banks)
    // Inner [4] = Split-K tier: [0] <256, [1] 256..4095 (15), [2] 4096..16383 (30), [3] >=16384 (60)
    pub graph_decode_m1_greedy: [[Option<HipGraphExec>; 4]; 2],
    pub graph_decode_m1_topk32: [[Option<HipGraphExec>; 4]; 2],
    pub graph_decode_m1_logits: [[Option<HipGraphExec>; 4]; 2],
    pub graph_verify_batch: [[[Option<HipGraphExec>; 4]; MAX_MTP_DRAFT]; 2],
    pub graph_verify_batch_topk32: [[[Option<HipGraphExec>; 4]; MAX_MTP_DRAFT]; 2],
    pub graph_verify_batch_logits: [[[Option<HipGraphExec>; 4]; MAX_MTP_DRAFT]; 2],
    pub graph_gdn_replay: [[Option<HipGraphExec>; MAX_MTP_DRAFT]; 2],
    pub graph_mtp_draft_m1: [Option<HipGraphExec>; 4], // single m=1 draft from mtp_h_out (for --mtp 1/2)
    pub graph_mtp_draft_m1_topk32: [Option<HipGraphExec>; 4],
    pub graph_mtp_lead: [[Option<HipGraphExec>; 4]; MAX_MTP_DRAFT + 1],
    pub graph_mtp_lead_topk32: [[Option<HipGraphExec>; 4]; MAX_MTP_DRAFT + 1],
    // Two-stage chained static draft HIP Graphs (eliminates 3x WDDM sync/DMA per round!)
    pub graph_mtp_stage1_greedy: [[Option<HipGraphExec>; 4]; MAX_MTP_DRAFT + 1], // 3 chained drafts, n_lead=1..=7
    pub graph_mtp_stage1_topk32: [[Option<HipGraphExec>; 4]; MAX_MTP_DRAFT + 1],
    pub graph_mtp_stage2_greedy: [[Option<HipGraphExec>; 4]; 3], // +1, +2, +3 chained extension steps
    pub graph_mtp_stage2_topk32: [[Option<HipGraphExec>; 4]; 3],

    // Pinned host staging
    pub host_argmax: PinnedBuf,
    pub host_topk_vals: PinnedBuf,
    pub host_topk_ids: PinnedBuf,
    pub host_small_in: PinnedBuf, // [128] i32 for fast async token/pos/kv_pos/params upload
    pub host_draft_tokens: PinnedBuf,
    pub host_draft_pmax: PinnedBuf,
    pub host_draft_qchosen: PinnedBuf,
    pub host_draft_q_probs: PinnedBuf,
    pub host_draft_q_ids: PinnedBuf,
    pub host_draft_q_len: PinnedBuf,
    pub host_logits: Vec<f32>,
    pub host_logits_batch: Vec<f32>,
}

pub fn register_all_kernels(hip: &mut HipContext) -> Result<(), String> {
    for name in [
        "pq2_0_gemv_m1",
        "pq2_0_gemv_m2",
        "pq2_0_gemv_m3",
        "pq2_0_gemv_m4",
        "pq2_0_gemv_m5",
        "pq2_0_gemv_sk3_m4",
        "pq2_0_gemv_sk3_m5",
        "pq2_0_gemv_sk3_reduce",
        "pq2_0_gemm_wmma_m16",
        "pq2_0_gemm_wmma",
        "ptq1_0_gemv_m1",
        "ptq1_0_gemv_m2",
        "ptq1_0_gemv_m3",
        "ptq1_0_gemv_m4",
        "ptq1_0_gemv_m5",
        "ptq1_0_gemv_m6",
        "ptq1_0_gemv_m7",
        "ptq1_0_gemv_sk3_m4",
        "ptq1_0_gemv_sk3_m5",
        "ptq1_0_gemv_sk3_m6",
        "ptq1_0_gemv_sk3_m7",
        "ptq1_0_gemm_wmma_m16",
        "ptq1_0_gemm_wmma",
        "q4_0_gemv_batch",
        "q4_0_gemm_wmma",
        "f16_gemv_batch",
        "embed_pq2_0_inv_hadamard",
        "embed_ptq1_0_inv_hadamard",
        "rmsnorm_sign_fwht_5120",
        "rmsnorm_f32",
        "swiglu_sign_fwht_f16",
        "sign_fwht_f16",
        "swiglu_f32",
        "attn_gate_sign_fwht_6144",
        "attn_gate_f32",
        "gdn_norm_gate_perm_fwht_6144",
        "gdn_conv1d_and_alpha_beta",
        "gdn_conv1d_and_alpha_beta_prefill",
        "gated_delta_net_step",
        "gated_delta_net_prefill",
        "gated_delta_net_step_f32",
        "gated_delta_net_prefill_f32",
        "full_attn_qknorm_imrope_kvwrite",
        "full_attn_kvwrite_only",
        "full_attn_qnorm_imrope_only",
        "full_attn_flash",
        "full_attn_gqa_splitk",
        "full_attn_gqa_splitk_wmma_g1",
        "full_attn_gqa_splitk_wmma_g2",
        "full_attn_gqa_splitk_wmma_g3",
        "full_attn_gqa_splitk_reduce",
        "full_attn_flash_prefill_q8",
        "full_attn_flash_prefill_q8_splitk",
        "full_attn_flash_prefill_splitk_reduce",
        "concat_2_5120",
        "argmax_vocab_f32",
        "argmax_vocab_draft_f32",
        "presence_bitmap_set_tokens",
        "topk32_vocab_f32",
        "topk32_sample_draft_step_f32",
        "bf16_gemm_wmma",
        "vit_layernorm_f32",
        "vit_rope_2d_qkv",
        "vit_attention_f32",
    ] {
        hip.register_kernel(name)?;
    }
    Ok(())
}

impl BonsaiModel {
    pub fn load(
        hip: &HipContext,
        gguf: &GgufFile,
        load_mtp: bool,
        weight_pack: WeightPack,
    ) -> Result<Self, String> {
        let arch = gguf
            .meta
            .get("general.architecture")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        if arch != "qwen35" {
            return Err(format!("Expected qwen35 architecture, got '{arch}'"));
        }

        let sign_widths = match gguf.meta.get("prism.hadamard.sign_widths") {
            Some(MetaValue::ArrayU32(v)) => v.clone(),
            Some(MetaValue::ArrayI32(v)) => v.iter().map(|&x| x as u32).collect(),
            _ => return Err("Missing prism.hadamard.sign_widths".to_string()),
        };
        let sign_values = match gguf.meta.get("prism.hadamard.sign_values") {
            Some(MetaValue::ArrayI32(v)) => v,
            _ => return Err("Missing prism.hadamard.sign_values".to_string()),
        };

        let mut s5120 = None;
        let mut s6144 = None;
        let mut s17408 = None;
        let mut off = 0usize;
        for w in sign_widths {
            let w = w as usize;
            let vec_f32: Vec<f32> = sign_values[off..off + w].iter().map(|&v| v as f32).collect();
            off += w;
            let buf = hip.alloc(w * 4)?;
            hip.upload(&buf, &vec_f32)?;
            match w {
                5120 => s5120 = Some(buf),
                6144 => s6144 = Some(buf),
                17408 => s17408 = Some(buf),
                _ => {}
            }
        }
        let signs_5120 = s5120.ok_or("Missing Hadamard signs for width 5120")?;
        let signs_6144 = s6144.ok_or("Missing Hadamard signs for width 6144")?;
        let signs_17408 = s17408.ok_or("Missing Hadamard signs for width 17408")?;

        let token_embd = upload_pq2_fused(hip, gguf, &["token_embd.weight"], false, weight_pack)?;
        let output = upload_pq2_fused(hip, gguf, &["output.weight"], true, weight_pack)?;
        let output_norm = upload_f32(hip, gguf, "output_norm.weight")?;

        let mut layers = Vec::with_capacity(N_LAYERS);
        let mut full_attn_idx = 0usize;
        for il in 0..N_LAYERS {
            let is_full_attn = (il + 1) % FULL_ATTN_INTERVAL == 0;
            let p = |s: &str| format!("blk.{il}.{s}");
            if is_full_attn {
                let qn = p("attn_q.weight");
                let kn = p("attn_k.weight");
                let vn = p("attn_v.weight");
                let gn = p("ffn_gate.weight");
                let un = p("ffn_up.weight");
                let dn = p("ffn_down.weight");
                let on = p("attn_output.weight");
                layers.push(LayerWeights::FullAttention {
                    attn_norm: upload_f32(hip, gguf, &p("attn_norm.weight"))?,
                    qkv: upload_pq2_fused(hip, gguf, &[&qn, &kn, &vn], true, weight_pack)?,
                    q_norm: upload_f32(hip, gguf, &p("attn_q_norm.weight"))?,
                    k_norm: upload_f32(hip, gguf, &p("attn_k_norm.weight"))?,
                    attn_output: upload_pq2_fused(hip, gguf, &[&on], true, weight_pack)?,
                    post_attn_norm: upload_f32(hip, gguf, &p("post_attention_norm.weight"))?,
                    ffn_gate_up: upload_pq2_fused(hip, gguf, &[&gn, &un], true, weight_pack)?,
                    ffn_down: upload_pq2_fused(hip, gguf, &[&dn], true, weight_pack)?,
                    full_attn_idx,
                });
                full_attn_idx += 1;
            } else {
                let qkvn = p("attn_qkv.weight");
                let gaten = p("attn_gate.weight");
                let alphan = p("ssm_alpha.weight");
                let betan = p("ssm_beta.weight");
                let outn = p("ssm_out.weight");
                let gn = p("ffn_gate.weight");
                let un = p("ffn_up.weight");
                let dn = p("ffn_down.weight");
                layers.push(LayerWeights::GatedDeltaNet {
                    attn_norm: upload_f32(hip, gguf, &p("attn_norm.weight"))?,
                    qkv_gate: upload_pq2_fused(hip, gguf, &[&qkvn, &gaten], true, weight_pack)?,
                    ssm_alpha_beta: upload_f16_fused(hip, gguf, &[&alphan, &betan])?,
                    ssm_conv1d: upload_f32(hip, gguf, &p("ssm_conv1d.weight"))?,
                    ssm_dt_bias: upload_f32(hip, gguf, &p("ssm_dt.bias"))?,
                    ssm_a: upload_f32(hip, gguf, &p("ssm_a"))?,
                    ssm_norm: upload_f32(hip, gguf, &p("ssm_norm.weight"))?,
                    ssm_out: upload_pq2_fused(hip, gguf, &[&outn], true, weight_pack)?,
                    post_attn_norm: upload_f32(hip, gguf, &p("post_attention_norm.weight"))?,
                    ffn_gate_up: upload_pq2_fused(hip, gguf, &[&gn, &un], true, weight_pack)?,
                    ffn_down: upload_pq2_fused(hip, gguf, &[&dn], true, weight_pack)?,
                });
            }
        }

        let mtp = if load_mtp && gguf.tensors.contains_key("blk.64.nextn.eh_proj.weight") {
            Some(MtpLayerWeights {
                enorm: upload_f32(hip, gguf, "blk.64.nextn.enorm.weight")?,
                hnorm: upload_f32(hip, gguf, "blk.64.nextn.hnorm.weight")?,
                eh_proj: upload_q4_fused(hip, gguf, &["blk.64.nextn.eh_proj.weight"])?,
                attn_norm: upload_f32(hip, gguf, "blk.64.attn_norm.weight")?,
                q_proj: upload_q4_fused(hip, gguf, &["blk.64.attn_q.weight"])?,
                kv_proj: upload_q4_fused(
                    hip,
                    gguf,
                    &["blk.64.attn_k.weight", "blk.64.attn_v.weight"],
                )?,
                q_norm: upload_f32(hip, gguf, "blk.64.attn_q_norm.weight")?,
                k_norm: upload_f32(hip, gguf, "blk.64.attn_k_norm.weight")?,
                attn_output: upload_q4_fused(hip, gguf, &["blk.64.attn_output.weight"])?,
                post_attn_norm: upload_f32(hip, gguf, "blk.64.post_attention_norm.weight")?,
                ffn_gate_up: upload_q4_fused(
                    hip,
                    gguf,
                    &["blk.64.ffn_gate.weight", "blk.64.ffn_up.weight"],
                )?,
                ffn_down: upload_q4_fused(hip, gguf, &["blk.64.ffn_down.weight"])?,
                shared_head_norm: upload_f32(hip, gguf, "blk.64.nextn.shared_head_norm.weight")?,
            })
        } else {
            None
        };

        Ok(Self {
            token_embd,
            output,
            output_norm,
            signs_5120,
            signs_6144,
            signs_17408,
            layers,
            mtp,
        })
    }
}

impl BonsaiState {
    pub fn new(
        hip: &HipContext,
        max_ctx: usize,
        max_batch: usize,
        enable_mtp: bool,
        enable_gdn_snaps: bool,
        fp32_ssm: bool,
        enable_prompt_ckpt: bool,
    ) -> Result<Self, String> {
        let kv_stride = if max_ctx % 256 == 0 { max_ctx + 17 } else { max_ctx };
        let kv_q8_bytes = kv_stride * N_HEAD_KV * HEAD_DIM; // 1 byte/elem int8
        let kv_sc_bytes = kv_stride * N_HEAD_KV * (HEAD_DIM / 32) * 2; // 8 FP16 scales/head
        let mut k_caches = Vec::with_capacity(16);
        let mut k_scales = Vec::with_capacity(16);
        let mut v_caches = Vec::with_capacity(16);
        let mut v_scales = Vec::with_capacity(16);
        for _ in 0..16 {
            k_caches.push(hip.alloc_zeroed(kv_q8_bytes)?);
            k_scales.push(hip.alloc_zeroed(kv_sc_bytes)?);
            v_caches.push(hip.alloc_zeroed(kv_q8_bytes)?);
            v_scales.push(hip.alloc_zeroed(kv_sc_bytes)?);
        }
        let mtp_q8_bytes = if enable_mtp { kv_q8_bytes } else { 16 };
        let mtp_sc_bytes = if enable_mtp { kv_sc_bytes } else { 16 };
        let mtp_k_cache = hip.alloc_zeroed(mtp_q8_bytes)?;
        let mtp_k_scale = hip.alloc_zeroed(mtp_sc_bytes)?;
        let mtp_v_cache = hip.alloc_zeroed(mtp_q8_bytes)?;
        let mtp_v_scale = hip.alloc_zeroed(mtp_sc_bytes)?;

        let n_gdn = 48;
        let conv_bytes = SSM_CONV_DIM * (SSM_CONV_K - 1) * 4;
        let ssm_bytes = SSM_DT_RANK * SSM_STATE_SIZE * SSM_STATE_SIZE * if fp32_ssm { 4 } else { 2 };
        let ssm_scale_bytes = SSM_DT_RANK * SSM_STATE_SIZE * 4; // per-row FP32 scale for S = c*U
        let alloc_snaps = enable_mtp || enable_gdn_snaps;
        let snap_slots = if alloc_snaps { MAX_MTP_DRAFT + 1 } else { 1 };

        let mut gdn_conv_states = Vec::with_capacity(n_gdn);
        let mut gdn_ssm_states = Vec::with_capacity(n_gdn);
        let mut gdn_ssm_scales = Vec::with_capacity(if fp32_ssm { 0 } else { n_gdn });
        let mut gdn_ssm_alt = Vec::with_capacity(if alloc_snaps { n_gdn } else { 0 });
        let mut gdn_ssm_scales_alt = Vec::with_capacity(if !fp32_ssm && alloc_snaps { n_gdn } else { 0 });
        let mut gdn_snap_conv = Vec::with_capacity(if alloc_snaps { n_gdn } else { 0 });
        let mut gdn_verify_qkv = Vec::with_capacity(if alloc_snaps { n_gdn } else { 0 });
        let mut gdn_verify_ab = Vec::with_capacity(if alloc_snaps { n_gdn } else { 0 });
        let mut gdn_prompt_conv = Vec::with_capacity(if enable_prompt_ckpt { n_gdn } else { 0 });
        let mut gdn_prompt_ssm = Vec::with_capacity(if enable_prompt_ckpt { n_gdn } else { 0 });
        let mut gdn_prompt_ssm_scales =
            Vec::with_capacity(if !fp32_ssm && enable_prompt_ckpt { n_gdn } else { 0 });
        for _ in 0..n_gdn {
            gdn_conv_states.push(hip.alloc_zeroed(conv_bytes)?);
            gdn_ssm_states.push(hip.alloc_zeroed(ssm_bytes)?);
            if !fp32_ssm {
                gdn_ssm_scales.push(hip.alloc_zeroed(ssm_scale_bytes)?);
            }
            if alloc_snaps {
                gdn_ssm_alt.push(hip.alloc(ssm_bytes)?);
                if !fp32_ssm {
                    gdn_ssm_scales_alt.push(hip.alloc(ssm_scale_bytes)?);
                }
                gdn_snap_conv.push(hip.alloc(conv_bytes * snap_slots)?);
                gdn_verify_qkv.push(hip.alloc(snap_slots * SSM_CONV_DIM * 4)?);
                gdn_verify_ab.push(hip.alloc(snap_slots * (SSM_DT_RANK * 2) * 4)?);
            }
            if enable_prompt_ckpt {
                gdn_prompt_conv.push(hip.alloc(conv_bytes)?);
                gdn_prompt_ssm.push(hip.alloc(ssm_bytes)?);
                if !fp32_ssm {
                    gdn_prompt_ssm_scales.push(hip.alloc(ssm_scale_bytes)?);
                }
            }
        }

        let mb = max_batch.max(snap_slots);
        let mtp_mb = if enable_mtp { mb } else { 1 };
        Ok(Self {
            max_ctx,
            kv_stride,
            max_batch: mb,
            fp32_ssm,
            kv_pos: 0,
            mtp_kv_pos: 0,
            gdn_parity: 0,
            k_caches,
            k_scales,
            v_caches,
            v_scales,
            mtp_k_cache,
            mtp_k_scale,
            mtp_v_cache,
            mtp_v_scale,
            gdn_conv_states,
            gdn_ssm_states,
            gdn_ssm_scales,
            gdn_ssm_alt,
            gdn_ssm_scales_alt,
            gdn_snap_conv,
            gdn_verify_qkv,
            gdn_verify_ab,
            gdn_prompt_conv,
            gdn_prompt_ssm,
            gdn_prompt_ssm_scales,
            x: hip.alloc(mb * N_EMBD * 4)?,
            x_norm: hip.alloc(mb * N_EMBD * 4)?,
            x_rot_f16: hip.alloc(mb * N_EMBD * 2)?,
            qkv_buf: hip.alloc(mb * 16384 * 4)?,
            gdn_qkv_conv: hip.alloc(mb * SSM_CONV_DIM * 4)?,
            gdn_alpha_beta: hip.alloc(mb * (SSM_DT_RANK * 2) * 4)?,
            attn_q: hip.alloc(mb * (N_HEAD * HEAD_DIM) * 4)?,
            attn_q_f16: hip.alloc(mb * (N_HEAD * HEAD_DIM) * 2)?,
            attn_out: hip.alloc(mb * (N_HEAD * HEAD_DIM) * 4)?,
            attn_split_o: hip.alloc(snap_slots * N_HEAD * 128 * HEAD_DIM * 4)?,
            attn_split_ml: hip.alloc(snap_slots * N_HEAD * 128 * 2 * 4)?,
            rot_6144_f16: hip.alloc(mb * 6144 * 2)?,
            ffn_gate_up: hip.alloc(mb * (2 * N_FF) * 4)?,
            ffn_mid_rot_f16: hip.alloc(mb * N_FF * 2)?,
            ffn_mid_f32: hip.alloc(mb * N_FF * 4)?,
            h_nextn: hip.alloc(mb * N_EMBD * 4)?,
            logits: hip.alloc(snap_slots * N_VOCAB * 4)?,
            tokens_dev: hip.alloc(mb * 4)?,
            pos_3d_dev: hip.alloc(mb * 3 * 4)?,
            kv_pos_dev: hip.alloc_zeroed(16)?,
            mtp_kv_pos_dev: hip.alloc_zeroed(16)?,
            mtp_last_kv_pos_dev: hip.alloc_zeroed(16)?,
            argmax_dev: hip.alloc(snap_slots * 4)?,
            topk_vals_dev: hip.alloc(snap_slots * TOPK_GPU * 4)?,
            topk_ids_dev: hip.alloc(snap_slots * TOPK_GPU * 4)?,
            presence_bitmap_dev: hip.alloc_zeroed(PRESENCE_BITMAP_WORDS * 4)?,
            sampling_params_dev: hip.alloc_zeroed(std::mem::size_of::<SamplingParamsDev>().max(64))?,
            spec_tokens_dev: hip.alloc_zeroed(8 * 4)?,
            mtp_chain_tok_dev: hip.alloc_zeroed(16)?,
            mtp_chain_pos_dev: hip.alloc_zeroed(MAX_MTP_DRAFT * 3 * 4)?,
            draft_out_tokens_dev: hip.alloc_zeroed(MAX_MTP_DRAFT * 4)?,
            draft_out_pmax_dev: hip.alloc_zeroed(MAX_MTP_DRAFT * 4)?,
            draft_out_qchosen_dev: hip.alloc_zeroed(MAX_MTP_DRAFT * 4)?,
            draft_q_probs_dev: hip.alloc_zeroed(MAX_MTP_DRAFT * TOPK_GPU * 4)?,
            draft_q_ids_dev: hip.alloc_zeroed(MAX_MTP_DRAFT * TOPK_GPU * 4)?,
            draft_q_len_dev: hip.alloc_zeroed(MAX_MTP_DRAFT * 4)?,
            mtp_e: hip.alloc(mtp_mb * N_EMBD * 4)?,
            mtp_enorm: hip.alloc(mtp_mb * N_EMBD * 4)?,
            mtp_hnorm: hip.alloc(mtp_mb * N_EMBD * 4)?,
            mtp_eh_cat: hip.alloc(mtp_mb * 2 * N_EMBD * 4)?,
            mtp_x: hip.alloc(mtp_mb * N_EMBD * 4)?,
            mtp_h_out: hip.alloc(snap_slots * N_EMBD * 4)?,
            mtp_h_saved: hip.alloc(snap_slots * N_EMBD * 4)?,
            mtp_h_prompt_saved: hip.alloc(N_EMBD * 4)?,
            graph_decode_m1_greedy: std::array::from_fn(|_| [None, None, None, None]),
            graph_decode_m1_topk32: std::array::from_fn(|_| [None, None, None, None]),
            graph_decode_m1_logits: std::array::from_fn(|_| [None, None, None, None]),
            graph_verify_batch: std::array::from_fn(|_| {
                std::array::from_fn(|_| [None, None, None, None])
            }),
            graph_verify_batch_topk32: std::array::from_fn(|_| {
                std::array::from_fn(|_| [None, None, None, None])
            }),
            graph_verify_batch_logits: std::array::from_fn(|_| {
                std::array::from_fn(|_| [None, None, None, None])
            }),
            graph_gdn_replay: std::array::from_fn(|_| std::array::from_fn(|_| None)),
            graph_mtp_draft_m1: [None, None, None, None],
            graph_mtp_draft_m1_topk32: [None, None, None, None],
            graph_mtp_lead: std::array::from_fn(|_| [None, None, None, None]),
            graph_mtp_lead_topk32: std::array::from_fn(|_| [None, None, None, None]),
            graph_mtp_stage1_greedy: std::array::from_fn(|_| [None, None, None, None]),
            graph_mtp_stage1_topk32: std::array::from_fn(|_| [None, None, None, None]),
            graph_mtp_stage2_greedy: std::array::from_fn(|_| [None, None, None, None]),
            graph_mtp_stage2_topk32: std::array::from_fn(|_| [None, None, None, None]),
            host_argmax: hip.alloc_pinned(snap_slots * 4)?,
            host_topk_vals: hip.alloc_pinned(snap_slots * TOPK_GPU * 4)?,
            host_topk_ids: hip.alloc_pinned(snap_slots * TOPK_GPU * 4)?,
            host_small_in: hip.alloc_pinned(512)?,
            host_draft_tokens: hip.alloc_pinned(MAX_MTP_DRAFT * 4)?,
            host_draft_pmax: hip.alloc_pinned(MAX_MTP_DRAFT * 4)?,
            host_draft_qchosen: hip.alloc_pinned(MAX_MTP_DRAFT * 4)?,
            host_draft_q_probs: hip.alloc_pinned(MAX_MTP_DRAFT * TOPK_GPU * 4)?,
            host_draft_q_ids: hip.alloc_pinned(MAX_MTP_DRAFT * TOPK_GPU * 4)?,
            host_draft_q_len: hip.alloc_pinned(MAX_MTP_DRAFT * 4)?,
            host_logits: vec![0.0f32; N_VOCAB],
            host_logits_batch: vec![0.0f32; snap_slots * N_VOCAB],
        })
    }

    #[inline]
    pub fn active_ssm_ptr(&self, gdn_idx: usize) -> *mut c_void {
        if self.gdn_parity == 0 {
            self.gdn_ssm_states[gdn_idx].ptr()
        } else {
            self.gdn_ssm_alt[gdn_idx].ptr()
        }
    }

    #[inline]
    pub fn alt_ssm_ptr(&self, gdn_idx: usize) -> *mut c_void {
        if self.gdn_parity == 0 {
            self.gdn_ssm_alt[gdn_idx].ptr()
        } else {
            self.gdn_ssm_states[gdn_idx].ptr()
        }
    }

    #[inline]
    pub fn active_ssm_scales_ptr(&self, gdn_idx: usize) -> *mut c_void {
        if self.gdn_parity == 0 {
            self.gdn_ssm_scales[gdn_idx].ptr()
        } else {
            self.gdn_ssm_scales_alt[gdn_idx].ptr()
        }
    }

    #[inline]
    pub fn alt_ssm_scales_ptr(&self, gdn_idx: usize) -> *mut c_void {
        if self.gdn_parity == 0 {
            self.gdn_ssm_scales_alt[gdn_idx].ptr()
        } else {
            self.gdn_ssm_scales[gdn_idx].ptr()
        }
    }

    pub fn reset(&mut self, hip: &HipContext) -> Result<(), String> {
        self.kv_pos = 0;
        self.mtp_kv_pos = 0;
        self.gdn_parity = 0;
        for i in 0..48 {
            hip.memset(&self.gdn_conv_states[i], 0)?;
            hip.memset(&self.gdn_ssm_states[i], 0)?;
            if !self.fp32_ssm {
                hip.memset(&self.gdn_ssm_scales[i], 0)?;
            }
        }
        hip.sync()
    }

    /// Complete a double-buffered speculative verify pass on the 48 Gated DeltaNet layers:
    ///   - If all `k_draft` drafts were committed (`n_commit == k_draft`): O(1) ping-pong pointer
    ///     flip (`gdn_parity ^= 1`) with ZERO bytes copied and ZERO kernels launched!
    ///   - Otherwise (`n_commit < k_draft`): restore Conv1D from `gdn_snap_conv[n_commit]` and
    ///     replay `1 + n_commit` steps in-place on the untouched `S_before` bank in ONE HIP Graph.
    pub fn finish_verify_gdn(
        &mut self,
        hip: &HipContext,
        model: &BonsaiModel,
        k_draft: usize,
        n_commit: usize,
        use_graph: bool,
    ) -> Result<(), String> {
        if n_commit == k_draft {
            self.gdn_parity ^= 1;
            return Ok(());
        }
        let parity = self.gdn_parity;
        if use_graph {
            if self.graph_gdn_replay[parity][n_commit].is_none() {
                hip.sync()?;
                hip.begin_capture()?;
                enqueue_gdn_replay(hip, model, self, n_commit)?;
                let exec = hip.end_capture()?;
                self.graph_gdn_replay[parity][n_commit] = Some(exec);
            }
            hip.launch_graph(self.graph_gdn_replay[parity][n_commit].as_ref().unwrap())
        } else {
            enqueue_gdn_replay(hip, model, self, n_commit)
        }
    }

    /// Reset committed presence bitmap on GPU (at start of each generation request).
    pub fn reset_presence_bitmap(&self, hip: &HipContext) -> Result<(), String> {
        hip.memset(&self.presence_bitmap_dev, 0)
    }

    /// Commit 1..=7 accepted/emitted tokens into GPU `presence_bitmap_dev` (zero H2D DMA!).
    pub fn commit_presence_tokens(&self, hip: &HipContext, toks: &[u32]) -> Result<(), String> {
        if toks.is_empty() {
            return Ok(());
        }
        for chunk in toks.chunks(7) {
            let mut t = [-1i32; 7];
            for (i, &id) in chunk.iter().enumerate() {
                t[i] = id as i32;
            }
            let mut bp = self.presence_bitmap_dev.ptr();
            let mut t0 = t[0];
            let mut t1 = t[1];
            let mut t2 = t[2];
            let mut t3 = t[3];
            let mut t4 = t[4];
            let mut t5 = t[5];
            let mut t6 = t[6];
            let mut cnt = chunk.len() as i32;
            let mut args = [
                arg_ptr(&mut bp),
                arg_ptr(&mut t0),
                arg_ptr(&mut t1),
                arg_ptr(&mut t2),
                arg_ptr(&mut t3),
                arg_ptr(&mut t4),
                arg_ptr(&mut t5),
                arg_ptr(&mut t6),
                arg_ptr(&mut cnt),
            ];
            hip.launch(
                hip.kernel("presence_bitmap_set_tokens"),
                (1, 1, 1),
                (32, 1, 1),
                0,
                &mut args,
            )?;
        }
        Ok(())
    }

    /// Upload current `SamplingParamsDev` into `self.sampling_params_dev` via pinned staging.
    pub fn upload_sampling_params(
        &mut self,
        hip: &HipContext,
        params: &SamplingParamsDev,
    ) -> Result<(), String> {
        let p = self.host_small_in.as_mut_slice::<SamplingParamsDev>(4);
        p[3] = *params;
        let ps = self.host_small_in.as_slice::<SamplingParamsDev>(4);
        hip.upload_async(&self.sampling_params_dev, &ps[3..4])
    }

    /// Pre-capture hot decode / verify / Stage 1+2 MTP / GDN-replay HIP Graphs at server startup so
    /// the first live request (and first request crossing each Split-K tier) pays zero
    /// graph-capture stalls during timed token generation.
    pub fn prewarm_graphs(
        &mut self,
        hip: &HipContext,
        model: &BonsaiModel,
        active_mtp: usize,
        max_verify_m: usize,
        active_lookup: usize,
    ) -> Result<usize, String> {
        let mut count = 0usize;
        let tiers: &[(usize, i32)] = if self.max_ctx >= 16384 {
            &[(0, 0), (1, 15), (2, 30), (3, 60)]
        } else if self.max_ctx >= 4096 {
            &[(0, 0), (1, 15), (2, 30)]
        } else {
            &[(0, 0), (1, 15)]
        };
        let eff_max_m = max_verify_m.clamp(active_mtp + 1, MAX_MTP_DRAFT + 1);

        hip.sync()?;

        if active_mtp > 0 || active_lookup > 0 {
            let mut verify_ms: Vec<usize> = Vec::new();
            if active_mtp > 0 {
                for m in (active_mtp + 1)..=eff_max_m {
                    verify_ms.push(m);
                }
            } else {
                for m in 2..=(active_lookup + 1).min(MAX_MTP_DRAFT + 1) {
                    verify_ms.push(m);
                }
            }

            for parity in 0..2 {
                self.gdn_parity = parity;
                for &m in &verify_ms {
                    let m_idx = m - 2;
                    for &(sk_idx, attn_splits) in tiers {
                        if self.graph_verify_batch[parity][m_idx][sk_idx].is_none() {
                            hip.begin_capture()?;
                            launch_embed_tokens(hip, model, self.tokens_dev.ptr(), self.x.ptr(), m)?;
                            enqueue_trunk_body(
                                hip,
                                model,
                                self,
                                m,
                                m,
                                true,
                                LogitTail::Argmax,
                                attn_splits,
                            )?;
                            let exec = hip.end_capture()?;
                            self.graph_verify_batch[parity][m_idx][sk_idx] = Some(exec);
                            count += 1;
                        }
                        if self.graph_verify_batch_topk32[parity][m_idx][sk_idx].is_none() {
                            hip.begin_capture()?;
                            launch_embed_tokens(hip, model, self.tokens_dev.ptr(), self.x.ptr(), m)?;
                            enqueue_trunk_body(
                                hip,
                                model,
                                self,
                                m,
                                m,
                                true,
                                LogitTail::TopK32,
                                attn_splits,
                            )?;
                            let exec = hip.end_capture()?;
                            self.graph_verify_batch_topk32[parity][m_idx][sk_idx] = Some(exec);
                            count += 1;
                        }
                    }
                }
                let max_replay = verify_ms.iter().copied().max().unwrap_or(2) - 1;
                for n_commit in 0..max_replay.min(MAX_MTP_DRAFT) {
                    if self.graph_gdn_replay[parity][n_commit].is_none() {
                        hip.begin_capture()?;
                        enqueue_gdn_replay(hip, model, self, n_commit)?;
                        let exec = hip.end_capture()?;
                        self.graph_gdn_replay[parity][n_commit] = Some(exec);
                        count += 1;
                    }
                }
            }
            self.gdn_parity = 0;
        } else {
            // Unspeculated --no-mtp server mode: pre-warm parity 0 decode_m1 (greedy + topk32)
            self.gdn_parity = 0;
            for &(slot, attn_splits) in tiers {
                if self.graph_decode_m1_greedy[0][slot].is_none() {
                    hip.begin_capture()?;
                    launch_embed_tokens(hip, model, self.tokens_dev.ptr(), self.x.ptr(), 1)?;
                    enqueue_trunk_body(hip, model, self, 1, 1, false, LogitTail::Argmax, attn_splits)?;
                    let exec = hip.end_capture()?;
                    self.graph_decode_m1_greedy[0][slot] = Some(exec);
                    count += 1;
                }
                if self.graph_decode_m1_topk32[0][slot].is_none() {
                    hip.begin_capture()?;
                    launch_embed_tokens(hip, model, self.tokens_dev.ptr(), self.x.ptr(), 1)?;
                    enqueue_trunk_body(hip, model, self, 1, 1, false, LogitTail::TopK32, attn_splits)?;
                    let exec = hip.end_capture()?;
                    self.graph_decode_m1_topk32[0][slot] = Some(exec);
                    count += 1;
                }
            }
        }

        if active_mtp > 0 {
            if let Some(ref mtp) = model.mtp {
                if active_mtp == 3 {
                    // Pre-warm two-stage chained static draft graphs (Stage 1: 3 base drafts; Stage 2: +1/+2/+3)
                    for &(slot, mtp_splits) in tiers {
                        for n_lead in 1..=eff_max_m {
                            if self.graph_mtp_stage1_greedy[n_lead - 1][slot].is_none() {
                                hip.begin_capture()?;
                                enqueue_mtp_stage1(hip, model, mtp, self, n_lead, mtp_splits, true)?;
                                let exec = hip.end_capture()?;
                                self.graph_mtp_stage1_greedy[n_lead - 1][slot] = Some(exec);
                                count += 1;
                            }
                            if self.graph_mtp_stage1_topk32[n_lead - 1][slot].is_none() {
                                hip.begin_capture()?;
                                enqueue_mtp_stage1(hip, model, mtp, self, n_lead, mtp_splits, false)?;
                                let exec = hip.end_capture()?;
                                self.graph_mtp_stage1_topk32[n_lead - 1][slot] = Some(exec);
                                count += 1;
                            }
                        }
                        let max_ext = eff_max_m.saturating_sub(4).min(3);
                        for ext in 1..=max_ext {
                            if self.graph_mtp_stage2_greedy[ext - 1][slot].is_none() {
                                hip.begin_capture()?;
                                enqueue_mtp_stage2(hip, model, mtp, self, ext, mtp_splits, true)?;
                                let exec = hip.end_capture()?;
                                self.graph_mtp_stage2_greedy[ext - 1][slot] = Some(exec);
                                count += 1;
                            }
                            if self.graph_mtp_stage2_topk32[ext - 1][slot].is_none() {
                                hip.begin_capture()?;
                                enqueue_mtp_stage2(hip, model, mtp, self, ext, mtp_splits, false)?;
                                let exec = hip.end_capture()?;
                                self.graph_mtp_stage2_topk32[ext - 1][slot] = Some(exec);
                                count += 1;
                            }
                        }
                    }
                } else {
                    let max_lead = active_mtp + 1;
                    for &(slot, mtp_splits) in tiers {
                        if self.graph_mtp_draft_m1[slot].is_none() {
                            hip.begin_capture()?;
                            enqueue_mtp_draft(
                                hip,
                                model,
                                mtp,
                                self,
                                self.mtp_h_out.ptr(),
                                1,
                                mtp_splits,
                                LogitTail::Argmax,
                            )?;
                            let exec = hip.end_capture()?;
                            self.graph_mtp_draft_m1[slot] = Some(exec);
                            count += 1;
                        }
                        if self.graph_mtp_draft_m1_topk32[slot].is_none() {
                            hip.begin_capture()?;
                            enqueue_mtp_draft(
                                hip,
                                model,
                                mtp,
                                self,
                                self.mtp_h_out.ptr(),
                                1,
                                mtp_splits,
                                LogitTail::TopK32,
                            )?;
                            let exec = hip.end_capture()?;
                            self.graph_mtp_draft_m1_topk32[slot] = Some(exec);
                            count += 1;
                        }
                        for m in 1..=max_lead.min(MAX_MTP_DRAFT + 1) {
                            if self.graph_mtp_lead[m - 1][slot].is_none() {
                                hip.begin_capture()?;
                                enqueue_mtp_draft(
                                    hip,
                                    model,
                                    mtp,
                                    self,
                                    self.mtp_h_saved.ptr(),
                                    m,
                                    mtp_splits,
                                    LogitTail::Argmax,
                                )?;
                                let exec = hip.end_capture()?;
                                self.graph_mtp_lead[m - 1][slot] = Some(exec);
                                count += 1;
                            }
                            if self.graph_mtp_lead_topk32[m - 1][slot].is_none() {
                                hip.begin_capture()?;
                                enqueue_mtp_draft(
                                    hip,
                                    model,
                                    mtp,
                                    self,
                                    self.mtp_h_saved.ptr(),
                                    m,
                                    mtp_splits,
                                    LogitTail::TopK32,
                                )?;
                                let exec = hip.end_capture()?;
                                self.graph_mtp_lead_topk32[m - 1][slot] = Some(exec);
                                count += 1;
                            }
                        }
                    }
                }
            }
        }

        hip.sync()?;
        Ok(count)
    }

    #[inline]
    pub fn has_prompt_ckpt(&self) -> bool {
        !self.gdn_prompt_conv.is_empty()
    }

    pub fn save_gdn_prompt_checkpoint(&self, hip: &HipContext) -> Result<(), String> {
        if self.gdn_prompt_conv.is_empty() {
            return Ok(());
        }
        let conv_bytes = SSM_CONV_DIM * (SSM_CONV_K - 1) * 4;
        let ssm_bytes = SSM_DT_RANK * SSM_STATE_SIZE * SSM_STATE_SIZE * if self.fp32_ssm { 4 } else { 2 };
        let ssm_scale_bytes = SSM_DT_RANK * SSM_STATE_SIZE * 4;
        for i in 0..48 {
            hip.copy_d2d(self.gdn_prompt_conv[i].ptr(), self.gdn_conv_states[i].ptr(), conv_bytes)?;
            hip.copy_d2d(self.gdn_prompt_ssm[i].ptr(), self.active_ssm_ptr(i), ssm_bytes)?;
            if !self.fp32_ssm {
                hip.copy_d2d(
                    self.gdn_prompt_ssm_scales[i].ptr(),
                    self.active_ssm_scales_ptr(i),
                    ssm_scale_bytes,
                )?;
            }
        }
        Ok(())
    }

    pub fn restore_gdn_prompt_checkpoint(&mut self, hip: &HipContext) -> Result<(), String> {
        if self.gdn_prompt_conv.is_empty() {
            return Err("Prompt GDN checkpoint not allocated".to_string());
        }
        self.gdn_parity = 0;
        let conv_bytes = SSM_CONV_DIM * (SSM_CONV_K - 1) * 4;
        let ssm_bytes = SSM_DT_RANK * SSM_STATE_SIZE * SSM_STATE_SIZE * if self.fp32_ssm { 4 } else { 2 };
        let ssm_scale_bytes = SSM_DT_RANK * SSM_STATE_SIZE * 4;
        for i in 0..48 {
            hip.copy_d2d(self.gdn_conv_states[i].ptr(), self.gdn_prompt_conv[i].ptr(), conv_bytes)?;
            hip.copy_d2d(self.gdn_ssm_states[i].ptr(), self.gdn_prompt_ssm[i].ptr(), ssm_bytes)?;
            if !self.fp32_ssm {
                hip.copy_d2d(
                    self.gdn_ssm_scales[i].ptr(),
                    self.gdn_prompt_ssm_scales[i].ptr(),
                    ssm_scale_bytes,
                )?;
            }
        }
        Ok(())
    }

    #[inline]
    fn has_mtp_kv(&self) -> bool {
        self.mtp_k_cache.bytes > 16
    }

    /// Host-RAM bytes needed to checkpoint the active state of a `prefix_len`-token prefix.
    pub fn host_ckpt_bytes(&self, prefix_len: usize) -> usize {
        self.host_ckpt_segments(prefix_len, self.h_nextn.ptr())
            .iter()
            .map(|s| s.1)
            .sum()
    }

    /// `(device_ptr, bytes)` of every active state slice of prefix `[0..prefix_len)`, in blob order:
    /// 48L GDN conv + SSM (+ FP16 row scales), the 17 Q8_0 KV layers, then `CKPT_MTP_ROWS` hidden rows.
    /// KV is head-major (`h * kv_stride + pos`), so each buffer contributes one slice per KV head.
    /// MTP KV stops `CKPT_MTP_ROWS` short: its last row also depends on the token AFTER the prefix,
    /// so the tail is recomputed from the saved hidden rows once that token is known.
    fn host_ckpt_segments(&self, prefix_len: usize, h_rows: *mut c_void) -> Vec<(*mut c_void, usize)> {
        let conv_bytes = SSM_CONV_DIM * (SSM_CONV_K - 1) * 4;
        let ssm_bytes = SSM_DT_RANK * SSM_STATE_SIZE * SSM_STATE_SIZE * if self.fp32_ssm { 4 } else { 2 };
        let ssm_scale_bytes = SSM_DT_RANK * SSM_STATE_SIZE * 4;
        let mut segs = Vec::with_capacity(48 * 3 + 1 + 17 * 4 * N_HEAD_KV);
        for i in 0..48 {
            segs.push((self.gdn_conv_states[i].ptr(), conv_bytes));
            segs.push((self.active_ssm_ptr(i), ssm_bytes));
            if !self.fp32_ssm {
                segs.push((self.active_ssm_scales_ptr(i), ssm_scale_bytes));
            }
        }
        let mut push_kv = |buf: &DeviceBuf, bytes_per_pos: usize, rows: usize| {
            for h in 0..N_HEAD_KV {
                if rows > 0 {
                    segs.push((buf.ptr_at(h * self.kv_stride * bytes_per_pos), rows * bytes_per_pos));
                }
            }
        };
        let (q8, sc) = (HEAD_DIM, (HEAD_DIM / 32) * 2);
        for l in 0..self.k_caches.len() {
            push_kv(&self.k_caches[l], q8, prefix_len);
            push_kv(&self.k_scales[l], sc, prefix_len);
            push_kv(&self.v_caches[l], q8, prefix_len);
            push_kv(&self.v_scales[l], sc, prefix_len);
        }
        if self.has_mtp_kv() {
            let rows = prefix_len - CKPT_MTP_ROWS;
            push_kv(&self.mtp_k_cache, q8, rows);
            push_kv(&self.mtp_k_scale, sc, rows);
            push_kv(&self.mtp_v_cache, q8, rows);
            push_kv(&self.mtp_v_scale, sc, rows);
            segs.push((h_rows, CKPT_MTP_ROWS * N_EMBD * 4));
        }
        segs
    }

    /// Move `segs` between VRAM and a packed pinned host blob. Slices are gathered/scattered with
    /// D2D copies through `ffn_gate_up` (scratch that is idle between forward passes, as already
    /// reused by Split-KV prefill), so the PCIe side is a few large DMAs and NO VRAM is allocated.
    fn transfer_host_ckpt(
        &self,
        hip: &HipContext,
        segs: &[(*mut c_void, usize)],
        blob: &mut PinnedBuf,
        save: bool,
    ) -> Result<(), String> {
        let total: usize = segs.iter().map(|s| s.1).sum();
        let cap = self.ffn_gate_up.bytes & !255;
        let host = blob.as_mut_slice::<u8>(total);
        let (mut seg_i, mut seg_off, mut done) = (0usize, 0usize, 0usize);
        while done < total {
            // Pack the next window of slices into the staging buffer.
            let mut used = 0usize;
            let mut copies: Vec<(usize, *mut c_void, usize)> = Vec::new();
            while seg_i < segs.len() && used < cap {
                let (base, bytes) = segs[seg_i];
                let n = (bytes - seg_off).min(cap - used);
                let p = unsafe { (base as *mut u8).add(seg_off) as *mut c_void };
                copies.push((used, p, n));
                used += n;
                seg_off += n;
                if seg_off == bytes {
                    seg_i += 1;
                    seg_off = 0;
                }
            }
            let window = &mut host[done..done + used];
            if save {
                for &(off, p, n) in &copies {
                    hip.copy_d2d(self.ffn_gate_up.ptr_at(off), p, n)?;
                }
                hip.download_async(window, &self.ffn_gate_up)?;
            } else {
                hip.upload_async(&self.ffn_gate_up, window)?;
                for &(off, p, n) in &copies {
                    hip.copy_d2d(p, self.ffn_gate_up.ptr_at(off), n)?;
                }
            }
            done += used;
        }
        hip.sync()
    }

    /// Snapshot the active prefix `[0..kv_pos)` into pinned host RAM. `h_rows` points at the trunk
    /// `h_nextn` rows of the last `CKPT_MTP_ROWS` prefix tokens.
    pub fn save_host_ckpt(&self, hip: &HipContext, h_rows: *mut c_void) -> Result<PinnedBuf, String> {
        if self.kv_pos <= CKPT_MTP_ROWS
            || (self.has_mtp_kv() && self.mtp_kv_pos + CKPT_MTP_ROWS < self.kv_pos)
        {
            return Err(format!(
                "host checkpoint: trunk KV at {}, MTP KV at {}",
                self.kv_pos, self.mtp_kv_pos
            ));
        }
        let segs = self.host_ckpt_segments(self.kv_pos, h_rows);
        let mut blob = hip.alloc_pinned(segs.iter().map(|s| s.1).sum())?;
        self.transfer_host_ckpt(hip, &segs, &mut blob, true)?;
        Ok(blob)
    }

    /// Restore a `save_host_ckpt` blob. The saved hidden rows land in `h_nextn[0..CKPT_MTP_ROWS]`; the
    /// caller must then run the MTP catch-up over them, using the token that follows the prefix.
    pub fn restore_host_ckpt(
        &mut self,
        hip: &HipContext,
        blob: &mut PinnedBuf,
        prefix_len: usize,
    ) -> Result<(), String> {
        self.gdn_parity = 0;
        let segs = self.host_ckpt_segments(prefix_len, self.h_nextn.ptr());
        self.transfer_host_ckpt(hip, &segs, blob, false)?;
        self.kv_pos = prefix_len;
        self.mtp_kv_pos = if self.has_mtp_kv() { prefix_len - CKPT_MTP_ROWS } else { 0 };
        Ok(())
    }

    #[inline]
    pub fn topk_row(&self, row: usize) -> (&[f32], &[i32]) {
        let off = row * TOPK_GPU;
        let vals = &self.host_topk_vals.as_slice::<f32>(off + TOPK_GPU)[off..off + TOPK_GPU];
        let ids = &self.host_topk_ids.as_slice::<i32>(off + TOPK_GPU)[off..off + TOPK_GPU];
        (vals, ids)
    }
}

// ============================================================================
// Low-level kernel launch wrappers
// ============================================================================

#[inline]
pub fn launch_pq2_matmul(
    hip: &HipContext,
    w: &Pq2GpuMatrix,
    x_f16: *mut c_void,
    residual: *mut c_void,
    out: *mut c_void,
    m: usize,
) -> Result<(), String> {
    let mut qs_p = w.qs.ptr();
    let mut sc_p = w.scales.ptr();
    let mut x_p = x_f16;
    let mut res_p = residual;
    let mut out_p = out;
    let mut k = w.k as i32;
    let mut n = w.n as i32;

    let is_ptq1 = w.pack == WeightPack::Ptq1_0;
    if m == 1 {
        let mut args = [
            arg_ptr(&mut qs_p),
            arg_ptr(&mut sc_p),
            arg_ptr(&mut x_p),
            arg_ptr(&mut res_p),
            arg_ptr(&mut out_p),
            arg_ptr(&mut k),
            arg_ptr(&mut n),
        ];
        if is_ptq1 {
            // 8-wave wave-uniform SMEM-x + 256-entry LDS LUT (32 rows/WG)
            let grid_x = ((w.n + 31) / 32) as u32;
            hip.launch(hip.kernel("ptq1_0_gemv_m1"), (grid_x, 1, 1), (256, 1, 1), 0, &mut args)
        } else {
            let grid_x = ((w.n + 15) / 16) as u32;
            hip.launch(hip.kernel("pq2_0_gemv_m1"), (grid_x, 1, 1), (128, 1, 1), 0, &mut args)
        }
    } else if (!is_ptq1 && m <= 5) || (is_ptq1 && m <= 7) {
        let kname = match (is_ptq1, m) {
            (false, 2) => "pq2_0_gemv_m2",
            (false, 3) => "pq2_0_gemv_m3",
            (false, 4) => "pq2_0_gemv_m4",
            (false, 5) => "pq2_0_gemv_m5",
            (true, 2) => "ptq1_0_gemv_m2",
            (true, 3) => "ptq1_0_gemv_m3",
            (true, 4) => "ptq1_0_gemv_m4",
            (true, 5) => "ptq1_0_gemv_m5",
            (true, 6) => "ptq1_0_gemv_m6",
            (true, 7) => "ptq1_0_gemv_m7",
            _ => unreachable!(),
        };
        let grid_x = ((w.n + 31) / 32) as u32;
        let mut args = [
            arg_ptr(&mut qs_p),
            arg_ptr(&mut sc_p),
            arg_ptr(&mut x_p),
            arg_ptr(&mut res_p),
            arg_ptr(&mut out_p),
            arg_ptr(&mut k),
            arg_ptr(&mut n),
        ];
        hip.launch(hip.kernel(kname), (grid_x, 1, 1), (256, 1, 1), 0, &mut args)
    } else if m <= 16 {
        let mut mi = m as i32;
        let grid_x = ((w.n + 63) / 64) as u32;
        let kname = if is_ptq1 { "ptq1_0_gemm_wmma_m16" } else { "pq2_0_gemm_wmma_m16" };
        let mut args = [
            arg_ptr(&mut qs_p),
            arg_ptr(&mut sc_p),
            arg_ptr(&mut x_p),
            arg_ptr(&mut res_p),
            arg_ptr(&mut out_p),
            arg_ptr(&mut k),
            arg_ptr(&mut n),
            arg_ptr(&mut mi),
        ];
        hip.launch(
            hip.kernel(kname),
            (grid_x, 1, 1),
            (128, 1, 1),
            0,
            &mut args,
        )
    } else {
        // Coalesced 48x128 WMMA 16x16x16 FP16 (exact divisor of M=480, 4 WGs/CU)!
        let mut mi = m as i32;
        let grid_x = ((w.n + 127) / 128) as u32;
        let grid_y = ((m + 47) / 48) as u32;
        let kname = if is_ptq1 { "ptq1_0_gemm_wmma" } else { "pq2_0_gemm_wmma" };
        let mut args = [
            arg_ptr(&mut qs_p),
            arg_ptr(&mut sc_p),
            arg_ptr(&mut x_p),
            arg_ptr(&mut res_p),
            arg_ptr(&mut out_p),
            arg_ptr(&mut k),
            arg_ptr(&mut n),
            arg_ptr(&mut mi),
        ];
        hip.launch(
            hip.kernel(kname),
            (grid_x, grid_y, 1),
            (256, 1, 1),
            0,
            &mut args,
        )
    }
}

/// Deterministic Split-K=3 GEMV for `ffn_down` (17408->5120) at M=4..5:
/// Grid (160, 3) = 480 blocks = exact 8 x 60 CUs (eliminates 33% CU tail -> -0.30 ms/verify!).
/// Uses `scratch_part` (at least 3*M*N*4 = 307 KB; reuses unused `state.logits` during trunk).
#[inline]
pub fn launch_pq2_ffn_down(
    hip: &HipContext,
    w: &Pq2GpuMatrix,
    x_f16: *mut c_void,
    residual: *mut c_void,
    out: *mut c_void,
    scratch_part: *mut c_void,
    m: usize,
) -> Result<(), String> {
    let use_sk3 = match w.pack {
        WeightPack::Pq2_0 => m == 4 || m == 5,
        WeightPack::Ptq1_0 => m == 4 || m == 6 || m == 7,
    };
    if use_sk3 && w.n == N_EMBD && w.k >= 16384 && !scratch_part.is_null() {
        let mut qs_p = w.qs.ptr();
        let mut sc_p = w.scales.ptr();
        let mut x_p = x_f16;
        let mut part_p = scratch_part;
        let mut res_p = residual;
        let mut out_p = out;
        let mut k = w.k as i32;
        let mut n = w.n as i32;
        let mut mi = m as i32;
        let kname = match (w.pack, m) {
            (WeightPack::Pq2_0, 4) => "pq2_0_gemv_sk3_m4",
            (WeightPack::Pq2_0, 5) => "pq2_0_gemv_sk3_m5",
            (WeightPack::Ptq1_0, 4) => "ptq1_0_gemv_sk3_m4",
            (WeightPack::Ptq1_0, 5) => "ptq1_0_gemv_sk3_m5",
            (WeightPack::Ptq1_0, 6) => "ptq1_0_gemv_sk3_m6",
            (WeightPack::Ptq1_0, 7) => "ptq1_0_gemv_sk3_m7",
            _ => unreachable!(),
        };
        let grid_x = ((w.n + 31) / 32) as u32;
        let mut a1 = [
            arg_ptr(&mut qs_p),
            arg_ptr(&mut sc_p),
            arg_ptr(&mut x_p),
            arg_ptr(&mut part_p),
            arg_ptr(&mut k),
            arg_ptr(&mut n),
        ];
        hip.launch(hip.kernel(kname), (grid_x, 3, 1), (128, 1, 1), 0, &mut a1)?;
        let rgrid_x = ((w.n + 255) / 256) as u32;
        let mut a2 = [
            arg_ptr(&mut part_p),
            arg_ptr(&mut res_p),
            arg_ptr(&mut out_p),
            arg_ptr(&mut n),
            arg_ptr(&mut mi),
        ];
        hip.launch(
            hip.kernel("pq2_0_gemv_sk3_reduce"),
            (rgrid_x, m as u32, 1),
            (256, 1, 1),
            0,
            &mut a2,
        )
    } else {
        launch_pq2_matmul(hip, w, x_f16, residual, out, m)
    }
}

#[inline]
pub fn launch_q4_matmul(
    hip: &HipContext,
    w: &Q4GpuMatrix,
    x_f32: *mut c_void,
    residual: *mut c_void,
    out: *mut c_void,
    m: usize,
) -> Result<(), String> {
    let mut qs_p = w.qs.ptr();
    let mut sc_p = w.scales.ptr();
    let mut x_p = x_f32;
    let mut res_p = residual;
    let mut out_p = out;
    let mut k = w.k as i32;
    let mut n = w.n as i32;
    let mut mi = m as i32;
    let mut args = [
        arg_ptr(&mut qs_p),
        arg_ptr(&mut sc_p),
        arg_ptr(&mut x_p),
        arg_ptr(&mut res_p),
        arg_ptr(&mut out_p),
        arg_ptr(&mut k),
        arg_ptr(&mut n),
        arg_ptr(&mut mi),
    ];
    if m > 16 {
        let grid_x = ((w.n + 127) / 128) as u32;
        let grid_y = ((m + 63) / 64) as u32;
        hip.launch(
            hip.kernel("q4_0_gemm_wmma"),
            (grid_x, grid_y, 1),
            (256, 1, 1),
            0,
            &mut args,
        )
    } else {
        // 4 waves x 2 rows = 8 rows per workgroup
        let grid_x = ((w.n + 7) / 8) as u32;
        hip.launch(
            hip.kernel("q4_0_gemv_batch"),
            (grid_x, 1, 1),
            (128, 1, 1),
            0,
            &mut args,
        )
    }
}

#[inline]
pub fn launch_rmsnorm_fwht_5120(
    hip: &HipContext,
    x: *mut c_void,
    w: *mut c_void,
    signs: *mut c_void,
    out_rot_f16: *mut c_void,
    out_norm_f32: *mut c_void,
    m: usize,
) -> Result<(), String> {
    let mut xp = x;
    let mut wp = w;
    let mut sp = signs;
    let mut rp = out_rot_f16;
    let mut np = out_norm_f32;
    let mut eps = RMS_EPS;
    let mut args = [
        arg_ptr(&mut xp),
        arg_ptr(&mut wp),
        arg_ptr(&mut sp),
        arg_ptr(&mut rp),
        arg_ptr(&mut np),
        arg_ptr(&mut eps),
    ];
    hip.launch(
        hip.kernel("rmsnorm_sign_fwht_5120"),
        (5, m as u32, 1),
        (256, 1, 1),
        0,
        &mut args,
    )
}

#[inline]
fn launch_rmsnorm_f32(
    hip: &HipContext,
    x: *mut c_void,
    w: *mut c_void,
    out: *mut c_void,
    dim: usize,
    m: usize,
) -> Result<(), String> {
    let mut xp = x;
    let mut wp = w;
    let mut op = out;
    let mut d = dim as i32;
    let mut eps = RMS_EPS;
    let mut args = [
        arg_ptr(&mut xp),
        arg_ptr(&mut wp),
        arg_ptr(&mut op),
        arg_ptr(&mut d),
        arg_ptr(&mut eps),
    ];
    hip.launch(
        hip.kernel("rmsnorm_f32"),
        (m as u32, 1, 1),
        (256, 1, 1),
        0,
        &mut args,
    )
}

#[inline]
pub fn launch_embed_tokens(
    hip: &HipContext,
    model: &BonsaiModel,
    tokens_dev: *mut c_void,
    out_f32: *mut c_void,
    m: usize,
) -> Result<(), String> {
    let mut qs_p = model.token_embd.qs.ptr();
    let mut sc_p = model.token_embd.scales.ptr();
    let mut signs_p = model.signs_5120.ptr();
    let mut tok_p = tokens_dev;
    let mut out_p = out_f32;
    let mut hdim = N_EMBD as i32;
    let mut args = [
        arg_ptr(&mut qs_p),
        arg_ptr(&mut sc_p),
        arg_ptr(&mut signs_p),
        arg_ptr(&mut tok_p),
        arg_ptr(&mut out_p),
        arg_ptr(&mut hdim),
    ];
    let kname = match model.token_embd.pack {
        WeightPack::Pq2_0 => "embed_pq2_0_inv_hadamard",
        WeightPack::Ptq1_0 => "embed_ptq1_0_inv_hadamard",
    };
    hip.launch(
        hip.kernel(kname),
        (5, m as u32, 1),
        (256, 1, 1),
        0,
        &mut args,
    )
}

#[inline]
fn launch_argmax(hip: &HipContext, logits: *mut c_void, out_ids: *mut c_void, count: usize) -> Result<(), String> {
    let mut lp = logits;
    let mut op = out_ids;
    let mut vocab = N_VOCAB as i32;
    let mut args = [arg_ptr(&mut lp), arg_ptr(&mut op), arg_ptr(&mut vocab)];
    hip.launch(
        hip.kernel("argmax_vocab_f32"),
        (count as u32, 1, 1),
        (1024, 1, 1),
        0,
        &mut args,
    )
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn launch_topk32_full(
    hip: &HipContext,
    logits: *mut c_void,
    out_vals: *mut c_void,
    out_ids: *mut c_void,
    count: usize,
    presence_bitmap: *mut c_void,
    sampling_params: *mut c_void,
    spec_tokens: *mut c_void,
    spec_count_base: i32,
) -> Result<(), String> {
    let mut lp = logits;
    let mut vp = out_vals;
    let mut ip = out_ids;
    let mut vocab = N_VOCAB as i32;
    let mut bp = presence_bitmap;
    let mut sp = sampling_params;
    let mut st = spec_tokens;
    let mut scb = spec_count_base;
    let mut args = [
        arg_ptr(&mut lp),
        arg_ptr(&mut vp),
        arg_ptr(&mut ip),
        arg_ptr(&mut vocab),
        arg_ptr(&mut bp),
        arg_ptr(&mut sp),
        arg_ptr(&mut st),
        arg_ptr(&mut scb),
    ];
    hip.launch(
        hip.kernel("topk32_vocab_f32"),
        (count as u32, 1, 1),
        (512, 1, 1),
        0,
        &mut args,
    )
}

#[inline]
pub fn launch_topk32(
    hip: &HipContext,
    logits: *mut c_void,
    out_vals: *mut c_void,
    out_ids: *mut c_void,
    count: usize,
) -> Result<(), String> {
    launch_topk32_full(
        hip,
        logits,
        out_vals,
        out_ids,
        count,
        ptr::null_mut(),
        ptr::null_mut(),
        ptr::null_mut(),
        -1,
    )
}

fn launch_ffn_gate_up_fwht(
    hip: &HipContext,
    ffn_gate_up: &Pq2GpuMatrix,
    signs_17408: &DeviceBuf,
    x_rot_f16: &DeviceBuf,
    ffn_gate_up_buf: &DeviceBuf,
    ffn_mid_rot_f16: &DeviceBuf,
    m: usize,
) -> Result<(), String> {
    launch_pq2_matmul(
        hip,
        ffn_gate_up,
        x_rot_f16.ptr(),
        ptr::null_mut(),
        ffn_gate_up_buf.ptr(),
        m,
    )?;
    let mut gu_p = ffn_gate_up_buf.ptr();
    let mut sg_p = signs_17408.ptr();
    let mut out_p = ffn_mid_rot_f16.ptr();
    let mut nff = N_FF as i32;
    let mut args = [
        arg_ptr(&mut gu_p),
        arg_ptr(&mut sg_p),
        arg_ptr(&mut out_p),
        arg_ptr(&mut nff),
    ];
    hip.launch(
        hip.kernel("swiglu_sign_fwht_f16"),
        (17, m as u32, 1),
        (256, 1, 1),
        0,
        &mut args,
    )
}

#[inline]
fn splitk_tier_and_splits(kv_pos: usize) -> (usize, i32) {
    // 4 KV heads x (15, 30, 60) = (60, 120, 240) workgroups = EXACT multiples of RX 7800 XT's 60 CUs!
    if kv_pos >= 16384 {
        (3, 60)
    } else if kv_pos >= 4096 {
        (2, 30)
    } else if kv_pos >= 256 {
        (1, 15)
    } else {
        (0, 0)
    }
}

/// Enqueue synchronized Conv1D rollback + in-place GDN state replay for `1 + n_commit` steps
/// on the untouched `S_before` bank (100% HIP-Graph-capturable!).
fn enqueue_gdn_replay(
    hip: &HipContext,
    model: &BonsaiModel,
    state: &BonsaiState,
    n_commit: usize,
) -> Result<(), String> {
    let conv_bytes = SSM_CONV_DIM * (SSM_CONV_K - 1) * 4;
    let mut n_steps = (1 + n_commit) as i32;
    let mut null_out: *mut c_void = ptr::null_mut();
    let mut gdn_idx = 0usize;

    for layer in &model.layers {
        if let LayerWeights::GatedDeltaNet {
            ssm_dt_bias,
            ssm_a,
            ..
        } = layer
        {
            hip.copy_d2d(
                state.gdn_conv_states[gdn_idx].ptr(),
                state.gdn_snap_conv[gdn_idx].ptr_at(n_commit * conv_bytes),
                conv_bytes,
            )?;
            let mut qkv_p = state.gdn_verify_qkv[gdn_idx].ptr();
            let mut ab_p = state.gdn_verify_ab[gdn_idx].ptr();
            let mut dt_p = ssm_dt_bias.ptr();
            let mut a_p = ssm_a.ptr();
            let mut st_in_p = state.active_ssm_ptr(gdn_idx);
            let mut st_out_p = st_in_p;
            if state.fp32_ssm {
                let mut args = [
                    arg_ptr(&mut qkv_p),
                    arg_ptr(&mut ab_p),
                    arg_ptr(&mut dt_p),
                    arg_ptr(&mut a_p),
                    arg_ptr(&mut st_in_p),
                    arg_ptr(&mut st_out_p),
                    arg_ptr(&mut null_out),
                    arg_ptr(&mut n_steps),
                ];
                hip.launch(
                    hip.kernel("gated_delta_net_step_f32"),
                    (48, 4, 1),
                    (128, 1, 1),
                    0,
                    &mut args,
                )?;
            } else {
                let mut sc_in_p = state.active_ssm_scales_ptr(gdn_idx);
                let mut sc_out_p = sc_in_p;
                let mut args = [
                    arg_ptr(&mut qkv_p),
                    arg_ptr(&mut ab_p),
                    arg_ptr(&mut dt_p),
                    arg_ptr(&mut a_p),
                    arg_ptr(&mut st_in_p),
                    arg_ptr(&mut sc_in_p),
                    arg_ptr(&mut st_out_p),
                    arg_ptr(&mut sc_out_p),
                    arg_ptr(&mut null_out),
                    arg_ptr(&mut n_steps),
                ];
                hip.launch(
                    hip.kernel("gated_delta_net_step"),
                    (48, 4, 1),
                    (128, 1, 1),
                    0,
                    &mut args,
                )?;
            }
            gdn_idx += 1;
        }
    }
    Ok(())
}

// ============================================================================
// Core Trunk Kernel Enqueue (Pure GPU ops — 100% HIP-Graph-capturable!)
// ============================================================================
#[allow(clippy::too_many_arguments)]
/// Choose Split-KV count for small-M prefill (M = 6..448) at deep context (kv_pos >= 4096)
/// so incremental agent follow-ups fill all 60 CUs on gfx1101 with ZERO extra VRAM
/// (reuses unused `state.ffn_gate_up` and `state.ffn_mid_f32` during FullAttention).
#[inline]
pub fn prefill_splitk_splits(m: usize, kv_pos: usize, max_batch: usize) -> usize {
    if m <= MAX_MTP_DRAFT + 1 || kv_pos < 4096 {
        return 1;
    }
    let q_blocks = (m + 31) / 32;
    if 4 * q_blocks >= 60 {
        return 1;
    }
    let target = if q_blocks <= 7 {
        15 / q_blocks
    } else if q_blocks <= 10 {
        3
    } else {
        1
    };
    let max_fit = (max_batch * 2 * N_FF) / (m * N_HEAD * HEAD_DIM);
    let max_by_kv = ((kv_pos + m) / 128).max(1);
    target.min(max_fit).min(max_by_kv).max(1)
}

fn enqueue_trunk_body(
    hip: &HipContext,
    model: &BonsaiModel,
    state: &BonsaiState,
    m: usize,
    compute_logits_count: usize,
    record_gdn_snaps: bool,
    logit_tail: LogitTail,
    attn_splits: i32,
) -> Result<(), String> {
    let mut gdn_idx = 0usize;

    for layer in &model.layers {
        match layer {
            LayerWeights::GatedDeltaNet {
                attn_norm,
                qkv_gate,
                ssm_alpha_beta,
                ssm_conv1d,
                ssm_dt_bias,
                ssm_a,
                ssm_norm,
                ssm_out,
                post_attn_norm,
                ffn_gate_up,
                ffn_down,
            } => {
                launch_rmsnorm_fwht_5120(
                    hip,
                    state.x.ptr(),
                    attn_norm.ptr(),
                    model.signs_5120.ptr(),
                    state.x_rot_f16.ptr(),
                    state.x_norm.ptr(),
                    m,
                )?;
                launch_pq2_matmul(
                    hip,
                    qkv_gate,
                    state.x_rot_f16.ptr(),
                    ptr::null_mut(),
                    state.qkv_buf.ptr(),
                    m,
                )?;
                // Fused Conv1D+SiLU+L2Norm (blocks 0..79) AND FP16 ssm_alpha_beta (blocks 80..175) in ONE launch!
                let qkv_conv_ptr = if record_gdn_snaps {
                    state.gdn_verify_qkv[gdn_idx].ptr()
                } else {
                    state.gdn_qkv_conv.ptr()
                };
                let ab_out_ptr = if record_gdn_snaps {
                    state.gdn_verify_ab[gdn_idx].ptr()
                } else {
                    state.gdn_alpha_beta.ptr()
                };
                {
                    let mut qkv_p = state.qkv_buf.ptr();
                    let mut cw_p = ssm_conv1d.ptr();
                    let mut cs_p = state.gdn_conv_states[gdn_idx].ptr();
                    let mut snap_p = if record_gdn_snaps {
                        state.gdn_snap_conv[gdn_idx].ptr()
                    } else {
                        ptr::null_mut()
                    };
                    let mut out_p = qkv_conv_ptr;
                    let mut abw_p = ssm_alpha_beta.ptr();
                    let mut xn_p = state.x_norm.ptr();
                    let mut abo_p = ab_out_ptr;
                    let mut mi = m as i32;
                    let mut eps = RMS_EPS;
                    let mut args = [
                        arg_ptr(&mut qkv_p),
                        arg_ptr(&mut cw_p),
                        arg_ptr(&mut cs_p),
                        arg_ptr(&mut snap_p),
                        arg_ptr(&mut out_p),
                        arg_ptr(&mut abw_p),
                        arg_ptr(&mut xn_p),
                        arg_ptr(&mut abo_p),
                        arg_ptr(&mut mi),
                        arg_ptr(&mut eps),
                    ];
                    let conv_k = if m > MAX_MTP_DRAFT + 1 && !record_gdn_snaps {
                        "gdn_conv1d_and_alpha_beta_prefill"
                    } else {
                        "gdn_conv1d_and_alpha_beta"
                    };
                    hip.launch(
                        hip.kernel(conv_k),
                        (176, 1, 1),
                        (128, 1, 1),
                        0,
                        &mut args,
                    )?;
                }
                {
                    let mut qkv_p = qkv_conv_ptr;
                    let mut ab_p = ab_out_ptr;
                    let mut dt_p = ssm_dt_bias.ptr();
                    let mut a_p = ssm_a.ptr();
                    let mut st_in_p = state.active_ssm_ptr(gdn_idx);
                    let mut st_out_p = if record_gdn_snaps {
                        state.alt_ssm_ptr(gdn_idx)
                    } else {
                        st_in_p
                    };
                    let mut out_p = state.attn_out.ptr();
                    let mut mi = m as i32;
                    if state.fp32_ssm {
                        if m > MAX_MTP_DRAFT + 1 && !record_gdn_snaps {
                            let mut args = [
                                arg_ptr(&mut qkv_p),
                                arg_ptr(&mut ab_p),
                                arg_ptr(&mut dt_p),
                                arg_ptr(&mut a_p),
                                arg_ptr(&mut st_in_p),
                                arg_ptr(&mut out_p),
                                arg_ptr(&mut mi),
                            ];
                            hip.launch(
                                hip.kernel("gated_delta_net_prefill_f32"),
                                (48, 8, 1),
                                (128, 1, 1),
                                0,
                                &mut args,
                            )?;
                        } else {
                            let mut args = [
                                arg_ptr(&mut qkv_p),
                                arg_ptr(&mut ab_p),
                                arg_ptr(&mut dt_p),
                                arg_ptr(&mut a_p),
                                arg_ptr(&mut st_in_p),
                                arg_ptr(&mut st_out_p),
                                arg_ptr(&mut out_p),
                                arg_ptr(&mut mi),
                            ];
                            hip.launch(
                                hip.kernel("gated_delta_net_step_f32"),
                                (48, if m <= 7 { 4 } else { 1 }, 1),
                                (128, 1, 1),
                                0,
                                &mut args,
                            )?;
                        }
                    } else {
                        let mut sc_in_p = state.active_ssm_scales_ptr(gdn_idx);
                        let mut sc_out_p = if record_gdn_snaps {
                            state.alt_ssm_scales_ptr(gdn_idx)
                        } else {
                            sc_in_p
                        };
                        if m > MAX_MTP_DRAFT + 1 && !record_gdn_snaps {
                            let mut args = [
                                arg_ptr(&mut qkv_p),
                                arg_ptr(&mut ab_p),
                                arg_ptr(&mut dt_p),
                                arg_ptr(&mut a_p),
                                arg_ptr(&mut st_in_p),
                                arg_ptr(&mut sc_in_p),
                                arg_ptr(&mut out_p),
                                arg_ptr(&mut mi),
                            ];
                            hip.launch(
                                hip.kernel("gated_delta_net_prefill"),
                                (48, 8, 1),
                                (128, 1, 1),
                                0,
                                &mut args,
                            )?;
                        } else {
                            let mut args = [
                                arg_ptr(&mut qkv_p),
                                arg_ptr(&mut ab_p),
                                arg_ptr(&mut dt_p),
                                arg_ptr(&mut a_p),
                                arg_ptr(&mut st_in_p),
                                arg_ptr(&mut sc_in_p),
                                arg_ptr(&mut st_out_p),
                                arg_ptr(&mut sc_out_p),
                                arg_ptr(&mut out_p),
                                arg_ptr(&mut mi),
                            ];
                            hip.launch(
                                hip.kernel("gated_delta_net_step"),
                                (48, if m <= 7 { 4 } else { 1 }, 1),
                                (128, 1, 1),
                                0,
                                &mut args,
                            )?;
                        }
                    }
                }
                {
                    let mut go_p = state.attn_out.ptr();
                    let mut qkvz_p = state.qkv_buf.ptr();
                    let mut nw_p = ssm_norm.ptr();
                    let mut sg_p = model.signs_6144.ptr();
                    let mut out_p = state.rot_6144_f16.ptr();
                    let mut eps = RMS_EPS;
                    let mut args = [
                        arg_ptr(&mut go_p),
                        arg_ptr(&mut qkvz_p),
                        arg_ptr(&mut nw_p),
                        arg_ptr(&mut sg_p),
                        arg_ptr(&mut out_p),
                        arg_ptr(&mut eps),
                    ];
                    hip.launch(
                        hip.kernel("gdn_norm_gate_perm_fwht_6144"),
                        (6, m as u32, 1),
                        (256, 1, 1),
                        0,
                        &mut args,
                    )?;
                }
                launch_pq2_matmul(
                    hip,
                    ssm_out,
                    state.rot_6144_f16.ptr(),
                    state.x.ptr(),
                    state.x.ptr(),
                    m,
                )?;
                launch_rmsnorm_fwht_5120(
                    hip,
                    state.x.ptr(),
                    post_attn_norm.ptr(),
                    model.signs_5120.ptr(),
                    state.x_rot_f16.ptr(),
                    ptr::null_mut(),
                    m,
                )?;
                launch_ffn_gate_up_fwht(
                    hip,
                    ffn_gate_up,
                    &model.signs_17408,
                    &state.x_rot_f16,
                    &state.ffn_gate_up,
                    &state.ffn_mid_rot_f16,
                    m,
                )?;
                launch_pq2_ffn_down(
                    hip,
                    ffn_down,
                    state.ffn_mid_rot_f16.ptr(),
                    state.x.ptr(),
                    state.x.ptr(),
                    state.logits.ptr(),
                    m,
                )?;
                gdn_idx += 1;
            }

            LayerWeights::FullAttention {
                attn_norm,
                qkv,
                q_norm,
                k_norm,
                attn_output,
                post_attn_norm,
                ffn_gate_up,
                ffn_down,
                full_attn_idx,
            } => {
                launch_rmsnorm_fwht_5120(
                    hip,
                    state.x.ptr(),
                    attn_norm.ptr(),
                    model.signs_5120.ptr(),
                    state.x_rot_f16.ptr(),
                    ptr::null_mut(),
                    m,
                )?;
                launch_pq2_matmul(
                    hip,
                    qkv,
                    state.x_rot_f16.ptr(),
                    ptr::null_mut(),
                    state.qkv_buf.ptr(),
                    m,
                )?;
                {
                    let mut qkv_p = state.qkv_buf.ptr();
                    let mut qnw_p = q_norm.ptr();
                    let mut knw_p = k_norm.ptr();
                    let mut pos_p = state.pos_3d_dev.ptr();
                    let mut qo_p = state.attn_q.ptr();
                    let mut qo_f16_p = if m > MAX_MTP_DRAFT + 1 {
                        state.attn_q_f16.ptr()
                    } else {
                        ptr::null_mut()
                    };
                    let mut kc_p = state.k_caches[*full_attn_idx].ptr();
                    let mut ks_p = state.k_scales[*full_attn_idx].ptr();
                    let mut vc_p = state.v_caches[*full_attn_idx].ptr();
                    let mut vs_p = state.v_scales[*full_attn_idx].ptr();
                    let mut kvp_p = state.kv_pos_dev.ptr();
                    let mut eps = RMS_EPS;
                    let mut max_ctx = state.kv_stride as i32;
                    let mut args = [
                        arg_ptr(&mut qkv_p),
                        arg_ptr(&mut qnw_p),
                        arg_ptr(&mut knw_p),
                        arg_ptr(&mut pos_p),
                        arg_ptr(&mut qo_p),
                        arg_ptr(&mut qo_f16_p),
                        arg_ptr(&mut kc_p),
                        arg_ptr(&mut ks_p),
                        arg_ptr(&mut vc_p),
                        arg_ptr(&mut vs_p),
                        arg_ptr(&mut kvp_p),
                        arg_ptr(&mut eps),
                        arg_ptr(&mut max_ctx),
                    ];
                    hip.launch(
                        hip.kernel("full_attn_qknorm_imrope_kvwrite"),
                        (28, m as u32, 1),
                        (256, 1, 1),
                        0,
                        &mut args,
                    )?;
                }
                if m > MAX_MTP_DRAFT + 1 {
                    let q_blocks = (m + 31) / 32;
                    let prefill_splits = prefill_splitk_splits(m, state.kv_pos, state.max_batch);
                    let mut q_p = state.attn_q_f16.ptr();
                    let mut kc_p = state.k_caches[*full_attn_idx].ptr();
                    let mut ks_p = state.k_scales[*full_attn_idx].ptr();
                    let mut vc_p = state.v_caches[*full_attn_idx].ptr();
                    let mut vs_p = state.v_scales[*full_attn_idx].ptr();
                    let mut out_p = state.attn_out.ptr();
                    let mut kvp_p = state.kv_pos_dev.ptr();
                    let mut mi = m as i32;
                    let mut max_ctx = state.kv_stride as i32;
                    if prefill_splits > 1 {
                        // Reuse unused FFN scratch buffers for Split-KV partials -> ZERO extra VRAM!
                        let mut po_p = state.ffn_gate_up.ptr();
                        let mut pml_p = state.ffn_mid_f32.ptr();
                        let mut ns = prefill_splits as i32;
                        let mut a1 = [
                            arg_ptr(&mut q_p),
                            arg_ptr(&mut kc_p),
                            arg_ptr(&mut ks_p),
                            arg_ptr(&mut vc_p),
                            arg_ptr(&mut vs_p),
                            arg_ptr(&mut po_p),
                            arg_ptr(&mut pml_p),
                            arg_ptr(&mut kvp_p),
                            arg_ptr(&mut mi),
                            arg_ptr(&mut max_ctx),
                            arg_ptr(&mut ns),
                        ];
                        hip.launch(
                            hip.kernel("full_attn_flash_prefill_q8_splitk"),
                            (q_blocks as u32, 4, prefill_splits as u32),
                            (384, 1, 1),
                            0,
                            &mut a1,
                        )?;
                        let mut a2 = [
                            arg_ptr(&mut po_p),
                            arg_ptr(&mut pml_p),
                            arg_ptr(&mut out_p),
                            arg_ptr(&mut mi),
                            arg_ptr(&mut ns),
                        ];
                        hip.launch(
                            hip.kernel("full_attn_flash_prefill_splitk_reduce"),
                            (24, m as u32, 1),
                            (256, 1, 1),
                            0,
                            &mut a2,
                        )?;
                    } else {
                        let mut args = [
                            arg_ptr(&mut q_p),
                            arg_ptr(&mut kc_p),
                            arg_ptr(&mut ks_p),
                            arg_ptr(&mut vc_p),
                            arg_ptr(&mut vs_p),
                            arg_ptr(&mut out_p),
                            arg_ptr(&mut kvp_p),
                            arg_ptr(&mut mi),
                            arg_ptr(&mut max_ctx),
                        ];
                        hip.launch(
                            hip.kernel("full_attn_flash_prefill_q8"),
                            (q_blocks as u32, 4, 1),
                            (384, 1, 1),
                            0,
                            &mut args,
                        )?;
                    }
                } else if attn_splits > 0 {
                    let mut q_p = state.attn_q.ptr();
                    let mut kc_p = state.k_caches[*full_attn_idx].ptr();
                    let mut ks_p = state.k_scales[*full_attn_idx].ptr();
                    let mut vc_p = state.v_caches[*full_attn_idx].ptr();
                    let mut vs_p = state.v_scales[*full_attn_idx].ptr();
                    let mut po_p = state.attn_split_o.ptr();
                    let mut pml_p = state.attn_split_ml.ptr();
                    let mut kvp_p = state.kv_pos_dev.ptr();
                    let mut ns = if m >= 3 && m <= 5 {
                        // wmma_g2 (2 WGs/CU): 4 KV heads x 30 splits = 120 blocks (exact 2x 60 CUs)
                        attn_splits.min(30)
                    } else if m >= 6 && m <= 7 {
                        // wmma_g3 (384 thr, 12 waves/WG): 4 x 60 = 240 blocks cuts straggler tail (-7-9% at 32K..98K!)
                        attn_splits.min(60)
                    } else {
                        attn_splits
                    };
                    let mut max_ctx = state.kv_stride as i32;
                    let mut args = [
                        arg_ptr(&mut q_p),
                        arg_ptr(&mut kc_p),
                        arg_ptr(&mut ks_p),
                        arg_ptr(&mut vc_p),
                        arg_ptr(&mut vs_p),
                        arg_ptr(&mut po_p),
                        arg_ptr(&mut pml_p),
                        arg_ptr(&mut kvp_p),
                        arg_ptr(&mut ns),
                        arg_ptr(&mut max_ctx),
                    ];
                    if m >= 2 && m <= 7 {
                        let mut mi = m as i32;
                        let mut margs = [
                            arg_ptr(&mut q_p),
                            arg_ptr(&mut kc_p),
                            arg_ptr(&mut ks_p),
                            arg_ptr(&mut vc_p),
                            arg_ptr(&mut vs_p),
                            arg_ptr(&mut po_p),
                            arg_ptr(&mut pml_p),
                            arg_ptr(&mut kvp_p),
                            arg_ptr(&mut ns),
                            arg_ptr(&mut max_ctx),
                            arg_ptr(&mut mi),
                        ];
                        let (wk, wthr) = if m <= 2 {
                            ("full_attn_gqa_splitk_wmma_g1", 128u32)
                        } else if m <= 5 {
                            ("full_attn_gqa_splitk_wmma_g2", 256u32)
                        } else {
                            ("full_attn_gqa_splitk_wmma_g3", 384u32)
                        };
                        hip.launch(
                            hip.kernel(wk),
                            (4, ns as u32, 1),
                            (wthr, 1, 1),
                            0,
                            &mut margs,
                        )?;
                    } else {
                        hip.launch(
                            hip.kernel("full_attn_gqa_splitk"),
                            (4, ns as u32, m as u32),
                            (192, 1, 1),
                            0,
                            &mut args,
                        )?;
                    }

                    let mut out_p = state.attn_out.ptr();
                    let mut rargs = [
                        arg_ptr(&mut po_p),
                        arg_ptr(&mut pml_p),
                        arg_ptr(&mut out_p),
                        arg_ptr(&mut ns),
                    ];
                    hip.launch(
                        hip.kernel("full_attn_gqa_splitk_reduce"),
                        (24, m as u32, 1),
                        (256, 1, 1),
                        0,
                        &mut rargs,
                    )?;
                } else {
                    let mut q_p = state.attn_q.ptr();
                    let mut kc_p = state.k_caches[*full_attn_idx].ptr();
                    let mut ks_p = state.k_scales[*full_attn_idx].ptr();
                    let mut vc_p = state.v_caches[*full_attn_idx].ptr();
                    let mut vs_p = state.v_scales[*full_attn_idx].ptr();
                    let mut out_p = state.attn_out.ptr();
                    let mut kvp_p = state.kv_pos_dev.ptr();
                    let mut mi = m as i32;
                    let mut max_ctx = state.kv_stride as i32;
                    let mut args = [
                        arg_ptr(&mut q_p),
                        arg_ptr(&mut kc_p),
                        arg_ptr(&mut ks_p),
                        arg_ptr(&mut vc_p),
                        arg_ptr(&mut vs_p),
                        arg_ptr(&mut out_p),
                        arg_ptr(&mut kvp_p),
                        arg_ptr(&mut mi),
                        arg_ptr(&mut max_ctx),
                    ];
                    hip.launch(
                        hip.kernel("full_attn_flash"),
                        (24, m as u32, 1),
                        (256, 1, 1),
                        0,
                        &mut args,
                    )?;
                }
                {
                    let mut ao_p = state.attn_out.ptr();
                    let mut qkv_p = state.qkv_buf.ptr();
                    let mut sg_p = model.signs_6144.ptr();
                    let mut out_p = state.rot_6144_f16.ptr();
                    let mut qkv_stride = 14336i32;
                    let mut args = [
                        arg_ptr(&mut ao_p),
                        arg_ptr(&mut qkv_p),
                        arg_ptr(&mut sg_p),
                        arg_ptr(&mut out_p),
                        arg_ptr(&mut qkv_stride),
                    ];
                    hip.launch(
                        hip.kernel("attn_gate_sign_fwht_6144"),
                        (6, m as u32, 1),
                        (256, 1, 1),
                        0,
                        &mut args,
                    )?;
                }
                launch_pq2_matmul(
                    hip,
                    attn_output,
                    state.rot_6144_f16.ptr(),
                    state.x.ptr(),
                    state.x.ptr(),
                    m,
                )?;
                launch_rmsnorm_fwht_5120(
                    hip,
                    state.x.ptr(),
                    post_attn_norm.ptr(),
                    model.signs_5120.ptr(),
                    state.x_rot_f16.ptr(),
                    ptr::null_mut(),
                    m,
                )?;
                launch_ffn_gate_up_fwht(
                    hip,
                    ffn_gate_up,
                    &model.signs_17408,
                    &state.x_rot_f16,
                    &state.ffn_gate_up,
                    &state.ffn_mid_rot_f16,
                    m,
                )?;
                launch_pq2_ffn_down(
                    hip,
                    ffn_down,
                    state.ffn_mid_rot_f16.ptr(),
                    state.x.ptr(),
                    state.x.ptr(),
                    state.logits.ptr(),
                    m,
                )?;
            }
        }
    }

    if compute_logits_count > 0 {
        let start_row = m - compute_logits_count;
        if start_row > 0 {
            launch_rmsnorm_f32(
                hip,
                state.x.ptr(),
                model.output_norm.ptr(),
                state.h_nextn.ptr(),
                N_EMBD,
                start_row,
            )?;
        }
        launch_rmsnorm_fwht_5120(
            hip,
            state.x.ptr_at(start_row * N_EMBD * 4),
            model.output_norm.ptr(),
            model.signs_5120.ptr(),
            state.x_rot_f16.ptr(),
            state.h_nextn.ptr_at(start_row * N_EMBD * 4),
            compute_logits_count,
        )?;
        launch_pq2_matmul(
            hip,
            &model.output,
            state.x_rot_f16.ptr(),
            ptr::null_mut(),
            state.logits.ptr(),
            compute_logits_count,
        )?;
        match logit_tail {
            LogitTail::Argmax => {
                launch_argmax(hip, state.logits.ptr(), state.argmax_dev.ptr(), compute_logits_count)?;
            }
            LogitTail::TopK32 => {
                let spec_base = if compute_logits_count > 1 { 0 } else { -1 };
                launch_topk32_full(
                    hip,
                    state.logits.ptr(),
                    state.topk_vals_dev.ptr(),
                    state.topk_ids_dev.ptr(),
                    compute_logits_count,
                    state.presence_bitmap_dev.ptr(),
                    state.sampling_params_dev.ptr(),
                    state.spec_tokens_dev.ptr(),
                    spec_base,
                )?;
            }
            LogitTail::None => {}
        }
    } else {
        launch_rmsnorm_f32(
            hip,
            state.x.ptr(),
            model.output_norm.ptr(),
            state.h_nextn.ptr(),
            N_EMBD,
            m,
        )?;
    }

    Ok(())
}

pub fn forward_trunk_from_x(
    hip: &HipContext,
    model: &BonsaiModel,
    state: &mut BonsaiState,
    m: usize,
    compute_logits_count: usize,
    record_gdn_snaps: bool,
) -> Result<(), String> {
    assert!(m >= 1 && m <= state.max_batch);
    assert!(state.kv_pos + m <= state.max_ctx, "Context length exceeded");

    let kv_pos_i32 = [state.kv_pos as i32];
    hip.upload_async(&state.kv_pos_dev, &kv_pos_i32)?;
    let (_, attn_splits) = splitk_tier_and_splits(state.kv_pos);
    enqueue_trunk_body(
        hip,
        model,
        state,
        m,
        compute_logits_count,
        record_gdn_snaps,
        LogitTail::None,
        attn_splits,
    )?;
    state.kv_pos += m;
    Ok(())
}

/// Fast HIP-Graph-accelerated single-token decode (greedy, GPU top-32, or raw logits)!
#[allow(clippy::too_many_arguments)]
pub fn decode_step_m1(
    hip: &HipContext,
    model: &BonsaiModel,
    state: &mut BonsaiState,
    token: u32,
    pos_3d: [i32; 3],
    greedy: bool,
    use_gpu_topk: bool,
    use_graph: bool,
) -> Result<Option<u32>, String> {
    assert!(state.kv_pos + 1 <= state.max_ctx);

    // Stage token, pos_3d, kv_pos into pinned memory & upload async
    {
        let s = state.host_small_in.as_mut_slice::<i32>(5);
        s[0] = token as i32;
        s[1] = pos_3d[0];
        s[2] = pos_3d[1];
        s[3] = pos_3d[2];
        s[4] = state.kv_pos as i32;
    }
    let s = state.host_small_in.as_slice::<i32>(5);
    hip.upload_async(&state.tokens_dev, &s[0..1])?;
    hip.upload_async(&state.pos_3d_dev, &s[1..4])?;
    hip.upload_async(&state.kv_pos_dev, &s[4..5])?;

    let (slot, attn_splits) = splitk_tier_and_splits(state.kv_pos);
    let parity = state.gdn_parity;
    let tail = if greedy {
        LogitTail::Argmax
    } else if use_gpu_topk {
        LogitTail::TopK32
    } else {
        LogitTail::None
    };

    if use_graph {
        let need_capture = match tail {
            LogitTail::Argmax => state.graph_decode_m1_greedy[parity][slot].is_none(),
            LogitTail::TopK32 => state.graph_decode_m1_topk32[parity][slot].is_none(),
            LogitTail::None => state.graph_decode_m1_logits[parity][slot].is_none(),
        };
        if need_capture {
            hip.sync()?;
            hip.begin_capture()?;
            launch_embed_tokens(hip, model, state.tokens_dev.ptr(), state.x.ptr(), 1)?;
            enqueue_trunk_body(hip, model, state, 1, 1, false, tail, attn_splits)?;
            let exec = hip.end_capture()?;
            match tail {
                LogitTail::Argmax => state.graph_decode_m1_greedy[parity][slot] = Some(exec),
                LogitTail::TopK32 => state.graph_decode_m1_topk32[parity][slot] = Some(exec),
                LogitTail::None => state.graph_decode_m1_logits[parity][slot] = Some(exec),
            }
        }
        let g = match tail {
            LogitTail::Argmax => state.graph_decode_m1_greedy[parity][slot].as_ref().unwrap(),
            LogitTail::TopK32 => state.graph_decode_m1_topk32[parity][slot].as_ref().unwrap(),
            LogitTail::None => state.graph_decode_m1_logits[parity][slot].as_ref().unwrap(),
        };
        hip.launch_graph(g)?;
    } else {
        launch_embed_tokens(hip, model, state.tokens_dev.ptr(), state.x.ptr(), 1)?;
        enqueue_trunk_body(hip, model, state, 1, 1, false, tail, attn_splits)?;
    }

    state.kv_pos += 1;

    match tail {
        LogitTail::Argmax => {
            let out_slice = state.host_argmax.as_mut_slice::<i32>(1);
            hip.download_async(out_slice, &state.argmax_dev)?;
            hip.sync()?;
            Ok(Some(state.host_argmax.as_slice::<i32>(1)[0] as u32))
        }
        LogitTail::TopK32 => {
            download_topk32_gpu(hip, state, 1)?;
            Ok(None)
        }
        LogitTail::None => Ok(None),
    }
}

/// Fast HIP-Graph-accelerated MTP verification pass for M = 2..5 tokens (with GDN snapshots + GPU argmax or GPU top-32)!
#[allow(clippy::too_many_arguments)]
pub fn verify_batch_mtp(
    hip: &HipContext,
    model: &BonsaiModel,
    state: &mut BonsaiState,
    tokens: &[u32],
    pos_3d: &[[i32; 3]],
    greedy: bool,
    use_gpu_topk: bool,
    use_graph: bool,
) -> Result<Vec<u32>, String> {
    let m = tokens.len();
    assert!(m >= 2 && m <= MAX_MTP_DRAFT + 1);
    assert!(state.kv_pos + m <= state.max_ctx);

    // Stage tokens, pos_3d, kv_pos, and spec_tokens (tokens[1..m]) into pinned memory so async H2D DMA never races!
    {
        let s = state.host_small_in.as_mut_slice::<i32>(48);
        for (i, &t) in tokens.iter().enumerate() {
            s[i] = t as i32;
        }
        for (i, p) in pos_3d.iter().enumerate() {
            s[8 + i * 3 + 0] = p[0];
            s[8 + i * 3 + 1] = p[1];
            s[8 + i * 3 + 2] = p[2];
        }
        s[32] = state.kv_pos as i32;
    }
    let s = state.host_small_in.as_slice::<i32>(48);
    hip.upload_async(&state.tokens_dev, &s[0..m])?;
    if use_gpu_topk && !greedy && m > 1 {
        hip.upload_async(&state.spec_tokens_dev, &s[1..m])?;
    }
    hip.upload_async(&state.pos_3d_dev, &s[8..8 + m * 3])?;
    hip.upload_async(&state.kv_pos_dev, &s[32..33])?;

    let (sk_idx, attn_splits) = splitk_tier_and_splits(state.kv_pos);
    let m_idx = m - 2;
    let parity = state.gdn_parity;
    let tail = if greedy {
        LogitTail::Argmax
    } else if use_gpu_topk {
        LogitTail::TopK32
    } else {
        LogitTail::None
    };

    if use_graph {
        let need_capture = match tail {
            LogitTail::Argmax => state.graph_verify_batch[parity][m_idx][sk_idx].is_none(),
            LogitTail::TopK32 => state.graph_verify_batch_topk32[parity][m_idx][sk_idx].is_none(),
            LogitTail::None => state.graph_verify_batch_logits[parity][m_idx][sk_idx].is_none(),
        };
        if need_capture {
            hip.sync()?;
            hip.begin_capture()?;
            launch_embed_tokens(hip, model, state.tokens_dev.ptr(), state.x.ptr(), m)?;
            enqueue_trunk_body(hip, model, state, m, m, true, tail, attn_splits)?;
            let exec = hip.end_capture()?;
            match tail {
                LogitTail::Argmax => state.graph_verify_batch[parity][m_idx][sk_idx] = Some(exec),
                LogitTail::TopK32 => {
                    state.graph_verify_batch_topk32[parity][m_idx][sk_idx] = Some(exec);
                }
                LogitTail::None => {
                    state.graph_verify_batch_logits[parity][m_idx][sk_idx] = Some(exec);
                }
            }
        }
        let g = match tail {
            LogitTail::Argmax => state.graph_verify_batch[parity][m_idx][sk_idx].as_ref().unwrap(),
            LogitTail::TopK32 => {
                state.graph_verify_batch_topk32[parity][m_idx][sk_idx].as_ref().unwrap()
            }
            LogitTail::None => {
                state.graph_verify_batch_logits[parity][m_idx][sk_idx].as_ref().unwrap()
            }
        };
        hip.launch_graph(g)?;
    } else {
        launch_embed_tokens(hip, model, state.tokens_dev.ptr(), state.x.ptr(), m)?;
        enqueue_trunk_body(hip, model, state, m, m, true, tail, attn_splits)?;
    }

    state.kv_pos += m;

    match tail {
        LogitTail::Argmax => {
            let out_slice = state.host_argmax.as_mut_slice::<i32>(m);
            hip.download_async(out_slice, &state.argmax_dev)?;
            hip.sync()?;
            Ok(state
                .host_argmax
                .as_slice::<i32>(m)
                .iter()
                .map(|&x| x as u32)
                .collect())
        }
        LogitTail::TopK32 => {
            download_topk32_gpu(hip, state, m)?;
            Ok(Vec::new())
        }
        LogitTail::None => Ok(Vec::new()),
    }
}

pub fn argmax_logits_gpu(
    hip: &HipContext,
    state: &mut BonsaiState,
    count: usize,
) -> Result<Vec<u32>, String> {
    launch_argmax(hip, state.logits.ptr(), state.argmax_dev.ptr(), count)?;
    let out_slice = state.host_argmax.as_mut_slice::<i32>(count);
    hip.download_async(out_slice, &state.argmax_dev)?;
    hip.sync()?;
    Ok(state
        .host_argmax
        .as_slice::<i32>(count)
        .iter()
        .map(|&x| x as u32)
        .collect())
}

/// Download already-computed top-32 `(vals, ids)` (`count * 256` bytes) via pinned memory.
#[inline]
pub fn download_topk32_gpu(
    hip: &HipContext,
    state: &mut BonsaiState,
    count: usize,
) -> Result<(), String> {
    let n = count * TOPK_GPU;
    let vals_slice = state.host_topk_vals.as_mut_slice::<f32>(n);
    hip.download_async(vals_slice, &state.topk_vals_dev)?;
    let ids_slice = state.host_topk_ids.as_mut_slice::<i32>(n);
    hip.download_async(ids_slice, &state.topk_ids_dev)?;
    hip.sync()
}

/// Extract exact sorted top-32 `(vals, ids)` on GPU for `count` rows (`1..=5`) and download
/// only `count * 256` bytes via pinned memory into `state.host_topk_vals` / `state.host_topk_ids`.
pub fn topk32_logits_gpu(
    hip: &HipContext,
    state: &mut BonsaiState,
    count: usize,
) -> Result<(), String> {
    launch_topk32_full(
        hip,
        state.logits.ptr(),
        state.topk_vals_dev.ptr(),
        state.topk_ids_dev.ptr(),
        count,
        state.presence_bitmap_dev.ptr(),
        state.sampling_params_dev.ptr(),
        ptr::null_mut(),
        -1,
    )?;
    download_topk32_gpu(hip, state, count)
}

/// Fast zero-weight Prompt-Lookup / N-gram drafter (ideal for coding agents, edits & RAG!).
/// Searches backward in `history` (with `next_tok` as the query tail) for the most recent
/// matching n-gram (trying lengths 4, 3, 2) and returns up to `max_k` continuation tokens.
pub fn draft_prompt_lookup(
    history: &[u32],
    next_tok: u32,
    max_k: usize,
    is_stop: impl Fn(u32) -> bool,
) -> Vec<u32> {
    let hlen = history.len();
    if max_k == 0 || hlen < 3 {
        return Vec::new();
    }
    for n in [4usize, 3, 2] {
        if hlen < n {
            continue;
        }
        let prefix_len = n - 1;
        let q_prefix = &history[hlen - prefix_len..hlen];
        let max_start = hlen.saturating_sub(n + 1);
        for pos in (0..=max_start).rev() {
            if history[pos + prefix_len] == next_tok
                && history[pos..pos + prefix_len] == *q_prefix
            {
                let start = pos + n;
                let take = max_k.min(hlen - start);
                let mut drafts = Vec::with_capacity(take);
                for &t in &history[start..start + take] {
                    drafts.push(t);
                    if is_stop(t) {
                        break;
                    }
                }
                if !drafts.is_empty() {
                    return drafts;
                }
            }
        }
    }
    Vec::new()
}

/// High-confidence single-pass 4-gram prompt-lookup drafter for Hybrid Lookup+MTP mode.
/// Requires an exact 4-token match and at least `min_drafts` continuation tokens so
/// fresh prose/code never suffers false 3-gram hits while copied spans (code edits,
/// RAG/web-search summaries, tool arguments) draft up to 4 tokens in ~10 us.
pub fn draft_prompt_lookup_strong(
    history: &[u32],
    next_tok: u32,
    max_k: usize,
    min_drafts: usize,
    is_stop: impl Fn(u32) -> bool,
) -> Vec<u32> {
    let hlen = history.len();
    if max_k == 0 || min_drafts == 0 || hlen < 4 {
        return Vec::new();
    }
    let q2 = history[hlen - 1];
    let q1 = history[hlen - 2];
    let q0 = history[hlen - 3];
    let min_pos = hlen.saturating_sub(65536);
    let max_pos = hlen.saturating_sub(4);

    for pos in (min_pos..=max_pos).rev() {
        if history[pos + 3] == next_tok
            && history[pos + 2] == q2
            && history[pos + 1] == q1
            && history[pos] == q0
        {
            let start = pos + 4;
            if start + min_drafts <= hlen {
                let take = max_k.min(hlen - start);
                let mut drafts = Vec::with_capacity(take);
                for &t in &history[start..start + take] {
                    drafts.push(t);
                    if is_stop(t) {
                        break;
                    }
                }
                if drafts.len() >= min_drafts {
                    return drafts;
                }
            }
        }
    }
    Vec::new()
}

// ============================================================================
// MTP (blk.64) Forward Pass (supports KV-only prompt catch-up + chained drafting!)
// ============================================================================

/// Run `blk.64` MTP layer on `m` rows:
///   - `tok_ids`: if `Some(ids)`, embeds `ids` into `state.mtp_e`. If `None`, assumes `state.mtp_e`
///     was already populated by caller (e.g. mixed text+visual prompt catch-up!).
///   - `h_in_ptr`: device pointer to `[m, 5120]` hidden states `h_nextn`
///   - `pos_3d`: 3D M-RoPE positions for these `m` rows
///   - `compute_draft_token`: if `false`, runs fast KV-only catch-up (stops right after KV write!).
///     If `true`, completes attention + FFN + shared_head_norm + LM head + argmax on last row!
/// Enqueue full `m = 1..=5` blk.64 MTP draft step (100% HIP-Graph-capturable!).
/// Assumes `state.tokens_dev`, `state.pos_3d_dev`, `state.mtp_kv_pos_dev`, and
/// `state.mtp_last_kv_pos_dev` are uploaded.
fn enqueue_mtp_draft(
    hip: &HipContext,
    model: &BonsaiModel,
    mtp: &MtpLayerWeights,
    state: &BonsaiState,
    h_in_ptr: *mut c_void,
    m: usize,
    mtp_splits: i32,
    logit_tail: LogitTail,
) -> Result<(), String> {
    let last = m - 1;
    launch_embed_tokens(hip, model, state.tokens_dev.ptr(), state.mtp_e.ptr(), m)?;
    launch_rmsnorm_f32(hip, state.mtp_e.ptr(), mtp.enorm.ptr(), state.mtp_enorm.ptr(), N_EMBD, m)?;
    launch_rmsnorm_f32(hip, h_in_ptr, mtp.hnorm.ptr(), state.mtp_hnorm.ptr(), N_EMBD, m)?;
    {
        let mut ap = state.mtp_enorm.ptr();
        let mut bp = state.mtp_hnorm.ptr();
        let mut op = state.mtp_eh_cat.ptr();
        let mut mi = m as i32;
        let mut args = [arg_ptr(&mut ap), arg_ptr(&mut bp), arg_ptr(&mut op), arg_ptr(&mut mi)];
        hip.launch(
            hip.kernel("concat_2_5120"),
            (((N_EMBD + 255) / 256) as u32, m as u32, 1),
            (256, 1, 1),
            0,
            &mut args,
        )?;
    }
    launch_q4_matmul(hip, &mtp.eh_proj, state.mtp_eh_cat.ptr(), ptr::null_mut(), state.mtp_x.ptr(), m)?;
    launch_rmsnorm_f32(hip, state.mtp_x.ptr(), mtp.attn_norm.ptr(), state.x_norm.ptr(), N_EMBD, m)?;

    // KV projection (2048 rows) + KV Q8_0 write for all m rows
    launch_q4_matmul(hip, &mtp.kv_proj, state.x_norm.ptr(), ptr::null_mut(), state.qkv_buf.ptr(), m)?;
    {
        let mut kv_p = state.qkv_buf.ptr();
        let mut knw_p = mtp.k_norm.ptr();
        let mut pos_p = state.pos_3d_dev.ptr();
        let mut kc_p = state.mtp_k_cache.ptr();
        let mut ks_p = state.mtp_k_scale.ptr();
        let mut vc_p = state.mtp_v_cache.ptr();
        let mut vs_p = state.mtp_v_scale.ptr();
        let mut kvp_p = state.mtp_kv_pos_dev.ptr();
        let mut eps = RMS_EPS;
        let mut max_ctx = state.kv_stride as i32;
        let mut args = [
            arg_ptr(&mut kv_p),
            arg_ptr(&mut knw_p),
            arg_ptr(&mut pos_p),
            arg_ptr(&mut kc_p),
            arg_ptr(&mut ks_p),
            arg_ptr(&mut vc_p),
            arg_ptr(&mut vs_p),
            arg_ptr(&mut kvp_p),
            arg_ptr(&mut eps),
            arg_ptr(&mut max_ctx),
        ];
        hip.launch(hip.kernel("full_attn_kvwrite_only"), (4, m as u32, 1), (256, 1, 1), 0, &mut args)?;
    }

    // Q+Gate projection (12288 rows) + Q RMSNorm + IMROPE on the LAST row only!
    launch_q4_matmul(
        hip,
        &mtp.q_proj,
        state.x_norm.ptr_at(last * N_EMBD * 4),
        ptr::null_mut(),
        state.qkv_buf.ptr(),
        1,
    )?;
    {
        let mut q_p = state.qkv_buf.ptr();
        let mut qnw_p = mtp.q_norm.ptr();
        let mut pos_p = state.pos_3d_dev.ptr_at(last * 3 * 4);
        let mut qo_p = state.attn_q.ptr();
        let mut eps = RMS_EPS;
        let mut args = [
            arg_ptr(&mut q_p),
            arg_ptr(&mut qnw_p),
            arg_ptr(&mut pos_p),
            arg_ptr(&mut qo_p),
            arg_ptr(&mut eps),
        ];
        hip.launch(hip.kernel("full_attn_qnorm_imrope_only"), (24, 1, 1), (256, 1, 1), 0, &mut args)?;
    }

    // Causal GQA Attention using mtp_last_kv_pos_dev[0] (= mtp_kv_pos_before + m - 1)!
    if mtp_splits > 0 {
        let mut q_p = state.attn_q.ptr();
        let mut kc_p = state.mtp_k_cache.ptr();
        let mut ks_p = state.mtp_k_scale.ptr();
        let mut vc_p = state.mtp_v_cache.ptr();
        let mut vs_p = state.mtp_v_scale.ptr();
        let mut po_p = state.attn_split_o.ptr();
        let mut pml_p = state.attn_split_ml.ptr();
        let mut kvp_p = state.mtp_last_kv_pos_dev.ptr();
        let mut ns = mtp_splits;
        let mut max_ctx = state.kv_stride as i32;
        let mut args = [
            arg_ptr(&mut q_p),
            arg_ptr(&mut kc_p),
            arg_ptr(&mut ks_p),
            arg_ptr(&mut vc_p),
            arg_ptr(&mut vs_p),
            arg_ptr(&mut po_p),
            arg_ptr(&mut pml_p),
            arg_ptr(&mut kvp_p),
            arg_ptr(&mut ns),
            arg_ptr(&mut max_ctx),
        ];
        hip.launch(hip.kernel("full_attn_gqa_splitk"), (4, mtp_splits as u32, 1), (192, 1, 1), 0, &mut args)?;
        let mut out_p = state.attn_out.ptr();
        let mut rargs = [arg_ptr(&mut po_p), arg_ptr(&mut pml_p), arg_ptr(&mut out_p), arg_ptr(&mut ns)];
        hip.launch(hip.kernel("full_attn_gqa_splitk_reduce"), (24, 1, 1), (256, 1, 1), 0, &mut rargs)?;
    } else {
        let mut q_p = state.attn_q.ptr();
        let mut kc_p = state.mtp_k_cache.ptr();
        let mut ks_p = state.mtp_k_scale.ptr();
        let mut vc_p = state.mtp_v_cache.ptr();
        let mut vs_p = state.mtp_v_scale.ptr();
        let mut out_p = state.attn_out.ptr();
        let mut kvp_p = state.mtp_last_kv_pos_dev.ptr();
        let mut mi = 1i32;
        let mut max_ctx = state.kv_stride as i32;
        let mut args = [
            arg_ptr(&mut q_p),
            arg_ptr(&mut kc_p),
            arg_ptr(&mut ks_p),
            arg_ptr(&mut vc_p),
            arg_ptr(&mut vs_p),
            arg_ptr(&mut out_p),
            arg_ptr(&mut kvp_p),
            arg_ptr(&mut mi),
            arg_ptr(&mut max_ctx),
        ];
        hip.launch(hip.kernel("full_attn_flash"), (24, 1, 1), (256, 1, 1), 0, &mut args)?;
    }

    // AttnGate + FFN + shared_head_norm + LM Head on LAST row only!
    {
        let mut ao_p = state.attn_out.ptr();
        let mut qkv_p = state.qkv_buf.ptr();
        let mut out_p = state.attn_q.ptr();
        let mut qkv_stride = 12288i32;
        let mut args = [arg_ptr(&mut ao_p), arg_ptr(&mut qkv_p), arg_ptr(&mut out_p), arg_ptr(&mut qkv_stride)];
        hip.launch(hip.kernel("attn_gate_f32"), (24, 1, 1), (256, 1, 1), 0, &mut args)?;
    }
    let mtp_x_last = state.mtp_x.ptr_at(last * N_EMBD * 4);
    launch_q4_matmul(hip, &mtp.attn_output, state.attn_q.ptr(), mtp_x_last, mtp_x_last, 1)?;
    launch_rmsnorm_f32(hip, mtp_x_last, mtp.post_attn_norm.ptr(), state.x_norm.ptr(), N_EMBD, 1)?;
    launch_q4_matmul(hip, &mtp.ffn_gate_up, state.x_norm.ptr(), ptr::null_mut(), state.ffn_gate_up.ptr(), 1)?;
    {
        let mut gu_p = state.ffn_gate_up.ptr();
        let mut out_p = state.ffn_mid_f32.ptr();
        let mut nff = N_FF as i32;
        let mut args = [arg_ptr(&mut gu_p), arg_ptr(&mut out_p), arg_ptr(&mut nff)];
        hip.launch(hip.kernel("swiglu_f32"), (((N_FF + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, &mut args)?;
    }
    launch_q4_matmul(hip, &mtp.ffn_down, state.ffn_mid_f32.ptr(), mtp_x_last, mtp_x_last, 1)?;
    launch_rmsnorm_fwht_5120(
        hip,
        mtp_x_last,
        mtp.shared_head_norm.ptr(),
        model.signs_5120.ptr(),
        state.x_rot_f16.ptr(),
        state.mtp_h_out.ptr(),
        1,
    )?;
    launch_pq2_matmul(hip, &model.output, state.x_rot_f16.ptr(), ptr::null_mut(), state.logits.ptr(), 1)?;
    match logit_tail {
        LogitTail::Argmax => launch_argmax(hip, state.logits.ptr(), state.argmax_dev.ptr(), 1),
        LogitTail::TopK32 => launch_topk32_full(
            hip,
            state.logits.ptr(),
            state.topk_vals_dev.ptr(),
            state.topk_ids_dev.ptr(),
            1,
            state.presence_bitmap_dev.ptr(),
            state.sampling_params_dev.ptr(),
            ptr::null_mut(),
            -1,
        ),
        LogitTail::None => Ok(()),
    }
}

/// Enqueue ONE chained blk.64 MTP step inside a static Stage 1 or Stage 2 HIP Graph:
///   - `tok_dev_ptr`: `state.tokens_dev` (step 0 lead) or `state.mtp_chain_tok_dev` (steps 1..5)
///   - `h_in_ptr`: `state.mtp_h_saved` (step 0 lead) or `state.mtp_h_out` (steps 1..5)
///   - `pos_dev_ptr`: `state.pos_3d_dev` (step 0 lead) or `state.mtp_chain_pos_dev + (step-1)*12`
///   - On-device tail samples greedy (`argmax_vocab_draft_f32`) or Philox Top-K (`topk32_vocab_f32`
///     with `presence_bitmap + spec_tokens[0..draft_step]` + `topk32_sample_draft_step_f32`),
///     writes next token into `mtp_chain_tok_dev[0]`, and advances `mtp_kv_pos_dev` & `mtp_last_kv_pos_dev`!
#[allow(clippy::too_many_arguments)]
fn enqueue_mtp_chained_step(
    hip: &HipContext,
    model: &BonsaiModel,
    mtp: &MtpLayerWeights,
    state: &BonsaiState,
    tok_dev_ptr: *mut c_void,
    h_in_ptr: *mut c_void,
    pos_dev_ptr: *mut c_void,
    m: usize,
    mtp_splits: i32,
    greedy: bool,
    draft_step: usize,
) -> Result<(), String> {
    let last = m - 1;
    launch_embed_tokens(hip, model, tok_dev_ptr, state.mtp_e.ptr(), m)?;
    launch_rmsnorm_f32(hip, state.mtp_e.ptr(), mtp.enorm.ptr(), state.mtp_enorm.ptr(), N_EMBD, m)?;
    launch_rmsnorm_f32(hip, h_in_ptr, mtp.hnorm.ptr(), state.mtp_hnorm.ptr(), N_EMBD, m)?;
    {
        let mut ap = state.mtp_enorm.ptr();
        let mut bp = state.mtp_hnorm.ptr();
        let mut op = state.mtp_eh_cat.ptr();
        let mut mi = m as i32;
        let mut args = [arg_ptr(&mut ap), arg_ptr(&mut bp), arg_ptr(&mut op), arg_ptr(&mut mi)];
        hip.launch(
            hip.kernel("concat_2_5120"),
            (((N_EMBD + 255) / 256) as u32, m as u32, 1),
            (256, 1, 1),
            0,
            &mut args,
        )?;
    }
    launch_q4_matmul(hip, &mtp.eh_proj, state.mtp_eh_cat.ptr(), ptr::null_mut(), state.mtp_x.ptr(), m)?;
    launch_rmsnorm_f32(hip, state.mtp_x.ptr(), mtp.attn_norm.ptr(), state.x_norm.ptr(), N_EMBD, m)?;

    launch_q4_matmul(hip, &mtp.kv_proj, state.x_norm.ptr(), ptr::null_mut(), state.qkv_buf.ptr(), m)?;
    {
        let mut kv_p = state.qkv_buf.ptr();
        let mut knw_p = mtp.k_norm.ptr();
        let mut pos_p = pos_dev_ptr;
        let mut kc_p = state.mtp_k_cache.ptr();
        let mut ks_p = state.mtp_k_scale.ptr();
        let mut vc_p = state.mtp_v_cache.ptr();
        let mut vs_p = state.mtp_v_scale.ptr();
        let mut kvp_p = state.mtp_kv_pos_dev.ptr();
        let mut eps = RMS_EPS;
        let mut max_ctx = state.kv_stride as i32;
        let mut args = [
            arg_ptr(&mut kv_p),
            arg_ptr(&mut knw_p),
            arg_ptr(&mut pos_p),
            arg_ptr(&mut kc_p),
            arg_ptr(&mut ks_p),
            arg_ptr(&mut vc_p),
            arg_ptr(&mut vs_p),
            arg_ptr(&mut kvp_p),
            arg_ptr(&mut eps),
            arg_ptr(&mut max_ctx),
        ];
        hip.launch(hip.kernel("full_attn_kvwrite_only"), (4, m as u32, 1), (256, 1, 1), 0, &mut args)?;
    }

    launch_q4_matmul(
        hip,
        &mtp.q_proj,
        state.x_norm.ptr_at(last * N_EMBD * 4),
        ptr::null_mut(),
        state.qkv_buf.ptr(),
        1,
    )?;
    {
        let mut q_p = state.qkv_buf.ptr();
        let mut qnw_p = mtp.q_norm.ptr();
        let mut pos_p = unsafe { (pos_dev_ptr as *mut u8).add(last * 3 * 4) as *mut c_void };
        let mut qo_p = state.attn_q.ptr();
        let mut eps = RMS_EPS;
        let mut args = [
            arg_ptr(&mut q_p),
            arg_ptr(&mut qnw_p),
            arg_ptr(&mut pos_p),
            arg_ptr(&mut qo_p),
            arg_ptr(&mut eps),
        ];
        hip.launch(hip.kernel("full_attn_qnorm_imrope_only"), (24, 1, 1), (256, 1, 1), 0, &mut args)?;
    }

    if mtp_splits > 0 {
        let mut q_p = state.attn_q.ptr();
        let mut kc_p = state.mtp_k_cache.ptr();
        let mut ks_p = state.mtp_k_scale.ptr();
        let mut vc_p = state.mtp_v_cache.ptr();
        let mut vs_p = state.mtp_v_scale.ptr();
        let mut po_p = state.attn_split_o.ptr();
        let mut pml_p = state.attn_split_ml.ptr();
        let mut kvp_p = state.mtp_last_kv_pos_dev.ptr();
        let mut ns = mtp_splits;
        let mut max_ctx = state.kv_stride as i32;
        let mut args = [
            arg_ptr(&mut q_p),
            arg_ptr(&mut kc_p),
            arg_ptr(&mut ks_p),
            arg_ptr(&mut vc_p),
            arg_ptr(&mut vs_p),
            arg_ptr(&mut po_p),
            arg_ptr(&mut pml_p),
            arg_ptr(&mut kvp_p),
            arg_ptr(&mut ns),
            arg_ptr(&mut max_ctx),
        ];
        hip.launch(hip.kernel("full_attn_gqa_splitk"), (4, mtp_splits as u32, 1), (192, 1, 1), 0, &mut args)?;
        let mut out_p = state.attn_out.ptr();
        let mut rargs = [arg_ptr(&mut po_p), arg_ptr(&mut pml_p), arg_ptr(&mut out_p), arg_ptr(&mut ns)];
        hip.launch(hip.kernel("full_attn_gqa_splitk_reduce"), (24, 1, 1), (256, 1, 1), 0, &mut rargs)?;
    } else {
        let mut q_p = state.attn_q.ptr();
        let mut kc_p = state.mtp_k_cache.ptr();
        let mut ks_p = state.mtp_k_scale.ptr();
        let mut vc_p = state.mtp_v_cache.ptr();
        let mut vs_p = state.mtp_v_scale.ptr();
        let mut out_p = state.attn_out.ptr();
        let mut kvp_p = state.mtp_last_kv_pos_dev.ptr();
        let mut mi = 1i32;
        let mut max_ctx = state.kv_stride as i32;
        let mut args = [
            arg_ptr(&mut q_p),
            arg_ptr(&mut kc_p),
            arg_ptr(&mut ks_p),
            arg_ptr(&mut vc_p),
            arg_ptr(&mut vs_p),
            arg_ptr(&mut out_p),
            arg_ptr(&mut kvp_p),
            arg_ptr(&mut mi),
            arg_ptr(&mut max_ctx),
        ];
        hip.launch(hip.kernel("full_attn_flash"), (24, 1, 1), (256, 1, 1), 0, &mut args)?;
    }

    {
        let mut ao_p = state.attn_out.ptr();
        let mut qkv_p = state.qkv_buf.ptr();
        let mut out_p = state.attn_q.ptr();
        let mut qkv_stride = 12288i32;
        let mut args = [arg_ptr(&mut ao_p), arg_ptr(&mut qkv_p), arg_ptr(&mut out_p), arg_ptr(&mut qkv_stride)];
        hip.launch(hip.kernel("attn_gate_f32"), (24, 1, 1), (256, 1, 1), 0, &mut args)?;
    }
    let mtp_x_last = state.mtp_x.ptr_at(last * N_EMBD * 4);
    launch_q4_matmul(hip, &mtp.attn_output, state.attn_q.ptr(), mtp_x_last, mtp_x_last, 1)?;
    launch_rmsnorm_f32(hip, mtp_x_last, mtp.post_attn_norm.ptr(), state.x_norm.ptr(), N_EMBD, 1)?;
    launch_q4_matmul(hip, &mtp.ffn_gate_up, state.x_norm.ptr(), ptr::null_mut(), state.ffn_gate_up.ptr(), 1)?;
    {
        let mut gu_p = state.ffn_gate_up.ptr();
        let mut out_p = state.ffn_mid_f32.ptr();
        let mut nff = N_FF as i32;
        let mut args = [arg_ptr(&mut gu_p), arg_ptr(&mut out_p), arg_ptr(&mut nff)];
        hip.launch(hip.kernel("swiglu_f32"), (((N_FF + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, &mut args)?;
    }
    launch_q4_matmul(hip, &mtp.ffn_down, state.ffn_mid_f32.ptr(), mtp_x_last, mtp_x_last, 1)?;
    launch_rmsnorm_fwht_5120(
        hip,
        mtp_x_last,
        mtp.shared_head_norm.ptr(),
        model.signs_5120.ptr(),
        state.x_rot_f16.ptr(),
        state.mtp_h_out.ptr(),
        1,
    )?;
    launch_pq2_matmul(hip, &model.output, state.x_rot_f16.ptr(), ptr::null_mut(), state.logits.ptr(), 1)?;

    let mut dstep = draft_step as i32;
    if greedy {
        let mut lp = state.logits.ptr();
        let mut dt = state.draft_out_tokens_dev.ptr();
        let mut dp = state.draft_out_pmax_dev.ptr();
        let mut nt = state.mtp_chain_tok_dev.ptr();
        let mut kvp = state.mtp_kv_pos_dev.ptr();
        let mut lkvp = state.mtp_last_kv_pos_dev.ptr();
        let mut vocab = N_VOCAB as i32;
        let mut args = [
            arg_ptr(&mut lp),
            arg_ptr(&mut dt),
            arg_ptr(&mut dp),
            arg_ptr(&mut nt),
            arg_ptr(&mut kvp),
            arg_ptr(&mut lkvp),
            arg_ptr(&mut vocab),
            arg_ptr(&mut dstep),
        ];
        hip.launch(hip.kernel("argmax_vocab_draft_f32"), (1, 1, 1), (1024, 1, 1), 0, &mut args)
    } else {
        launch_topk32_full(
            hip,
            state.logits.ptr(),
            state.topk_vals_dev.ptr(),
            state.topk_ids_dev.ptr(),
            1,
            state.presence_bitmap_dev.ptr(),
            state.sampling_params_dev.ptr(),
            state.spec_tokens_dev.ptr(),
            dstep,
        )?;
        let mut tv = state.topk_vals_dev.ptr();
        let mut ti = state.topk_ids_dev.ptr();
        let mut sp = state.sampling_params_dev.ptr();
        let mut dt = state.draft_out_tokens_dev.ptr();
        let mut dp = state.draft_out_pmax_dev.ptr();
        let mut dq = state.draft_out_qchosen_dev.ptr();
        let mut qp = state.draft_q_probs_dev.ptr();
        let mut qi = state.draft_q_ids_dev.ptr();
        let mut ql = state.draft_q_len_dev.ptr();
        let mut st = state.spec_tokens_dev.ptr();
        let mut nt = state.mtp_chain_tok_dev.ptr();
        let mut kvp = state.mtp_kv_pos_dev.ptr();
        let mut lkvp = state.mtp_last_kv_pos_dev.ptr();
        let mut args = [
            arg_ptr(&mut tv),
            arg_ptr(&mut ti),
            arg_ptr(&mut sp),
            arg_ptr(&mut dt),
            arg_ptr(&mut dp),
            arg_ptr(&mut dq),
            arg_ptr(&mut qp),
            arg_ptr(&mut qi),
            arg_ptr(&mut ql),
            arg_ptr(&mut st),
            arg_ptr(&mut nt),
            arg_ptr(&mut kvp),
            arg_ptr(&mut lkvp),
            arg_ptr(&mut dstep),
        ];
        hip.launch(
            hip.kernel("topk32_sample_draft_step_f32"),
            (1, 1, 1),
            (32, 1, 1),
            0,
            &mut args,
        )
    }
}

/// Stage 1 Static Chained Draft Graph: chains mtp_lead (step 0) + draft #2 (step 1) + draft #3 (step 2)
/// on GPU with ZERO host syncs between steps!
fn enqueue_mtp_stage1(
    hip: &HipContext,
    model: &BonsaiModel,
    mtp: &MtpLayerWeights,
    state: &BonsaiState,
    n_lead: usize,
    mtp_splits: i32,
    greedy: bool,
) -> Result<(), String> {
    enqueue_mtp_chained_step(
        hip,
        model,
        mtp,
        state,
        state.tokens_dev.ptr(),
        state.mtp_h_saved.ptr(),
        state.pos_3d_dev.ptr(),
        n_lead,
        mtp_splits,
        greedy,
        0,
    )?;
    enqueue_mtp_chained_step(
        hip,
        model,
        mtp,
        state,
        state.mtp_chain_tok_dev.ptr(),
        state.mtp_h_out.ptr(),
        state.mtp_chain_pos_dev.ptr_at(0),
        1,
        mtp_splits,
        greedy,
        1,
    )?;
    enqueue_mtp_chained_step(
        hip,
        model,
        mtp,
        state,
        state.mtp_chain_tok_dev.ptr(),
        state.mtp_h_out.ptr(),
        state.mtp_chain_pos_dev.ptr_at(3 * 4),
        1,
        mtp_splits,
        greedy,
        2,
    )
}

/// Stage 2 Static Extension Draft Graph: chains `ext_steps` (1, 2, or 3) additional blk.64 steps
/// (drafts #4, #5, #6 -> verify M=5, M=6, M=7) seamlessly from Stage 1's GPU state!
fn enqueue_mtp_stage2(
    hip: &HipContext,
    model: &BonsaiModel,
    mtp: &MtpLayerWeights,
    state: &BonsaiState,
    ext_steps: usize,
    mtp_splits: i32,
    greedy: bool,
) -> Result<(), String> {
    assert!((1..=3).contains(&ext_steps));
    for e in 0..ext_steps {
        let step = 3 + e;
        enqueue_mtp_chained_step(
            hip,
            model,
            mtp,
            state,
            state.mtp_chain_tok_dev.ptr(),
            state.mtp_h_out.ptr(),
            state.mtp_chain_pos_dev.ptr_at((step - 1) * 3 * 4),
            1,
            mtp_splits,
            greedy,
            step,
        )?;
    }
    Ok(())
}

/// Launch Stage 1 Static Chained Draft Graph (3 base drafts in ONE HIP Graph + ONE host sync).
#[allow(clippy::too_many_arguments)]
pub fn mtp_draft_stage1(
    hip: &HipContext,
    model: &BonsaiModel,
    state: &mut BonsaiState,
    lead_toks: &[u32],
    lead_pos: &[[i32; 3]],
    greedy: bool,
    sampling_params: Option<&SamplingParamsDev>,
    use_graph: bool,
) -> Result<MtpDraftResult, String> {
    let mtp = model.mtp.as_ref().ok_or("MTP weights not loaded")?;
    let n_lead = lead_toks.len();
    assert!((1..=MAX_MTP_DRAFT + 1).contains(&n_lead));
    assert_eq!(lead_pos.len(), n_lead);
    assert!(state.mtp_kv_pos + n_lead + 2 <= state.max_ctx);

    let last_p = lead_pos[n_lead - 1][0];
    // Stage lead_toks [0..8], lead_pos [8..32], chain_pos [32..50], kv_pos [50..52], params [52..60]
    {
        let s = state.host_small_in.as_mut_slice::<i32>(64);
        for (i, &t) in lead_toks.iter().enumerate() {
            s[i] = t as i32;
        }
        for (i, p) in lead_pos.iter().enumerate() {
            s[8 + i * 3 + 0] = p[0];
            s[8 + i * 3 + 1] = p[1];
            s[8 + i * 3 + 2] = p[2];
        }
        for c in 0..MAX_MTP_DRAFT {
            let p = last_p + 1 + c as i32;
            s[32 + c * 3 + 0] = p;
            s[32 + c * 3 + 1] = p;
            s[32 + c * 3 + 2] = p;
        }
        s[50] = state.mtp_kv_pos as i32;
        s[51] = (state.mtp_kv_pos + n_lead - 1) as i32;
    }
    if let Some(sp) = sampling_params {
        let sp_slice = state.host_small_in.as_mut_slice::<SamplingParamsDev>(16);
        sp_slice[14] = *sp;
    }
    let s = state.host_small_in.as_slice::<i32>(64);
    hip.upload_async(&state.tokens_dev, &s[0..n_lead])?;
    hip.upload_async(&state.pos_3d_dev, &s[8..8 + n_lead * 3])?;
    hip.upload_async(&state.mtp_chain_pos_dev, &s[32..32 + MAX_MTP_DRAFT * 3])?;
    hip.upload_async(&state.mtp_kv_pos_dev, &s[50..51])?;
    hip.upload_async(&state.mtp_last_kv_pos_dev, &s[51..52])?;
    if sampling_params.is_some() {
        let sp_slice = state.host_small_in.as_slice::<SamplingParamsDev>(16);
        hip.upload_async(&state.sampling_params_dev, &sp_slice[14..15])?;
    }

    let (slot, mtp_splits) = splitk_tier_and_splits(state.mtp_kv_pos + n_lead + 1);
    if use_graph {
        let need_cap = if greedy {
            state.graph_mtp_stage1_greedy[n_lead - 1][slot].is_none()
        } else {
            state.graph_mtp_stage1_topk32[n_lead - 1][slot].is_none()
        };
        if need_cap {
            hip.sync()?;
            hip.begin_capture()?;
            enqueue_mtp_stage1(hip, model, mtp, state, n_lead, mtp_splits, greedy)?;
            let exec = hip.end_capture()?;
            if greedy {
                state.graph_mtp_stage1_greedy[n_lead - 1][slot] = Some(exec);
            } else {
                state.graph_mtp_stage1_topk32[n_lead - 1][slot] = Some(exec);
            }
        }
        let g = if greedy {
            state.graph_mtp_stage1_greedy[n_lead - 1][slot].as_ref().unwrap()
        } else {
            state.graph_mtp_stage1_topk32[n_lead - 1][slot].as_ref().unwrap()
        };
        hip.launch_graph(g)?;
    } else {
        enqueue_mtp_stage1(hip, model, mtp, state, n_lead, mtp_splits, greedy)?;
    }

    state.mtp_kv_pos += n_lead + 2;

    // Single async download + single hip.sync() for all 3 Stage 1 drafts!
    hip.download_async(state.host_draft_tokens.as_mut_slice::<i32>(3), &state.draft_out_tokens_dev)?;
    hip.download_async(state.host_draft_pmax.as_mut_slice::<f32>(3), &state.draft_out_pmax_dev)?;
    if !greedy {
        hip.download_async(
            state.host_draft_qchosen.as_mut_slice::<f32>(3),
            &state.draft_out_qchosen_dev,
        )?;
        hip.download_async(
            state.host_draft_q_probs.as_mut_slice::<f32>(3 * TOPK_GPU),
            &state.draft_q_probs_dev,
        )?;
        hip.download_async(
            state.host_draft_q_ids.as_mut_slice::<i32>(3 * TOPK_GPU),
            &state.draft_q_ids_dev,
        )?;
        hip.download_async(state.host_draft_q_len.as_mut_slice::<i32>(3), &state.draft_q_len_dev)?;
    }
    hip.sync()?;

    let tokens: Vec<u32> = state.host_draft_tokens.as_slice::<i32>(3).iter().map(|&t| t as u32).collect();
    let p_max: Vec<f32> = state.host_draft_pmax.as_slice::<f32>(3).to_vec();
    let (q_chosen, q_probs) = if greedy {
        (Vec::new(), Vec::new())
    } else {
        let qc = state.host_draft_qchosen.as_slice::<f32>(3).to_vec();
        let qp_all = state.host_draft_q_probs.as_slice::<f32>(3 * TOPK_GPU);
        let qi_all = state.host_draft_q_ids.as_slice::<i32>(3 * TOPK_GPU);
        let ql_all = state.host_draft_q_len.as_slice::<i32>(3);
        let mut qv = Vec::with_capacity(3);
        for s in 0..3 {
            let k = (ql_all[s] as usize).clamp(1, TOPK_GPU);
            let mut dist = Vec::with_capacity(k);
            for j in 0..k {
                let p = qp_all[s * TOPK_GPU + j];
                if p > 0.0 {
                    dist.push((qi_all[s * TOPK_GPU + j] as u32, p));
                }
            }
            qv.push(dist);
        }
        (qc, qv)
    };
    Ok(MtpDraftResult {
        tokens,
        p_max,
        q_chosen,
        q_probs,
    })
}

/// Launch Stage 2 Static Extension Draft Graph (+1, +2, or +3 additional drafts in ONE HIP Graph + ONE sync).
pub fn mtp_draft_stage2(
    hip: &HipContext,
    model: &BonsaiModel,
    state: &mut BonsaiState,
    ext_steps: usize,
    greedy: bool,
    use_graph: bool,
) -> Result<MtpDraftResult, String> {
    let mtp = model.mtp.as_ref().ok_or("MTP weights not loaded")?;
    assert!((1..=3).contains(&ext_steps));
    assert!(state.mtp_kv_pos + ext_steps <= state.max_ctx);

    let (slot, mtp_splits) = splitk_tier_and_splits(state.mtp_kv_pos + ext_steps - 1);
    if use_graph {
        let need_cap = if greedy {
            state.graph_mtp_stage2_greedy[ext_steps - 1][slot].is_none()
        } else {
            state.graph_mtp_stage2_topk32[ext_steps - 1][slot].is_none()
        };
        if need_cap {
            hip.sync()?;
            hip.begin_capture()?;
            enqueue_mtp_stage2(hip, model, mtp, state, ext_steps, mtp_splits, greedy)?;
            let exec = hip.end_capture()?;
            if greedy {
                state.graph_mtp_stage2_greedy[ext_steps - 1][slot] = Some(exec);
            } else {
                state.graph_mtp_stage2_topk32[ext_steps - 1][slot] = Some(exec);
            }
        }
        let g = if greedy {
            state.graph_mtp_stage2_greedy[ext_steps - 1][slot].as_ref().unwrap()
        } else {
            state.graph_mtp_stage2_topk32[ext_steps - 1][slot].as_ref().unwrap()
        };
        hip.launch_graph(g)?;
    } else {
        enqueue_mtp_stage2(hip, model, mtp, state, ext_steps, mtp_splits, greedy)?;
    }

    state.mtp_kv_pos += ext_steps;

    let total = 3 + ext_steps;
    hip.download_async(state.host_draft_tokens.as_mut_slice::<i32>(total), &state.draft_out_tokens_dev)?;
    hip.download_async(state.host_draft_pmax.as_mut_slice::<f32>(total), &state.draft_out_pmax_dev)?;
    if !greedy {
        hip.download_async(
            state.host_draft_qchosen.as_mut_slice::<f32>(total),
            &state.draft_out_qchosen_dev,
        )?;
        hip.download_async(
            state.host_draft_q_probs.as_mut_slice::<f32>(total * TOPK_GPU),
            &state.draft_q_probs_dev,
        )?;
        hip.download_async(
            state.host_draft_q_ids.as_mut_slice::<i32>(total * TOPK_GPU),
            &state.draft_q_ids_dev,
        )?;
        hip.download_async(
            state.host_draft_q_len.as_mut_slice::<i32>(total),
            &state.draft_q_len_dev,
        )?;
    }
    hip.sync()?;

    let tokens: Vec<u32> = state.host_draft_tokens.as_slice::<i32>(total)[3..total]
        .iter()
        .map(|&t| t as u32)
        .collect();
    let p_max: Vec<f32> = state.host_draft_pmax.as_slice::<f32>(total)[3..total].to_vec();
    let (q_chosen, q_probs) = if greedy {
        (Vec::new(), Vec::new())
    } else {
        let qc = state.host_draft_qchosen.as_slice::<f32>(total)[3..total].to_vec();
        let qp_all = state.host_draft_q_probs.as_slice::<f32>(total * TOPK_GPU);
        let qi_all = state.host_draft_q_ids.as_slice::<i32>(total * TOPK_GPU);
        let ql_all = state.host_draft_q_len.as_slice::<i32>(total);
        let mut qv = Vec::with_capacity(ext_steps);
        for s in 3..total {
            let k = (ql_all[s] as usize).clamp(1, TOPK_GPU);
            let mut dist = Vec::with_capacity(k);
            for j in 0..k {
                let p = qp_all[s * TOPK_GPU + j];
                if p > 0.0 {
                    dist.push((qi_all[s * TOPK_GPU + j] as u32, p));
                }
            }
            qv.push(dist);
        }
        (qc, qv)
    };
    Ok(MtpDraftResult {
        tokens,
        p_max,
        q_chosen,
        q_probs,
    })
}

#[allow(clippy::too_many_arguments)]
pub fn forward_mtp_step(
    hip: &HipContext,
    model: &BonsaiModel,
    state: &mut BonsaiState,
    tok_ids: Option<&[u32]>,
    h_in_ptr: *mut c_void,
    pos_3d: &[[i32; 3]],
    compute_draft_token: bool,
    use_gpu_topk: bool,
) -> Result<Option<u32>, String> {
    let mtp = model.mtp.as_ref().ok_or("MTP weights not loaded")?;
    let m = pos_3d.len();
    assert!(m >= 1 && m <= state.max_batch);
    assert!(state.mtp_kv_pos + m <= state.max_ctx);

    // Fast HIP-Graph path for ALL draft steps:
    //   - chained m == 1 from mtp_h_out -> graph_mtp_draft_m1[slot]
    //   - lead m == 1..=5 from mtp_h_saved -> graph_mtp_lead[m - 1][slot]
    if compute_draft_token && m <= MAX_MTP_DRAFT + 1 {
        if let Some(ids) = tok_ids {
            let is_chained = m == 1 && h_in_ptr == state.mtp_h_out.ptr();
            let is_lead = h_in_ptr == state.mtp_h_saved.ptr();
            if is_chained || is_lead {
                {
                    let s = state.host_small_in.as_mut_slice::<i32>(48);
                    for (i, &t) in ids.iter().enumerate() {
                        s[i] = t as i32;
                    }
                    for (i, p) in pos_3d.iter().enumerate() {
                        s[8 + i * 3 + 0] = p[0];
                        s[8 + i * 3 + 1] = p[1];
                        s[8 + i * 3 + 2] = p[2];
                    }
                    s[32] = state.mtp_kv_pos as i32;
                    s[33] = (state.mtp_kv_pos + m - 1) as i32;
                }
                let s = state.host_small_in.as_slice::<i32>(48);
                hip.upload_async(&state.tokens_dev, &s[0..m])?;
                hip.upload_async(&state.pos_3d_dev, &s[8..8 + m * 3])?;
                hip.upload_async(&state.mtp_kv_pos_dev, &s[32..33])?;
                hip.upload_async(&state.mtp_last_kv_pos_dev, &s[33..34])?;

                let (slot, mtp_splits) = splitk_tier_and_splits(state.mtp_kv_pos + m - 1);
                let tail = if use_gpu_topk {
                    LogitTail::TopK32
                } else {
                    LogitTail::Argmax
                };
                let need_cap = if use_gpu_topk {
                    if is_chained {
                        state.graph_mtp_draft_m1_topk32[slot].is_none()
                    } else {
                        state.graph_mtp_lead_topk32[m - 1][slot].is_none()
                    }
                } else if is_chained {
                    state.graph_mtp_draft_m1[slot].is_none()
                } else {
                    state.graph_mtp_lead[m - 1][slot].is_none()
                };
                if need_cap {
                    hip.sync()?;
                    hip.begin_capture()?;
                    enqueue_mtp_draft(hip, model, mtp, state, h_in_ptr, m, mtp_splits, tail)?;
                    let exec = hip.end_capture()?;
                    if use_gpu_topk {
                        if is_chained {
                            state.graph_mtp_draft_m1_topk32[slot] = Some(exec);
                        } else {
                            state.graph_mtp_lead_topk32[m - 1][slot] = Some(exec);
                        }
                    } else if is_chained {
                        state.graph_mtp_draft_m1[slot] = Some(exec);
                    } else {
                        state.graph_mtp_lead[m - 1][slot] = Some(exec);
                    }
                }
                let g = if use_gpu_topk {
                    if is_chained {
                        state.graph_mtp_draft_m1_topk32[slot].as_ref().unwrap()
                    } else {
                        state.graph_mtp_lead_topk32[m - 1][slot].as_ref().unwrap()
                    }
                } else if is_chained {
                    state.graph_mtp_draft_m1[slot].as_ref().unwrap()
                } else {
                    state.graph_mtp_lead[m - 1][slot].as_ref().unwrap()
                };
                hip.launch_graph(g)?;
                state.mtp_kv_pos += m;

                if use_gpu_topk {
                    download_topk32_gpu(hip, state, 1)?;
                    return Ok(None);
                } else {
                    let out_slice = state.host_argmax.as_mut_slice::<i32>(1);
                    hip.download_async(out_slice, &state.argmax_dev)?;
                    hip.sync()?;
                    return Ok(Some(state.host_argmax.as_slice::<i32>(1)[0] as u32));
                }
            }
        }
    }

    let pos_flat: Vec<i32> = pos_3d.iter().flat_map(|p| p.iter().copied()).collect();
    let kvp = [state.mtp_kv_pos as i32];
    hip.upload_async(&state.pos_3d_dev, &pos_flat)?;
    hip.upload_async(&state.mtp_kv_pos_dev, &kvp)?;

    if let Some(ids) = tok_ids {
        assert_eq!(ids.len(), m);
        let tok_i32: Vec<i32> = ids.iter().map(|&t| t as i32).collect();
        hip.upload_async(&state.tokens_dev, &tok_i32)?;
        launch_embed_tokens(hip, model, state.tokens_dev.ptr(), state.mtp_e.ptr(), m)?;
    }

    // 1. enorm(e) and hnorm(h)
    launch_rmsnorm_f32(hip, state.mtp_e.ptr(), mtp.enorm.ptr(), state.mtp_enorm.ptr(), N_EMBD, m)?;
    launch_rmsnorm_f32(hip, h_in_ptr, mtp.hnorm.ptr(), state.mtp_hnorm.ptr(), N_EMBD, m)?;

    // 2. Concat [enorm, hnorm] -> [m, 10240]
    {
        let mut ap = state.mtp_enorm.ptr();
        let mut bp = state.mtp_hnorm.ptr();
        let mut op = state.mtp_eh_cat.ptr();
        let mut mi = m as i32;
        let mut args = [arg_ptr(&mut ap), arg_ptr(&mut bp), arg_ptr(&mut op), arg_ptr(&mut mi)];
        hip.launch(
            hip.kernel("concat_2_5120"),
            (((N_EMBD + 255) / 256) as u32, m as u32, 1),
            (256, 1, 1),
            0,
            &mut args,
        )?;
    }

    // 3. eh_proj (Q4_0, 10240 -> 5120) -> state.mtp_x
    launch_q4_matmul(
        hip,
        &mtp.eh_proj,
        state.mtp_eh_cat.ptr(),
        ptr::null_mut(),
        state.mtp_x.ptr(),
        m,
    )?;

    // 4. attn_norm -> state.x_norm
    launch_rmsnorm_f32(hip, state.mtp_x.ptr(), mtp.attn_norm.ptr(), state.x_norm.ptr(), N_EMBD, m)?;

    // 5. KV-only projection (Q4_0, 5120 -> 2048) -> skips 12,288 Q rows on catch-up & non-last lead rows!
    launch_q4_matmul(
        hip,
        &mtp.kv_proj,
        state.x_norm.ptr(),
        ptr::null_mut(),
        state.qkv_buf.ptr(),
        m,
    )?;

    // 6. K norm + IMROPE + Q8_0 KV cache write (grid = 4 heads x m)
    {
        let mut kv_p = state.qkv_buf.ptr();
        let mut knw_p = mtp.k_norm.ptr();
        let mut pos_p = state.pos_3d_dev.ptr();
        let mut kc_p = state.mtp_k_cache.ptr();
        let mut ks_p = state.mtp_k_scale.ptr();
        let mut vc_p = state.mtp_v_cache.ptr();
        let mut vs_p = state.mtp_v_scale.ptr();
        let mut kvp_p = state.mtp_kv_pos_dev.ptr();
        let mut eps = RMS_EPS;
        let mut max_ctx = state.kv_stride as i32;
        let mut args = [
            arg_ptr(&mut kv_p),
            arg_ptr(&mut knw_p),
            arg_ptr(&mut pos_p),
            arg_ptr(&mut kc_p),
            arg_ptr(&mut ks_p),
            arg_ptr(&mut vc_p),
            arg_ptr(&mut vs_p),
            arg_ptr(&mut kvp_p),
            arg_ptr(&mut eps),
            arg_ptr(&mut max_ctx),
        ];
        hip.launch(
            hip.kernel("full_attn_kvwrite_only"),
            (4, m as u32, 1),
            (256, 1, 1),
            0,
            &mut args,
        )?;
    }

    state.mtp_kv_pos += m;

    if !compute_draft_token {
        return Ok(None);
    }

    // 7. Compute Q+Gate ONLY on the LAST row (row m-1)!
    let last = m - 1;
    launch_q4_matmul(
        hip,
        &mtp.q_proj,
        state.x_norm.ptr_at(last * N_EMBD * 4),
        ptr::null_mut(),
        state.qkv_buf.ptr(),
        1,
    )?;
    {
        let mut q_p = state.qkv_buf.ptr();
        let mut qnw_p = mtp.q_norm.ptr();
        let mut pos_p = state.pos_3d_dev.ptr_at(last * 3 * 4);
        let mut qo_p = state.attn_q.ptr();
        let mut eps = RMS_EPS;
        let mut args = [
            arg_ptr(&mut q_p),
            arg_ptr(&mut qnw_p),
            arg_ptr(&mut pos_p),
            arg_ptr(&mut qo_p),
            arg_ptr(&mut eps),
        ];
        hip.launch(
            hip.kernel("full_attn_qnorm_imrope_only"),
            (24, 1, 1),
            (256, 1, 1),
            0,
            &mut args,
        )?;
    }

    let last_kvp = [(state.mtp_kv_pos - 1) as i32];
    hip.upload_async(&state.mtp_kv_pos_dev, &last_kvp)?;

    let (_, mtp_splits) = splitk_tier_and_splits(state.mtp_kv_pos - 1);
    if mtp_splits > 0 {
        let mut q_p = state.attn_q.ptr();
        let mut kc_p = state.mtp_k_cache.ptr();
        let mut ks_p = state.mtp_k_scale.ptr();
        let mut vc_p = state.mtp_v_cache.ptr();
        let mut vs_p = state.mtp_v_scale.ptr();
        let mut po_p = state.attn_split_o.ptr();
        let mut pml_p = state.attn_split_ml.ptr();
        let mut kvp_p = state.mtp_kv_pos_dev.ptr();
        let mut ns = mtp_splits;
        let mut max_ctx = state.kv_stride as i32;
        let mut args = [
            arg_ptr(&mut q_p),
            arg_ptr(&mut kc_p),
            arg_ptr(&mut ks_p),
            arg_ptr(&mut vc_p),
            arg_ptr(&mut vs_p),
            arg_ptr(&mut po_p),
            arg_ptr(&mut pml_p),
            arg_ptr(&mut kvp_p),
            arg_ptr(&mut ns),
            arg_ptr(&mut max_ctx),
        ];
        hip.launch(
            hip.kernel("full_attn_gqa_splitk"),
            (4, mtp_splits as u32, 1),
            (192, 1, 1),
            0,
            &mut args,
        )?;
        let mut out_p = state.attn_out.ptr();
        let mut rargs = [
            arg_ptr(&mut po_p),
            arg_ptr(&mut pml_p),
            arg_ptr(&mut out_p),
            arg_ptr(&mut ns),
        ];
        hip.launch(
            hip.kernel("full_attn_gqa_splitk_reduce"),
            (24, 1, 1),
            (256, 1, 1),
            0,
            &mut rargs,
        )?;
    } else {
        let mut q_p = state.attn_q.ptr();
        let mut kc_p = state.mtp_k_cache.ptr();
        let mut ks_p = state.mtp_k_scale.ptr();
        let mut vc_p = state.mtp_v_cache.ptr();
        let mut vs_p = state.mtp_v_scale.ptr();
        let mut out_p = state.attn_out.ptr();
        let mut kvp_p = state.mtp_kv_pos_dev.ptr();
        let mut mi = 1i32;
        let mut max_ctx = state.kv_stride as i32;
        let mut args = [
            arg_ptr(&mut q_p),
            arg_ptr(&mut kc_p),
            arg_ptr(&mut ks_p),
            arg_ptr(&mut vc_p),
            arg_ptr(&mut vs_p),
            arg_ptr(&mut out_p),
            arg_ptr(&mut kvp_p),
            arg_ptr(&mut mi),
            arg_ptr(&mut max_ctx),
        ];
        hip.launch(
            hip.kernel("full_attn_flash"),
            (24, 1, 1),
            (256, 1, 1),
            0,
            &mut args,
        )?;
    }

    // 8. Plain AttnGate on last row (qkv_buf holds Q+Gate with stride 12288!)
    {
        let mut ao_p = state.attn_out.ptr();
        let mut qkv_p = state.qkv_buf.ptr();
        let mut out_p = state.attn_q.ptr();
        let mut qkv_stride = 12288i32;
        let mut args = [
            arg_ptr(&mut ao_p),
            arg_ptr(&mut qkv_p),
            arg_ptr(&mut out_p),
            arg_ptr(&mut qkv_stride),
        ];
        hip.launch(
            hip.kernel("attn_gate_f32"),
            (24, 1, 1),
            (256, 1, 1),
            0,
            &mut args,
        )?;
    }

    // 9. attn_output + residual (1 row!)
    let mtp_x_last = state.mtp_x.ptr_at(last * N_EMBD * 4);
    launch_q4_matmul(hip, &mtp.attn_output, state.attn_q.ptr(), mtp_x_last, mtp_x_last, 1)?;

    // 10. post_attn_norm + FFN (1 row!)
    launch_rmsnorm_f32(hip, mtp_x_last, mtp.post_attn_norm.ptr(), state.x_norm.ptr(), N_EMBD, 1)?;
    launch_q4_matmul(
        hip,
        &mtp.ffn_gate_up,
        state.x_norm.ptr(),
        ptr::null_mut(),
        state.ffn_gate_up.ptr(),
        1,
    )?;
    {
        let mut gu_p = state.ffn_gate_up.ptr();
        let mut out_p = state.ffn_mid_f32.ptr();
        let mut nff = N_FF as i32;
        let mut args = [arg_ptr(&mut gu_p), arg_ptr(&mut out_p), arg_ptr(&mut nff)];
        hip.launch(
            hip.kernel("swiglu_f32"),
            (((N_FF + 255) / 256) as u32, 1, 1),
            (256, 1, 1),
            0,
            &mut args,
        )?;
    }
    launch_q4_matmul(hip, &mtp.ffn_down, state.ffn_mid_f32.ptr(), mtp_x_last, mtp_x_last, 1)?;

    // 11. shared_head_norm + Sign + FWHT -> x_rot_f16 AND save mtp_h_out
    launch_rmsnorm_fwht_5120(
        hip,
        mtp_x_last,
        mtp.shared_head_norm.ptr(),
        model.signs_5120.ptr(),
        state.x_rot_f16.ptr(),
        state.mtp_h_out.ptr(),
        1,
    )?;

    // 12. Shared LM Head (PQ2_0 output.weight) + GPU Argmax or Top-32
    launch_pq2_matmul(
        hip,
        &model.output,
        state.x_rot_f16.ptr(),
        ptr::null_mut(),
        state.logits.ptr(),
        1,
    )?;
    if use_gpu_topk {
        topk32_logits_gpu(hip, state, 1)?;
        Ok(None)
    } else {
        let ids = argmax_logits_gpu(hip, state, 1)?;
        Ok(Some(ids[0]))
    }
}
