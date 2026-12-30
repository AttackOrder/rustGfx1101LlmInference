mod gguf;
mod hip;
mod model;
mod repack;
mod sampler;
mod server;
mod tokenizer;
mod vision;

use crate::gguf::GgufFile;
use crate::hip::{HipContext, arg_ptr};
use crate::model::{
    BonsaiModel, BonsaiState, MAX_MTP_DRAFT, N_EMBD, N_VOCAB, SamplingParamsDev, TOPK_GPU,
    argmax_logits_gpu, choose_stage2_ext, decode_step_m1, draft_prompt_lookup,
    draft_prompt_lookup_strong, forward_mtp_step, forward_trunk_from_x, launch_embed_tokens,
    launch_pq2_matmul, launch_topk32, launch_topk32_full, mtp_draft_stage1, mtp_draft_stage2,
    register_all_kernels, topk32_logits_gpu, verify_batch_mtp,
};
use crate::repack::{
    WeightPack, decode_pq2_block_128, decode_ptq1_gguf_block_128, encode_4trits, encode_5trits,
    pack_pq2_word, pack_ptq1_row_blk_26, pack_ptq1_tile_blk_row, unpack_ptq1_tile_blk_row,
};
use crate::sampler::{PRESENCE_BITMAP_WORDS, Sampler, SamplerConfig, philox4x32_10_f32};
use crate::tokenizer::Tokenizer;
use crate::vision::VisionEncoder;
use half::f16;
use std::io::{self, Write};
use std::ptr;
use std::time::Instant;

static KERNEL_HSACO: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/bonsai_gfx1101.hsaco"));

struct CliArgs {
    model_path: String,
    mmproj_path: Option<String>,
    no_vision: bool,
    image_path: Option<String>,
    prompt: String,
    system: Option<String>,
    max_tokens: usize,
    ctx_len: usize,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    min_p: f32,
    presence_penalty: f32,
    seed: u64,
    mtp_draft: usize,
    max_verify_m: usize,
    lookup_draft: usize,
    use_graph: bool,
    fp32_ssm: bool,
    enable_thinking: bool,
    raw_prompt: bool,
    self_test: bool,
    profile: bool,
    bench: bool,
    max_pixels: usize,
    serve_addr: Option<String>,
    ctx_len_set: bool,
    max_tokens_set: bool,
    weight_pack: WeightPack,
    ram_prefix_cache_mb: usize,
}

fn parse_args() -> CliArgs {
    let mut cfg = CliArgs {
        model_path: "Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf".to_string(),
        mmproj_path: None,
        no_vision: false,
        image_path: None,
        prompt: "Explain why RDNA3 wave32 is well suited for ternary matrix-vector multiplication in 3 concise sentences.".to_string(),
        system: None,
        max_tokens: 256,
        ctx_len: 4096,
        temperature: 0.0,
        top_k: 20,
        top_p: 0.95,
        min_p: 0.05,
        presence_penalty: 0.0,
        seed: 42,
        mtp_draft: 3,
        max_verify_m: 6,
        lookup_draft: 0,
        use_graph: true,
        fp32_ssm: true,
        enable_thinking: false,
        raw_prompt: false,
        self_test: false,
        profile: false,
        bench: false,
        max_pixels: 768 * 768,
        serve_addr: None,
        ctx_len_set: false,
        max_tokens_set: false,
        weight_pack: WeightPack::Ptq1_0,
        ram_prefix_cache_mb: 4096,
    };

    let args: Vec<String> = std::env::args().collect();
    let mut explicit_serve = false;
    let mut explicit_cli = false;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "-m" | "--model" => {
                i += 1;
                cfg.model_path = args[i].clone();
            }
            "--mmproj" => {
                i += 1;
                cfg.mmproj_path = Some(args[i].clone());
                cfg.no_vision = false;
            }
            "--no-vision" => {
                cfg.no_vision = true;
            }
            "--weight-pack" => {
                i += 1;
                cfg.weight_pack = match args[i].as_str() {
                    "ptq1_0" | "ptq1" => WeightPack::Ptq1_0,
                    "pq2_0" | "pq2" => WeightPack::Pq2_0,
                    other => {
                        eprintln!("Invalid --weight-pack '{other}' (expected ptq1_0 or pq2_0)");
                        std::process::exit(1);
                    }
                };
            }
            "--image" => {
                i += 1;
                cfg.image_path = Some(args[i].clone());
                explicit_cli = true;
                if cfg.mmproj_path.is_none() {
                    cfg.mmproj_path = Some(
                        "Ternary-Bonsai-2.5-27B-mmproj-BF16.gguf".to_string(),
                    );
                }
            }
            "-p" | "--prompt" => {
                i += 1;
                cfg.prompt = args[i].clone();
                explicit_cli = true;
            }
            "--system" => {
                i += 1;
                cfg.system = Some(args[i].clone());
                explicit_cli = true;
            }
            "-n" | "--max-tokens" => {
                i += 1;
                cfg.max_tokens = args[i].parse().expect("invalid --max-tokens");
                cfg.max_tokens_set = true;
            }
            "-c" | "--ctx-len" => {
                i += 1;
                cfg.ctx_len = args[i].parse().expect("invalid --ctx-len");
                cfg.ctx_len_set = true;
            }
            "--temp" => {
                i += 1;
                cfg.temperature = args[i].parse().expect("invalid --temp");
            }
            "--top-k" => {
                i += 1;
                cfg.top_k = args[i].parse().expect("invalid --top-k");
            }
            "--top-p" => {
                i += 1;
                cfg.top_p = args[i].parse().expect("invalid --top-p");
            }
            "--min-p" => {
                i += 1;
                cfg.min_p = args[i].parse().expect("invalid --min-p");
            }
            "--presence-penalty" => {
                i += 1;
                cfg.presence_penalty = args[i].parse().expect("invalid --presence-penalty");
            }
            "--max-verify-m" => {
                i += 1;
                cfg.max_verify_m = args[i]
                    .parse::<usize>()
                    .expect("invalid --max-verify-m")
                    .clamp(4, MAX_MTP_DRAFT + 1);
            }
            "--ram-prefix-cache-mb" => {
                i += 1;
                cfg.ram_prefix_cache_mb = args[i].parse().expect("invalid --ram-prefix-cache-mb");
            }
            "--seed" => {
                i += 1;
                cfg.seed = args[i].parse().expect("invalid --seed");
            }
            "--mtp" | "--mtp-draft" => {
                i += 1;
                cfg.mtp_draft = args[i]
                    .parse::<usize>()
                    .expect("invalid --mtp-draft")
                    .min(MAX_MTP_DRAFT);
            }
            "--no-mtp" => {
                cfg.mtp_draft = 0;
            }
            "--lookup" => {
                if i + 1 < args.len() && !args[i + 1].starts_with('-') {
                    if let Ok(k) = args[i + 1].parse::<usize>() {
                        i += 1;
                        cfg.lookup_draft = k.min(MAX_MTP_DRAFT);
                    } else {
                        cfg.lookup_draft = MAX_MTP_DRAFT;
                    }
                } else {
                    cfg.lookup_draft = MAX_MTP_DRAFT;
                }
            }
            "--no-graph" => {
                cfg.use_graph = false;
            }
            "--fp32-ssm" => {
                cfg.fp32_ssm = true;
            }
            "--fp16-ssm" | "--fp16-ssdm" => {
                cfg.fp32_ssm = false;
            }
            "--think" => {
                cfg.enable_thinking = true;
            }
            "--raw" => {
                cfg.raw_prompt = true;
                explicit_cli = true;
            }
            "--self-test" => {
                cfg.self_test = true;
            }
            "--profile" => {
                cfg.profile = true;
            }
            "--bench" => {
                cfg.bench = true;
                explicit_cli = true;
            }
            "--cli" | "--no-serve" => {
                explicit_cli = true;
                cfg.serve_addr = None;
            }
            "--max-pixels" => {
                i += 1;
                cfg.max_pixels = args[i].parse().expect("invalid --max-pixels");
            }
            "--serve" => {
                explicit_serve = true;
                if i + 1 < args.len() && !args[i + 1].starts_with('-') {
                    i += 1;
                    cfg.serve_addr = Some(args[i].clone());
                } else {
                    cfg.serve_addr = Some("127.0.0.1:8080".to_string());
                }
            }
            "--port" => {
                explicit_serve = true;
                i += 1;
                let port = &args[i];
                let host = cfg
                    .serve_addr
                    .as_deref()
                    .and_then(|a| a.rsplit_once(':').map(|(h, _)| h))
                    .unwrap_or("127.0.0.1");
                cfg.serve_addr = Some(format!("{host}:{port}"));
            }
            "--host" => {
                explicit_serve = true;
                i += 1;
                let host = &args[i];
                let port = cfg
                    .serve_addr
                    .as_deref()
                    .and_then(|a| a.rsplit_once(':').map(|(_, p)| p))
                    .unwrap_or("8080");
                cfg.serve_addr = Some(format!("{host}:{port}"));
            }
            "-h" | "--help" => {
                println!(
                    "bonsai-gfx1101 — gfx1101-native Rust engine for Ternary-Bonsai-2.5-27B (PQ2_0 + MTP + mmproj BF16)\n\
                     Default (no CLI prompt flags): --model Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf --serve 127.0.0.1:8080 --mtp 3\n\
                     Options:\n\
                     \t-m, --model <path>       PQ2_0 GGUF path (default: Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf)\n\
                     \t--mmproj <path>          mmproj BF16 GGUF path (auto-loaded by server if present)\n\
                     \t--no-vision              Disable vision encoder auto-loading in server mode\n\
                     \t--image <path>           Input image (enables vision encoder, switches to one-shot CLI mode)\n\
                     \t-p, --prompt <text>      User prompt (switches to one-shot CLI mode)\n\
                     \t--system <text>          System prompt (switches to one-shot CLI mode)\n\
                     \t--cli, --no-serve        Run one-shot CLI mode instead of starting the HTTP server\n\
                     \t-n, --max-tokens <N>     Tokens to generate (default: 256 CLI, 2048 server)\n\
                     \t-c, --ctx-len <N>        KV cache capacity (default: 4096 CLI, auto up to 131072 in server leaving >=1.5 GiB free in Task Manager)\n\
                     \t--temp <F>               Temperature (0 = greedy, default: 0.0)\n\
                     \t--mtp <K>                MTP speculative draft steps 0..4 (default: 3)\n\
                     \t--no-mtp                 Disable MTP speculative decoding\n\
                     \t--lookup [K]             Prompt-lookup n-gram drafting 1..4 (works w/ --no-mtp!)\n\
                     \t--no-graph               Disable HIP Graph capture/replay\n\
                     \t--fp32-ssm               Use lossless FP32 GDN SSM state (default)\n\
                     \t--fp16-ssm               Opt-in to factorized FP16 (S=c*U) GDN SSM state (alias: --fp16-ssdm)\n\
                     \t--weight-pack <FMT>      GPU VRAM weight pack: ptq1_0 (default, -17.65% BW/VRAM) or pq2_0\n\
                     \t--think                  Enable <think> reasoning block\n\
                     \t--raw                    Send prompt verbatim without chat template (CLI mode)\n\
                     \t--serve [HOST:PORT]      Start OpenAI-compatible HTTP server (default mode: 127.0.0.1:8080)\n\
                     \t--host <ADDR>            HTTP server bind host (implies --serve)\n\
                     \t--port <PORT>            HTTP server bind port (implies --serve)\n\
                     \t--ram-prefix-cache-mb <N> Host-RAM system+tools prefix checkpoint cache in MB (default: 4096, 0 = off)\n\
                     \t--self-test              Run GPU kernel math verification tests\n\
                     \t--profile                Microbenchmark PQ2_0/BF16 kernels on gfx1101\n\
                     \t--bench                  Print detailed prefill/decode/MTP timings (CLI mode)"
                );
                std::process::exit(0);
            }
            other => {
                eprintln!("Unknown argument: {other}");
                std::process::exit(1);
            }
        }
        i += 1;
    }
    if !explicit_serve && !explicit_cli && !cfg.self_test && !cfg.profile {
        cfg.serve_addr = Some("127.0.0.1:8080".to_string());
    }
    cfg
}

fn run_self_test(hip: &HipContext) -> Result<(), String> {
    println!("[self-test] Verifying gfx1101 kernels against CPU reference...");
    let k = 256usize;
    let n = 80usize; // > 64 to test multi-tile 64x64 WMMA boundary!
    let m = 72usize; // > 64 to test multi-tile 64x64 WMMA boundary!
    let nb = k / 128;

    let mut w_f32 = vec![0.0f32; n * k];
    let mut qs_packed = vec![0u32; n * (k / 16)];
    let mut sc_f16 = vec![0u16; n * nb];

    let mut seed: u64 = 1234567;
    let mut next_u32 = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (seed >> 32) as u32
    };

    for row in 0..n {
        let tile = row / 16;
        let r16 = row % 16;
        for b in 0..nb {
            let d = 0.05 + (next_u32() % 100) as f32 * 0.002;
            let dh = f16::from_f32(d);
            let d_exact = dh.to_f32();
            sc_f16[(tile * nb + b) * 16 + r16] = dh.to_bits();
            for u in 0..8 {
                let mut raw_w = 0u32;
                for j in 0..16 {
                    let q = next_u32() % 3;
                    raw_w |= q << (j * 2);
                    w_f32[row * k + b * 128 + u * 16 + j] = (q as i32 - 1) as f32 * d_exact;
                }
                let half = u / 4;
                let sub = u % 4;
                qs_packed[((tile * nb + b) * 2 + half) * 64 + r16 * 4 + sub] = pack_pq2_word(raw_w);
            }
        }
    }

    let mut x_f32 = vec![0.0f32; m * k];
    let mut x_f16 = vec![0u16; m * k];
    for i in 0..m * k {
        let v = ((next_u32() % 2000) as f32 - 1000.0) * 0.003;
        let vh = f16::from_f32(v);
        x_f16[i] = vh.to_bits();
        x_f32[i] = vh.to_f32();
    }

    let mut c_ref = vec![0.0f32; m * n];
    for mi in 0..m {
        for ni in 0..n {
            let mut s = 0.0f32;
            for ki in 0..k {
                s += x_f32[mi * k + ki] * w_f32[ni * k + ki];
            }
            c_ref[mi * n + ni] = s;
        }
    }

    let qs_dev = hip.alloc(qs_packed.len() * 4)?;
    let sc_dev = hip.alloc(sc_f16.len() * 2)?;
    let x_dev = hip.alloc(x_f16.len() * 2)?;
    let out_dev = hip.alloc(m * n * 4)?;
    hip.upload(&qs_dev, &qs_packed)?;
    hip.upload(&sc_dev, &sc_f16)?;
    hip.upload(&x_dev, &x_f16)?;

    let w_mat = crate::repack::Pq2GpuMatrix {
        qs: qs_dev,
        scales: sc_dev,
        k,
        n,
        pack: WeightPack::Pq2_0,
    };

    for test_m in [1usize, 2, 3, 4, 5, m] {
        launch_pq2_matmul(hip, &w_mat, x_dev.ptr(), ptr::null_mut(), out_dev.ptr(), test_m)?;
        let mut out_gpu = vec![0.0f32; test_m * n];
        hip.download(&mut out_gpu, &out_dev)?;
        let err = out_gpu
            .iter()
            .zip(c_ref[..test_m * n].iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!("  pq2_0_matmul(M={test_m:2}) max_abs_err = {err:.2e}");
        assert!(err < 1e-4, "pq2_0_matmul(M={test_m}) failed: err={err}");
    }
    let part_dev = hip.alloc_zeroed(3 * 5 * n * 4)?;
    for test_m in [4usize, 5] {
        let mut qs_p = w_mat.qs.ptr();
        let mut sc_p = w_mat.scales.ptr();
        let mut x_p = x_dev.ptr();
        let mut part_p = part_dev.ptr();
        let mut res_p: *mut std::ffi::c_void = ptr::null_mut();
        let mut out_p = out_dev.ptr();
        let mut ki = k as i32;
        let mut ni = n as i32;
        let mut mi = test_m as i32;
        let kname = if test_m == 4 { "pq2_0_gemv_sk3_m4" } else { "pq2_0_gemv_sk3_m5" };
        let mut a1 = [arg_ptr(&mut qs_p), arg_ptr(&mut sc_p), arg_ptr(&mut x_p), arg_ptr(&mut part_p), arg_ptr(&mut ki), arg_ptr(&mut ni)];
        hip.launch(hip.kernel(kname), (((n + 31) / 32) as u32, 3, 1), (128, 1, 1), 0, &mut a1)?;
        let mut a2 = [arg_ptr(&mut part_p), arg_ptr(&mut res_p), arg_ptr(&mut out_p), arg_ptr(&mut ni), arg_ptr(&mut mi)];
        hip.launch(hip.kernel("pq2_0_gemv_sk3_reduce"), (((n + 255) / 256) as u32, test_m as u32, 1), (256, 1, 1), 0, &mut a2)?;
        let mut out_gpu = vec![0.0f32; test_m * n];
        hip.download(&mut out_gpu, &out_dev)?;
        let err = out_gpu
            .iter()
            .zip(c_ref[..test_m * n].iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!("  pq2_0_sk3(M={test_m:2})    max_abs_err = {err:.2e}");
        assert!(err < 1e-4, "pq2_0_sk3(M={test_m}) failed: err={err}");
    }

    // Exact bit-for-bit unpack parity between PQ2_0 and repacked PTQ1_0 across EVERY tensor width (5120, 6144, 17408),
    // plus native GGML_TYPE_PTQ1_0 (type 143) 28-byte block decode round-trip!
    for &width in &[5120usize, 6144, 17408] {
        let nb_w = width / 128;
        let mut tile_buf = vec![0u8; nb_w * 416];
        for r16 in 0..16usize {
            for b in 0..nb_w {
                let mut blk34 = [0u8; 34];
                let d_bits = f16::from_f32(0.02 + ((r16 * nb_w + b) % 97) as f32 * 0.003).to_bits();
                blk34[0..2].copy_from_slice(&d_bits.to_le_bytes());
                for byte_i in 0..32 {
                    let mut packed = 0u8;
                    for j in 0..4 {
                        let q = (next_u32() % 3) as u8;
                        packed |= q << (j * 2);
                    }
                    blk34[2 + byte_i] = packed;
                }
                let (d_pq2, trits_pq2) = decode_pq2_block_128(&blk34);
                assert_eq!(d_pq2, d_bits);
                pack_ptq1_tile_blk_row(&trits_pq2, &mut tile_buf[b * 416..(b + 1) * 416], r16);
                let trits_unpacked = unpack_ptq1_tile_blk_row(&tile_buf[b * 416..(b + 1) * 416], r16);
                assert_eq!(
                    trits_pq2, trits_unpacked,
                    "PTQ1_0 bit-for-bit unpack mismatch at width={width}, r16={r16}, b={b}"
                );
                // Also verify native GGML_TYPE_PTQ1_0 (28-byte block: qs[24], qh[2], d) round-trip
                let mut blk28 = [0u8; 28];
                for m_i in 0..16 {
                    blk28[m_i] = encode_5trits(
                        trits_pq2[m_i], trits_pq2[16 + m_i], trits_pq2[32 + m_i],
                        trits_pq2[48 + m_i], trits_pq2[64 + m_i],
                    );
                }
                for m_i in 0..8 {
                    blk28[16 + m_i] = encode_5trits(
                        trits_pq2[80 + m_i], trits_pq2[88 + m_i], trits_pq2[96 + m_i],
                        trits_pq2[104 + m_i], trits_pq2[112 + m_i],
                    );
                }
                for m_i in 0..2 {
                    blk28[24 + m_i] = encode_4trits(
                        trits_pq2[120 + m_i], trits_pq2[122 + m_i],
                        trits_pq2[124 + m_i], trits_pq2[126 + m_i],
                    );
                }
                blk28[26..28].copy_from_slice(&d_bits.to_le_bytes());
                let (d_ptq1, trits_gguf) = decode_ptq1_gguf_block_128(&blk28);
                assert_eq!(d_ptq1, d_bits);
                assert_eq!(trits_pq2, trits_gguf, "Native GGML_TYPE_PTQ1_0 decode mismatch at width={width}");
            }
        }
    }
    println!("  ptq1_0_unpack_parity(K=5120, 6144, 17408 + GGUF type 143) = EXACT BIT MATCH");

    // Verify ALL GPU PTQ1_0 matmul kernels (M=1..5, M=16, M=72, SK3, LUT, SMEM-M1, LDS-WMMA) & embed against CPU ref!
    {
        let mut ptq1_qs = vec![0u8; (n / 16) * nb * 416];
        for row in 0..n {
            let tile = row / 16;
            let r16 = row % 16;
            for b in 0..nb {
                let d_exact = f16::from_bits(sc_f16[(tile * nb + b) * 16 + r16]).to_f32();
                let mut trits = [0u8; 128];
                for j in 0..128 {
                    let v = w_f32[row * k + b * 128 + j] / d_exact;
                    trits[j] = if v < -0.5 { 0 } else if v > 0.5 { 2 } else { 1 };
                }
                pack_ptq1_tile_blk_row(
                    &trits,
                    &mut ptq1_qs[(tile * nb + b) * 416..(tile * nb + b + 1) * 416],
                    r16,
                );
            }
        }
        let ptq1_qs_dev = hip.alloc(ptq1_qs.len())?;
        hip.upload(&ptq1_qs_dev, &ptq1_qs)?;
        let ptq1_sc_dev = hip.alloc(sc_f16.len() * 2)?;
        hip.upload(&ptq1_sc_dev, &sc_f16)?;
        let w_ptq1 = crate::repack::Pq2GpuMatrix {
            qs: ptq1_qs_dev,
            scales: ptq1_sc_dev,
            k,
            n,
            pack: WeightPack::Ptq1_0,
        };
        for test_m in [1usize, 2, 3, 4, 5, 6, 7, 16, m] {
            launch_pq2_matmul(hip, &w_ptq1, x_dev.ptr(), ptr::null_mut(), out_dev.ptr(), test_m)?;
            let mut out_gpu = vec![0.0f32; test_m * n];
            hip.download(&mut out_gpu, &out_dev)?;
            let err = out_gpu
                .iter()
                .zip(c_ref[..test_m * n].iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            println!("  ptq1_0_matmul(M={test_m:2}) max_abs_err = {err:.2e}");
            assert!(err < 1e-4, "ptq1_0_matmul(M={test_m}) failed: err={err}");
        }
        let part_dev7 = hip.alloc(3 * 7 * n * 4)?;
        for test_m in [4usize, 5, 6, 7] {
            let mut qs_p = w_ptq1.qs.ptr();
            let mut sc_p = w_ptq1.scales.ptr();
            let mut x_p = x_dev.ptr();
            let mut part_p = part_dev7.ptr();
            let mut res_p: *mut std::ffi::c_void = ptr::null_mut();
            let mut out_p = out_dev.ptr();
            let mut ki = k as i32;
            let mut ni = n as i32;
            let mut mi = test_m as i32;
            let kname = match test_m {
                4 => "ptq1_0_gemv_sk3_m4",
                5 => "ptq1_0_gemv_sk3_m5",
                6 => "ptq1_0_gemv_sk3_m6",
                7 => "ptq1_0_gemv_sk3_m7",
                _ => unreachable!(),
            };
            let mut a1 = [arg_ptr(&mut qs_p), arg_ptr(&mut sc_p), arg_ptr(&mut x_p), arg_ptr(&mut part_p), arg_ptr(&mut ki), arg_ptr(&mut ni)];
            hip.launch(hip.kernel(kname), (((n + 31) / 32) as u32, 3, 1), (128, 1, 1), 0, &mut a1)?;
            let mut a2 = [arg_ptr(&mut part_p), arg_ptr(&mut res_p), arg_ptr(&mut out_p), arg_ptr(&mut ni), arg_ptr(&mut mi)];
            hip.launch(hip.kernel("pq2_0_gemv_sk3_reduce"), (((n + 255) / 256) as u32, test_m as u32, 1), (256, 1, 1), 0, &mut a2)?;
            let mut out_gpu = vec![0.0f32; test_m * n];
            hip.download(&mut out_gpu, &out_dev)?;
            let err = out_gpu.iter().zip(c_ref[..test_m * n].iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            println!("  ptq1_0_sk3(M={test_m:2})    max_abs_err = {err:.2e}");
            assert!(err < 1e-4, "ptq1_0_sk3(M={test_m}) failed: err={err}");
        }
        // Verify embed_ptq1_0_inv_hadamard matches embed_pq2_0_inv_hadamard bit-for-bit!
        let emb_n = 4usize;
        let emb_nb = 5120 / 128;
        let mut eq_pq2 = vec![0u32; emb_n * (5120 / 16)];
        let mut eq_ptq1 = vec![0u8; emb_n * emb_nb * 26];
        let mut esc = vec![0u16; emb_n * emb_nb];
        for tok in 0..emb_n {
            for b in 0..emb_nb {
                esc[tok * emb_nb + b] = f16::from_f32(0.04 + (tok + b) as f32 * 0.001).to_bits();
                let mut trits = [0u8; 128];
                for u in 0..8 {
                    let mut raw = 0u32;
                    for j in 0..16 {
                        let q = next_u32() % 3;
                        trits[u * 16 + j] = q as u8;
                        raw |= q << (j * 2);
                    }
                    eq_pq2[tok * (5120 / 16) + b * 8 + u] = pack_pq2_word(raw);
                }
                pack_ptq1_row_blk_26(&trits, &mut eq_ptq1[(tok * emb_nb + b) * 26..(tok * emb_nb + b + 1) * 26]);
            }
        }
        let eq_pq2_d = hip.alloc(eq_pq2.len() * 4)?; hip.upload(&eq_pq2_d, &eq_pq2)?;
        let eq_ptq1_d = hip.alloc(eq_ptq1.len())?; hip.upload(&eq_ptq1_d, &eq_ptq1)?;
        let esc_d = hip.alloc(esc.len() * 2)?; hip.upload(&esc_d, &esc)?;
        let signs_h: Vec<f32> = (0..5120).map(|i| if (i * 17 + 3) % 2 == 0 { 1.0 } else { -1.0 }).collect();
        let signs_d = hip.alloc(5120 * 4)?; hip.upload(&signs_d, &signs_h)?;
        let toks_h = [0i32, 1, 2, 3];
        let toks_d = hip.alloc(4 * 4)?; hip.upload(&toks_d, &toks_h)?;
        let out_e1 = hip.alloc_zeroed(4 * 5120 * 4)?;
        let out_e2 = hip.alloc_zeroed(4 * 5120 * 4)?;
        let mut hdim = 5120i32;
        let mut p1 = eq_pq2_d.ptr(); let mut ps = esc_d.ptr(); let mut psg = signs_d.ptr(); let mut pt = toks_d.ptr(); let mut po1 = out_e1.ptr();
        let mut ae1 = [arg_ptr(&mut p1), arg_ptr(&mut ps), arg_ptr(&mut psg), arg_ptr(&mut pt), arg_ptr(&mut po1), arg_ptr(&mut hdim)];
        hip.launch(hip.kernel("embed_pq2_0_inv_hadamard"), (5, 4, 1), (256, 1, 1), 0, &mut ae1)?;
        let mut p2 = eq_ptq1_d.ptr(); let mut po2 = out_e2.ptr();
        let mut ae2 = [arg_ptr(&mut p2), arg_ptr(&mut ps), arg_ptr(&mut psg), arg_ptr(&mut pt), arg_ptr(&mut po2), arg_ptr(&mut hdim)];
        hip.launch(hip.kernel("embed_ptq1_0_inv_hadamard"), (5, 4, 1), (256, 1, 1), 0, &mut ae2)?;
        let mut h_e1 = vec![0.0f32; 4 * 5120]; hip.download(&mut h_e1, &out_e1)?;
        let mut h_e2 = vec![0.0f32; 4 * 5120]; hip.download(&mut h_e2, &out_e2)?;
        let emb_err = h_e1.iter().zip(h_e2.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!("  embed_ptq1_0_inv_hadamard(M=4) max_diff_vs_pq2 = {emb_err:.2e}");
        assert_eq!(emb_err, 0.0, "embed_ptq1_0 mismatch: {emb_err}");
    }

    // Test BF16 64x64 WMMA with K=80 (non-multiple of 32, multiple of 16 -> tests k_rem=16 tail!)
    let bf16_k = 80usize;
    let bf16_n = 72usize;
    let bf16_m = 68usize;
    let mut bw_u16 = vec![0u16; bf16_n * bf16_k];
    let mut bx_f32 = vec![0.0f32; bf16_m * bf16_k];
    let mut b_bias = vec![0.0f32; bf16_n];
    for i in 0..bw_u16.len() {
        let f = ((next_u32() % 1000) as f32 - 500.0) * 0.004;
        bw_u16[i] = (f.to_bits() >> 16) as u16;
    }
    for i in 0..bx_f32.len() {
        let f = ((next_u32() % 1000) as f32 - 500.0) * 0.004;
        bx_f32[i] = f32::from_bits(f.to_bits() & 0xFFFF_0000);
    }
    for i in 0..bf16_n {
        b_bias[i] = ((next_u32() % 200) as f32 - 100.0) * 0.01;
    }
    let mut bc_ref = vec![0.0f32; bf16_m * bf16_n];
    for mi in 0..bf16_m {
        for ni in 0..bf16_n {
            let mut s = b_bias[ni];
            for ki in 0..bf16_k {
                let wf = f32::from_bits((bw_u16[ni * bf16_k + ki] as u32) << 16);
                s += bx_f32[mi * bf16_k + ki] * wf;
            }
            bc_ref[mi * bf16_n + ni] = s;
        }
    }
    let bw_dev = hip.alloc(bw_u16.len() * 2)?;
    let bx_dev = hip.alloc(bx_f32.len() * 4)?;
    let bb_dev = hip.alloc(b_bias.len() * 4)?;
    let bo_dev = hip.alloc(bf16_m * bf16_n * 4)?;
    hip.upload(&bw_dev, &bw_u16)?;
    hip.upload(&bx_dev, &bx_f32)?;
    hip.upload(&bb_dev, &b_bias)?;
    {
        let mut wp = bw_dev.ptr();
        let mut xp = bx_dev.ptr();
        let mut bp = bb_dev.ptr();
        let mut rp: *mut std::ffi::c_void = ptr::null_mut();
        let mut op = bo_dev.ptr();
        let mut ki = bf16_k as i32;
        let mut ni = bf16_n as i32;
        let mut mi = bf16_m as i32;
        let mut gi = 0i32;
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
        hip.launch(
            hip.kernel("bf16_gemm_wmma"),
            (((bf16_n + 63) / 64) as u32, ((bf16_m + 63) / 64) as u32, 1),
            (128, 1, 1),
            0,
            &mut args,
        )?;
    }
    let mut bo_gpu = vec![0.0f32; bf16_m * bf16_n];
    hip.download(&mut bo_gpu, &bo_dev)?;
    let err_bf16 = bo_gpu
        .iter()
        .zip(bc_ref.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!("  bf16_gemm_wmma(64x64, K=80) max_abs_err = {err_bf16:.2e}");
    assert!(err_bf16 < 1e-4, "bf16_gemm_wmma failed: err={err_bf16}");

    // Test topk32_vocab_f32 across 3 rows:
    //   Row 0: normal pseudo-random logits (fast register path)
    //   Row 1: 40 large values clustered on thread 0 (triggers LDS fallback v3 > lb)
    //   Row 2: 1200 large values clustered on thread 7 (triggers adversarial >1024 fallback)
    {
        let m_tk = 3usize;
        let mut h_logits = vec![0.0f32; m_tk * N_VOCAB];
        for r in 0..m_tk {
            for i in 0..N_VOCAB {
                h_logits[r * N_VOCAB + i] = ((next_u32() % 200_000) as f32 - 100_000.0) * 1e-4;
            }
        }
        for k in 0..40usize {
            h_logits[1 * N_VOCAB + k * 512] = 50.0 + (k as f32) * 0.25;
        }
        for k in 0..1200usize {
            let idx = 7 + k * 512;
            if idx < N_VOCAB {
                h_logits[2 * N_VOCAB + idx] = 20.0 + (k as f32) * 0.05;
            }
        }
        let logits_dev = hip.alloc(h_logits.len() * 4)?;
        let out_v_dev = hip.alloc(m_tk * TOPK_GPU * 4)?;
        let out_i_dev = hip.alloc(m_tk * TOPK_GPU * 4)?;
        hip.upload(&logits_dev, &h_logits)?;
        launch_topk32(hip, logits_dev.ptr(), out_v_dev.ptr(), out_i_dev.ptr(), m_tk)?;
        let mut gpu_v = vec![0.0f32; m_tk * TOPK_GPU];
        let mut gpu_i = vec![0i32; m_tk * TOPK_GPU];
        hip.download(&mut gpu_v, &out_v_dev)?;
        hip.download(&mut gpu_i, &out_i_dev)?;

        let test_sampler = Sampler::new(SamplerConfig::default());
        for r in 0..m_tk {
            let row = &h_logits[r * N_VOCAB..(r + 1) * N_VOCAB];
            let mut pairs: Vec<(usize, f32)> = row.iter().copied().enumerate().collect();
            pairs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let gv = &gpu_v[r * TOPK_GPU..(r + 1) * TOPK_GPU];
            let gi = &gpu_i[r * TOPK_GPU..(r + 1) * TOPK_GPU];
            for k in 0..TOPK_GPU {
                assert_eq!(
                    gi[k] as usize, pairs[k].0,
                    "topk32 row {r} rank {k} id mismatch: gpu={} ref={}",
                    gi[k], pairs[k].0
                );
                assert_eq!(
                    gv[k].to_bits(),
                    pairs[k].1.to_bits(),
                    "topk32 row {r} rank {k} val mismatch: gpu={} ref={}",
                    gv[k],
                    pairs[k].1
                );
            }
            let p_cpu = test_sampler.filtered_probs(row);
            let p_gpu = test_sampler.filtered_probs_from_topk(gv, gi);
            assert_eq!(p_cpu.len(), p_gpu.len(), "topk32 filtered_probs len mismatch on row {r}");
            for (a, b) in p_cpu.iter().zip(p_gpu.iter()) {
                assert_eq!(a.0, b.0, "topk32 filtered_probs id mismatch on row {r}");
                assert!((a.1 - b.1).abs() < 1e-6, "topk32 filtered_probs prob mismatch on row {r}");
            }
        }
        println!("  topk32_vocab_f32(3 rows: fast + LDS fallback + >1024 fallback) = EXACT BIT MATCH");
    }

    // Test GPU Philox4x32-10 stochastic topk32 sampling + speculative presence_penalty parity
    // under both PrismML stochastic configs:
    //   (A) temp=0.7, top_p=0.80, top_k=20, presence_penalty=1.5
    //   (B) temp=1.0, top_p=0.95, top_k=20, presence_penalty=0.0
    {
        let mut h_logits = vec![0.0f32; N_VOCAB];
        for i in 0..N_VOCAB {
            h_logits[i] = ((next_u32() % 100_000) as f32 - 50_000.0) * 1e-4;
        }
        let hot_ids: [usize; 24] = [
            17, 1024, 5000, 9999, 12345, 22222, 33333, 44444, 55555, 66666, 77777, 88888,
            99999, 111111, 122222, 133333, 144444, 155555, 166666, 177777, 188888, 199999,
            210000, 220000,
        ];
        for (rank, &id) in hot_ids.iter().enumerate() {
            h_logits[id] = 12.0 - (rank as f32) * 0.12;
        }
        let logits_dev = hip.alloc(N_VOCAB * 4)?;
        hip.upload(&logits_dev, &h_logits)?;
        let tv_dev = hip.alloc_zeroed(TOPK_GPU * 4)?;
        let ti_dev = hip.alloc_zeroed(TOPK_GPU * 4)?;
        let bm_dev = hip.alloc_zeroed(PRESENCE_BITMAP_WORDS * 4)?;
        let sp_dev = hip.alloc_zeroed(64)?;
        let spec_dev = hip.alloc_zeroed(8 * 4)?;
        let dt_dev = hip.alloc_zeroed(8 * 4)?;
        let dp_dev = hip.alloc_zeroed(8 * 4)?;
        let dq_dev = hip.alloc_zeroed(8 * 4)?;
        let qp_dev = hip.alloc_zeroed(6 * TOPK_GPU * 4)?;
        let qi_dev = hip.alloc_zeroed(6 * TOPK_GPU * 4)?;
        let ql_dev = hip.alloc_zeroed(6 * 4)?;
        let nt_dev = hip.alloc_zeroed(16)?;
        let kvp_dev = hip.alloc_zeroed(16)?;
        let lkvp_dev = hip.alloc_zeroed(16)?;
        hip.sync()?;

        let committed_init: [u32; 3] = [hot_ids[0] as u32, hot_ids[2] as u32, hot_ids[5] as u32];
        {
            let mut bp = bm_dev.ptr();
            let mut t0 = committed_init[0] as i32;
            let mut t1 = committed_init[1] as i32;
            let mut t2 = committed_init[2] as i32;
            let mut neg = -1i32;
            let mut cnt = 3i32;
            let mut args = [
                arg_ptr(&mut bp),
                arg_ptr(&mut t0),
                arg_ptr(&mut t1),
                arg_ptr(&mut t2),
                arg_ptr(&mut neg),
                arg_ptr(&mut neg),
                arg_ptr(&mut neg),
                arg_ptr(&mut neg),
                arg_ptr(&mut cnt),
            ];
            hip.launch(hip.kernel("presence_bitmap_set_tokens"), (1, 1, 1), (32, 1, 1), 0, &mut args)?;
        }

        let configs = [
            SamplerConfig { temperature: 0.7, top_k: 20, top_p: 0.80, min_p: 0.0, presence_penalty: 1.5, seed: 1337 },
            SamplerConfig { temperature: 1.0, top_k: 20, top_p: 0.95, min_p: 0.0, presence_penalty: 0.0, seed: 4242 },
        ];
        for (ci, cfg_s) in configs.iter().enumerate() {
            let mut cpu_sampler = Sampler::new(*cfg_s);
            for &t in &committed_init {
                cpu_sampler.mark_present(t);
            }
            let sp = SamplingParamsDev::from_config(cfg_s, 7 + ci as u32);
            hip.upload(&sp_dev, &[sp])?;
            hip.upload(&kvp_dev, &[100i32])?;
            hip.upload(&lkvp_dev, &[100i32])?;

            let mut cpu_spec: Vec<u32> = Vec::new();
            for step in 0..3usize {
                launch_topk32_full(
                    hip,
                    logits_dev.ptr(),
                    tv_dev.ptr(),
                    ti_dev.ptr(),
                    1,
                    bm_dev.ptr(),
                    sp_dev.ptr(),
                    spec_dev.ptr(),
                    step as i32,
                )?;
                let mut tv = tv_dev.ptr();
                let mut ti = ti_dev.ptr();
                let mut spp = sp_dev.ptr();
                let mut dt = dt_dev.ptr();
                let mut dp = dp_dev.ptr();
                let mut dq = dq_dev.ptr();
                let mut qp = qp_dev.ptr();
                let mut qi = qi_dev.ptr();
                let mut ql = ql_dev.ptr();
                let mut st = spec_dev.ptr();
                let mut nt = nt_dev.ptr();
                let mut kvp = kvp_dev.ptr();
                let mut lkvp = lkvp_dev.ptr();
                let mut dstep = step as i32;
                let mut sargs = [
                    arg_ptr(&mut tv), arg_ptr(&mut ti), arg_ptr(&mut spp),
                    arg_ptr(&mut dt), arg_ptr(&mut dp), arg_ptr(&mut dq),
                    arg_ptr(&mut qp), arg_ptr(&mut qi), arg_ptr(&mut ql),
                    arg_ptr(&mut st), arg_ptr(&mut nt), arg_ptr(&mut kvp),
                    arg_ptr(&mut lkvp), arg_ptr(&mut dstep),
                ];
                hip.launch(hip.kernel("topk32_sample_draft_step_f32"), (1, 1, 1), (32, 1, 1), 0, &mut sargs)?;

                let mut g_tok = [0i32; 6];
                let mut g_pmax = [0.0f32; 6];
                let mut g_qch = [0.0f32; 6];
                let mut g_qp = vec![0.0f32; 6 * TOPK_GPU];
                let mut g_qi = vec![0i32; 6 * TOPK_GPU];
                let mut g_ql = [0i32; 6];
                let mut g_kvp = [0i32; 1];
                hip.download(&mut g_tok, &dt_dev)?;
                hip.download(&mut g_pmax, &dp_dev)?;
                hip.download(&mut g_qch, &dq_dev)?;
                hip.download(&mut g_qp, &qp_dev)?;
                hip.download(&mut g_qi, &qi_dev)?;
                hip.download(&mut g_ql, &ql_dev)?;
                hip.download(&mut g_kvp, &kvp_dev)?;

                assert_eq!(g_kvp[0], 101 + step as i32, "GPU mtp_kv_pos increment mismatch");
                let cpu_q = cpu_sampler.filtered_probs_with_spec(&h_logits, &cpu_spec);
                let g_k = g_ql[step] as usize;
                assert_eq!(g_k, cpu_q.len(), "GPU Philox topk32 q_len mismatch (cfg {ci} step {step})");
                for j in 0..g_k {
                    assert_eq!(g_qi[step * TOPK_GPU + j] as u32, cpu_q[j].0, "q_id mismatch");
                    assert!((g_qp[step * TOPK_GPU + j] - cpu_q[j].1).abs() < 1e-5, "q_prob mismatch");
                }
                assert!((g_pmax[step] - cpu_q[0].1).abs() < 1e-5, "p_max mismatch");

                let r = philox4x32_10_f32(sp.seed_lo, sp.seed_hi, sp.counter_base, step as u32);
                let mut rem = r;
                let mut cpu_chosen = cpu_q[0].0;
                let mut cpu_qch = cpu_q[0].1;
                for &(id, p) in &cpu_q {
                    rem -= p;
                    if rem <= 0.0 {
                        cpu_chosen = id;
                        cpu_qch = p;
                        break;
                    }
                }
                assert_eq!(g_tok[step] as u32, cpu_chosen, "GPU vs CPU Philox sampled token mismatch!");
                assert!((g_qch[step] - cpu_qch).abs() < 1e-5, "q_chosen mismatch");
                cpu_spec.push(cpu_chosen);
            }
        }
        let mut bm_after = vec![0u32; PRESENCE_BITMAP_WORDS];
        hip.download(&mut bm_after, &bm_dev)?;
        let mut bm_expected = vec![0u32; PRESENCE_BITMAP_WORDS];
        for &t in &committed_init {
            bm_expected[(t as usize) >> 5] |= 1u32 << (t & 31);
        }
        assert_eq!(bm_after, bm_expected, "presence_bitmap_dev mutated during speculative draft!");
        println!("  gpu_philox_topk32 + speculative presence_penalty(1.5 & 0.0) = EXACT BIT MATCH (0 bitmap mutation)");

        for (label, cfg_l) in [
            ("temp=0.7/top_p=0.80/top_k=20/pp=1.5", configs[0]),
            ("temp=1.0/top_p=0.95/top_k=20/pp=0.0", configs[1]),
        ] {
            let mut s_lev = Sampler::new(cfg_l);
            for &t in &committed_init {
                s_lev.mark_present(t);
            }
            let mut target_logits = h_logits.clone();
            let mut draft_logits = h_logits.clone();
            for (rank, &id) in hot_ids.iter().enumerate() {
                draft_logits[id] += ((rank as f32 * 1.7).sin()) * 0.45;
                target_logits[id] += ((rank as f32 * 2.3).cos()) * 0.35;
            }
            let spec_tok = [hot_ids[1] as u32];
            let p_dist = s_lev.filtered_probs_with_spec(&target_logits, &spec_tok);
            let q_dist = s_lev.filtered_probs_with_spec(&draft_logits, &spec_tok);
            // Extract top-32 penalized target logits once via GPU topk32_vocab_f32 (just like live verify!)
            hip.upload(&logits_dev, &target_logits)?;
            let sp_l = SamplingParamsDev::from_config(&cfg_l, 99);
            hip.upload(&sp_dev, &[sp_l])?;
            hip.upload(&spec_dev, &[spec_tok[0] as i32])?;
            launch_topk32_full(
                hip,
                logits_dev.ptr(),
                tv_dev.ptr(),
                ti_dev.ptr(),
                1,
                bm_dev.ptr(),
                sp_dev.ptr(),
                spec_dev.ptr(),
                1,
            )?;
            let mut tv_h = vec![0.0f32; TOPK_GPU];
            let mut ti_h = vec![0i32; TOPK_GPU];
            hip.download(&mut tv_h, &tv_dev)?;
            hip.download(&mut ti_h, &ti_dev)?;

            let n_trials = 200_000usize;
            let mut counts = std::collections::HashMap::<u32, usize>::new();
            for _ in 0..n_trials {
                let d = s_lev.sample_from_probs(&q_dist);
                let out = match s_lev.verify_draft_stochastic_from_topk(
                    &tv_h,
                    &ti_h,
                    d,
                    Some(&q_dist),
                ) {
                    None => d,
                    Some(repl) => repl,
                };
                *counts.entry(out).or_insert(0) += 1;
            }
            let mut tvd = 0.0f64;
            for &(id, pi) in &p_dist {
                let emp = *counts.get(&id).unwrap_or(&0) as f64 / n_trials as f64;
                tvd += 0.5 * (emp - pi as f64).abs();
            }
            for (&id, &c) in &counts {
                if !p_dist.iter().any(|&(pid, _)| pid == id) {
                    panic!("Leviathan emitted out-of-support token {id} ({c} times) for {label}");
                }
            }
            println!("  leviathan_rejection({label}, N={n_trials}) TVD = {tvd:.4} (exact marginal)");
            assert!(tvd < 0.008, "Leviathan TVD too high for {label}: {tvd}");
        }
    }

    // Test full_attn_flash_prefill_q8 (BK=32, 12-wave D-split=2) against exact CPU FP32 Q8_0 reference!
    // Uses non-multiple-of-16 M=37 and non-multiple-of-32 kv_start=45 (kv_end=82) to test all edge tiles!
    {
        let m_fa = 37usize;
        let kv_start = 45usize;
        let kv_total = kv_start + m_fa;
        let max_ctx_fa = 128usize;
        let mut q_h = vec![0u16; m_fa * 24 * 256];
        let mut q_f = vec![0.0f32; m_fa * 24 * 256];
        for i in 0..q_h.len() {
            let v = ((next_u32() % 2000) as f32 - 1000.0) * 0.002 * 0.0625;
            let vh = f16::from_f32(v);
            q_h[i] = vh.to_bits();
            q_f[i] = vh.to_f32();
        }
        let mut k_q8 = vec![0i8; 4 * max_ctx_fa * 256];
        let mut k_sc = vec![0u16; 4 * max_ctx_fa * 8];
        let mut v_q8 = vec![0i8; 4 * max_ctx_fa * 256];
        let mut v_sc = vec![0u16; 4 * max_ctx_fa * 8];
        for kvh in 0..4usize {
            for t in 0..kv_total {
                let hpos = kvh * max_ctx_fa + t;
                for b in 0..8usize {
                    let ks = f16::from_f32(0.01 + (next_u32() % 50) as f32 * 0.0005);
                    let vs = f16::from_f32(0.01 + (next_u32() % 50) as f32 * 0.0005);
                    k_sc[hpos * 8 + b] = ks.to_bits();
                    v_sc[hpos * 8 + b] = vs.to_bits();
                    for j in 0..32usize {
                        k_q8[hpos * 256 + b * 32 + j] = ((next_u32() % 255) as i32 - 127) as i8;
                        v_q8[hpos * 256 + b * 32 + j] = ((next_u32() % 255) as i32 - 127) as i8;
                    }
                }
            }
        }
        let q_dev = hip.alloc(q_h.len() * 2)?;
        let kq_dev = hip.alloc(k_q8.len())?;
        let ks_dev = hip.alloc(k_sc.len() * 2)?;
        let vq_dev = hip.alloc(v_q8.len())?;
        let vs_dev = hip.alloc(v_sc.len() * 2)?;
        let out_fa_dev = hip.alloc_zeroed(m_fa * 24 * 256 * 4)?;
        let kvp_dev = hip.alloc(16)?;
        hip.upload(&q_dev, &q_h)?;
        hip.upload(&kq_dev, &k_q8)?;
        hip.upload(&ks_dev, &k_sc)?;
        hip.upload(&vq_dev, &v_q8)?;
        hip.upload(&vs_dev, &v_sc)?;
        hip.upload(&kvp_dev, &[kv_start as i32])?;

        let mut q_p = q_dev.ptr();
        let mut kc_p = kq_dev.ptr();
        let mut ks_p = ks_dev.ptr();
        let mut vc_p = vq_dev.ptr();
        let mut vs_p = vs_dev.ptr();
        let mut o_p = out_fa_dev.ptr();
        let mut kvp_p = kvp_dev.ptr();
        let mut mi = m_fa as i32;
        let mut mc = max_ctx_fa as i32;
        let mut args = [
            arg_ptr(&mut q_p), arg_ptr(&mut kc_p), arg_ptr(&mut ks_p),
            arg_ptr(&mut vc_p), arg_ptr(&mut vs_p), arg_ptr(&mut o_p),
            arg_ptr(&mut kvp_p), arg_ptr(&mut mi), arg_ptr(&mut mc),
        ];
        hip.launch(
            hip.kernel("full_attn_flash_prefill_q8"),
            (((m_fa + 31) / 32) as u32, 4, 1),
            (384, 1, 1),
            0,
            &mut args,
        )?;
        let mut out_gpu = vec![0.0f32; m_fa * 24 * 256];
        hip.download(&mut out_gpu, &out_fa_dev)?;

        let mut max_err = 0.0f32;
        let mut max_err_f16p = 0.0f32;
        for m_i in 0..m_fa {
            let causal_end = kv_start + m_i + 1;
            for qh in 0..24usize {
                let kvh = qh / 6;
                let mut scores = vec![0.0f32; causal_end];
                let mut smax = f32::NEG_INFINITY;
                for t in 0..causal_end {
                    let hpos = kvh * max_ctx_fa + t;
                    let mut dot = 0.0f32;
                    for d in 0..256usize {
                        let kf = (k_q8[hpos * 256 + d] as f32) * f16::from_bits(k_sc[hpos * 8 + d / 32]).to_f32();
                        dot += q_f[(m_i * 24 + qh) * 256 + d] * kf;
                    }
                    scores[t] = dot;
                    if dot > smax { smax = dot; }
                }
                let mut lsum = 0.0f32;
                let mut o_ref = [0.0f32; 256];
                let mut o_ref_f16p = [0.0f32; 256];
                for t in 0..causal_end {
                    let p = (scores[t] - smax).exp();
                    let p16 = f16::from_f32(p).to_f32();
                    lsum += p;
                    let hpos = kvh * max_ctx_fa + t;
                    for d in 0..256usize {
                        let vf = (v_q8[hpos * 256 + d] as f32) * f16::from_bits(v_sc[hpos * 8 + d / 32]).to_f32();
                        o_ref[d] += p * vf;
                        o_ref_f16p[d] += p16 * vf;
                    }
                }
                for d in 0..256usize {
                    let r = o_ref[d] / lsum;
                    let r16 = o_ref_f16p[d] / lsum;
                    let g = out_gpu[(m_i * 24 + qh) * 256 + d];
                    let e = (g - r).abs();
                    let e16 = (g - r16).abs();
                    if e > max_err { max_err = e; }
                    if e16 > max_err_f16p { max_err_f16p = e16; }
                }
            }
        }
        println!("  full_attn_flash_prefill_q8(M=37, kv=45..82) max_abs_err = {max_err:.2e} (vs f16-P ref: {max_err_f16p:.2e})");
        assert!(max_err < 5e-3 && max_err_f16p < 4e-3, "full_attn_flash_prefill_q8 failed: max_abs_err={max_err}, f16p={max_err_f16p}");

        // Verify Split-KV FA2 prefill (full_attn_flash_prefill_q8_splitk + reduce) against BOTH CPU ref & single-split GPU!
        // Use kv_start=113, m_fa=37 (causal_end=114..150, across 5 tiles) with n_splits=7 to exercise
        // full tiles, causal boundary splits, partial tail splits, AND empty splits!
        let kv_sk = 113usize;
        let max_ctx_sk = 192usize;
        let n_splits_test = 7usize;
        let mut k_q8_sk = vec![0i8; 4 * max_ctx_sk * 256];
        let mut k_sc_sk = vec![0u16; 4 * max_ctx_sk * 8];
        let mut v_q8_sk = vec![0i8; 4 * max_ctx_sk * 256];
        let mut v_sc_sk = vec![0u16; 4 * max_ctx_sk * 8];
        for h in 0..4usize {
            for t in 0..(kv_sk + m_fa) {
                let hpos = h * max_ctx_sk + t;
                for b in 0..8usize {
                    k_sc_sk[hpos * 8 + b] = f16::from_f32(0.015 + (next_u32() % 20) as f32 * 0.001).to_bits();
                    v_sc_sk[hpos * 8 + b] = f16::from_f32(0.015 + (next_u32() % 20) as f32 * 0.001).to_bits();
                }
                for d in 0..256usize {
                    k_q8_sk[hpos * 256 + d] = ((next_u32() % 255) as i32 - 127) as i8;
                    v_q8_sk[hpos * 256 + d] = ((next_u32() % 255) as i32 - 127) as i8;
                }
            }
        }
        let kq_sk_dev = hip.alloc(k_q8_sk.len())?;
        let ks_sk_dev = hip.alloc(k_sc_sk.len() * 2)?;
        let vq_sk_dev = hip.alloc(v_q8_sk.len())?;
        let vs_sk_dev = hip.alloc(v_sc_sk.len() * 2)?;
        let po_sk_dev = hip.alloc_zeroed(n_splits_test * m_fa * 24 * 256 * 4)?;
        let pml_sk_dev = hip.alloc_zeroed(n_splits_test * m_fa * 24 * 2 * 4)?;
        let out_sk_dev = hip.alloc_zeroed(m_fa * 24 * 256 * 4)?;
        let out_1s_dev = hip.alloc_zeroed(m_fa * 24 * 256 * 4)?;
        hip.upload(&kq_sk_dev, &k_q8_sk)?;
        hip.upload(&ks_sk_dev, &k_sc_sk)?;
        hip.upload(&vq_sk_dev, &v_q8_sk)?;
        hip.upload(&vs_sk_dev, &v_sc_sk)?;
        hip.upload(&kvp_dev, &[kv_sk as i32])?;

        let mut q_p2 = q_dev.ptr();
        let mut kc_p2 = kq_sk_dev.ptr();
        let mut ks_p2 = ks_sk_dev.ptr();
        let mut vc_p2 = vq_sk_dev.ptr();
        let mut vs_p2 = vs_sk_dev.ptr();
        let mut po_p2 = po_sk_dev.ptr();
        let mut pml_p2 = pml_sk_dev.ptr();
        let mut o_sk_p = out_sk_dev.ptr();
        let mut o_1s_p = out_1s_dev.ptr();
        let mut kvp_p2 = kvp_dev.ptr();
        let mut mi2 = m_fa as i32;
        let mut mc2 = max_ctx_sk as i32;
        let mut ns2 = n_splits_test as i32;
        let q_blks = ((m_fa + 31) / 32) as u32;
        let mut a_1s = [
            arg_ptr(&mut q_p2), arg_ptr(&mut kc_p2), arg_ptr(&mut ks_p2),
            arg_ptr(&mut vc_p2), arg_ptr(&mut vs_p2), arg_ptr(&mut o_1s_p),
            arg_ptr(&mut kvp_p2), arg_ptr(&mut mi2), arg_ptr(&mut mc2),
        ];
        hip.launch(hip.kernel("full_attn_flash_prefill_q8"), (q_blks, 4, 1), (384, 1, 1), 0, &mut a_1s)?;
        let mut a_sk = [
            arg_ptr(&mut q_p2), arg_ptr(&mut kc_p2), arg_ptr(&mut ks_p2),
            arg_ptr(&mut vc_p2), arg_ptr(&mut vs_p2), arg_ptr(&mut po_p2), arg_ptr(&mut pml_p2),
            arg_ptr(&mut kvp_p2), arg_ptr(&mut mi2), arg_ptr(&mut mc2), arg_ptr(&mut ns2),
        ];
        hip.launch(hip.kernel("full_attn_flash_prefill_q8_splitk"), (q_blks, 4, n_splits_test as u32), (384, 1, 1), 0, &mut a_sk)?;
        let mut a_red = [
            arg_ptr(&mut po_p2), arg_ptr(&mut pml_p2), arg_ptr(&mut o_sk_p),
            arg_ptr(&mut mi2), arg_ptr(&mut ns2),
        ];
        hip.launch(hip.kernel("full_attn_flash_prefill_splitk_reduce"), (24, m_fa as u32, 1), (256, 1, 1), 0, &mut a_red)?;

        let mut out_sk_gpu = vec![0.0f32; m_fa * 24 * 256];
        let mut out_1s_gpu = vec![0.0f32; m_fa * 24 * 256];
        hip.download(&mut out_sk_gpu, &out_sk_dev)?;
        hip.download(&mut out_1s_gpu, &out_1s_dev)?;

        let mut max_err_sk_cpu = 0.0f32;
        let mut max_err_sk_vs_1s = 0.0f32;
        for m_i in 0..m_fa {
            let causal_end = kv_sk + m_i + 1;
            for qh in 0..24usize {
                let kvh = qh / 6;
                let mut scores = vec![0.0f32; causal_end];
                let mut smax = f32::NEG_INFINITY;
                for t in 0..causal_end {
                    let hpos = kvh * max_ctx_sk + t;
                    let mut dot = 0.0f32;
                    for d in 0..256usize {
                        let kf = (k_q8_sk[hpos * 256 + d] as f32) * f16::from_bits(k_sc_sk[hpos * 8 + d / 32]).to_f32();
                        dot += q_f[(m_i * 24 + qh) * 256 + d] * kf;
                    }
                    scores[t] = dot;
                    if dot > smax { smax = dot; }
                }
                let mut lsum = 0.0f32;
                let mut o_ref = [0.0f32; 256];
                for t in 0..causal_end {
                    let p = (scores[t] - smax).exp();
                    lsum += p;
                    let hpos = kvh * max_ctx_sk + t;
                    for d in 0..256usize {
                        let vf = (v_q8_sk[hpos * 256 + d] as f32) * f16::from_bits(v_sc_sk[hpos * 8 + d / 32]).to_f32();
                        o_ref[d] += p * vf;
                    }
                }
                for d in 0..256usize {
                    let idx = (m_i * 24 + qh) * 256 + d;
                    let e_cpu = (out_sk_gpu[idx] - o_ref[d] / lsum).abs();
                    let e_1s = (out_sk_gpu[idx] - out_1s_gpu[idx]).abs();
                    if e_cpu > max_err_sk_cpu { max_err_sk_cpu = e_cpu; }
                    if e_1s > max_err_sk_vs_1s { max_err_sk_vs_1s = e_1s; }
                }
            }
        }
        println!("  full_attn_flash_prefill_q8_splitk(M=37, kv=113..150, splits=7) max_abs_err = {max_err_sk_cpu:.2e} (vs 1-split GPU: {max_err_sk_vs_1s:.2e})");
        assert!(max_err_sk_cpu < 5e-3 && max_err_sk_vs_1s < 1e-3, "full_attn_flash_prefill_q8_splitk failed: cpu={max_err_sk_cpu}, vs1s={max_err_sk_vs_1s}");

        // Verify Split-K WMMA decode attention (wmma_g1 M=2, wmma_g2 M=4/5, wmma_g3 M=6/7)
        // against exact CPU FP32 reference across full tiles, partial tails, causal boundary & empty splits!
        let mut q_dec_f = vec![0.0f32; 7 * 24 * 256];
        for i in 0..q_dec_f.len() {
            q_dec_f[i] = ((next_u32() % 2000) as f32 - 1000.0) * 0.002;
        }
        let q_dec_dev = hip.alloc(q_dec_f.len() * 4)?;
        hip.upload(&q_dec_dev, &q_dec_f)?;
        let po_dec_dev = hip.alloc_zeroed(7 * 24 * 128 * 256 * 4)?;
        let pml_dec_dev = hip.alloc_zeroed(7 * 24 * 128 * 2 * 4)?;
        let out_dec_dev = hip.alloc_zeroed(7 * 24 * 256 * 4)?;
        hip.sync()?;

        let kv_dec = 137usize;
        hip.upload(&kvp_dev, &[kv_dec as i32])?;
        for &(m_dec, ns_dec, wk_name, wthr) in &[
            (2usize, 5i32, "full_attn_gqa_splitk_wmma_g1", 128u32),
            (4usize, 7i32, "full_attn_gqa_splitk_wmma_g2", 256u32),
            (5usize, 7i32, "full_attn_gqa_splitk_wmma_g2", 256u32),
            (6usize, 7i32, "full_attn_gqa_splitk_wmma_g3", 384u32),
            (7usize, 7i32, "full_attn_gqa_splitk_wmma_g3", 384u32),
        ] {
            let mut qp = q_dec_dev.ptr();
            let mut kc = kq_sk_dev.ptr();
            let mut ks = ks_sk_dev.ptr();
            let mut vc = vq_sk_dev.ptr();
            let mut vs = vs_sk_dev.ptr();
            let mut po = po_dec_dev.ptr();
            let mut pml = pml_dec_dev.ptr();
            let mut kvpp = kvp_dev.ptr();
            let mut ns_i = ns_dec;
            let mut mc_i = max_ctx_sk as i32;
            let mut mi_i = m_dec as i32;
            let mut a1 = [
                arg_ptr(&mut qp), arg_ptr(&mut kc), arg_ptr(&mut ks),
                arg_ptr(&mut vc), arg_ptr(&mut vs), arg_ptr(&mut po), arg_ptr(&mut pml),
                arg_ptr(&mut kvpp), arg_ptr(&mut ns_i), arg_ptr(&mut mc_i), arg_ptr(&mut mi_i),
            ];
            hip.launch(hip.kernel(wk_name), (4, ns_dec as u32, 1), (wthr, 1, 1), 0, &mut a1)?;
            let mut op = out_dec_dev.ptr();
            let mut a2 = [arg_ptr(&mut po), arg_ptr(&mut pml), arg_ptr(&mut op), arg_ptr(&mut ns_i)];
            hip.launch(hip.kernel("full_attn_gqa_splitk_reduce"), (24, m_dec as u32, 1), (256, 1, 1), 0, &mut a2)?;

            let mut out_gpu_dec = vec![0.0f32; m_dec * 24 * 256];
            hip.download(&mut out_gpu_dec, &out_dec_dev)?;

            let mut max_err_dec = 0.0f32;
            for m_i in 0..m_dec {
                let causal_end = kv_dec + m_i + 1;
                for qh in 0..24usize {
                    let kvh = qh / 6;
                    let mut scores = vec![0.0f32; causal_end];
                    let mut smax = f32::NEG_INFINITY;
                    for t in 0..causal_end {
                        let hpos = kvh * max_ctx_sk + t;
                        let mut dot = 0.0f32;
                        for d in 0..256usize {
                            let kf = (k_q8_sk[hpos * 256 + d] as f32) * f16::from_bits(k_sc_sk[hpos * 8 + d / 32]).to_f32();
                            dot += (q_dec_f[(m_i * 24 + qh) * 256 + d] * 0.0625) * kf;
                        }
                        scores[t] = dot;
                        if dot > smax { smax = dot; }
                    }
                    let mut lsum = 0.0f32;
                    let mut o_ref = [0.0f32; 256];
                    for t in 0..causal_end {
                        let p = (scores[t] - smax).exp();
                        lsum += p;
                        let hpos = kvh * max_ctx_sk + t;
                        for d in 0..256usize {
                            let vf = (v_q8_sk[hpos * 256 + d] as f32) * f16::from_bits(v_sc_sk[hpos * 8 + d / 32]).to_f32();
                            o_ref[d] += p * vf;
                        }
                    }
                    for d in 0..256usize {
                        let e = (out_gpu_dec[(m_i * 24 + qh) * 256 + d] - o_ref[d] / lsum).abs();
                        if e > max_err_dec { max_err_dec = e; }
                    }
                }
            }
            println!("  {wk_name}(M={m_dec}, kv={kv_dec}, splits={ns_dec}) max_abs_err = {max_err_dec:.2e}");
            assert!(max_err_dec < 5e-3, "{wk_name}(M={m_dec}) failed: max_abs_err={max_err_dec}");
        }
    }

    // Test q4_0_gemm_wmma (M=72, K=128, N=144) against exact CPU Q4_0 reference
    {
        let k_q4 = 128usize;
        let n_q4 = 144usize;
        let m_q4 = 72usize;
        let nb_q4 = k_q4 / 32;
        let mut qs_u8 = vec![0u8; n_q4 * nb_q4 * 16];
        let mut sc_u16 = vec![0u16; n_q4 * nb_q4];
        let mut w_q4_f32 = vec![0.0f32; n_q4 * k_q4];
        for r in 0..n_q4 {
            for b in 0..nb_q4 {
                let d = f16::from_f32(0.02 + (next_u32() % 50) as f32 * 0.002);
                sc_u16[r * nb_q4 + b] = d.to_bits();
                let df = d.to_f32();
                for j in 0..16 {
                    let lo = (next_u32() % 16) as u8;
                    let hi = (next_u32() % 16) as u8;
                    qs_u8[(r * nb_q4 + b) * 16 + j] = lo | (hi << 4);
                    w_q4_f32[r * k_q4 + b * 32 + j] = (lo as i32 - 8) as f32 * df;
                    w_q4_f32[r * k_q4 + b * 32 + 16 + j] = (hi as i32 - 8) as f32 * df;
                }
            }
        }
        let mut x_q4 = vec![0.0f32; m_q4 * k_q4];
        for v in &mut x_q4 {
            *v = f16::from_f32(((next_u32() % 200) as f32 - 100.0) * 0.01).to_f32();
        }
        let qs_dev = hip.alloc(qs_u8.len())?;
        let sc_dev = hip.alloc(sc_u16.len() * 2)?;
        let x_dev = hip.alloc(x_q4.len() * 4)?;
        let o_dev = hip.alloc_zeroed(m_q4 * n_q4 * 4)?;
        hip.upload(&qs_dev, &qs_u8)?;
        hip.upload(&sc_dev, &sc_u16)?;
        hip.upload(&x_dev, &x_q4)?;
        let w_gpu = crate::repack::Q4GpuMatrix { qs: qs_dev, scales: sc_dev, k: k_q4, n: n_q4 };
        crate::model::launch_q4_matmul(hip, &w_gpu, x_dev.ptr(), ptr::null_mut(), o_dev.ptr(), m_q4)?;
        let mut o_gpu = vec![0.0f32; m_q4 * n_q4];
        hip.download(&mut o_gpu, &o_dev)?;
        let mut max_err = 0.0f32;
        for mi in 0..m_q4 {
            for ni in 0..n_q4 {
                let mut acc = 0.0f32;
                for ki in 0..k_q4 {
                    acc += x_q4[mi * k_q4 + ki] * w_q4_f32[ni * k_q4 + ki];
                }
                let e = (o_gpu[mi * n_q4 + ni] - acc).abs();
                if e > max_err { max_err = e; }
            }
        }
        println!("  q4_0_gemm_wmma(M=72, K=128, N=144) max_abs_err = {max_err:.2e}");
        assert!(max_err < 1e-4, "q4_0_gemm_wmma failed: max_abs_err={max_err}");
    }

    println!("[self-test] ALL gfx1101 KERNEL CHECKS PASSED!");
    Ok(())
}

fn run_profile(hip: &HipContext) -> Result<(), String> {
    println!("[profile] Microbenchmarking gfx1101 kernels on real Bonsai-27B shapes...");
    let shapes = [
        ("ffn_gate_up (5120->34816)", 5120usize, 34816usize, 64usize),
        ("ffn_down    (17408->5120)", 17408, 5120, 64),
        ("gdn_qkv_z   (5120->16384)", 5120, 16384, 48),
        ("attn_qkv    (5120->14336)", 5120, 14336, 16),
        ("out_proj    (6144->5120) ", 6144, 5120, 64),
        ("lm_head     (5120->248320)", 5120, 248320, 1),
    ];
    let mut gemv_ms_total = [0.0f64; 4]; // M=1, M=4, M=5, M=480
    // Warm up GPU P-state clocks (both MCLK and SCLK) so the first shape isn't measured on idle clocks
    {
        let w_warm = crate::repack::Pq2GpuMatrix {
            qs: hip.alloc_zeroed(34816 * (5120 / 16) * 4)?,
            scales: hip.alloc_zeroed(34816 * (5120 / 128) * 2)?,
            k: 5120,
            n: 34816,
            pack: WeightPack::Pq2_0,
        };
        let x_warm = hip.alloc_zeroed(480 * 5120 * 2)?;
        let out_warm = hip.alloc_zeroed(480 * 34816 * 4)?;
        for _ in 0..40 {
            launch_pq2_matmul(hip, &w_warm, x_warm.ptr(), ptr::null_mut(), out_warm.ptr(), 480)?;
        }
        hip.sync()?;
    }
    for (name, k, n, count) in shapes {
        let w_bytes = n * (k / 16) * 4 + n * (k / 128) * 2;
        let qs = hip.alloc_zeroed(n * (k / 16) * 4)?;
        let sc = hip.alloc_zeroed(n * (k / 128) * 2)?;
        let w = crate::repack::Pq2GpuMatrix { qs, scales: sc, k, n, pack: WeightPack::Pq2_0 };
        let x = hip.alloc_zeroed(480 * k * 2)?;
        let out = hip.alloc_zeroed(480 * n * 4)?;

        for (mi_idx, m) in [1usize, 4, 5, 480].into_iter().enumerate() {
            for _ in 0..5 {
                launch_pq2_matmul(hip, &w, x.ptr(), ptr::null_mut(), out.ptr(), m)?;
            }
            hip.sync()?;
            let iters = if m >= 128 { 10 } else { 60 };
            let t0 = Instant::now();
            for _ in 0..iters {
                launch_pq2_matmul(hip, &w, x.ptr(), ptr::null_mut(), out.ptr(), m)?;
            }
            hip.sync()?;
            let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
            let gbps = (w_bytes as f64) / (us * 1e3);
            let tflops = (2.0 * m as f64 * k as f64 * n as f64) / (us * 1e6);
            if mi_idx < 4 && (mi_idx < 3 || !name.starts_with("lm_head")) {
                gemv_ms_total[mi_idx] += (us * count as f64) / 1000.0;
            }
            println!(
                "  {name:28} M={m:3}: {us:7.1} us | {gbps:6.1} GB/s | {tflops:5.2} TFLOPS (x{count:2} = {:.2} ms)",
                (us * count as f64) / 1000.0
            );
            if n == 5120 && (m == 4 || m == 5) {
                let part = hip.alloc_zeroed(3 * m * n * 4)?;
                let mut qs_p = w.qs.ptr();
                let mut sc_p = w.scales.ptr();
                let mut x_p = x.ptr();
                let mut part_p = part.ptr();
                let mut res_p: *mut std::ffi::c_void = ptr::null_mut();
                let mut out_p = out.ptr();
                let mut ki = k as i32;
                let mut ni = n as i32;
                let mut mi = m as i32;
                let sk_name = if m == 4 { "pq2_0_gemv_sk3_m4" } else { "pq2_0_gemv_sk3_m5" };
                for _ in 0..5 {
                    let mut a1 = [arg_ptr(&mut qs_p), arg_ptr(&mut sc_p), arg_ptr(&mut x_p), arg_ptr(&mut part_p), arg_ptr(&mut ki), arg_ptr(&mut ni)];
                    hip.launch(hip.kernel(sk_name), ((n / 32) as u32, 3, 1), (128, 1, 1), 0, &mut a1)?;
                    let mut a2 = [arg_ptr(&mut part_p), arg_ptr(&mut res_p), arg_ptr(&mut out_p), arg_ptr(&mut ni), arg_ptr(&mut mi)];
                    hip.launch(hip.kernel("pq2_0_gemv_sk3_reduce"), (((n + 255) / 256) as u32, m as u32, 1), (256, 1, 1), 0, &mut a2)?;
                }
                hip.sync()?;
                let t1 = Instant::now();
                for _ in 0..iters {
                    let mut a1 = [arg_ptr(&mut qs_p), arg_ptr(&mut sc_p), arg_ptr(&mut x_p), arg_ptr(&mut part_p), arg_ptr(&mut ki), arg_ptr(&mut ni)];
                    hip.launch(hip.kernel(sk_name), ((n / 32) as u32, 3, 1), (128, 1, 1), 0, &mut a1)?;
                    let mut a2 = [arg_ptr(&mut part_p), arg_ptr(&mut res_p), arg_ptr(&mut out_p), arg_ptr(&mut ni), arg_ptr(&mut mi)];
                    hip.launch(hip.kernel("pq2_0_gemv_sk3_reduce"), (((n + 255) / 256) as u32, m as u32, 1), (256, 1, 1), 0, &mut a2)?;
                }
                hip.sync()?;
                let us_sk = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
                let gbps_sk = (w_bytes as f64) / (us_sk * 1e3);
                println!(
                    "  {name:28} M={m:3} [SK3]: {us_sk:7.1} us | {gbps_sk:6.1} GB/s (x{count:2} = {:.2} ms, delta = {:+.2} ms)",
                    (us_sk * count as f64) / 1000.0,
                    ((us_sk - us) * count as f64) / 1000.0
                );
            }
        }
    }

    // Profile PTQ1_0 (SMEM-SWAR M=1..7 + SK3 + WMMA) side-by-side against PQ2_0!
    println!("\n[profile] PTQ1_0 (448 B/tile, -17.65% BW) vs PQ2_0 (544 B/tile) Microbenchmark (M=1,4,5,6,7,480):");
    let mut ptq1_ms_total = [0.0f64; 6]; // M=1, M=4, M=5, M=6, M=7, M=480
    let mut ptq1_wmma_m67 = [0.0f64; 2]; // M=6, M=7 via ptq1_0_gemm_wmma_m16
    let ptq1_shapes: &[(&str, usize, usize, usize)] = &[
        ("ffn_gate_up (5120->34816)", 5120, 34816, 64),
        ("ffn_down    (17408->5120)", 17408, 5120, 64),
        ("gdn_qkv_z   (5120->16384)", 5120, 16384, 48),
        ("attn_qkv    (5120->14336)", 5120, 14336, 16),
        ("out_proj    (6144->5120)", 6144, 5120, 64),
        ("lm_head     (5120->248320)", 5120, 248320, 1),
    ];
    for &(name, k, n, count) in ptq1_shapes {
        let nb = k / 128;
        let q_bytes = (n / 16) * nb * 416;
        let s_bytes = n * nb * 2;
        let w_bytes = q_bytes + s_bytes;
        let qs = hip.alloc_zeroed(q_bytes)?;
        let sc = hip.alloc_zeroed(s_bytes)?;
        let w = crate::repack::Pq2GpuMatrix { qs, scales: sc, k, n, pack: WeightPack::Ptq1_0 };
        let x = hip.alloc_zeroed(480 * k * 2)?;
        let out = hip.alloc_zeroed(480 * n * 4)?;
        let part = hip.alloc_zeroed(3 * 7 * n * 4)?;
        for (mi_idx, m) in [1usize, 4, 5, 6, 7, 480].into_iter().enumerate() {
            for _ in 0..5 {
                launch_pq2_matmul(hip, &w, x.ptr(), ptr::null_mut(), out.ptr(), m)?;
            }
            hip.sync()?;
            let iters = if m >= 128 { 10 } else { 60 };
            let t0 = Instant::now();
            for _ in 0..iters {
                launch_pq2_matmul(hip, &w, x.ptr(), ptr::null_mut(), out.ptr(), m)?;
            }
            hip.sync()?;
            let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
            let gbps = (w_bytes as f64) / (us * 1e3);
            let tflops = (2.0 * m as f64 * k as f64 * n as f64) / (us * 1e6);
            if mi_idx < 5 || !name.starts_with("lm_head") {
                ptq1_ms_total[mi_idx] += (us * count as f64) / 1000.0;
            }
            println!(
                "  [PTQ1] {name:28} M={m:3}: {us:7.1} us | {gbps:6.1} GB/s | {tflops:5.2} TFLOPS (x{count:2} = {:.2} ms)",
                (us * count as f64) / 1000.0
            );
            let mut qs_p = w.qs.ptr(); let mut sc_p = w.scales.ptr(); let mut x_p = x.ptr();
            let mut res_p: *mut std::ffi::c_void = ptr::null_mut(); let mut out_p = out.ptr();
            let mut ki = k as i32; let mut ni = n as i32; let mut mi = m as i32;
            if m == 6 || m == 7 {
                let gx = ((n + 63) / 64) as u32;
                for _ in 0..5 {
                    let mut wa = [arg_ptr(&mut qs_p), arg_ptr(&mut sc_p), arg_ptr(&mut x_p), arg_ptr(&mut res_p), arg_ptr(&mut out_p), arg_ptr(&mut ki), arg_ptr(&mut ni), arg_ptr(&mut mi)];
                    hip.launch(hip.kernel("ptq1_0_gemm_wmma_m16"), (gx, 1, 1), (128, 1, 1), 0, &mut wa)?;
                }
                hip.sync()?;
                let tw = Instant::now();
                for _ in 0..iters {
                    let mut wa = [arg_ptr(&mut qs_p), arg_ptr(&mut sc_p), arg_ptr(&mut x_p), arg_ptr(&mut res_p), arg_ptr(&mut out_p), arg_ptr(&mut ki), arg_ptr(&mut ni), arg_ptr(&mut mi)];
                    hip.launch(hip.kernel("ptq1_0_gemm_wmma_m16"), (gx, 1, 1), (128, 1, 1), 0, &mut wa)?;
                }
                hip.sync()?;
                let us_w = tw.elapsed().as_secs_f64() * 1e6 / iters as f64;
                ptq1_wmma_m67[m - 6] += (us_w * count as f64) / 1000.0;
                println!("  [PTQ1 WMMA16] {name:21} M={m:3}: {us_w:7.1} us (delta vs GEMV = {:+.1} us)", us_w - us);
            }
            if n == 5120 && (4..=7).contains(&m) {
                let mut part_p = part.ptr();
                let sk_name = match m {
                    4 => "ptq1_0_gemv_sk3_m4",
                    5 => "ptq1_0_gemv_sk3_m5",
                    6 => "ptq1_0_gemv_sk3_m6",
                    7 => "ptq1_0_gemv_sk3_m7",
                    _ => unreachable!(),
                };
                for _ in 0..5 {
                    let mut a1 = [arg_ptr(&mut qs_p), arg_ptr(&mut sc_p), arg_ptr(&mut x_p), arg_ptr(&mut part_p), arg_ptr(&mut ki), arg_ptr(&mut ni)];
                    hip.launch(hip.kernel(sk_name), ((n / 32) as u32, 3, 1), (128, 1, 1), 0, &mut a1)?;
                    let mut a2 = [arg_ptr(&mut part_p), arg_ptr(&mut res_p), arg_ptr(&mut out_p), arg_ptr(&mut ni), arg_ptr(&mut mi)];
                    hip.launch(hip.kernel("pq2_0_gemv_sk3_reduce"), (((n + 255) / 256) as u32, m as u32, 1), (256, 1, 1), 0, &mut a2)?;
                }
                hip.sync()?;
                let ta = Instant::now();
                for _ in 0..iters {
                    let mut a1 = [arg_ptr(&mut qs_p), arg_ptr(&mut sc_p), arg_ptr(&mut x_p), arg_ptr(&mut part_p), arg_ptr(&mut ki), arg_ptr(&mut ni)];
                    hip.launch(hip.kernel(sk_name), ((n / 32) as u32, 3, 1), (128, 1, 1), 0, &mut a1)?;
                    let mut a2 = [arg_ptr(&mut part_p), arg_ptr(&mut res_p), arg_ptr(&mut out_p), arg_ptr(&mut ni), arg_ptr(&mut mi)];
                    hip.launch(hip.kernel("pq2_0_gemv_sk3_reduce"), (((n + 255) / 256) as u32, m as u32, 1), (256, 1, 1), 0, &mut a2)?;
                }
                hip.sync()?;
                let us_sk = ta.elapsed().as_secs_f64() * 1e6 / iters as f64;
                println!("  [PTQ1 SK3] {name:24} M={m:3}: {us_sk:7.1} us | {:6.1} GB/s (x{count:2} = {:.2} ms, delta = {:+.2} ms)", (w_bytes as f64) / (us_sk * 1e3), (us_sk * count as f64) / 1000.0, ((us_sk - us) * count as f64) / 1000.0);
            }
        }
    }
    println!(
        "  [64L SUMMARY] M=1:   PQ2={:.2}ms | PTQ1={:.2}ms",
        gemv_ms_total[0], ptq1_ms_total[0]
    );
    println!(
        "  [64L SUMMARY] M=4:   PQ2={:.2}ms | PTQ1={:.2}ms",
        gemv_ms_total[1], ptq1_ms_total[1]
    );
    println!(
        "  [64L SUMMARY] M=5:   PQ2={:.2}ms | PTQ1={:.2}ms",
        gemv_ms_total[2], ptq1_ms_total[2]
    );
    println!(
        "  [64L SUMMARY] M=6:   PTQ1_GEMV={:.2}ms | PTQ1_WMMA16={:.2}ms",
        ptq1_ms_total[3], ptq1_wmma_m67[0]
    );
    println!(
        "  [64L SUMMARY] M=7:   PTQ1_GEMV={:.2}ms | PTQ1_WMMA16={:.2}ms",
        ptq1_ms_total[4], ptq1_wmma_m67[1]
    );
    println!(
        "  [64L SUMMARY] M=480: PQ2={:.2}ms | PTQ1_WMMA={:.2}ms",
        gemv_ms_total[3], ptq1_ms_total[5]
    );

    // Profile full 64-layer non-GEMV verify & prefill breakdown for M = 1, 4, 5, 480
    println!("\n[profile] Full 64-layer Verify & Prefill Breakdown (M=1, M=4, M=5, M=480):");
    let qkv_buf = hip.alloc_zeroed(480 * 16384 * 4)?;
    let conv_w = hip.alloc_zeroed(10240 * 4 * 4)?;
    let conv_st = hip.alloc_zeroed(10240 * 3 * 4)?;
    let snap_conv = hip.alloc_zeroed(5 * 10240 * 3 * 4)?;
    let out_qkv = hip.alloc_zeroed(480 * 10240 * 4)?;
    let ab_w = hip.alloc_zeroed(96 * 5120 * 2)?;
    let x_norm = hip.alloc_zeroed(480 * 5120 * 4)?;
    let out_ab = hip.alloc_zeroed(480 * 96 * 4)?;
    let dt_bias = hip.alloc_zeroed(48 * 4)?;
    let ssm_a = hip.alloc_zeroed(48 * 4)?;
    let ssm_st = hip.alloc_zeroed(48 * 128 * 128 * 2)?;
    let ssm_sc = hip.alloc_zeroed(48 * 128 * 4)?;
    let snap_ssm = hip.alloc_zeroed(5 * 48 * 128 * 128 * 2)?;
    let snap_ssm_sc = hip.alloc_zeroed(5 * 48 * 128 * 4)?;
    let gdn_out = hip.alloc_zeroed(480 * 6144 * 4)?;
    let ssm_norm = hip.alloc_zeroed(128 * 4)?;
    let signs = hip.alloc_zeroed(17408 * 4)?;
    let rot_f16 = hip.alloc_zeroed(480 * 17408 * 2)?;
    let ffn_gu = hip.alloc_zeroed(480 * 34816 * 4)?;
    let rms_w = hip.alloc_zeroed(5120 * 4)?;

    for (idx, m) in [1usize, 4, 5, 480].into_iter().enumerate() {
        let mut mi = m as i32;
        let mut eps = 1e-6f32;
        let iters = if m > 5 { 15 } else { 60 };
        let time_k = |f: &mut dyn FnMut() -> Result<(), String>, n_it: usize| -> Result<f64, String> {
            for _ in 0..5 { f()?; }
            hip.sync()?;
            let t0 = Instant::now();
            for _ in 0..n_it { f()?; }
            hip.sync()?;
            Ok(t0.elapsed().as_secs_f64() * 1e6 / n_it as f64)
        };

        let us_conv_ab = time_k(&mut || {
            let mut p0 = qkv_buf.ptr(); let mut p1 = conv_w.ptr(); let mut p2 = conv_st.ptr();
            let mut p3 = if m > 1 && m <= 5 { snap_conv.ptr() } else { ptr::null_mut() };
            let mut p4 = out_qkv.ptr(); let mut p5 = ab_w.ptr(); let mut p6 = x_norm.ptr(); let mut p7 = out_ab.ptr();
            let mut args = [arg_ptr(&mut p0), arg_ptr(&mut p1), arg_ptr(&mut p2), arg_ptr(&mut p3), arg_ptr(&mut p4), arg_ptr(&mut p5), arg_ptr(&mut p6), arg_ptr(&mut p7), arg_ptr(&mut mi), arg_ptr(&mut eps)];
            let conv_k = if m > 5 { "gdn_conv1d_and_alpha_beta_prefill" } else { "gdn_conv1d_and_alpha_beta" };
            hip.launch(hip.kernel(conv_k), (176, 1, 1), (128, 1, 1), 0, &mut args)
        }, iters)?;

        let us_gdn = time_k(&mut || {
            let mut p0 = out_qkv.ptr(); let mut p1 = out_ab.ptr(); let mut p2 = dt_bias.ptr(); let mut p3 = ssm_a.ptr();
            let mut p4 = ssm_st.ptr();
            let mut p4s = ssm_sc.ptr();
            let mut p5 = if m > 1 && m <= 5 { snap_ssm.ptr() } else { ssm_st.ptr() };
            let mut p5s = if m > 1 && m <= 5 { snap_ssm_sc.ptr() } else { ssm_sc.ptr() };
            let mut p6 = gdn_out.ptr();
            if m > 5 {
                let mut args = [arg_ptr(&mut p0), arg_ptr(&mut p1), arg_ptr(&mut p2), arg_ptr(&mut p3), arg_ptr(&mut p4), arg_ptr(&mut p4s), arg_ptr(&mut p6), arg_ptr(&mut mi)];
                hip.launch(hip.kernel("gated_delta_net_prefill"), (48, 8, 1), (128, 1, 1), 0, &mut args)
            } else {
                let mut args = [arg_ptr(&mut p0), arg_ptr(&mut p1), arg_ptr(&mut p2), arg_ptr(&mut p3), arg_ptr(&mut p4), arg_ptr(&mut p4s), arg_ptr(&mut p5), arg_ptr(&mut p5s), arg_ptr(&mut p6), arg_ptr(&mut mi)];
                hip.launch(hip.kernel("gated_delta_net_step"), (48, 4, 1), (128, 1, 1), 0, &mut args)
            }
        }, iters)?;

        let us_gdn_norm = time_k(&mut || {
            let mut p0 = gdn_out.ptr(); let mut p1 = qkv_buf.ptr(); let mut p2 = ssm_norm.ptr(); let mut p3 = signs.ptr(); let mut p4 = rot_f16.ptr();
            let mut args = [arg_ptr(&mut p0), arg_ptr(&mut p1), arg_ptr(&mut p2), arg_ptr(&mut p3), arg_ptr(&mut p4), arg_ptr(&mut eps)];
            hip.launch(hip.kernel("gdn_norm_gate_perm_fwht_6144"), (6, m as u32, 1), (256, 1, 1), 0, &mut args)
        }, iters)?;

        let us_rms = time_k(&mut || {
            let mut p0 = x_norm.ptr(); let mut p1 = rms_w.ptr(); let mut p2 = signs.ptr(); let mut p3 = rot_f16.ptr(); let mut p4: *mut std::ffi::c_void = ptr::null_mut();
            let mut args = [arg_ptr(&mut p0), arg_ptr(&mut p1), arg_ptr(&mut p2), arg_ptr(&mut p3), arg_ptr(&mut p4), arg_ptr(&mut eps)];
            hip.launch(hip.kernel("rmsnorm_sign_fwht_5120"), (5, m as u32, 1), (256, 1, 1), 0, &mut args)
        }, iters)?;

        let us_swiglu = time_k(&mut || {
            let mut p0 = ffn_gu.ptr(); let mut p1 = signs.ptr(); let mut p2 = rot_f16.ptr(); let mut nff = 17408i32;
            let mut args = [arg_ptr(&mut p0), arg_ptr(&mut p1), arg_ptr(&mut p2), arg_ptr(&mut nff)];
            hip.launch(hip.kernel("swiglu_sign_fwht_f16"), (17, m as u32, 1), (256, 1, 1), 0, &mut args)
        }, iters)?;

        let ms_conv = us_conv_ab * 48.0 / 1000.0;
        let ms_gdn = us_gdn * 48.0 / 1000.0;
        let ms_gnorm = us_gdn_norm * 48.0 / 1000.0;
        let ms_rms = us_rms * 129.0 / 1000.0;
        let ms_swi = us_swiglu * 64.0 / 1000.0;
        let ms_sum = gemv_ms_total[idx] + ms_conv + ms_gdn + ms_gnorm + ms_rms + ms_swi;
        println!(
            "  M={m}: PQ2_GEMV={:.2}ms | GDN_conv+ab(x48)={:.2}ms ({:.1}us) | GDN_step(x48)={:.2}ms ({:.1}us) | GDN_norm(x48)={:.2}ms | RMS+FWHT(x129)={:.2}ms | SwiGLU(x64)={:.2}ms | SUBTOTAL={:.2}ms",
            gemv_ms_total[idx], ms_conv, us_conv_ab, ms_gdn, us_gdn, ms_gnorm, ms_rms, ms_swi, ms_sum
        );
    }

    // Profile TRUE 16-layer COLD Q8_0 Split-K Decode Attention (up to 3.42 GB GDDR6, zero L2 reuse!)
    println!("\n[profile] TRUE 16-Layer COLD Q8_0 Split-K Decode Attention (18K..96K, M=1, M=4..7):");
    let q_buf = hip.alloc_zeroed(7 * 24 * 256 * 4)?;
    let part_o = hip.alloc_zeroed(7 * 24 * 128 * 256 * 4)?;
    let part_ml = hip.alloc_zeroed(7 * 24 * 128 * 2 * 4)?;
    let attn_out = hip.alloc_zeroed(7 * 24 * 256 * 4)?;
    let kv_pos_dev = hip.alloc_zeroed(16)?;
    hip.sync()?;
    let kvp = [65535i32];
    hip.upload(&kv_pos_dev, &kvp)?;
    hip.sync()?;

    {
        let stride = 131089usize;
        let mut kqs = Vec::with_capacity(16);
        let mut kss = Vec::with_capacity(16);
        let mut vqs = Vec::with_capacity(16);
        let mut vss = Vec::with_capacity(16);
        for _ in 0..16 {
            kqs.push(hip.alloc_zeroed(stride * 4 * 256)?);
            kss.push(hip.alloc_zeroed(stride * 4 * 8 * 2)?);
            vqs.push(hip.alloc_zeroed(stride * 4 * 256)?);
            vss.push(hip.alloc_zeroed(stride * 4 * 8 * 2)?);
        }
        hip.sync()?;
        for &(ctx_sk, m_sk, ns_val, mode) in &[
            (18432usize, 4u32, 30i32, 1u8),
            (18432, 6, 30, 1),
            (18432, 6, 60, 1),
            (32768, 4, 30, 1),
            (32768, 5, 30, 1),
            (32768, 6, 30, 1),
            (32768, 6, 60, 1),
            (65536, 1, 60, 0),
            (65536, 4, 30, 1),
            (65536, 4, 60, 1),
            (65536, 6, 30, 1),
            (65536, 6, 60, 1),
            (98304, 4, 30, 1),
            (98304, 5, 30, 1),
            (98304, 6, 30, 1),
            (98304, 6, 60, 1),
            (98304, 7, 30, 1),
            (98304, 7, 60, 1),
        ] {
            let kvp = [(ctx_sk - 1) as i32];
            hip.upload(&kv_pos_dev, &kvp)?;
            hip.sync()?;
            let kv_bytes_16l = (ctx_sk as f64) * 16.0 * 4.0 * 2.0 * (256.0 + 16.0);
            let max_ctx_i32 = stride as i32;
            let mi = m_sk as i32;
            let q_p = q_buf.ptr();
            let po_p = part_o.ptr();
            let pml_p = part_ml.ptr();
            let kvp_p = kv_pos_dev.ptr();
            let out_p = attn_out.ptr();
            let run_once = |kqs: &[crate::hip::DeviceBuf], kss: &[crate::hip::DeviceBuf], vqs: &[crate::hip::DeviceBuf], vss: &[crate::hip::DeviceBuf]| -> Result<(), String> {
                let mut q_p = q_p; let mut po_p = po_p; let mut pml_p = pml_p; let mut kvp_p = kvp_p; let mut out_p = out_p;
                let mut ns = ns_val; let mut max_ctx_i32 = max_ctx_i32; let mut mi = mi;
                for l in 0..16 {
                    let mut kc_p = kqs[l].ptr(); let mut ks_p = kss[l].ptr();
                    let mut vc_p = vqs[l].ptr(); let mut vs_p = vss[l].ptr();
                    if mode == 0 {
                        let mut a1 = [arg_ptr(&mut q_p), arg_ptr(&mut kc_p), arg_ptr(&mut ks_p), arg_ptr(&mut vc_p), arg_ptr(&mut vs_p), arg_ptr(&mut po_p), arg_ptr(&mut pml_p), arg_ptr(&mut kvp_p), arg_ptr(&mut ns), arg_ptr(&mut max_ctx_i32)];
                        hip.launch(hip.kernel("full_attn_gqa_splitk"), (4, ns as u32, 1), (192, 1, 1), 0, &mut a1)?;
                    } else {
                        let (wk, wthr) = if m_sk <= 2 {
                            ("full_attn_gqa_splitk_wmma_g1", 128u32)
                        } else if m_sk <= 5 {
                            ("full_attn_gqa_splitk_wmma_g2", 256u32)
                        } else {
                            ("full_attn_gqa_splitk_wmma_g3", 384u32)
                        };
                        let mut a1 = [arg_ptr(&mut q_p), arg_ptr(&mut kc_p), arg_ptr(&mut ks_p), arg_ptr(&mut vc_p), arg_ptr(&mut vs_p), arg_ptr(&mut po_p), arg_ptr(&mut pml_p), arg_ptr(&mut kvp_p), arg_ptr(&mut ns), arg_ptr(&mut max_ctx_i32), arg_ptr(&mut mi)];
                        hip.launch(hip.kernel(wk), (4, ns as u32, 1), (wthr, 1, 1), 0, &mut a1)?;
                    }
                    let mut a2 = [arg_ptr(&mut po_p), arg_ptr(&mut pml_p), arg_ptr(&mut out_p), arg_ptr(&mut ns)];
                    hip.launch(hip.kernel("full_attn_gqa_splitk_reduce"), (24, m_sk, 1), (256, 1, 1), 0, &mut a2)?;
                }
                Ok(())
            };
            for _ in 0..2 { run_once(&kqs, &kss, &vqs, &vss)?; }
            hip.sync()?;
            let iters = 10;
            let t0 = Instant::now();
            for _ in 0..iters { run_once(&kqs, &kss, &vqs, &vss)?; }
            hip.sync()?;
            let ms_16l = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
            let eff_gbps = kv_bytes_16l / (ms_16l * 1e6);
            let tag = if mode == 0 { "SCALAR" } else { "WMMA  " };
            println!(
                "  ctx={ctx_sk:5} M={m_sk} {tag} splits={ns_val:2}: {:6.1} us/layer | x16 = {ms_16l:6.2} ms | COLD KV_BW = {eff_gbps:5.1} GB/s ({:.2} ms/q)",
                ms_16l * 1000.0 / 16.0, ms_16l / (m_sk as f64)
            );
        }
    }
    let max_ctx = 131089usize;
    let k_q8 = hip.alloc_zeroed(max_ctx * 4 * 256)?;
    let k_sc = hip.alloc_zeroed(max_ctx * 4 * 8 * 2)?;
    let v_q8 = hip.alloc_zeroed(max_ctx * 4 * 256)?;
    let v_sc = hip.alloc_zeroed(max_ctx * 4 * 8 * 2)?;

    // Profile Q8_0 WMMA FlashAttention-2 Prefill (16 Full-Attn Layers, RX 7800 XT 60-CU peak = 74.65 TFLOPS)
    println!("\n[profile] Q8_0 FlashAttention-2 Prefill (16 Full-Attn Layers, peak=74.65 TFLOPS):");
    let q_pre = hip.alloc_zeroed(960 * 24 * 256 * 2)?;
    let out_pre = hip.alloc_zeroed(960 * 24 * 256 * 4)?;
    let pre_part_o = hip.alloc_zeroed(480 * 34816 * 4)?; // exact size of state.ffn_gate_up
    let pre_part_ml = hip.alloc_zeroed(480 * 17408 * 4)?; // exact size of state.ffn_mid_f32
    hip.sync()?;
    for &m_chunk in &[480usize] {
        for &kv_start in &[16384usize, 32768, 65280, 98304] {
            let kvp = [kv_start as i32];
            hip.upload(&kv_pos_dev, &kvp)?;
            hip.sync()?;
            let mut q_p = q_pre.ptr();
            let mut kc_p = k_q8.ptr();
            let mut ks_p = k_sc.ptr();
            let mut vc_p = v_q8.ptr();
            let mut vs_p = v_sc.ptr();
            let mut out_p = out_pre.ptr();
            let mut kvp_p = kv_pos_dev.ptr();
            let mut mi = m_chunk as i32;
            let mut max_ctx_i32 = max_ctx as i32;
            let gx = ((m_chunk + 31) / 32) as u32;
            for _ in 0..2 {
                let mut a = [arg_ptr(&mut q_p), arg_ptr(&mut kc_p), arg_ptr(&mut ks_p), arg_ptr(&mut vc_p), arg_ptr(&mut vs_p), arg_ptr(&mut out_p), arg_ptr(&mut kvp_p), arg_ptr(&mut mi), arg_ptr(&mut max_ctx_i32)];
                hip.launch(hip.kernel("full_attn_flash_prefill_q8"), (gx, 4, 1), (384, 1, 1), 0, &mut a)?;
            }
            hip.sync()?;
            let iters = 10;
            let t0 = Instant::now();
            for _ in 0..iters {
                let mut a = [arg_ptr(&mut q_p), arg_ptr(&mut kc_p), arg_ptr(&mut ks_p), arg_ptr(&mut vc_p), arg_ptr(&mut vs_p), arg_ptr(&mut out_p), arg_ptr(&mut kvp_p), arg_ptr(&mut mi), arg_ptr(&mut max_ctx_i32)];
                hip.launch(hip.kernel("full_attn_flash_prefill_q8"), (gx, 4, 1), (384, 1, 1), 0, &mut a)?;
            }
            hip.sync()?;
            let ms_1l = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
            let ms_16l = ms_1l * 16.0;
            let flops_1l = 4.0 * 24.0 * (m_chunk as f64) * (kv_start as f64 + (m_chunk as f64) * 0.5) * 256.0;
            let tflops = flops_1l / (ms_1l * 1e9);
            println!(
                "  M={m_chunk:3} ({:3} blk) kv_start={kv_start:5}: {ms_1l:6.2} ms/layer | x16 = {ms_16l:6.1} ms/chunk ({:.2} ms/tok) | {tflops:5.2} TFLOPS ({:.1}% peak)",
                4 * gx,
                ms_16l / (m_chunk as f64),
                100.0 * tflops / 74.65
            );
        }
    }

    // Profile Small-M Incremental Agent Follow-Up Prefill (1-split vs Split-KV across 18.8K, 32K, 64K, 96K)
    println!("\n[profile] Small-M Incremental FA2 Prefill (16 Full-Attn Layers: 1-split vs Split-KV):");
    for &m_inc in &[30usize, 64, 128, 240] {
        let gx = ((m_inc + 31) / 32) as u32;
        for &kv_start in &[18800usize, 32768, 65280, 96000] {
            let n_sp = crate::model::prefill_splitk_splits(m_inc, kv_start, 480);
            let kvp = [kv_start as i32];
            hip.upload(&kv_pos_dev, &kvp)?;
            hip.sync()?;
            let mut q_p = q_pre.ptr();
            let mut kc_p = k_q8.ptr();
            let mut ks_p = k_sc.ptr();
            let mut vc_p = v_q8.ptr();
            let mut vs_p = v_sc.ptr();
            let mut po_p = pre_part_o.ptr();
            let mut pml_p = pre_part_ml.ptr();
            let mut out_p = out_pre.ptr();
            let mut kvp_p = kv_pos_dev.ptr();
            let mut mi = m_inc as i32;
            let mut max_ctx_i32 = max_ctx as i32;
            let mut ns = n_sp as i32;

            // Baseline 1-split
            for _ in 0..2 {
                let mut a = [arg_ptr(&mut q_p), arg_ptr(&mut kc_p), arg_ptr(&mut ks_p), arg_ptr(&mut vc_p), arg_ptr(&mut vs_p), arg_ptr(&mut out_p), arg_ptr(&mut kvp_p), arg_ptr(&mut mi), arg_ptr(&mut max_ctx_i32)];
                hip.launch(hip.kernel("full_attn_flash_prefill_q8"), (gx, 4, 1), (384, 1, 1), 0, &mut a)?;
            }
            hip.sync()?;
            let iters = 8;
            let t0 = Instant::now();
            for _ in 0..iters {
                let mut a = [arg_ptr(&mut q_p), arg_ptr(&mut kc_p), arg_ptr(&mut ks_p), arg_ptr(&mut vc_p), arg_ptr(&mut vs_p), arg_ptr(&mut out_p), arg_ptr(&mut kvp_p), arg_ptr(&mut mi), arg_ptr(&mut max_ctx_i32)];
                hip.launch(hip.kernel("full_attn_flash_prefill_q8"), (gx, 4, 1), (384, 1, 1), 0, &mut a)?;
            }
            hip.sync()?;
            let ms_1s_16l = t0.elapsed().as_secs_f64() * 1e3 * 16.0 / iters as f64;

            // Split-KV
            for _ in 0..2 {
                let mut a1 = [arg_ptr(&mut q_p), arg_ptr(&mut kc_p), arg_ptr(&mut ks_p), arg_ptr(&mut vc_p), arg_ptr(&mut vs_p), arg_ptr(&mut po_p), arg_ptr(&mut pml_p), arg_ptr(&mut kvp_p), arg_ptr(&mut mi), arg_ptr(&mut max_ctx_i32), arg_ptr(&mut ns)];
                hip.launch(hip.kernel("full_attn_flash_prefill_q8_splitk"), (gx, 4, n_sp as u32), (384, 1, 1), 0, &mut a1)?;
                let mut a2 = [arg_ptr(&mut po_p), arg_ptr(&mut pml_p), arg_ptr(&mut out_p), arg_ptr(&mut mi), arg_ptr(&mut ns)];
                hip.launch(hip.kernel("full_attn_flash_prefill_splitk_reduce"), (24, m_inc as u32, 1), (256, 1, 1), 0, &mut a2)?;
            }
            hip.sync()?;
            let t1 = Instant::now();
            for _ in 0..iters {
                let mut a1 = [arg_ptr(&mut q_p), arg_ptr(&mut kc_p), arg_ptr(&mut ks_p), arg_ptr(&mut vc_p), arg_ptr(&mut vs_p), arg_ptr(&mut po_p), arg_ptr(&mut pml_p), arg_ptr(&mut kvp_p), arg_ptr(&mut mi), arg_ptr(&mut max_ctx_i32), arg_ptr(&mut ns)];
                hip.launch(hip.kernel("full_attn_flash_prefill_q8_splitk"), (gx, 4, n_sp as u32), (384, 1, 1), 0, &mut a1)?;
                let mut a2 = [arg_ptr(&mut po_p), arg_ptr(&mut pml_p), arg_ptr(&mut out_p), arg_ptr(&mut mi), arg_ptr(&mut ns)];
                hip.launch(hip.kernel("full_attn_flash_prefill_splitk_reduce"), (24, m_inc as u32, 1), (256, 1, 1), 0, &mut a2)?;
            }
            hip.sync()?;
            let ms_sk_16l = t1.elapsed().as_secs_f64() * 1e3 * 16.0 / iters as f64;
            println!(
                "  M={m_inc:3} kv={kv_start:5} (splits={n_sp:2}, {:3} blk): 1-split={ms_1s_16l:6.1} ms -> Split-KV={ms_sk_16l:6.1} ms ({:.2}x faster)",
                4 * gx * (n_sp as u32),
                ms_1s_16l / ms_sk_16l
            );
        }
    }

    // Profile FP32 GDN prefill (48L) + MTP blk.64 Q4_0 catch-up (eh_proj + kv_proj) at M=480
    println!("\n[profile] FP32 GDN Prefill (48L) & MTP Q4_0 Prompt Catch-Up (M=480):");
    {
        let ssm_f32 = hip.alloc_zeroed(48 * 128 * 128 * 4)?;
        let mut mi = 480i32;
        for _ in 0..3 {
            let mut p0 = out_qkv.ptr(); let mut p1 = out_ab.ptr(); let mut p2 = dt_bias.ptr(); let mut p3 = ssm_a.ptr();
            let mut p4 = ssm_f32.ptr(); let mut p6 = gdn_out.ptr();
            let mut args = [arg_ptr(&mut p0), arg_ptr(&mut p1), arg_ptr(&mut p2), arg_ptr(&mut p3), arg_ptr(&mut p4), arg_ptr(&mut p6), arg_ptr(&mut mi)];
            hip.launch(hip.kernel("gated_delta_net_prefill_f32"), (48, 8, 1), (128, 1, 1), 0, &mut args)?;
        }
        hip.sync()?;
        let t0 = Instant::now();
        for _ in 0..15 {
            let mut p0 = out_qkv.ptr(); let mut p1 = out_ab.ptr(); let mut p2 = dt_bias.ptr(); let mut p3 = ssm_a.ptr();
            let mut p4 = ssm_f32.ptr(); let mut p6 = gdn_out.ptr();
            let mut args = [arg_ptr(&mut p0), arg_ptr(&mut p1), arg_ptr(&mut p2), arg_ptr(&mut p3), arg_ptr(&mut p4), arg_ptr(&mut p6), arg_ptr(&mut mi)];
            hip.launch(hip.kernel("gated_delta_net_prefill_f32"), (48, 8, 1), (128, 1, 1), 0, &mut args)?;
        }
        hip.sync()?;
        let us_gdn_f32 = t0.elapsed().as_secs_f64() * 1e6 / 15.0;
        println!("  gated_delta_net_prefill_f32 (M=480): {us_gdn_f32:7.1} us/layer | x48 = {:.2} ms/chunk", us_gdn_f32 * 48.0 / 1000.0);

        for (label, k, n) in [("MTP eh_proj (10240->5120)", 10240usize, 5120usize), ("MTP kv_proj (5120->2048) ", 5120, 2048)] {
            let q4_qs = hip.alloc_zeroed(n * (k / 32) * 16)?;
            let q4_sc = hip.alloc_zeroed(n * (k / 32) * 2)?;
            let q4_x = hip.alloc_zeroed(480 * k * 4)?;
            let q4_o = hip.alloc_zeroed(480 * n * 4)?;
            let w_q4 = crate::repack::Q4GpuMatrix { qs: q4_qs, scales: q4_sc, k, n };
            for _ in 0..3 {
                crate::model::launch_q4_matmul(hip, &w_q4, q4_x.ptr(), ptr::null_mut(), q4_o.ptr(), 480)?;
            }
            hip.sync()?;
            let t1 = Instant::now();
            for _ in 0..10 {
                crate::model::launch_q4_matmul(hip, &w_q4, q4_x.ptr(), ptr::null_mut(), q4_o.ptr(), 480)?;
            }
            hip.sync()?;
            let ms_q4 = t1.elapsed().as_secs_f64() * 1e3 / 10.0;
            println!("  {label} M=480: {ms_q4:6.2} ms/chunk");
        }
    }
    Ok(())
}

fn main() -> Result<(), String> {
    let args = parse_args();

    let t0 = Instant::now();
    let mut hip = HipContext::new(0, KERNEL_HSACO)?;
    register_all_kernels(&mut hip)?;
    let (free_b, total_b) = hip.mem_info()?;
    eprintln!(
        "[gfx1101] Initialized ROCm HIP ({:.2} GB free / {:.2} GB total VRAM)",
        free_b as f64 / 1e9,
        total_b as f64 / 1e9
    );

    if args.self_test {
        run_self_test(&hip)?;
        return server::self_test_ram_prefix_cache(&hip, &args.model_path, args.weight_pack);
    }
    if args.profile {
        run_profile(&hip)?;
        return Ok(());
    }

    // 1. Load LLM GGUF
    eprintln!("[load] Opening {}...", args.model_path);
    let gguf = GgufFile::open(&args.model_path)?;
    let tok = Tokenizer::from_gguf(&gguf)?;
    let use_mtp = args.mtp_draft > 0;
    let model = BonsaiModel::load(&hip, &gguf, use_mtp, args.weight_pack)?;
    let load_sec = t0.elapsed().as_secs_f64();
    let (free_after, _) = hip.mem_info()?;
    eprintln!(
        "[load] Repacked & uploaded 27B {}{} in {:.2}s (VRAM used: {:.2} GB, free: {:.2} GB)",
        args.weight_pack.as_str().to_uppercase(),
        if model.mtp.is_some() { " + MTP(blk.64)" } else { "" },
        load_sec,
        (free_b.saturating_sub(free_after)) as f64 / 1e9,
        free_after as f64 / 1e9
    );

    // 1b. OpenAI-compatible HTTP Server mode (--serve)
    if let Some(bind_addr) = args.serve_addr {
        let vision = if args.no_vision {
            None
        } else if let Some(ref mm_path) = args.mmproj_path {
            let tv_load = Instant::now();
            let vit = VisionEncoder::load(&hip, mm_path)?;
            eprintln!(
                "[vision] Loaded {} in {:.1} ms",
                mm_path,
                tv_load.elapsed().as_secs_f64() * 1000.0
            );
            Some(vit)
        } else {
            const DEFAULT_MMPROJ: &str = "Ternary-Bonsai-2.5-27B-mmproj-BF16.gguf";
            let beside_model = std::path::Path::new(&args.model_path)
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .map(|p| p.join(DEFAULT_MMPROJ));
            let found_path = beside_model
                .filter(|p| p.is_file())
                .or_else(|| {
                    let cwd_p = std::path::PathBuf::from(DEFAULT_MMPROJ);
                    if cwd_p.is_file() { Some(cwd_p) } else { None }
                });
            if let Some(mm_path) = found_path {
                let mm_str = mm_path.to_string_lossy().into_owned();
                let tv_load = Instant::now();
                let vit = VisionEncoder::load(&hip, &mm_str)?;
                eprintln!(
                    "[vision] Auto-loaded {} in {:.1} ms (pass --no-vision to disable)",
                    mm_str,
                    tv_load.elapsed().as_secs_f64() * 1000.0
                );
                Some(vit)
            } else {
                eprintln!(
                    "[vision] {DEFAULT_MMPROJ} not found next to model or in cwd; starting with vision=false (pass --mmproj <path> or --no-vision)"
                );
                None
            }
        };
        let ctx_len = if args.ctx_len_set {
            args.ctx_len
        } else {
            // Auto-size server context (up to 131072, 8192-aligned) accounting for:
            //   1. Exact GDN state + snap_slots=7 rollback buffers + verify scratch
            //   2. Actual BonsaiState scratch + HIP allocator overhead (~720 MB)
            //   3. Lazy ctx=2048 side slot allocated on first background/title request (~560 MB)
            //   4. Windows WDDM desktop/browser/UI VRAM (~1.5 GiB, NOT subtracted by hipMemGetInfo)
            //      plus >= 2.2 GiB real free VRAM headroom in Task Manager even after side slot!
            let enable_mtp_alloc = model.mtp.is_some() && args.mtp_draft > 0;
            let enable_snaps = enable_mtp_alloc || args.lookup_draft > 0;
            let kv_layers: u64 = if enable_mtp_alloc { 17 } else { 16 };
            let bytes_per_tok: u64 = kv_layers * 2 * 4 * (256 + 16); // Q8_0 K+V + FP16 scales
            let gdn_elem: u64 = if args.fp32_ssm { 4 } else { 2 };
            let gdn_ssm_copies: u64 = if enable_snaps { 3 } else { 2 }; // live + alt + prompt ckpt
            let gdn_conv_copies: u64 = if enable_snaps { (MAX_MTP_DRAFT + 3) as u64 } else { 2 }; // live + 7 snaps + prompt ckpt
            let verify_buf_bytes: u64 = if enable_snaps { 22_000_000 } else { 0 };
            let gdn_bytes: u64 = gdn_ssm_copies * (48 * 48 * 128 * 128 * gdn_elem)
                + gdn_conv_copies * (48 * 10240 * 3 * 4)
                + verify_buf_bytes;
            let scratch_bytes: u64 = 720_000_000;
            let side_slot_reserve: u64 = if args.fp32_ssm { 560_000_000 } else { 460_000_000 };
            let wddm_and_free_headroom: u64 = 3_950_000_000; // ~1.5 GiB WDDM/apps + >=2.2 GiB real free
            let non_kv_total =
                gdn_bytes + scratch_bytes + side_slot_reserve + wddm_and_free_headroom;
            let auto_ctx = hip
                .mem_info()
                .map(|(free, _)| {
                    let avail = (free as u64).saturating_sub(non_kv_total);
                    let raw_toks = (avail / bytes_per_tok) as usize;
                    let aligned = (raw_toks / 8192) * 8192;
                    aligned.clamp(8192, 131072)
                })
                .unwrap_or(65536);
            eprintln!(
                "[state] Auto-selected default ctx={} (reserving scratch + side slot + WDDM + >=2.2 GiB real free VRAM; pass -c <N> to override)",
                auto_ctx
            );
            auto_ctx
        };
        let srv_cfg = server::ServerConfig {
            bind_addr,
            ctx_len,
            default_max_tokens: if args.max_tokens_set { args.max_tokens } else { 2048 },
            default_temp: args.temperature,
            default_top_k: args.top_k,
            default_top_p: args.top_p,
            default_min_p: args.min_p,
            default_presence_penalty: args.presence_penalty,
            default_seed: args.seed,
            mtp_draft: args.mtp_draft,
            max_verify_m: args.max_verify_m,
            lookup_draft: args.lookup_draft,
            use_graph: args.use_graph,
            fp32_ssm: args.fp32_ssm,
            default_thinking: args.enable_thinking,
            max_pixels: args.max_pixels,
            ram_prefix_cache_mb: args.ram_prefix_cache_mb,
        };
        return server::run_server(hip, model, tok, vision, srv_cfg);
    }

    // 2. Optional Vision Encoder (mmproj-BF16)
    let encoded_img = if let Some(ref img_path) = args.image_path {
        let mm_path = args.mmproj_path.as_ref().expect("--mmproj required with --image");
        let tv_load = Instant::now();
        let vit = VisionEncoder::load(&hip, mm_path)?;
        let load_ms = tv_load.elapsed().as_secs_f64() * 1000.0;
        let tv_enc = Instant::now();
        let enc = vit.encode_image(&hip, img_path, args.max_pixels)?;
        let enc_ms = tv_enc.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "[vision] {} -> {} visual tokens ({}x{} grid) | load {:.1} ms, encode {:.1} ms",
            img_path, enc.n_vis_tokens, enc.grid_w, enc.grid_h, load_ms, enc_ms
        );
        Some(enc)
    } else {
        None
    };

    // 3. Format & tokenize prompt
    let prompt_text = if args.raw_prompt {
        args.prompt.clone()
    } else {
        tok.format_chat_prompt(
            args.system.as_deref(),
            &args.prompt,
            encoded_img.is_some(),
            args.enable_thinking,
        )
    };
    let prompt_tokens = tok.encode(&prompt_text, true);

    let mut prefill_positions: Vec<[i32; 3]> = Vec::new();
    let mut prefill_tokens: Vec<Option<u32>> = Vec::new();
    let mut prefill_vis_idx: Vec<usize> = Vec::new();
    let mut cur_mrope_pos: i32 = 0;
    let mut img_injected = false;

    for &tid in &prompt_tokens {
        if tid == tok.image_pad_id && encoded_img.is_some() && !img_injected {
            let img = encoded_img.as_ref().unwrap();
            let mut vidx = 0usize;
            for ty in 0..img.grid_h {
                for tx in 0..img.grid_w {
                    prefill_tokens.push(None);
                    prefill_vis_idx.push(vidx);
                    prefill_positions.push([
                        cur_mrope_pos,
                        cur_mrope_pos + ty as i32,
                        cur_mrope_pos + tx as i32,
                    ]);
                    vidx += 1;
                }
            }
            cur_mrope_pos += img.grid_h.max(img.grid_w) as i32;
            img_injected = true;
        } else {
            prefill_tokens.push(Some(tid));
            prefill_vis_idx.push(0);
            prefill_positions.push([cur_mrope_pos, cur_mrope_pos, cur_mrope_pos]);
            cur_mrope_pos += 1;
        }
    }

    let n_prefill = prefill_tokens.len();
    let max_batch = 480usize.min(n_prefill.max(MAX_MTP_DRAFT + 1));
    let active_mtp = if model.mtp.is_some() && args.mtp_draft > 0 {
        args.mtp_draft
    } else {
        0
    };
    let active_lookup = if active_mtp == 0 && args.lookup_draft > 0 {
        args.lookup_draft
    } else {
        0
    };
    let greedy = args.temperature <= 1e-6;
    let mut state = BonsaiState::new(
        &hip,
        args.ctx_len,
        max_batch,
        active_mtp > 0,
        active_lookup > 0,
        args.fp32_ssm,
        false,
    )?;
    if let Ok((free, total)) = hip.mem_info() {
        let kv_layers = if active_mtp > 0 { 17usize } else { 16usize };
        let kv_gb = (kv_layers * 2 * state.kv_stride * 4 * (256 + 16)) as f64 / 1e9;
        let gdn_tag = if args.fp32_ssm { "fp32" } else { "fp16-scaled(S=c*U)" };
        eprintln!(
            "[state] Allocated Q8_0 KV ({:.2} GB, {}L x ctx={}) + GDN={} + scratch (total VRAM used: {:.2} GB, free: {:.2} GB)",
            kv_gb,
            kv_layers,
            args.ctx_len,
            gdn_tag,
            (total - free) as f64 / 1e9,
            free as f64 / 1e9
        );
    }
    let mut sampler = Sampler::new(SamplerConfig {
        temperature: args.temperature,
        top_k: args.top_k,
        top_p: args.top_p,
        min_p: args.min_p,
        presence_penalty: args.presence_penalty,
        seed: args.seed,
    });
    state.reset_presence_bitmap(&hip)?;
    if !greedy && sampler.supports_gpu_topk() {
        let sp0 = SamplingParamsDev::from_config(&sampler.cfg, 0);
        state.upload_sampling_params(&hip, &sp0)?;
    }

    // Helper: populate a [count, 5120] GPU embedding buffer from prefill slice [range_start .. range_end)
    let fill_prefill_embd = |dst_ptr: *mut std::ffi::c_void,
                             tokens_dev: &crate::hip::DeviceBuf,
                             range_start: usize,
                             range_end: usize|
     -> Result<(), String> {
        let count = range_end - range_start;
        let has_vis = prefill_tokens[range_start..range_end].iter().any(|t| t.is_none());
        if !has_vis {
            let toks_i32: Vec<i32> = prefill_tokens[range_start..range_end]
                .iter()
                .map(|t| t.unwrap() as i32)
                .collect();
            hip.upload_async(tokens_dev, &toks_i32)?;
            launch_embed_tokens(&hip, &model, tokens_dev.ptr(), dst_ptr, count)?;
        } else {
            let img = encoded_img.as_ref().unwrap();
            let mut idx = 0usize;
            while idx < count {
                if prefill_tokens[range_start + idx].is_some() {
                    let run_start = idx;
                    let mut run_toks = Vec::new();
                    while idx < count {
                        if let Some(t) = prefill_tokens[range_start + idx] {
                            run_toks.push(t as i32);
                            idx += 1;
                        } else {
                            break;
                        }
                    }
                    hip.upload_async(tokens_dev, &run_toks)?;
                    launch_embed_tokens(
                        &hip,
                        &model,
                        tokens_dev.ptr(),
                        unsafe { (dst_ptr as *mut u8).add(run_start * N_EMBD * 4) as *mut _ },
                        run_toks.len(),
                    )?;
                } else {
                    let run_start = idx;
                    let vis_start = prefill_vis_idx[range_start + idx];
                    while idx < count && prefill_tokens[range_start + idx].is_none() {
                        idx += 1;
                    }
                    let n_vis = idx - run_start;
                    hip.copy_d2d(
                        unsafe { (dst_ptr as *mut u8).add(run_start * N_EMBD * 4) as *mut _ },
                        img.embd_gpu.ptr_at(vis_start * N_EMBD * 4),
                        n_vis * N_EMBD * 4,
                    )?;
                }
            }
        }
        Ok(())
    };

    // 4. Prefill (chunked up to max_batch) + MTP KV-only prompt catch-up!
    let tp = Instant::now();
    let mut start = 0usize;
    let mut last_chunk_len = 0usize;
    while start < n_prefill {
        let end = (start + max_batch).min(n_prefill);
        let chunk_m = end - start;
        let is_last_chunk = end == n_prefill;
        last_chunk_len = chunk_m;

        let pos_flat: Vec<i32> = prefill_positions[start..end]
            .iter()
            .flat_map(|p| p.iter().copied())
            .collect();
        hip.upload_async(&state.pos_3d_dev, &pos_flat)?;
        fill_prefill_embd(state.x.ptr(), &state.tokens_dev, start, end)?;

        let logits_cnt = if is_last_chunk { 1 } else { 0 };
        forward_trunk_from_x(&hip, &model, &mut state, chunk_m, logits_cnt, false)?;

        // MTP KV-only prompt catch-up:
        // Qwen3.5 MTP pairs (h_p, x_{p+1}) at MTP RoPE position p+1 (= prefill_positions[i+1])!
        if active_mtp > 0 {
            let catchup_end = if is_last_chunk { end - 1 } else { end };
            if catchup_end > start {
                // Embed tokens [start+1 .. catchup_end+1) into state.mtp_e
                fill_prefill_embd(state.mtp_e.ptr(), &state.tokens_dev, start + 1, catchup_end + 1)?;
                let h_ptr = state.h_nextn.ptr();
                forward_mtp_step(
                    &hip,
                    &model,
                    &mut state,
                    None, // already placed in state.mtp_e!
                    h_ptr,
                    &prefill_positions[start + 1..catchup_end + 1],
                    false, // KV-only catch-up!
                    false,
                )?;
            }
        }

        start = end;
    }

    // Sample first generated token
    let use_gpu_topk = sampler.supports_gpu_topk();
    let mut next_tok = if greedy {
        argmax_logits_gpu(&hip, &mut state, 1)?[0]
    } else if use_gpu_topk {
        topk32_logits_gpu(&hip, &mut state, 1)?;
        let (vals, ids) = state.topk_row(0);
        sampler.sample_from_topk(vals, ids)
    } else {
        hip.download(&mut state.host_logits, &state.logits)?;
        sampler.sample(&state.host_logits)
    };
    sampler.mark_present(next_tok);
    if !greedy && args.presence_penalty != 0.0 {
        state.commit_presence_tokens(&hip, &[next_tok])?;
    }
    let prefill_ms = tp.elapsed().as_secs_f64() * 1000.0;
    eprintln!(
        "[prefill] {} tokens in {:.1} ms ({:.1} tok/s)",
        n_prefill,
        prefill_ms,
        n_prefill as f64 / (prefill_ms / 1000.0)
    );

    // Save the last prefill hidden state h_nextn[last_chunk_len-1] as MTP anchor[0]!
    if active_mtp > 0 {
        hip.copy_d2d(
            state.mtp_h_saved.ptr(),
            state.h_nextn.ptr_at((last_chunk_len - 1) * N_EMBD * 4),
            N_EMBD * 4,
        )?;
    }

    let stdout = io::stdout();
    let mut out_lock = stdout.lock();
    let mut generated_tokens: usize = 0;
    let mut emit_token = |tid: u32, gen_cnt: &mut usize| -> bool {
        if tok.is_stop_token(tid) {
            return false;
        }
        let bytes = tok.decode_token_bytes(tid);
        let _ = out_lock.write_all(&bytes);
        let _ = out_lock.flush();
        *gen_cnt += 1;
        true
    };

    if !emit_token(next_tok, &mut generated_tokens) {
        println!();
        return Ok(());
    }

    // 5. Autoregressive Decode Loop (HIP-Graph Single-Token OR MTP Speculative Decoding!)
    let td = Instant::now();
    let mut mtp_drafted: usize = 0;
    let mut mtp_accepted: usize = 0;
    let mut mtp_verify_calls: usize = 0;
    let mut mtp_lookup_rounds: usize = 0;

    // Pending MTP catch-up tokens + anchor:
    // Qwen3.5 MTP pairs (h_p, x_{p+1}) at MTP RoPE position p+1!
    // Initially: pending_mtp_toks = [next_tok], pending_mtp_pos = [cur_mrope_pos], mtp_h_saved[0] = h_{L-1}
    let mut pending_mtp_toks: Vec<u32> = vec![next_tok];
    let mut pending_mtp_pos: Vec<[i32; 3]> = vec![[cur_mrope_pos, cur_mrope_pos, cur_mrope_pos]];
    let mut lookup_hist: Vec<u32> = if active_lookup > 0 || active_mtp > 0 {
        prompt_tokens.clone()
    } else {
        Vec::new()
    };
    let mut lookup_cooldown: usize = 0;

    while generated_tokens < args.max_tokens
        && state.kv_pos
            + (if active_mtp > 0 { MAX_MTP_DRAFT } else { active_lookup })
            + 1
            < args.ctx_len
    {
        if active_mtp == 0 && active_lookup == 0 {
            let pos = [cur_mrope_pos, cur_mrope_pos, cur_mrope_pos];
            let maybe_id = decode_step_m1(
                &hip,
                &model,
                &mut state,
                next_tok,
                pos,
                greedy,
                use_gpu_topk,
                args.use_graph,
            )?;
            cur_mrope_pos += 1;

            next_tok = if let Some(id) = maybe_id {
                id
            } else if use_gpu_topk {
                let (vals, ids) = state.topk_row(0);
                sampler.sample_from_topk(vals, ids)
            } else {
                hip.download(&mut state.host_logits, &state.logits)?;
                sampler.sample(&state.host_logits)
            };

            if !emit_token(next_tok, &mut generated_tokens) {
                break;
            }
        } else if active_lookup > 0 {
            let drafts = draft_prompt_lookup(&lookup_hist, next_tok, active_lookup, |t| {
                tok.is_stop_token(t)
            });
            if drafts.is_empty() {
                let pos = [cur_mrope_pos, cur_mrope_pos, cur_mrope_pos];
                let maybe_id = decode_step_m1(
                    &hip,
                    &model,
                    &mut state,
                    next_tok,
                    pos,
                    greedy,
                    use_gpu_topk,
                    args.use_graph,
                )?;
                lookup_hist.push(next_tok);
                cur_mrope_pos += 1;
                next_tok = if let Some(id) = maybe_id {
                    id
                } else if use_gpu_topk {
                    let (vals, ids) = state.topk_row(0);
                    sampler.sample_from_topk(vals, ids)
                } else {
                    hip.download(&mut state.host_logits, &state.logits)?;
                    sampler.sample(&state.host_logits)
                };
                if !emit_token(next_tok, &mut generated_tokens) {
                    break;
                }
            } else {
                let k_draft = drafts.len();
                let m_verify = 1 + k_draft;
                mtp_drafted += k_draft;
                mtp_verify_calls += 1;

                let mut verify_toks = Vec::with_capacity(m_verify);
                let mut verify_pos = Vec::with_capacity(m_verify);
                verify_toks.push(next_tok);
                verify_pos.push([cur_mrope_pos, cur_mrope_pos, cur_mrope_pos]);
                for (j, &dt) in drafts.iter().enumerate() {
                    verify_toks.push(dt);
                    let p = cur_mrope_pos + 1 + j as i32;
                    verify_pos.push([p, p, p]);
                }

                let kv_before = state.kv_pos;
                let target_ids = verify_batch_mtp(
                    &hip,
                    &model,
                    &mut state,
                    &verify_toks,
                    &verify_pos,
                    greedy,
                    use_gpu_topk,
                    args.use_graph,
                )?;

                let mut n_acc = 0usize;
                let bonus_tok = if greedy {
                    for j in 0..k_draft {
                        if target_ids[j] == drafts[j] {
                            n_acc += 1;
                        } else {
                            break;
                        }
                    }
                    target_ids[n_acc]
                } else if use_gpu_topk {
                    let mut rej_tok: Option<u32> = None;
                    for j in 0..k_draft {
                        let (vals, ids) = state.topk_row(j);
                        if let Some(repl) = sampler.verify_draft_stochastic_from_topk(
                            vals, ids, drafts[j], None,
                        ) {
                            rej_tok = Some(repl);
                            break;
                        }
                        n_acc += 1;
                    }
                    match rej_tok {
                        Some(t) => t,
                        None => {
                            let (vals, ids) = state.topk_row(k_draft);
                            sampler.sample_from_topk(vals, ids)
                        }
                    }
                } else {
                    hip.download(
                        &mut state.host_logits_batch[..m_verify * N_VOCAB],
                        &state.logits,
                    )?;
                    let mut rej_tok: Option<u32> = None;
                    for j in 0..k_draft {
                        let row = &state.host_logits_batch[j * N_VOCAB..(j + 1) * N_VOCAB];
                        if let Some(repl) = sampler.verify_draft_stochastic(row, drafts[j], None) {
                            rej_tok = Some(repl);
                            break;
                        }
                        n_acc += 1;
                    }
                    match rej_tok {
                        Some(t) => t,
                        None => sampler.sample(
                            &state.host_logits_batch[k_draft * N_VOCAB..(k_draft + 1) * N_VOCAB],
                        ),
                    }
                };
                mtp_accepted += n_acc;

                if n_acc < k_draft {
                    state.kv_pos = kv_before + 1 + n_acc;
                }
                state.finish_verify_gdn(&hip, &model, k_draft, n_acc, args.use_graph)?;

                lookup_hist.push(next_tok);
                for j in 0..n_acc {
                    lookup_hist.push(drafts[j]);
                }

                let mut stopped = false;
                for j in 0..n_acc {
                    if generated_tokens >= args.max_tokens
                        || !emit_token(drafts[j], &mut generated_tokens)
                    {
                        stopped = true;
                        break;
                    }
                }
                if !stopped && generated_tokens < args.max_tokens {
                    if !emit_token(bonus_tok, &mut generated_tokens) {
                        stopped = true;
                    }
                }
                if stopped {
                    break;
                }

                cur_mrope_pos += (1 + n_acc) as i32;
                next_tok = bonus_tok;
            }
        } else {
            // Step A: Hybrid Prompt-Lookup + MTP drafting!
            let mtp_kv_base = state.mtp_kv_pos;
            let n_lead = pending_mtp_toks.len();
            let eff_max_m = args.max_verify_m.clamp(active_mtp + 1, MAX_MTP_DRAFT + 1);
            let avail_k = (eff_max_m - 1).min(args.ctx_len.saturating_sub(state.kv_pos + 2));
            let hybrid_drafts = if greedy && lookup_cooldown == 0 && avail_k >= 2 {
                draft_prompt_lookup_strong(&lookup_hist, next_tok, avail_k, 2, |t| {
                    tok.is_stop_token(t)
                })
            } else {
                Vec::new()
            };
            if lookup_cooldown > 0 {
                lookup_cooldown -= 1;
            }
            let used_lookup = !hybrid_drafts.is_empty();

            let mut drafts: Vec<u32>;
            let mut draft_probs: Vec<Vec<(u32, f32)>> = Vec::new();

            if used_lookup {
                let h_saved_ptr = state.mtp_h_saved.ptr();
                forward_mtp_step(
                    &hip,
                    &model,
                    &mut state,
                    Some(&pending_mtp_toks),
                    h_saved_ptr,
                    &pending_mtp_pos,
                    false,
                    false,
                )?;
                drafts = hybrid_drafts;
                mtp_lookup_rounds += 1;
            } else if active_mtp == 3 && (greedy || use_gpu_topk) {
                let sp_dev = if greedy {
                    None
                } else {
                    let ctr = sampler.next_philox_counter();
                    Some(SamplingParamsDev::from_config(&sampler.cfg, ctr))
                };
                let s1 = mtp_draft_stage1(
                    &hip,
                    &model,
                    &mut state,
                    &pending_mtp_toks,
                    &pending_mtp_pos,
                    greedy,
                    sp_dev.as_ref(),
                    args.use_graph,
                )?;

                drafts = Vec::with_capacity(eff_max_m - 1);
                let mut hit_stop = false;
                let mut cum_p3 = 1.0f32;
                for s in 0..3 {
                    let dt = s1.tokens[s];
                    drafts.push(dt);
                    if !greedy {
                        cum_p3 *= s1.q_chosen[s];
                        draft_probs.push(s1.q_probs[s].clone());
                    } else {
                        cum_p3 *= s1.p_max[s];
                    }
                    if tok.is_stop_token(dt) {
                        hit_stop = true;
                        break;
                    }
                }

                if !hit_stop {
                    let avail_after_3 = args
                        .ctx_len
                        .saturating_sub(state.kv_pos + 5)
                        .min(args.ctx_len.saturating_sub(state.mtp_kv_pos));
                    let ext = choose_stage2_ext(eff_max_m, avail_after_3, cum_p3);
                    if ext > 0 {
                        let s2 = mtp_draft_stage2(
                            &hip,
                            &model,
                            &mut state,
                            ext,
                            greedy,
                            args.use_graph,
                        )?;
                        for e in 0..ext {
                            let dt = s2.tokens[e];
                            drafts.push(dt);
                            if !greedy {
                                draft_probs.push(s2.q_probs[e].clone());
                            }
                            if tok.is_stop_token(dt) {
                                break;
                            }
                        }
                    }
                }
            } else {
                drafts = Vec::with_capacity(active_mtp);
                if !greedy {
                    draft_probs.reserve(active_mtp);
                }
                let h_saved_ptr = state.mtp_h_saved.ptr();
                let d0_opt = forward_mtp_step(
                    &hip,
                    &model,
                    &mut state,
                    Some(&pending_mtp_toks),
                    h_saved_ptr,
                    &pending_mtp_pos,
                    true,
                    use_gpu_topk,
                )?;
                let mut cum_p = 1.0f32;
                let d0 = if greedy {
                    d0_opt.unwrap()
                } else if use_gpu_topk {
                    let (vals, ids) = state.topk_row(0);
                    let (d, qp) = sampler.sample_with_probs_from_topk(vals, ids);
                    let p0 = qp.iter().find(|&&(id, _)| id == d).map(|&(_, p)| p).unwrap_or(0.0);
                    cum_p *= p0;
                    draft_probs.push(qp);
                    d
                } else {
                    hip.download(&mut state.host_logits, &state.logits)?;
                    let (d, qp) = sampler.sample_with_probs_with_spec(&state.host_logits, &[]);
                    let p0 = qp.iter().find(|&&(id, _)| id == d).map(|&(_, p)| p).unwrap_or(0.0);
                    cum_p *= p0;
                    draft_probs.push(qp);
                    d
                };
                drafts.push(d0);

                let max_chain = if !greedy
                    && active_mtp == 3
                    && state.kv_pos + eff_max_m < args.ctx_len
                {
                    eff_max_m - 1
                } else {
                    active_mtp
                };
                let mut last_draft = d0;
                let mut chain_pos = pending_mtp_pos.last().unwrap()[0] + 1;
                for s in 1..max_chain {
                    if tok.is_stop_token(last_draft) {
                        break;
                    }
                    if !greedy && s >= active_mtp && cum_p < 0.65 {
                        break;
                    }
                    let h_out_ptr = state.mtp_h_out.ptr();
                    let dn_opt = forward_mtp_step(
                        &hip,
                        &model,
                        &mut state,
                        Some(&[last_draft]),
                        h_out_ptr,
                        &[[chain_pos, chain_pos, chain_pos]],
                        true,
                        use_gpu_topk,
                    )?;
                    let d_next = if greedy {
                        dn_opt.unwrap()
                    } else if use_gpu_topk {
                        let (vals, ids) = state.topk_row(0);
                        let (d, qp) = sampler.sample_with_probs_from_topk(vals, ids);
                        let ps = qp.iter().find(|&&(id, _)| id == d).map(|&(_, p)| p).unwrap_or(0.0);
                        cum_p *= ps;
                        draft_probs.push(qp);
                        d
                    } else {
                        hip.download(&mut state.host_logits, &state.logits)?;
                        let (d, qp) = sampler.sample_with_probs_with_spec(&state.host_logits, &drafts);
                        let ps = qp.iter().find(|&&(id, _)| id == d).map(|&(_, p)| p).unwrap_or(0.0);
                        cum_p *= ps;
                        draft_probs.push(qp);
                        d
                    };
                    drafts.push(d_next);
                    last_draft = d_next;
                    chain_pos += 1;
                }
            }

            let k_draft = drafts.len();
            let m_verify = 1 + k_draft;
            mtp_drafted += k_draft;
            mtp_verify_calls += 1;

            // Step B: Verify [next_tok, d_0, ..., d_{k-1}] in ONE HIP-Graph trunk pass!
            let mut verify_toks = Vec::with_capacity(m_verify);
            let mut verify_pos = Vec::with_capacity(m_verify);
            verify_toks.push(next_tok);
            verify_pos.push([cur_mrope_pos, cur_mrope_pos, cur_mrope_pos]);
            for (j, &dt) in drafts.iter().enumerate() {
                verify_toks.push(dt);
                let p = cur_mrope_pos + 1 + j as i32;
                verify_pos.push([p, p, p]);
            }

            let kv_before = state.kv_pos;
            let target_ids = verify_batch_mtp(
                &hip,
                &model,
                &mut state,
                &verify_toks,
                &verify_pos,
                greedy,
                use_gpu_topk,
                args.use_graph,
            )?;

            // Step C: Accept longest matching prefix (exact greedy OR lossless Leviathan rejection sampling)
            let mut n_acc = 0usize;
            let bonus_tok = if greedy {
                for j in 0..k_draft {
                    if target_ids[j] == drafts[j] {
                        n_acc += 1;
                    } else {
                        break;
                    }
                }
                target_ids[n_acc]
            } else if use_gpu_topk {
                let mut rej_tok: Option<u32> = None;
                for j in 0..k_draft {
                    let (vals, ids) = state.topk_row(j);
                    let dp = if used_lookup {
                        None
                    } else {
                        Some(draft_probs[j].as_slice())
                    };
                    if let Some(repl) = sampler.verify_draft_stochastic_from_topk(
                        vals,
                        ids,
                        drafts[j],
                        dp,
                    ) {
                        rej_tok = Some(repl);
                        break;
                    }
                    n_acc += 1;
                }
                match rej_tok {
                    Some(t) => t,
                    None => {
                        let (vals, ids) = state.topk_row(k_draft);
                        sampler.sample_from_topk(vals, ids)
                    }
                }
            } else {
                hip.download(
                    &mut state.host_logits_batch[..m_verify * N_VOCAB],
                    &state.logits,
                )?;
                let mut rej_tok: Option<u32> = None;
                for j in 0..k_draft {
                    let row = &state.host_logits_batch[j * N_VOCAB..(j + 1) * N_VOCAB];
                    let dp = if used_lookup {
                        None
                    } else {
                        Some(draft_probs[j].as_slice())
                    };
                    if let Some(repl) = sampler.verify_draft_stochastic_with_spec(
                        row,
                        &drafts[0..j],
                        drafts[j],
                        dp,
                    ) {
                        rej_tok = Some(repl);
                        break;
                    }
                    n_acc += 1;
                }
                match rej_tok {
                    Some(t) => t,
                    None => sampler
                        .sample_with_probs_with_spec(
                            &state.host_logits_batch[k_draft * N_VOCAB..(k_draft + 1) * N_VOCAB],
                            &drafts[0..k_draft],
                        )
                        .0,
                }
            };
            mtp_accepted += n_acc;
            if used_lookup && n_acc == 0 {
                lookup_cooldown = 2;
            }

            // Complete double-buffered GDN verify (flip bank on full accept, replay on reject)
            if n_acc < k_draft {
                state.kv_pos = kv_before + 1 + n_acc;
            }
            state.finish_verify_gdn(&hip, &model, k_draft, n_acc, args.use_graph)?;

            state.mtp_kv_pos = mtp_kv_base + n_lead;

            lookup_hist.push(next_tok);
            for j in 0..n_acc {
                lookup_hist.push(drafts[j]);
            }

            // Prepare next iteration's MTP lead batch:
            //   (d_0, h_0) at pos cur_mrope_pos+1, ..., (d_{n_acc-1}, h_{n_acc-1}) at cur_mrope_pos+n_acc,
            //   (bonus_tok, h_{n_acc}) at cur_mrope_pos+1+n_acc!
            pending_mtp_toks.clear();
            pending_mtp_pos.clear();
            for j in 0..n_acc {
                pending_mtp_toks.push(drafts[j]);
                let p = cur_mrope_pos + 1 + j as i32;
                pending_mtp_pos.push([p, p, p]);
            }
            pending_mtp_toks.push(bonus_tok);
            let p_last = cur_mrope_pos + 1 + n_acc as i32;
            pending_mtp_pos.push([p_last, p_last, p_last]);

            // Copy trunk's true h_nextn[0 ..= n_acc] into mtp_h_saved!
            hip.copy_d2d(
                state.mtp_h_saved.ptr(),
                state.h_nextn.ptr(),
                (n_acc + 1) * N_EMBD * 4,
            )?;

            // Emit accepted drafts + bonus token
            let mut stopped = false;
            let mut newly_committed = Vec::with_capacity(n_acc + 1);
            for j in 0..n_acc {
                if generated_tokens >= args.max_tokens
                    || !emit_token(drafts[j], &mut generated_tokens)
                {
                    stopped = true;
                    break;
                }
                newly_committed.push(drafts[j]);
            }
            if !stopped && generated_tokens < args.max_tokens {
                if !emit_token(bonus_tok, &mut generated_tokens) {
                    stopped = true;
                } else {
                    newly_committed.push(bonus_tok);
                }
            }
            if !greedy && args.presence_penalty != 0.0 && !newly_committed.is_empty() {
                for &t in &newly_committed {
                    sampler.mark_present(t);
                }
                state.commit_presence_tokens(&hip, &newly_committed)?;
            }
            if stopped {
                break;
            }

            cur_mrope_pos += (1 + n_acc) as i32;
            next_tok = bonus_tok;
        }
    }

    let decode_sec = td.elapsed().as_secs_f64();
    let decode_toks = generated_tokens.saturating_sub(1);
    let _ = writeln!(out_lock);
    drop(out_lock);

    eprintln!(
        "[decode] {} tokens in {:.2}s ({:.2} tok/s){}",
        decode_toks,
        decode_sec,
        if decode_sec > 0.0 {
            decode_toks as f64 / decode_sec
        } else {
            0.0
        },
        if args.use_graph { " [HIP Graph]" } else { "" }
    );
    if (active_mtp > 0 || active_lookup > 0) && mtp_drafted > 0 {
        let lk_note = if mtp_lookup_rounds > 0 {
            format!(", lookup_rounds={}/{}", mtp_lookup_rounds, mtp_verify_calls)
        } else {
            String::new()
        };
        eprintln!(
            "[{}] draft_k={}, accepted={}/{} ({:.1}%), avg_tokens/verify={:.2}{}",
            if active_mtp > 0 { "mtp" } else { "lookup" },
            if active_mtp > 0 { active_mtp } else { active_lookup },
            mtp_accepted,
            mtp_drafted,
            100.0 * mtp_accepted as f64 / mtp_drafted as f64,
            (mtp_verify_calls + mtp_accepted) as f64 / mtp_verify_calls.max(1) as f64,
            lk_note
        );
    }
    if args.bench {
        let total_sec = tp.elapsed().as_secs_f64();
        eprintln!(
            "[bench]  total_gen_tokens={}, end_to_end={:.2}s",
            generated_tokens, total_sec
        );
    }

    Ok(())
}
