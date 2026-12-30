//! OpenAI-compatible HTTP server (`--serve`) for `bonsai-gfx1101`.
//!
//! Supports:
//! - `GET  /health`
//! - `GET  /v1/models`
//! - `POST /v1/chat/completions` (streaming SSE & non-streaming, Qwen3.5 `<think>` + `<tool_call>`,
//!   multimodal `image_url` data URLs / local paths)
//! - `POST /v1/completions` (raw prompt completions, streaming & non-streaming)
//! - In-place KV + Gated DeltaNet + MTP prefix caching across multi-turn agent loops.
//! - Host-RAM LRU of system+tools / fork-point prefix checkpoints (`--ram-prefix-cache-mb`).

use crate::hip::{HipContext, PinnedBuf};
use crate::model::{
    BonsaiModel, BonsaiState, CKPT_ALIGN, CKPT_MTP_ROWS, MAX_MTP_DRAFT, N_EMBD, N_VOCAB, SamplingParamsDev, argmax_logits_gpu,
    choose_stage2_ext, decode_step_m1, draft_prompt_lookup, draft_prompt_lookup_strong,
    forward_mtp_step, forward_trunk_from_x, launch_embed_tokens, mtp_draft_stage1,
    mtp_draft_stage2, topk32_logits_gpu, verify_batch_mtp,
};
use crate::sampler::{Sampler, SamplerConfig};
use crate::tokenizer::Tokenizer;
use crate::vision::{EncodedImage, VisionEncoder};
use base64::Engine as _;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::collections::{HashMap, VecDeque};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const MODEL_ID: &str = "Ternary-Bonsai-2.5-27B";
const MAX_HTTP_BODY_BYTES: usize = 64 * 1024 * 1024; // 64 MB (for base64 images)

pub struct ServerConfig {
    pub bind_addr: String,
    pub ctx_len: usize,
    pub default_max_tokens: usize,
    pub default_temp: f32,
    pub default_top_k: usize,
    pub default_top_p: f32,
    pub default_min_p: f32,
    pub default_presence_penalty: f32,
    pub default_seed: u64,
    pub mtp_draft: usize,
    pub max_verify_m: usize,
    pub lookup_draft: usize,
    pub use_graph: bool,
    pub fp32_ssm: bool,
    pub default_thinking: bool,
    pub max_pixels: usize,
    pub ram_prefix_cache_mb: usize,
}

struct PrefixCache {
    tokens: Vec<u32>,
    mtp_active: bool,
    mtp_h_saved: usize,
    prompt_len: usize,
    prompt_mtp_kv_pos: usize,
    has_prompt_ckpt: bool,
    last_was_stream: bool,
    last_had_tools: bool,
}

impl PrefixCache {
    fn empty() -> Self {
        Self {
            tokens: Vec::new(),
            mtp_active: false,
            mtp_h_saved: 0,
            prompt_len: 0,
            prompt_mtp_kv_pos: 0,
            has_prompt_ckpt: false,
            last_was_stream: false,
            last_had_tools: false,
        }
    }

    fn clear(&mut self) {
        self.tokens.clear();
        self.mtp_active = false;
        self.mtp_h_saved = 0;
        self.prompt_len = 0;
        self.prompt_mtp_kv_pos = 0;
        self.has_prompt_ckpt = false;
        self.last_was_stream = false;
        self.last_had_tools = false;
    }
}

// ============================================================================
// Host-RAM Prefix Checkpoint Cache (primary slot only)
// ============================================================================

/// Shortest prefix worth checkpointing or fork-splitting.
const RAM_CKPT_MIN_TOKENS: usize = 256;
/// A fork checkpoint must reach at least this far past the nearest shallower checkpoint. Without
/// this, every new chat on a cached system prompt would store another ~500 MB copy of it just to
/// cover the 2-3 template tokens that open the user turn.
const RAM_FORK_MIN_GAIN: usize = 64;
/// At most this many fork splits per request (the deepest ones win).
const RAM_FORK_MAX_SPLITS: usize = 2;
/// Shortest tail left after a checkpoint. Chunks of <= 7 tokens run on the decode kernels, which
/// round differently from the prefill kernels.
const RAM_CKPT_MIN_TAIL: usize = 8;
/// Shortest chunk a cold / RAM-restored prefill may end on a boundary with (multiple of
/// `CKPT_ALIGN`, > `CKPT_MTP_ROWS`), so chunks never drop to the differently rounding small-M kernels.
const CANONICAL_MIN_CHUNK: usize = 24;
const MIB: f64 = 1048576.0; // log units match --ram-prefix-cache-mb
const RAM_HISTORY_MAX_PROMPTS: usize = 64;
const RAM_HISTORY_MAX_TOKENS: usize = 2_000_000; // 8 MB of token IDs

struct RamCheckpoint {
    tokens: Vec<u32>,
    blob: PinnedBuf,
    last_used: u64,
}

impl RamCheckpoint {
    fn bytes(&self) -> usize {
        self.blob.bytes + self.tokens.len() * 4
    }
}

/// Bounded LRU of exact-token prefix checkpoints in system RAM, plus the token IDs of recent
/// prompts used to find fork points. Recurrent GDN state cannot be rewound, so a prefix is only
/// reusable if it was snapshotted while a prefill was standing exactly at its last token.
struct RamPrefixCache {
    budget: usize,
    used: usize,
    clock: u64,
    entries: Vec<RamCheckpoint>,
    history: VecDeque<Vec<u32>>,
}

fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

impl RamPrefixCache {
    fn new(budget_mb: usize) -> Option<Self> {
        (budget_mb > 0).then(|| Self {
            budget: budget_mb.saturating_mul(1 << 20),
            used: 0,
            clock: 0,
            entries: Vec::new(),
            history: VecDeque::new(),
        })
    }

    /// Deepest checkpoint that is a prefix of `text` and leaves a non-trivial tail of the `n_prompt`
    /// tokens to prefill (`text` = prompt tokens before the first image).
    fn lookup(&self, text: &[u32], n_prompt: usize) -> Option<usize> {
        (0..self.entries.len())
            .filter(|&i| {
                let t = &self.entries[i].tokens;
                t.len() + RAM_CKPT_MIN_TAIL <= n_prompt && text.starts_with(t)
            })
            .max_by_key(|&i| self.entries[i].tokens.len())
    }

    /// Mark every checkpoint on this prompt's path as used, shallowest last, so shared roots
    /// outlive the deeper branches hanging off them.
    fn touch_path(&mut self, text: &[u32]) {
        let mut path: Vec<usize> = (0..self.entries.len())
            .filter(|&i| text.starts_with(&self.entries[i].tokens))
            .collect();
        path.sort_by_key(|&i| std::cmp::Reverse(self.entries[i].tokens.len()));
        for i in path {
            self.clock += 1;
            self.entries[i].last_used = self.clock;
        }
    }

    /// Ascending positions in `(start, n_prompt)` where this prefill must stop and checkpoint:
    /// the end of the leading system(+tools) block, and points where an earlier prompt diverged.
    /// Both are rounded down to `CKPT_ALIGN` (at most 7 tokens are prefilled again on a hit), which
    /// is what keeps a restored prefill bit-identical to an unsplit cold one.
    fn plan_splits(
        &self,
        text: &[u32],
        n_prompt: usize,
        start: usize,
        sys_end: usize,
    ) -> Vec<(usize, &'static str)> {
        let mut anchors: Vec<usize> = self
            .entries
            .iter()
            .filter(|e| text.starts_with(&e.tokens))
            .map(|e| e.tokens.len())
            .collect();
        let align = |p: usize| p / CKPT_ALIGN * CKPT_ALIGN;
        let usable = |p: usize| {
            p >= RAM_CKPT_MIN_TOKENS
                && p >= start + CANONICAL_MIN_CHUNK
                && p + RAM_CKPT_MIN_TAIL <= n_prompt
        };
        let sys_end = Some(align(sys_end)).filter(|&p| usable(p));
        anchors.extend(sys_end);
        let mut forks: Vec<usize> = self
            .history
            .iter()
            .filter_map(|old| {
                let p = common_prefix_len(old, text);
                (p < old.len() && p < text.len()).then_some(align(p))
            })
            .filter(|&p| usable(p))
            .collect();
        forks.sort_unstable();
        forks.dedup();
        let mut accepted: Vec<usize> = Vec::new();
        for p in forks {
            if !anchors.iter().any(|&a| a <= p && p - a < RAM_FORK_MIN_GAIN) {
                anchors.push(p);
                accepted.push(p);
            }
        }
        let forks = &accepted[accepted.len().saturating_sub(RAM_FORK_MAX_SPLITS)..];
        let mut plan: Vec<(usize, &'static str)> = forks.iter().map(|&p| (p, "fork")).collect();
        // A fork just before the end of the system block is the proven-shared one: keep only that.
        plan.extend(
            sys_end
                .filter(|&s| !forks.iter().any(|&p| p < s && s - p < CANONICAL_MIN_CHUNK))
                .map(|s| (s, "system")),
        );
        plan.sort_unstable();
        plan
    }

    /// Remember a prompt's token IDs. A prompt that extends an older one replaces it, since any
    /// later prompt forks from both at the same position.
    fn remember(&mut self, text: &[u32]) {
        if text.len() < RAM_CKPT_MIN_TOKENS {
            return;
        }
        let seq = match self.history.iter().position(|h| h.starts_with(text)) {
            Some(i) => self.history.remove(i).unwrap(),
            None => text.to_vec(),
        };
        self.history.retain(|h| !seq.starts_with(h));
        self.history.push_back(seq);
        while self.history.len() > RAM_HISTORY_MAX_PROMPTS
            || (self.history.len() > 1
                && self.history.iter().map(Vec::len).sum::<usize>() > RAM_HISTORY_MAX_TOKENS)
        {
            self.history.pop_front();
        }
    }

    /// Evict least-recently-used checkpoints until `need` more bytes fit in the budget.
    fn make_room(&mut self, need: usize) -> usize {
        let mut evicted = 0usize;
        while self.used + need > self.budget {
            let Some(i) = (0..self.entries.len()).min_by_key(|&i| self.entries[i].last_used) else {
                break;
            };
            self.used -= self.entries.swap_remove(i).bytes();
            evicted += 1;
        }
        evicted
    }

    /// Checkpoint the live prefix `tokens` (the GPU must stand exactly at its end). Returns the
    /// latency in ms, or `None` if it was skipped: a failed snapshot must never fail the request.
    fn save(
        &mut self,
        hip: &HipContext,
        state: &BonsaiState,
        tokens: &[u32],
        h_rows: *mut std::ffi::c_void,
        why: &str,
    ) -> Option<f64> {
        let need = state.host_ckpt_bytes(tokens.len()) + tokens.len() * 4;
        if need > self.budget {
            eprintln!(
                "[cache/ram] skip {why} checkpoint @{}: {:.0} MB exceeds --ram-prefix-cache-mb",
                tokens.len(),
                need as f64 / MIB
            );
            return None;
        }
        let evicted = self.make_room(need);
        // Drain pending prefill work first so the timing below covers only the snapshot itself.
        let t0 = hip.sync().map(|_| Instant::now());
        match t0.and_then(|t| state.save_host_ckpt(hip, h_rows).map(|b| (b, t))) {
            Ok((blob, t)) => {
                let ms = t.elapsed().as_secs_f64() * 1000.0;
                self.clock += 1;
                let entry = RamCheckpoint {
                    tokens: tokens.to_vec(),
                    blob,
                    last_used: self.clock,
                };
                self.used += entry.bytes();
                self.entries.push(entry);
                eprintln!(
                    "[cache/ram] saved {why} checkpoint @{} tokens ({:.0} MB) in {:.1} ms | {} entries, {:.0}/{:.0} MB, evicted {}",
                    tokens.len(),
                    need as f64 / MIB,
                    ms,
                    self.entries.len(),
                    self.used as f64 / MIB,
                    self.budget as f64 / MIB,
                    evicted
                );
                Some(ms)
            }
            Err(e) => {
                eprintln!("[cache/ram] {why} checkpoint @{} skipped: {e}", tokens.len());
                None
            }
        }
    }
}

/// Byte length of the leading `<|im_start|>system ... <|im_end|>\n` block of a raw prompt, or 0.
/// It must be followed by another `<|im_start|>` so that its end is an exact token boundary.
fn raw_system_block_bytes(prompt: &str) -> usize {
    if !prompt.starts_with("<|im_start|>system\n") {
        return 0;
    }
    const END: &str = "<|im_end|>\n";
    match prompt.find(END) {
        Some(p) if prompt[p + END.len()..].starts_with("<|im_start|>") => p + END.len(),
        _ => 0,
    }
}

/// Tokenize a prompt whose first `sys_bytes` bytes are the leading system block. Returns the tokens
/// and the block's token count. The text after the block opens with a special token, which the
/// tokenizer never merges across, so this equals tokenizing the whole prompt at once.
fn encode_with_system_boundary(tok: &Tokenizer, prompt: &str, sys_bytes: usize) -> (Vec<u32>, usize) {
    let mut tokens = tok.encode(&prompt[..sys_bytes], true);
    let sys_end = tokens.len();
    tokens.extend(tok.encode(&prompt[sys_bytes..], true));
    (tokens, sys_end)
}

/// Tool definitions as JSON lines in a canonical order (by function name, then by full text), so
/// clients that enumerate the same toolset differently still produce identical leading tokens.
/// Object keys are already sorted: `serde_json::Map` is a `BTreeMap` here.
fn canonical_tool_lines(tools: &[Value]) -> Vec<String> {
    let mut lines: Vec<(String, String)> = tools
        .iter()
        .map(|t| {
            let name = t.get("function").unwrap_or(t).get("name").and_then(|v| v.as_str());
            (
                name.unwrap_or("").to_string(),
                serde_json::to_string(t).unwrap_or_default(),
            )
        })
        .collect();
    lines.sort();
    lines.into_iter().map(|(_, json)| json).collect()
}

pub fn run_server(
    hip: HipContext,
    model: BonsaiModel,
    tok: Tokenizer,
    vision: Option<VisionEncoder>,
    cfg: ServerConfig,
) -> Result<(), String> {
    let enable_mtp_alloc = model.mtp.is_some() && cfg.mtp_draft > 0;
    let enable_snaps = enable_mtp_alloc || cfg.lookup_draft > 0;
    let max_batch = 480usize;
    let mut state = BonsaiState::new(
        &hip,
        cfg.ctx_len,
        max_batch,
        enable_mtp_alloc,
        enable_snaps,
        cfg.fp32_ssm,
        true,
    )?;
    if let Ok((free, total)) = hip.mem_info() {
        let kv_layers = if enable_mtp_alloc { 17usize } else { 16usize };
        let kv_gb = (kv_layers * 2 * state.kv_stride * 4 * (256 + 16)) as f64 / 1e9;
        let gdn_tag = if cfg.fp32_ssm { "fp32" } else { "fp16-scaled(S=c*U)" };
        eprintln!(
            "[state] Allocated Q8_0 KV ({:.2} GB, {}L x ctx={}) + GDN={} + scratch (total VRAM used: {:.2} GB, free: {:.2} GB)",
            kv_gb,
            kv_layers,
            cfg.ctx_len,
            gdn_tag,
            (total - free) as f64 / 1e9,
            free as f64 / 1e9
        );
    }
    if cfg.use_graph {
        let tw = Instant::now();
        let n_graphs = state.prewarm_graphs(
            &hip,
            &model,
            if enable_mtp_alloc { cfg.mtp_draft } else { 0 },
            cfg.max_verify_m,
            if enable_mtp_alloc { 0 } else { cfg.lookup_draft },
        )?;
        let vram_msg = hip
            .mem_info()
            .map(|(free, total)| {
                format!(
                    ", VRAM used: {:.2} GB, free: {:.2} GB",
                    (total - free) as f64 / 1e9,
                    free as f64 / 1e9
                )
            })
            .unwrap_or_default();
        eprintln!(
            "[graph] Pre-warmed {} HIP Graphs (greedy + topk32) in {:.0} ms (zero cold-capture stalls on first turn{})",
            n_graphs,
            tw.elapsed().as_secs_f64() * 1000.0,
            vram_msg
        );
    }
    let mut cache = PrefixCache::empty();
    let mut short_slot: Option<(BonsaiState, PrefixCache)> = None;
    let mut ram_cache = RamPrefixCache::new(cfg.ram_prefix_cache_mb);
    match &ram_cache {
        Some(_) => eprintln!(
            "[cache/ram] Host-RAM prefix checkpoints enabled (LRU budget {} MB, 0 bytes of VRAM)",
            cfg.ram_prefix_cache_mb
        ),
        None => eprintln!("[cache/ram] Host-RAM prefix checkpoints disabled"),
    }
    let mut req_counter: u64 = 1;

    let listener = TcpListener::bind(&cfg.bind_addr)
        .map_err(|e| format!("Failed to bind HTTP server to {}: {e}", cfg.bind_addr))?;

    eprintln!(
        "[server] Listening on http://{} (model={}, ctx={}, mtp={}, graph={}, vision={})",
        cfg.bind_addr,
        MODEL_ID,
        cfg.ctx_len,
        if enable_mtp_alloc { cfg.mtp_draft } else { 0 },
        cfg.use_graph,
        vision.is_some()
    );
    eprintln!("[server] Endpoints: GET /health, GET /v1/models, POST /v1/chat/completions, POST /v1/completions");

    for incoming in listener.incoming() {
        let mut stream = match incoming {
            Ok(s) => s,
            Err(e) => {
                eprintln!("[server] accept error: {e}");
                continue;
            }
        };
        let _ = stream.set_nodelay(true);
        let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
        let _ = stream.set_write_timeout(Some(Duration::from_secs(120)));

        let req = match read_http_request(&mut stream) {
            Ok(Some(r)) => r,
            Ok(None) => continue,
            Err(e) => {
                let _ = write_json_error(&mut stream, 400, "invalid_request_error", &e);
                continue;
            }
        };

        let path = req.path.split('?').next().unwrap_or(&req.path);
        match (req.method.as_str(), path) {
            ("OPTIONS", _) => {
                let _ = write_cors_preflight(&mut stream);
            }
            ("GET", "/health") => {
                let body = json!({
                    "status": "ok",
                    "model": MODEL_ID,
                    "ctx_len": cfg.ctx_len,
                    "vision": vision.is_some(),
                    "mtp": if enable_mtp_alloc { cfg.mtp_draft } else { 0 }
                });
                let _ = write_json_response(&mut stream, 200, &body);
            }
            ("GET", "/v1/models") | ("GET", "/models") => {
                let body = json!({
                    "object": "list",
                    "data": [{
                        "id": MODEL_ID,
                        "object": "model",
                        "created": unix_timestamp(),
                        "owned_by": "local",
                        "context_window": cfg.ctx_len
                    }]
                });
                let _ = write_json_response(&mut stream, 200, &body);
            }
            ("POST", "/v1/chat/completions") | ("POST", "/chat/completions") => {
                let id = format!("chatcmpl-bonsai-{req_counter}");
                req_counter += 1;
                if let Err((status, msg)) = handle_chat_completions(
                    &mut stream,
                    &req.body,
                    &id,
                    &hip,
                    &model,
                    &tok,
                    vision.as_ref(),
                    &mut state,
                    &mut cache,
                    &mut ram_cache,
                    &mut short_slot,
                    &cfg,
                ) {
                    let _ = write_json_error(&mut stream, status, "invalid_request_error", &msg);
                }
            }
            ("POST", "/v1/completions") | ("POST", "/completions") => {
                let id = format!("cmpl-bonsai-{req_counter}");
                req_counter += 1;
                if let Err((status, msg)) = handle_completions(
                    &mut stream,
                    &req.body,
                    &id,
                    &hip,
                    &model,
                    &tok,
                    &mut state,
                    &mut cache,
                    &mut ram_cache,
                    &cfg,
                ) {
                    let _ = write_json_error(&mut stream, status, "invalid_request_error", &msg);
                }
            }
            (_, "/v1/chat/completions" | "/chat/completions" | "/v1/completions" | "/completions") => {
                let _ = write_json_error(&mut stream, 405, "invalid_request_error", "Method not allowed");
            }
            _ => {
                let _ = write_json_error(
                    &mut stream,
                    404,
                    "not_found_error",
                    &format!("Unknown endpoint: {} {}", req.method, req.path),
                );
            }
        }
    }

    Ok(())
}

// ============================================================================
// HTTP/1.1 Framing
// ============================================================================

struct HttpRequest {
    method: String,
    path: String,
    body: Vec<u8>,
}

fn read_http_request(stream: &mut TcpStream) -> Result<Option<HttpRequest>, String> {
    let mut reader = BufReader::new(stream.try_clone().map_err(|e| format!("clone stream: {e}"))?);
    let mut request_line = String::new();
    let n = reader
        .read_line(&mut request_line)
        .map_err(|e| format!("read request line: {e}"))?;
    if n == 0 {
        return Ok(None);
    }
    let parts: Vec<&str> = request_line.trim().split_whitespace().collect();
    if parts.len() < 2 {
        return Err("Malformed HTTP request line".to_string());
    }
    let method = parts[0].to_uppercase();
    let path = parts[1].to_string();

    let mut headers: HashMap<String, String> = HashMap::new();
    loop {
        let mut line = String::new();
        let bytes = reader
            .read_line(&mut line)
            .map_err(|e| format!("read header: {e}"))?;
        if bytes == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }

    if let Some(expect) = headers.get("expect") {
        if expect.eq_ignore_ascii_case("100-continue") {
            let _ = stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
            let _ = stream.flush();
        }
    }

    let is_chunked = headers
        .get("transfer-encoding")
        .map(|v| v.to_ascii_lowercase().contains("chunked"))
        .unwrap_or(false);

    let mut body = Vec::new();
    if is_chunked {
        loop {
            let mut size_line = String::new();
            reader
                .read_line(&mut size_line)
                .map_err(|e| format!("read chunk size: {e}"))?;
            let hex_part = size_line.trim().split(';').next().unwrap_or("");
            let chunk_size = usize::from_str_radix(hex_part, 16)
                .map_err(|_| format!("Invalid chunk size: {hex_part}"))?;
            if chunk_size == 0 {
                let mut trailer = String::new();
                let _ = reader.read_line(&mut trailer);
                break;
            }
            if body.len() + chunk_size > MAX_HTTP_BODY_BYTES {
                return Err("Request body exceeds 64 MB limit".to_string());
            }
            let start = body.len();
            body.resize(start + chunk_size, 0);
            reader
                .read_exact(&mut body[start..])
                .map_err(|e| format!("read chunk body: {e}"))?;
            let mut crlf = [0u8; 2];
            let _ = reader.read_exact(&mut crlf);
        }
    } else if let Some(cl_str) = headers.get("content-length") {
        let cl: usize = cl_str
            .parse()
            .map_err(|_| format!("Invalid Content-Length: {cl_str}"))?;
        if cl > MAX_HTTP_BODY_BYTES {
            return Err("Request body exceeds 64 MB limit".to_string());
        }
        body.resize(cl, 0);
        if cl > 0 {
            reader
                .read_exact(&mut body)
                .map_err(|e| format!("read body: {e}"))?;
        }
    }

    Ok(Some(HttpRequest { method, path, body }))
}

fn status_text(code: u16) -> &'static str {
    match code {
        200 => "OK",
        204 => "No Content",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        500 => "Internal Server Error",
        _ => "Error",
    }
}

fn write_cors_preflight(stream: &mut TcpStream) -> std::io::Result<()> {
    let resp = "HTTP/1.1 204 No Content\r\n\
                Access-Control-Allow-Origin: *\r\n\
                Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
                Access-Control-Allow-Headers: Content-Type, Authorization\r\n\
                Connection: close\r\n\r\n";
    stream.write_all(resp.as_bytes())?;
    stream.flush()
}

fn write_json_response(stream: &mut TcpStream, status: u16, body: &Value) -> std::io::Result<()> {
    let payload = serde_json::to_vec(body).unwrap_or_else(|_| b"{}".to_vec());
    let header = format!(
        "HTTP/1.1 {} {}\r\n\
         Content-Type: application/json\r\n\
         Content-Length: {}\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Connection: close\r\n\r\n",
        status,
        status_text(status),
        payload.len()
    );
    stream.write_all(header.as_bytes())?;
    stream.write_all(&payload)?;
    stream.flush()
}

fn write_json_error(
    stream: &mut TcpStream,
    status: u16,
    err_type: &str,
    message: &str,
) -> std::io::Result<()> {
    let body = json!({
        "error": {
            "message": message,
            "type": err_type,
            "code": Value::Null
        }
    });
    write_json_response(stream, status, &body)
}

fn write_sse_headers(stream: &mut TcpStream) -> std::io::Result<()> {
    let header = "HTTP/1.1 200 OK\r\n\
                  Content-Type: text/event-stream; charset=utf-8\r\n\
                  Cache-Control: no-cache\r\n\
                  Access-Control-Allow-Origin: *\r\n\
                  Connection: close\r\n\r\n";
    stream.write_all(header.as_bytes())?;
    stream.flush()
}

fn write_sse_data(stream: &mut TcpStream, data: &Value) -> std::io::Result<()> {
    let s = serde_json::to_string(data).unwrap_or_else(|_| "{}".to_string());
    stream.write_all(b"data: ")?;
    stream.write_all(s.as_bytes())?;
    stream.write_all(b"\n\n")?;
    stream.flush()
}

fn write_sse_done(stream: &mut TcpStream) -> std::io::Result<()> {
    stream.write_all(b"data: [DONE]\n\n")?;
    stream.flush()
}

fn unix_timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

// ============================================================================
// OpenAI Request / Response Types
// ============================================================================

#[derive(Deserialize)]
struct ChatCompletionsReq {
    #[serde(default)]
    model: Option<String>,
    messages: Vec<ChatMessage>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    presence_penalty: Option<f32>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    max_completion_tokens: Option<usize>,
    #[serde(default)]
    stop: Option<StopParam>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    stream_options: Option<StreamOptions>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    enable_thinking: Option<bool>,
    #[serde(default)]
    chat_template_kwargs: Option<ChatTemplateKwargs>,
}

#[derive(Deserialize)]
struct CompletionsReq {
    #[serde(default)]
    model: Option<String>,
    prompt: PromptParam,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    presence_penalty: Option<f32>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    stop: Option<StopParam>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    stream_options: Option<StreamOptions>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum PromptParam {
    Single(String),
    List(Vec<String>),
}

#[derive(Deserialize)]
#[serde(untagged)]
enum StopParam {
    Single(String),
    List(Vec<String>),
}

impl StopParam {
    fn into_vec(self) -> Vec<String> {
        match self {
            StopParam::Single(s) => {
                if s.is_empty() {
                    Vec::new()
                } else {
                    vec![s]
                }
            }
            StopParam::List(v) => v.into_iter().filter(|s| !s.is_empty()).collect(),
        }
    }
}

#[derive(Deserialize)]
struct StreamOptions {
    #[serde(default)]
    include_usage: bool,
}

#[derive(Deserialize)]
struct ChatTemplateKwargs {
    #[serde(default)]
    enable_thinking: Option<bool>,
}

#[derive(Deserialize)]
struct ChatMessage {
    role: String,
    #[serde(default)]
    content: Value,
    #[serde(default)]
    reasoning_content: Option<String>,
    #[serde(default)]
    tool_calls: Option<Vec<Value>>,
}

#[derive(Clone, Serialize)]
struct OpenAiToolCall {
    id: String,
    #[serde(rename = "type")]
    call_type: String,
    function: OpenAiFunctionCall,
}

#[derive(Clone, Serialize)]
struct OpenAiFunctionCall {
    name: String,
    arguments: String,
}

// ============================================================================
// Exact Ternary-Bonsai-2.5 (Qwen3.5) Chat Template Renderer
// ============================================================================

struct RenderedChat {
    prompt_text: String,
    system_block_bytes: usize, // leading system+tools block (0 if the prompt has none)
    image_sources: Vec<String>,
    enable_thinking: bool,
}

fn extract_text_and_images(
    content: &Value,
    allow_image: bool,
    images_out: &mut Vec<String>,
) -> Result<String, String> {
    match content {
        Value::Null => Ok(String::new()),
        Value::String(s) => Ok(s.clone()),
        Value::Array(parts) => {
            let mut out = String::new();
            for item in parts {
                let ty = item.get("type").and_then(|v| v.as_str()).unwrap_or("");
                if ty == "image_url" || item.get("image_url").is_some() || ty == "image" || item.get("image").is_some() {
                    if !allow_image {
                        return Err("System message cannot contain images".to_string());
                    }
                    let url = item
                        .get("image_url")
                        .and_then(|v| v.as_str().or_else(|| v.get("url").and_then(|u| u.as_str())))
                        .or_else(|| item.get("image").and_then(|v| v.as_str()))
                        .ok_or_else(|| "Missing image_url.url in content part".to_string())?;
                    images_out.push(url.to_string());
                    out.push_str("<|vision_start|><|image_pad|><|vision_end|>");
                } else if let Some(t) = item.get("text").and_then(|v| v.as_str()) {
                    out.push_str(t);
                }
            }
            Ok(out)
        }
        other => Ok(other.to_string()),
    }
}

fn render_qwen35_chat(
    messages: &[ChatMessage],
    tools: Option<&[Value]>,
    enable_thinking: bool,
    reasoning_effort: Option<&str>,
) -> Result<RenderedChat, String> {
    if messages.is_empty() {
        return Err("messages array cannot be empty".to_string());
    }

    let reasoning_instructions = if enable_thinking {
        match reasoning_effort {
            Some("xhigh") => "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.",
            Some("low") => "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.",
            Some("medium") | None => "",
            Some(other) => return Err(format!("Unsupported reasoning_effort: {other} (expected xhigh, medium, or low)")),
        }
    } else {
        ""
    };

    let mut image_sources: Vec<String> = Vec::new();

    // Collect leading system / developer messages
    let mut sys_parts: Vec<String> = Vec::new();
    let mut first_non_sys = 0usize;
    while first_non_sys < messages.len()
        && (messages[first_non_sys].role == "system" || messages[first_non_sys].role == "developer")
    {
        let txt = extract_text_and_images(&messages[first_non_sys].content, false, &mut image_sources)?;
        let trimmed = txt.trim();
        if !trimmed.is_empty() {
            sys_parts.push(trimmed.to_string());
        }
        first_non_sys += 1;
    }
    let system_text = sys_parts.join("\n\n");

    let mut out = String::new();
    let has_tools = tools.map(|t| !t.is_empty()).unwrap_or(false);

    if has_tools {
        let tools_slice = tools.unwrap();
        out.push_str("<|im_start|>system\n");
        if !reasoning_instructions.is_empty() {
            out.push_str(reasoning_instructions);
            out.push_str("\n\n");
        }
        out.push_str("# Tools\n\nYou have access to the following functions:\n\n<tools>");
        for line in canonical_tool_lines(tools_slice) {
            out.push('\n');
            out.push_str(&line);
        }
        out.push_str("\n</tools>");
        out.push_str(
            "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n\
             <tool_call>\n\
             <function=example_function_name>\n\
             <parameter=example_parameter_1>\n\
             value_1\n\
             </parameter>\n\
             <parameter=example_parameter_2>\n\
             This is the value for the second parameter\n\
             that can span\n\
             multiple lines\n\
             </parameter>\n\
             </function>\n\
             </tool_call>\n\n\
             <IMPORTANT>\n\
             Reminder:\n\
             - Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n\
             - Required parameters MUST be specified\n\
             - You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n\
             - If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n\
             </IMPORTANT>",
        );
        if !system_text.is_empty() {
            out.push_str("\n\n");
            out.push_str(&system_text);
        }
        out.push_str("<|im_end|>\n");
    } else if !system_text.is_empty() || !reasoning_instructions.is_empty() {
        out.push_str("<|im_start|>system\n");
        if !reasoning_instructions.is_empty() {
            out.push_str(reasoning_instructions);
            if !system_text.is_empty() {
                out.push_str("\n\n");
            }
        }
        out.push_str(&system_text);
        out.push_str("<|im_end|>\n");
    }

    let system_block_bytes = out.len();

    let body_msgs = &messages[first_non_sys..];
    for (idx, msg) in body_msgs.iter().enumerate() {
        let raw_content = extract_text_and_images(&msg.content, true, &mut image_sources)?;
        let content = raw_content.trim();
        match msg.role.as_str() {
            "user" => {
                out.push_str("<|im_start|>user\n");
                out.push_str(content);
                out.push_str("<|im_end|>\n");
            }
            "assistant" => {
                let reasoning = msg
                    .reasoning_content
                    .as_deref()
                    .unwrap_or("")
                    .trim();
                out.push_str("<|im_start|>assistant\n<think>\n");
                out.push_str(reasoning);
                out.push_str("\n</think>\n\n");
                out.push_str(content);
                if let Some(tcs) = &msg.tool_calls {
                    for (tc_idx, tc) in tcs.iter().enumerate() {
                        let func = tc.get("function").unwrap_or(tc);
                        let name = func.get("name").and_then(|v| v.as_str()).unwrap_or("");
                        if tc_idx == 0 {
                            if !content.is_empty() {
                                out.push_str("\n\n<tool_call>\n<function=");
                            } else {
                                out.push_str("<tool_call>\n<function=");
                            }
                        } else {
                            out.push_str("\n<tool_call>\n<function=");
                        }
                        out.push_str(name);
                        out.push_str(">\n");

                        if let Some(args_val) = func.get("arguments") {
                            let parsed_obj: Option<Map<String, Value>> = match args_val {
                                Value::Object(m) => Some(m.clone()),
                                Value::String(s) if !s.trim().is_empty() => {
                                    serde_json::from_str::<Value>(s)
                                        .ok()
                                        .and_then(|v| v.as_object().cloned())
                                }
                                _ => None,
                            };
                            if let Some(map) = parsed_obj {
                                for (k, v) in map {
                                    out.push_str("<parameter=");
                                    out.push_str(&k);
                                    out.push_str(">\n");
                                    match v {
                                        Value::String(sv) => out.push_str(&sv),
                                        other => {
                                            out.push_str(&serde_json::to_string(&other).unwrap_or_default());
                                        }
                                    }
                                    out.push_str("\n</parameter>\n");
                                }
                            }
                        }
                        out.push_str("</function>\n</tool_call>");
                    }
                }
                out.push_str("<|im_end|>\n");
            }
            "tool" => {
                let prev_is_tool = idx > 0 && body_msgs[idx - 1].role == "tool";
                let next_is_tool = idx + 1 < body_msgs.len() && body_msgs[idx + 1].role == "tool";
                if !prev_is_tool {
                    out.push_str("<|im_start|>user");
                }
                out.push_str("\n<tool_response>\n");
                out.push_str(content);
                out.push_str("\n</tool_response>");
                if !next_is_tool {
                    out.push_str("<|im_end|>\n");
                }
            }
            "system" | "developer" => {
                // Mid-conversation system message fallback
                out.push_str("<|im_start|>system\n");
                out.push_str(content);
                out.push_str("<|im_end|>\n");
            }
            other => {
                return Err(format!("Unsupported message role: {other}"));
            }
        }
    }

    // Generation prompt
    out.push_str("<|im_start|>assistant\n");
    if enable_thinking {
        out.push_str("<think>\n");
    } else {
        out.push_str("<think>\n\n</think>\n\n");
    }

    Ok(RenderedChat {
        prompt_text: out,
        system_block_bytes,
        image_sources,
        enable_thinking,
    })
}

// ============================================================================
// Tool Call & Reasoning Output Parser
// ============================================================================

fn build_tool_param_types(tools: Option<&[Value]>) -> HashMap<String, HashMap<String, String>> {
    let mut map = HashMap::new();
    let Some(tools) = tools else {
        return map;
    };
    for t in tools {
        let func = t.get("function").unwrap_or(t);
        let Some(name) = func.get("name").and_then(|v| v.as_str()) else {
            continue;
        };
        let mut ptypes = HashMap::new();
        if let Some(props) = func
            .get("parameters")
            .and_then(|p| p.get("properties"))
            .and_then(|p| p.as_object())
        {
            for (pk, pv) in props {
                if let Some(ty) = pv.get("type").and_then(|v| v.as_str()) {
                    ptypes.insert(pk.clone(), ty.to_string());
                }
            }
        }
        map.insert(name.to_string(), ptypes);
    }
    map
}

fn coerce_param_value(raw: &str, schema_type: Option<&str>) -> Value {
    let trimmed = raw.trim();
    match schema_type {
        Some("integer") => trimmed
            .parse::<i64>()
            .map(Value::from)
            .unwrap_or_else(|_| Value::String(raw.to_string())),
        Some("number") => trimmed
            .parse::<f64>()
            .ok()
            .and_then(serde_json::Number::from_f64)
            .map(Value::Number)
            .unwrap_or_else(|| Value::String(raw.to_string())),
        Some("boolean") => match trimmed.to_ascii_lowercase().as_str() {
            "true" => Value::Bool(true),
            "false" => Value::Bool(false),
            _ => Value::String(raw.to_string()),
        },
        Some("array") | Some("object") => {
            serde_json::from_str::<Value>(trimmed).unwrap_or_else(|_| Value::String(raw.to_string()))
        }
        Some("string") => Value::String(raw.to_string()),
        _ => {
            // Heuristic: if it's valid JSON object/array/bool/null/number, keep typed; else string
            if matches!(trimmed, "true" | "false" | "null")
                || (trimmed.starts_with('{') && trimmed.ends_with('}'))
                || (trimmed.starts_with('[') && trimmed.ends_with(']'))
            {
                serde_json::from_str::<Value>(trimmed)
                    .unwrap_or_else(|_| Value::String(raw.to_string()))
            } else {
                Value::String(raw.to_string())
            }
        }
    }
}

fn parse_single_tool_call(
    inner: &str,
    call_idx: usize,
    req_id: &str,
    param_types: &HashMap<String, HashMap<String, String>>,
) -> Option<OpenAiToolCall> {
    let trimmed = inner.trim();

    // Format 1: Qwen3.5 XML `<function=NAME> <parameter=K>V</parameter> </function>`
    if let Some(fn_start) = trimmed.find("<function=") {
        let after_eq = &trimmed[fn_start + "<function=".len()..];
        let gt = after_eq.find('>')?;
        let name = after_eq[..gt].trim().to_string();
        let body_start = &after_eq[gt + 1..];
        let body = body_start
            .rfind("</function>")
            .map(|end| &body_start[..end])
            .unwrap_or(body_start);

        let schema_for_fn = param_types.get(&name);
        let mut args_map = Map::new();
        let mut rest = body;
        while let Some(ps) = rest.find("<parameter=") {
            let after_peq = &rest[ps + "<parameter=".len()..];
            let Some(pgt) = after_peq.find('>') else {
                break;
            };
            let pname = after_peq[..pgt].trim().to_string();
            let val_region = &after_peq[pgt + 1..];
            let (raw_val, next_rest) = if let Some(pend) = val_region.find("</parameter>") {
                (&val_region[..pend], &val_region[pend + "</parameter>".len()..])
            } else {
                (val_region, "")
            };
            // Strip single template-inserted leading/trailing newline
            let cleaned = raw_val
                .strip_prefix("\r\n")
                .or_else(|| raw_val.strip_prefix('\n'))
                .unwrap_or(raw_val);
            let cleaned = cleaned
                .strip_suffix("\r\n")
                .or_else(|| cleaned.strip_suffix('\n'))
                .unwrap_or(cleaned);
            let expected_ty = schema_for_fn.and_then(|m| m.get(&pname)).map(|s| s.as_str());
            args_map.insert(pname, coerce_param_value(cleaned, expected_ty));
            rest = next_rest;
        }

        let arguments = serde_json::to_string(&Value::Object(args_map))
            .unwrap_or_else(|_| "{}".to_string());
        return Some(OpenAiToolCall {
            id: format!("call_{}_{}", req_id.replace('-', "_"), call_idx),
            call_type: "function".to_string(),
            function: OpenAiFunctionCall { name, arguments },
        });
    }

    // Format 2: Fallback JSON `{"name": "...", "arguments": {...}}` (optionally fenced)
    let json_cand = trimmed
        .strip_prefix("```json")
        .or_else(|| trimmed.strip_prefix("```"))
        .map(|s| s.trim_start())
        .and_then(|s| s.strip_suffix("```"))
        .map(|s| s.trim())
        .unwrap_or(trimmed);
    if let Ok(v) = serde_json::from_str::<Value>(json_cand) {
        if let Some(name) = v.get("name").and_then(|n| n.as_str()) {
            let args_val = v.get("arguments").cloned().unwrap_or_else(|| json!({}));
            let arguments = match args_val {
                Value::String(s) => s,
                other => serde_json::to_string(&other).unwrap_or_else(|_| "{}".to_string()),
            };
            return Some(OpenAiToolCall {
                id: format!("call_{}_{}", req_id.replace('-', "_"), call_idx),
                call_type: "function".to_string(),
                function: OpenAiFunctionCall {
                    name: name.to_string(),
                    arguments,
                },
            });
        }
    }

    None
}

struct ParsedAssistantOutput {
    reasoning_content: Option<String>,
    content: String,
    tool_calls: Vec<OpenAiToolCall>,
}

fn parse_assistant_output(
    raw: &str,
    prompt_opened_think: bool,
    parse_tools: bool,
    req_id: &str,
    param_types: &HashMap<String, HashMap<String, String>>,
) -> ParsedAssistantOutput {
    let (reasoning_content, visible) = if prompt_opened_think {
        if let Some(end_idx) = raw.find("</think>") {
            let r = raw[..end_idx].trim().to_string();
            let v = raw[end_idx + "</think>".len()..].trim_start_matches(['\r', '\n']);
            (if r.is_empty() { None } else { Some(r) }, v)
        } else {
            // Model stopped before closing </think>
            (Some(raw.trim().to_string()), "")
        }
    } else if let Some(rest) = raw.strip_prefix("<think>") {
        if let Some(end_idx) = rest.find("</think>") {
            let r = rest[..end_idx].trim().to_string();
            let v = rest[end_idx + "</think>".len()..].trim_start_matches(['\r', '\n']);
            (if r.is_empty() { None } else { Some(r) }, v)
        } else {
            (None, raw)
        }
    } else {
        (None, raw)
    };

    if !parse_tools || !visible.contains("<tool_call>") {
        return ParsedAssistantOutput {
            reasoning_content,
            content: visible.to_string(),
            tool_calls: Vec::new(),
        };
    }

    let mut content_parts = String::new();
    let mut tool_calls = Vec::new();
    let mut rest = visible;
    while let Some(ts) = rest.find("<tool_call>") {
        content_parts.push_str(&rest[..ts]);
        let after_open = &rest[ts + "<tool_call>".len()..];
        let (inner, next_rest) = if let Some(te) = after_open.find("</tool_call>") {
            (&after_open[..te], &after_open[te + "</tool_call>".len()..])
        } else {
            (after_open, "")
        };
        if let Some(tc) = parse_single_tool_call(inner, tool_calls.len(), req_id, param_types) {
            tool_calls.push(tc);
        } else {
            // Preserve malformed block as content
            content_parts.push_str("<tool_call>");
            content_parts.push_str(inner);
            if !next_rest.is_empty() {
                content_parts.push_str("</tool_call>");
            }
        }
        rest = next_rest;
    }
    content_parts.push_str(rest);

    ParsedAssistantOutput {
        reasoning_content,
        content: content_parts.trim().to_string(),
        tool_calls,
    }
}

// ============================================================================
// UTF-8 Safe Byte Decoder + Stop Sequence Filter
// ============================================================================

struct Utf8StreamBuffer {
    pending: Vec<u8>,
}

impl Utf8StreamBuffer {
    fn new() -> Self {
        Self {
            pending: Vec::with_capacity(16),
        }
    }

    fn push(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(valid) => {
                    out.push_str(valid);
                    self.pending.clear();
                    break;
                }
                Err(e) => {
                    let valid_up_to = e.valid_up_to();
                    if valid_up_to > 0 {
                        out.push_str(std::str::from_utf8(&self.pending[..valid_up_to]).unwrap());
                        self.pending.drain(..valid_up_to);
                    }
                    if let Some(invalid_len) = e.error_len() {
                        out.push('\u{FFFD}');
                        self.pending.drain(..invalid_len);
                    } else {
                        // Incomplete multi-byte UTF-8 sequence at end; wait for next token
                        break;
                    }
                }
            }
        }
        out
    }

    fn flush_lossy(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }
}

/// Checks if `buf` contains any stop sequence, or holds back the longest suffix that could
/// start a stop sequence so it never leaks to the caller.
struct StopFilter {
    stops: Vec<String>,
    max_len: usize,
    buf: String,
    stopped: bool,
}

impl StopFilter {
    fn new(stops: Vec<String>) -> Self {
        let max_len = stops.iter().map(|s| s.len()).max().unwrap_or(0);
        Self {
            stops,
            max_len,
            buf: String::new(),
            stopped: false,
        }
    }

    /// Push newly decoded text; returns safe text to emit and whether a stop sequence matched.
    fn push(&mut self, text: &str) -> (String, bool) {
        if self.stops.is_empty() {
            return (text.to_string(), false);
        }
        self.buf.push_str(text);

        // Find earliest stop sequence match
        let mut earliest: Option<usize> = None;
        for s in &self.stops {
            if let Some(pos) = self.buf.find(s.as_str()) {
                earliest = Some(match earliest {
                    Some(cur) => cur.min(pos),
                    None => pos,
                });
            }
        }
        if let Some(pos) = earliest {
            let emit = self.buf[..pos].to_string();
            self.buf.clear();
            self.stopped = true;
            return (emit, true);
        }

        // Hold back at most (max_len - 1) bytes (aligned to a UTF-8 char boundary)
        let keep = self.max_len.saturating_sub(1);
        if self.buf.len() <= keep {
            return (String::new(), false);
        }
        let mut split = self.buf.len() - keep;
        while split > 0 && !self.buf.is_char_boundary(split) {
            split -= 1;
        }
        let emit = self.buf[..split].to_string();
        self.buf.drain(..split);
        (emit, false)
    }

    fn flush(&mut self) -> String {
        std::mem::take(&mut self.buf)
    }
}

// ============================================================================
// Core Inference Engine (Shared by /v1/chat/completions & /v1/completions)
// ============================================================================

struct GenParams {
    max_tokens: usize,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    min_p: f32,
    presence_penalty: f32,
    seed: u64,
    stops: Vec<String>,
}

struct GenStats {
    prompt_tokens: usize,
    cached_tokens: usize,
    completion_tokens: usize,
    finish_reason: &'static str,
    prefill_ms: f64,
    decode_ms: f64,
    spec_tag: &'static str,
    spec_k: usize,
    spec_drafted: usize,
    spec_accepted: usize,
    spec_verify_calls: usize,
    spec_lookup_rounds: usize,
    ram_restore: Option<(usize, f64)>, // (tokens, H2D ms)
    ram_save_ms: f64,
}

fn load_image_from_url(
    vision: Option<&VisionEncoder>,
    hip: &HipContext,
    url: &str,
    max_pixels: usize,
) -> Result<EncodedImage, String> {
    let enc = vision.ok_or_else(|| {
        "Image provided, but server was started without --mmproj vision encoder".to_string()
    })?;
    if let Some(rest) = url.strip_prefix("data:") {
        let (_, b64_part) = rest
            .split_once(";base64,")
            .ok_or_else(|| "Only base64 data:image/...;base64,... URLs are supported".to_string())?;
        let cleaned: String = b64_part.chars().filter(|c| !c.is_whitespace()).collect();
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(&cleaned)
            .map_err(|e| format!("Invalid base64 image data: {e}"))?;
        enc.encode_image_bytes(hip, &bytes, max_pixels)
    } else if let Some(file_path) = url.strip_prefix("file://") {
        let p = file_path.trim_start_matches('/');
        enc.encode_image(hip, p, max_pixels)
    } else if !url.starts_with("http://") && !url.starts_with("https://") {
        enc.encode_image(hip, url, max_pixels)
    } else {
        Err("Remote http(s):// image URLs are not fetched directly; pass a data:image/...;base64,... URL".to_string())
    }
}

fn run_generation<F>(
    hip: &HipContext,
    model: &BonsaiModel,
    tok: &Tokenizer,
    state: &mut BonsaiState,
    cache: &mut PrefixCache,
    mut ram_cache: Option<&mut RamPrefixCache>, // None: disabled, or this is the side slot
    prompt_tokens: &[u32],
    sys_end: usize, // token length of the leading system+tools block (0 if none)
    encoded_imgs: &[EncodedImage],
    params: &GenParams,
    cfg: &ServerConfig,
    mut on_text: F,
) -> Result<GenStats, (u16, String)>
where
    F: FnMut(&str) -> bool, // returns false if client disconnected
{
    let has_images = !encoded_imgs.is_empty();

    // Expand vision tokens for all attached images in exact message order
    let mut prefill_positions: Vec<[i32; 3]> = Vec::new();
    let mut prefill_tokens: Vec<Option<u32>> = Vec::new();
    let mut prefill_vis_idx: Vec<(usize, usize)> = Vec::new(); // (img_idx, vis_tok_idx)
    let mut cur_mrope_pos: i32 = 0;
    let mut next_img_idx: usize = 0;

    for &tid in prompt_tokens {
        if tid == tok.image_pad_id && next_img_idx < encoded_imgs.len() {
            let img = &encoded_imgs[next_img_idx];
            let mut vidx = 0usize;
            for ty in 0..img.grid_h {
                for tx in 0..img.grid_w {
                    prefill_tokens.push(None);
                    prefill_vis_idx.push((next_img_idx, vidx));
                    prefill_positions.push([
                        cur_mrope_pos,
                        cur_mrope_pos + ty as i32,
                        cur_mrope_pos + tx as i32,
                    ]);
                    vidx += 1;
                }
            }
            cur_mrope_pos += img.grid_h.max(img.grid_w) as i32;
            next_img_idx += 1;
        } else {
            prefill_tokens.push(Some(tid));
            prefill_vis_idx.push((0, 0));
            prefill_positions.push([cur_mrope_pos, cur_mrope_pos, cur_mrope_pos]);
            cur_mrope_pos += 1;
        }
    }

    let n_prefill = prefill_tokens.len();
    if n_prefill == 0 {
        return Err((400, "Prompt tokenized to 0 tokens".to_string()));
    }
    if n_prefill + MAX_MTP_DRAFT + 2 >= state.max_ctx {
        return Err((
            400,
            format!(
                "Prompt length ({n_prefill} tokens) exceeds server context capacity ({}). Restart with a larger -c value.",
                state.max_ctx
            ),
        ));
    }

    let greedy = params.temperature <= 1e-6;
    let active_mtp = if model.mtp.is_some()
        && cfg.mtp_draft > 0
        && !state.gdn_snap_conv.is_empty()
    {
        cfg.mtp_draft
    } else {
        0
    };
    let active_lookup = if active_mtp == 0
        && cfg.lookup_draft > 0
        && !state.gdn_snap_conv.is_empty()
    {
        cfg.lookup_draft
    } else {
        0
    };
    let mut spec_drafted: usize = 0;
    let mut spec_accepted: usize = 0;
    let mut spec_verify_calls: usize = 0;
    let mut spec_lookup_rounds: usize = 0;

    // Check if we can reuse the in-place KV + GDN + MTP prefix cache (text-only continuation):
    //   1) Full match at `cache.tokens.len()` (prompt + previous assistant reply)
    //   2) Prompt-end checkpoint match at `cache.prompt_len` (when a client re-serializes
    //      assistant tool_calls / strips <think> / alters whitespace in the last reply,
    //      restoring the 157 MB prefill-end GDN checkpoint preserves the entire prompt KV!)
    let can_reuse_full = !has_images
        && !cache.tokens.is_empty()
        && prompt_tokens.len() > cache.tokens.len()
        && cache.tokens.len() == state.kv_pos
        && prompt_tokens[..cache.tokens.len()] == cache.tokens[..]
        && (active_mtp == 0 || (cache.mtp_active && state.mtp_kv_pos + cache.mtp_h_saved == state.kv_pos));

    let can_reuse_prompt = !can_reuse_full
        && !has_images
        && cache.has_prompt_ckpt
        && state.has_prompt_ckpt()
        && cache.prompt_len > 0
        && cache.prompt_len <= cache.tokens.len()
        && prompt_tokens.len() > cache.prompt_len
        && prompt_tokens[..cache.prompt_len] == cache.tokens[..cache.prompt_len]
        && (active_mtp == 0 || (cache.mtp_active && cache.prompt_mtp_kv_pos + 1 == cache.prompt_len));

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
            launch_embed_tokens(hip, model, tokens_dev.ptr(), dst_ptr, count)?;
        } else {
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
                        hip,
                        model,
                        tokens_dev.ptr(),
                        unsafe { (dst_ptr as *mut u8).add(run_start * N_EMBD * 4) as *mut _ },
                        run_toks.len(),
                    )?;
                } else {
                    let run_start = idx;
                    let (img_idx, vis_start) = prefill_vis_idx[range_start + idx];
                    while idx < count
                        && prefill_tokens[range_start + idx].is_none()
                        && prefill_vis_idx[range_start + idx].0 == img_idx
                        && prefill_vis_idx[range_start + idx].1 == vis_start + (idx - run_start)
                    {
                        idx += 1;
                    }
                    let n_vis = idx - run_start;
                    hip.copy_d2d(
                        unsafe { (dst_ptr as *mut u8).add(run_start * N_EMBD * 4) as *mut _ },
                        encoded_imgs[img_idx].embd_gpu.ptr_at(vis_start * N_EMBD * 4),
                        n_vis * N_EMBD * 4,
                    )?;
                }
            }
        }
        Ok(())
    };

    // Leading text tokens, the only part of a prompt that token IDs alone can identify.
    let text_tokens = match prompt_tokens.iter().position(|&t| has_images && t == tok.image_pad_id) {
        Some(p) => &prompt_tokens[..p],
        None => prompt_tokens,
    };
    let live_len = if can_reuse_full {
        cache.tokens.len()
    } else if can_reuse_prompt {
        cache.prompt_len
    } else {
        0
    };
    // A host-RAM checkpoint is used only when it reaches strictly deeper than the live GPU prefix.
    let ram_hit = ram_cache.as_deref().and_then(|rc| {
        rc.lookup(text_tokens, n_prefill)
            .filter(|&i| rc.entries[i].tokens.len() > live_len)
    });
    let mut ram_restore: Option<(usize, f64)> = None;
    let mut ram_save_ms = 0.0f64;

    let tp = Instant::now();
    let prefill_start: usize;
    let cached_count: usize;

    if let Some(i) = ram_hit {
        let entry = &mut ram_cache.as_deref_mut().unwrap().entries[i];
        let p = entry.tokens.len();
        prefill_start = p;
        cached_count = p;
        cache.clear();
        hip.sync().map_err(|e| (500, e))?;
        let tr = Instant::now();
        state
            .restore_host_ckpt(hip, &mut entry.blob, p)
            .map_err(|e| (500, e))?;
        ram_restore = Some((p, tr.elapsed().as_secs_f64() * 1000.0));
        if active_mtp > 0 {
            // Rebuild the last MTP KV rows, now that the token after the prefix is known
            let (a, b) = (p + 1 - CKPT_MTP_ROWS, p + 1);
            fill_prefill_embd(state.mtp_e.ptr(), &state.tokens_dev, a, b).map_err(|e| (500, e))?;
            let h_ptr = state.h_nextn.ptr();
            forward_mtp_step(hip, model, state, None, h_ptr, &prefill_positions[a..b], false, false)
                .map_err(|e| (500, e))?;
        }
    } else if can_reuse_full {
        prefill_start = cache.tokens.len();
        cached_count = prefill_start;
        if active_mtp > 0 && cache.mtp_h_saved > 0 {
            // Catch up the s = cache.mtp_h_saved pending trunk hidden states with their true next tokens
            // before prefilling the new suffix!
            let s = cache.mtp_h_saved;
            let mtp_base = state.mtp_kv_pos;
            let catchup_toks: Vec<u32> = (0..s)
                .map(|j| prompt_tokens[mtp_base + 1 + j])
                .collect();
            let catchup_pos: Vec<[i32; 3]> = (0..s)
                .map(|j| {
                    let p = (mtp_base + 1 + j) as i32;
                    [p, p, p]
                })
                .collect();
            let h_saved_ptr = state.mtp_h_saved.ptr();
            forward_mtp_step(
                hip,
                model,
                state,
                Some(&catchup_toks),
                h_saved_ptr,
                &catchup_pos,
                false,
                false,
            )
            .map_err(|e| (500, e))?;
        }
    } else if can_reuse_prompt {
        prefill_start = cache.prompt_len;
        cached_count = prefill_start;
        state.restore_gdn_prompt_checkpoint(hip).map_err(|e| (500, e))?;
        state.kv_pos = cache.prompt_len;
        state.mtp_kv_pos = cache.prompt_mtp_kv_pos;
        if active_mtp > 0 {
            let p = cache.prompt_len as i32;
            let catchup_tok = [prompt_tokens[cache.prompt_len]];
            let catchup_pos = [[p, p, p]];
            let h_prompt_ptr = state.mtp_h_prompt_saved.ptr();
            forward_mtp_step(
                hip,
                model,
                state,
                Some(&catchup_tok),
                h_prompt_ptr,
                &catchup_pos,
                false,
                false,
            )
            .map_err(|e| (500, e))?;
        }
    } else {
        if !has_images && cache.tokens.len() >= 512 && prompt_tokens.len() >= 512 {
            let common = cache
                .tokens
                .iter()
                .zip(prompt_tokens.iter())
                .take_while(|(a, b)| a == b)
                .count();
            eprintln!(
                "[server/cache] miss: matched {common}/{} cached tokens (prompt_ckpt={}, new_prompt={})",
                cache.tokens.len(),
                cache.prompt_len,
                prompt_tokens.len()
            );
        }
        prefill_start = 0;
        cached_count = 0;
        cache.clear();
        state.reset(hip).map_err(|e| (500, e))?;
    }

    let max_batch = state.max_batch;
    // Cold and RAM-restored prefills use aligned boundaries and no tiny chunks, so below 4096 tokens
    // (where Split-KV starts) the result does not depend on where they were split or resumed.
    // Continuations of the live GPU prefix have already been through the decode kernels, so their
    // state is never checkpointed.
    let canonical = prefill_start == 0 || ram_restore.is_some();
    let splits = match ram_cache.as_deref_mut() {
        Some(rc) => {
            rc.touch_path(text_tokens);
            let plan = if canonical {
                rc.plan_splits(text_tokens, n_prefill, prefill_start, sys_end)
            } else {
                Vec::new()
            };
            rc.remember(text_tokens);
            plan
        }
        None => Vec::new(),
    };

    // Prefill suffix [prefill_start .. n_prefill), ending a chunk exactly on each checkpoint position
    let mut start = prefill_start;
    let mut last_chunk_len = 0usize;
    while start < n_prefill {
        let next_split = splits.iter().copied().find(|&(p, _)| p > start);
        let target = next_split.map_or(n_prefill, |(p, _)| p);
        let mut end = (start + max_batch).min(target);
        if canonical && end < target && target - end < CANONICAL_MIN_CHUNK {
            end -= CANONICAL_MIN_CHUNK;
        }
        let ckpt_here = next_split.filter(|&(p, _)| p == end);
        let chunk_m = end - start;
        let is_last_chunk = end == n_prefill;
        last_chunk_len = chunk_m;

        let pos_flat: Vec<i32> = prefill_positions[start..end]
            .iter()
            .flat_map(|p| p.iter().copied())
            .collect();
        hip.upload_async(&state.pos_3d_dev, &pos_flat)
            .map_err(|e| (500, e))?;
        fill_prefill_embd(state.x.ptr(), &state.tokens_dev, start, end).map_err(|e| (500, e))?;

        let logits_cnt = if is_last_chunk { 1 } else { 0 };
        forward_trunk_from_x(hip, model, state, chunk_m, logits_cnt, false)
            .map_err(|e| (500, e))?;

        if active_mtp > 0 {
            let catchup_end = if is_last_chunk { end - 1 } else { end };
            if catchup_end > start {
                fill_prefill_embd(state.mtp_e.ptr(), &state.tokens_dev, start + 1, catchup_end + 1)
                    .map_err(|e| (500, e))?;
                let h_ptr = state.h_nextn.ptr();
                forward_mtp_step(
                    hip,
                    model,
                    state,
                    None,
                    h_ptr,
                    &prefill_positions[start + 1..catchup_end + 1],
                    false,
                    false,
                )
                .map_err(|e| (500, e))?;
            }
        }

        if let (Some((p, why)), Some(rc)) = (ckpt_here, ram_cache.as_deref_mut()) {
            let h_ptr = state.h_nextn.ptr_at((chunk_m - CKPT_MTP_ROWS) * N_EMBD * 4);
            ram_save_ms += rc.save(hip, state, &prompt_tokens[..p], h_ptr, why).unwrap_or(0.0);
        }

        start = end;
    }

    // Update prefix cache with prefilled text tokens
    if !has_images {
        cache.tokens.clear();
        cache.tokens.extend_from_slice(prompt_tokens);
        cache.mtp_active = active_mtp > 0;
        cache.mtp_h_saved = if active_mtp > 0 { 1 } else { 0 };
    } else {
        cache.clear();
    }

    let mut sampler = Sampler::new(SamplerConfig {
        temperature: params.temperature,
        top_k: params.top_k,
        top_p: params.top_p,
        min_p: params.min_p,
        presence_penalty: params.presence_penalty,
        seed: params.seed,
    });
    let use_gpu_topk = sampler.supports_gpu_topk();
    state.reset_presence_bitmap(hip).map_err(|e| (500, e))?;
    if !greedy && use_gpu_topk {
        let sp0 = SamplingParamsDev::from_config(&sampler.cfg, 0);
        state
            .upload_sampling_params(hip, &sp0)
            .map_err(|e| (500, e))?;
    }

    let mut next_tok = if greedy {
        argmax_logits_gpu(hip, state, 1).map_err(|e| (500, e))?[0]
    } else if use_gpu_topk {
        topk32_logits_gpu(hip, state, 1).map_err(|e| (500, e))?;
        let (vals, ids) = state.topk_row(0);
        sampler.sample_from_topk(vals, ids)
    } else {
        hip.download(&mut state.host_logits, &state.logits)
            .map_err(|e| (500, e))?;
        sampler.sample(&state.host_logits)
    };
    sampler.mark_present(next_tok);
    if !greedy && params.presence_penalty != 0.0 {
        state
            .commit_presence_tokens(hip, &[next_tok])
            .map_err(|e| (500, e))?;
    }
    let prefill_ms = tp.elapsed().as_secs_f64() * 1000.0;

    if active_mtp > 0 {
        hip.copy_d2d(
            state.mtp_h_saved.ptr(),
            state.h_nextn.ptr_at((last_chunk_len - 1) * N_EMBD * 4),
            N_EMBD * 4,
        )
        .map_err(|e| (500, e))?;
    }

    // Save prefill-end GDN + MTP checkpoint so subsequent turns still reuse the entire
    // prefilled prompt KV even if the client re-renders assistant tool_calls or trims whitespace.
    if !has_images && state.has_prompt_ckpt() {
        state.save_gdn_prompt_checkpoint(hip).map_err(|e| (500, e))?;
        if active_mtp > 0 {
            hip.copy_d2d(
                state.mtp_h_prompt_saved.ptr(),
                state.mtp_h_saved.ptr(),
                N_EMBD * 4,
            )
            .map_err(|e| (500, e))?;
        }
        cache.prompt_len = prompt_tokens.len();
        cache.prompt_mtp_kv_pos = state.mtp_kv_pos;
        cache.has_prompt_ckpt = true;
    } else {
        cache.prompt_len = 0;
        cache.prompt_mtp_kv_pos = 0;
        cache.has_prompt_ckpt = false;
    }

    let mut utf8_buf = Utf8StreamBuffer::new();
    let mut stop_filter = StopFilter::new(params.stops.clone());
    let mut generated_tokens = 0usize;
    let mut finish_reason: &'static str = "stop";
    let mut disconnected = false;

    let mut emit_tid = |tid: u32, gen_cnt: &mut usize| -> bool {
        if tok.is_stop_token(tid) {
            return false;
        }
        *gen_cnt += 1;
        let raw_bytes = tok.decode_token_bytes(tid);
        let text = utf8_buf.push(&raw_bytes);
        if !text.is_empty() {
            let (safe, matched_stop) = stop_filter.push(&text);
            if !safe.is_empty() && !on_text(&safe) {
                disconnected = true;
                return false;
            }
            if matched_stop {
                return false;
            }
        }
        true
    };

    let td = Instant::now();
    if params.max_tokens == 0 {
        finish_reason = "length";
    } else if !emit_tid(next_tok, &mut generated_tokens) {
        finish_reason = "stop";
    } else {
        let mut pending_mtp_toks: Vec<u32> = vec![next_tok];
        let mut pending_mtp_pos: Vec<[i32; 3]> = vec![[cur_mrope_pos, cur_mrope_pos, cur_mrope_pos]];
        let mut lookup_hist: Vec<u32> = if active_lookup > 0 || active_mtp > 0 {
            prompt_tokens.to_vec()
        } else {
            Vec::new()
        };
        let mut lookup_cooldown: usize = 0;

        loop {
            if generated_tokens >= params.max_tokens {
                finish_reason = "length";
                break;
            }
            let max_step_draft = if active_mtp > 0 {
                MAX_MTP_DRAFT
            } else {
                active_lookup
            };
            if state.kv_pos + max_step_draft + 1 >= state.max_ctx {
                finish_reason = "length";
                break;
            }

            if active_mtp == 0 && active_lookup == 0 {
                let pos = [cur_mrope_pos, cur_mrope_pos, cur_mrope_pos];
                let maybe_id = decode_step_m1(
                    hip,
                    model,
                    state,
                    next_tok,
                    pos,
                    greedy,
                    use_gpu_topk,
                    cfg.use_graph,
                )
                .map_err(|e| (500, e))?;
                if !has_images {
                    cache.tokens.push(next_tok);
                }
                cur_mrope_pos += 1;

                next_tok = if let Some(id) = maybe_id {
                    id
                } else if use_gpu_topk {
                    let (vals, ids) = state.topk_row(0);
                    sampler.sample_from_topk(vals, ids)
                } else {
                    hip.download(&mut state.host_logits, &state.logits)
                        .map_err(|e| (500, e))?;
                    sampler.sample(&state.host_logits)
                };
                sampler.mark_present(next_tok);
                if !greedy && params.presence_penalty != 0.0 {
                    state
                        .commit_presence_tokens(hip, &[next_tok])
                        .map_err(|e| (500, e))?;
                }

                if !emit_tid(next_tok, &mut generated_tokens) {
                    finish_reason = "stop";
                    break;
                }
            } else if active_lookup > 0 {
                let drafts = draft_prompt_lookup(&lookup_hist, next_tok, active_lookup, |t| {
                    tok.is_stop_token(t)
                });
                if drafts.is_empty() {
                    let pos = [cur_mrope_pos, cur_mrope_pos, cur_mrope_pos];
                    let maybe_id = decode_step_m1(
                        hip,
                        model,
                        state,
                        next_tok,
                        pos,
                        greedy,
                        use_gpu_topk,
                        cfg.use_graph,
                    )
                    .map_err(|e| (500, e))?;
                    if !has_images {
                        cache.tokens.push(next_tok);
                    }
                    lookup_hist.push(next_tok);
                    cur_mrope_pos += 1;
                    next_tok = if let Some(id) = maybe_id {
                        id
                    } else if use_gpu_topk {
                        let (vals, ids) = state.topk_row(0);
                        sampler.sample_from_topk(vals, ids)
                    } else {
                        hip.download(&mut state.host_logits, &state.logits)
                            .map_err(|e| (500, e))?;
                        sampler.sample(&state.host_logits)
                    };
                    if !emit_tid(next_tok, &mut generated_tokens) {
                        finish_reason = "stop";
                        break;
                    }
                } else {
                    let k_draft = drafts.len();
                    let m_verify = 1 + k_draft;
                    spec_drafted += k_draft;
                    spec_verify_calls += 1;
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
                        hip,
                        model,
                        state,
                        &verify_toks,
                        &verify_pos,
                        greedy,
                        use_gpu_topk,
                        cfg.use_graph,
                    )
                    .map_err(|e| (500, e))?;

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
                        )
                        .map_err(|e| (500, e))?;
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
                    spec_accepted += n_acc;

                    let mut stopped = false;
                    let mut n_commit = 0usize;
                    for j in 0..n_acc {
                        if generated_tokens >= params.max_tokens {
                            finish_reason = "length";
                            stopped = true;
                            break;
                        }
                        if !emit_tid(drafts[j], &mut generated_tokens) {
                            finish_reason = "stop";
                            stopped = true;
                            break;
                        }
                        n_commit += 1;
                    }
                    if !stopped {
                        if generated_tokens >= params.max_tokens {
                            finish_reason = "length";
                            stopped = true;
                        } else if !emit_tid(bonus_tok, &mut generated_tokens) {
                            finish_reason = "stop";
                            stopped = true;
                        }
                    }

                    if n_commit < k_draft {
                        state.kv_pos = kv_before + 1 + n_commit;
                    }
                    state
                        .finish_verify_gdn(hip, model, k_draft, n_commit, cfg.use_graph)
                        .map_err(|e| (500, e))?;

                    if !has_images {
                        cache.tokens.push(next_tok);
                        for j in 0..n_commit {
                            cache.tokens.push(drafts[j]);
                        }
                    }
                    lookup_hist.push(next_tok);
                    for j in 0..n_commit {
                        lookup_hist.push(drafts[j]);
                    }

                    cur_mrope_pos += (1 + n_commit) as i32;
                    next_tok = bonus_tok;

                    if stopped {
                        break;
                    }
                }
            } else {
                let mtp_kv_base = state.mtp_kv_pos;
                let n_lead = pending_mtp_toks.len();

                // Hybrid Prompt-Lookup + MTP drafting (greedy mode only):
                // In greedy mode, exact 4-gram prompt lookup drafts up to 4 copied tokens in ~10 us
                // with a ~0.08 ms KV-only blk.64 catch-up. At temp > 0, keep stochastic blk.64 MTP
                // so Leviathan acceptance uses min(1, p/q) rather than deterministic p(d).
                let eff_max_m = cfg.max_verify_m.clamp(active_mtp + 1, MAX_MTP_DRAFT + 1);
                let avail_k = (eff_max_m - 1).min(state.max_ctx.saturating_sub(state.kv_pos + 2));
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
                        hip,
                        model,
                        state,
                        Some(&pending_mtp_toks),
                        h_saved_ptr,
                        &pending_mtp_pos,
                        false,
                        false,
                    )
                    .map_err(|e| (500, e))?;
                    drafts = hybrid_drafts;
                    spec_lookup_rounds += 1;
                } else if active_mtp == 3 && (greedy || use_gpu_topk) {
                    // Two-Stage Static Chained Draft HIP Graphs (1 host sync for Stage 1 base 3 drafts,
                    // optional 1 host sync for Stage 2 +1/+2/+3 confidence-gated extension!)
                    let sp_dev = if greedy {
                        None
                    } else {
                        let ctr = sampler.next_philox_counter();
                        Some(SamplingParamsDev::from_config(&sampler.cfg, ctr))
                    };
                    let s1 = mtp_draft_stage1(
                        hip,
                        model,
                        state,
                        &pending_mtp_toks,
                        &pending_mtp_pos,
                        greedy,
                        sp_dev.as_ref(),
                        cfg.use_graph,
                    )
                    .map_err(|e| (500, e))?;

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
                        let avail_after_3 = state
                            .max_ctx
                            .saturating_sub(state.kv_pos + 5)
                            .min(state.max_ctx.saturating_sub(state.mtp_kv_pos));
                        let ext = choose_stage2_ext(eff_max_m, avail_after_3, cum_p3);
                        if ext > 0 {
                            let s2 = mtp_draft_stage2(
                                hip,
                                model,
                                state,
                                ext,
                                greedy,
                                cfg.use_graph,
                            )
                            .map_err(|e| (500, e))?;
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
                        hip,
                        model,
                        state,
                        Some(&pending_mtp_toks),
                        h_saved_ptr,
                        &pending_mtp_pos,
                        true,
                        use_gpu_topk,
                    )
                    .map_err(|e| (500, e))?;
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
                        hip.download(&mut state.host_logits, &state.logits)
                            .map_err(|e| (500, e))?;
                        let (d, qp) = sampler.sample_with_probs_with_spec(&state.host_logits, &[]);
                        let p0 = qp.iter().find(|&&(id, _)| id == d).map(|&(_, p)| p).unwrap_or(0.0);
                        cum_p *= p0;
                        draft_probs.push(qp);
                        d
                    };
                    drafts.push(d0);

                    let max_chain = if !greedy
                        && active_mtp == 3
                        && state.kv_pos + eff_max_m < state.max_ctx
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
                            hip,
                            model,
                            state,
                            Some(&[last_draft]),
                            h_out_ptr,
                            &[[chain_pos, chain_pos, chain_pos]],
                            true,
                            use_gpu_topk,
                        )
                        .map_err(|e| (500, e))?;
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
                            hip.download(&mut state.host_logits, &state.logits)
                                .map_err(|e| (500, e))?;
                            let (d, qp) =
                                sampler.sample_with_probs_with_spec(&state.host_logits, &drafts);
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
                spec_drafted += k_draft;
                spec_verify_calls += 1;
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
                    hip,
                    model,
                    state,
                    &verify_toks,
                    &verify_pos,
                    greedy,
                    use_gpu_topk,
                    cfg.use_graph,
                )
                .map_err(|e| (500, e))?;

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
                    )
                    .map_err(|e| (500, e))?;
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
                spec_accepted += n_acc;
                if used_lookup && n_acc == 0 {
                    lookup_cooldown = 2;
                }

                let mut stopped = false;
                let mut n_commit = 0usize;
                for j in 0..n_acc {
                    if generated_tokens >= params.max_tokens {
                        finish_reason = "length";
                        stopped = true;
                        break;
                    }
                    if !emit_tid(drafts[j], &mut generated_tokens) {
                        finish_reason = "stop";
                        stopped = true;
                        break;
                    }
                    n_commit += 1;
                }
                if !stopped {
                    if generated_tokens >= params.max_tokens {
                        finish_reason = "length";
                        stopped = true;
                    } else if !emit_tid(bonus_tok, &mut generated_tokens) {
                        finish_reason = "stop";
                        stopped = true;
                    }
                }

                // Commit ONLY actually accepted/emitted tokens to presence bitmap (rejected drafts untouched!)
                if !greedy && params.presence_penalty != 0.0 {
                    let mut newly_committed = Vec::with_capacity(n_commit + 1);
                    for j in 0..n_commit {
                        sampler.mark_present(drafts[j]);
                        newly_committed.push(drafts[j]);
                    }
                    if !stopped {
                        sampler.mark_present(bonus_tok);
                        newly_committed.push(bonus_tok);
                    }
                    state
                        .commit_presence_tokens(hip, &newly_committed)
                        .map_err(|e| (500, e))?;
                }

                if n_commit < k_draft {
                    state.kv_pos = kv_before + 1 + n_commit;
                }
                state
                    .finish_verify_gdn(hip, model, k_draft, n_commit, cfg.use_graph)
                    .map_err(|e| (500, e))?;
                state.mtp_kv_pos = mtp_kv_base + n_lead;

                // Record committed trunk tokens & saved MTP hidden states (only actually emitted
                // drafts so prefix cache stays aligned even on mid-batch max_tokens/stop cutoffs)
                if !has_images {
                    cache.tokens.push(next_tok);
                    for j in 0..n_commit {
                        cache.tokens.push(drafts[j]);
                    }
                    cache.mtp_h_saved = n_commit + 1;
                }
                lookup_hist.push(next_tok);
                for j in 0..n_commit {
                    lookup_hist.push(drafts[j]);
                }

                pending_mtp_toks.clear();
                pending_mtp_pos.clear();
                for j in 0..n_commit {
                    pending_mtp_toks.push(drafts[j]);
                    let p = cur_mrope_pos + 1 + j as i32;
                    pending_mtp_pos.push([p, p, p]);
                }
                pending_mtp_toks.push(bonus_tok);
                let p_last = cur_mrope_pos + 1 + n_commit as i32;
                pending_mtp_pos.push([p_last, p_last, p_last]);

                hip.copy_d2d(
                    state.mtp_h_saved.ptr(),
                    state.h_nextn.ptr(),
                    (n_commit + 1) * N_EMBD * 4,
                )
                .map_err(|e| (500, e))?;

                cur_mrope_pos += (1 + n_commit) as i32;
                next_tok = bonus_tok;

                if stopped {
                    break;
                }
            }
        }
    }

    // Flush any remaining buffered UTF-8 / non-matching stop lookbehind bytes
    if !disconnected && !stop_filter.stopped {
        let rem_utf8 = utf8_buf.flush_lossy();
        if !rem_utf8.is_empty() {
            let (safe, matched) = stop_filter.push(&rem_utf8);
            if !safe.is_empty() {
                let _ = on_text(&safe);
            }
            if matched {
                finish_reason = "stop";
            }
        }
        if !stop_filter.stopped {
            let rem_stop = stop_filter.flush();
            if !rem_stop.is_empty() {
                let _ = on_text(&rem_stop);
            }
        }
    }

    let decode_ms = td.elapsed().as_secs_f64() * 1000.0;

    Ok(GenStats {
        prompt_tokens: n_prefill,
        cached_tokens: cached_count,
        completion_tokens: generated_tokens,
        finish_reason,
        prefill_ms,
        decode_ms,
        spec_tag: if active_mtp > 0 {
            "mtp"
        } else if active_lookup > 0 {
            "lookup"
        } else {
            ""
        },
        spec_k: if active_mtp > 0 { active_mtp } else { active_lookup },
        spec_drafted,
        spec_accepted,
        spec_verify_calls,
        spec_lookup_rounds,
        ram_restore,
        ram_save_ms,
    })
}

// ============================================================================
// Endpoint Handlers
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn handle_chat_completions(
    stream: &mut TcpStream,
    body: &[u8],
    id: &str,
    hip: &HipContext,
    model: &BonsaiModel,
    tok: &Tokenizer,
    vision: Option<&VisionEncoder>,
    state: &mut BonsaiState,
    cache: &mut PrefixCache,
    ram_cache: &mut Option<RamPrefixCache>,
    short_slot: &mut Option<(BonsaiState, PrefixCache)>,
    cfg: &ServerConfig,
) -> Result<(), (u16, String)> {
    let req: ChatCompletionsReq = serde_json::from_slice(body)
        .map_err(|e| (400, format!("Invalid JSON body: {e}")))?;
    let model_name = req.model.unwrap_or_else(|| MODEL_ID.to_string());
    let enable_thinking = req
        .chat_template_kwargs
        .as_ref()
        .and_then(|k| k.enable_thinking)
        .or(req.enable_thinking)
        .unwrap_or(cfg.default_thinking);

    let rendered = render_qwen35_chat(
        &req.messages,
        req.tools.as_deref(),
        enable_thinking,
        req.reasoning_effort.as_deref(),
    )
    .map_err(|e| (400, e))?;

    let mut encoded_imgs: Vec<EncodedImage> = Vec::with_capacity(rendered.image_sources.len());
    for url in &rendered.image_sources {
        encoded_imgs.push(
            load_image_from_url(vision, hip, url, cfg.max_pixels).map_err(|e| (400, e))?,
        );
    }
    let has_images = !encoded_imgs.is_empty();

    let (prompt_tokens, sys_end) =
        encode_with_system_boundary(tok, &rendered.prompt_text, rendered.system_block_bytes);
    let extra_vis: usize = encoded_imgs
        .iter()
        .map(|img| img.n_vis_tokens.saturating_sub(1))
        .sum();
    let est_prefill = prompt_tokens.len() + extra_vis;
    if est_prefill == 0 {
        return Err((400, "Prompt tokenized to 0 tokens".to_string()));
    }
    if est_prefill + MAX_MTP_DRAFT + 2 >= state.max_ctx {
        return Err((
            400,
            format!(
                "Prompt length ({est_prefill} tokens) exceeds server context capacity ({}). Restart with a larger -c value.",
                state.max_ctx
            ),
        ));
    }
    let max_tokens = req
        .max_completion_tokens
        .or(req.max_tokens)
        .unwrap_or(cfg.default_max_tokens);
    let params = GenParams {
        max_tokens,
        temperature: req.temperature.unwrap_or(cfg.default_temp),
        top_k: req.top_k.unwrap_or(cfg.default_top_k),
        top_p: req.top_p.unwrap_or(cfg.default_top_p),
        min_p: req.min_p.unwrap_or(cfg.default_min_p),
        presence_penalty: req
            .presence_penalty
            .unwrap_or(cfg.default_presence_penalty),
        seed: req.seed.unwrap_or(cfg.default_seed),
        stops: req.stop.map(|s| s.into_vec()).unwrap_or_default(),
    };

    let has_tools = req.tools.as_ref().map(|t| !t.is_empty()).unwrap_or(false);
    let param_types = build_tool_param_types(req.tools.as_deref());
    let created = unix_timestamp();

    // Protect the primary long-context KV + GDN + MTP prefix cache from short unrelated
    // background utility requests (e.g. chat UI title generation or follow-up suggestions)
    // by routing them onto a lazy-allocated ctx=2048 side slot (~0.47 GB VRAM).
    let matches_primary = !has_images
        && !cache.tokens.is_empty()
        && ((prompt_tokens.len() > cache.tokens.len()
            && cache.tokens.len() == state.kv_pos
            && prompt_tokens[..cache.tokens.len()] == cache.tokens[..])
            || (cache.has_prompt_ckpt
                && cache.prompt_len > 0
                && cache.prompt_len <= cache.tokens.len()
                && prompt_tokens.len() > cache.prompt_len
                && prompt_tokens[..cache.prompt_len] == cache.tokens[..cache.prompt_len]));
    let want_side_slot = !has_images
        && !matches_primary
        && prompt_tokens.len() <= 1536
        && !has_tools
        && ((cache.last_was_stream && !req.stream && cache.tokens.len() >= 200)
            || (cache.tokens.len() >= 2048 && (!req.stream || cache.last_had_tools)));

    let mut use_side_slot = false;
    if want_side_slot {
        if short_slot.is_none() {
            let has_vram = hip
                .mem_info()
                .map(|(free, _)| free >= 550_000_000)
                .unwrap_or(false);
            if has_vram {
                match BonsaiState::new(hip, 2048, 256, false, false, cfg.fp32_ssm, false) {
                    Ok(s) => {
                        if let Ok((free, total)) = hip.mem_info() {
                            eprintln!(
                                "[state] Allocated short-context side slot (ctx=2048) to protect primary prefix cache (VRAM used: {:.2} GB, free: {:.2} GB)",
                                (total - free) as f64 / 1e9,
                                free as f64 / 1e9
                            );
                        }
                        *short_slot = Some((s, PrefixCache::empty()));
                    }
                    Err(e) => {
                        eprintln!("[state] Short-context side slot allocation skipped: {e}");
                    }
                }
            }
        }
        if short_slot.is_some() {
            use_side_slot = true;
        }
    }

    let (active_state, active_cache, active_ram, log_kind) = if use_side_slot {
        let (ss, sc) = short_slot.as_mut().unwrap();
        (ss, sc, None, "chat:side") // the side slot never sees the host-RAM cache
    } else {
        (state, cache, ram_cache.as_mut(), "chat")
    };

    if !req.stream {
        let mut full_raw = String::new();
        let stats = run_generation(
            hip,
            model,
            tok,
            active_state,
            active_cache,
            active_ram,
            &prompt_tokens,
            sys_end,
            &encoded_imgs,
            &params,
            cfg,
            |piece| {
                full_raw.push_str(piece);
                true
            },
        )?;
        if !has_images {
            active_cache.last_was_stream = false;
            active_cache.last_had_tools = has_tools;
        }

        let parsed = parse_assistant_output(
            &full_raw,
            rendered.enable_thinking,
            has_tools,
            id,
            &param_types,
        );
        let finish_reason = if !parsed.tool_calls.is_empty() {
            "tool_calls"
        } else {
            stats.finish_reason
        };

        let mut msg = Map::new();
        msg.insert("role".to_string(), Value::String("assistant".to_string()));
        if parsed.content.is_empty() && !parsed.tool_calls.is_empty() {
            msg.insert("content".to_string(), Value::Null);
        } else {
            msg.insert("content".to_string(), Value::String(parsed.content));
        }
        if let Some(rc) = parsed.reasoning_content {
            msg.insert("reasoning_content".to_string(), Value::String(rc));
        }
        if !parsed.tool_calls.is_empty() {
            msg.insert(
                "tool_calls".to_string(),
                serde_json::to_value(&parsed.tool_calls).unwrap_or(Value::Array(Vec::new())),
            );
        }

        let logged_tcs: Vec<(String, String)> = parsed
            .tool_calls
            .iter()
            .map(|tc| (tc.function.name.clone(), tc.function.arguments.clone()))
            .collect();
        let n_tools = req.tools.as_ref().map(|t| t.len()).unwrap_or(0);
        let resp = json!({
            "id": id,
            "object": "chat.completion",
            "created": created,
            "model": model_name,
            "choices": [{
                "index": 0,
                "message": Value::Object(msg),
                "finish_reason": finish_reason
            }],
            "usage": {
                "prompt_tokens": stats.prompt_tokens,
                "completion_tokens": stats.completion_tokens,
                "total_tokens": stats.prompt_tokens + stats.completion_tokens,
                "prompt_tokens_details": {
                    "cached_tokens": stats.cached_tokens
                }
            }
        });
        log_request(log_kind, &stats, false, finish_reason, n_tools, &logged_tcs);
        let _ = write_json_response(stream, 200, &resp);
        return Ok(());
    }

    // Streaming SSE response
    write_sse_headers(stream).map_err(|e| (500, format!("write SSE headers: {e}")))?;

    // Send initial role chunk
    let role_chunk = json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model_name,
        "choices": [{
            "index": 0,
            "delta": { "role": "assistant" },
            "finish_reason": Value::Null
        }]
    });
    if write_sse_data(stream, &role_chunk).is_err() {
        return Ok(());
    }

    enum StreamPhase {
        Thinking,
        Content,
        ToolCall,
    }
    let mut phase = if rendered.enable_thinking {
        StreamPhase::Thinking
    } else {
        StreamPhase::Content
    };
    let mut pending = String::new();
    let mut tool_call_idx = 0usize;
    let mut emitted_tool_calls = false;
    let mut logged_tcs: Vec<(String, String)> = Vec::new();
    let mut write_ok = true;
    let n_tools = req.tools.as_ref().map(|t| t.len()).unwrap_or(0);

    let emit_delta = |stream: &mut TcpStream, delta: Value| -> bool {
        let chunk = json!({
            "id": id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_name,
            "choices": [{
                "index": 0,
                "delta": delta,
                "finish_reason": Value::Null
            }]
        });
        write_sse_data(stream, &chunk).is_ok()
    };

    // Standard OpenAI 2-chunk streaming tool_call emission:
    //   1) Header chunk: index, id, type="function", function={name, arguments:""}
    //   2) Arguments chunk: index, function={arguments: "{...}"}
    let emit_tool_call = |stream: &mut TcpStream, idx: usize, tc: &OpenAiToolCall| -> bool {
        let hdr = json!({
            "tool_calls": [{
                "index": idx,
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.function.name,
                    "arguments": ""
                }
            }]
        });
        if !emit_delta(stream, hdr) {
            return false;
        }
        let args_delta = json!({
            "tool_calls": [{
                "index": idx,
                "function": {
                    "arguments": tc.function.arguments
                }
            }]
        });
        emit_delta(stream, args_delta)
    };

    let stats = run_generation(
        hip,
        model,
        tok,
        active_state,
        active_cache,
        active_ram,
        &prompt_tokens,
        sys_end,
        &encoded_imgs,
        &params,
        cfg,
        |piece| {
            pending.push_str(piece);
            loop {
                match phase {
                    StreamPhase::Thinking => {
                        const END_TAG: &str = "</think>";
                        if let Some(pos) = pending.find(END_TAG) {
                            let before = &pending[..pos];
                            if !before.is_empty()
                                && !emit_delta(stream, json!({ "reasoning_content": before }))
                            {
                                write_ok = false;
                                return false;
                            }
                            let rest = pending[pos + END_TAG.len()..]
                                .trim_start_matches(['\r', '\n'])
                                .to_string();
                            pending = rest;
                            phase = StreamPhase::Content;
                            continue;
                        }
                        // Hold back up to END_TAG.len() - 1 bytes
                        let keep = END_TAG.len() - 1;
                        if pending.len() > keep {
                            let mut split = pending.len() - keep;
                            while split > 0 && !pending.is_char_boundary(split) {
                                split -= 1;
                            }
                            if split > 0 {
                                let out = pending[..split].to_string();
                                pending.drain(..split);
                                if !emit_delta(stream, json!({ "reasoning_content": out })) {
                                    write_ok = false;
                                    return false;
                                }
                            }
                        }
                        break;
                    }
                    StreamPhase::Content => {
                        if !has_tools {
                            if !pending.is_empty() {
                                let out = std::mem::take(&mut pending);
                                if !emit_delta(stream, json!({ "content": out })) {
                                    write_ok = false;
                                    return false;
                                }
                            }
                            break;
                        }
                        const TC_OPEN: &str = "<tool_call>";
                        if emitted_tool_calls {
                            // After a tool call has been emitted, allow only whitespace or
                            // additional parallel `<tool_call>` blocks; stop cleanly on trailing prose.
                            let trimmed_ws = pending.trim_start();
                            if trimmed_ws.len() != pending.len() {
                                pending = trimmed_ws.to_string();
                            }
                            if pending.is_empty() {
                                break;
                            }
                            if pending.starts_with(TC_OPEN) {
                                pending = pending[TC_OPEN.len()..].to_string();
                                phase = StreamPhase::ToolCall;
                                continue;
                            }
                            if TC_OPEN.starts_with(&pending) {
                                break;
                            }
                            pending.clear();
                            return false;
                        }
                        if let Some(pos) = pending.find(TC_OPEN) {
                            let before = &pending[..pos];
                            if !before.is_empty()
                                && !emit_delta(stream, json!({ "content": before }))
                            {
                                write_ok = false;
                                return false;
                            }
                            pending = pending[pos + TC_OPEN.len()..].to_string();
                            phase = StreamPhase::ToolCall;
                            continue;
                        }
                        let keep = TC_OPEN.len() - 1;
                        if pending.len() > keep {
                            let mut split = pending.len() - keep;
                            while split > 0 && !pending.is_char_boundary(split) {
                                split -= 1;
                            }
                            if split > 0 {
                                let out = pending[..split].to_string();
                                pending.drain(..split);
                                if !emit_delta(stream, json!({ "content": out })) {
                                    write_ok = false;
                                    return false;
                                }
                            }
                        }
                        break;
                    }
                    StreamPhase::ToolCall => {
                        const TC_CLOSE: &str = "</tool_call>";
                        if let Some(pos) = pending.find(TC_CLOSE) {
                            let inner = pending[..pos].to_string();
                            pending = pending[pos + TC_CLOSE.len()..].to_string();
                            if let Some(tc) =
                                parse_single_tool_call(&inner, tool_call_idx, id, &param_types)
                            {
                                let idx = tool_call_idx;
                                tool_call_idx += 1;
                                emitted_tool_calls = true;
                                logged_tcs.push((
                                    tc.function.name.clone(),
                                    tc.function.arguments.clone(),
                                ));
                                if !emit_tool_call(stream, idx, &tc) {
                                    write_ok = false;
                                    return false;
                                }
                            } else {
                                let raw_fallback = format!("<tool_call>{inner}</tool_call>");
                                if !emit_delta(stream, json!({ "content": raw_fallback })) {
                                    write_ok = false;
                                    return false;
                                }
                            }
                            phase = StreamPhase::Content;
                            continue;
                        }
                        break;
                    }
                }
            }
            true
        },
    )?;

    // Flush any tail remaining in `pending`
    if write_ok && !pending.is_empty() {
        match phase {
            StreamPhase::Thinking => {
                let _ = emit_delta(stream, json!({ "reasoning_content": pending }));
            }
            StreamPhase::Content => {
                if !emitted_tool_calls {
                    let _ = emit_delta(stream, json!({ "content": pending }));
                }
            }
            StreamPhase::ToolCall => {
                if let Some(tc) =
                    parse_single_tool_call(&pending, tool_call_idx, id, &param_types)
                {
                    let idx = tool_call_idx;
                    emitted_tool_calls = true;
                    logged_tcs.push((tc.function.name.clone(), tc.function.arguments.clone()));
                    let _ = emit_tool_call(stream, idx, &tc);
                } else {
                    let raw_fallback = format!("<tool_call>{pending}");
                    let _ = emit_delta(stream, json!({ "content": raw_fallback }));
                }
            }
        }
    }

    let final_finish_reason = if emitted_tool_calls {
        "tool_calls"
    } else {
        stats.finish_reason
    };

    if write_ok {
        let end_chunk = json!({
            "id": id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_name,
            "choices": [{
                "index": 0,
                "delta": {},
                "finish_reason": final_finish_reason
            }]
        });
        let _ = write_sse_data(stream, &end_chunk);

        if req
            .stream_options
            .as_ref()
            .map(|o| o.include_usage)
            .unwrap_or(false)
        {
            let usage_chunk = json!({
                "id": id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [],
                "usage": {
                    "prompt_tokens": stats.prompt_tokens,
                    "completion_tokens": stats.completion_tokens,
                    "total_tokens": stats.prompt_tokens + stats.completion_tokens,
                    "prompt_tokens_details": {
                        "cached_tokens": stats.cached_tokens
                    }
                }
            });
            let _ = write_sse_data(stream, &usage_chunk);
        }
        let _ = write_sse_done(stream);
    }

    if !has_images {
        active_cache.last_was_stream = true;
        active_cache.last_had_tools = has_tools;
    }

    log_request(log_kind, &stats, true, final_finish_reason, n_tools, &logged_tcs);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn handle_completions(
    stream: &mut TcpStream,
    body: &[u8],
    id: &str,
    hip: &HipContext,
    model: &BonsaiModel,
    tok: &Tokenizer,
    state: &mut BonsaiState,
    cache: &mut PrefixCache,
    ram_cache: &mut Option<RamPrefixCache>,
    cfg: &ServerConfig,
) -> Result<(), (u16, String)> {
    let req: CompletionsReq = serde_json::from_slice(body)
        .map_err(|e| (400, format!("Invalid JSON body: {e}")))?;
    let model_name = req.model.unwrap_or_else(|| MODEL_ID.to_string());
    let prompt_str = match req.prompt {
        PromptParam::Single(s) => s,
        PromptParam::List(mut v) => v.drain(..).next().unwrap_or_default(),
    };
    let (prompt_tokens, sys_end) =
        encode_with_system_boundary(tok, &prompt_str, raw_system_block_bytes(&prompt_str));
    if prompt_tokens.is_empty() {
        return Err((400, "Prompt tokenized to 0 tokens".to_string()));
    }
    if prompt_tokens.len() + MAX_MTP_DRAFT + 2 >= state.max_ctx {
        return Err((
            400,
            format!(
                "Prompt length ({} tokens) exceeds server context capacity ({}). Restart with a larger -c value.",
                prompt_tokens.len(),
                state.max_ctx
            ),
        ));
    }
    let params = GenParams {
        max_tokens: req.max_tokens.unwrap_or(cfg.default_max_tokens),
        temperature: req.temperature.unwrap_or(cfg.default_temp),
        top_k: req.top_k.unwrap_or(cfg.default_top_k),
        top_p: req.top_p.unwrap_or(cfg.default_top_p),
        min_p: req.min_p.unwrap_or(cfg.default_min_p),
        presence_penalty: req
            .presence_penalty
            .unwrap_or(cfg.default_presence_penalty),
        seed: req.seed.unwrap_or(cfg.default_seed),
        stops: req.stop.map(|s| s.into_vec()).unwrap_or_default(),
    };
    let created = unix_timestamp();

    if !req.stream {
        let mut out_text = String::new();
        let stats = run_generation(
            hip,
            model,
            tok,
            state,
            cache,
            ram_cache.as_mut(),
            &prompt_tokens,
            sys_end,
            &[],
            &params,
            cfg,
            |piece| {
                out_text.push_str(piece);
                true
            },
        )?;
        let resp = json!({
            "id": id,
            "object": "text_completion",
            "created": created,
            "model": model_name,
            "choices": [{
                "text": out_text,
                "index": 0,
                "logprobs": Value::Null,
                "finish_reason": stats.finish_reason
            }],
            "usage": {
                "prompt_tokens": stats.prompt_tokens,
                "completion_tokens": stats.completion_tokens,
                "total_tokens": stats.prompt_tokens + stats.completion_tokens
            }
        });
        log_request("cmpl", &stats, false, stats.finish_reason, 0, &[]);
        let _ = write_json_response(stream, 200, &resp);
        return Ok(());
    }

    write_sse_headers(stream).map_err(|e| (500, format!("write SSE headers: {e}")))?;
    let mut write_ok = true;
    let stats = run_generation(
        hip,
        model,
        tok,
        state,
        cache,
        ram_cache.as_mut(),
        &prompt_tokens,
        sys_end,
        &[],
        &params,
        cfg,
        |piece| {
            let chunk = json!({
                "id": id,
                "object": "text_completion",
                "created": created,
                "model": model_name,
                "choices": [{
                    "text": piece,
                    "index": 0,
                    "logprobs": Value::Null,
                    "finish_reason": Value::Null
                }]
            });
            if write_sse_data(stream, &chunk).is_err() {
                write_ok = false;
                return false;
            }
            true
        },
    )?;

    if write_ok {
        let end_chunk = json!({
            "id": id,
            "object": "text_completion",
            "created": created,
            "model": model_name,
            "choices": [{
                "text": "",
                "index": 0,
                "logprobs": Value::Null,
                "finish_reason": stats.finish_reason
            }]
        });
        let _ = write_sse_data(stream, &end_chunk);
        if req
            .stream_options
            .as_ref()
            .map(|o| o.include_usage)
            .unwrap_or(false)
        {
            let usage_chunk = json!({
                "id": id,
                "object": "text_completion",
                "created": created,
                "model": model_name,
                "choices": [],
                "usage": {
                    "prompt_tokens": stats.prompt_tokens,
                    "completion_tokens": stats.completion_tokens,
                    "total_tokens": stats.prompt_tokens + stats.completion_tokens
                }
            });
            let _ = write_sse_data(stream, &usage_chunk);
        }
        let _ = write_sse_done(stream);
    }

    log_request("cmpl", &stats, true, stats.finish_reason, 0, &[]);
    Ok(())
}

fn log_request(
    kind: &str,
    stats: &GenStats,
    stream: bool,
    finish_reason: &str,
    n_tools: usize,
    tool_calls: &[(String, String)],
) {
    let new_prefill = stats.prompt_tokens.saturating_sub(stats.cached_tokens);
    let pp_tps = if stats.prefill_ms > 0.0 {
        new_prefill as f64 / (stats.prefill_ms / 1000.0)
    } else {
        0.0
    };
    let dec_toks = stats.completion_tokens.saturating_sub(1);
    let tg_tps = if stats.decode_ms > 0.0 && dec_toks > 0 {
        dec_toks as f64 / (stats.decode_ms / 1000.0)
    } else {
        0.0
    };
    let spec_info = if !stats.spec_tag.is_empty() {
        if stats.spec_drafted > 0 && stats.spec_verify_calls > 0 {
            let acc_pct = 100.0 * (stats.spec_accepted as f64) / (stats.spec_drafted as f64);
            let tv = (stats.spec_accepted + stats.spec_verify_calls) as f64
                / (stats.spec_verify_calls as f64);
            if stats.spec_lookup_rounds > 0 {
                let lk_pct = 100.0 * (stats.spec_lookup_rounds as f64)
                    / (stats.spec_verify_calls as f64);
                format!(
                    " | {}={}+lk (acc={:.0}%, {:.2}t/v, lk={:.0}%)",
                    stats.spec_tag, stats.spec_k, acc_pct, tv, lk_pct
                )
            } else {
                format!(
                    " | {}={} (acc={:.0}%, {:.2}t/v)",
                    stats.spec_tag, stats.spec_k, acc_pct, tv
                )
            }
        } else {
            format!(" | {}={}", stats.spec_tag, stats.spec_k)
        }
    } else {
        String::new()
    };
    let tools_info = if n_tools > 0 {
        format!(" | tools={n_tools}")
    } else {
        String::new()
    };
    let tc_info = if !tool_calls.is_empty() {
        let joined: Vec<String> = tool_calls
            .iter()
            .map(|(name, args)| format!("{name}({args})"))
            .collect();
        format!(" [{}]", joined.join(", "))
    } else {
        String::new()
    };
    let mut ram_info = String::new();
    if let Some((toks, ms)) = stats.ram_restore {
        ram_info.push_str(&format!(" | ram_restore={toks} tok in {ms:.1}ms H2D"));
    }
    if stats.ram_save_ms > 0.0 {
        ram_info.push_str(&format!(" | ram_save={:.1}ms", stats.ram_save_ms));
    }
    eprintln!(
        "[server/{kind}{}] prompt={} (cached={}, new={} in {:.1}ms / {:.1} tok/s) | gen={} in {:.2}s ({:.2} tok/s){}{}{} | finish={}{}",
        if stream { ":sse" } else { "" },
        stats.prompt_tokens,
        stats.cached_tokens,
        new_prefill,
        stats.prefill_ms,
        pp_tps,
        stats.completion_tokens,
        stats.decode_ms / 1000.0,
        tg_tps,
        spec_info,
        ram_info,
        tools_info,
        finish_reason,
        tc_info
    );
}

// ============================================================================
// Self-Test: Host-RAM Checkpoint Round Trips (`--self-test`)
// ============================================================================

/// FIPS 180-4 SHA-256, first 12 hex digits (same format as `bench_spec.py`).
fn sha256_12(data: &[u8]) -> String {
    // K and H0 are the fractional bits of the cube / square roots of the first primes.
    let primes: Vec<u128> = (2u128..312).filter(|n| (2..*n).all(|d| n % d != 0)).collect();
    let root_frac = |p: u128, pow: u32| -> u32 {
        // floor(p^(1/pow) * 2^32) by binary search, keeping the low 32 bits
        let target = p << (32 * pow);
        let (mut lo, mut hi) = (0u128, 1u128 << 37);
        while hi - lo > 1 {
            let mid = (lo + hi) / 2;
            if mid.pow(pow) <= target { lo = mid } else { hi = mid }
        }
        lo as u32
    };
    let k: Vec<u32> = primes[..64].iter().map(|&p| root_frac(p, 3)).collect();
    let mut h: Vec<u32> = primes[..8].iter().map(|&p| root_frac(p, 2)).collect();
    let mut msg = data.to_vec();
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&((data.len() as u64) * 8).to_be_bytes());
    for block in msg.chunks(64) {
        let mut w: Vec<u32> = block
            .chunks(4)
            .map(|b| u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        for i in 16..64 {
            let (a, b) = (w[i - 15], w[i - 2]);
            let s0 = a.rotate_right(7) ^ a.rotate_right(18) ^ (a >> 3);
            let s1 = b.rotate_right(17) ^ b.rotate_right(19) ^ (b >> 10);
            w.push(w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1));
        }
        let mut v = h.clone();
        for i in 0..64 {
            let s1 = v[4].rotate_right(6) ^ v[4].rotate_right(11) ^ v[4].rotate_right(25);
            let ch = (v[4] & v[5]) ^ (!v[4] & v[6]);
            let t1 = v[7].wrapping_add(s1).wrapping_add(ch).wrapping_add(k[i]).wrapping_add(w[i]);
            let s0 = v[0].rotate_right(2) ^ v[0].rotate_right(13) ^ v[0].rotate_right(22);
            let maj = (v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]);
            v.rotate_right(1);
            v[4] = v[4].wrapping_add(t1);
            v[0] = t1.wrapping_add(s0).wrapping_add(maj);
        }
        for (hi, vi) in h.iter_mut().zip(&v) {
            *hi = hi.wrapping_add(*vi);
        }
    }
    h.iter().map(|x| format!("{x:08x}")).collect::<String>()[..12].to_string()
}

struct SelfTestRig<'a> {
    hip: &'a HipContext,
    model: BonsaiModel,
    tok: Tokenizer,
    state: BonsaiState,
    cache: PrefixCache,
    cfg: ServerConfig,
}

/// Final-prompt-token logits, greedy text hash, and the stats of the logits run.
struct Probe {
    logits: Vec<u32>,
    sha: String,
    stats: GenStats,
}

impl SelfTestRig<'_> {
    fn generate(
        &mut self,
        ram: Option<&mut RamPrefixCache>,
        prompt: &(Vec<u32>, usize),
        max_tokens: usize,
    ) -> Result<(String, GenStats), String> {
        let params = GenParams {
            max_tokens,
            temperature: 0.0,
            top_k: 20,
            top_p: 0.95,
            min_p: 0.05,
            presence_penalty: 0.0,
            seed: 42,
            stops: Vec::new(),
        };
        self.cache.clear(); // drop the live GPU prefix, as another session would
        let mut text = String::new();
        let stats = run_generation(
            self.hip, &self.model, &self.tok, &mut self.state, &mut self.cache, ram,
            &prompt.0, prompt.1, &[], &params, &self.cfg,
            |piece| {
                text.push_str(piece);
                true
            },
        )
        .map_err(|(_, e)| e)?;
        Ok((text, stats))
    }

    fn probe(&mut self, mut ram: Option<&mut RamPrefixCache>, prompt: &(Vec<u32>, usize)) -> Result<Probe, String> {
        let (_, stats) = self.generate(ram.as_deref_mut(), prompt, 0)?;
        let mut logits = vec![0u32; N_VOCAB];
        self.hip.download(&mut logits, &self.state.logits)?;
        let (text, _) = self.generate(ram, prompt, 64)?;
        Ok(Probe { logits, sha: sha256_12(text.as_bytes()), stats })
    }

    fn prompt(&self, system: &str, tools: &[Value], user: &str) -> Result<(Vec<u32>, usize), String> {
        let msgs: Vec<ChatMessage> = serde_json::from_value(json!([
            {"role": "system", "content": system},
            {"role": "user", "content": user}
        ]))
        .map_err(|e| e.to_string())?;
        let r = render_qwen35_chat(&msgs, Some(tools), false, None)?;
        let enc = encode_with_system_boundary(&self.tok, &r.prompt_text, r.system_block_bytes);
        if enc.0 != self.tok.encode(&r.prompt_text, true) {
            return Err("system boundary changed the tokenization".to_string());
        }
        Ok(enc)
    }
}

fn check_probe(label: &str, got: &Probe, want: &Probe) -> Result<(), String> {
    let diff = got.logits.iter().zip(&want.logits).filter(|(a, b)| a != b).count();
    println!(
        "    {label}: logits {} ({diff}/{N_VOCAB} differ), greedy sha {} vs {} | cached={} prefill={:.0} ms, H2D={:.1} ms",
        if diff == 0 { "BIT-IDENTICAL" } else { "DIFFER" },
        got.sha,
        want.sha,
        got.stats.cached_tokens,
        got.stats.prefill_ms,
        got.stats.ram_restore.map_or(0.0, |r| r.1)
    );
    if diff != 0 || got.sha != want.sha {
        return Err(format!("[self-test] FAILED: {label} is not identical"));
    }
    Ok(())
}

fn ensure(ok: bool, what: &str) -> Result<(), String> {
    if ok { Ok(()) } else { Err(format!("[self-test] FAILED: {what}")) }
}

pub fn self_test_ram_prefix_cache(
    hip: &HipContext,
    model_path: &str,
    weight_pack: crate::repack::WeightPack,
) -> Result<(), String> {
    println!("[self-test] Host-RAM prefix checkpoints (real model: {model_path})...");
    ensure(sha256_12(b"abc") == "ba7816bf8f01", "SHA-256 test vector")?;
    let gguf = crate::gguf::GgufFile::open(model_path)?;
    let tok = Tokenizer::from_gguf(&gguf)?;
    let model = BonsaiModel::load(hip, &gguf, true, weight_pack)?;
    let state = BonsaiState::new(hip, 16384, 480, true, true, true, true)?;
    let cfg = ServerConfig {
        bind_addr: String::new(),
        ctx_len: 16384,
        default_max_tokens: 64,
        default_temp: 0.0,
        default_top_k: 20,
        default_top_p: 0.95,
        default_min_p: 0.05,
        default_presence_penalty: 0.0,
        default_seed: 42,
        mtp_draft: 3,
        max_verify_m: 6,
        lookup_draft: 0,
        use_graph: true,
        fp32_ssm: true,
        default_thinking: false,
        max_pixels: 768 * 768,
        ram_prefix_cache_mb: 4096,
    };
    let mut rig = SelfTestRig { hip, model, tok, state, cache: PrefixCache::empty(), cfg };
    let mut ram = RamPrefixCache::new(4096).unwrap();

    let tools: Vec<Value> = (0..24)
        .map(|i| {
            json!({"type": "function", "function": {
                "name": format!("srv{}_action_{i:02}", i % 5),
                "description": format!("Performs action {i} on the remote workspace and returns a structured report of every change."),
                "parameters": {"type": "object", "required": ["path"], "properties": {
                    "path": {"type": "string", "description": "Absolute path of the target"},
                    "limit": {"type": "integer", "description": format!("Maximum results, at most {}", 10 * (i + 1))}
                }}
            }})
        })
        .collect();
    let reversed: Vec<Value> = tools.iter().rev().cloned().collect();
    let rules = |n: usize, what: &str| -> String {
        (0..n)
            .map(|i| format!("Rule {i}: when handling {what} item {}, verify the inputs, log the outcome, and stay concise.\n", i * 7 % 31))
            .collect()
    };

    // Warm graphs so that VRAM is compared at steady state.
    let warmup = rig.prompt("You are helpful.", &[], "Count to twenty.")?;
    rig.generate(None, &warmup, 64)?;
    let (free_before, _) = hip.mem_info()?;

    println!("  Case 1: system+tools prefix");
    let sys = format!("You are a coding agent.\n{}", rules(70, "code"));
    let q1 = rig.prompt(&sys, &tools, "List the tools you would use to rename a file.")?;
    let q2 = rig.prompt(&sys, &reversed, "Describe how you would audit the workspace.")?;
    ensure(q1.0[..q1.1] == q2.0[..q2.1], "reordered tools must give identical leading tokens")?;
    println!("    prompt={} tokens, system+tools block={}", q1.0.len(), q1.1);
    let cold1 = rig.probe(None, &q1)?;
    let cold2 = rig.probe(None, &q2)?;
    let first = rig.probe(Some(&mut ram), &q1)?;
    ensure(ram.entries.len() == 1 && ram.entries[0].tokens.len() == q1.1 / CKPT_ALIGN * CKPT_ALIGN, "one checkpoint at the block end")?;
    check_probe("cold run that saves the checkpoint", &first, &cold1)?;
    let warm = rig.probe(Some(&mut ram), &q2)?;
    ensure(warm.stats.cached_tokens == q2.1 / CKPT_ALIGN * CKPT_ALIGN, "restore at the system+tools boundary")?;
    check_probe("restored from host RAM (tools reordered, new question)", &warm, &cold2)?;

    println!("  Case 2: tool-free system prefix");
    let sys = format!("You are a background memory curator.\n{}", rules(60, "memory"));
    let q1 = rig.prompt(&sys, &[], "Which memories should be merged?")?;
    let q2 = rig.prompt(&sys, &[], "Summarize your review policy.")?;
    println!("    prompt={} tokens, system block={}", q1.0.len(), q1.1);
    let cold1 = rig.probe(None, &q1)?;
    let cold2 = rig.probe(None, &q2)?;
    let first = rig.probe(Some(&mut ram), &q1)?;
    check_probe("cold run that saves the checkpoint", &first, &cold1)?;
    let warm = rig.probe(Some(&mut ram), &q2)?;
    ensure(warm.stats.cached_tokens == q2.1 / CKPT_ALIGN * CKPT_ALIGN, "restore at the system boundary")?;
    check_probe("restored from host RAM", &warm, &cold2)?;

    println!("  Case 3: split-prefill fork point (system prompt tail mutates)");
    let stable = format!("You are Hermes, a persistent agent.\n{}", rules(70, "session"));
    let session = |n: usize| format!("{stable}\n# MEMORY.md\nSession {n}: {}", rules(5 + n, ["blue", "green", "amber"][n]));
    let s0 = rig.prompt(&session(0), &[], "What do you remember?")?;
    let s1 = rig.prompt(&session(1), &[], "What do you remember?")?;
    let s2 = rig.prompt(&session(2), &[], "What do you remember?")?;
    let cold1 = rig.probe(None, &s1)?;
    let cold2 = rig.probe(None, &s2)?;
    rig.generate(Some(&mut ram), &s0, 0)?;
    let fork = common_prefix_len(&s0.0, &s1.0);
    let split = rig.probe(Some(&mut ram), &s1)?;
    println!("    prompt={} tokens, diverges at {fork}", s1.0.len());
    let fork = fork / CKPT_ALIGN * CKPT_ALIGN;
    ensure(split.stats.cached_tokens == 0, "second session is a cold split prefill")?;
    ensure(ram.entries.iter().any(|e| e.tokens[..] == s1.0[..fork]), "fork checkpoint at the divergence")?;
    check_probe("cold run split at the fork point", &split, &cold1)?;
    let warm = rig.probe(Some(&mut ram), &s2)?;
    ensure(warm.stats.cached_tokens == fork, "restore at the fork point")?;
    check_probe("restored from the fork checkpoint", &warm, &cold2)?;

    println!("  Case 4: deep prefix (past 4096 tokens, Split-KV active)");
    let deep = rig.prompt(&format!("You are an archivist.\n{}", rules(185, "archive")), &[], "What do you archive first?")?;
    let deep_ckpt = deep.1 / CKPT_ALIGN * CKPT_ALIGN;
    ensure(deep_ckpt > 4096, "deep case must reach Split-KV depth")?;
    println!("    prompt={} tokens, system block={}", deep.0.len(), deep.1);
    rig.generate(None, &deep, 0)?;
    let mut unsplit = vec![0u32; N_VOCAB];
    hip.download(&mut unsplit, &rig.state.logits)?;
    let saving = rig.probe(Some(&mut ram), &deep)?;
    ensure(saving.stats.cached_tokens == 0, "first deep run is cold")?;
    let warm = rig.probe(Some(&mut ram), &deep)?;
    ensure(warm.stats.cached_tokens == deep_ckpt, "restore at the deep boundary")?;
    check_probe("restored vs the cold run that saved it", &warm, &saving)?;
    let drift = |a: &[u32], b: &[u32]| {
        a.iter()
            .zip(b)
            .map(|(&x, &y)| (f32::from_bits(x) - f32::from_bits(y)).abs())
            .fold(0.0f32, f32::max)
    };
    println!("    vs unsplit cold (informational): max |logit difference| = {:.2e}", drift(&warm.logits, &unsplit));

    println!("  Blob round trip, LRU bounds, VRAM");
    for e in ram.entries.iter_mut() {
        let n = e.tokens.len();
        rig.state.restore_host_ckpt(hip, &mut e.blob, n)?;
        let again = rig.state.save_host_ckpt(hip, rig.state.h_nextn.ptr())?;
        ensure(again.as_slice::<u8>(again.bytes) == e.blob.as_slice::<u8>(e.blob.bytes), "blob byte equality")?;
    }
    let mut small = RamPrefixCache::new(340).unwrap(); // room for two ~160 MB checkpoints
    for i in 0..3usize {
        let sys = format!("Persona {i}. {}", rules(12, "lru"));
        let q = rig.prompt(&sys, &[], "Hi")?;
        rig.generate(Some(&mut small), &q, 0)?;
        ensure(small.used <= small.budget, "LRU stays within budget")?;
    }
    ensure(small.entries.len() == 2, "LRU evicts the oldest checkpoint")?;
    let total: usize = small.entries.iter().map(RamCheckpoint::bytes).sum();
    ensure(total == small.used, "LRU byte accounting")?;
    let (free_after, _) = hip.mem_info()?;
    println!(
        "    {} blobs byte-identical | LRU bounded | VRAM free {:.3} -> {:.3} GB with {:.0} MB of checkpoints held",
        ram.entries.len(),
        free_before as f64 / 1e9,
        free_after as f64 / 1e9,
        (ram.used + small.used) as f64 / MIB
    );
    ensure(free_after >= free_before, "checkpoints must not consume VRAM")?;
    println!("[self-test] ALL HOST-RAM CHECKPOINT TESTS PASSED!");
    Ok(())
}
