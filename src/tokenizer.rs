//! GPT-2 byte-level BPE tokenizer with exact Qwen3.5 pre-tokenization and special token support.

#![allow(dead_code)]

use crate::gguf::{GgufFile, MetaValue};
use std::collections::HashMap;

pub struct Tokenizer {
    vocab: Vec<String>,
    token_to_id: HashMap<String, u32>,
    merges: HashMap<(String, String), usize>,
    special_tokens: Vec<(String, u32)>, // sorted longest-first for greedy matching
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
    pub eos_id: u32,
    pub bos_id: u32,
    pub im_start_id: u32,
    pub im_end_id: u32,
    pub vision_start_id: u32,
    pub vision_end_id: u32,
    pub image_pad_id: u32,
    pub think_start_id: u32,
    pub think_end_id: u32,
}

fn build_gpt2_byte_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u8> = Vec::new();
    for b in b'!'..=b'~' {
        bs.push(b);
    }
    for b in 0xA1u8..=0xACu8 {
        bs.push(b);
    }
    for b in 0xAEu8..=0xFFu8 {
        bs.push(b);
    }
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u8..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut b2c = ['\0'; 256];
    let mut c2b = HashMap::with_capacity(256);
    for (b, c) in bs.into_iter().zip(cs.into_iter()) {
        let ch = char::from_u32(c).unwrap();
        b2c[b as usize] = ch;
        c2b.insert(ch, b);
    }
    (b2c, c2b)
}

impl Tokenizer {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, String> {
        let vocab = match gguf.meta.get("tokenizer.ggml.tokens") {
            Some(MetaValue::ArrayStr(v)) => v.clone(),
            _ => return Err("Missing tokenizer.ggml.tokens".to_string()),
        };
        let token_types = match gguf.meta.get("tokenizer.ggml.token_type") {
            Some(MetaValue::ArrayI32(v)) => v.clone(),
            _ => vec![1i32; vocab.len()],
        };
        let merge_strs = match gguf.meta.get("tokenizer.ggml.merges") {
            Some(MetaValue::ArrayStr(v)) => v,
            _ => return Err("Missing tokenizer.ggml.merges".to_string()),
        };

        let mut token_to_id = HashMap::with_capacity(vocab.len());
        let mut special_tokens = Vec::new();
        for (i, tok) in vocab.iter().enumerate() {
            let id = i as u32;
            token_to_id.insert(tok.clone(), id);
            let ty = token_types.get(i).copied().unwrap_or(1);
            // type 3 = CONTROL, type 4 = USER_DEFINED (e.g. <think>, </think>, <tool_call>)
            if (ty == 3 || ty == 4) && !tok.is_empty() {
                special_tokens.push((tok.clone(), id));
            }
        }
        // Longest first so e.g. <|im_start|> matches completely
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let mut merges = HashMap::with_capacity(merge_strs.len());
        for (rank, line) in merge_strs.iter().enumerate() {
            if let Some((a, b)) = line.split_once(' ') {
                merges.insert((a.to_string(), b.to_string()), rank);
            }
        }

        let (byte_to_char, char_to_byte) = build_gpt2_byte_tables();
        let eos_id = gguf
            .meta
            .get("tokenizer.ggml.eos_token_id")
            .and_then(|v| v.as_u32())
            .unwrap_or(248046);
        let bos_id = gguf
            .meta
            .get("tokenizer.ggml.bos_token_id")
            .and_then(|v| v.as_u32())
            .unwrap_or(248044);

        let get_sp = |s: &str, fallback: u32| *token_to_id.get(s).unwrap_or(&fallback);

        Ok(Self {
            im_start_id: get_sp("<|im_start|>", 248045),
            im_end_id: get_sp("<|im_end|>", 248046),
            vision_start_id: get_sp("<|vision_start|>", 248053),
            vision_end_id: get_sp("<|vision_end|>", 248054),
            image_pad_id: get_sp("<|image_pad|>", 248056),
            think_start_id: get_sp("<think>", 248068),
            think_end_id: get_sp("</think>", 248069),
            vocab,
            token_to_id,
            merges,
            special_tokens,
            byte_to_char,
            char_to_byte,
            eos_id,
            bos_id,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    /// Encode text with special token parsing (`<|im_start|>`, `<think>`, etc.) and Qwen3.5 BPE.
    pub fn encode(&self, text: &str, parse_special: bool) -> Vec<u32> {
        let mut out = Vec::new();
        if !parse_special {
            self.encode_ordinary(text, &mut out);
            return out;
        }
        let mut rest = text;
        while !rest.is_empty() {
            // Find earliest special token occurrence
            let mut best_pos = rest.len();
            let mut best_len = 0usize;
            let mut best_id = 0u32;
            for (sp, id) in &self.special_tokens {
                if let Some(pos) = rest.find(sp.as_str()) {
                    if pos < best_pos || (pos == best_pos && sp.len() > best_len) {
                        best_pos = pos;
                        best_len = sp.len();
                        best_id = *id;
                    }
                }
            }
            if best_pos > 0 {
                self.encode_ordinary(&rest[..best_pos], &mut out);
            }
            if best_len > 0 {
                out.push(best_id);
                rest = &rest[best_pos + best_len..];
            } else {
                break;
            }
        }
        out
    }

    fn encode_ordinary(&self, text: &str, out: &mut Vec<u32>) {
        for piece in pretokenize_qwen35(text) {
            let mut encoded = String::with_capacity(piece.len() * 2);
            for &b in piece.as_bytes() {
                encoded.push(self.byte_to_char[b as usize]);
            }
            if let Some(&id) = self.token_to_id.get(&encoded) {
                out.push(id);
                continue;
            }
            let mut symbols: Vec<String> = encoded.chars().map(|c| c.to_string()).collect();
            while symbols.len() > 1 {
                let mut best_rank = usize::MAX;
                let mut best_idx = None;
                for i in 0..symbols.len() - 1 {
                    if let Some(&rank) = self.merges.get(&(symbols[i].clone(), symbols[i + 1].clone())) {
                        if rank < best_rank {
                            best_rank = rank;
                            best_idx = Some(i);
                        }
                    }
                }
                let Some(idx) = best_idx else {
                    break;
                };
                let merged = format!("{}{}", symbols[idx], symbols[idx + 1]);
                symbols[idx] = merged;
                symbols.remove(idx + 1);
            }
            for sym in symbols {
                if let Some(&id) = self.token_to_id.get(&sym) {
                    out.push(id);
                }
            }
        }
    }

    pub fn decode_token_bytes(&self, id: u32) -> Vec<u8> {
        let Some(tok) = self.vocab.get(id as usize) else {
            return Vec::new();
        };
        // Check if special token (return literal UTF-8)
        for (sp, sid) in &self.special_tokens {
            if *sid == id {
                return sp.as_bytes().to_vec();
            }
        }
        let mut bytes = Vec::with_capacity(tok.len());
        for ch in tok.chars() {
            if let Some(&b) = self.char_to_byte.get(&ch) {
                bytes.push(b);
            } else {
                let mut buf = [0u8; 4];
                bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
            }
        }
        bytes
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            bytes.extend_from_slice(&self.decode_token_bytes(id));
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    pub fn is_stop_token(&self, id: u32) -> bool {
        id == self.eos_id || id == self.im_end_id || id == self.bos_id
    }

    /// Format a standard Qwen3.5 chat prompt (optionally with `<think>` disabled or enabled).
    pub fn format_chat_prompt(
        &self,
        system: Option<&str>,
        user: &str,
        has_image: bool,
        enable_thinking: bool,
    ) -> String {
        let mut s = String::new();
        if let Some(sys) = system {
            s.push_str("<|im_start|>system\n");
            s.push_str(sys);
            s.push_str("<|im_end|>\n");
        }
        s.push_str("<|im_start|>user\n");
        if has_image {
            s.push_str("<|vision_start|><|image_pad|><|vision_end|>");
        }
        s.push_str(user);
        s.push_str("<|im_end|>\n<|im_start|>assistant\n");
        if enable_thinking {
            s.push_str("<think>\n");
        } else {
            s.push_str("<think>\n\n</think>\n\n");
        }
        s
    }
}

#[inline]
fn is_letter(c: char) -> bool {
    c.is_alphabetic()
}

#[inline]
fn is_number(c: char) -> bool {
    c.is_numeric()
}

#[inline]
fn is_crlf(c: char) -> bool {
    c == '\r' || c == '\n'
}

/// Exact Qwen3.5 pre-tokenizer matching llama.cpp `LLAMA_VOCAB_PRE_TYPE_QWEN35`:
///   (?i:'s|'t|'re|'ve|'m|'ll|'d)
///   | [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
///   | \p{N}
///   |  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
///   | \s*[\r\n]+
///   | \s+(?!\S)
///   | \s+
fn pretokenize_qwen35(text: &str) -> Vec<&str> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let n = chars.len();
    let mut out = Vec::new();
    let mut i = 0;

    let byte_end = |idx: usize| -> usize {
        if idx < n { chars[idx].0 } else { text.len() }
    };

    while i < n {
        let start_b = chars[i].0;
        let c = chars[i].1;

        // 1. Contractions: (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if c == '\'' && i + 1 < n {
            let c1 = chars[i + 1].1.to_ascii_lowercase();
            if matches!(c1, 's' | 't' | 'm' | 'd') {
                out.push(&text[start_b..byte_end(i + 2)]);
                i += 2;
                continue;
            }
            if i + 2 < n {
                let c2 = chars[i + 2].1.to_ascii_lowercase();
                if matches!((c1, c2), ('r', 'e') | ('v', 'e') | ('l', 'l')) {
                    out.push(&text[start_b..byte_end(i + 3)]);
                    i += 3;
                    continue;
                }
            }
        }

        // 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if is_letter(c) {
            let mut j = i + 1;
            while j < n && is_letter(chars[j].1) {
                j += 1;
            }
            out.push(&text[start_b..byte_end(j)]);
            i = j;
            continue;
        }
        if !is_crlf(c) && !is_number(c) && i + 1 < n && is_letter(chars[i + 1].1) {
            let mut j = i + 2;
            while j < n && is_letter(chars[j].1) {
                j += 1;
            }
            out.push(&text[start_b..byte_end(j)]);
            i = j;
            continue;
        }

        // 3. Single digit/number \p{N}
        if is_number(c) {
            out.push(&text[start_b..byte_end(i + 1)]);
            i += 1;
            continue;
        }

        // 4.  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        let is_punct = |ch: char| !ch.is_whitespace() && !is_letter(ch) && !is_number(ch);
        if is_punct(c) || (c == ' ' && i + 1 < n && is_punct(chars[i + 1].1)) {
            let mut j = if c == ' ' { i + 2 } else { i + 1 };
            while j < n && is_punct(chars[j].1) {
                j += 1;
            }
            while j < n && is_crlf(chars[j].1) {
                j += 1;
            }
            out.push(&text[start_b..byte_end(j)]);
            i = j;
            continue;
        }

        // 5. Whitespace: \s*[\r\n]+ | \s+(?!\S) | \s+
        if c.is_whitespace() {
            let mut j = i;
            let mut last_crlf = None;
            while j < n && chars[j].1.is_whitespace() {
                if is_crlf(chars[j].1) {
                    last_crlf = Some(j);
                }
                j += 1;
            }
            if let Some(cr) = last_crlf {
                let end = cr + 1;
                out.push(&text[start_b..byte_end(end)]);
                i = end;
            } else if j < n && j - i > 1 {
                // \s+(?!\S): leave the last space for the next token
                let end = j - 1;
                out.push(&text[start_b..byte_end(end)]);
                i = end;
            } else {
                out.push(&text[start_b..byte_end(j)]);
                i = j;
            }
            continue;
        }

        // Fallback single char
        out.push(&text[start_b..byte_end(i + 1)]);
        i += 1;
    }

    out
}
