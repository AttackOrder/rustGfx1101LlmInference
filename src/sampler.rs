//! Fast token sampler (greedy, temperature, top-k, top-p, min-p) with deterministic Xorshift64 RNG.

#![allow(dead_code)]

pub const GPU_TOPK_MAX: usize = 32;
pub const PRESENCE_BITMAP_WORDS: usize = (248_320 + 31) / 32;

/// Bit-exact CPU mirror of GPU `philox4x32_10_f32` (Salmon et al. SC11) for deterministic
/// testing and exact parity verification.
#[inline]
pub fn philox4x32_10_f32(key0: u32, key1: u32, ctr0: u32, ctr1: u32) -> f32 {
    let (mut c0, mut c1, mut c2, mut c3) = (ctr0, ctr1, 0u32, 0u32);
    let (mut k0, mut k1) = (key0, key1);
    for _ in 0..10 {
        let p0 = (0xD251_1F53u64).wrapping_mul(c0 as u64);
        let p1 = (0xCD9E_8D57u64).wrapping_mul(c2 as u64);
        let lo0 = p0 as u32;
        let hi0 = (p0 >> 32) as u32;
        let lo1 = p1 as u32;
        let hi1 = (p1 >> 32) as u32;
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 = k0.wrapping_add(0x9E37_79B9u32);
        k1 = k1.wrapping_add(0xBB67_AE85u32);
    }
    ((c0 >> 8) as f32) * (1.0 / 16_777_216.0)
}

#[derive(Clone, Copy)]
pub struct SamplerConfig {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub presence_penalty: f32,
    pub seed: u64,
}

impl Default for SamplerConfig {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_k: 20,
            top_p: 0.95,
            min_p: 0.05,
            presence_penalty: 0.0,
            seed: 42,
        }
    }
}

pub struct Sampler {
    pub cfg: SamplerConfig,
    rng_state: u64,
    presence_bitmap: Vec<u32>,
    pub philox_counter: u32,
}

impl Sampler {
    pub fn new(cfg: SamplerConfig) -> Self {
        let seed = if cfg.seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { cfg.seed };
        Self {
            cfg,
            rng_state: seed,
            presence_bitmap: vec![0u32; PRESENCE_BITMAP_WORDS],
            philox_counter: 0,
        }
    }

    #[inline]
    pub fn mark_present(&mut self, tok: u32) {
        let w = (tok as usize) >> 5;
        if w < self.presence_bitmap.len() {
            self.presence_bitmap[w] |= 1u32 << (tok & 31);
        }
    }

    #[inline]
    pub fn is_present(&self, tok: u32) -> bool {
        let w = (tok as usize) >> 5;
        w < self.presence_bitmap.len() && ((self.presence_bitmap[w] >> (tok & 31)) & 1) != 0
    }

    #[inline]
    pub fn presence_bitmap(&self) -> &[u32] {
        &self.presence_bitmap
    }

    #[inline]
    pub fn next_philox_counter(&mut self) -> u32 {
        let c = self.philox_counter;
        self.philox_counter = self.philox_counter.wrapping_add(1);
        c
    }

    #[inline]
    fn next_f32(&mut self) -> f32 {
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng_state = x;
        ((x >> 40) as f32) * (1.0 / 16777216.0)
    }

    pub fn argmax(logits: &[f32]) -> u32 {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        best_i as u32
    }

    /// Compute normalized filtered probability distribution `(token_id, prob)` after
    /// optional `presence_penalty` (committed bitmap + `spec_tokens`), `top_k`, `temperature`,
    /// `min_p`, and `top_p`. Probabilities sum to 1.0.
    pub fn filtered_probs_with_spec(&self, logits: &[f32], spec_tokens: &[u32]) -> Vec<(u32, f32)> {
        let pen = self.cfg.presence_penalty;
        let has_pen = pen != 0.0;
        let read_v = |i: usize, raw: f32| -> f32 {
            if !has_pen {
                return raw;
            }
            let tid = i as u32;
            if self.is_present(tid) || spec_tokens.contains(&tid) {
                raw - pen
            } else {
                raw
            }
        };

        if self.cfg.temperature <= 1e-6 {
            let mut best_i = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for (i, &raw) in logits.iter().enumerate() {
                let v = read_v(i, raw);
                if v > best_v {
                    best_v = v;
                    best_i = i;
                }
            }
            return vec![(best_i as u32, 1.0f32)];
        }

        let top_k = if self.cfg.top_k == 0 || self.cfg.top_k > logits.len() {
            logits.len()
        } else {
            self.cfg.top_k
        };

        // Fast top-k scan without sorting the entire 248k vocab
        let mut top: Vec<(u32, f32)> = Vec::with_capacity(top_k + 1);
        let mut min_in_top = f32::NEG_INFINITY;
        for (i, &raw) in logits.iter().enumerate() {
            let v = read_v(i, raw);
            if top.len() < top_k {
                top.push((i as u32, v));
                if top.len() == top_k {
                    top.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                    min_in_top = top.last().unwrap().1;
                }
            } else if v > min_in_top {
                let pos = top.partition_point(|x| x.1 > v || (x.1 == v && x.0 < i as u32));
                if pos < top_k {
                    top.pop();
                    top.insert(pos, (i as u32, v));
                    min_in_top = top.last().unwrap().1;
                }
            }
        }
        top.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let inv_t = 1.0 / self.cfg.temperature;
        let max_l = top[0].1;
        let mut probs: Vec<(u32, f32)> = Vec::with_capacity(top.len());
        let mut sum = 0.0f32;
        for (id, l) in top {
            let p = ((l - max_l) * inv_t).exp();
            probs.push((id, p));
            sum += p;
        }
        if sum > 0.0 {
            for (_, p) in &mut probs {
                *p /= sum;
            }
        }

        // min-p filter
        if self.cfg.min_p > 0.0 {
            let thresh = probs[0].1 * self.cfg.min_p;
            probs.retain(|x| x.1 >= thresh);
        }

        // top-p filter
        if self.cfg.top_p < 1.0 {
            let mut cum = 0.0f32;
            let mut keep = 0usize;
            for (_, p) in &probs {
                cum += *p;
                keep += 1;
                if cum >= self.cfg.top_p {
                    break;
                }
            }
            probs.truncate(keep.max(1));
        }

        let norm: f32 = probs.iter().map(|x| x.1).sum();
        if norm > 0.0 {
            for (_, p) in &mut probs {
                *p /= norm;
            }
        }
        probs
    }

    pub fn filtered_probs(&self, logits: &[f32]) -> Vec<(u32, f32)> {
        self.filtered_probs_with_spec(logits, &[])
    }

    pub fn sample_from_probs(&mut self, probs: &[(u32, f32)]) -> u32 {
        let mut r = self.next_f32();
        for &(id, p) in probs {
            r -= p;
            if r <= 0.0 {
                return id;
            }
        }
        probs[0].0
    }

    #[inline]
    pub fn supports_gpu_topk(&self) -> bool {
        self.cfg.temperature > 1e-6 && self.cfg.top_k >= 1 && self.cfg.top_k <= GPU_TOPK_MAX
    }

    /// Compute normalized filtered probability distribution `(token_id, prob)` from
    /// pre-sorted GPU top-32 `(vals, ids)`. Exact match to `filtered_probs` for `1 <= top_k <= 32`.
    pub fn filtered_probs_from_topk(&self, vals: &[f32], ids: &[i32]) -> Vec<(u32, f32)> {
        if self.cfg.temperature <= 1e-6 {
            return vec![(ids[0] as u32, 1.0f32)];
        }
        let k = self.cfg.top_k.min(vals.len()).min(ids.len());
        let inv_t = 1.0 / self.cfg.temperature;
        let max_l = vals[0];
        let mut probs: Vec<(u32, f32)> = Vec::with_capacity(k);
        let mut sum = 0.0f32;
        for j in 0..k {
            let p = ((vals[j] - max_l) * inv_t).exp();
            probs.push((ids[j] as u32, p));
            sum += p;
        }
        if sum > 0.0 {
            for (_, p) in &mut probs {
                *p /= sum;
            }
        }

        if self.cfg.min_p > 0.0 {
            let thresh = probs[0].1 * self.cfg.min_p;
            probs.retain(|x| x.1 >= thresh);
        }

        if self.cfg.top_p < 1.0 {
            let mut cum = 0.0f32;
            let mut keep = 0usize;
            for (_, p) in &probs {
                cum += *p;
                keep += 1;
                if cum >= self.cfg.top_p {
                    break;
                }
            }
            probs.truncate(keep.max(1));
        }

        let norm: f32 = probs.iter().map(|x| x.1).sum();
        if norm > 0.0 {
            for (_, p) in &mut probs {
                *p /= norm;
            }
        }
        probs
    }

    pub fn sample_from_topk(&mut self, vals: &[f32], ids: &[i32]) -> u32 {
        if self.cfg.temperature <= 1e-6 {
            return ids[0] as u32;
        }
        let probs = self.filtered_probs_from_topk(vals, ids);
        self.sample_from_probs(&probs)
    }

    pub fn sample_with_probs_from_topk(
        &mut self,
        vals: &[f32],
        ids: &[i32],
    ) -> (u32, Vec<(u32, f32)>) {
        let probs = self.filtered_probs_from_topk(vals, ids);
        let tok = self.sample_from_probs(&probs);
        (tok, probs)
    }

    pub fn sample(&mut self, logits: &[f32]) -> u32 {
        if self.cfg.temperature <= 1e-6 {
            return Self::argmax(logits);
        }
        let probs = self.filtered_probs(logits);
        self.sample_from_probs(&probs)
    }

    pub fn sample_with_probs_with_spec(
        &mut self,
        logits: &[f32],
        spec_tokens: &[u32],
    ) -> (u32, Vec<(u32, f32)>) {
        let probs = self.filtered_probs_with_spec(logits, spec_tokens);
        let tok = self.sample_from_probs(&probs);
        (tok, probs)
    }

    /// Sample a draft token `d ~ q` and return `(d, q)` for exact speculative verification.
    pub fn sample_with_probs(&mut self, logits: &[f32]) -> (u32, Vec<(u32, f32)>) {
        self.sample_with_probs_with_spec(logits, &[])
    }

    pub fn verify_draft_stochastic_with_spec(
        &mut self,
        target_logits: &[f32],
        spec_tokens: &[u32],
        draft_tok: u32,
        draft_probs: Option<&[(u32, f32)]>,
    ) -> Option<u32> {
        let p = self.filtered_probs_with_spec(target_logits, spec_tokens);
        self.verify_draft_stochastic_probs(&p, draft_tok, draft_probs)
    }

    fn verify_draft_stochastic_probs(
        &mut self,
        p: &[(u32, f32)],
        draft_tok: u32,
        draft_probs: Option<&[(u32, f32)]>,
    ) -> Option<u32> {
        let p_d = p
            .iter()
            .find(|&&(id, _)| id == draft_tok)
            .map(|&(_, prob)| prob)
            .unwrap_or(0.0);
        let q_d = match draft_probs {
            Some(q) => q
                .iter()
                .find(|&&(id, _)| id == draft_tok)
                .map(|&(_, prob)| prob)
                .unwrap_or(1e-12),
            None => 1.0,
        };

        let accept_prob = if q_d > 0.0 { (p_d / q_d).min(1.0) } else { 1.0 };
        if self.next_f32() < accept_prob {
            return None;
        }

        // Sample replacement from exact residual distribution norm(max(0, p(x) - q(x)))
        let mut res: Vec<(u32, f32)> = Vec::with_capacity(p.len());
        let mut res_sum = 0.0f32;
        for &(id, pi) in p {
            let qi = match draft_probs {
                Some(q) => q
                    .iter()
                    .find(|&&(qid, _)| qid == id)
                    .map(|&(_, qp)| qp)
                    .unwrap_or(0.0),
                None => {
                    if id == draft_tok {
                        1.0
                    } else {
                        0.0
                    }
                }
            };
            let diff = (pi - qi).max(0.0);
            if diff > 0.0 {
                res.push((id, diff));
                res_sum += diff;
            }
        }

        if res_sum > 0.0 {
            let mut r = self.next_f32() * res_sum;
            for &(id, w) in &res {
                r -= w;
                if r <= 0.0 {
                    return Some(id);
                }
            }
            Some(res[0].0)
        } else {
            Some(self.sample_from_probs(p))
        }
    }

    /// Lossless speculative rejection sampling (Leviathan et al. 2023):
    ///   - `draft_probs = Some(q)`: stochastic draft `d ~ q`, accepts with `min(1, p(d)/q(d))`,
    ///     else samples from normalized `max(0, p(x) - q(x))`.
    ///   - `draft_probs = None`: deterministic draft `q(x) = 1[x == d]` (e.g. prompt-lookup),
    ///     accepts with `p(d)`, else samples from normalized `p(x)` for `x != d`.
    /// Returns `None` if `draft_tok` is accepted, or `Some(replacement_tok)` if rejected.
    pub fn verify_draft_stochastic(
        &mut self,
        target_logits: &[f32],
        draft_tok: u32,
        draft_probs: Option<&[(u32, f32)]>,
    ) -> Option<u32> {
        let p = self.filtered_probs(target_logits);
        self.verify_draft_stochastic_probs(&p, draft_tok, draft_probs)
    }

    pub fn verify_draft_stochastic_from_topk(
        &mut self,
        target_vals: &[f32],
        target_ids: &[i32],
        draft_tok: u32,
        draft_probs: Option<&[(u32, f32)]>,
    ) -> Option<u32> {
        let p = self.filtered_probs_from_topk(target_vals, target_ids);
        self.verify_draft_stochastic_probs(&p, draft_tok, draft_probs)
    }
}
