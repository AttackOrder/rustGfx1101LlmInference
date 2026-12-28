//! Fast token sampler (greedy, temperature, top-k, top-p, min-p) with deterministic Xorshift64 RNG.

#![allow(dead_code)]

pub struct SamplerConfig {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub seed: u64,
}

impl Default for SamplerConfig {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_k: 20,
            top_p: 0.95,
            min_p: 0.05,
            seed: 42,
        }
    }
}

pub struct Sampler {
    pub cfg: SamplerConfig,
    rng_state: u64,
}

impl Sampler {
    pub fn new(cfg: SamplerConfig) -> Self {
        let seed = if cfg.seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { cfg.seed };
        Self {
            cfg,
            rng_state: seed,
        }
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

    pub fn sample(&mut self, logits: &[f32]) -> u32 {
        if self.cfg.temperature <= 1e-6 {
            return Self::argmax(logits);
        }

        let top_k = if self.cfg.top_k == 0 || self.cfg.top_k > logits.len() {
            logits.len()
        } else {
            self.cfg.top_k
        };

        // Fast top-k scan without sorting the entire 248k vocab
        let mut top: Vec<(u32, f32)> = Vec::with_capacity(top_k + 1);
        let mut min_in_top = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if top.len() < top_k {
                top.push((i as u32, v));
                if top.len() == top_k {
                    top.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
                    min_in_top = top.last().unwrap().1;
                }
            } else if v > min_in_top {
                let pos = top.partition_point(|x| x.1 >= v);
                if pos < top_k {
                    top.pop();
                    top.insert(pos, (i as u32, v));
                    min_in_top = top.last().unwrap().1;
                }
            }
        }
        top.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

        let inv_t = 1.0 / self.cfg.temperature;
        let max_l = top[0].1;
        let mut probs: Vec<(u32, f32)> = Vec::with_capacity(top.len());
        let mut sum = 0.0f32;
        for (id, l) in top {
            let p = ((l - max_l) * inv_t).exp();
            probs.push((id, p));
            sum += p;
        }
        for (_, p) in &mut probs {
            *p /= sum;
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
        let mut r = self.next_f32() * norm;
        for &(id, p) in &probs {
            r -= p;
            if r <= 0.0 {
                return id;
            }
        }
        probs[0].0
    }
}
