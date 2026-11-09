// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-inference.md, section "engine.rs"
// ============================================================================
//! The forward pass with a key/value cache.

use crate::cache::KvCache;
use crate::kernels::{dot, matmul, rms_norm, silu, softmax};
use crate::rope::Rope;
use crate::weights::Weights;
use midman_foundation::{Error, Result};
use midman_model_config::ModelConfig;

/// A model ready to run: its weights and the rotary tables. It holds no per-generation state
/// (that is the [`KvCache`]), so one engine can serve any number of caches.
#[derive(Debug, Clone)]
pub struct Engine {
    weights: Weights,
    rope: Rope,
}

impl Engine {
    /// Wraps weights, building the rotary tables for the config's `max_seq_len` and
    /// `rope_theta`.
    ///
    /// # Errors
    ///
    /// Returns an error if the config's rotary settings are invalid.
    pub fn new(weights: Weights) -> Result<Engine> {
        let config = weights.config();
        let rope = Rope::new(config.head_dim(), config.max_seq_len, config.rope_theta)?;
        Ok(Engine { weights, rope })
    }

    /// The configuration of the model.
    pub fn config(&self) -> &ModelConfig {
        self.weights.config()
    }

    /// An empty cache for this model.
    pub fn new_cache(&self) -> KvCache {
        KvCache::new(self.config())
    }

    /// Feeds `tokens` to the model after what `cache` already holds, adds their keys and
    /// values to the cache, and returns the logits for the position after the last token
    /// (`vocab_size` values). The cache grows by `tokens.len()`.
    ///
    /// A prompt can be fed whole or in pieces, or one token at a time: the logits are the same
    /// bits (see `docs/midman-inference.md`, "engine.rs").
    ///
    /// # Errors
    ///
    /// Returns an error, with the cache left as it was, if `tokens` is empty, an id is not
    /// below `vocab_size`, the tokens do not fit in the cache's remaining positions, or the
    /// cache was made for a model of another shape.
    pub fn forward(&self, cache: &mut KvCache, tokens: &[u32]) -> Result<Vec<f32>> {
        self.run(cache, tokens, false)
    }

    /// Like [`Engine::forward`], but returns the logits after every token, row-major
    /// `[tokens.len(), vocab_size]`. Used to compare with the training model.
    ///
    /// # Errors
    ///
    /// Returns an error under the conditions of [`Engine::forward`].
    pub fn forward_all(&self, cache: &mut KvCache, tokens: &[u32]) -> Result<Vec<f32>> {
        self.run(cache, tokens, true)
    }

    fn run(&self, cache: &mut KvCache, tokens: &[u32], all_positions: bool) -> Result<Vec<f32>> {
        let cfg = self.config();
        let t = tokens.len();
        if t == 0 {
            return Err(Error::invalid("forward: no tokens to feed"));
        }
        if !cache.fits(cfg) {
            return Err(Error::invalid("forward: the cache was made for a model of another shape"));
        }
        if t > cache.remaining() {
            return Err(Error::invalid(format!(
                "forward: {t} tokens do not fit, the cache holds {} of {} positions",
                cache.len(),
                cache.capacity()
            )));
        }
        for &id in tokens {
            if id as usize >= cfg.vocab_size {
                return Err(Error::index("token id", id as usize, cfg.vocab_size));
            }
        }

        // Everything above can fail; nothing below can, so the cache is never half-updated.
        let d = cfg.d_model;
        let hd = cfg.head_dim();
        let (nh, nkv) = (cfg.n_heads, cfg.n_kv_heads);
        let kv_dim = cfg.kv_dim();
        let group = nh / nkv;
        let d_ff = cfg.d_ff;
        let vocab = cfg.vocab_size;
        let eps = cfg.norm_eps;
        let pos0 = cache.len();
        let scale = 1.0 / (hd as f32).sqrt();
        let w = &self.weights;

        let mut x = vec![0.0f32; t * d];
        for (row, &id) in x.chunks_exact_mut(d).zip(tokens) {
            let id = id as usize;
            row.copy_from_slice(&w.embed[id * d..(id + 1) * d]);
        }
        let mut normed = vec![0.0f32; t * d];
        let mut q = vec![0.0f32; t * d];
        let mut k = vec![0.0f32; t * kv_dim];
        let mut v = vec![0.0f32; t * kv_dim];
        let mut context = vec![0.0f32; t * d];
        let mut projected = vec![0.0f32; t * d];
        let mut gate = vec![0.0f32; t * d_ff];
        let mut up = vec![0.0f32; t * d_ff];
        let mut scores = vec![0.0f32; pos0 + t];

        for (layer_index, layer) in w.layers.iter().enumerate() {
            rms_norm(&x, d, &layer.attn_norm, eps, &mut normed);
            matmul(&normed, t, d, &layer.q, d, &mut q);
            matmul(&normed, t, d, &layer.k, kv_dim, &mut k);
            matmul(&normed, t, d, &layer.v, kv_dim, &mut v);
            for i in 0..t {
                let pos = pos0 + i;
                for head in 0..nh {
                    let at = i * d + head * hd;
                    self.rope.rotate(&mut q[at..at + hd], pos);
                }
                for head in 0..nkv {
                    let at = i * kv_dim + head * hd;
                    self.rope.rotate(&mut k[at..at + hd], pos);
                }
            }
            cache.append(layer_index, &k, &v);
            let keys = cache.keys(layer_index);
            let values = cache.values(layer_index);

            for i in 0..t {
                let visible = pos0 + i + 1;
                for head in 0..nh {
                    // Consecutive query heads share one key/value head.
                    let kv_head = head / group;
                    let at = i * d + head * hd;
                    let q_head = &q[at..at + hd];
                    let weights = &mut scores[..visible];
                    for (j, score) in weights.iter_mut().enumerate() {
                        let from = j * kv_dim + kv_head * hd;
                        *score = dot(q_head, &keys[from..from + hd]) * scale;
                    }
                    softmax(weights);
                    let out = &mut context[at..at + hd];
                    out.fill(0.0);
                    for (j, &p) in weights.iter().enumerate() {
                        let from = j * kv_dim + kv_head * hd;
                        for (o, &value) in out.iter_mut().zip(&values[from..from + hd]) {
                            *o += p * value;
                        }
                    }
                }
            }
            matmul(&context, t, d, &layer.o, d, &mut projected);
            for (xv, &pv) in x.iter_mut().zip(&projected) {
                *xv += pv;
            }

            rms_norm(&x, d, &layer.mlp_norm, eps, &mut normed);
            matmul(&normed, t, d, &layer.gate, d_ff, &mut gate);
            matmul(&normed, t, d, &layer.up, d_ff, &mut up);
            for (g, &u) in gate.iter_mut().zip(&up) {
                *g = silu(*g) * u;
            }
            matmul(&gate, t, d_ff, &layer.down, d, &mut projected);
            for (xv, &pv) in x.iter_mut().zip(&projected) {
                *xv += pv;
            }
        }
        cache.commit(t);

        let first_row = if all_positions { 0 } else { t - 1 };
        let rows = t - first_row;
        let mut final_rows = vec![0.0f32; rows * d];
        rms_norm(&x[first_row * d..], d, &w.final_norm, eps, &mut final_rows);
        let mut logits = vec![0.0f32; rows * vocab];
        match &w.lm_head {
            Some(head) => matmul(&final_rows, rows, d, head, vocab, &mut logits),
            None => {
                // Tied: the logit of a token is the dot product with its embedding row.
                for (row, out) in final_rows.chunks_exact(d).zip(logits.chunks_exact_mut(vocab)) {
                    for (logit, embedding) in out.iter_mut().zip(w.embed.chunks_exact(d)) {
                        *logit = dot(row, embedding);
                    }
                }
            }
        }
        Ok(logits)
    }
}
