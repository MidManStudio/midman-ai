// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-inference.md, section "cache.rs"
// ============================================================================
//! The key/value cache of a generation.

use midman_model_config::ModelConfig;

/// The keys and values every layer has computed for the positions fed so far.
///
/// Each layer holds two `Vec<f32>` laid out as `[position][kv_head][head_dim]`, so feeding a
/// token appends one row to the end and [`KvCache::truncate`] is a cut. Keys are stored after
/// the rotary rotation, so they are never rotated again.
///
/// Between calls to the engine every layer holds exactly `len * kv_dim` values, where
/// `kv_dim = n_kv_heads * head_dim`.
#[derive(Debug, Clone)]
pub struct KvCache {
    n_layers: usize,
    kv_dim: usize,
    max_seq_len: usize,
    len: usize,
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
}

impl KvCache {
    /// An empty cache for a model of this shape. Memory is taken as positions arrive, not up
    /// front.
    pub fn new(config: &ModelConfig) -> KvCache {
        KvCache {
            n_layers: config.n_layers,
            kv_dim: config.kv_dim(),
            max_seq_len: config.max_seq_len,
            len: 0,
            keys: vec![Vec::new(); config.n_layers],
            values: vec![Vec::new(); config.n_layers],
        }
    }

    /// How many positions have been fed.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether nothing has been fed.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The most positions the model can hold (`max_seq_len`).
    pub fn capacity(&self) -> usize {
        self.max_seq_len
    }

    /// How many more positions fit.
    pub fn remaining(&self) -> usize {
        self.max_seq_len - self.len
    }

    /// Forgets everything. The memory is kept for the next generation.
    pub fn clear(&mut self) {
        self.truncate(0);
    }

    /// Keeps the first `len` positions and forgets the rest, so the next token fed lands at
    /// position `len`. Does nothing if `len` is not below the current length.
    pub fn truncate(&mut self, len: usize) {
        if len >= self.len {
            return;
        }
        self.len = len;
        for layer in self.keys.iter_mut().chain(self.values.iter_mut()) {
            layer.truncate(len * self.kv_dim);
        }
    }

    /// The bytes the stored keys and values take now: `2 * n_layers * len * kv_dim * 4`.
    pub fn bytes(&self) -> usize {
        2 * self.n_layers * self.len * self.kv_dim * std::mem::size_of::<f32>()
    }

    /// Whether this cache was made for a model of this shape.
    pub(crate) fn fits(&self, config: &ModelConfig) -> bool {
        self.n_layers == config.n_layers
            && self.kv_dim == config.kv_dim()
            && self.max_seq_len == config.max_seq_len
    }

    /// Adds the rows of the tokens being fed to one layer. `keys` and `values` hold one row
    /// of `kv_dim` values per token.
    pub(crate) fn append(&mut self, layer: usize, keys: &[f32], values: &[f32]) {
        debug_assert_eq!(keys.len(), values.len());
        self.keys[layer].extend_from_slice(keys);
        self.values[layer].extend_from_slice(values);
    }

    /// Every key of one layer, including the rows `append` added in this pass.
    pub(crate) fn keys(&self, layer: usize) -> &[f32] {
        &self.keys[layer]
    }

    /// Every value of one layer, including the rows `append` added in this pass.
    pub(crate) fn values(&self, layer: usize) -> &[f32] {
        &self.values[layer]
    }

    /// Counts `tokens` more positions as fed, once every layer has appended its rows.
    pub(crate) fn commit(&mut self, tokens: usize) {
        self.len += tokens;
        debug_assert!(self.keys.iter().all(|k| k.len() == self.len * self.kv_dim));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> ModelConfig {
        ModelConfig {
            vocab_size: 10,
            d_model: 8,
            n_layers: 3,
            n_heads: 4,
            n_kv_heads: 2,
            d_ff: 16,
            max_seq_len: 6,
            rope_theta: 10_000.0,
            norm_eps: 1e-5,
            tie_embeddings: true,
        }
    }

    fn feed(cache: &mut KvCache, tokens: usize) {
        let kv_dim = 4;
        for layer in 0..3 {
            let rows = vec![layer as f32; tokens * kv_dim];
            cache.append(layer, &rows, &rows);
        }
        cache.commit(tokens);
    }

    #[test]
    fn a_new_cache_is_empty_and_has_the_models_capacity() {
        let cache = KvCache::new(&config());
        assert!(cache.is_empty());
        assert_eq!((cache.len(), cache.capacity(), cache.remaining(), cache.bytes()), (0, 6, 6, 0));
    }

    #[test]
    fn feeding_grows_the_length_and_the_bytes() {
        let mut cache = KvCache::new(&config());
        feed(&mut cache, 2);
        assert_eq!((cache.len(), cache.remaining()), (2, 4));
        // 2 (keys and values) * 3 layers * 2 positions * 4 values * 4 bytes.
        assert_eq!(cache.bytes(), 2 * 3 * 2 * 4 * 4);
        assert_eq!(cache.keys(1).len(), 2 * 4);
        assert!(cache.values(2).iter().all(|&v| v == 2.0));
    }

    #[test]
    fn truncate_cuts_every_layer_and_never_grows() {
        let mut cache = KvCache::new(&config());
        feed(&mut cache, 4);
        cache.truncate(10); // not below the length: nothing happens
        assert_eq!(cache.len(), 4);
        cache.truncate(1);
        assert_eq!(cache.len(), 1);
        for layer in 0..3 {
            assert_eq!(cache.keys(layer).len(), 4);
            assert_eq!(cache.values(layer).len(), 4);
        }
        feed(&mut cache, 1); // lands at position 1
        assert_eq!(cache.len(), 2);
    }

    #[test]
    fn clear_empties_it() {
        let mut cache = KvCache::new(&config());
        feed(&mut cache, 3);
        cache.clear();
        assert!(cache.is_empty());
        assert_eq!(cache.bytes(), 0);
        assert!(cache.keys(0).is_empty());
    }

    #[test]
    fn a_cache_knows_which_model_shape_it_belongs_to() {
        let cache = KvCache::new(&config());
        assert!(cache.fits(&config()));
        for change in [
            ModelConfig { n_layers: 2, ..config() },
            ModelConfig { n_kv_heads: 1, ..config() },
            ModelConfig { max_seq_len: 7, ..config() },
        ] {
            assert!(!cache.fits(&change));
        }
    }
}
