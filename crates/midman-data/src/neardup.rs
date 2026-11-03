// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-data.md, section "neardup.rs"
// ============================================================================
//! Near-duplicate detection with MinHash and banded locality-sensitive hashing.
//!
//! A document is cut into overlapping runs of words ("shingles"). Two documents are alike
//! to the degree that they share shingles (their Jaccard similarity). A MinHash signature
//! keeps, for each of many hash functions, the smallest hash over a document's shingles;
//! the fraction of signature slots two documents agree on estimates their similarity.
//! Signatures are cut into bands, and two documents that agree on a whole band become
//! candidates, so a new document is compared with a few earlier ones, not all of them.

use std::collections::HashMap;
use std::hash::BuildHasherDefault;

use midman_foundation::{Error, Result};

use crate::dedup::PassThrough;

/// The settings of a [`NearDedup`].
///
/// Two documents with similarity `s` share a band with probability `1 - (1 - s^rows)^bands`.
/// With the defaults (16 bands of 8 rows) that is about 0.95 at `s = 0.8`, 0.9999 at 0.9,
/// 0.24 at 0.6 and 0.06 at 0.5; a document that shares a band only counts as a duplicate if
/// the similarity estimated from the whole signature reaches the threshold.
#[derive(Clone, Debug, PartialEq)]
pub struct NearDupConfig {
    /// Words in a shingle.
    pub shingle_words: usize,
    /// Bands the signature is cut into.
    pub bands: usize,
    /// Signature slots in a band; the signature has `bands * rows` slots.
    pub rows: usize,
    /// Smallest estimated similarity that makes a candidate a duplicate.
    pub threshold: f64,
    /// A document with fewer distinct shingles than this is left out of the comparison
    /// (it is still caught by exact deduplication if it is identical).
    pub min_shingles: usize,
}

impl Default for NearDupConfig {
    fn default() -> Self {
        NearDupConfig { shingle_words: 5, bands: 16, rows: 8, threshold: 0.8, min_shingles: 10 }
    }
}

impl NearDupConfig {
    /// Slots in a signature.
    pub fn permutations(&self) -> usize {
        self.bands * self.rows
    }

    /// Checks the settings.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`] if a count is 0, the threshold is not in
    /// `(0, 1]`, or the signature would be too large to index.
    pub fn validate(&self) -> Result<()> {
        if self.shingle_words == 0 || self.bands == 0 || self.rows == 0 || self.min_shingles == 0 {
            return Err(Error::invalid(
                "shingle_words, bands, rows and min_shingles must each be at least 1",
            ));
        }
        if !(self.threshold > 0.0 && self.threshold <= 1.0) {
            return Err(Error::invalid("the threshold must be above 0 and at most 1"));
        }
        let too_large = match self.bands.checked_mul(self.rows) {
            Some(slots) => slots > 4096,
            None => true,
        };
        if too_large {
            return Err(Error::invalid("bands times rows must be at most 4096"));
        }
        Ok(())
    }
}

/// What [`NearDedup::check_insert`] decided about a document.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum NearVerdict {
    /// Not like any earlier document; it was indexed under this number.
    New(usize),
    /// Like the earlier document `of` (the number it was indexed under), with this estimated
    /// similarity. It was not indexed.
    Duplicate {
        /// The number of the earlier document.
        of: usize,
        /// The fraction of signature slots the two agree on.
        similarity: f64,
    },
    /// Too short to compare (see [`NearDupConfig::min_shingles`]); it was not indexed.
    Skipped,
}

/// Finds documents that are nearly the same as one seen before.
///
/// ```
/// use midman_data::{NearDedup, NearVerdict};
///
/// let mut dedup = NearDedup::default();
/// let text: String = (0..60).map(|i| format!("word{i} ")).collect();
/// assert_eq!(dedup.check_insert(&text), NearVerdict::New(0));
/// let again = format!("{text} extra");
/// assert!(matches!(dedup.check_insert(&again), NearVerdict::Duplicate { of: 0, .. }));
/// ```
///
/// Words are runs of letters, digits and `_`; everything else, including spacing, is
/// ignored, so a reformatted file is the same file. Memory is about 1 KB per indexed document.
/// The result depends only on the settings and the order of the documents: the first copy
/// of a group is the one that stays.
pub struct NearDedup {
    config: NearDupConfig,
    seeds: Vec<u64>,
    /// The signatures of the indexed documents, `permutations` slots each, one after another.
    signatures: Vec<u32>,
    /// Band key to the first indexed document that had it.
    buckets: HashMap<u64, u32, BuildHasherDefault<PassThrough>>,
    documents: usize,
    duplicates: u64,
    skipped: u64,
}

impl Default for NearDedup {
    fn default() -> Self {
        NearDedup::new(NearDupConfig::default()).expect("the default settings are valid")
    }
}

impl NearDedup {
    /// An empty index.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`] if `config` does not pass [`NearDupConfig::validate`].
    pub fn new(config: NearDupConfig) -> Result<Self> {
        config.validate()?;
        // One fixed seed per signature slot, from a SplitMix64 stream, so every run and
        // every machine uses the same hash functions.
        let mut state = 0x6d69_646d_616e_6e64u64;
        let seeds = (0..config.permutations())
            .map(|_| {
                state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
                mix(state)
            })
            .collect();
        Ok(NearDedup {
            config,
            seeds,
            signatures: Vec::new(),
            buckets: HashMap::default(),
            documents: 0,
            duplicates: 0,
            skipped: 0,
        })
    }

    /// The settings.
    pub fn config(&self) -> &NearDupConfig {
        &self.config
    }

    /// The MinHash signature of `text`, or `None` if it has fewer distinct shingles than
    /// [`NearDupConfig::min_shingles`].
    pub fn signature(&self, text: &str) -> Option<Vec<u32>> {
        let shingles = shingles(text, self.config.shingle_words);
        if shingles.len() < self.config.min_shingles {
            return None;
        }
        let mut signature = vec![u32::MAX; self.seeds.len()];
        for &shingle in &shingles {
            for (slot, &seed) in signature.iter_mut().zip(&self.seeds) {
                let value = (mix(shingle ^ seed) >> 32) as u32;
                if value < *slot {
                    *slot = value;
                }
            }
        }
        Some(signature)
    }

    /// Compares `text` with the indexed documents. If none is like it, indexes it.
    pub fn check_insert(&mut self, text: &str) -> NearVerdict {
        let Some(signature) = self.signature(text) else {
            self.skipped += 1;
            return NearVerdict::Skipped;
        };
        if let Some((of, similarity)) = self.best_match(&signature) {
            self.duplicates += 1;
            return NearVerdict::Duplicate { of, similarity };
        }
        NearVerdict::New(self.insert_signature(&signature))
    }

    /// Indexes `text` without comparing it, and returns its number, or `None` if it is too
    /// short. For documents that must be remembered even if they resemble each other, such
    /// as a held-out set.
    pub fn add(&mut self, text: &str) -> Option<usize> {
        match self.signature(text) {
            Some(signature) => Some(self.insert_signature(&signature)),
            None => {
                self.skipped += 1;
                None
            }
        }
    }

    /// Number of documents indexed.
    pub fn documents(&self) -> usize {
        self.documents
    }

    /// Number of documents [`NearDedup::check_insert`] called duplicates.
    pub fn duplicates(&self) -> u64 {
        self.duplicates
    }

    /// Number of documents that were too short to compare.
    pub fn skipped(&self) -> u64 {
        self.skipped
    }

    fn band_keys<'a>(&'a self, signature: &'a [u32]) -> impl Iterator<Item = u64> + 'a {
        signature.chunks_exact(self.config.rows).enumerate().map(|(band, rows)| {
            let mut key = mix(band as u64 ^ 0x5851_f42d_4c95_7f2d);
            for &value in rows {
                key = mix(key ^ u64::from(value));
            }
            key
        })
    }

    fn similarity(&self, document: usize, signature: &[u32]) -> f64 {
        let n = self.seeds.len();
        let stored = &self.signatures[document * n..(document + 1) * n];
        let same = stored.iter().zip(signature).filter(|(a, b)| a == b).count();
        same as f64 / n as f64
    }

    fn best_match(&self, signature: &[u32]) -> Option<(usize, f64)> {
        let mut best: Option<(usize, f64)> = None;
        for key in self.band_keys(signature) {
            let Some(&candidate) = self.buckets.get(&key) else {
                continue;
            };
            let candidate = candidate as usize;
            let similarity = self.similarity(candidate, signature);
            if similarity < self.config.threshold {
                continue;
            }
            match best {
                Some((_, so_far)) if so_far >= similarity => {}
                _ => best = Some((candidate, similarity)),
            }
        }
        best
    }

    fn insert_signature(&mut self, signature: &[u32]) -> usize {
        let id = self.documents;
        let tag = u32::try_from(id).expect("fewer than 2^32 documents");
        let keys: Vec<u64> = self.band_keys(signature).collect();
        for key in keys {
            self.buckets.entry(key).or_insert(tag);
        }
        self.signatures.extend_from_slice(signature);
        self.documents += 1;
        id
    }
}

/// The finalizer of SplitMix64: a fast, well-mixed 64-bit permutation.
fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// FNV-1a over bytes.
pub(crate) fn fnv1a(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for &byte in bytes {
        hash = (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// The distinct shingles of `text`, as sorted hashes. A text with fewer words than a
/// shingle has one shingle of all its words; a text with no words has none.
fn shingles(text: &str, words_per_shingle: usize) -> Vec<u64> {
    let words: Vec<u64> = text
        .split(|c: char| !(c.is_alphanumeric() || c == '_'))
        .filter(|word| !word.is_empty())
        .map(|word| fnv1a(word.as_bytes()))
        .collect();
    if words.is_empty() {
        return Vec::new();
    }
    let size = words_per_shingle.min(words.len());
    let mut hashes: Vec<u64> = words
        .windows(size)
        .map(|window| window.iter().fold(0xcbf2_9ce4_8422_2325u64, |hash, &word| mix(hash ^ word)))
        .collect();
    hashes.sort_unstable();
    hashes.dedup();
    hashes
}

#[cfg(test)]
mod tests {
    use super::*;
    use midman_foundation::Rng;

    /// `n` distinct words starting at `start`: `w<start>`, `w<start+1>`, ...
    fn words(start: usize, n: usize) -> String {
        (start..start + n).map(|i| format!("w{i} ")).collect::<Vec<_>>().concat()
    }

    #[test]
    fn identical_text_is_a_duplicate_with_similarity_one() {
        let mut dedup = NearDedup::default();
        let text = words(0, 100);
        assert_eq!(dedup.check_insert(&text), NearVerdict::New(0));
        assert_eq!(dedup.check_insert(&text), NearVerdict::Duplicate { of: 0, similarity: 1.0 });
        assert_eq!((dedup.documents(), dedup.duplicates(), dedup.skipped()), (1, 1, 0));
    }

    #[test]
    fn spacing_punctuation_and_line_breaks_do_not_matter() {
        let mut dedup = NearDedup::default();
        let a = format!("fn add(a: i32, b: i32) -> i32 {{ a + b }}\n{}", words(0, 80));
        let b = a.replace(' ', "\n\t  ").replace(',', " ; ").replace("->", "=>");
        assert_eq!(dedup.check_insert(&a), NearVerdict::New(0));
        assert!(matches!(dedup.check_insert(&b), NearVerdict::Duplicate { of: 0, .. }));
    }

    #[test]
    fn a_small_edit_is_a_duplicate_and_a_large_one_is_not() {
        let base = words(0, 400);
        // Change 4 words in the middle: about 20 of 400 shingles differ.
        let edited = base.replace("w200 w201 w202 w203 ", "x1 x2 x3 x4 ");
        // Replace the second half: about half the shingles differ.
        let halved = format!("{}{}", words(0, 200), words(5000, 200));
        let mut dedup = NearDedup::default();
        assert_eq!(dedup.check_insert(&base), NearVerdict::New(0));
        match dedup.check_insert(&edited) {
            NearVerdict::Duplicate { of: 0, similarity } => assert!(similarity > 0.8),
            other => panic!("expected a duplicate, got {other:?}"),
        }
        assert!(matches!(dedup.check_insert(&halved), NearVerdict::New(1)));
    }

    #[test]
    fn unrelated_documents_are_new_and_numbered_in_order() {
        let mut dedup = NearDedup::default();
        for k in 0..5 {
            assert_eq!(dedup.check_insert(&words(k * 1000, 100)), NearVerdict::New(k));
        }
        assert_eq!(dedup.documents(), 5);
        assert_eq!(dedup.duplicates(), 0);
    }

    #[test]
    fn short_documents_are_skipped_and_not_indexed() {
        let mut dedup = NearDedup::default();
        // 14 words make 10 shingles of 5: exactly enough. 13 make 9: too few.
        assert_eq!(dedup.check_insert(&words(0, 14)), NearVerdict::New(0));
        assert_eq!(dedup.check_insert(&words(100, 13)), NearVerdict::Skipped);
        assert_eq!(dedup.check_insert(&words(100, 13)), NearVerdict::Skipped);
        assert_eq!(dedup.check_insert("!!! ... ---"), NearVerdict::Skipped);
        assert_eq!((dedup.documents(), dedup.skipped()), (1, 3));
        assert_eq!(dedup.add(&words(100, 13)), None);
        assert_eq!(dedup.skipped(), 4);
    }

    #[test]
    fn a_text_with_fewer_words_than_a_shingle_is_one_shingle() {
        let config = NearDupConfig { min_shingles: 1, ..NearDupConfig::default() };
        let mut dedup = NearDedup::new(config).unwrap();
        assert_eq!(dedup.check_insert("one two three"), NearVerdict::New(0));
        assert!(matches!(
            dedup.check_insert("one,two;three"),
            NearVerdict::Duplicate { of: 0, .. }
        ));
        assert_eq!(dedup.check_insert("one two four"), NearVerdict::New(1));
    }

    #[test]
    fn add_indexes_without_comparing_and_later_documents_match_it() {
        let mut dedup = NearDedup::default();
        let text = words(0, 100);
        assert_eq!(dedup.add(&text), Some(0));
        assert_eq!(dedup.add(&text), Some(1));
        assert_eq!(dedup.documents(), 2);
        assert_eq!(dedup.duplicates(), 0);
        // The first of the two copies is the one found (equal similarity keeps the earlier).
        assert!(matches!(dedup.check_insert(&text), NearVerdict::Duplicate { of: 0, .. }));
    }

    #[test]
    fn a_similarity_equal_to_the_threshold_counts() {
        let config = NearDupConfig { threshold: 1.0, ..Default::default() };
        let mut dedup = NearDedup::new(config).unwrap();
        let text = words(0, 100);
        assert_eq!(dedup.check_insert(&text), NearVerdict::New(0));
        assert_eq!(dedup.check_insert(&text), NearVerdict::Duplicate { of: 0, similarity: 1.0 });
        // A text that is half different is not a duplicate at that threshold.
        let half = format!("{}{}", words(0, 50), words(9000, 50));
        assert!(matches!(dedup.check_insert(&half), NearVerdict::New(1)));
    }

    #[test]
    fn the_best_of_several_candidates_is_reported() {
        // `near` shares 90 of 100 shingles' worth with `query`; `far` shares half.
        let query = words(0, 200);
        let near = format!("{}{}", words(0, 190), words(9000, 10));
        let far = format!("{}{}", words(0, 100), words(7000, 100));
        let mut dedup =
            NearDedup::new(NearDupConfig { threshold: 0.3, ..Default::default() }).unwrap();
        assert_eq!(dedup.add(&far), Some(0));
        assert_eq!(dedup.add(&near), Some(1));
        match dedup.check_insert(&query) {
            NearVerdict::Duplicate { of, similarity } => {
                assert_eq!(of, 1);
                assert!(similarity > 0.6);
            }
            other => panic!("expected a duplicate, got {other:?}"),
        }
    }

    #[test]
    fn the_estimate_is_close_to_the_true_similarity() {
        // Two sequences of distinct words overlapping in `shared` positions out of `total`:
        // the shingle sets are close to Jaccard shared/(2*total-shared) apart from the edges.
        let dedup = NearDedup::new(NearDupConfig {
            shingle_words: 1,
            min_shingles: 1,
            ..Default::default()
        })
        .unwrap();
        for shared in [300usize, 360, 190, 100] {
            let total = 400;
            let a = words(0, total);
            let b = format!("{}{}", words(0, shared), words(10_000, total - shared));
            let (sa, sb) = (dedup.signature(&a).unwrap(), dedup.signature(&b).unwrap());
            let estimate =
                sa.iter().zip(&sb).filter(|(x, y)| x == y).count() as f64 / sa.len() as f64;
            let jaccard = shared as f64 / (2 * total - shared) as f64;
            assert!(
                (estimate - jaccard).abs() < 0.12,
                "shared {shared}: estimate {estimate}, true {jaccard}"
            );
        }
    }

    #[test]
    fn nearly_every_close_pair_is_found_and_no_distant_one() {
        let mut rng = Rng::seed_from_u64(7);
        let vocabulary: Vec<String> = (0..5000).map(|i| format!("tok{i}")).collect();
        let make =
            |rng: &mut Rng, n: usize| -> Vec<usize> { (0..n).map(|_| rng.below(5000)).collect() };
        let render = |ids: &[usize]| -> String {
            ids.iter().map(|&i| format!("{} ", vocabulary[i])).collect::<Vec<_>>().concat()
        };
        let (mut found, mut false_alarms) = (0, 0);
        let trials = 60;
        for _ in 0..trials {
            let a = make(&mut rng, 300);
            // Three words replaced: about 15 of 300 shingles change, similarity about 0.9.
            let mut b = a.clone();
            for _ in 0..3 {
                let at = rng.below(b.len());
                b[at] = rng.below(5000);
            }
            let c = make(&mut rng, 300);
            let mut dedup = NearDedup::default();
            dedup.check_insert(&render(&a));
            if matches!(dedup.check_insert(&render(&b)), NearVerdict::Duplicate { .. }) {
                found += 1;
            }
            if matches!(dedup.check_insert(&render(&c)), NearVerdict::Duplicate { .. }) {
                false_alarms += 1;
            }
        }
        assert!(found >= trials - 2, "found {found} of {trials}");
        assert_eq!(false_alarms, 0);
    }

    #[test]
    fn signatures_are_the_same_on_every_run() {
        let a = NearDedup::default();
        let b = NearDedup::default();
        let text = words(0, 50);
        assert_eq!(a.signature(&text), b.signature(&text));
        assert_eq!(a.signature(&text).unwrap().len(), 128);
    }

    #[test]
    fn the_hash_functions_match_an_independent_implementation() {
        // Values from a separate Python implementation of the same definitions. The FNV-1a
        // value of "abc" is also the published test vector for the 64-bit hash.
        assert_eq!(mix(0), 0);
        assert_eq!(mix(1), 0x5692_161d_100b_05e5);
        assert_eq!(mix(0xdead_beef), 0x4e06_2702_ec92_9eea);
        assert_eq!(fnv1a(b"abc"), 0xe71f_a219_0541_574b);
        assert_eq!(fnv1a(b""), 0xcbf2_9ce4_8422_2325);
        let dedup = NearDedup::default();
        assert_eq!(
            dedup.seeds[..3],
            [0x99bf_ff1d_2778_ae1b, 0x268d_7d10_0f53_cb3e, 0x4c8e_2efe_656a_1007]
        );
        assert_eq!(
            shingles("a b c d e f g h", 3),
            [
                0x56b8_fbb0_aaff_0f42,
                0x68b5_cda9_709c_1f01,
                0xcd02_0ef9_a3d3_7898,
                0xe568_b117_2e85_b383,
                0xeb17_bd56_1e05_7783,
                0xffa6_d3c8_cd24_8177
            ]
        );
        let text = "fn main() { let x = foo_bar(1, 2); println!(\"{}\", x + 42); } // naïve ünï \
                    日本語 words here and there more words to make enough shingles for the test case";
        assert_eq!(shingles(text, 5).len(), 23);
        let signature = dedup.signature(text).unwrap();
        assert_eq!(
            signature[..6],
            [109_476_386, 59_097_011, 311_307_738, 194_986_526, 499_252_398, 329_460_922]
        );
        assert_eq!(signature[126..], [395_218_784, 87_972_712]);
    }

    #[test]
    fn settings_are_checked() {
        let bad = [
            NearDupConfig { shingle_words: 0, ..Default::default() },
            NearDupConfig { bands: 0, ..Default::default() },
            NearDupConfig { rows: 0, ..Default::default() },
            NearDupConfig { min_shingles: 0, ..Default::default() },
            NearDupConfig { threshold: 0.0, ..Default::default() },
            NearDupConfig { threshold: 1.5, ..Default::default() },
            NearDupConfig { threshold: f64::NAN, ..Default::default() },
            NearDupConfig { bands: 100, rows: 100, ..Default::default() },
        ];
        for config in bad {
            assert!(NearDedup::new(config.clone()).is_err(), "{config:?}");
        }
        assert!(NearDupConfig { threshold: 1.0, bands: 64, rows: 64, ..Default::default() }
            .validate()
            .is_ok());
        assert_eq!(NearDupConfig::default().permutations(), 128);
    }

    #[test]
    fn shingles_are_distinct_sorted_and_depend_on_word_order() {
        let s = shingles("a b c d e f", 3);
        assert_eq!(s.len(), 4);
        assert!(s.windows(2).all(|w| w[0] < w[1]));
        assert_ne!(shingles("a b c", 3), shingles("c b a", 3));
        // Repeated runs of words give fewer distinct shingles than windows.
        assert_eq!(shingles("a a a a a a a", 3).len(), 1);
        assert!(shingles("", 3).is_empty());
        assert!(shingles("-- ,, ..", 3).is_empty());
        // Underscores and digits are word characters; other symbols are not.
        assert_eq!(shingles("snake_case x1", 1), shingles("snake_case; x1!", 1));
    }
}
