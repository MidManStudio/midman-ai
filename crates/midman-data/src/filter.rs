// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-data.md, section "filter.rs"
// ============================================================================
//! The quality filters and near-duplicate detection together, over a stream of documents.

use std::collections::BTreeMap;

use crate::neardup::{NearDedup, NearVerdict};
use crate::quality::{QualityPolicy, Rejection};

/// Where an indexed document came from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Origin {
    /// The caller's number for the source (repository) of the document.
    pub source: usize,
    /// Whether it is a held-out document.
    pub held_out: bool,
    /// Its path.
    pub path: String,
}

/// What [`CorpusFilter::judge`] decided.
#[derive(Clone, Debug, PartialEq)]
pub enum Decision {
    /// Keep the document.
    Keep,
    /// Leave it out: it broke a quality rule (the first one it broke).
    Quality(Rejection),
    /// Leave it out: it is nearly the same as an earlier document.
    NearDuplicate {
        /// The number of the earlier document, for [`CorpusFilter::origin`].
        of: usize,
        /// The estimated similarity.
        similarity: f64,
    },
}

/// Counts of files and bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Tally {
    /// Documents.
    pub files: u64,
    /// Their size in bytes.
    pub bytes: u64,
}

impl Tally {
    /// Counts one more document of `bytes` bytes.
    pub fn add(&mut self, bytes: usize) {
        self.files += 1;
        self.bytes += bytes as u64;
    }
}

/// Applies [`QualityPolicy`] and [`NearDedup`] to documents one at a time.
///
/// Held-out documents are given first with [`CorpusFilter::add_held_out`]. They are never
/// judged, so the held-out set is the same with the filters on and off, but they are
/// remembered, and a training document that is nearly one of them is left out. Whole-source
/// holdout keeps a repository out of training, not the copies of its files that other
/// repositories carry.
///
/// ```
/// use midman_data::{CorpusFilter, Decision, NearDedup};
///
/// let mut filter = CorpusFilter::new(true, Some(NearDedup::default()));
/// assert_eq!(filter.judge(0, "a.rs", "fn main() {}\n"), Decision::Keep);
/// assert!(matches!(
///     filter.judge(0, "b.rs", "// @generated\nfn main() {}\n"),
///     Decision::Quality(_)
/// ));
/// ```
pub struct CorpusFilter {
    quality: bool,
    near: Option<NearDedup>,
    origins: Vec<Origin>,
    flagged: BTreeMap<&'static str, Tally>,
    markers: BTreeMap<&'static str, u64>,
}

impl CorpusFilter {
    /// A filter that applies the quality rules if `quality` is set (the policy for each
    /// document comes from its path, see [`QualityPolicy::for_path`]) and the near-duplicate
    /// check if `near` is given.
    pub fn new(quality: bool, near: Option<NearDedup>) -> Self {
        CorpusFilter {
            quality,
            near,
            origins: Vec::new(),
            flagged: BTreeMap::new(),
            markers: BTreeMap::new(),
        }
    }

    /// Remembers a held-out document so training documents like it can be found. Does
    /// nothing without a near-duplicate check, and for a document too short to compare.
    pub fn add_held_out(&mut self, source: usize, path: &str, text: &str) {
        let Some(near) = self.near.as_mut() else {
            return;
        };
        if let Some(index) = near.add(text) {
            debug_assert_eq!(index, self.origins.len());
            self.origins.push(Origin { source, held_out: true, path: path.to_string() });
        }
    }

    /// Decides about one training document. A document that is kept is remembered, so a
    /// later copy of it is left out.
    pub fn judge(&mut self, source: usize, path: &str, text: &str) -> Decision {
        if self.quality {
            let rules = QualityPolicy::for_path(path).evaluate(text);
            for rule in &rules {
                self.flagged.entry(rule.name()).or_default().add(text.len());
                if let Rejection::Generated(marker) = rule {
                    *self.markers.entry(marker).or_default() += 1;
                }
            }
            if let Some(&first) = rules.first() {
                return Decision::Quality(first);
            }
        }
        let Some(near) = self.near.as_mut() else {
            return Decision::Keep;
        };
        match near.check_insert(text) {
            NearVerdict::New(index) => {
                debug_assert_eq!(index, self.origins.len());
                self.origins.push(Origin { source, held_out: false, path: path.to_string() });
                Decision::Keep
            }
            NearVerdict::Duplicate { of, similarity } => Decision::NearDuplicate { of, similarity },
            NearVerdict::Skipped => Decision::Keep,
        }
    }

    /// Where the document numbered `index` (the `of` of a [`Decision::NearDuplicate`]) came from.
    pub fn origin(&self, index: usize) -> Option<&Origin> {
        self.origins.get(index)
    }

    /// How many documents broke each quality rule, by rule name. A document that broke
    /// several is counted under each.
    pub fn flagged(&self) -> &BTreeMap<&'static str, Tally> {
        &self.flagged
    }

    /// How many documents were found with each generated-file phrase (the first phrase in
    /// the first line that has one).
    pub fn marker_counts(&self) -> &BTreeMap<&'static str, u64> {
        &self.markers
    }

    /// The near-duplicate index, if there is one.
    pub fn near(&self) -> Option<&NearDedup> {
        self.near.as_ref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `n` distinct words, ten to a line, so that the line rules have nothing to say.
    fn words(start: usize, n: usize) -> String {
        (start..start + n)
            .map(|i| if (i - start) % 10 == 9 { format!("w{i}\n") } else { format!("w{i} ") })
            .collect()
    }

    #[test]
    fn with_everything_off_every_document_is_kept() {
        let mut filter = CorpusFilter::new(false, None);
        let junk = format!("// @generated\n{}\n", "-".repeat(3000));
        assert_eq!(filter.judge(0, "a.rs", &junk), Decision::Keep);
        assert_eq!(filter.judge(0, "a.rs", &junk), Decision::Keep);
        assert!(filter.flagged().is_empty());
        assert!(filter.near().is_none());
    }

    #[test]
    fn quality_rejects_by_the_first_rule_and_tallies_every_rule() {
        let mut filter = CorpusFilter::new(true, None);
        let text = format!("// generated by x\n{}\n", "-".repeat(1500));
        let size = text.len() as u64;
        assert_eq!(
            filter.judge(3, "x.rs", &text),
            Decision::Quality(Rejection::Generated("generated by"))
        );
        let names: Vec<_> = filter.flagged().keys().copied().collect();
        assert_eq!(names, ["few-alphanumerics", "generated", "long-average-line", "long-line"]);
        assert_eq!(filter.flagged()["generated"], Tally { files: 1, bytes: size });
        let mut t = Tally::default();
        t.add(5);
        t.add(7);
        assert_eq!(t, Tally { files: 2, bytes: 12 });
        assert_eq!(filter.marker_counts()["generated by"], 1);
        assert_eq!(filter.judge(3, "ok.rs", "fn a() {}\n"), Decision::Keep);
    }

    #[test]
    fn the_policy_follows_the_path() {
        let mut filter = CorpusFilter::new(true, None);
        let paragraph = format!("{}\n", "word ".repeat(600));
        assert_eq!(filter.judge(0, "README.md", &paragraph), Decision::Keep);
        assert!(matches!(
            filter.judge(0, "main.rs", &paragraph),
            Decision::Quality(Rejection::LongLine(_))
        ));
    }

    #[test]
    fn a_near_copy_is_left_out_and_points_at_the_first() {
        let mut filter = CorpusFilter::new(false, Some(NearDedup::default()));
        let text = words(0, 100);
        assert_eq!(filter.judge(1, "one/a.rs", &text), Decision::Keep);
        match filter.judge(2, "two/a.rs", &format!("{text} more")) {
            Decision::NearDuplicate { of, similarity } => {
                assert!(similarity > 0.8);
                assert_eq!(
                    filter.origin(of),
                    Some(&Origin { source: 1, held_out: false, path: "one/a.rs".to_string() })
                );
            }
            other => panic!("expected a near duplicate, got {other:?}"),
        }
        assert_eq!(filter.judge(2, "two/b.rs", &words(5000, 100)), Decision::Keep);
    }

    #[test]
    fn a_training_document_like_a_held_out_one_is_left_out() {
        let mut filter = CorpusFilter::new(false, Some(NearDedup::default()));
        let text = words(0, 100);
        filter.add_held_out(9, "held/a.rs", &text);
        filter.add_held_out(9, "held/tiny.rs", "fn a() {}"); // too short: not remembered
        match filter.judge(1, "train/a.rs", &text) {
            Decision::NearDuplicate { of, .. } => {
                let origin = filter.origin(of).unwrap();
                assert!(origin.held_out);
                assert_eq!((origin.source, origin.path.as_str()), (9, "held/a.rs"));
            }
            other => panic!("expected a near duplicate, got {other:?}"),
        }
    }

    #[test]
    fn held_out_documents_are_not_judged_and_not_counted_as_flagged() {
        let mut filter = CorpusFilter::new(true, Some(NearDedup::default()));
        filter.add_held_out(0, "h.rs", &format!("// @generated\n{}", words(0, 100)));
        assert!(filter.flagged().is_empty());
        // Even though it is generated, a training copy of it is still found.
        assert!(matches!(filter.judge(1, "t.rs", &words(0, 100)), Decision::NearDuplicate { .. }));
    }

    #[test]
    fn quality_runs_before_the_near_check_so_rejected_files_are_not_remembered() {
        let mut filter = CorpusFilter::new(true, Some(NearDedup::default()));
        let generated = format!("// @generated\n{}", words(0, 100));
        assert!(matches!(filter.judge(0, "g.rs", &generated), Decision::Quality(_)));
        assert_eq!(filter.near().unwrap().documents(), 0);
        // The same body without the header is then new, not a copy of the rejected file.
        assert_eq!(filter.judge(0, "h.rs", &words(0, 100)), Decision::Keep);
    }

    #[test]
    fn short_documents_are_kept() {
        let mut filter = CorpusFilter::new(false, Some(NearDedup::default()));
        assert_eq!(filter.judge(0, "a.rs", "fn a() {}"), Decision::Keep);
        assert_eq!(filter.judge(0, "b.rs", "fn a() {}"), Decision::Keep);
        assert_eq!(filter.near().unwrap().skipped(), 2);
    }
}
