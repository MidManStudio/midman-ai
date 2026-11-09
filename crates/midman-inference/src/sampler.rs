// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-inference.md, section "sampler.rs"
// ============================================================================
//! Choosing the next token from the logits.

use midman_foundation::{Error, Result, Rng};

/// How the next token is chosen.
///
/// The steps run in this order: the repetition penalty, the banned tokens, the temperature,
/// top-k, then top-p. A temperature of 0 picks the largest logit and ignores top-k, top-p and
/// the seed.
#[derive(Debug, Clone, PartialEq)]
pub struct SamplerConfig {
    /// Divides the logits before the softmax: below 1 sharpens, above 1 flattens, 0 is greedy.
    pub temperature: f32,
    /// Keeps only this many of the most likely tokens (0 keeps all).
    pub top_k: usize,
    /// Keeps the fewest most likely tokens whose probabilities add to at least this (1.0 keeps
    /// all). Must be above 0 and at most 1.
    pub top_p: f32,
    /// Makes tokens that appeared in the last `repetition_window` tokens less likely: a
    /// positive logit is divided by this, a negative one multiplied (1.0 changes nothing).
    pub repetition_penalty: f32,
    /// How many of the latest tokens count for the penalty (0 turns it off).
    pub repetition_window: usize,
    /// Token ids that are never chosen.
    pub banned: Vec<u32>,
    /// The seed of the random numbers. The same seed, logits and history give the same token.
    pub seed: u64,
}

impl Default for SamplerConfig {
    /// Temperature 1, nothing filtered, no penalty, seed 0.
    fn default() -> SamplerConfig {
        SamplerConfig {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            repetition_penalty: 1.0,
            repetition_window: 64,
            banned: Vec::new(),
            seed: 0,
        }
    }
}

impl SamplerConfig {
    /// Always the most likely token.
    pub fn greedy() -> SamplerConfig {
        SamplerConfig { temperature: 0.0, ..SamplerConfig::default() }
    }

    /// Checks the settings.
    ///
    /// # Errors
    ///
    /// Returns an error if the temperature is negative or not finite, `top_p` is not in
    /// `(0, 1]`, or the repetition penalty is not positive and finite.
    pub fn validate(&self) -> Result<()> {
        if !(self.temperature.is_finite() && self.temperature >= 0.0) {
            return Err(Error::invalid(format!(
                "sampler: temperature must be 0 or more and finite, got {}",
                self.temperature
            )));
        }
        if !(self.top_p > 0.0 && self.top_p <= 1.0) {
            return Err(Error::invalid(format!(
                "sampler: top_p must be above 0 and at most 1, got {}",
                self.top_p
            )));
        }
        if !(self.repetition_penalty.is_finite() && self.repetition_penalty > 0.0) {
            return Err(Error::invalid(format!(
                "sampler: repetition_penalty must be positive and finite, got {}",
                self.repetition_penalty
            )));
        }
        Ok(())
    }
}

/// Picks tokens by a [`SamplerConfig`], with its own random number generator.
#[derive(Debug, Clone)]
pub struct Sampler {
    config: SamplerConfig,
    rng: Rng,
    work: Vec<f32>,
    recent: Vec<u32>,
    candidates: Vec<(f32, u32)>,
    probabilities: Vec<f64>,
}

impl Sampler {
    /// Makes a sampler.
    ///
    /// # Errors
    ///
    /// Returns an error if the settings are invalid (see [`SamplerConfig::validate`]).
    pub fn new(config: SamplerConfig) -> Result<Sampler> {
        config.validate()?;
        let rng = Rng::seed_from_u64(config.seed);
        Ok(Sampler {
            config,
            rng,
            work: Vec::new(),
            recent: Vec::new(),
            candidates: Vec::new(),
            probabilities: Vec::new(),
        })
    }

    /// The settings in use.
    pub fn config(&self) -> &SamplerConfig {
        &self.config
    }

    /// Chooses the next token from `logits` (one per vocabulary entry). `history` is every
    /// token so far, for the repetition penalty. Greedy sampling uses no random numbers;
    /// every other sample uses exactly one.
    ///
    /// # Errors
    ///
    /// Returns an error if `logits` is empty or holds a value that is not finite, a history
    /// or banned id is not below `logits.len()`, or every token is banned.
    pub fn sample(&mut self, logits: &[f32], history: &[u32]) -> Result<u32> {
        let vocab = logits.len();
        if vocab == 0 {
            return Err(Error::invalid("sample: no logits"));
        }
        if let Some(at) = logits.iter().position(|v| !v.is_finite()) {
            return Err(Error::invalid(format!("sample: logit {at} is not finite")));
        }
        self.work.clear();
        self.work.extend_from_slice(logits);

        let penalty = self.config.repetition_penalty;
        let window = self.config.repetition_window;
        if penalty != 1.0 && window > 0 {
            let start = history.len().saturating_sub(window);
            self.recent.clear();
            self.recent.extend_from_slice(&history[start..]);
            self.recent.sort_unstable();
            self.recent.dedup();
            for &id in &self.recent {
                let at = id as usize;
                if at >= vocab {
                    return Err(Error::index("history token", at, vocab));
                }
                let logit = &mut self.work[at];
                *logit = if *logit > 0.0 { *logit / penalty } else { *logit * penalty };
            }
        }
        for &id in &self.config.banned {
            let at = id as usize;
            if at >= vocab {
                return Err(Error::index("banned token", at, vocab));
            }
            self.work[at] = f32::NEG_INFINITY;
        }

        if self.config.temperature == 0.0 {
            return self.argmax();
        }

        self.candidates.clear();
        for (id, &logit) in self.work.iter().enumerate() {
            if logit > f32::NEG_INFINITY {
                self.candidates.push((logit, id as u32));
            }
        }
        if self.candidates.is_empty() {
            return Err(Error::invalid("sample: every token is banned"));
        }
        let top_k = self.config.top_k;
        let top_p = self.config.top_p;
        if top_k > 0 || top_p < 1.0 {
            // Largest first; equal logits keep the lower id first.
            self.candidates.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        }
        if top_k > 0 && self.candidates.len() > top_k {
            self.candidates.truncate(top_k);
        }

        let max = self.candidates.iter().map(|c| c.0).fold(f32::NEG_INFINITY, f32::max);
        let inverse_temperature = 1.0 / f64::from(self.config.temperature);
        self.probabilities.clear();
        self.probabilities.extend(
            self.candidates
                .iter()
                .map(|c| ((f64::from(c.0) - f64::from(max)) * inverse_temperature).exp()),
        );
        let total: f64 = self.probabilities.iter().sum();

        let mut keep = self.candidates.len();
        if top_p < 1.0 {
            let limit = f64::from(top_p) * total;
            let mut running = 0.0;
            keep = 0;
            for &p in &self.probabilities {
                running += p;
                keep += 1;
                if running >= limit {
                    break;
                }
            }
        }
        let kept_total: f64 = self.probabilities[..keep].iter().sum();
        let target = self.rng.next_f64() * kept_total;
        let mut running = 0.0;
        for (p, candidate) in self.probabilities[..keep].iter().zip(&self.candidates) {
            running += p;
            if target < running {
                return Ok(candidate.1);
            }
        }
        // Rounding can leave the target at the very end: take the last kept token.
        Ok(self.candidates[keep - 1].1)
    }

    /// The largest logit; the lowest id when several are equal.
    fn argmax(&self) -> Result<u32> {
        let mut best: Option<(f32, usize)> = None;
        for (id, &logit) in self.work.iter().enumerate() {
            if logit == f32::NEG_INFINITY {
                continue; // banned
            }
            match best {
                Some((top, _)) if logit <= top => {}
                _ => best = Some((logit, id)),
            }
        }
        best.map(|(_, id)| id as u32).ok_or_else(|| Error::invalid("sample: every token is banned"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sampler(config: SamplerConfig) -> Sampler {
        Sampler::new(config).unwrap()
    }

    /// Logits whose softmax at temperature 1 is 0.1, 0.2, 0.7.
    fn known() -> [f32; 3] {
        [0.1f32.ln(), 0.2f32.ln(), 0.7f32.ln()]
    }

    fn frequencies(config: SamplerConfig, logits: &[f32], draws: usize) -> Vec<f64> {
        let mut s = sampler(config);
        let mut counts = vec![0usize; logits.len()];
        for _ in 0..draws {
            counts[s.sample(logits, &[]).unwrap() as usize] += 1;
        }
        counts.iter().map(|&c| c as f64 / draws as f64).collect()
    }

    #[test]
    fn greedy_takes_the_largest_and_the_lowest_id_on_a_tie() {
        let mut s = sampler(SamplerConfig::greedy());
        assert_eq!(s.sample(&[1.0, 5.0, 3.0], &[]).unwrap(), 1);
        assert_eq!(s.sample(&[2.0, 7.0, 7.0, 1.0], &[]).unwrap(), 1);
        assert_eq!(s.sample(&[-3.0, -2.0, -2.5], &[]).unwrap(), 1);
        assert_eq!(s.sample(&[4.0], &[]).unwrap(), 0);
    }

    #[test]
    fn greedy_ignores_the_seed_top_k_and_top_p() {
        let config = SamplerConfig { top_k: 1, top_p: 0.1, seed: 99, ..SamplerConfig::greedy() };
        assert_eq!(sampler(config).sample(&[0.0, 1.0, 0.5], &[]).unwrap(), 1);
    }

    #[test]
    fn sampling_follows_the_probabilities() {
        let f =
            frequencies(SamplerConfig { seed: 7, ..SamplerConfig::default() }, &known(), 20_000);
        for (got, want) in f.iter().zip([0.1, 0.2, 0.7]) {
            assert!((got - want).abs() < 0.02, "{f:?}");
        }
    }

    #[test]
    fn a_temperature_reshapes_the_distribution() {
        let cold = frequencies(
            SamplerConfig { temperature: 0.5, seed: 1, ..SamplerConfig::default() },
            &known(),
            20_000,
        );
        // At 0.5 the probabilities are proportional to 0.01, 0.04, 0.49: about 0.0185, 0.074, 0.907.
        assert!((cold[2] - 0.907).abs() < 0.02, "{cold:?}");
        let hot = frequencies(
            SamplerConfig { temperature: 4.0, seed: 1, ..SamplerConfig::default() },
            &known(),
            20_000,
        );
        assert!(hot[2] < 0.55 && hot[0] > 0.18, "{hot:?}");
    }

    #[test]
    fn top_k_never_returns_what_it_cut() {
        let f = frequencies(
            SamplerConfig { top_k: 2, seed: 3, ..SamplerConfig::default() },
            &known(),
            5_000,
        );
        assert_eq!(f[0], 0.0);
        // The two kept tokens keep their relative odds: 0.2 : 0.7.
        assert!((f[1] - 0.2 / 0.9).abs() < 0.03, "{f:?}");
        let one = frequencies(
            SamplerConfig { top_k: 1, seed: 3, ..SamplerConfig::default() },
            &known(),
            200,
        );
        assert_eq!(one, vec![0.0, 0.0, 1.0]);
    }

    #[test]
    fn top_p_keeps_the_smallest_set_that_reaches_it() {
        // 0.5 is reached by the first token alone (0.7).
        let small = frequencies(
            SamplerConfig { top_p: 0.5, seed: 4, ..SamplerConfig::default() },
            &known(),
            500,
        );
        assert_eq!(small, vec![0.0, 0.0, 1.0]);
        // 0.8 needs the first two (0.7, then 0.9).
        let two = frequencies(
            SamplerConfig { top_p: 0.8, seed: 4, ..SamplerConfig::default() },
            &known(),
            5_000,
        );
        assert_eq!(two[0], 0.0);
        // The two kept tokens keep their relative odds, 0.2 : 0.7.
        assert!((two[1] - 0.2 / 0.9).abs() < 0.03, "{two:?}");
        // Nearly 1 keeps all three.
        let all = frequencies(
            SamplerConfig { top_p: 0.99, seed: 4, ..SamplerConfig::default() },
            &known(),
            5_000,
        );
        assert!(all[0] > 0.05, "{all:?}");
    }

    #[test]
    fn top_k_and_top_p_work_together() {
        let f = frequencies(
            SamplerConfig { top_k: 2, top_p: 0.5, seed: 5, ..SamplerConfig::default() },
            &known(),
            300,
        );
        assert_eq!(f, vec![0.0, 0.0, 1.0]);
    }

    #[test]
    fn the_repetition_penalty_moves_positive_and_negative_logits_the_right_way() {
        let config = SamplerConfig { repetition_penalty: 2.0, ..SamplerConfig::greedy() };
        // Token 0 was seen: 3.0 becomes 1.5 and loses to 2.0.
        assert_eq!(sampler(config.clone()).sample(&[3.0, 2.0, -1.0], &[0]).unwrap(), 1);
        // Without a history nothing changes.
        assert_eq!(sampler(config.clone()).sample(&[3.0, 2.0, -1.0], &[]).unwrap(), 0);
        // A negative logit is multiplied: -1.0 becomes -2.0 and loses to -1.5.
        assert_eq!(sampler(config.clone()).sample(&[-1.0, -1.5], &[0]).unwrap(), 1);
        // A token seen many times is penalized once: 3.0 / 2 = 1.5 still beats 1.0.
        assert_eq!(sampler(config).sample(&[3.0, 1.0], &[0, 0, 0, 0]).unwrap(), 0);
    }

    #[test]
    fn the_repetition_window_forgets_old_tokens() {
        let config = SamplerConfig {
            repetition_penalty: 2.0,
            repetition_window: 2,
            ..SamplerConfig::greedy()
        };
        // History [0, 2, 2]: the window of 2 holds only token 2, so token 0 (3.0) is not
        // penalized. If it were, 1.5 would lose to token 1 (2.0).
        assert_eq!(sampler(config.clone()).sample(&[3.0, 2.0, 0.5], &[0, 2, 2]).unwrap(), 0);
        let off = SamplerConfig { repetition_window: 0, ..config };
        assert_eq!(sampler(off).sample(&[3.0, 2.0], &[0]).unwrap(), 0);
    }

    #[test]
    fn banned_tokens_are_never_chosen() {
        let greedy = SamplerConfig { banned: vec![2], ..SamplerConfig::greedy() };
        assert_eq!(sampler(greedy).sample(&[1.0, 2.0, 9.0], &[]).unwrap(), 1);
        let f = frequencies(
            SamplerConfig { banned: vec![2], seed: 8, ..SamplerConfig::default() },
            &known(),
            2_000,
        );
        assert_eq!(f[2], 0.0);
        let all = SamplerConfig { banned: vec![0, 1], ..SamplerConfig::greedy() };
        assert!(sampler(all).sample(&[1.0, 2.0], &[]).is_err());
        let all_random = SamplerConfig { banned: vec![0, 1], ..SamplerConfig::default() };
        assert!(sampler(all_random).sample(&[1.0, 2.0], &[]).is_err());
    }

    #[test]
    fn one_seed_gives_one_sequence_and_another_seed_another() {
        let logits = [0.0f32; 50];
        let run = |seed| {
            let mut s = sampler(SamplerConfig { seed, ..SamplerConfig::default() });
            (0..30).map(|_| s.sample(&logits, &[]).unwrap()).collect::<Vec<_>>()
        };
        assert_eq!(run(11), run(11));
        assert_ne!(run(11), run(12));
    }

    #[test]
    fn bad_input_is_refused() {
        let mut s = sampler(SamplerConfig::default());
        assert!(s.sample(&[], &[]).is_err());
        assert!(s.sample(&[1.0, f32::NAN], &[]).is_err());
        assert!(s.sample(&[1.0, f32::INFINITY], &[]).is_err());
        assert!(s.sample(&[1.0, f32::NEG_INFINITY], &[]).is_err());
        let penalty = SamplerConfig { repetition_penalty: 2.0, ..SamplerConfig::default() };
        assert!(sampler(penalty).sample(&[1.0, 2.0], &[5]).is_err());
        let ban = SamplerConfig { banned: vec![9], ..SamplerConfig::default() };
        assert!(sampler(ban).sample(&[1.0, 2.0], &[]).is_err());
    }

    #[test]
    fn bad_settings_are_refused() {
        for config in [
            SamplerConfig { temperature: -1.0, ..SamplerConfig::default() },
            SamplerConfig { temperature: f32::NAN, ..SamplerConfig::default() },
            SamplerConfig { temperature: f32::INFINITY, ..SamplerConfig::default() },
            SamplerConfig { top_p: 0.0, ..SamplerConfig::default() },
            SamplerConfig { top_p: 1.5, ..SamplerConfig::default() },
            SamplerConfig { repetition_penalty: 0.0, ..SamplerConfig::default() },
            SamplerConfig { repetition_penalty: f32::NAN, ..SamplerConfig::default() },
        ] {
            assert!(Sampler::new(config.clone()).is_err(), "{config:?}");
        }
        assert!(Sampler::new(SamplerConfig::greedy()).is_ok());
    }

    #[test]
    fn a_tiny_temperature_still_samples_instead_of_taking_the_lowest_id() {
        // Greedy would always say 0 for the tie; sampling at 1e-9 picks either of the two.
        let config = SamplerConfig { temperature: 1e-9, seed: 6, ..SamplerConfig::default() };
        let mut s = sampler(config);
        let picks: Vec<u32> = (0..200).map(|_| s.sample(&[1.0, 1.0, 0.0], &[]).unwrap()).collect();
        assert!(picks.contains(&0) && picks.contains(&1));
        assert!(!picks.contains(&2));
    }

    #[test]
    fn a_tiny_temperature_is_still_finite() {
        let config = SamplerConfig { temperature: 1e-9, seed: 2, ..SamplerConfig::default() };
        assert_eq!(sampler(config).sample(&[0.0, 1.0, 0.5], &[]).unwrap(), 1);
    }
}
