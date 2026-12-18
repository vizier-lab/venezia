//! Choosing the next token from the model's scores.

use std::collections::HashSet;

use venezia_core::{Error, Result};

/// How to choose each token of a reply.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Sampling {
    /// Always the token with the highest score.
    Greedy,
    /// At random, with likelier tokens chosen more often.
    Random {
        /// The same seed gives the same reply on the same machine and setup.
        seed: u64,
        /// Above 0. Lower values stay closer to the likeliest token.
        temperature: f32,
        /// Choose among this many of the likeliest tokens. At least 1.
        top_k: u32,
        /// Then keep the likeliest tokens that together reach this share.
        /// Above 0, at most 1.
        top_p: f32,
        /// Subtracted from the score of tokens that are already in the reply.
        /// From -2 to 2, where 0 has no effect.
        presence_penalty: f32,
    },
}

impl Sampling {
    fn check(&self) -> Result<()> {
        let Self::Random { temperature, top_k, top_p, presence_penalty, .. } = *self else {
            return Ok(());
        };
        let wrong = if !(temperature.is_finite() && temperature > 0.0) {
            format!("a temperature of {temperature}")
        } else if top_k == 0 {
            "a top_k of 0".into()
        } else if !(top_p > 0.0 && top_p <= 1.0) {
            format!("a top_p of {top_p}")
        } else if !(-2.0..=2.0).contains(&presence_penalty) {
            format!("a presence penalty of {presence_penalty}")
        } else {
            return Ok(());
        };
        Err(Error::InvalidInput(wrong))
    }
}

pub struct Sampler {
    sampling: Sampling,
    state: u64,
    seen: HashSet<u32>,
    candidates: Vec<(f32, u32)>,
}

impl Sampler {
    pub fn new(sampling: Sampling) -> Result<Self> {
        sampling.check()?;
        let state = match sampling {
            Sampling::Random { seed, .. } => seed,
            Sampling::Greedy => 0,
        };
        Ok(Self { sampling, state, seen: HashSet::new(), candidates: Vec::new() })
    }

    /// A number from 0 up to 1, from SplitMix64. Written here because the
    /// sequence for a seed must not change with a library version.
    fn random(&mut self) -> f64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    pub fn choose(&mut self, scores: &[f32]) -> Result<u32> {
        if !scores.iter().all(|s| s.is_finite()) {
            return Err(Error::Backend("the model's scores are not finite numbers".into()));
        }
        // Highest first. Equal scores are ordered by token, so that the order
        // is always the same.
        let order = |a: &(f32, u32), b: &(f32, u32)| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1));
        let all = scores.iter().copied().zip(0u32..);
        let token = match self.sampling {
            Sampling::Greedy => all.min_by(order).map(|(_, token)| token),
            Sampling::Random { temperature, top_k, top_p, presence_penalty, .. } => {
                let Self { seen, candidates, .. } = self;
                candidates.clear();
                candidates.extend(all);
                // Only through the few tokens seen so far: a lookup for each
                // of the vocabulary's tokens cost milliseconds per token.
                if presence_penalty != 0.0 {
                    for &t in seen.iter() {
                        if let Some(c) = candidates.get_mut(t as usize) {
                            c.0 -= presence_penalty;
                        }
                    }
                }
                let k = top_k as usize;
                if k < candidates.len() {
                    candidates.select_nth_unstable_by(k, order);
                    candidates.truncate(k);
                }
                candidates.sort_unstable_by(order);
                self.draw(temperature, top_p)
            }
        };
        let token = token.ok_or_else(|| Error::Backend("the model gave no scores".into()))?;
        self.seen.insert(token);
        Ok(token)
    }

    /// Draws one of the candidates, which are sorted.
    fn draw(&mut self, temperature: f32, top_p: f32) -> Option<u32> {
        let top = f64::from(self.candidates.first()?.0);
        let weight = |s: f32| ((f64::from(s) - top) / f64::from(temperature)).exp();
        let total: f64 = self.candidates.iter().map(|c| weight(c.0)).sum();
        let mut kept = 0.0;
        let mut count = 0;
        for c in &self.candidates {
            kept += weight(c.0);
            count += 1;
            if kept >= f64::from(top_p) * total {
                break;
            }
        }
        let mut left = self.random() * kept;
        for &(score, token) in &self.candidates[..count] {
            left -= weight(score);
            if left < 0.0 {
                return Some(token);
            }
        }
        // Rounding can leave a tiny rest.
        Some(self.candidates[count - 1].1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn random(seed: u64) -> Sampling {
        Sampling::Random { seed, temperature: 1.0, top_k: 20, top_p: 0.95, presence_penalty: 0.0 }
    }

    fn draws(sampling: Sampling, scores: &[f32], count: usize) -> Vec<u32> {
        let mut s = Sampler::new(sampling).unwrap();
        (0..count).map(|_| s.choose(scores).unwrap()).collect()
    }

    #[test]
    fn greedy_takes_the_first_highest() {
        assert_eq!(draws(Sampling::Greedy, &[0.5, 2.0, -1.0, 2.0], 3), [1, 1, 1]);
    }

    #[test]
    fn a_seed_repeats() {
        let scores: Vec<f32> = (0..100).map(|i| (i as f32 * 0.7).sin()).collect();
        let first = draws(random(7), &scores, 50);
        assert_eq!(first, draws(random(7), &scores, 50));
        assert_ne!(first, draws(random(8), &scores, 50));
    }

    #[test]
    fn shares_follow_the_scores() {
        // Shares of 1/2, 1/4, 1/8 and 1/8.
        let scores = [0.5f32.ln(), 0.25f32.ln(), 0.125f32.ln(), 0.125f32.ln()];
        let sampling = |top_k, top_p| Sampling::Random {
            seed: 1,
            temperature: 1.0,
            top_k,
            top_p,
            presence_penalty: 0.0,
        };
        let share = |sampling, token| {
            let d = draws(sampling, &scores, 20_000);
            d.iter().filter(|&&t| t == token).count() as f64 / 20_000.0
        };
        assert!((share(sampling(4, 1.0), 0) - 0.5).abs() < 0.02);
        assert!((share(sampling(4, 1.0), 2) - 0.125).abs() < 0.02);
        assert!((share(sampling(2, 1.0), 0) - 2.0 / 3.0).abs() < 0.02);
        assert_eq!(share(sampling(2, 1.0), 2), 0.0);
        assert!((share(sampling(4, 0.7), 1) - 1.0 / 3.0).abs() < 0.02);
        assert_eq!(share(sampling(4, 0.3), 0), 1.0);
    }

    #[test]
    fn the_penalty_counts_once() {
        let mut s = Sampler::new(Sampling::Random {
            seed: 0,
            temperature: 0.01,
            top_k: 1,
            top_p: 1.0,
            presence_penalty: 1.5,
        })
        .unwrap();
        let scores = [3.0, 2.0, 1.0];
        assert_eq!([0; 4].map(|_| s.choose(&scores).unwrap()), [0, 1, 0, 0]);
    }

    #[test]
    fn invalid_values_are_refused() {
        let change = |f: fn(&mut f32, &mut u32, &mut f32, &mut f32)| {
            let (mut t, mut k, mut p, mut penalty) = (1.0, 1, 1.0, 0.0);
            f(&mut t, &mut k, &mut p, &mut penalty);
            Sampler::new(Sampling::Random {
                seed: 0,
                temperature: t,
                top_k: k,
                top_p: p,
                presence_penalty: penalty,
            })
            .is_err()
        };
        assert!(!change(|_, _, _, _| ()));
        assert!(change(|t, _, _, _| *t = 0.0));
        assert!(change(|t, _, _, _| *t = f32::NAN));
        assert!(change(|_, k, _, _| *k = 0));
        assert!(change(|_, _, p, _| *p = 0.0));
        assert!(change(|_, _, p, _| *p = 1.1));
        assert!(change(|_, _, _, x| *x = f32::INFINITY));
        let mut s = Sampler::new(Sampling::Greedy).unwrap();
        assert!(s.choose(&[1.0, f32::NAN]).is_err());
        assert!(s.choose(&[]).is_err());
    }
}
