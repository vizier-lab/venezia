//! Scores of a model, the files they are kept in, and how far apart two sets
//! of them are.

use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

use serde::Deserialize;

use crate::Result;

const MAGIC: &[u8; 8] = b"VSCORES1";

/// Scores after some of the tokens of one prompt.
#[derive(Debug, PartialEq)]
pub struct Scores {
    /// SHA-256 of the model file, as text.
    pub model: String,
    pub tokens: Vec<u32>,
    /// The tokens whose scores are here, counted from 0.
    pub positions: Vec<u32>,
    /// One row per position.
    pub values: Vec<f32>,
}

impl Scores {
    pub fn vocabulary(&self) -> usize {
        self.values.len() / self.positions.len().max(1)
    }

    /// The model, sizes, tokens and positions, then the scores. Everything is
    /// little-endian.
    pub fn save(&self, path: &Path) -> Result {
        let mut f = BufWriter::new(File::create(path)?);
        f.write_all(MAGIC)?;
        f.write_all(self.model.as_bytes())?;
        for n in [self.tokens.len(), self.positions.len(), self.vocabulary()] {
            f.write_all(&(n as u32).to_le_bytes())?;
        }
        for n in self.tokens.iter().chain(&self.positions) {
            f.write_all(&n.to_le_bytes())?;
        }
        for v in &self.values {
            f.write_all(&v.to_le_bytes())?;
        }
        Ok(f.flush()?)
    }

    pub fn load(path: &Path) -> Result<Self> {
        let mut f = BufReader::new(File::open(path)?);
        let mut start = [0; 72];
        f.read_exact(&mut start)?;
        if &start[..8] != MAGIC {
            return Err(format!("{} is not a score file", path.display()).into());
        }
        let mut words = |count: usize| -> Result<Vec<[u8; 4]>> {
            let mut bytes = vec![0; 4 * count];
            f.read_exact(&mut bytes)?;
            Ok(bytes.as_chunks::<4>().0.to_vec())
        };
        let sizes: Vec<usize> =
            words(3)?.into_iter().map(|b| u32::from_le_bytes(b) as usize).collect();
        let tokens = words(sizes[0])?.into_iter().map(u32::from_le_bytes).collect();
        let positions = words(sizes[1])?.into_iter().map(u32::from_le_bytes).collect();
        let values = words(sizes[1] * sizes[2])?.into_iter().map(f32::from_le_bytes).collect();
        Ok(Self { model: String::from_utf8(start[8..].to_vec())?, tokens, positions, values })
    }

    /// Fails if the two are not about the same model, tokens and positions.
    fn check_same_setup(&self, other: &Self) -> Result {
        for (same, what) in [
            (self.model == other.model, "model files"),
            (self.tokens == other.tokens, "prompts"),
            (self.positions == other.positions, "positions"),
            (self.values.len() == other.values.len(), "numbers of scores"),
        ] {
            if !same {
                return Err(format!("these scores come from different {what}").into());
            }
        }
        Ok(())
    }
}

/// How far a set of scores is from the expected one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Distance {
    /// The largest error of any position.
    pub error: f64,
    /// Where it is.
    pub position: u32,
    /// How often the highest score belongs to the same token. This is only
    /// information, because near-ties can flip.
    pub same_top: f64,
}

/// Compares position by position: the length of the difference divided by the
/// length of the expected scores, after taking away each row's mean.
pub fn compare(ours: &Scores, expected: &Scores) -> Result<Distance> {
    ours.check_same_setup(expected)?;
    let width = expected.vocabulary();
    let mut result = Distance { error: 0.0, position: 0, same_top: 0.0 };
    let rows = ours.values.chunks_exact(width).zip(expected.values.chunks_exact(width));
    for ((a, b), &position) in rows.zip(&expected.positions) {
        let mean = |v: &[f32]| v.iter().map(|&v| f64::from(v)).sum::<f64>() / v.len() as f64;
        let (mean_a, mean_b) = (mean(a), mean(b));
        let (mut distance, mut length) = (0.0, 0.0);
        for (&a, &b) in a.iter().zip(b) {
            let (a, b) = (f64::from(a) - mean_a, f64::from(b) - mean_b);
            distance += (a - b) * (a - b);
            length += b * b;
        }
        let error = (distance / length).sqrt();
        if error.is_nan() {
            return Err(format!("the scores at position {position} are not numbers").into());
        }
        if error > result.error {
            (result.error, result.position) = (error, position);
        }
        result.same_top += f64::from(u8::from(top(a) == top(b)));
    }
    result.same_top /= expected.positions.len().max(1) as f64;
    Ok(result)
}

pub fn top(scores: &[f32]) -> u32 {
    let best = scores.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1).then(b.0.cmp(&a.0)));
    best.map_or(0, |(i, _)| i as u32)
}

#[derive(Deserialize)]
pub struct Tolerances {
    pub gpu: f64,
    pub checkpoint: f64,
}

pub fn tolerances() -> Result<Tolerances> {
    Ok(toml::from_str(include_str!("../tolerances.toml"))?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scores(values: &[f32]) -> Scores {
        Scores {
            model: "a".repeat(64),
            tokens: vec![5, 6, 7],
            positions: vec![0, 2],
            values: values.to_vec(),
        }
    }

    #[test]
    fn a_file_keeps_everything() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("s");
        let s = scores(&[1.0, -2.5, 3.0, 4.0]);
        s.save(&path).unwrap();
        assert_eq!(Scores::load(&path).unwrap(), s);
        std::fs::write(&path, [0; 100]).unwrap();
        assert!(Scores::load(&path).is_err());
    }

    #[test]
    fn the_worst_position_is_found() {
        let expected = scores(&[1.0, -1.0, 2.0, -2.0]);
        assert_eq!(compare(&expected, &expected).unwrap().error, 0.0);
        // A constant added to a row does not count. The second row is off by
        // a tenth.
        let d = compare(&scores(&[6.0, 4.0, 1.8, -1.8]), &expected).unwrap();
        assert!((d.error - 0.1).abs() < 1e-6);
        assert_eq!((d.position, d.same_top), (2, 1.0));
        assert!(compare(&scores(&[f32::NAN, 0.0, 2.0, -2.0]), &expected).is_err());
    }

    #[test]
    fn different_setups_are_refused() {
        let expected = scores(&[1.0, 2.0, 3.0, 4.0]);
        let changes: [fn(&mut Scores); 4] = [
            |s| s.model = "b".repeat(64),
            |s| s.tokens[0] = 1,
            |s| s.positions[1] = 1,
            |s| s.values.truncate(2),
        ];
        for change in changes {
            let mut other = scores(&[1.0, 2.0, 3.0, 4.0]);
            change(&mut other);
            assert!(compare(&other, &expected).is_err());
        }
    }
}
