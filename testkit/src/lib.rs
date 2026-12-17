//! Tiny models and shared backend tests.

pub mod gguf;
pub mod ops;
pub mod random;
pub mod tiny;

/// The largest relative error of any row: the distance between the rows
/// divided by the length of the expected one.
pub fn error(ours: &[f32], expected: &[f32], width: usize) -> f64 {
    largest_error(ours, expected, width, |_| 0.0)
}

/// Like [`error`], after taking away each row's mean. This is for scores,
/// because a constant added to all of them does not change what they mean.
pub fn score_error(ours: &[f32], expected: &[f32], width: usize) -> f64 {
    largest_error(ours, expected, width, |row| {
        row.iter().map(|&v| f64::from(v)).sum::<f64>() / row.len() as f64
    })
}

fn largest_error(
    ours: &[f32],
    expected: &[f32],
    width: usize,
    centre: impl Fn(&[f32]) -> f64,
) -> f64 {
    assert_eq!(ours.len(), expected.len());
    let mut largest: f64 = 0.0;
    for (a, b) in ours.chunks_exact(width).zip(expected.chunks_exact(width)) {
        let (a_centre, b_centre) = (centre(a), centre(b));
        let (mut distance, mut length) = (0.0, 0.0);
        for (&a, &b) in a.iter().zip(b) {
            let (a, b) = (f64::from(a) - a_centre, f64::from(b) - b_centre);
            distance += (a - b) * (a - b);
            length += b * b;
        }
        let e = (distance / f64::max(length, 1e-60)).sqrt();
        // Not a number anywhere must never pass.
        largest = if e.is_nan() { f64::INFINITY } else { largest.max(e) };
    }
    largest
}
