//! Tiny models and shared backend tests.

pub mod gguf;
pub mod ops;
pub mod random;
pub mod tiny;

/// Reads a test conversation as roles and texts.
pub fn conversation(path: &std::path::Path) -> Vec<(String, String)> {
    #[derive(serde::Deserialize)]
    struct Message {
        role: String,
        content: String,
    }
    let messages: Vec<Message> = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    messages.into_iter().map(|m| (m.role, m.content)).collect()
}

/// Scores of a tiny model after some of its tokens.
#[derive(serde::Deserialize)]
pub struct KnownScores {
    pub tokens: Vec<u32>,
    pub rows: Vec<usize>,
    pub scores: Vec<Vec<f32>>,
}

/// Scores worked out by `testkit/reference/operations.py`, which follows the
/// official code and its weight layout. There are none for compressed weights.
pub fn known_scores(kind: tiny::Tiny) -> Option<KnownScores> {
    let text = match kind {
        tiny::Tiny::Plain => include_str!("../expected/model-plain.json"),
        tiny::Tiny::Shared => include_str!("../expected/model-shared.json"),
        tiny::Tiny::Compressed => return None,
    };
    Some(serde_json::from_str(text).unwrap())
}

/// The settings and tensor list of a real file, `2b` or `9b`, with made-up
/// offsets.
pub fn real_header(size: &str) -> varangian_core::Header {
    use varangian_core::{DType, Header, MetaValue, TensorInfo};
    let text = match size {
        "2b" => include_str!("../expected/headers/qwen3.5-2b.json"),
        "9b" => include_str!("../expected/headers/qwen3.5-9b.json"),
        _ => panic!("no header for {size}"),
    };
    let file: serde_json::Value = serde_json::from_str(text).unwrap();
    let mut header = Header::default();
    for (key, value) in file["metadata"].as_object().unwrap() {
        let value = if let Some(n) = value.as_u64() {
            MetaValue::Unsigned(n)
        } else if let Some(x) = value.as_f64() {
            MetaValue::Float(x)
        } else if let Some(t) = value.as_str() {
            MetaValue::Text(t.into())
        } else {
            let list = value.as_array().unwrap();
            MetaValue::Integers(list.iter().map(|v| v.as_i64().unwrap()).collect())
        };
        header.metadata.insert(key.clone(), value);
    }
    let mut offset = 0;
    for tensor in file["tensors"].as_array().unwrap() {
        let name = tensor[0].as_str().unwrap().to_owned();
        let dtype = *DType::ALL.iter().find(|d| d.to_string() == tensor[1]).unwrap();
        let shape: Vec<u64> =
            tensor.as_array().unwrap()[2..].iter().map(|n| n.as_u64().unwrap()).collect();
        let bytes = dtype.tensor_bytes(&shape).unwrap();
        header.tensors.push(TensorInfo { name, shape, dtype, offset, bytes });
        offset += bytes;
    }
    header
}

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
