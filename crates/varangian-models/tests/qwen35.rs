//! The Qwen3.5 calculation against answers that were worked out separately,
//! and its description against the lists of real files.
#![allow(clippy::unwrap_used, reason = "this file is a test")]

use testkit::ops::{Loaded, prepare};
use testkit::tiny::{self, Tiny};
use testkit::{known_scores, real_header, score_error};
use varangian_core::{Error, Header, Limits, MetaValue, StepInput, WorkingLayout};
use varangian_cpu::{CpuBackend, CpuOptions};
use varangian_gguf::GgufFile;

/// The answers were worked out in 64-bit, with keys and values rounded to
/// 16-bit as in the attention cache. A value near the middle of two 16-bit
/// steps can fall either way. The same script in 32-bit differs from itself in
/// 64-bit by up to 1.4e-4, and by less than 1e-5 without that rounding.
const LIMIT: f64 = 2e-4;

fn load(kind: Tiny) -> Loaded {
    let file = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(file.path(), tiny::file(kind)).unwrap();
    let mut gguf = GgufFile::open(file.path()).unwrap();
    let graph = varangian_models::describe(gguf.header()).unwrap().graph;
    let tensors = gguf.header().tensors.clone();
    let mut weights = Vec::new();
    for w in graph.weights() {
        let tensor = tensors.iter().find(|t| t.name == w.name).unwrap();
        let mut data = Vec::new();
        gguf.copy(tensor, |_, piece| {
            data.extend_from_slice(piece);
            Ok(())
        })
        .unwrap();
        weights.push(data);
    }
    Loaded { graph, weights }
}

fn model_error(kind: Tiny, loaded: Loaded, batch: usize) -> f64 {
    let known = known_scores(kind).unwrap();
    let backend = CpuBackend::new(CpuOptions::default()).unwrap();
    let width = loaded.graph.score_count();
    let count = known.tokens.len();
    let limits = Limits { context: count, batch, outputs: batch };
    let mut plan = prepare(&backend, loaded, limits);
    let mut scores = Vec::new();
    for (i, tokens) in known.tokens.chunks(batch).enumerate() {
        let outputs = tokens.len();
        plan.run(&StepInput { tokens, position: i * batch, outputs }).unwrap();
        scores.extend_from_slice(plan.scores());
    }
    let ours: Vec<f32> =
        known.rows.iter().flat_map(|r| scores[r * width..][..width].to_vec()).collect();
    score_error(&ours, &known.scores.concat(), width)
}

#[test]
fn scores_match_the_official_formulas() {
    for kind in [Tiny::Plain, Tiny::Shared] {
        for batch in [12, 5, 1] {
            let e = model_error(kind, load(kind), batch);
            assert!(e <= LIMIT, "{kind:?}, batches of {batch}: error {e:.2e}");
        }
    }
}

/// Changes one kind of F32 weight back to how the official files store it, as
/// if the code had missed what the converter does.
fn unconverted(name: &str, change: impl Fn(&mut Vec<f32>)) -> f64 {
    let mut loaded = load(Tiny::Plain);
    let mut found = 0;
    for (w, data) in loaded.graph.weights().iter().zip(&mut loaded.weights) {
        if w.name.ends_with(name) {
            let mut values: Vec<f32> =
                data.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
            change(&mut values);
            *data = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            found += 1;
        }
    }
    assert!(found > 0, "no weight ends with {name}");
    model_error(Tiny::Plain, loaded, 12)
}

#[test]
fn a_missed_decay_conversion_is_noticed() {
    let e = unconverted(".ssm_a", |v| v.iter_mut().for_each(|v| *v = (-*v).ln()));
    assert!(e > 50.0 * LIMIT, "error {e:.2e}");
}

#[test]
fn a_missed_normalization_conversion_is_noticed() {
    for name in ["attn_norm.weight", "attn_q_norm.weight", "output_norm.weight"] {
        let e = unconverted(name, |v| v.iter_mut().for_each(|v| *v -= 1.0));
        assert!(e > 50.0 * LIMIT, "{name}: error {e:.2e}");
    }
    // This one is stored as it is, so adding 1 would be wrong.
    let e = unconverted("ssm_norm.weight", |v| v.iter_mut().for_each(|v| *v += 1.0));
    assert!(e > 50.0 * LIMIT, "error {e:.2e}");
}

#[test]
fn a_missed_value_head_order_is_noticed() {
    // The official order: both value heads of key head 0, then those of 1.
    let e = unconverted(".ssm_dt.bias", |v| {
        assert_eq!(v.len(), 2 * tiny::KEY_HEADS);
        let old = v.clone();
        for (i, v) in v.iter_mut().enumerate() {
            *v = old[i % 2 * tiny::KEY_HEADS + i / 2];
        }
    });
    assert!(e > 50.0 * LIMIT, "error {e:.2e}");
}

const GIB: f64 = (1u64 << 30) as f64;

#[test]
fn the_9b_has_the_expected_sizes() {
    let model = varangian_models::describe(&real_header("9b")).unwrap();
    assert_eq!(model.context_length, 262_144);
    let g = model.graph;
    assert_eq!((g.vocabulary(), g.score_count()), (248_320, 248_320));
    let weights = g.weight_bytes(64).unwrap() as f64 / GIB;
    assert!((5.2..5.29).contains(&weights), "{weights} GiB of weights");
    // 8 full attention layers with 2 x 4 x 256 F16 numbers per token, and 24
    // linear ones with 32 heads of 128 x 128 and 3 rows of 8,192.
    let state = 8 * 2 * 4 * 256 * 2 * 16_384 + 24 * 4 * (32 * 128 * 128 + 3 * 8_192);
    assert_eq!(g.state_bytes(16_384, 1), state);
    let limits = Limits { context: 16_384, batch: 512, outputs: 1 };
    let working = WorkingLayout::new(&g, &limits, 64).bytes as f64 / GIB;
    assert!(working < 0.25, "{working} GiB of working space");
}

#[test]
fn the_2b_shares_its_embedding() {
    let g = varangian_models::describe(&real_header("2b")).unwrap().graph;
    assert!(!g.weights().iter().any(|w| w.name == "output.weight"));
    assert_eq!(g.vocabulary(), g.score_count());
}

fn refused(change: impl FnOnce(&mut Header)) -> String {
    let mut header = real_header("9b");
    change(&mut header);
    let error = varangian_models::describe(&header).unwrap_err();
    assert!(matches!(error, Error::InvalidFile(_) | Error::Unsupported(_)), "{error}");
    error.to_string()
}

#[test]
fn wrong_tensors_are_named() {
    let name = "blk.5.ffn_up.weight";
    let at = |h: &Header| h.tensors.iter().position(|t| t.name == name).unwrap();
    let missing = refused(|h| drop(h.tensors.remove(at(h))));
    let shape = refused(|h| {
        let i = at(h);
        h.tensors[i].shape[1] += 1;
    });
    let extra = refused(|h| {
        let mut t = h.tensors[0].clone();
        t.name = "blk.5.extra".into();
        h.tensors.push(t);
    });
    assert!(missing.contains(name) && shape.contains(name), "{missing}; {shape}");
    assert!(extra.contains("blk.5.extra"), "{extra}");
}

#[test]
fn wrong_settings_are_refused() {
    for key in ["embedding_length", "block_count", "ssm.group_count", "attention.head_count"] {
        for value in [0, 3, u64::MAX] {
            refused(|h| {
                h.metadata.insert(format!("qwen35.{key}"), MetaValue::Unsigned(value));
            });
        }
    }
}
