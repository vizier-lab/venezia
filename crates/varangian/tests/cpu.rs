//! The public interface on the CPU.
#![allow(clippy::unwrap_used, clippy::panic, reason = "this file is a test")]

mod common;

use std::path::Path;

use common::*;
use testkit::tiny::Tiny;
use varangian::*;

fn cpu() -> Backend {
    Backend::cpu(CpuOptions { threads: Some(4), memory_limit: None }).unwrap()
}

#[test]
fn streams_a_reply() {
    common::streams_a_reply(&cpu());
}

#[test]
fn stops_at_the_limits() {
    common::stops_at_the_limits(&cpu());
}

#[test]
fn refuses_bad_input() {
    common::refuses_bad_input(&cpu());
}

#[test]
fn can_be_cancelled() {
    common::can_be_cancelled(&cpu());
}

#[test]
fn stable_part_is_a_prefix() {
    common::stable_part_is_a_prefix(&cpu());
}

#[test]
fn a_bad_file_is_refused() {
    let file = tempfile::NamedTempFile::new().unwrap();
    assert!(matches!(ModelFile::open(file.path()), Err(Error::InvalidFile(_))));
    assert!(matches!(ModelFile::open("no such file"), Err(Error::Io(_))));
}

#[test]
fn too_little_ram_is_refused_before_loading() {
    let needed = open(Tiny::Plain).estimate(&cpu(), CONTEXT).unwrap().total();
    let limited =
        |limit| Backend::cpu(CpuOptions { threads: Some(1), memory_limit: Some(limit) }).unwrap();
    let small = limited(needed / 2);
    let error = Model::load(open(Tiny::Plain), &small, LoadOptions::new(CONTEXT)).unwrap_err();
    assert!(
        matches!(error, Error::OutOfMemory { available, .. } if available == needed / 2),
        "{error}"
    );
}

fn scores(kind: Tiny) -> Vec<f32> {
    let model = load(kind, &cpu());
    let mut s = session(&model, CONTEXT);
    let mut all = Vec::new();
    for part in ["hello the 🚀", " é\n", "\u{0}", "a longer text after a short one"] {
        s.read(&model.tokenize(part).unwrap(), &CancelToken::new()).unwrap();
        all.extend_from_slice(s.scores().unwrap());
    }
    all
}

/// Shows that a change did not alter the results unnoticed. It does not show
/// that they are right. Compilers and systems may round `exp` differently, so
/// a tiny difference is allowed.
///
/// After a change that is meant to alter them, run this test
/// with the variable `VARANGIAN_SAVE_SCORES` set.
#[test]
fn scores_have_not_changed() {
    for kind in Tiny::ALL {
        let ours = scores(kind);
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../testkit/expected/scores")
            .join(format!("{kind:?}.bin").to_lowercase());
        if std::env::var_os("VARANGIAN_SAVE_SCORES").is_some() {
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            let bytes: Vec<u8> = ours.iter().flat_map(|v| v.to_le_bytes()).collect();
            std::fs::write(&path, bytes).unwrap();
        }
        let saved: Vec<f32> = std::fs::read(&path)
            .unwrap()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        let e = testkit::score_error(&ours, &saved, ours.len() / 4);
        assert!(e < 1e-5, "{kind:?}: error {e:.2e}");
    }
}
