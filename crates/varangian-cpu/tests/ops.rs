//! The reference against answers that were worked out separately.
#![allow(clippy::unwrap_used, reason = "this file is a test")]

use testkit::ops;
use varangian_core::{Backend, Error};
use varangian_cpu::{CpuBackend, CpuOptions};

fn cpu(threads: usize) -> CpuBackend {
    CpuBackend::new(CpuOptions { threads: Some(threads), memory_limit: None }).unwrap()
}

#[test]
fn known_answers() {
    ops::known_answers(&cpu(4), 2e-6);
}

#[test]
fn weight_types() {
    ops::weight_types(&cpu(4), 2e-6);
}

#[test]
fn states_and_limits() {
    ops::states_and_limits(&cpu(2));
}

#[test]
fn threads_do_not_change_results() {
    ops::same_as(&cpu(1), &cpu(7), 0.0);
}

#[test]
fn memory_is_limited_and_given_back() {
    let backend =
        CpuBackend::new(CpuOptions { threads: Some(1), memory_limit: Some(500) }).unwrap();
    assert_eq!(backend.memory().unwrap().available, 500);
    let loaded = testkit::ops::sample();
    let error = backend.allocate_weights(&loaded.graph).err().unwrap();
    assert!(matches!(error, Error::OutOfMemory { available: 500, .. }), "{error}");

    let backend = cpu(1);
    let before = backend.memory().unwrap();
    assert!(before.available > 0 && before.available <= before.total);
    assert!(CpuBackend::new(CpuOptions { threads: Some(0), memory_limit: None }).is_err());
}
