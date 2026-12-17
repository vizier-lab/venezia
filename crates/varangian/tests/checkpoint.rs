//! Checkpoints on the CPU.
#![allow(clippy::unwrap_used, clippy::panic, reason = "this file is a test")]

mod common;

use common::checkpoint;
use varangian::{Backend, CpuOptions};

fn cpu() -> Backend {
    Backend::cpu(CpuOptions { threads: Some(4), memory_limit: None }).unwrap()
}

#[test]
fn continues_exactly_like_a_full_reread() {
    checkpoint::continues_like_a_full_reread(&cpu(), 0.0);
}

#[test]
fn outlives_its_session() {
    checkpoint::outlives_its_session(&cpu());
}

#[test]
fn works_after_a_cancelled_reply() {
    checkpoint::works_after_a_cancelled_reply(&cpu());
}

#[test]
fn refuses_what_does_not_match() {
    checkpoint::refuses_what_does_not_match(&cpu());
}
