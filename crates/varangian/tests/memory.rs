//! Memory limits on the CPU.
#![allow(clippy::unwrap_used, clippy::panic, reason = "this file is a test")]

mod common;

use common::memory;
use varangian::{Backend, CpuOptions};

fn limited(limit: u64) -> Backend {
    Backend::cpu(CpuOptions { threads: Some(2), memory_limit: Some(limit) }).unwrap()
}

#[test]
fn refuses_before_loading() {
    memory::refuses_before_loading(limited);
}

#[test]
fn gives_memory_back() {
    memory::gives_memory_back(limited);
}

#[test]
fn says_where_tensors_are() {
    memory::says_where_tensors_are(&limited(1 << 40));
}
