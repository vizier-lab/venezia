//! The CPU backend's estimate against every byte that is really allocated.
//! This has a file of its own because it replaces the allocator.
#![allow(clippy::unwrap_used, clippy::print_stdout, reason = "this file is a test")]

use std::alloc::{GlobalAlloc, Layout, System};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, PoisonError};

use varangian::*;

/// Counts what is allocated now, and the most there has been.
struct Counting;

static NOW: AtomicU64 = AtomicU64::new(0);
static PEAK: AtomicU64 = AtomicU64::new(0);

#[global_allocator]
static ALLOCATOR: Counting = Counting;

// SAFETY: every call goes to the system's allocator unchanged.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let now = NOW.fetch_add(layout.size() as u64, Ordering::Relaxed) + layout.size() as u64;
        PEAK.fetch_max(now, Ordering::Relaxed);
        // SAFETY: our caller keeps the rules of `GlobalAlloc`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, at: *mut u8, layout: Layout) {
        NOW.fetch_sub(layout.size() as u64, Ordering::Relaxed);
        // SAFETY: our caller keeps the rules of `GlobalAlloc`.
        unsafe { System.dealloc(at, layout) }
    }
}

fn mib(bytes: u64) -> f64 {
    bytes as f64 / f64::from(1 << 20)
}

/// Loads a model and uses it, and checks the most it ever allocated.
fn stays_below_the_estimate(path: &Path, context: usize) {
    let _guard = ONE_AT_A_TIME.lock().unwrap_or_else(PoisonError::into_inner);
    let backend = Backend::cpu(CpuOptions::default()).unwrap();
    let before = NOW.load(Ordering::Relaxed);
    PEAK.store(before, Ordering::Relaxed);
    let most = || PEAK.load(Ordering::Relaxed) - before;

    let file = ModelFile::open(path).unwrap();
    let estimate = file.estimate(&backend, context).unwrap();
    let model = Model::load(file, &backend, LoadOptions::new(context)).unwrap();
    let mut session = model.session(SessionOptions { context_length: context }).unwrap();
    let text = "Some words, numbers such as 1234, and caf\u{e9}s. ".repeat(4);
    let tokens = model.tokenize(&text).unwrap();
    session.read(&tokens[..tokens.len().min(context - 4)], &CancelToken::new()).unwrap();
    println!("{:.1} MiB at most, estimate {:.1} MiB", mib(most()), mib(estimate.total()));
    assert!(most() <= estimate.total(), "{} bytes, estimate {}", most(), estimate.total());
}

/// The tests share the counters, so they must not run at the same time.
static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

#[test]
fn tiny_models() {
    for kind in testkit::tiny::Tiny::ALL {
        let file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(file.path(), testkit::tiny::file(kind)).unwrap();
        stays_below_the_estimate(file.path(), 256);
    }
}

#[test]
#[ignore = "needs the downloaded 2B model and 2 GB of RAM"]
fn real_model() {
    let data = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../.data");
    stays_below_the_estimate(&data.join("Qwen3.5-2B-Q4_K_M.gguf"), 1024);
}
