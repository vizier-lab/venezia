//! Damaged and hostile files must give an error, without a panic and without
//! allocating what the file merely claims.

#![allow(clippy::unwrap_used, clippy::expect_used, reason = "this file is a test")]

use std::alloc::{GlobalAlloc, Layout, System};
use std::io::Write;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use testkit::gguf::{GgufWriter, Value};
use testkit::random::Random;
use testkit::tiny::{self, Tiny};
use varangian_core::{DType, Error, MetaValue, Result};
use varangian_gguf::GgufFile;

/// Remembers the largest single allocation.
struct Watched;

static LARGEST: AtomicUsize = AtomicUsize::new(0);
/// Tests share the counter, so they take turns.
static TURN: Mutex<()> = Mutex::new(());

// SAFETY: every call is passed on unchanged to the system allocator.
unsafe impl GlobalAlloc for Watched {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        LARGEST.fetch_max(layout.size(), Ordering::Relaxed);
        // SAFETY: the caller keeps the contract of `alloc`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
        // SAFETY: `p` came from `System` with this layout.
        unsafe { System.dealloc(p, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Watched = Watched;

fn open(bytes: &[u8]) -> Result<GgufFile> {
    let mut f = tempfile::NamedTempFile::new().unwrap();
    f.write_all(bytes).unwrap();
    GgufFile::open(f.path())
}

/// Opens the bytes and returns the error text.
fn refuse(bytes: &[u8]) -> String {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    LARGEST.store(0, Ordering::Relaxed);
    let error = open(bytes).expect_err("the file must be refused");
    let largest = LARGEST.load(Ordering::Relaxed);
    // Growing lists may take a few times the size of the file.
    assert!(
        largest <= (1 << 20).max(4 * bytes.len()),
        "{largest} bytes for {} in the file",
        bytes.len()
    );
    assert!(matches!(error, Error::InvalidFile(_) | Error::Unsupported(_)), "{error:?}");
    error.to_string()
}

fn small() -> GgufWriter {
    let mut w = GgufWriter::new();
    w.meta("a", Value::U32(7));
    w.tensor("t", DType::F32, &[4], vec![1; 16]);
    w.tensor("u", DType::Q8_0, &[32, 2], vec![2; 68]);
    w
}

/// The bytes before the settings, then `rest`.
fn raw(tensors: u64, settings: u64, rest: &[u8]) -> Vec<u8> {
    let mut b = b"GGUF\x03\0\0\0".to_vec();
    b.extend(tensors.to_le_bytes());
    b.extend(settings.to_le_bytes());
    b.extend(rest);
    b
}

fn setting(kind: u32, value: &[u8]) -> Vec<u8> {
    let mut b = 1u64.to_le_bytes().to_vec();
    b.push(b'k');
    b.extend(kind.to_le_bytes());
    b.extend(value);
    b
}

fn tensor(name: &[u8], shape: &[u64], kind: u32, offset: u64) -> Vec<u8> {
    let mut b = (name.len() as u64).to_le_bytes().to_vec();
    b.extend(name);
    b.extend((shape.len() as u32).to_le_bytes());
    shape.iter().for_each(|n| b.extend(n.to_le_bytes()));
    b.extend(kind.to_le_bytes());
    b.extend(offset.to_le_bytes());
    b
}

#[test]
fn a_good_file_is_read() {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut f = open(&small().finish()).unwrap();
    assert_eq!(f.header().metadata["a"], MetaValue::Unsigned(7));
    let tensors = f.header().tensors.clone();
    assert_eq!((tensors[1].dtype, &tensors[1].shape[..]), (DType::Q8_0, &[32, 2][..]));
    let mut seen = Vec::new();
    f.copy(&tensors[1], |at, piece| {
        assert_eq!(at, 0);
        seen.extend_from_slice(piece);
        Ok(())
    })
    .unwrap();
    assert_eq!(seen, vec![2; 68]);
}

#[test]
fn wrong_start() {
    let good = small().finish();
    for (at, byte, expected) in [(0, b'X', "not a GGUF"), (4, 2, "version 2"), (4, 9, "version 9")]
    {
        let mut b = good.clone();
        b[at] = byte;
        assert!(refuse(&b).contains(expected));
    }
    let mut b = good;
    b[4..8].copy_from_slice(&3u32.to_be_bytes());
    assert!(refuse(&b).contains("big-endian"));
    assert!(refuse(b"").contains("not a GGUF"));
}

#[test]
fn cut_off_anywhere() {
    let good = small().finish();
    for len in 0..good.len() {
        refuse(&good[..len]);
    }
}

#[test]
fn huge_counts() {
    for n in [1 << 20, 1 << 40, u64::MAX] {
        refuse(&raw(n, 0, &[0; 64]));
        refuse(&raw(0, n, &[0; 64]));
        // Text, then lists of every kind.
        refuse(&raw(0, 1, &setting(8, &n.to_le_bytes())));
        for kind in 0..13u32 {
            let mut list = kind.to_le_bytes().to_vec();
            list.extend(n.to_le_bytes());
            refuse(&raw(0, 1, &setting(9, &list)));
        }
    }
}

#[test]
fn bad_values() {
    assert!(refuse(&raw(0, 1, &setting(99, &[0; 8]))).contains("unknown value type"));
    assert!(refuse(&raw(0, 1, &setting(7, &[2; 8]))).contains("truth value"));
    let mut text = 2u64.to_le_bytes().to_vec();
    text.extend([0xc3, 0x28]);
    assert!(refuse(&raw(0, 1, &setting(8, &text))).contains("UTF-8"));

    let twice = [setting(0, &[1]), setting(0, &[1])].concat();
    assert!(refuse(&raw(0, 2, &twice)).contains("twice"));

    let mut nested = Vec::new();
    for _ in 0..1000 {
        nested.extend(9u32.to_le_bytes());
        nested.extend(1u64.to_le_bytes());
    }
    assert!(refuse(&raw(0, 1, &setting(9, &nested))).contains("nested"));
}

#[test]
fn bad_tensors() {
    let one = |shape: &[u64], kind, offset| {
        let mut b = raw(1, 0, &tensor(b"t", shape, kind, offset));
        b.resize(4096, 0);
        refuse(&b)
    };
    assert!(one(&[4], 1, 0).contains("F16"));
    assert!(one(&[4], 77, 0).contains("77"));
    assert!(one(&[0], 0, 0).contains("empty"));
    assert!(one(&[1, 1, 1, 1, 1], 0, 0).contains("dimensions"));
    assert!(one(&[255], 12, 0).contains("blocks"));
    assert!(one(&[1 << 40, 1 << 40], 0, 0).contains("too large"));
    assert!(one(&[4], 0, 1).contains("aligned"));
    assert!(one(&[4], 0, 1 << 20).contains("past the end"));
    assert!(one(&[4], 0, u64::MAX - 31).contains("past the end"));
    assert!(one(&[1 << 20], 0, 0).contains("past the end"));

    let pair = |names: [&[u8]; 2], offset| {
        let tensors = [tensor(names[0], &[16], 0, 0), tensor(names[1], &[16], 0, offset)].concat();
        let mut b = raw(2, 0, &tensors);
        b.resize(4096, 0);
        refuse(&b)
    };
    assert!(pair([b"t", b"t"], 64).contains("twice"));
    assert!(pair([b"t", b"u"], 32).contains("overlap"));
}

#[test]
fn bad_alignment() {
    for value in [0, 3, 1 << 31] {
        let mut w = GgufWriter::new();
        w.meta("general.alignment", Value::U32(value));
        assert!(refuse(&w.finish()).contains("alignment"));
    }
}

#[test]
fn random_changes_never_panic() {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let good = tiny::file(Tiny::Plain);
    // The header is what gets interpreted, so keep only a little data.
    let header = 24_000.min(good.len());
    let mut r = Random::new(7);
    let small = small().finish();
    for i in 0..1000 {
        let mut b = if i % 2 == 0 { small.clone() } else { good[..header].to_vec() };
        for _ in 0..1 + r.below(4) {
            let at = r.below(b.len());
            b[at] = r.bits() as u8;
        }
        LARGEST.store(0, Ordering::Relaxed);
        let _ = open(&b);
        assert!(LARGEST.load(Ordering::Relaxed) <= 1 << 20);
    }
}

#[test]
fn a_file_that_became_shorter() {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut tmp = tempfile::NamedTempFile::new().unwrap();
    tmp.write_all(&small().finish()).unwrap();
    let mut f = GgufFile::open(tmp.path()).unwrap();
    let last = f.header().tensors[1].clone();
    tmp.as_file().set_len(last.offset + 5).unwrap();
    let error = f.copy(&last, |_, _| Ok(())).unwrap_err();
    assert!(error.to_string().contains("shorter"), "{error}");
}
