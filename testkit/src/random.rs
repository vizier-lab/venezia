//! Repeatable numbers, the same on every system.

use half::f16;
use varangian_core::DType;

/// SplitMix64, by Sebastiano Vigna (public domain).
pub struct Random(u64);

impl Random {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn bits(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Evenly spread over `low..high`.
    pub fn between(&mut self, low: f32, high: f32) -> f32 {
        low + (high - low) * ((self.bits() >> 40) as f32 / (1u64 << 24) as f32)
    }

    pub fn below(&mut self, n: usize) -> usize {
        (self.bits() % n as u64) as usize
    }

    pub fn floats(&mut self, n: usize, low: f32, high: f32) -> Vec<f32> {
        (0..n).map(|_| self.between(low, high)).collect()
    }

    /// Stored bytes for `len` numbers of roughly `-size..size`. Blocks are
    /// filled directly, because only reading them is under test.
    pub fn stored(&mut self, dtype: DType, len: usize, size: f32) -> Vec<u8> {
        if dtype == DType::F32 {
            return self.floats(len, -size, size).iter().flat_map(|v| v.to_le_bytes()).collect();
        }
        let mut out = Vec::new();
        for _ in 0..len / dtype.block_len() {
            let mut b: Vec<u8> = (0..dtype.block_bytes()).map(|_| self.bits() as u8).collect();
            let mut half = |at: usize, v: f32| {
                b[at..at + 2].copy_from_slice(&f16::from_f32(v).to_le_bytes());
            };
            let vary = self.between(0.5, 1.0);
            // The largest stored numbers give the divisors.
            match dtype {
                DType::Q8_0 => half(0, vary * size / 127.0),
                DType::Q4K | DType::Q5K => {
                    let top = if dtype == DType::Q4K { 15.0 } else { 31.0 };
                    half(0, vary * 2.0 * size / (63.0 * top));
                    half(2, vary * size / 63.0);
                }
                DType::Q6K => half(208, vary * size / (127.0 * 32.0)),
                DType::F32 => unreachable!(),
            }
            out.extend(b);
        }
        out
    }
}
