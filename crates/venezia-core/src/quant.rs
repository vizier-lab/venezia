//! Unpacking stored weights to 32-bit floats.
//!
//! The block layouts are those of ggml, which is part of llama.cpp (MIT,
//! Copyright (c) 2023-2026 The ggml authors), files `ggml-common.h` and
//! `ggml-quants.c`.

use half::f16;

use crate::{DType, Error, Result};

/// Unpacks `bytes` into `out`. Both must hold the same whole number of blocks.
pub fn unpack(dtype: DType, bytes: &[u8], out: &mut [f32]) -> Result<()> {
    if dtype.bytes(out.len() as u64)? != bytes.len() as u64 {
        return Err(Error::Backend(format!(
            "{} bytes of {dtype} do not hold {} numbers",
            bytes.len(),
            out.len()
        )));
    }
    let blocks =
        bytes.chunks_exact(dtype.block_bytes()).zip(out.chunks_exact_mut(dtype.block_len()));
    match dtype {
        DType::F32 => blocks.for_each(|(b, o)| o[0] = f32::from_le_bytes([b[0], b[1], b[2], b[3]])),
        DType::Q8_0 => blocks.for_each(|(b, o)| q8_0(b, o)),
        DType::Q4K => blocks.for_each(|(b, o)| q4_k(b, o)),
        DType::Q5K => blocks.for_each(|(b, o)| q5_k(b, o)),
        DType::Q6K => blocks.for_each(|(b, o)| q6_k(b, o)),
    }
    Ok(())
}

fn half_at(b: &[u8], at: usize) -> f32 {
    f16::from_le_bytes([b[at], b[at + 1]]).to_f32()
}

/// Scale, then 32 signed bytes.
fn q8_0(b: &[u8], out: &mut [f32]) {
    let d = half_at(b, 0);
    for (o, &q) in out.iter_mut().zip(&b[2..]) {
        *o = f32::from(q as i8) * d;
    }
}

/// The 6-bit scales and offsets of Q4_K and Q5_K: eight of each in 12 bytes.
/// The last four of each keep their low bits in bytes 8 to 11, and their high
/// bits on top of the first four.
fn scales_and_mins(s: &[u8]) -> ([u8; 8], [u8; 8]) {
    let (mut scales, mut mins) = ([0; 8], [0; 8]);
    for i in 0..4 {
        scales[i] = s[i] & 0x3f;
        mins[i] = s[i + 4] & 0x3f;
        scales[i + 4] = (s[i + 8] & 0x0f) | ((s[i] >> 2) & 0x30);
        mins[i + 4] = (s[i + 8] >> 4) | ((s[i + 4] >> 2) & 0x30);
    }
    (scales, mins)
}

/// Scale, offset scale, 12 bytes of scales and offsets, then 4-bit values.
/// Each 32 bytes hold 64 values: the low halves first, then the high halves.
fn q4_k(b: &[u8], out: &mut [f32]) {
    let (d, dmin) = (half_at(b, 0), half_at(b, 2));
    let (scales, mins) = scales_and_mins(&b[4..16]);
    for (i, o) in out.as_chunks_mut::<32>().0.iter_mut().enumerate() {
        let scale = d * f32::from(scales[i]);
        let min = dmin * f32::from(mins[i]);
        let low = &b[16 + i / 2 * 32..][..32];
        let shift = i % 2 * 4;
        for (o, &q) in o.iter_mut().zip(low) {
            *o = scale * f32::from((q >> shift) & 0x0f) - min;
        }
    }
}

/// Like Q4_K, with the fifth bits in 32 extra bytes before the values. Group
/// `i` of 32 values uses bit `i` of each of those bytes.
fn q5_k(b: &[u8], out: &mut [f32]) {
    let (d, dmin) = (half_at(b, 0), half_at(b, 2));
    let (scales, mins) = scales_and_mins(&b[4..16]);
    let high = &b[16..48];
    for (i, o) in out.as_chunks_mut::<32>().0.iter_mut().enumerate() {
        let scale = d * f32::from(scales[i]);
        let min = dmin * f32::from(mins[i]);
        let low = &b[48 + i / 2 * 32..][..32];
        let shift = i % 2 * 4;
        for ((o, &q), &h) in o.iter_mut().zip(low).zip(high) {
            *o = scale * f32::from(((q >> shift) & 0x0f) | (((h >> i) & 1) << 4)) - min;
        }
    }
}

/// 128 bytes of low halves, 64 bytes of upper bit pairs, 16 signed scales and
/// the scale of the block. Each half block of 128 values uses 64 + 32 bytes.
fn q6_k(b: &[u8], out: &mut [f32]) {
    let d = half_at(b, 208);
    for (i, o) in out.iter_mut().enumerate() {
        let (part, j) = (i / 128, i % 128);
        let low = b[part * 64 + j % 64] >> (j / 64 * 4) & 0x0f;
        let high = b[128 + part * 32 + j % 32] >> (j / 32 * 2) & 0x03;
        let scale = f32::from(b[192 + i / 16] as i8);
        *o = d * scale * f32::from((low | (high << 4)) as i8 - 32);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn half(v: f32) -> [u8; 2] {
        f16::from_f32(v).to_le_bytes()
    }

    fn one(dtype: DType, block: &[u8]) -> Vec<f32> {
        let mut out = vec![0.0; dtype.block_len()];
        unpack(dtype, block, &mut out).unwrap();
        out
    }

    #[test]
    fn q8_0_block() {
        let mut b = [0; 34];
        b[..2].copy_from_slice(&half(0.5));
        b[2] = 3;
        b[33] = -4i8 as u8;
        let out = one(DType::Q8_0, &b);
        assert_eq!((out[0], out[1], out[31]), (1.5, 0.0, -2.0));
    }

    /// Scale 33 = 0b100001 and offset 18 = 0b010010 in group 5, so both the
    /// low and the high bits of the split fields are used.
    fn split_fields(b: &mut [u8]) {
        b[..2].copy_from_slice(&half(0.5));
        b[2..4].copy_from_slice(&half(0.25));
        b[4] = 2; // group 0: scale 2
        b[8] = 4; // group 0: offset 4
        b[5] = 0b10 << 6;
        b[9] = 0b01 << 6;
        b[13] = 0b0010 << 4 | 0b0001;
    }

    #[test]
    fn q4_k_block() {
        let mut b = [0; 144];
        split_fields(&mut b);
        b[16] = 0xa7;
        b[16 + 64 + 31] = 0xf3; // values 159 (group 4) and 191 (group 5)
        let out = one(DType::Q4K, &b);
        assert_eq!(out[0], 2.0 * 0.5 * 7.0 - 4.0 * 0.25);
        assert_eq!(out[1], -1.0);
        assert_eq!(out[32], 0.0); // group 1 has scale and offset 0 in its low bits
        assert_eq!(out[191], 33.0 * 0.5 * 15.0 - 18.0 * 0.25);
        assert_eq!(out[190], -18.0 * 0.25);
    }

    #[test]
    fn q5_k_block() {
        let mut b = [0; 176];
        split_fields(&mut b);
        b[16] = 1; // fifth bit of value 0
        b[16 + 31] = 1 << 5; // fifth bit of value 191
        b[48] = 0x07;
        b[48 + 64 + 31] = 0xf0;
        let out = one(DType::Q5K, &b);
        assert_eq!(out[0], 2.0 * 0.5 * 23.0 - 1.0);
        assert_eq!(out[191], 33.0 * 0.5 * 31.0 - 4.5);
        assert_eq!(out[190], -4.5);
    }

    #[test]
    fn q6_k_block() {
        let mut b = [0; 210];
        b[208..].copy_from_slice(&half(0.5));
        b[192] = 2;
        b[192 + 15] = -3i8 as u8;
        b[0] = 0x05; // low half of value 0
        b[128] = 0b10; // upper bits of value 0
        b[127] = 0x90; // low half of value 255
        b[191] = 0b11 << 6; // upper bits of value 255
        let out = one(DType::Q6K, &b);
        assert_eq!(out[0], 0.5 * 2.0 * (5.0 + 32.0 - 32.0));
        assert_eq!(out[1], 0.5 * 2.0 * -32.0);
        assert_eq!(out[255], 0.5 * -3.0 * (9.0 + 48.0 - 32.0));
    }

    #[test]
    fn wrong_sizes_are_refused() {
        assert!(unpack(DType::Q4K, &[0; 143], &mut [0.0; 256]).is_err());
        assert!(unpack(DType::Q4K, &[0; 144], &mut [0.0; 255]).is_err());
    }
}
