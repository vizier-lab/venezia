//! Embedding, matrix multiply, normalization and element-wise operations.

use rayon::prelude::*;
use varangian_core::{DType, Error, Result, Unary, quant};

use crate::plan::Scratch;

/// Numbers handled by one task in simple loops.
const TASK: usize = 4096;

/// The dot product, as 16 partial sums so that the compiler can use vector
/// instructions.
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut sums = [0.0f32; 16];
    let ((a, a_rest), (b, b_rest)) = (a.as_chunks::<16>(), b.as_chunks::<16>());
    for (a, b) in a.iter().zip(b) {
        for i in 0..16 {
            sums[i] += a[i] * b[i];
        }
    }
    let rest: f32 = a_rest.iter().zip(b_rest).map(|(a, b)| a * b).sum();
    sums.iter().sum::<f32>() + rest
}

/// Reads a small F32 weight.
pub fn plain(stored: &[u8]) -> Vec<f32> {
    stored.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
}

pub fn embed(
    dtype: DType,
    table: &[u8],
    tokens: &[u32],
    width: usize,
    out: &mut [f32],
) -> Result<()> {
    let row = dtype.bytes(width as u64)? as usize;
    for (&token, out) in tokens.iter().zip(out.chunks_exact_mut(width)) {
        quant::unpack(dtype, &table[token as usize * row..][..row], out)?;
    }
    Ok(())
}

/// Each weight row is unpacked once and multiplied with every token.
pub fn mat_mul(
    dtype: DType,
    weight: &[u8],
    row_len: usize,
    x: &[f32],
    out: &mut [f32],
    scratch: &mut Scratch,
) -> Result<()> {
    let tokens = x.len() / row_len;
    let row_bytes = dtype.bytes(row_len as u64)? as usize;
    let rows = weight.len() / row_bytes;
    let pieces = scratch.pieces.len() / scratch.per_piece;
    let per_piece = rows.div_ceil(pieces);
    // By weight row first, because that is how the work is split.
    let by_row = &mut scratch.other[..out.len()];
    by_row
        .par_chunks_mut(per_piece * tokens)
        .zip(weight.par_chunks(per_piece * row_bytes))
        .zip(scratch.pieces.par_chunks_mut(scratch.per_piece))
        .try_for_each(|((out, weight), room)| {
            let unpacked = &mut room[..row_len];
            for (out, stored) in out.chunks_exact_mut(tokens).zip(weight.chunks_exact(row_bytes)) {
                quant::unpack(dtype, stored, unpacked)?;
                for (out, x) in out.iter_mut().zip(x.chunks_exact(row_len)) {
                    *out = dot(x, unpacked);
                }
            }
            Ok::<_, Error>(())
        })?;
    let by_row = &*by_row;
    out.par_chunks_mut(rows).enumerate().for_each(|(t, out)| {
        for (row, out) in out.iter_mut().enumerate() {
            *out = by_row[row * tokens + t];
        }
    });
    Ok(())
}

pub fn rms_norm(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let group = weight.len();
    out.par_chunks_mut(group).zip(x.par_chunks(group)).for_each(|(out, x)| {
        let scale = 1.0 / (dot(x, x) / group as f32 + eps).sqrt();
        for ((out, x), w) in out.iter_mut().zip(x).zip(weight) {
            *out = x * scale * w;
        }
    });
}

pub fn l2_norm(x: &[f32], group: usize, eps: f32, out: &mut [f32]) {
    out.par_chunks_mut(group).zip(x.par_chunks(group)).for_each(|(out, x)| {
        let scale = 1.0 / (dot(x, x) + eps).sqrt();
        for (out, x) in out.iter_mut().zip(x) {
            *out = x * scale;
        }
    });
}

/// `b` is as long as `a`, or one row that is used for every token.
pub fn zip(a: &[f32], b: &[f32], out: &mut [f32], f: impl Fn(f32, f32) -> f32 + Sync) {
    let row = b.len();
    if row == a.len() {
        out.par_chunks_mut(TASK).zip(a.par_chunks(TASK)).zip(b.par_chunks(TASK)).for_each(
            |((out, a), b)| {
                for ((out, &a), &b) in out.iter_mut().zip(a).zip(b) {
                    *out = f(a, b);
                }
            },
        );
    } else {
        for (out, a) in out.chunks_exact_mut(row).zip(a.chunks_exact(row)) {
            for ((out, &a), &b) in out.iter_mut().zip(a).zip(b) {
                *out = f(a, b);
            }
        }
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// `ln(1 + exp(x))`, written so that large inputs do not overflow.
fn softplus(x: f32) -> f32 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

pub fn unary(function: Unary, x: &[f32], out: &mut [f32]) {
    let f = match function {
        Unary::Silu => |x: f32| x * sigmoid(x),
        Unary::Sigmoid => sigmoid,
        Unary::Softplus => softplus,
        Unary::Exp => f32::exp,
    };
    out.par_chunks_mut(TASK).zip(x.par_chunks(TASK)).for_each(|(out, x)| {
        for (out, &x) in out.iter_mut().zip(x) {
            *out = f(x);
        }
    });
}

pub fn slice(x: &[f32], group: usize, offset: usize, len: usize, out: &mut [f32]) {
    for (out, x) in out.chunks_exact_mut(len).zip(x.chunks_exact(group)) {
        out.copy_from_slice(&x[offset..offset + len]);
    }
}
