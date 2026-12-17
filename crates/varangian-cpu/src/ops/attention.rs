//! Rotary positions and causal attention.

use half::f16;
use half::slice::HalfFloatSliceExt;
use rayon::prelude::*;
use varangian_core::{Attention, rope_turns};

use super::basic::dot;
use crate::plan::Scratch;

pub fn rope(
    x: &[f32],
    width: usize,
    head_dim: usize,
    dims: usize,
    base: f32,
    position: usize,
    out: &mut [f32],
) {
    let half = dims / 2;
    out.par_chunks_mut(width).zip(x.par_chunks(width)).enumerate().for_each(|(t, (out, x))| {
        let turns: Vec<f32> = rope_turns(position + t, dims, base).collect();
        let (cos, sin) = turns.split_at(half);
        out.copy_from_slice(x);
        for (out, x) in out.chunks_exact_mut(head_dim).zip(x.chunks_exact(head_dim)) {
            for i in 0..half {
                let (a, b) = (x[i], x[i + half]);
                out[i] = a * cos[i] - b * sin[i];
                out[i + half] = b * cos[i] + a * sin[i];
            }
        }
    });
}

/// Adds the keys or values of new tokens, `width` numbers each, after those of
/// earlier tokens.
pub fn store(x: &[f32], width: usize, position: usize, cache: &mut [f16]) {
    cache[position * width..][..x.len()].convert_from_f32_slice(x);
}

pub fn attention(
    a: &Attention,
    q: &[f32],
    position: usize,
    keys: &[f16],
    values: &[f16],
    out: &mut [f32],
    scratch: &mut Scratch,
) {
    let dim = a.head_dim;
    let (wide, narrow) = (a.heads * dim, a.kv_heads * dim);
    let per_kv_head = a.heads / a.kv_heads;
    let scale = 1.0 / (dim as f32).sqrt();
    let heads = out.len() / dim;
    let pieces = scratch.pieces.len() / scratch.per_piece;
    let per_piece = heads.div_ceil(pieces);
    // One head of one token at a time.
    out.par_chunks_mut(per_piece * dim)
        .zip(q.par_chunks(per_piece * dim))
        .zip(scratch.pieces.par_chunks_mut(scratch.per_piece))
        .enumerate()
        .for_each(|(piece, ((out, q), room))| {
            let (row, weights) = room.split_at_mut(dim);
            for (i, (out, q)) in out.chunks_exact_mut(dim).zip(q.chunks_exact(dim)).enumerate() {
                let number = piece * per_piece + i;
                let (token, head) = (number * dim / wide, number % a.heads);
                let at = |t: usize| t * narrow + head / per_kv_head * dim;
                let weights = &mut weights[..position + token + 1];
                for (t, w) in weights.iter_mut().enumerate() {
                    keys[at(t)..][..dim].convert_to_f32_slice(row);
                    *w = dot(q, row) * scale;
                }
                softmax(weights);
                out.fill(0.0);
                for (t, &w) in weights.iter().enumerate() {
                    values[at(t)..][..dim].convert_to_f32_slice(row);
                    for (out, v) in out.iter_mut().zip(&*row) {
                        *out += w * v;
                    }
                }
            }
        });
}

fn softmax(x: &mut [f32]) {
    let top = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for x in x.iter_mut() {
        *x = (*x - top).exp();
        sum += *x;
    }
    for x in x {
        *x /= sum;
    }
}
