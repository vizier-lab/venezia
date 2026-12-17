//! The causal convolution and the gated linear attention update.

use rayon::prelude::*;
use varangian_core::GatedDelta;

use super::basic::dot;
use crate::plan::Scratch;

/// `state` holds the inputs of earlier tokens, one row per token.
pub fn causal_conv(
    x: &[f32],
    kernels: &[f32],
    channels: usize,
    state: &mut [f32],
    out: &mut [f32],
) {
    let size = kernels.len() / channels;
    let before = size - 1;
    // Row `t` of the earlier inputs followed by the new ones.
    let input = |state: &[f32], t: usize, channel: usize| {
        if t < before {
            state[t * channels + channel]
        } else {
            x[(t - before) * channels + channel]
        }
    };
    let earlier = &*state;
    out.par_chunks_mut(channels).enumerate().for_each(|(t, out)| {
        for (channel, (out, kernel)) in out.iter_mut().zip(kernels.chunks_exact(size)).enumerate() {
            *out = kernel.iter().enumerate().map(|(i, w)| w * input(earlier, t + i, channel)).sum();
        }
    });
    let tokens = x.len() / channels;
    // Moves forward in time, so each row is read before it is overwritten.
    for t in 0..before {
        for channel in 0..channels {
            state[t * channels + channel] = input(state, t + tokens, channel);
        }
    }
}

pub fn gated_delta(
    d: &GatedDelta,
    [q, k, v, beta, decay]: [&[f32]; 5],
    state: &mut [f32],
    out: &mut [f32],
    scratch: &mut Scratch,
) {
    let dim = d.dim;
    let (keys, values) = (d.key_heads * dim, d.value_heads * dim);
    let tokens = v.len() / values;
    // By head first, because tokens depend on each other but heads do not.
    let by_head = &mut scratch.other[..out.len()];
    by_head.par_chunks_mut(tokens * dim).zip(state.par_chunks_mut(dim * dim)).enumerate().for_each(
        |(head, (out, m))| {
            for (t, out) in out.chunks_exact_mut(dim).enumerate() {
                let key = t * keys + head % d.key_heads * dim;
                let (q, k) = (&q[key..][..dim], &k[key..][..dim]);
                let v = &v[t * values + head * dim..][..dim];
                let beta = beta[t * d.value_heads + head];
                let decay = decay[t * d.value_heads + head];
                for ((out, row), v) in out.iter_mut().zip(m.chunks_exact_mut(dim)).zip(v) {
                    row.iter_mut().for_each(|m| *m *= decay);
                    let delta = (v - dot(row, k)) * beta;
                    for (m, k) in row.iter_mut().zip(k) {
                        *m += delta * k;
                    }
                    *out = dot(row, q) * d.scale;
                }
            }
        },
    );
    let by_head = &*by_head;
    out.par_chunks_mut(values).enumerate().for_each(|(t, out)| {
        for (head, out) in out.chunks_exact_mut(dim).enumerate() {
            out.copy_from_slice(&by_head[(head * tokens + t) * dim..][..dim]);
        }
    });
}
