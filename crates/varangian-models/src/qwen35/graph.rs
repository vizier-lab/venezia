//! The calculation of Qwen3.5.

use varangian_core::{
    Attention, GatedDelta, Graph, GraphBuilder, Operand, Result, StateKind, Unary, ValueId,
    WeightId, WeightInfo,
};

use super::config::Config;
use super::tensors::Tensors;

/// The constant in the official `l2norm`. It is not a setting in the file.
const L2_EPS: f32 = 1e-6;

struct Builder<'a> {
    b: GraphBuilder,
    c: &'a Config,
    tensors: &'a mut Tensors,
}

pub fn build(c: &Config, tensors: &mut Tensors) -> Result<Graph> {
    let has_output = tensors.has_output;
    let mut g = Builder { b: GraphBuilder::new(), c, tensors };
    let table = g.weight("token_embd.weight")?;
    let mut x = g.b.embed(table);
    for layer in 0..c.layers {
        let normal = g.norm(x, &format!("blk.{layer}.attn_norm.weight"))?;
        let attended = if c.is_full_attention(layer) {
            g.full_attention(layer, normal)?
        } else {
            g.linear_attention(layer, normal)?
        };
        x = g.b.add(attended, Operand::Value(x))?;
        let normal = g.norm(x, &format!("blk.{layer}.post_attention_norm.weight"))?;
        let fed = g.feed_forward(layer, normal)?;
        x = g.b.add(fed, Operand::Value(x))?;
    }
    let x = g.b.select_rows(x)?;
    let x = g.norm(x, "output_norm.weight")?;
    // Smaller models use the embedding in both directions.
    let output = if has_output { g.weight("output.weight")? } else { table };
    let scores = g.b.mat_mul(output, x)?;
    g.b.finish(scores)
}

impl Builder<'_> {
    fn weight(&mut self, name: &str) -> Result<WeightId> {
        let t = self.tensors.take(name)?;
        Ok(self.b.weight(WeightInfo { name: t.name, dtype: t.dtype, shape: t.shape }))
    }

    fn project(&mut self, layer: usize, name: &str, x: ValueId) -> Result<ValueId> {
        let weight = self.weight(&format!("blk.{layer}.{name}.weight"))?;
        self.b.mat_mul(weight, x)
    }

    /// The official code adds 1 to these weights. The converter has already
    /// done that, so they are used as they are.
    fn norm(&mut self, x: ValueId, name: &str) -> Result<ValueId> {
        let weight = self.weight(name)?;
        self.b.rms_norm(x, weight, self.c.norm_eps)
    }

    fn feed_forward(&mut self, layer: usize, x: ValueId) -> Result<ValueId> {
        let gate = self.project(layer, "ffn_gate", x)?;
        let gate = self.b.unary(Unary::Silu, gate);
        let up = self.project(layer, "ffn_up", x)?;
        let both = self.b.mul(gate, Operand::Value(up))?;
        self.project(layer, "ffn_down", both)
    }

    fn full_attention(&mut self, layer: usize, x: ValueId) -> Result<ValueId> {
        let Config { heads, kv_heads, head_dim, rope_dims, rope_base, .. } = *self.c;
        // Each head's query is followed by its gate.
        let q = self.project(layer, "attn_q", x)?;
        let gate = self.b.slice(q, 2 * head_dim, head_dim, head_dim)?;
        let q = self.b.slice(q, 2 * head_dim, 0, head_dim)?;
        let q = self.norm(q, &format!("blk.{layer}.attn_q_norm.weight"))?;
        let q = self.b.rope(q, head_dim, rope_dims, rope_base)?;
        let k = self.project(layer, "attn_k", x)?;
        let k = self.norm(k, &format!("blk.{layer}.attn_k_norm.weight"))?;
        let k = self.b.rope(k, head_dim, rope_dims, rope_base)?;
        let v = self.project(layer, "attn_v", x)?;
        let kind = StateKind::PerToken { width: kv_heads * head_dim };
        let k_cache = self.b.state(format!("layer {layer} keys"), kind);
        let v_cache = self.b.state(format!("layer {layer} values"), kind);
        let y =
            self.b.attention(Attention { q, k, v, k_cache, v_cache, heads, kv_heads, head_dim })?;
        let gate = self.b.unary(Unary::Sigmoid, gate);
        let y = self.b.mul(y, Operand::Value(gate))?;
        self.project(layer, "attn_output", y)
    }

    fn linear_attention(&mut self, layer: usize, x: ValueId) -> Result<ValueId> {
        let Config { key_heads, value_heads, linear_dim: dim, conv_kernel, .. } = *self.c;
        let (keys, values) = (key_heads * dim, value_heads * dim);
        let channels = 2 * keys + values;

        let mixed = self.project(layer, "attn_qkv", x)?;
        let kernel = self.weight(&format!("blk.{layer}.ssm_conv1d.weight"))?;
        let inputs = self.b.state(
            format!("layer {layer} convolution inputs"),
            StateKind::Fixed { len: (conv_kernel - 1) * channels },
        );
        let mixed = self.b.causal_conv(mixed, kernel, inputs)?;
        let mixed = self.b.unary(Unary::Silu, mixed);
        let q = self.b.slice(mixed, channels, 0, keys)?;
        let q = self.b.l2_norm(q, dim, L2_EPS)?;
        let k = self.b.slice(mixed, channels, keys, keys)?;
        let k = self.b.l2_norm(k, dim, L2_EPS)?;
        let v = self.b.slice(mixed, channels, 2 * keys, values)?;

        let beta = self.project(layer, "ssm_beta", x)?;
        let beta = self.b.unary(Unary::Sigmoid, beta);
        // The official code stores the logarithm of a positive decay rate. The
        // file holds the negative rate itself.
        let alpha = self.project(layer, "ssm_alpha", x)?;
        let bias = self.weight(&format!("blk.{layer}.ssm_dt.bias"))?;
        let alpha = self.b.add(alpha, Operand::Weight(bias))?;
        let alpha = self.b.unary(Unary::Softplus, alpha);
        let rate = self.weight(&format!("blk.{layer}.ssm_a"))?;
        let decay = self.b.mul(alpha, Operand::Weight(rate))?;
        let decay = self.b.unary(Unary::Exp, decay);

        let state = self.b.state(
            format!("layer {layer} linear attention"),
            StateKind::Fixed { len: values * dim },
        );
        // The converter reorders value heads, so that head `i` belongs to key
        // head `i % key_heads`. The official order keeps heads of one key
        // together.
        let y = self.b.gated_delta(GatedDelta {
            q,
            k,
            v,
            beta,
            decay,
            state,
            key_heads,
            value_heads,
            dim,
            scale: 1.0 / (dim as f32).sqrt(),
        })?;
        let y = self.norm(y, &format!("blk.{layer}.ssm_norm.weight"))?;
        let gate = self.project(layer, "attn_gate", x)?;
        let gate = self.b.unary(Unary::Silu, gate);
        let y = self.b.mul(y, Operand::Value(gate))?;
        self.project(layer, "ssm_out", y)
    }
}
