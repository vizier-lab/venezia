//! The settings of a Qwen3.5 file.

use varangian_core::{Error, Header, Result};

/// Far above real models. It keeps products of settings from overflowing.
const MAX_SIZE: u64 = 1 << 20;

#[derive(Clone, Debug)]
pub struct Config {
    pub layers: usize,
    pub context_length: usize,
    pub width: usize,
    pub feed_forward: usize,
    /// Every layer with this position in a group of this size, counted from 1,
    /// uses full attention.
    pub full_attention_interval: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rope_dims: usize,
    pub rope_base: f32,
    pub norm_eps: f32,
    pub conv_kernel: usize,
    /// Numbers per head in linear attention.
    pub linear_dim: usize,
    pub key_heads: usize,
    pub value_heads: usize,
}

impl Config {
    pub fn read(header: &Header) -> Result<Self> {
        let size = |name: &str| {
            let key = format!("qwen35.{name}");
            let n = header.unsigned(&key)?;
            if n == 0 || n > MAX_SIZE {
                return Err(Error::InvalidFile(format!("the setting {key} is {n}")));
            }
            Ok(n as usize)
        };
        // A list of layer types would replace the fixed interval.
        for name in ["attention.recurrent_layers", "nextn_predict_layers"] {
            if header.has(&format!("qwen35.{name}")) {
                return Err(Error::Unsupported(format!("the setting qwen35.{name}")));
            }
        }
        let c = Self {
            layers: size("block_count")?,
            context_length: size("context_length")?,
            width: size("embedding_length")?,
            feed_forward: size("feed_forward_length")?,
            full_attention_interval: size("full_attention_interval")?,
            heads: size("attention.head_count")?,
            kv_heads: size("attention.head_count_kv")?,
            head_dim: size("attention.key_length")?,
            rope_dims: size("rope.dimension_count")?,
            rope_base: header.float("qwen35.rope.freq_base")? as f32,
            norm_eps: header.float("qwen35.attention.layer_norm_rms_epsilon")? as f32,
            conv_kernel: size("ssm.conv_kernel")?,
            linear_dim: size("ssm.state_size")?,
            key_heads: size("ssm.group_count")?,
            value_heads: size("ssm.time_step_rank")?,
        };
        let check = |ok: bool, message: &str| {
            if ok { Ok(()) } else { Err(Error::InvalidFile(message.into())) }
        };
        check(
            size("attention.value_length")? == c.head_dim,
            "keys and values have different lengths",
        )?;
        check(
            size("ssm.inner_size")? == c.value_heads * c.linear_dim,
            "the linear attention sizes do not match",
        )?;
        check(
            c.rope_base.is_finite() && c.rope_base > 0.0,
            "the rotary position base is not a positive number",
        )?;
        check(
            c.norm_eps.is_finite() && c.norm_eps > 0.0,
            "the normalization constant is not a positive number",
        )?;
        Ok(c)
    }

    pub fn is_full_attention(&self, layer: usize) -> bool {
        (layer + 1).is_multiple_of(self.full_attention_interval)
    }
}
