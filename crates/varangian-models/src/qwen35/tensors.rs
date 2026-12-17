//! The tensors a Qwen3.5 file must have.

use std::collections::HashMap;

use varangian_core::{DType, Error, Header, Result, TensorInfo};

use super::config::Config;

/// The checked tensors of a file, by name.
pub struct Tensors {
    found: HashMap<String, TensorInfo>,
    pub has_output: bool,
}

/// Name, shape and whether it must be F32.
type Expected = (String, Vec<usize>, bool);

fn expected(c: &Config, vocabulary: usize, has_output: bool) -> Vec<Expected> {
    let mut list: Vec<Expected> = Vec::new();
    let mut matrix =
        |name: String, row: usize, rows: usize| list.push((name, vec![row, rows], false));
    matrix("token_embd.weight".into(), c.width, vocabulary);
    if has_output {
        matrix("output.weight".into(), c.width, vocabulary);
    }
    let (keys, values) = (c.key_heads * c.linear_dim, c.value_heads * c.linear_dim);
    for i in 0..c.layers {
        let name = |n: &str| format!("blk.{i}.{n}.weight");
        matrix(name("ffn_gate"), c.width, c.feed_forward);
        matrix(name("ffn_up"), c.width, c.feed_forward);
        matrix(name("ffn_down"), c.feed_forward, c.width);
        if c.is_full_attention(i) {
            // The query layer also produces the gate.
            matrix(name("attn_q"), c.width, 2 * c.heads * c.head_dim);
            matrix(name("attn_k"), c.width, c.kv_heads * c.head_dim);
            matrix(name("attn_v"), c.width, c.kv_heads * c.head_dim);
            matrix(name("attn_output"), c.heads * c.head_dim, c.width);
        } else {
            matrix(name("attn_qkv"), c.width, 2 * keys + values);
            matrix(name("attn_gate"), c.width, values);
            matrix(name("ssm_alpha"), c.width, c.value_heads);
            matrix(name("ssm_beta"), c.width, c.value_heads);
            matrix(name("ssm_out"), values, c.width);
        }
    }
    let mut plain = |name: String, shape: &[usize]| list.push((name, shape.to_vec(), true));
    plain("output_norm.weight".into(), &[c.width]);
    for i in 0..c.layers {
        let name = |n: &str| format!("blk.{i}.{n}");
        plain(name("attn_norm.weight"), &[c.width]);
        plain(name("post_attention_norm.weight"), &[c.width]);
        if c.is_full_attention(i) {
            plain(name("attn_q_norm.weight"), &[c.head_dim]);
            plain(name("attn_k_norm.weight"), &[c.head_dim]);
        } else {
            plain(name("ssm_a"), &[c.value_heads]);
            plain(name("ssm_dt.bias"), &[c.value_heads]);
            plain(name("ssm_norm.weight"), &[c.linear_dim]);
            plain(name("ssm_conv1d.weight"), &[c.conv_kernel, 2 * keys + values]);
        }
    }
    list
}

impl Tensors {
    /// Every expected tensor must exist with the right shape, and nothing else
    /// may exist, because ignoring a tensor could hide a different model.
    pub fn check(header: &Header, c: &Config) -> Result<Self> {
        // Building the list of expected names must not depend on an unchecked count.
        if c.layers > header.tensors.len() {
            return Err(Error::InvalidFile(format!(
                "{} layers cannot consist of {} tensors",
                c.layers,
                header.tensors.len()
            )));
        }
        let mut left: HashMap<&str, &TensorInfo> =
            header.tensors.iter().map(|t| (t.name.as_str(), t)).collect();
        let missing = |name: &str| Error::InvalidFile(format!("tensor {name:?} is missing"));
        let embedding =
            left.get("token_embd.weight").ok_or_else(|| missing("token_embd.weight"))?;
        let vocabulary = embedding.shape.get(1).map_or(0, |&n| n as usize);
        let has_output = left.contains_key("output.weight");

        let mut found = HashMap::new();
        for (name, shape, plain) in expected(c, vocabulary, has_output) {
            let t = left.remove(name.as_str()).ok_or_else(|| missing(&name))?;
            if !t.shape.iter().copied().eq(shape.iter().map(|&n| n as u64)) {
                return Err(Error::InvalidFile(format!(
                    "tensor {name:?} has shape {:?} instead of {shape:?}",
                    t.shape
                )));
            }
            if plain && t.dtype != DType::F32 {
                return Err(Error::Unsupported(format!("tensor {name:?} of type {}", t.dtype)));
            }
            found.insert(name, t.clone());
        }
        if let Some(name) = left.keys().min() {
            return Err(Error::Unsupported(format!("the tensor {name:?} in a qwen35 model")));
        }
        Ok(Self { found, has_output })
    }

    pub fn take(&mut self, name: &str) -> Result<TensorInfo> {
        self.found
            .remove(name)
            .ok_or_else(|| Error::InvalidFile(format!("tensor {name:?} is missing")))
    }
}
