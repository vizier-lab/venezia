//! Tiny `qwen35` models with random weights, built from a fixed seed. Their
//! text is meaningless, but every calculation is the same as in a real model.

use varangian_core::DType;

use crate::gguf::{GgufWriter, Value};
use crate::random::Random;

/// The chat template of the real models.
pub const CHAT_TEMPLATE: &str = include_str!("../reference/chat_template.jinja");

/// Which path through the code a tiny model takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tiny {
    /// F32 weights, a separate output layer and two value heads per key head.
    Plain,
    /// Like `Plain`, with all five types.
    Compressed,
    /// The embedding is also the output layer, and head counts are equal.
    Shared,
}

impl Tiny {
    pub const ALL: [Tiny; 3] = [Tiny::Plain, Tiny::Compressed, Tiny::Shared];
}

pub const LAYERS: usize = 8;
pub const WIDTH: usize = 256;
pub const FEED_FORWARD: usize = 512;
pub const HEADS: usize = 4;
pub const KV_HEADS: usize = 2;
pub const HEAD_DIM: usize = 64;
pub const ROPE_DIMS: usize = 16;
pub const KEY_HEADS: usize = 4;
pub const LINEAR_DIM: usize = 32;
pub const CONTEXT: usize = 4096;

/// How byte-level BPE writes each byte as a visible character.
fn byte_characters() -> Vec<char> {
    let visible = |b: u32| matches!(b, 0x21..=0x7e | 0xa1..=0xac | 0xae..=0xff);
    let mut next = 256;
    (0..256)
        .map(|b| {
            let c = if visible(b) {
                b
            } else {
                next += 1;
                next - 1
            };
            char::from_u32(c).unwrap()
        })
        .collect()
}

/// All single bytes, a few merges and the markers the template uses.
pub struct Vocabulary {
    pub tokens: Vec<String>,
    pub types: Vec<i32>,
    pub merges: Vec<String>,
}

pub fn vocabulary() -> Vocabulary {
    let mut tokens: Vec<String> = byte_characters().iter().map(char::to_string).collect();
    // "é" is the bytes C3 A9, which are written as "Ã" and "©".
    let pairs =
        [("h", "e"), ("l", "l"), ("he", "ll"), ("hell", "o"), ("Ġ", "t"), ("Ġt", "he"), ("Ã", "©")];
    let merges = pairs.iter().map(|(a, b)| format!("{a} {b}")).collect();
    tokens.extend(pairs.iter().map(|(a, b)| format!("{a}{b}")));
    let mut types = vec![1; tokens.len()];
    for (token, kind) in [
        ("<|endoftext|>", 3),
        ("<|im_start|>", 3),
        ("<|im_end|>", 3),
        ("<think>", 4),
        ("</think>", 4),
        ("[PAD0]", 5),
    ] {
        tokens.push(token.into());
        types.push(kind);
    }
    Vocabulary { tokens, types, merges }
}

/// The header and weights of a tiny model, ready to change before `finish`.
pub fn writer(kind: Tiny) -> GgufWriter {
    let compressed = kind == Tiny::Compressed;
    let value_heads = if kind == Tiny::Shared { KEY_HEADS } else { 2 * KEY_HEADS };
    let vocabulary = vocabulary();
    let count = vocabulary.tokens.len();
    let id = |t: &str| vocabulary.tokens.iter().position(|x| x == t).unwrap() as u32;
    let (eos, pad) = (id("<|im_end|>"), id("[PAD0]"));

    let mut w = GgufWriter::new();
    w.meta("general.architecture", Value::Text("qwen35".into()));
    w.meta("general.name", Value::Text(format!("tiny {kind:?}")));
    for (key, value) in [
        ("block_count", LAYERS),
        ("context_length", CONTEXT),
        ("embedding_length", WIDTH),
        ("feed_forward_length", FEED_FORWARD),
        ("attention.head_count", HEADS),
        ("attention.head_count_kv", KV_HEADS),
        ("attention.key_length", HEAD_DIM),
        ("attention.value_length", HEAD_DIM),
        ("ssm.conv_kernel", 4),
        ("ssm.state_size", LINEAR_DIM),
        ("ssm.group_count", KEY_HEADS),
        ("ssm.time_step_rank", value_heads),
        ("ssm.inner_size", value_heads * LINEAR_DIM),
        ("full_attention_interval", 4),
        ("rope.dimension_count", ROPE_DIMS),
    ] {
        w.meta(&format!("qwen35.{key}"), Value::U32(value as u32));
    }
    w.meta("qwen35.rope.dimension_sections", Value::I32s(vec![3, 3, 2, 0]));
    w.meta("qwen35.rope.freq_base", Value::F32(1e7));
    w.meta("qwen35.attention.layer_norm_rms_epsilon", Value::F32(1e-6));
    w.meta("tokenizer.ggml.model", Value::Text("gpt2".into()));
    w.meta("tokenizer.ggml.pre", Value::Text("qwen35".into()));
    w.meta("tokenizer.ggml.tokens", Value::Texts(vocabulary.tokens));
    w.meta("tokenizer.ggml.token_type", Value::I32s(vocabulary.types));
    w.meta("tokenizer.ggml.merges", Value::Texts(vocabulary.merges));
    w.meta("tokenizer.ggml.eos_token_id", Value::U32(eos));
    w.meta("tokenizer.ggml.padding_token_id", Value::U32(pad));
    w.meta("tokenizer.chat_template", Value::Text(CHAT_TEMPLATE.into()));

    let mut r = Random::new(35);
    let mut matrix = |w: &mut GgufWriter, name: &str, dtype, row: usize, rows: usize| {
        let dtype = if compressed { dtype } else { DType::F32 };
        let size = 2.0 / (row as f32).sqrt();
        let data = r.stored(dtype, row * rows, size);
        w.tensor(name, dtype, &[row as u64, rows as u64], data);
    };
    matrix(&mut w, "token_embd.weight", DType::Q4K, WIDTH, count);
    if kind != Tiny::Shared {
        matrix(&mut w, "output.weight", DType::Q6K, WIDTH, count);
    }
    let (keys, values) = (KEY_HEADS * LINEAR_DIM, value_heads * LINEAR_DIM);
    for i in 0..LAYERS {
        let name = |n: &str| format!("blk.{i}.{n}.weight");
        matrix(&mut w, &name("ffn_gate"), DType::Q4K, WIDTH, FEED_FORWARD);
        matrix(&mut w, &name("ffn_up"), DType::Q4K, WIDTH, FEED_FORWARD);
        matrix(&mut w, &name("ffn_down"), DType::Q6K, FEED_FORWARD, WIDTH);
        if i % 4 == 3 {
            matrix(&mut w, &name("attn_q"), DType::Q4K, WIDTH, 2 * HEADS * HEAD_DIM);
            matrix(&mut w, &name("attn_k"), DType::Q4K, WIDTH, KV_HEADS * HEAD_DIM);
            matrix(&mut w, &name("attn_v"), DType::Q6K, WIDTH, KV_HEADS * HEAD_DIM);
            matrix(&mut w, &name("attn_output"), DType::Q4K, HEADS * HEAD_DIM, WIDTH);
        } else {
            // A row of 128 in the `Shared` model would not fill a block, but
            // that model is never compressed.
            matrix(&mut w, &name("attn_qkv"), DType::Q5K, WIDTH, 2 * keys + values);
            matrix(&mut w, &name("attn_gate"), DType::Q4K, WIDTH, values);
            matrix(&mut w, &name("ssm_out"), DType::Q5K, values, WIDTH);
            matrix(&mut w, &name("ssm_alpha"), DType::Q8_0, WIDTH, value_heads);
            matrix(&mut w, &name("ssm_beta"), DType::Q8_0, WIDTH, value_heads);
        }
    }

    let mut r = Random::new(36);
    let mut row = |w: &mut GgufWriter, name: &str, shape: &[usize], low: f32, high: f32| {
        let data = r.floats(shape.iter().product(), low, high);
        let shape: Vec<u64> = shape.iter().map(|&n| n as u64).collect();
        w.tensor(name, DType::F32, &shape, data.iter().flat_map(|v| v.to_le_bytes()).collect());
    };
    row(&mut w, "output_norm.weight", &[WIDTH], 0.8, 1.2);
    for i in 0..LAYERS {
        let name = |n: &str| format!("blk.{i}.{n}");
        row(&mut w, &name("attn_norm.weight"), &[WIDTH], 0.8, 1.2);
        row(&mut w, &name("post_attention_norm.weight"), &[WIDTH], 0.8, 1.2);
        if i % 4 == 3 {
            row(&mut w, &name("attn_q_norm.weight"), &[HEAD_DIM], 0.8, 1.2);
            row(&mut w, &name("attn_k_norm.weight"), &[HEAD_DIM], 0.8, 1.2);
        } else {
            row(&mut w, &name("ssm_a"), &[value_heads], -8.0, -0.05);
            row(&mut w, &name("ssm_dt.bias"), &[value_heads], -6.0, -1.0);
            row(&mut w, &name("ssm_norm.weight"), &[LINEAR_DIM], 0.8, 1.2);
            row(&mut w, &name("ssm_conv1d.weight"), &[4, 2 * keys + values], -1.0, 1.0);
        }
    }
    w
}

/// The bytes of a tiny model file.
pub fn file(kind: Tiny) -> Vec<u8> {
    writer(kind).finish()
}
