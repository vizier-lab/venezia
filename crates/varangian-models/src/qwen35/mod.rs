//! Qwen3.5, text only.
//!
//! The calculations follow the official model code in Hugging Face
//! Transformers, `models/qwen3_5/modeling_qwen3_5.py` (Apache-2.0). The names
//! and layout of the weights follow the GGUF converter of llama.cpp (MIT).

mod config;
mod graph;
mod tensors;

use varangian_core::{Header, Result};

use crate::{Description, ModelFamily};

pub struct Qwen35;

impl ModelFamily for Qwen35 {
    fn name(&self) -> &'static str {
        "qwen35"
    }

    fn describe(&self, header: &Header) -> Result<Description> {
        let config = config::Config::read(header)?;
        let mut tensors = tensors::Tensors::check(header, &config)?;
        let graph = graph::build(&config, &mut tensors)?;
        Ok(Description { graph, context_length: config.context_length })
    }
}
