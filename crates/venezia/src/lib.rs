//! An embeddable library that runs local language models on consumer hardware.
//!
//! The library reads a GGUF model file and runs the model inside your program.
//! It is a proof of concept: it supports the Qwen3.5 family only, and its
//! interface will change.
//!
//! ```no_run
//! use venezia::*;
//!
//! # fn main() -> Result<()> {
//! let backend = Backend::cpu(CpuOptions::default())?;
//! let file = ModelFile::open("model.gguf")?;
//! println!("needs {} bytes", file.estimate(&backend, 4096)?.total());
//! let model = Model::load(file, &backend, LoadOptions::new(4096))?;
//!
//! let messages = [Message::new(Role::User, "Why is the sky blue?")];
//! let prompt = model.render(&messages, RenderOptions { thinking: false })?;
//! let mut session = model.session(SessionOptions { context_length: 4096 })?;
//! session.read(prompt.tokens(), &CancelToken::new())?;
//! let mut reply = session.generate(GenerateOptions {
//!     max_tokens: 500,
//!     sampling: Sampling::Greedy,
//!     cancel: CancelToken::new(),
//! })?;
//! while let Some(text) = reply.next_text()? {
//!     print!("{text}");
//! }
//! # Ok(())
//! # }
//! ```
//!
//! # What to know
//!
//! - Calls block the current thread. A [`Model`] can be shared between threads.
//! - The library never uses the network, reads environment variables or changes
//!   global state. It reports progress through [`tracing`], and never logs
//!   prompts or replies.
//! - Before text is split into tokens, accent marks are merged with their
//!   letters where the model's tokenizer asks for it. The model may therefore
//!   write back a name in a different byte form than it was given.
//!
//! [`tracing`]: https://docs.rs/tracing
#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod backend;
mod cancel;
mod checkpoint;
mod generation;
mod model;
mod sampling;
mod session;
mod text;

pub use backend::Backend;
pub use cancel::CancelToken;
pub use checkpoint::Checkpoint;
pub use generation::{GenerateOptions, Generation, StopReason};
pub use model::{LoadOptions, Model, ModelFile, Prompt, RenderOptions, TensorPlacement};
pub use sampling::Sampling;
pub use session::{Session, SessionOptions};
pub use text::template::{Message, Role};
pub use venezia_core::{Error, MemoryEstimate, MemoryInfo, Result};
#[cfg(feature = "cpu")]
pub use venezia_cpu::CpuOptions;
#[cfg(feature = "vulkan")]
pub use venezia_vulkan::{MatrixPrecision, VulkanOptions};
