//! Checked reading of GGUF model files for Varangian.
//!
//! Files are treated as untrusted. The whole header is checked against the
//! size of the file before any weight is read. Ordinary file reads are used
//! instead of memory mapping, because a mapped file that another program
//! shortens would crash the host.
#![forbid(unsafe_code)]

mod reader;
mod weights;

pub use weights::GgufFile;
