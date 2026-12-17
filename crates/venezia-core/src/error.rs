//! The one error type of the library.

/// The result of every call that can fail.
pub type Result<T> = std::result::Result<T, Error>;

/// What went wrong. No variant carries prompt or reply text, so an error can
/// be logged safely.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// Reading the model file failed.
    #[error("could not read the model file: {0}")]
    Io(#[from] std::io::Error),
    /// The model file is damaged or does not follow the format.
    #[error("invalid model file: {0}")]
    InvalidFile(String),
    /// The file or device needs something this version does not support.
    #[error("not supported: {0}")]
    Unsupported(String),
    /// The model or session does not fit in the caller's limit or in free memory.
    #[error("not enough memory: {needed} bytes needed, {available} available")]
    OutOfMemory {
        /// Bytes that the request needs.
        needed: u64,
        /// Bytes that may still be used.
        available: u64,
    },
    /// The tokens do not fit in the context.
    #[error("the context is full: {requested} tokens requested, {available} available")]
    ContextFull {
        /// Tokens that were requested.
        requested: usize,
        /// Tokens that still fit.
        available: usize,
    },
    /// The checkpoint does not belong to this session's model and setup.
    #[error("the checkpoint does not match this session: {0}")]
    CheckpointMismatch(String),
    /// An argument is not valid.
    #[error("invalid input: {0}")]
    InvalidInput(String),
    /// The model's chat template refused the conversation.
    #[error("the chat template refused the conversation: {0}")]
    Template(String),
    /// The caller cancelled the work.
    #[error("cancelled")]
    Cancelled,
    /// The GPU was lost. The model must be loaded again.
    #[error("the device was lost: {0}")]
    DeviceLost(String),
    /// The backend failed in another way.
    #[error("backend error: {0}")]
    Backend(String),
}
