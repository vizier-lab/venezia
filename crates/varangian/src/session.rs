//! One conversation in progress.

use std::sync::Arc;

use varangian_core::{Error, Limits, Plan, Result, StepInput};

use crate::model::Shared;
use crate::{CancelToken, GenerateOptions, Generation};

/// Settings for [`Model::session`](crate::Model::session).
#[derive(Clone, Copy, Debug)]
pub struct SessionOptions {
    /// The most tokens this session can hold. At most the length the model was
    /// loaded with.
    pub context_length: usize,
}

/// One conversation: the tokens a model has read so far, and what it remembers
/// of them.
pub struct Session {
    pub(crate) shared: Arc<Shared>,
    pub(crate) plan: Box<dyn Plan>,
    pub(crate) limits: Limits,
    pub(crate) position: usize,
    pub(crate) scores: Vec<f32>,
    /// Set while the backend works, so that it stays set after an error. What
    /// the model remembers is unknown then.
    pub(crate) failed: bool,
}

impl Session {
    pub(crate) fn new(shared: Arc<Shared>, plan: Box<dyn Plan>, limits: Limits) -> Self {
        Self { shared, plan, limits, position: 0, scores: Vec::new(), failed: false }
    }

    /// The number of tokens read so far, including the model's own replies.
    pub fn position(&self) -> usize {
        self.position
    }

    /// The most tokens this session can hold.
    pub fn context_length(&self) -> usize {
        self.limits.context
    }

    pub(crate) fn check_usable(&self) -> Result<()> {
        if self.failed {
            return Err(Error::Backend("this session failed earlier and cannot be used".into()));
        }
        Ok(())
    }

    /// Reads tokens after those already read. If there are none, or they do not
    /// fit, this fails and nothing is read.
    ///
    /// Cancelling takes effect between batches and returns
    /// [`Error::Cancelled`]. The session stays usable, and
    /// [`position`](Self::position) says how far it got.
    pub fn read(&mut self, tokens: &[u32], cancel: &CancelToken) -> Result<()> {
        self.check_usable()?;
        if tokens.is_empty() {
            return Err(Error::InvalidInput("there are no tokens to read".into()));
        }
        let available = self.limits.context - self.position;
        if tokens.len() > available {
            return Err(Error::ContextFull { requested: tokens.len(), available });
        }
        let vocabulary = self.shared.graph.vocabulary();
        if let Some(t) = tokens.iter().find(|&&t| t as usize >= vocabulary) {
            return Err(Error::InvalidInput(format!("there is no token {t}")));
        }
        for batch in tokens.chunks(self.limits.batch) {
            cancel.check()?;
            self.failed = true;
            self.plan.run(&StepInput { tokens: batch, position: self.position, outputs: 1 })?;
            self.scores.clear();
            self.scores.extend_from_slice(self.plan.scores());
            self.position += batch.len();
            self.failed = false;
        }
        Ok(())
    }

    /// The model's score for every token as the next one, after the last token
    /// read. Higher is more likely.
    pub fn scores(&self) -> Result<&[f32]> {
        self.check_usable()?;
        if self.scores.is_empty() {
            return Err(Error::InvalidInput("the session has not read anything yet".into()));
        }
        Ok(&self.scores)
    }

    /// Starts a reply to everything read so far.
    pub fn generate(&mut self, options: GenerateOptions) -> Result<Generation<'_>> {
        self.scores()?;
        Generation::new(self, options)
    }
}

impl std::fmt::Debug for Session {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Session")
            .field("position", &self.position)
            .field("context_length", &self.limits.context)
            .field("failed", &self.failed)
            .finish_non_exhaustive()
    }
}
