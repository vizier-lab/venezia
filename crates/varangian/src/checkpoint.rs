//! Saving a conversation and going back to it.

use std::sync::Arc;

use varangian_core::{Error, Result, StateId};

use crate::Session;

/// A copy of everything a [`Session`] remembers, kept in RAM.
///
/// It never changes and can be restored any number of times, into any session
/// of the same loaded [`Model`](crate::Model) with enough room. It does not
/// keep the model or its session alive.
pub struct Checkpoint {
    /// Shared by everything that belongs to one loaded model.
    model: Arc<()>,
    position: usize,
    states: Vec<Vec<u8>>,
    scores: Vec<f32>,
}

impl Checkpoint {
    /// The number of tokens it covers.
    pub fn position(&self) -> usize {
        self.position
    }

    /// The RAM it uses.
    pub fn bytes(&self) -> u64 {
        let states: usize = self.states.iter().map(Vec::len).sum();
        (states + size_of_val(&self.scores[..])) as u64
    }
}

impl Session {
    /// Copies everything read so far, so that it does not have to be read
    /// again. [`Prompt::stable_len`](crate::Prompt::stable_len) says where this
    /// is useful.
    ///
    /// ```no_run
    /// # use varangian::*;
    /// # fn example(model: &Model, session: &mut Session) -> Result<()> {
    /// # let cancel = CancelToken::new();
    /// let mut messages = vec![Message::new(Role::User, "A long text, and a question.")];
    /// let prompt = model.render(&messages, RenderOptions { thinking: false })?;
    /// let (stable, rest) = prompt.tokens().split_at(prompt.stable_len());
    /// session.read(stable, &cancel)?;
    /// let saved = session.checkpoint()?;
    /// session.read(rest, &cancel)?;
    /// // Write the reply. For the next question, only new tokens are read.
    /// messages.push(Message::new(Role::Assistant, "The reply."));
    /// messages.push(Message::new(Role::User, "Another question."));
    /// let next = model.render(&messages, RenderOptions { thinking: false })?;
    /// assert!(next.tokens().starts_with(stable));
    /// session.restore(&saved)?;
    /// session.read(&next.tokens()[saved.position()..], &cancel)?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn checkpoint(&mut self) -> Result<Checkpoint> {
        let scores = self.scores()?.to_vec();
        let graph = Arc::clone(&self.shared.graph);
        let mut states = Vec::with_capacity(graph.states().len());
        for (i, state) in graph.states().iter().enumerate() {
            let len = state.bytes(self.position) as usize;
            let mut copy = Vec::new();
            // The system does not say how much it could have given.
            copy.try_reserve_exact(len)
                .map_err(|_| Error::OutOfMemory { needed: len as u64, available: 0 })?;
            copy.resize(len, 0);
            self.plan.read_state(StateId(i), &mut copy)?;
            states.push(copy);
        }
        Ok(Checkpoint {
            model: Arc::clone(&self.shared.identity),
            position: self.position,
            states,
            scores,
        })
    }

    /// Goes back to a checkpoint. The next token read follows the last one it
    /// covers, and [`scores`](Self::scores) are those after that token.
    ///
    /// Fails with [`Error::CheckpointMismatch`] if it belongs to another loaded
    /// model or does not fit in this session, which then stays as it was.
    pub fn restore(&mut self, checkpoint: &Checkpoint) -> Result<()> {
        self.check_usable()?;
        if !Arc::ptr_eq(&checkpoint.model, &self.shared.identity) {
            return Err(Error::CheckpointMismatch("it belongs to another loaded model".into()));
        }
        if checkpoint.position > self.limits.context {
            return Err(Error::CheckpointMismatch(format!(
                "it covers {} tokens, and this session holds {}",
                checkpoint.position, self.limits.context
            )));
        }
        self.failed = true;
        for (i, state) in checkpoint.states.iter().enumerate() {
            self.plan.write_state(StateId(i), state)?;
        }
        self.scores.clone_from(&checkpoint.scores);
        self.position = checkpoint.position;
        self.failed = false;
        Ok(())
    }
}

impl std::fmt::Debug for Checkpoint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Checkpoint")
            .field("position", &self.position)
            .field("bytes", &self.bytes())
            .finish_non_exhaustive()
    }
}
