//! Writing a reply.

use varangian_core::Result;

use crate::sampling::Sampler;
use crate::text::stream::CharacterStream;
use crate::{CancelToken, Error, Sampling, Session};

/// Settings for [`Session::generate`].
#[derive(Clone, Debug)]
pub struct GenerateOptions {
    /// The most tokens to write. At least 1.
    pub max_tokens: usize,
    /// How to choose each token.
    pub sampling: Sampling,
    /// Stops the reply.
    pub cancel: CancelToken,
}

/// Why a reply ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopReason {
    /// The model ended its reply.
    EndOfReply,
    /// It reached [`GenerateOptions::max_tokens`].
    MaxTokens,
    /// The session holds as many tokens as it can.
    ContextFull,
    /// The caller cancelled it, or did not wait for its end.
    Cancelled,
}

/// A reply in progress.
///
/// The session has read every token whose text was returned, except the marker
/// that ends a reply. Dropping a reply early leaves the session usable.
pub struct Generation<'a> {
    session: &'a mut Session,
    sampler: Sampler,
    cancel: CancelToken,
    left: usize,
    stream: CharacterStream,
    text: String,
    tokens: Vec<u32>,
    stop: Option<StopReason>,
}

impl<'a> Generation<'a> {
    pub(crate) fn new(session: &'a mut Session, options: GenerateOptions) -> Result<Self> {
        if options.max_tokens == 0 {
            return Err(Error::InvalidInput("a reply of at most 0 tokens".into()));
        }
        Ok(Self {
            session,
            sampler: Sampler::new(options.sampling)?,
            cancel: options.cancel,
            left: options.max_tokens,
            stream: CharacterStream::default(),
            text: String::new(),
            tokens: Vec::new(),
            stop: None,
        })
    }

    /// The next piece of text, or `None` at the end of the reply. A piece is
    /// never empty and contains only complete characters.
    pub fn next_text(&mut self) -> Result<Option<&str>> {
        self.text.clear();
        while self.text.is_empty() && self.stop.is_none() {
            self.stop = self.step()?;
            if self.stop.is_some() {
                self.stream.finish(&mut self.text);
            }
        }
        Ok(if self.text.is_empty() { None } else { Some(&self.text) })
    }

    /// Writes one token, or says why not.
    fn step(&mut self) -> Result<Option<StopReason>> {
        if self.cancel.is_cancelled() {
            return Ok(Some(StopReason::Cancelled));
        }
        if self.left == 0 {
            return Ok(Some(StopReason::MaxTokens));
        }
        let token = self.sampler.choose(self.session.scores()?)?;
        if self.session.shared.tokenizer.is_end(token) {
            return Ok(Some(StopReason::EndOfReply));
        }
        if self.session.position() == self.session.context_length() {
            return Ok(Some(StopReason::ContextFull));
        }
        // Checked above. From here the token is finished even if the caller
        // cancels, so that the session matches the text.
        self.session.read(&[token], &CancelToken::new())?;
        self.left -= 1;
        self.tokens.push(token);
        self.stream.push(self.session.shared.tokenizer.bytes(token), &mut self.text);
        Ok(None)
    }

    /// The tokens written so far.
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// Ends the reply and says why it ended. If there was more to come, that is
    /// [`StopReason::Cancelled`].
    pub fn finish(self) -> StopReason {
        self.stop.unwrap_or(StopReason::Cancelled)
    }
}

/// Leaves out the text.
impl std::fmt::Debug for Generation<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Generation")
            .field("tokens", &self.tokens.len())
            .field("stop", &self.stop)
            .finish_non_exhaustive()
    }
}
