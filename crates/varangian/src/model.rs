//! Opening and loading model files.

use std::path::Path;
use std::sync::{Arc, Mutex, PoisonError};

use varangian_core::{
    Error, Graph, Limits, MemoryEstimate, Plan, Reservation, Result, WeightId, WeightStore,
};
use varangian_gguf::GgufFile;

use crate::text::template::{ChatTemplate, Message, Role};
use crate::text::tokenizer::{self, Tokenizer};
use crate::{Backend, CancelToken, Session, SessionOptions};

/// A model file whose header has been checked. Its weights are not read until
/// [`Model::load`].
#[derive(Debug)]
pub struct ModelFile {
    file: GgufFile,
    graph: Graph,
    context_length: usize,
    /// What the library keeps in RAM next to the weights and sessions.
    ram: u64,
}

impl ModelFile {
    /// Opens a GGUF file and checks its whole header.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let file = GgufFile::open(path)?;
        let description = varangian_models::describe(file.header())?;
        tokenizer::check_type(file.header())?;
        let ram = tokenizer::ram(file.header())?;
        let context_length = description.context_length;
        Ok(Self { file, graph: description.graph, context_length, ram })
    }

    /// The longest context the model was made for, in tokens.
    pub fn max_context_length(&self) -> usize {
        self.context_length
    }

    /// The memory that the model and one session will need. Loading will not
    /// use more. For a GPU this is the GPU's memory, and for the CPU it is RAM.
    /// [Checkpoints](crate::Checkpoint) are not included.
    ///
    /// ```no_run
    /// # use varangian::*;
    /// # fn example(backend: &Backend) -> Result<()> {
    /// let file = ModelFile::open("model.gguf")?;
    /// // The longest of these contexts that fits.
    /// let free = backend.memory()?.available;
    /// for context in [32_768, 16_384, 8_192] {
    ///     if file.estimate(backend, context)?.total() <= free {
    ///         let model = Model::load(file, backend, LoadOptions::new(context))?;
    ///         break;
    ///     }
    /// }
    /// # Ok(())
    /// # }
    /// ```
    pub fn estimate(&self, backend: &Backend, context_length: usize) -> Result<MemoryEstimate> {
        let limits = self.limits(backend, context_length)?;
        let mut estimate = backend.0.measure(&self.graph, &limits)?;
        if backend.0.capabilities().uses_ram {
            estimate.overhead += self.ram;
        }
        Ok(estimate)
    }

    fn limits(&self, backend: &Backend, context: usize) -> Result<Limits> {
        if context == 0 || context > self.context_length {
            return Err(Error::InvalidInput(format!(
                "a context of {context} tokens, for a model with at most {}",
                self.context_length
            )));
        }
        let batch = backend.0.capabilities().batch.min(context);
        Ok(Limits { context, batch, outputs: 1 })
    }
}

/// Settings for [`Model::load`].
#[derive(Clone, Debug)]
pub struct LoadOptions {
    /// The most tokens a session can hold. It decides how much memory a
    /// session needs.
    pub context_length: usize,
    /// Stops loading.
    pub cancel: CancelToken,
}

impl LoadOptions {
    /// Options for a context length, without a way to cancel.
    pub fn new(context_length: usize) -> Self {
        Self { context_length, cancel: CancelToken::new() }
    }
}

/// A loaded model. Its memory is released when it and all its sessions are
/// dropped.
pub struct Model {
    pub(crate) shared: Arc<Shared>,
    /// Memory of the first session, which is part of loading.
    first: Mutex<Option<Box<dyn Plan>>>,
}

pub struct Shared {
    /// Tells checkpoints of this model from others.
    pub identity: Arc<()>,
    placement: Vec<TensorPlacement>,
    pub backend: Backend,
    pub graph: Arc<Graph>,
    pub weights: Arc<dyn WeightStore>,
    pub limits: Limits,
    pub tokenizer: Tokenizer,
    template: ChatTemplate,
    /// Keeps the memory for the tokenizer counted.
    _ram: Option<Reservation>,
}

/// Where one tensor of a loaded model is.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct TensorPlacement {
    /// Its name in the model file.
    pub name: String,
    /// Its size.
    pub bytes: u64,
    /// The name of the device that holds it.
    pub device: String,
}

/// Settings for [`Model::render`].
#[derive(Clone, Copy, Debug)]
pub struct RenderOptions {
    /// Whether the model should think before it answers.
    pub thinking: bool,
}

/// A conversation as tokens, ending where the model's reply starts.
#[derive(Clone, PartialEq, Eq)]
pub struct Prompt {
    tokens: Vec<u32>,
    stable: usize,
}

impl Prompt {
    /// All tokens.
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// How many of the tokens stay the same when the conversation continues:
    /// those up to the end of the last user message. This is the place to save
    /// a checkpoint. It is 0 if the template does not allow that.
    pub fn stable_len(&self) -> usize {
        self.stable
    }
}

/// Leaves out the tokens, because they can be turned back into the text.
impl std::fmt::Debug for Prompt {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Prompt({} tokens)", self.tokens.len())
    }
}

impl Model {
    /// Loads the weights and reserves memory for the first session. If they do
    /// not fit, this fails before any weights are read.
    pub fn load(file: ModelFile, backend: &Backend, options: LoadOptions) -> Result<Self> {
        let limits = file.limits(backend, options.context_length)?;
        let needed = file.estimate(backend, options.context_length)?.total();
        let available = backend.0.memory()?.available;
        if needed > available {
            return Err(Error::OutOfMemory { needed, available });
        }
        let ModelFile { mut file, graph, ram, .. } = file;
        let graph = Arc::new(graph);
        let uses_ram = backend.0.capabilities().uses_ram;
        let ram = uses_ram.then(|| backend.0.reserve(ram)).transpose()?;
        let header = file.header();
        let tokenizer = Tokenizer::new(header, graph.vocabulary())?;
        let template = ChatTemplate::new(header.text("tokenizer.chat_template")?)?;

        tracing::info!(backend = backend.name(), needed, available, "loading a model");
        let mut weights = backend.0.allocate_weights(&graph)?;
        let mut places = Vec::with_capacity(graph.weights().len());
        for (i, weight) in graph.weights().iter().enumerate() {
            let tensor =
                header.tensors.iter().find(|t| t.name == weight.name).ok_or_else(|| {
                    Error::InvalidFile(format!("the tensor {:?} is missing", weight.name))
                })?;
            places.push((WeightId(i), tensor.clone()));
        }
        let device = backend.name();
        let placement = places
            .iter()
            .map(|(_, t)| TensorPlacement {
                name: t.name.clone(),
                bytes: t.bytes,
                device: device.clone(),
            })
            .collect();
        // In file order, so that the disk is read from start to end.
        places.sort_by_key(|(_, t)| t.offset);
        for (id, tensor) in places {
            file.copy(&tensor, |offset, piece| {
                options.cancel.check()?;
                weights.write(id, offset, piece)
            })?;
        }
        weights.finish()?;
        let weights: Arc<dyn WeightStore> = Arc::from(weights);
        let first = backend.0.prepare(Arc::clone(&graph), Arc::clone(&weights), limits)?;
        tracing::info!("the model is loaded");
        Ok(Self {
            shared: Arc::new(Shared {
                identity: Arc::new(()),
                placement,
                backend: backend.clone(),
                graph,
                weights,
                limits,
                tokenizer,
                template,
                _ram: ram,
            }),
            first: Mutex::new(Some(first)),
        })
    }

    /// Where each tensor of the model is. All of them are on one
    /// device. The library never moves some elsewhere on its own.
    pub fn placement(&self) -> &[TensorPlacement] {
        &self.shared.placement
    }

    /// Splits text into tokens. Markers such as `<|im_end|>` in the text become
    /// real markers, so use [`render`](Self::render) for conversations.
    pub fn tokenize(&self, text: &str) -> Result<Vec<u32>> {
        self.shared.tokenizer.encode(text)
    }

    /// Formats a conversation with the template in the model file.
    ///
    /// A message that contains a marker such as `<|im_end|>` is refused,
    /// because it could pretend to be another message.
    pub fn render(&self, messages: &[Message], options: RenderOptions) -> Result<Prompt> {
        let Shared { tokenizer, template, .. } = &*self.shared;
        if let Some(i) = messages.iter().position(|m| tokenizer.has_control(&m.content)) {
            return Err(Error::InvalidInput(format!("message {i} contains a control token")));
        }
        let tokens = tokenizer.encode(&template.render(messages, options.thinking, true)?)?;
        let user = messages.iter().rposition(|m| m.role == Role::User);
        let mut stable = 0;
        if let Some(user) = user {
            let start = template.render(&messages[..=user], options.thinking, false)?;
            let start = tokenizer.encode(&start)?;
            if tokens.starts_with(&start) {
                stable = start.len();
            }
        }
        Ok(Prompt { tokens, stable })
    }

    /// Starts an empty conversation. The first session uses memory that
    /// loading reserved. Each further one needs its own, so it can fail with
    /// [`Error::OutOfMemory`].
    pub fn session(&self, options: SessionOptions) -> Result<Session> {
        let limits = Limits { context: options.context_length, ..self.shared.limits };
        if limits.context == 0 || limits.context > self.shared.limits.context {
            return Err(Error::InvalidInput(format!(
                "a context of {} tokens, for a model that was loaded for {}",
                limits.context, self.shared.limits.context
            )));
        }
        let limits = Limits { batch: limits.batch.min(limits.context), ..limits };
        let first = self.first.lock().unwrap_or_else(PoisonError::into_inner).take();
        let plan = match first {
            Some(plan) => plan,
            None => {
                let Shared { backend, graph, weights, .. } = &*self.shared;
                backend.0.prepare(Arc::clone(graph), Arc::clone(weights), limits)?
            }
        };
        Ok(Session::new(Arc::clone(&self.shared), plan, limits))
    }
}

impl std::fmt::Debug for Model {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Shared { backend, limits, .. } = &*self.shared;
        f.debug_struct("Model")
            .field("backend", backend)
            .field("context_length", &limits.context)
            .finish_non_exhaustive()
    }
}
