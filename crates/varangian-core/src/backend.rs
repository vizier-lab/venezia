//! The boundary between models and hardware.

use std::any::Any;
use std::sync::Arc;

use crate::{DType, Error, Graph, MemoryEstimate, OpKind, Reservation, Result, StateId, WeightId};

/// What a backend supports. Model code may read this, but never which backend
/// it has.
#[derive(Clone, Debug)]
pub struct Capabilities {
    /// Types that [`Op::MatMul`](crate::Op::MatMul) and
    /// [`Op::Embed`](crate::Op::Embed) accept.
    pub dtypes: Vec<DType>,
    /// Operations.
    pub ops: Vec<OpKind>,
    /// How many tokens to read at once. A run cannot be interrupted, so a slow
    /// backend asks for fewer.
    pub batch: usize,
    /// Whether the backend keeps models in system RAM, which it then shares
    /// with the rest of the library.
    pub uses_ram: bool,
}

impl Capabilities {
    /// Fails if the graph needs an operation or type that is missing here.
    pub fn check(&self, graph: &Graph) -> Result<()> {
        if let Some(w) = graph.weights().iter().find(|w| !self.dtypes.contains(&w.dtype)) {
            return Err(Error::Unsupported(format!("type {} of tensor {:?}", w.dtype, w.name)));
        }
        match graph.nodes().iter().map(|n| n.op.kind()).find(|k| !self.ops.contains(k)) {
            Some(kind) => Err(Error::Unsupported(format!("the operation {kind:?}"))),
            None => Ok(()),
        }
    }
}

/// Memory of the device a backend uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryInfo {
    /// All memory of the device.
    pub total: u64,
    /// What may still be used: the free memory or the rest of the caller's
    /// limit, whichever is smaller.
    pub available: u64,
}

/// Sizes that are fixed when a session is created.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    /// The most tokens the session can hold.
    pub context: usize,
    /// The most tokens in one run.
    pub batch: usize,
    /// The most rows of scores in one run.
    pub outputs: usize,
}

/// What changes from run to run.
#[derive(Clone, Copy, Debug)]
pub struct StepInput<'a> {
    /// The next tokens.
    pub tokens: &'a [u32],
    /// How many tokens came before.
    pub position: usize,
    /// Calculate scores for this many of the last tokens. May be 0.
    pub outputs: usize,
}

impl StepInput<'_> {
    /// Fails if a run would go outside the session's limits.
    pub fn check(&self, graph: &Graph, limits: &Limits) -> Result<()> {
        let count = self.tokens.len();
        let available = limits.context.saturating_sub(self.position);
        if count > available {
            return Err(Error::ContextFull { requested: count, available });
        }
        if count == 0 || count > limits.batch || self.outputs > count.min(limits.outputs) {
            return Err(Error::InvalidInput(format!(
                "{count} tokens with {} rows of scores in one run",
                self.outputs
            )));
        }
        match self.tokens.iter().find(|&&t| t as usize >= graph.vocabulary()) {
            Some(t) => Err(Error::InvalidInput(format!("there is no token {t}"))),
            None => Ok(()),
        }
    }
}

/// One kind of hardware.
pub trait Backend: Send + Sync {
    /// For display and reports.
    fn name(&self) -> String;

    /// What it supports.
    fn capabilities(&self) -> &Capabilities;

    /// The memory of its device now.
    fn memory(&self) -> Result<MemoryInfo>;

    /// The memory that the weights and one session need. Real use is never
    /// above it.
    fn measure(&self, graph: &Graph, limits: &Limits) -> Result<MemoryEstimate>;

    /// Reserves memory for the weights.
    fn allocate_weights(&self, graph: &Graph) -> Result<Box<dyn WeightStore>>;

    /// Counts memory that the library uses next to the backend's own, such as
    /// for the tokenizer. Only called if [`Capabilities::uses_ram`].
    fn reserve(&self, bytes: u64) -> Result<Reservation>;

    /// Reserves memory for one session and gets the graph ready to run. Fails
    /// if an operation or type is not supported.
    fn prepare(
        &self,
        graph: Arc<Graph>,
        weights: Arc<dyn WeightStore>,
        limits: Limits,
    ) -> Result<Box<dyn Plan>>;
}

/// The weights of one model. It belongs to the backend that made it.
pub trait WeightStore: Any + Send + Sync {
    /// Copies stored bytes to `offset` in a weight.
    fn write(&mut self, weight: WeightId, offset: u64, data: &[u8]) -> Result<()>;

    /// Finishes all copies. Called once, after the last write.
    fn finish(&mut self) -> Result<()>;
}

/// One session's memory and its prepared calculation.
pub trait Plan: Send {
    /// Processes tokens and updates the states. After an error, the states are
    /// undefined and the plan must not be used again.
    fn run(&mut self, input: &StepInput) -> Result<()>;

    /// The scores of the last run, one row after another.
    fn scores(&self) -> &[f32];

    /// Copies the first bytes of a state.
    fn read_state(&mut self, state: StateId, out: &mut [u8]) -> Result<()>;

    /// Replaces the first bytes of a state.
    fn write_state(&mut self, state: StateId, data: &[u8]) -> Result<()>;
}
