//! Shared types, the model graph and the backend boundary of Varangian.
//!
//! This is an internal building block. Programs use the `varangian` crate.

mod backend;
mod dtype;
mod error;
mod graph;
mod header;
mod memory;
pub mod quant;

pub use backend::{Backend, Capabilities, Limits, MemoryInfo, Plan, StepInput, WeightStore};
pub use dtype::DType;
pub use error::{Error, Result};
pub use graph::{
    Attention, GatedDelta, Graph, GraphBuilder, Node, Op, OpKind, Operand, StateId, StateInfo,
    StateKind, Unary, ValueId, ValueInfo, WeightId, WeightInfo, rope_turns,
};
pub use header::{Header, MetaValue, TensorInfo};
pub use memory::{Budget, MemoryEstimate, Reservation, WorkingLayout, align_up};
