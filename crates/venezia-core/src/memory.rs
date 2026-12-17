//! Sizes and limits. The estimate and the real allocation both use these, so
//! they cannot drift apart.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::{Error, Graph, Limits, Result, ValueId};

/// Rounds up to a multiple of `align`.
pub fn align_up(n: u64, align: u64) -> u64 {
    n.div_ceil(align) * align
}

/// The memory a model and one session need, in bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemoryEstimate {
    /// The weights.
    pub weights: u64,
    /// What a session remembers, for the full context length.
    pub session: u64,
    /// Temporary values.
    pub working: u64,
    /// What comes on top. On a GPU, a stated allowance for the driver. On the
    /// CPU, the tokenizer and other small things.
    pub overhead: u64,
}

impl MemoryEstimate {
    /// Everything together.
    pub fn total(&self) -> u64 {
        self.weights + self.session + self.working + self.overhead
    }
}

/// Where each temporary value lives in one shared block. Values that are never
/// needed at the same time share space.
#[derive(Clone, Debug)]
pub struct WorkingLayout {
    offsets: Vec<u64>,
    /// Size of the block in bytes.
    pub bytes: u64,
}

impl WorkingLayout {
    /// Plans the block for 32-bit numbers, with every value at a multiple of
    /// `align` bytes.
    pub fn new(graph: &Graph, limits: &Limits, align: u64) -> Self {
        let size = |v: usize| {
            let info = graph.values()[v];
            let rows = if info.selected { limits.outputs } else { limits.batch };
            align_up(4 * info.width as u64 * rows as u64, align)
        };
        let count = graph.values().len();
        let mut last_use = vec![0; count];
        for (i, node) in graph.nodes().iter().enumerate() {
            last_use[node.output.0] = i;
            for x in node.op.inputs() {
                last_use[x.0] = i;
            }
        }
        // The scores are read after the run.
        last_use[graph.scores().0] = usize::MAX;

        let mut offsets = vec![0; count];
        // (offset, end, value), sorted by offset
        let mut live: Vec<(u64, u64, usize)> = Vec::new();
        let mut bytes = 0;
        for (i, node) in graph.nodes().iter().enumerate() {
            live.retain(|&(_, _, v)| last_use[v] >= i);
            let v = node.output.0;
            let need = size(v);
            let mut at = 0;
            for &(start, end, _) in &live {
                if at + need <= start {
                    break;
                }
                at = at.max(end);
            }
            offsets[v] = at;
            bytes = bytes.max(at + need);
            let place = live.partition_point(|&(start, _, _)| start < at);
            live.insert(place, (at, at + need, v));
        }
        Self { offsets, bytes }
    }

    /// Where a value starts, in bytes.
    pub fn offset(&self, value: ValueId) -> u64 {
        self.offsets[value.0]
    }
}

impl Graph {
    /// Bytes for all weights, each starting at a multiple of `align`.
    pub fn weight_bytes(&self, align: u64) -> Result<u64> {
        self.weights().iter().try_fold(0u64, |sum, w| {
            sum.checked_add(align_up(w.bytes()?, align))
                .ok_or_else(|| Error::InvalidFile("the weights are too large".into()))
        })
    }

    /// Bytes for all states of a session, each starting at a multiple of `align`.
    pub fn state_bytes(&self, context: usize, align: u64) -> u64 {
        self.states().iter().map(|s| align_up(s.bytes(context), align)).sum()
    }
}

/// Memory that one backend has handed out, checked against the caller's limit.
#[derive(Debug)]
pub struct Budget {
    limit: Option<u64>,
    used: AtomicU64,
}

impl Budget {
    /// `None` means that only the free memory counts.
    pub fn new(limit: Option<u64>) -> Arc<Self> {
        Arc::new(Self { limit, used: AtomicU64::new(0) })
    }

    /// Bytes handed out now.
    pub fn used(&self) -> u64 {
        self.used.load(Ordering::Acquire)
    }

    /// What may still be used, given the free memory of the device.
    pub fn available(&self, free: u64) -> u64 {
        self.limit.map_or(free, |limit| free.min(limit.saturating_sub(self.used())))
    }

    /// Takes `bytes`, or fails with the need and what is available.
    pub fn reserve(self: &Arc<Self>, bytes: u64, free: u64) -> Result<Reservation> {
        let ceiling = self.limit.unwrap_or(u64::MAX);
        let fits = bytes <= free
            && self
                .used
                .try_update(Ordering::AcqRel, Ordering::Acquire, |used| {
                    used.checked_add(bytes).filter(|&sum| sum <= ceiling)
                })
                .is_ok();
        if !fits {
            return Err(Error::OutOfMemory { needed: bytes, available: self.available(free) });
        }
        Ok(Reservation { budget: Arc::clone(self), bytes })
    }
}

/// A part of a [`Budget`]. Dropping it gives the bytes back.
#[derive(Debug)]
pub struct Reservation {
    budget: Arc<Budget>,
    bytes: u64,
}

impl Drop for Reservation {
    fn drop(&mut self) {
        self.budget.used.fetch_sub(self.bytes, Ordering::AcqRel);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DType, GraphBuilder, Operand, Unary, WeightInfo};

    fn chain() -> Graph {
        let mut b = GraphBuilder::new();
        let w = b.weight(WeightInfo { name: "w".into(), dtype: DType::F32, shape: vec![8, 16] });
        let x = b.embed(w);
        let mut y = x;
        for _ in 0..5 {
            y = b.unary(Unary::Silu, y);
        }
        let z = b.add(y, Operand::Value(x)).unwrap();
        let s = b.select_rows(z).unwrap();
        let scores = b.mat_mul(w, s).unwrap();
        b.finish(scores).unwrap()
    }

    #[test]
    fn values_share_space_only_when_they_can() {
        let g = chain();
        let limits = Limits { context: 64, batch: 4, outputs: 1 };
        let layout = WorkingLayout::new(&g, &limits, 64);
        // x, plus the input and output of a step: three values of 128 bytes.
        assert_eq!(layout.bytes, 3 * 128);
        let size = |v: ValueId| {
            let i = g.values()[v.0];
            4 * i.width as u64 * if i.selected { 1 } else { 4 }
        };
        for (i, node) in g.nodes().iter().enumerate() {
            // Everything still needed at step i must not touch its output.
            let written = g.nodes()[..i].iter().map(|n| n.output);
            for v in written {
                let needed =
                    v == g.scores() || g.nodes()[i..].iter().any(|n| n.op.inputs().contains(&v));
                let (a, b) = (layout.offset(v), layout.offset(node.output));
                let apart = a + size(v) <= b || b + size(node.output) <= a;
                assert!(!needed || apart, "step {i} overwrites {v:?}");
            }
        }
    }

    #[test]
    fn a_budget_refuses_and_gives_back() {
        let budget = Budget::new(Some(100));
        let first = budget.reserve(70, 1000).unwrap();
        assert_eq!(budget.available(1000), 30);
        assert_eq!(budget.available(20), 20);
        assert!(matches!(
            budget.reserve(31, 1000),
            Err(Error::OutOfMemory { needed: 31, available: 30 })
        ));
        assert!(matches!(
            budget.reserve(25, 20),
            Err(Error::OutOfMemory { needed: 25, available: 20 })
        ));
        drop(first);
        assert_eq!(budget.used(), 0);
        assert!(budget.reserve(100, 1000).is_ok());
    }
}
