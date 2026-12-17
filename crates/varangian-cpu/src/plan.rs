//! Memory of one session, and running a graph.

use std::ops::Range;
use std::sync::Arc;

use half::f16;
use rayon::ThreadPool;
use varangian_core::{
    Error, Graph, Limits, Node, Op, Operand, Plan, Reservation, Result, StateId, StateKind,
    StepInput, ValueId, WeightId, WorkingLayout,
};

use crate::ops::{attention, basic, linear_attention};
use crate::{CpuWeights, zeros};

/// Work is cut into a few pieces per thread, so that slow cores get fewer.
const PIECES_PER_THREAD: usize = 4;

/// Lengths of the temporary buffers.
pub struct Sizes {
    layout: WorkingLayout,
    /// The largest single result.
    result: usize,
    /// Numbers each piece of work may use for itself.
    per_piece: usize,
    pieces: usize,
}

impl Sizes {
    pub fn new(graph: &Graph, limits: &Limits, threads: usize) -> Self {
        let layout = WorkingLayout::new(graph, limits, 4);
        let result = graph
            .values()
            .iter()
            .map(|v| v.width * if v.selected { limits.outputs } else { limits.batch })
            .max()
            .unwrap_or(0);
        let row = graph.weights().iter().map(|w| w.row_len()).max().unwrap_or(0);
        let attention = graph.nodes().iter().filter_map(|n| match n.op {
            Op::Attention(a) => Some(limits.context + a.head_dim),
            _ => None,
        });
        let per_piece = attention.max().unwrap_or(0).max(row);
        Self { layout, result, per_piece, pieces: threads * PIECES_PER_THREAD }
    }

    /// Two buffers for results, because some operations work in a different
    /// order than they store, and one copy of the scores.
    pub fn bytes(&self) -> u64 {
        self.layout.bytes + 4 * (3 * self.result + self.pieces * self.per_piece) as u64
    }
}

pub enum State {
    PerToken(Vec<f16>),
    Fixed(Vec<f32>),
}

impl State {
    fn bytes_mut(&mut self) -> &mut [u8] {
        match self {
            State::PerToken(s) => bytemuck::cast_slice_mut(s),
            State::Fixed(s) => bytemuck::cast_slice_mut(s),
        }
    }
}

/// Room for one operation to work in.
pub struct Scratch {
    /// As long as the result.
    pub other: Vec<f32>,
    pub pieces: Vec<f32>,
    pub per_piece: usize,
}

pub struct CpuPlan {
    pool: Arc<ThreadPool>,
    graph: Arc<Graph>,
    weights: Arc<CpuWeights>,
    limits: Limits,
    layout: WorkingLayout,
    states: Vec<State>,
    working: Vec<f32>,
    /// Results are calculated here and then copied to their place, so that no
    /// operation writes to the buffer it reads from.
    result: Vec<f32>,
    scratch: Scratch,
    scores: Vec<f32>,
    _reservation: Reservation,
}

impl CpuPlan {
    pub fn new(
        pool: Arc<ThreadPool>,
        graph: Arc<Graph>,
        weights: Arc<CpuWeights>,
        limits: Limits,
        reservation: Reservation,
    ) -> Result<Self> {
        let sizes = Sizes::new(&graph, &limits, pool.current_num_threads());
        let states = graph
            .states()
            .iter()
            .map(|s| {
                Ok(match s.kind {
                    StateKind::PerToken { width } => {
                        State::PerToken(zeros(width * limits.context)?)
                    }
                    StateKind::Fixed { len } => State::Fixed(zeros(len)?),
                })
            })
            .collect::<Result<_>>()?;
        let mut scores = zeros(graph.score_count() * limits.outputs)?;
        scores.clear();
        Ok(Self {
            pool,
            graph,
            weights,
            limits,
            states,
            working: zeros(sizes.layout.bytes as usize / 4)?,
            result: zeros(sizes.result)?,
            scratch: Scratch {
                other: zeros(sizes.result)?,
                pieces: zeros(sizes.pieces * sizes.per_piece)?,
                per_piece: sizes.per_piece,
            },
            layout: sizes.layout,
            scores,
            _reservation: reservation,
        })
    }

    fn rows(&self, value: ValueId, input: &StepInput) -> usize {
        if self.graph.values()[value.0].selected { input.outputs } else { input.tokens.len() }
    }

    fn place(&self, value: ValueId, input: &StepInput) -> Range<usize> {
        let start = self.layout.offset(value) as usize / 4;
        start..start + self.graph.values()[value.0].width * self.rows(value, input)
    }

    fn run_node(&mut self, node: &Node, input: &StepInput) -> Result<()> {
        let place = self.place(node.output, input);
        let width = self.graph.values()[node.output.0].width;
        let out = &mut self.result[..place.len()];
        let value = |v: ValueId| {
            let start = self.layout.offset(v) as usize / 4;
            let info = self.graph.values()[v.0];
            let rows = if info.selected { input.outputs } else { input.tokens.len() };
            &self.working[start..start + info.width * rows]
        };
        let info = |w: WeightId| &self.graph.weights()[w.0];
        let stored = |w: WeightId| &self.weights.data[w.0][..];
        let plain = |w: WeightId| basic::plain(stored(w));
        match node.op {
            Op::Embed { table } => {
                let dtype = info(table).dtype;
                basic::embed(dtype, stored(table), input.tokens, width, out)?;
            }
            Op::MatMul { weight, x } => {
                let w = info(weight);
                basic::mat_mul(
                    w.dtype,
                    stored(weight),
                    w.row_len(),
                    value(x),
                    out,
                    &mut self.scratch,
                )?;
            }
            Op::RmsNorm { x, weight, eps } => basic::rms_norm(value(x), &plain(weight), eps, out),
            Op::Add { a, b } => match b {
                Operand::Value(b) => basic::zip(value(a), value(b), out, |a, b| a + b),
                Operand::Weight(b) => basic::zip(value(a), &plain(b), out, |a, b| a + b),
            },
            Op::Mul { a, b } => match b {
                Operand::Value(b) => basic::zip(value(a), value(b), out, |a, b| a * b),
                Operand::Weight(b) => basic::zip(value(a), &plain(b), out, |a, b| a * b),
            },
            Op::Unary { function, x } => basic::unary(function, value(x), out),
            Op::L2Norm { x, group, eps } => basic::l2_norm(value(x), group, eps, out),
            Op::Rope { x, head_dim, dims, base } => {
                attention::rope(value(x), width, head_dim, dims, base, input.position, out);
            }
            Op::Attention(a) => {
                let (q, k, v) = (value(a.q), value(a.k), value(a.v));
                let Ok([State::PerToken(keys), State::PerToken(values)]) =
                    self.states.get_disjoint_mut([a.k_cache.0, a.v_cache.0])
                else {
                    return Err(Error::Backend("attention needs two caches".into()));
                };
                let narrow = a.kv_heads * a.head_dim;
                attention::store(k, narrow, input.position, keys);
                attention::store(v, narrow, input.position, values);
                attention::attention(&a, q, input.position, keys, values, out, &mut self.scratch);
            }
            Op::CausalConv { x, weight, state } => {
                let State::Fixed(state) = &mut self.states[state.0] else {
                    return Err(Error::Backend("the convolution needs a fixed state".into()));
                };
                linear_attention::causal_conv(value(x), &plain(weight), width, state, out);
            }
            Op::GatedDelta(d) => {
                let State::Fixed(state) = &mut self.states[d.state.0] else {
                    return Err(Error::Backend("linear attention needs a fixed state".into()));
                };
                let inputs = [d.q, d.k, d.v, d.beta, d.decay].map(value);
                linear_attention::gated_delta(&d, inputs, state, out, &mut self.scratch);
            }
            Op::Slice { x, group, offset, len } => {
                basic::slice(value(x), group, offset, len, out);
            }
            Op::SelectRows { x } => {
                let x = value(x);
                out.copy_from_slice(&x[x.len() - out.len()..]);
            }
        }
        self.working[place.clone()].copy_from_slice(&self.result[..place.len()]);
        Ok(())
    }
}

impl Plan for CpuPlan {
    fn run(&mut self, input: &StepInput) -> Result<()> {
        input.check(&self.graph, &self.limits)?;
        let graph = Arc::clone(&self.graph);
        let pool = Arc::clone(&self.pool);
        pool.install(|| {
            for node in graph.nodes() {
                if self.rows(node.output, input) > 0 {
                    self.run_node(node, input)?;
                }
            }
            Ok::<_, Error>(())
        })?;
        self.scores.clear();
        let place = self.place(graph.scores(), input);
        self.scores.extend_from_slice(&self.working[place]);
        Ok(())
    }

    fn scores(&self) -> &[f32] {
        &self.scores
    }

    fn read_state(&mut self, state: StateId, out: &mut [u8]) -> Result<()> {
        out.copy_from_slice(state_part(&mut self.states, state, out.len())?);
        Ok(())
    }

    fn write_state(&mut self, state: StateId, data: &[u8]) -> Result<()> {
        state_part(&mut self.states, state, data.len())?.copy_from_slice(data);
        Ok(())
    }
}

fn state_part(states: &mut [State], state: StateId, len: usize) -> Result<&mut [u8]> {
    states
        .get_mut(state.0)
        .and_then(|s| s.bytes_mut().get_mut(..len))
        .ok_or_else(|| Error::Backend("a copy outside a state".into()))
}
