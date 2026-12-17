//! What a model calculates, independent of how a backend does it.
//!
//! A model family builds one [`Graph`] from its settings. Every value has one
//! row per token, and a node works on all tokens of a batch at once.

use crate::{DType, Error, Result};

/// A weight of the model.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct WeightId(pub usize);

/// A state that a session keeps between batches.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StateId(pub usize);

/// A temporary value.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ValueId(pub usize);

/// Description of a weight.
#[derive(Clone, Debug, PartialEq)]
pub struct WeightInfo {
    /// Its name in the model file.
    pub name: String,
    /// How it is stored.
    pub dtype: DType,
    /// Sizes, with the length of a row first.
    pub shape: Vec<u64>,
}

impl WeightInfo {
    /// The length of a row.
    pub fn row_len(&self) -> usize {
        self.shape.first().map_or(1, |&n| n as usize)
    }

    /// The number of rows.
    pub fn rows(&self) -> usize {
        self.shape.iter().skip(1).product::<u64>() as usize
    }

    /// Its stored size.
    pub fn bytes(&self) -> Result<u64> {
        self.dtype.tensor_bytes(&self.shape)
    }
}

/// How a state grows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StateKind {
    /// `width` 16-bit floats for each token, in token order.
    PerToken {
        /// Numbers per token.
        width: usize,
    },
    /// `len` 32-bit floats, whatever the number of tokens.
    Fixed {
        /// Numbers in total.
        len: usize,
    },
}

/// Description of a state. It starts as zeros.
#[derive(Clone, Debug, PartialEq)]
pub struct StateInfo {
    /// For display and errors.
    pub name: String,
    /// How it grows.
    pub kind: StateKind,
}

impl StateInfo {
    /// Bytes in use after `tokens` tokens. They come first in the state.
    pub fn bytes(&self, tokens: usize) -> u64 {
        match self.kind {
            StateKind::PerToken { width } => 2 * width as u64 * tokens as u64,
            StateKind::Fixed { len } => 4 * len as u64,
        }
    }
}

/// Description of a temporary value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ValueInfo {
    /// Numbers per row.
    pub width: usize,
    /// Whether it has rows only for the tokens whose scores are wanted.
    pub selected: bool,
}

/// The second input of an element-wise operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Operand {
    /// Another value of the same width.
    Value(ValueId),
    /// One F32 row, used for every token.
    Weight(WeightId),
}

/// Element-wise functions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Unary {
    /// `x * sigmoid(x)`
    Silu,
    /// `1 / (1 + exp(-x))`
    Sigmoid,
    /// `ln(1 + exp(x))`
    Softplus,
    /// `exp(x)`
    Exp,
}

/// Causal attention. See [`Op::Attention`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Attention {
    /// Queries, `heads * head_dim` wide.
    pub q: ValueId,
    /// Keys, `kv_heads * head_dim` wide.
    pub k: ValueId,
    /// Values, as wide as the keys.
    pub v: ValueId,
    /// Keys of all earlier tokens.
    pub k_cache: StateId,
    /// Values of all earlier tokens.
    pub v_cache: StateId,
    /// Number of query heads.
    pub heads: usize,
    /// Number of key and value heads. Each serves `heads / kv_heads`
    /// neighbouring query heads.
    pub kv_heads: usize,
    /// Numbers per head.
    pub head_dim: usize,
}

/// The gated linear attention update. See [`Op::GatedDelta`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GatedDelta {
    /// Queries, `key_heads * dim` wide.
    pub q: ValueId,
    /// Keys, `key_heads * dim` wide.
    pub k: ValueId,
    /// Values, `value_heads * dim` wide.
    pub v: ValueId,
    /// How much is written, one per value head.
    pub beta: ValueId,
    /// How much is kept, one per value head.
    pub decay: ValueId,
    /// `value_heads` matrices of `dim` rows and `dim` columns.
    pub state: StateId,
    /// Number of key heads. Value head `i` uses key head `i % key_heads`.
    pub key_heads: usize,
    /// Number of value heads.
    pub value_heads: usize,
    /// Numbers per head.
    pub dim: usize,
    /// Factor for the result.
    pub scale: f32,
}

/// An operation, defined by its result and not by how to compute it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Op {
    /// One row of the table per token.
    Embed {
        /// The table, with one row per known token.
        table: WeightId,
    },
    /// For each token, the dot product of `x` with every row of the weight.
    MatMul {
        /// The weight.
        weight: WeightId,
        /// The input.
        x: ValueId,
    },
    /// Splits each row into groups as long as the weight, and gives
    /// `x * weight / sqrt(mean(x²) + eps)` for each.
    RmsNorm {
        /// The input.
        x: ValueId,
        /// One F32 row.
        weight: WeightId,
        /// Keeps the division safe.
        eps: f32,
    },
    /// `a + b`
    Add {
        /// First input.
        a: ValueId,
        /// Second input.
        b: Operand,
    },
    /// `a * b`
    Mul {
        /// First input.
        a: ValueId,
        /// Second input.
        b: Operand,
    },
    /// A function of each element.
    Unary {
        /// The function.
        function: Unary,
        /// The input.
        x: ValueId,
    },
    /// `x / sqrt(sum(x²) + eps)` for each group of `group` numbers.
    L2Norm {
        /// The input.
        x: ValueId,
        /// Numbers per group.
        group: usize,
        /// Keeps the division safe.
        eps: f32,
    },
    /// Rotates the first `dims` numbers of each head by the token's position.
    /// Number `i` is paired with number `i + dims / 2`, and the pair turns by
    /// `position / base^(2i / dims)`.
    Rope {
        /// The input.
        x: ValueId,
        /// Numbers per head.
        head_dim: usize,
        /// How many of them are rotated.
        dims: usize,
        /// Base of the frequencies.
        base: f32,
    },
    /// Adds the keys and values to the cache. Then, for each token and query
    /// head, gives the average of all values up to that token, weighted by
    /// `softmax(q · k / sqrt(head_dim))`.
    Attention(Attention),
    /// For each channel, the dot product of the kernel with the last inputs,
    /// oldest first. The state holds the `kernel - 1` inputs before this batch.
    CausalConv {
        /// The input.
        x: ValueId,
        /// The kernels, one F32 row per channel.
        weight: WeightId,
        /// Earlier inputs, oldest first.
        state: StateId,
    },
    /// For each token in order and each value head, with `M` the head's state:
    ///
    /// ```text
    /// M    = M * decay
    /// M[j] = M[j] + (v[j] - M[j] · k) * beta * k     for every row j
    /// y[j] = M[j] · q * scale
    /// ```
    GatedDelta(GatedDelta),
    /// Splits each row into groups of `group` numbers and keeps `len` of each,
    /// starting at `offset`.
    Slice {
        /// The input.
        x: ValueId,
        /// Numbers per group.
        group: usize,
        /// First number to keep.
        offset: usize,
        /// Numbers to keep.
        len: usize,
    },
    /// Keeps only the rows of the tokens whose scores are wanted.
    SelectRows {
        /// The input.
        x: ValueId,
    },
}

/// The kind of an operation, to list what a backend supports.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[allow(missing_docs, reason = "each name is documented on `Op`")]
pub enum OpKind {
    Embed,
    MatMul,
    RmsNorm,
    Add,
    Mul,
    Unary,
    L2Norm,
    Rope,
    Attention,
    CausalConv,
    GatedDelta,
    Slice,
    SelectRows,
}

impl OpKind {
    /// Every operation.
    pub const ALL: [OpKind; 13] = [
        OpKind::Embed,
        OpKind::MatMul,
        OpKind::RmsNorm,
        OpKind::Add,
        OpKind::Mul,
        OpKind::Unary,
        OpKind::L2Norm,
        OpKind::Rope,
        OpKind::Attention,
        OpKind::CausalConv,
        OpKind::GatedDelta,
        OpKind::Slice,
        OpKind::SelectRows,
    ];
}

impl Op {
    /// The kind of this operation.
    pub fn kind(&self) -> OpKind {
        match self {
            Op::Embed { .. } => OpKind::Embed,
            Op::MatMul { .. } => OpKind::MatMul,
            Op::RmsNorm { .. } => OpKind::RmsNorm,
            Op::Add { .. } => OpKind::Add,
            Op::Mul { .. } => OpKind::Mul,
            Op::Unary { .. } => OpKind::Unary,
            Op::L2Norm { .. } => OpKind::L2Norm,
            Op::Rope { .. } => OpKind::Rope,
            Op::Attention(_) => OpKind::Attention,
            Op::CausalConv { .. } => OpKind::CausalConv,
            Op::GatedDelta(_) => OpKind::GatedDelta,
            Op::Slice { .. } => OpKind::Slice,
            Op::SelectRows { .. } => OpKind::SelectRows,
        }
    }

    /// The values it reads.
    pub fn inputs(&self) -> Vec<ValueId> {
        match *self {
            Op::Embed { .. } => vec![],
            Op::MatMul { x, .. }
            | Op::RmsNorm { x, .. }
            | Op::Unary { x, .. }
            | Op::L2Norm { x, .. }
            | Op::Rope { x, .. }
            | Op::CausalConv { x, .. }
            | Op::Slice { x, .. }
            | Op::SelectRows { x } => vec![x],
            Op::Add { a, b } | Op::Mul { a, b } => match b {
                Operand::Value(b) => vec![a, b],
                Operand::Weight(_) => vec![a],
            },
            Op::Attention(Attention { q, k, v, .. }) => vec![q, k, v],
            Op::GatedDelta(GatedDelta { q, k, v, beta, decay, .. }) => vec![q, k, v, beta, decay],
        }
    }
}

/// The turns of [`Op::Rope`] for one token: `dims / 2` cosines, then as many
/// sines. Calculated in double precision, because positions are large.
pub fn rope_turns(position: usize, dims: usize, base: f32) -> impl Iterator<Item = f32> {
    let angle =
        move |i: usize| position as f64 / f64::from(base).powf((2 * i) as f64 / dims as f64);
    let half = 0..dims / 2;
    half.clone().map(move |i| angle(i).cos() as f32).chain(half.map(move |i| angle(i).sin() as f32))
}

/// One step of the calculation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Node {
    /// What to do.
    pub op: Op,
    /// Where the result goes.
    pub output: ValueId,
}

/// A complete, checked calculation. Nodes are in the order they run.
#[derive(Clone, Debug)]
pub struct Graph {
    weights: Vec<WeightInfo>,
    states: Vec<StateInfo>,
    values: Vec<ValueInfo>,
    nodes: Vec<Node>,
    scores: ValueId,
    vocabulary: usize,
}

impl Graph {
    /// The weights, by [`WeightId`].
    pub fn weights(&self) -> &[WeightInfo] {
        &self.weights
    }

    /// The states, by [`StateId`].
    pub fn states(&self) -> &[StateInfo] {
        &self.states
    }

    /// The temporary values, by [`ValueId`].
    pub fn values(&self) -> &[ValueInfo] {
        &self.values
    }

    /// The steps, in order.
    pub fn nodes(&self) -> &[Node] {
        &self.nodes
    }

    /// The value that holds the scores.
    pub fn scores(&self) -> ValueId {
        self.scores
    }

    /// The number of scores per row.
    pub fn score_count(&self) -> usize {
        self.values[self.scores.0].width
    }

    /// Token ids below this number are valid.
    pub fn vocabulary(&self) -> usize {
        self.vocabulary
    }
}

/// Builds a [`Graph`] and checks every shape on the way.
#[derive(Debug, Default)]
pub struct GraphBuilder {
    weights: Vec<WeightInfo>,
    states: Vec<StateInfo>,
    values: Vec<ValueInfo>,
    nodes: Vec<Node>,
    vocabulary: usize,
}

fn shape_error(what: &str, detail: String) -> Error {
    Error::InvalidFile(format!("{what}: {detail}"))
}

fn require(ok: bool, what: &str, detail: impl FnOnce() -> String) -> Result<()> {
    if ok { Ok(()) } else { Err(shape_error(what, detail())) }
}

impl GraphBuilder {
    /// An empty graph.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a weight.
    pub fn weight(&mut self, info: WeightInfo) -> WeightId {
        self.weights.push(info);
        WeightId(self.weights.len() - 1)
    }

    /// Adds a state.
    pub fn state(&mut self, name: String, kind: StateKind) -> StateId {
        self.states.push(StateInfo { name, kind });
        StateId(self.states.len() - 1)
    }

    /// The width of a value.
    pub fn width(&self, value: ValueId) -> usize {
        self.values[value.0].width
    }

    fn push(&mut self, op: Op, width: usize, selected: bool) -> ValueId {
        let output = ValueId(self.values.len());
        self.values.push(ValueInfo { width, selected });
        self.nodes.push(Node { op, output });
        output
    }

    /// Adds an operation that works on each row alone.
    fn row_wise(&mut self, op: Op, x: ValueId, width: usize) -> ValueId {
        self.push(op, width, self.values[x.0].selected)
    }

    /// States are updated for every token, so their inputs cannot be a selection.
    fn all_rows(&self, values: &[ValueId], what: &str) -> Result<()> {
        require(values.iter().all(|v| !self.values[v.0].selected), what, || {
            "needs every row of the batch".into()
        })
    }

    fn f32_row(&self, weight: WeightId, what: &str) -> Result<usize> {
        let w = &self.weights[weight.0];
        require(w.dtype == DType::F32 && w.rows() == 1, what, || {
            format!("{} must be one row of F32", w.name)
        })?;
        Ok(w.row_len())
    }

    /// See [`Op::Embed`].
    pub fn embed(&mut self, table: WeightId) -> ValueId {
        let (width, rows) = (self.weights[table.0].row_len(), self.weights[table.0].rows());
        self.vocabulary = rows;
        self.push(Op::Embed { table }, width, false)
    }

    /// See [`Op::MatMul`].
    pub fn mat_mul(&mut self, weight: WeightId, x: ValueId) -> Result<ValueId> {
        let w = &self.weights[weight.0];
        let (row, rows) = (w.row_len(), w.rows());
        require(row == self.width(x), "matrix multiply", || {
            format!("{} has rows of {row}, but the input has {}", w.name, self.width(x))
        })?;
        Ok(self.row_wise(Op::MatMul { weight, x }, x, rows))
    }

    /// See [`Op::RmsNorm`].
    pub fn rms_norm(&mut self, x: ValueId, weight: WeightId, eps: f32) -> Result<ValueId> {
        let group = self.f32_row(weight, "normalization")?;
        let width = self.width(x);
        require(group > 0 && width.is_multiple_of(group), "normalization", || {
            format!("{width} is not a multiple of {group}")
        })?;
        Ok(self.row_wise(Op::RmsNorm { x, weight, eps }, x, width))
    }

    fn operand(&self, a: ValueId, b: Operand) -> Result<()> {
        let (width, selected) = (self.width(a), self.values[a.0].selected);
        let (other, other_selected) = match b {
            Operand::Value(b) => (self.width(b), self.values[b.0].selected),
            Operand::Weight(w) => (self.f32_row(w, "element-wise operation")?, selected),
        };
        require(width == other && selected == other_selected, "element-wise operation", || {
            format!("the inputs have {width} and {other} numbers, or different rows")
        })
    }

    /// See [`Op::Add`].
    pub fn add(&mut self, a: ValueId, b: Operand) -> Result<ValueId> {
        self.operand(a, b)?;
        Ok(self.row_wise(Op::Add { a, b }, a, self.width(a)))
    }

    /// See [`Op::Mul`].
    pub fn mul(&mut self, a: ValueId, b: Operand) -> Result<ValueId> {
        self.operand(a, b)?;
        Ok(self.row_wise(Op::Mul { a, b }, a, self.width(a)))
    }

    /// See [`Op::Unary`].
    pub fn unary(&mut self, function: Unary, x: ValueId) -> ValueId {
        self.row_wise(Op::Unary { function, x }, x, self.width(x))
    }

    /// See [`Op::L2Norm`].
    pub fn l2_norm(&mut self, x: ValueId, group: usize, eps: f32) -> Result<ValueId> {
        let width = self.width(x);
        require(group > 0 && width.is_multiple_of(group), "normalization", || {
            format!("{width} is not a multiple of {group}")
        })?;
        Ok(self.row_wise(Op::L2Norm { x, group, eps }, x, width))
    }

    /// See [`Op::Rope`].
    pub fn rope(&mut self, x: ValueId, head_dim: usize, dims: usize, base: f32) -> Result<ValueId> {
        self.all_rows(&[x], "rotary position")?;
        let width = self.width(x);
        require(
            head_dim > 0
                && width.is_multiple_of(head_dim)
                && dims > 0
                && dims.is_multiple_of(2)
                && dims <= head_dim
                && base > 0.0,
            "rotary position",
            || format!("cannot rotate {dims} of {head_dim} in a row of {width}"),
        )?;
        Ok(self.row_wise(Op::Rope { x, head_dim, dims, base }, x, width))
    }

    fn state_is(&self, state: StateId, kind: StateKind, what: &str) -> Result<()> {
        let s = &self.states[state.0];
        require(s.kind == kind, what, || format!("the state {} has the wrong size", s.name))
    }

    /// See [`Op::Attention`].
    pub fn attention(&mut self, a: Attention) -> Result<ValueId> {
        let what = "attention";
        self.all_rows(&[a.q, a.k, a.v], what)?;
        let (wide, narrow) = (a.heads * a.head_dim, a.kv_heads * a.head_dim);
        require(
            a.head_dim > 0
                && a.kv_heads > 0
                && a.heads.is_multiple_of(a.kv_heads)
                && self.width(a.q) == wide
                && self.width(a.k) == narrow
                && self.width(a.v) == narrow,
            what,
            || format!("{} and {} heads of {} do not fit", a.heads, a.kv_heads, a.head_dim),
        )?;
        self.state_is(a.k_cache, StateKind::PerToken { width: narrow }, what)?;
        self.state_is(a.v_cache, StateKind::PerToken { width: narrow }, what)?;
        Ok(self.push(Op::Attention(a), wide, false))
    }

    /// See [`Op::CausalConv`].
    pub fn causal_conv(&mut self, x: ValueId, weight: WeightId, state: StateId) -> Result<ValueId> {
        let what = "convolution";
        self.all_rows(&[x], what)?;
        let w = &self.weights[weight.0];
        let (kernel, channels) = (w.row_len(), w.rows());
        require(w.dtype == DType::F32 && kernel > 1 && channels == self.width(x), what, || {
            format!("{} does not fit {} channels", w.name, self.width(x))
        })?;
        self.state_is(state, StateKind::Fixed { len: (kernel - 1) * channels }, what)?;
        Ok(self.push(Op::CausalConv { x, weight, state }, channels, false))
    }

    /// See [`Op::GatedDelta`].
    pub fn gated_delta(&mut self, d: GatedDelta) -> Result<ValueId> {
        let what = "linear attention";
        self.all_rows(&[d.q, d.k, d.v, d.beta, d.decay], what)?;
        let (keys, values) = (d.key_heads * d.dim, d.value_heads * d.dim);
        require(
            keys > 0
                && d.value_heads.is_multiple_of(d.key_heads)
                && self.width(d.q) == keys
                && self.width(d.k) == keys
                && self.width(d.v) == values
                && self.width(d.beta) == d.value_heads
                && self.width(d.decay) == d.value_heads,
            what,
            || format!("{} and {} heads of {} do not fit", d.key_heads, d.value_heads, d.dim),
        )?;
        self.state_is(d.state, StateKind::Fixed { len: values * d.dim }, what)?;
        Ok(self.push(Op::GatedDelta(d), values, false))
    }

    /// See [`Op::Slice`].
    pub fn slice(
        &mut self,
        x: ValueId,
        group: usize,
        offset: usize,
        len: usize,
    ) -> Result<ValueId> {
        let width = self.width(x);
        require(
            group > 0 && len > 0 && width.is_multiple_of(group) && offset + len <= group,
            "slice",
            || format!("cannot take {len} from {offset} in groups of {group} of {width}"),
        )?;
        Ok(self.row_wise(Op::Slice { x, group, offset, len }, x, width / group * len))
    }

    /// See [`Op::SelectRows`].
    pub fn select_rows(&mut self, x: ValueId) -> Result<ValueId> {
        self.all_rows(&[x], "row selection")?;
        Ok(self.push(Op::SelectRows { x }, self.width(x), true))
    }

    /// Finishes the graph. `scores` must be a selection of rows.
    pub fn finish(self, scores: ValueId) -> Result<Graph> {
        require(self.values[scores.0].selected, "graph", || {
            "the scores must be calculated for selected rows".into()
        })?;
        require(self.vocabulary > 0, "graph", || "there is no embedding".into())?;
        Ok(Graph {
            weights: self.weights,
            states: self.states,
            values: self.values,
            nodes: self.nodes,
            scores,
            vocabulary: self.vocabulary,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn weight(b: &mut GraphBuilder, shape: &[u64]) -> WeightId {
        b.weight(WeightInfo { name: "w".into(), dtype: DType::F32, shape: shape.to_vec() })
    }

    #[test]
    fn shapes_are_checked() {
        let mut b = GraphBuilder::new();
        let table = weight(&mut b, &[8, 10]);
        let other = weight(&mut b, &[6, 4]);
        let norm = weight(&mut b, &[3]);
        let x = b.embed(table);
        assert_eq!(b.width(x), 8);
        assert!(b.mat_mul(other, x).is_err());
        assert!(b.rms_norm(x, norm, 1e-6).is_err());
        assert!(b.l2_norm(x, 3, 1e-6).is_err());
        assert!(b.slice(x, 4, 2, 3).is_err());
        assert!(b.rope(x, 4, 6, 1e4).is_err());
        let half = b.slice(x, 4, 2, 2).unwrap();
        assert_eq!(b.width(half), 4);
        assert!(b.add(x, Operand::Value(half)).is_err());
        let cache = b.state("c".into(), StateKind::PerToken { width: 4 });
        let a = Attention {
            q: x,
            k: half,
            v: half,
            k_cache: cache,
            v_cache: cache,
            heads: 2,
            kv_heads: 1,
            head_dim: 4,
        };
        assert!(b.attention(Attention { kv_heads: 2, ..a }).is_err());
        assert!(b.attention(a).is_ok());
    }

    #[test]
    fn scores_come_from_selected_rows() {
        let mut b = GraphBuilder::new();
        let table = weight(&mut b, &[8, 10]);
        let x = b.embed(table);
        let s = b.select_rows(x).unwrap();
        assert!(b.add(x, Operand::Value(s)).is_err());
        assert!(b.select_rows(s).is_err());
        let scores = b.mat_mul(table, s).unwrap();
        let g = b.finish(scores).unwrap();
        assert_eq!((g.vocabulary(), g.score_count(), g.nodes().len()), (10, 10, 3));

        let mut b = GraphBuilder::new();
        let table = weight(&mut b, &[8, 10]);
        let x = b.embed(table);
        assert!(b.finish(x).is_err());
    }
}
