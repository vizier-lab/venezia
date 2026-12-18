//! One set of tests for every backend.

use std::sync::Arc;

use serde::Deserialize;
use venezia_core::{
    Attention, Backend, DType, GatedDelta, Graph, GraphBuilder, Limits, Operand, Plan, StateKind,
    StepInput, Unary, ValueId, WeightId, WeightInfo, quant,
};

use crate::error;
use crate::random::Random;

#[derive(Deserialize)]
struct Case {
    op: String,
    inputs: Vec<Input>,
    weights: Vec<Weight>,
    output: Vec<f32>,
    #[serde(default)]
    eps: f32,
    #[serde(default)]
    group: usize,
    #[serde(default)]
    offset: usize,
    #[serde(default)]
    len: usize,
    #[serde(default)]
    heads: usize,
    #[serde(default)]
    kv_heads: usize,
    #[serde(default)]
    head_dim: usize,
    #[serde(default)]
    dims: usize,
    #[serde(default)]
    base: f32,
    #[serde(default)]
    key_heads: usize,
    #[serde(default)]
    value_heads: usize,
    #[serde(default)]
    dim: usize,
    rows: Option<usize>,
}

#[derive(Deserialize)]
struct Input {
    width: usize,
    data: Vec<f32>,
}

#[derive(Deserialize)]
struct Weight {
    shape: Vec<u64>,
    data: Vec<f32>,
}

/// A graph and the stored bytes of its weights.
pub struct Loaded {
    pub graph: Graph,
    pub weights: Vec<Vec<u8>>,
}

fn bytes(data: &[f32]) -> Vec<u8> {
    data.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Builds a graph together with its weights.
#[derive(Default)]
struct Builder {
    b: GraphBuilder,
    weights: Vec<Vec<u8>>,
}

impl Builder {
    fn weight(&mut self, dtype: DType, shape: &[u64], data: Vec<u8>) -> WeightId {
        let name = format!("weight {}", self.weights.len());
        self.weights.push(data);
        self.b.weight(WeightInfo { name, dtype, shape: shape.to_vec() })
    }

    /// An input of the operation under test. A graph only takes tokens, so
    /// token `t` looks up row `t`.
    fn input(&mut self, width: usize, data: &[f32]) -> ValueId {
        let shape = [width as u64, (data.len() / width) as u64];
        let table = self.weight(DType::F32, &shape, bytes(data));
        self.b.embed(table)
    }

    fn finish(mut self, y: ValueId, selected: bool) -> Loaded {
        let y = if selected { y } else { self.b.select_rows(y).unwrap() };
        Loaded { graph: self.b.finish(y).unwrap(), weights: self.weights }
    }
}

impl Case {
    fn build(&self) -> Loaded {
        let mut g = Builder::default();
        let x: Vec<ValueId> = self.inputs.iter().map(|i| g.input(i.width, &i.data)).collect();
        let w: Vec<WeightId> =
            self.weights.iter().map(|w| g.weight(DType::F32, &w.shape, bytes(&w.data))).collect();
        let b = &mut g.b;
        let second = || x.get(1).map_or_else(|| Operand::Weight(w[0]), |&v| Operand::Value(v));
        let y = match self.op.as_str() {
            "mat_mul" => b.mat_mul(w[0], x[0]),
            "rms_norm" => b.rms_norm(x[0], w[0], self.eps),
            "add" => b.add(x[0], second()),
            "mul" => b.mul(x[0], second()),
            "silu" => Ok(b.unary(Unary::Silu, x[0])),
            "sigmoid" => Ok(b.unary(Unary::Sigmoid, x[0])),
            "softplus" => Ok(b.unary(Unary::Softplus, x[0])),
            "exp" => Ok(b.unary(Unary::Exp, x[0])),
            "l2_norm" => b.l2_norm(x[0], self.group, self.eps),
            "rope" => b.rope(x[0], self.head_dim, self.dims, self.base),
            "slice" => b.slice(x[0], self.group, self.offset, self.len),
            "select_rows" => b.select_rows(x[0]),
            "attention" => {
                let kind = StateKind::PerToken { width: self.kv_heads * self.head_dim };
                let (k_cache, v_cache) = (b.state("k".into(), kind), b.state("v".into(), kind));
                b.attention(Attention {
                    q: x[0],
                    k: x[1],
                    v: x[2],
                    k_cache,
                    v_cache,
                    heads: self.heads,
                    kv_heads: self.kv_heads,
                    head_dim: self.head_dim,
                })
            }
            "causal_conv" => {
                let [size, channels] = self.weights[0].shape[..] else { panic!("bad kernel") };
                let len = (size as usize - 1) * channels as usize;
                let state = b.state("inputs".into(), StateKind::Fixed { len });
                b.causal_conv(x[0], w[0], state)
            }
            "gated_delta" => {
                let len = self.value_heads * self.dim * self.dim;
                let state = b.state("m".into(), StateKind::Fixed { len });
                b.gated_delta(GatedDelta {
                    q: x[0],
                    k: x[1],
                    v: x[2],
                    beta: x[3],
                    decay: x[4],
                    state,
                    key_heads: self.key_heads,
                    value_heads: self.value_heads,
                    dim: self.dim,
                    scale: 1.0 / (self.dim as f32).sqrt(),
                })
            }
            op => panic!("unknown operation {op}"),
        };
        let selected = self.op == "select_rows";
        g.finish(y.unwrap(), selected)
    }
}

/// A small graph for tests that only need any graph.
pub fn sample() -> Loaded {
    let cases: Vec<Case> =
        serde_json::from_str(include_str!("../expected/operations.json")).unwrap();
    cases[0].build()
}

/// Loads the weights and prepares the graph.
pub fn prepare(backend: &dyn Backend, loaded: Loaded, limits: Limits) -> Box<dyn Plan> {
    let Loaded { graph, weights } = loaded;
    let mut store = backend.allocate_weights(&graph).unwrap();
    for (i, data) in weights.iter().enumerate() {
        // In two pieces, because files are copied in pieces too.
        let (a, b) = data.split_at(data.len() / 8 * 4);
        store.write(WeightId(i), 0, a).unwrap();
        store.write(WeightId(i), a.len() as u64, b).unwrap();
    }
    store.finish().unwrap();
    backend.prepare(Arc::new(graph), Arc::from(store), limits).unwrap()
}

/// Runs all tokens in batches of the given sizes, and returns the scores of
/// every row.
fn run(plan: &mut dyn Plan, tokens: &[u32], batches: &[usize]) -> Vec<f32> {
    let mut position = 0;
    let mut out = Vec::new();
    for &n in batches {
        let part = &tokens[position..position + n];
        plan.run(&StepInput { tokens: part, position, outputs: n }).unwrap();
        out.extend_from_slice(plan.scores());
        position += n;
    }
    assert_eq!(position, tokens.len());
    out
}

/// Compares every operation with the answers worked out by
/// `testkit/reference/operations.py`.
pub fn known_answers(backend: &dyn Backend, limit: f64) {
    let cases: Vec<Case> =
        serde_json::from_str(include_str!("../expected/operations.json")).unwrap();
    let mut seen = Vec::new();
    for (i, case) in cases.iter().enumerate() {
        let count = case.inputs[0].data.len() / case.inputs[0].width;
        let tokens: Vec<u32> = (0..count as u32).collect();
        let limits = Limits { context: count, batch: count, outputs: count };
        if let Some(rows) = case.rows {
            let mut plan = prepare(backend, case.build(), limits);
            plan.run(&StepInput { tokens: &tokens, position: 0, outputs: rows }).unwrap();
            assert_eq!(plan.scores(), case.output, "{}", case.op);
        } else {
            // All at once, one by one, and continued from different places.
            for batches in [vec![count], vec![1; count], vec![2, count - 2], vec![count - 1, 1]] {
                let loaded = case.build();
                seen.push(loaded.graph.nodes()[case.inputs.len()].op.kind());
                let width = loaded.graph.score_count();
                let mut plan = prepare(backend, loaded, limits);
                let e = error(&run(&mut *plan, &tokens, &batches), &case.output, width);
                assert!(e <= limit, "case {i}, {}, batches {batches:?}: error {e:.2e}", case.op);
            }
        }
    }
    for kind in venezia_core::OpKind::ALL {
        use venezia_core::OpKind::{Embed, SelectRows};
        assert!(
            matches!(kind, Embed | SelectRows) || seen.contains(&kind),
            "{kind:?} is not tested"
        );
    }
}

/// Multiplies with weights of every type, and looks up rows of every type. The
/// answers come from unpacked weights in double precision.
pub fn weight_types(backend: &dyn Backend, limit: f64) {
    // More rows and tokens than backends handle at once, and no multiples of
    // their tiles.
    let (row, rows, count) = (512, 2100, 150);
    let mut r = Random::new(1);
    for dtype in DType::ALL {
        let x = r.floats(row * count, -1.0, 1.0);
        let stored = r.stored(dtype, row * rows, 0.1);
        let mut plain = vec![0.0; row * rows];
        quant::unpack(dtype, &stored, &mut plain).unwrap();
        let expected: Vec<f32> = x
            .chunks_exact(row)
            .flat_map(|x| plain.chunks_exact(row).map(move |w| (x, w)))
            .map(|(x, w)| x.iter().zip(w).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum::<f64>())
            .map(|v| v as f32)
            .collect();
        let shape = [row as u64, rows as u64];
        let tokens: Vec<u32> = (0..count as u32).collect();
        let limits = Limits { context: count, batch: count, outputs: count };
        for batches in [vec![count], vec![7, 133, 3, 1, 6], vec![30; 5]] {
            let mut g = Builder::default();
            let input = g.input(row, &x);
            let w = g.weight(dtype, &shape, stored.clone());
            let y = g.b.mat_mul(w, input).unwrap();
            let mut plan = prepare(backend, g.finish(y, false), limits);
            let e = error(&run(&mut *plan, &tokens, &batches), &expected, rows);
            assert!(e <= limit, "{dtype}, batches {batches:?}: error {e:.2e}");
        }

        let mut g = Builder::default();
        let table = g.weight(dtype, &shape, stored);
        let y = g.b.embed(table);
        let mut plan = prepare(backend, g.finish(y, false), limits);
        let picked = [0u32, 2099, 3, 3, 41];
        let ours = run(&mut *plan, &picked, &[5]);
        let expected: Vec<f32> =
            picked.iter().flat_map(|&t| plain[t as usize * row..][..row].to_vec()).collect();
        assert!(error(&ours, &expected, row) <= limit, "looking up {dtype}");
    }
}

/// Compares two backends on larger random inputs, with a full batch, a partial
/// one and single tokens, at the sizes of real models.
pub fn same_as(backend: &dyn Backend, reference: &dyn Backend, limit: f64) {
    let count = 600;
    let limits = Limits { context: count, batch: 512, outputs: 512 };
    // Some are no multiple of the tiles that backends may work in. A single
    // token first has a history shorter than backends may cut it into.
    let batches = [1, 512, 53, 1, 23, 10];
    let tokens: Vec<u32> = (0..count as u32).collect();
    type Make = fn(&mut Builder, &mut Random, usize) -> ValueId;
    let cases: [(&str, Make); 3] = [
        ("attention", |g, r, count| {
            let (heads, kv_heads, head_dim) = (8, 2, 256);
            let q = g.input(heads * head_dim, &r.floats(count * heads * head_dim, -0.5, 0.5));
            let q = g.b.rope(q, head_dim, 64, 1e7).unwrap();
            let k = g.input(kv_heads * head_dim, &r.floats(count * kv_heads * head_dim, -0.5, 0.5));
            let k = g.b.rope(k, head_dim, 64, 1e7).unwrap();
            let v = g.input(kv_heads * head_dim, &r.floats(count * kv_heads * head_dim, -1.0, 1.0));
            let kind = StateKind::PerToken { width: kv_heads * head_dim };
            let (k_cache, v_cache) = (g.b.state("k".into(), kind), g.b.state("v".into(), kind));
            g.b.attention(Attention { q, k, v, k_cache, v_cache, heads, kv_heads, head_dim })
                .unwrap()
        }),
        ("linear attention", |g, r, count| {
            let (key_heads, value_heads, dim) = (4, 8, 128);
            let q = g.input(key_heads * dim, &r.floats(count * key_heads * dim, -1.0, 1.0));
            let q = g.b.l2_norm(q, dim, 1e-6).unwrap();
            let k = g.input(key_heads * dim, &r.floats(count * key_heads * dim, -1.0, 1.0));
            let k = g.b.l2_norm(k, dim, 1e-6).unwrap();
            let v = g.input(value_heads * dim, &r.floats(count * value_heads * dim, -1.0, 1.0));
            let beta = g.input(value_heads, &r.floats(count * value_heads, 0.0, 1.0));
            let decay = g.input(value_heads, &r.floats(count * value_heads, 0.9, 1.0));
            let state = g.b.state("m".into(), StateKind::Fixed { len: value_heads * dim * dim });
            let scale = 1.0 / (dim as f32).sqrt();
            let delta =
                GatedDelta { q, k, v, beta, decay, state, key_heads, value_heads, dim, scale };
            g.b.gated_delta(delta).unwrap()
        }),
        ("convolution", |g, r, count| {
            let channels = 768;
            let x = g.input(channels, &r.floats(count * channels, -1.0, 1.0));
            let kernel = r.stored(DType::F32, 4 * channels, 1.0);
            let w = g.weight(DType::F32, &[4, channels as u64], kernel);
            let state = g.b.state("x".into(), StateKind::Fixed { len: 3 * channels });
            let y = g.b.causal_conv(x, w, state).unwrap();
            g.b.unary(Unary::Silu, y)
        }),
    ];
    for (name, make) in cases {
        let [ours, expected] = [backend, reference].map(|b| {
            let mut g = Builder::default();
            let y = make(&mut g, &mut Random::new(2), count);
            let loaded = g.finish(y, false);
            let width = loaded.graph.score_count();
            let mut plan = prepare(b, loaded, limits);
            (run(&mut *plan, &tokens, &batches), width)
        });
        let e = error(&ours.0, &expected.0, expected.1);
        assert!(e <= limit, "{name}: error {e:.2e}");
    }
}

/// States can be copied out and back, and runs outside the limits are refused.
pub fn states_and_limits(backend: &dyn Backend) {
    let cases: Vec<Case> =
        serde_json::from_str(include_str!("../expected/operations.json")).unwrap();
    let limits = Limits { context: 6, batch: 4, outputs: 4 };
    for case in cases
        .iter()
        .filter(|c| matches!(c.op.as_str(), "attention" | "causal_conv" | "gated_delta"))
    {
        let mut plan = prepare(backend, case.build(), limits);
        let states = case.build().graph.states().to_vec();
        plan.run(&StepInput { tokens: &[0, 1, 2], position: 0, outputs: 0 }).unwrap();
        assert!(plan.scores().is_empty());
        let saved: Vec<Vec<u8>> = states
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let mut data = vec![0; s.bytes(3) as usize];
                plan.read_state(venezia_core::StateId(i), &mut data).unwrap();
                data
            })
            .collect();
        let next = StepInput { tokens: &[3, 4], position: 3, outputs: 2 };
        plan.run(&next).unwrap();
        let first = plan.scores().to_vec();

        let mut other = prepare(backend, case.build(), limits);
        for (i, data) in saved.iter().enumerate() {
            other.write_state(venezia_core::StateId(i), data).unwrap();
        }
        other.run(&next).unwrap();
        assert_eq!(first, other.scores(), "{}", case.op);

        let mut refused = |tokens: &[u32], position, outputs| {
            assert!(other.run(&StepInput { tokens, position, outputs }).is_err());
        };
        refused(&[], 0, 0);
        refused(&[0; 5], 0, 0);
        refused(&[0, 1], 5, 0);
        refused(&[0], 0, 2);
        refused(&[7], 0, 0);
    }
}
