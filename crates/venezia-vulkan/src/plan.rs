//! Turning a graph into GPU work, and running it.

use std::ops::Range;
use std::sync::Arc;

use ash::vk;
use venezia_core::{
    Error, Graph, Limits, Node, Op, Operand, Plan, Reservation, Result, StateId, StepInput, Unary,
    ValueId, WeightId, WorkingLayout, align_up, rope_turns,
};

use crate::commands::Commands;
use crate::device::{Gpu, MatrixSize};
use crate::memory::{ALIGN, Blocks, Buffer, Copier, Place, Region, Tensors};
use crate::pipeline::{Key, Push, suffix};
use crate::profile::{Clock, Profile};
use crate::{MatrixPath, VulkanWeights};

/// From this many tokens on, a matrix shader is faster than the vector shader.
/// It always takes the time of a whole tile.
const MATRIX_TOKENS: usize = 24;
/// Columns that the matrix shaders take at a time.
const MATRIX_COLUMNS: usize = 64;
/// Tokens and keys per group in `attention_coop.comp`.
const KEY_TILE: usize = 64;
/// As `GROUPS_X` in `common.glsl`.
const GROUPS_X: u32 = 32_768;
/// Groups that attention of a few tokens is spread over, by cutting a long
/// history into pieces. Enough to fill a large GPU several times.
const ATTENTION_GROUPS: usize = 512;
/// Keys that `attention_each.comp` reads at a time.
const KEY_CHUNK: usize = 256;
/// How many different batch sizes stay recorded, besides a single token.
const RECORDINGS: usize = 3;

/// Where the parts of a run's input start. The CPU writes it to system memory,
/// and every run begins by copying it to the GPU.
#[derive(Clone)]
struct StepLayout {
    tokens: u64,
    /// Pairs, base and start of each kind of rotary position.
    turns: Vec<(usize, f32, u64)>,
    bytes: u64,
}

impl StepLayout {
    fn new(graph: &Graph, limits: &Limits) -> Self {
        let tokens = ALIGN;
        let mut bytes = align_up(tokens + 4 * limits.batch as u64, ALIGN);
        let mut turns: Vec<(usize, f32, u64)> = Vec::new();
        for node in graph.nodes() {
            if let Op::Rope { dims, base, .. } = node.op
                && !turns.iter().any(|&(d, b, _)| (d, b) == (dims, base))
            {
                turns.push((dims, base, bytes));
                bytes = align_up(bytes + (4 * dims * limits.batch) as u64, ALIGN);
            }
        }
        Self { tokens, turns, bytes }
    }
}

/// Everything a session needs in GPU memory.
pub struct Sizes {
    pub states: Blocks,
    values: WorkingLayout,
    step: StepLayout,
    /// The pieces of attention, before they are added up.
    pieces: u64,
}

impl Sizes {
    pub fn new(graph: &Graph, limits: &Limits, max_allocation: u64) -> Result<Self> {
        Ok(Self {
            states: Blocks::new(
                // The matrix shader reads whole tiles of keys.
                graph.states().iter().map(|s| s.bytes(limits.context.next_multiple_of(KEY_TILE))),
                max_allocation,
            )?,
            values: WorkingLayout::new(graph, limits, ALIGN),
            step: StepLayout::new(graph, limits),
            pieces: pieces_bytes(graph),
        })
    }

    pub fn working_bytes(&self) -> u64 {
        self.values.bytes + self.step.bytes + self.pieces
    }
}

/// Room for the pieces of the widest attention: a result, a highest score and a
/// sum for each group.
fn pieces_bytes(graph: &Graph) -> u64 {
    let widest = graph
        .nodes()
        .iter()
        .filter_map(|n| match &n.op {
            Op::Attention(a) => Some(a.head_dim),
            _ => None,
        })
        .max();
    widest.map_or(0, |dim| align_up((4 * ATTENTION_GROUPS * (dim + 2)) as u64, ALIGN))
}

/// How many pieces the history of `heads` heads is cut into, given the longest
/// history. One piece needs no merge.
fn attention_pieces(heads: usize, context: usize) -> usize {
    (ATTENTION_GROUPS / heads.max(1)).clamp(1, context.div_ceil(KEY_CHUNK).max(1))
}

/// A list with one piece of memory.
fn only(range: Range<u64>) -> Vec<Range<u64>> {
    std::iter::once(range).collect()
}

/// One shader call, with the memory it touches.
struct Dispatch {
    key: Key,
    push: Push,
    groups: [u32; 2],
    reads: Vec<Range<u64>>,
    writes: Vec<Range<u64>>,
}

/// Commands for one batch size.
struct Recording {
    tokens: usize,
    outputs: usize,
    commands: Commands,
    clock: Option<Clock>,
}

pub struct VulkanPlan {
    // Dropped first. Each waits for its own work.
    recordings: Vec<Recording>,
    copier: Copier,
    gpu: Arc<Gpu>,
    graph: Arc<Graph>,
    weights: Arc<VulkanWeights>,
    limits: Limits,
    states: Tensors,
    layout: WorkingLayout,
    values: Buffer,
    step_layout: StepLayout,
    step: Buffer,
    step_host: Buffer,
    pieces: Buffer,
    scores_host: Buffer,
    score_count: usize,
    matrix: MatrixPath,
    /// Multiplies many tokens in 16 bits.
    half: bool,
    profile: Option<Arc<Profile>>,
    _reservation: Reservation,
}

impl VulkanPlan {
    #[allow(clippy::too_many_arguments, reason = "called in one place")]
    pub fn new(
        gpu: Arc<Gpu>,
        graph: Arc<Graph>,
        weights: Arc<VulkanWeights>,
        limits: Limits,
        sizes: Sizes,
        matrix: MatrixPath,
        half: bool,
        profile: Option<Arc<Profile>>,
        reservation: Reservation,
    ) -> Result<Self> {
        let Sizes { states, values: layout, step: step_layout, pieces } = sizes;
        let scores = 4 * graph.score_count() as u64 * limits.outputs as u64;
        let mut copier = Copier::new(&gpu)?;
        let states = Tensors::new(&gpu, states)?;
        copier.clear(&states.buffers)?;
        Ok(Self {
            recordings: Vec::new(),
            copier,
            states,
            values: Buffer::new(&gpu, layout.bytes, Place::Gpu)?,
            layout,
            step: Buffer::new(&gpu, step_layout.bytes, Place::Gpu)?,
            step_host: Buffer::new(&gpu, step_layout.bytes, Place::Host)?,
            step_layout,
            // Never empty, so that it has an address.
            pieces: Buffer::new(&gpu, pieces.max(ALIGN), Place::Gpu)?,
            scores_host: Buffer::new(&gpu, scores, Place::Host)?,
            score_count: 0,
            gpu,
            graph,
            weights,
            limits,
            matrix,
            half,
            profile,
            _reservation: reservation,
        })
    }

    fn write_step(&mut self, input: &StepInput) {
        let Self { step_host, step_layout, .. } = self;
        let bytes = step_host.bytes_mut();
        bytes[..4].copy_from_slice(&(input.position as u32).to_le_bytes());
        let tokens: &[u8] = bytemuck::cast_slice(input.tokens);
        bytes[step_layout.tokens as usize..][..tokens.len()].copy_from_slice(tokens);
        for &(dims, base, start) in &step_layout.turns {
            let numbers =
                (0..input.tokens.len()).flat_map(|t| rope_turns(input.position + t, dims, base));
            let out = bytes[start as usize..].as_chunks_mut::<4>().0;
            for (out, v) in out.iter_mut().zip(numbers) {
                *out = v.to_le_bytes();
            }
        }
    }

    fn record(&self, tokens: usize, outputs: usize) -> Result<Recording> {
        let graph = &self.graph;
        let run = Run { plan: self, tokens, outputs };
        let nodes: Vec<&Node> = graph.nodes().iter().filter(|n| run.rows(n.output) > 0).collect();
        let mut work = Vec::with_capacity(nodes.len());
        for node in &nodes {
            let dispatches = run.dispatches(node)?;
            let pipelines =
                dispatches.iter().map(|d| self.gpu.pipeline(&d.key)).collect::<Result<Vec<_>>>()?;
            work.push((dispatches, pipelines));
        }
        let mut clock = match &self.profile {
            Some(profile) => Some(Clock::new(&self.gpu, profile, nodes.len())?),
            None => None,
        };
        let scores = run.range(graph.scores());
        let step = vk::BufferCopy::default().size(self.step_layout.bytes);
        let mut commands = Commands::new(&self.gpu)?;
        commands.record(|device, commands| {
            let mut hazards = Hazards::default();
            // SAFETY: recording has begun, the buffers live as long as this
            // plan, and both step buffers have the same size.
            unsafe {
                device.cmd_copy_buffer(commands, self.step_host.buffer, self.step.buffer, &[step]);
                barrier(device, commands);
            }
            if let Some(clock) = &clock {
                clock.start(commands);
            }
            for (dispatches, pipelines) in &work {
                for (d, p) in dispatches.iter().zip(pipelines) {
                    let conflict = hazards.add(d);
                    // SAFETY: recording has begun and the pipeline lives as
                    // long as the GPU. The addresses and sizes in the push
                    // constants come from the layouts that the buffers were
                    // made with, and the graph's shapes were checked.
                    unsafe {
                        if conflict {
                            barrier(device, commands);
                        }
                        let compute = vk::PipelineBindPoint::COMPUTE;
                        device.cmd_bind_pipeline(commands, compute, p.pipeline);
                        let stage = vk::ShaderStageFlags::COMPUTE;
                        device.cmd_push_constants(commands, p.layout, stage, 0, d.push.bytes());
                        device.cmd_dispatch(commands, d.groups[0], d.groups[1], 1);
                    }
                }
                if let Some(clock) = &mut clock {
                    // SAFETY: recording has begun.
                    unsafe { barrier(device, commands) };
                    hazards = Hazards::default();
                    clock.step(commands, label(dispatches));
                }
            }
            if outputs > 0 {
                let copy = vk::BufferCopy::default()
                    .src_offset(scores.start - self.values.address)
                    .size(scores.end - scores.start);
                // SAFETY: the copy stays inside the scores in both buffers.
                unsafe {
                    barrier(device, commands);
                    let (from, to) = (self.values.buffer, self.scores_host.buffer);
                    device.cmd_copy_buffer(commands, from, to, &[copy]);
                }
            }
        })?;
        Ok(Recording { tokens, outputs, commands, clock })
    }

    fn state_region(&self, state: StateId, len: usize) -> Result<Region> {
        let info = self.graph.states().get(state.0);
        info.filter(|s| len as u64 <= s.bytes(self.limits.context))
            .map(|_| self.states.region(state.0))
            .ok_or_else(|| Error::Backend("a copy outside a state".into()))
    }
}

impl Plan for VulkanPlan {
    fn run(&mut self, input: &StepInput) -> Result<()> {
        input.check(&self.graph, &self.limits)?;
        self.score_count = 0;
        self.write_step(input);
        let (tokens, outputs) = (input.tokens.len(), input.outputs);
        let fits = |r: &Recording| (r.tokens, r.outputs) == (tokens, outputs);
        let at = match self.recordings.iter().position(fits) {
            Some(i) => i,
            None => {
                if self.recordings.len() > RECORDINGS {
                    let oldest = self.recordings.iter().position(|r| r.tokens > 1);
                    self.recordings.remove(oldest.unwrap_or(0));
                }
                self.recordings.push(self.record(tokens, outputs)?);
                self.recordings.len() - 1
            }
        };
        let recording = &mut self.recordings[at];
        recording.commands.play()?;
        if let Some(clock) = &recording.clock {
            clock.collect()?;
        }
        self.score_count = outputs * self.graph.score_count();
        Ok(())
    }

    fn scores(&self) -> &[f32] {
        bytemuck::cast_slice(&self.scores_host.bytes()[..4 * self.score_count])
    }

    fn read_state(&mut self, state: StateId, out: &mut [u8]) -> Result<()> {
        let region = self.state_region(state, out.len())?;
        self.copier.read(region, out)
    }

    fn write_state(&mut self, state: StateId, data: &[u8]) -> Result<()> {
        let region = self.state_region(state, data.len())?;
        self.copier.write(region, 0, data)?;
        self.copier.flush()
    }
}

/// Makes everything written so far visible to what follows.
///
/// # Safety
/// `commands` must be recording.
unsafe fn barrier(device: &ash::Device, commands: vk::CommandBuffer) {
    let stages = vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::COPY;
    let barrier = [vk::MemoryBarrier2::default()
        .src_stage_mask(stages)
        .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE | vk::AccessFlags2::TRANSFER_WRITE)
        .dst_stage_mask(stages)
        .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
    let info = vk::DependencyInfo::default().memory_barriers(&barrier);
    // SAFETY: the caller's condition.
    unsafe { device.cmd_pipeline_barrier2(commands, &info) };
}

/// The memory touched since the last barrier. Shader calls that do not depend
/// on each other may overlap in time.
#[derive(Default)]
struct Hazards {
    reads: Vec<Range<u64>>,
    writes: Vec<Range<u64>>,
}

impl Hazards {
    /// Adds a call, and says whether it needs a barrier before it.
    fn add(&mut self, d: &Dispatch) -> bool {
        let overlap = |a: &[Range<u64>], b: &[Range<u64>]| {
            a.iter().any(|a| b.iter().any(|b| a.start < b.end && b.start < a.end))
        };
        let conflict = overlap(&d.reads, &self.writes)
            || overlap(&d.writes, &self.writes)
            || overlap(&d.writes, &self.reads);
        if conflict {
            *self = Self::default();
        }
        self.reads.extend_from_slice(&d.reads);
        self.writes.extend_from_slice(&d.writes);
        conflict
    }
}

fn label(dispatches: &[Dispatch]) -> String {
    dispatches.last().map(|d| d.key.shader.clone()).unwrap_or_default()
}

/// Groups of `size` threads for `count` results, continued in y.
fn groups(count: usize, size: usize) -> [u32; 2] {
    let groups = count.div_ceil(size) as u32;
    [groups.min(GROUPS_X), groups.div_ceil(GROUPS_X)]
}

/// Describes the work for one batch size.
struct Run<'a> {
    plan: &'a VulkanPlan,
    tokens: usize,
    outputs: usize,
}

impl Run<'_> {
    fn rows(&self, value: ValueId) -> usize {
        if self.plan.graph.values()[value.0].selected { self.outputs } else { self.tokens }
    }

    fn width(&self, value: ValueId) -> usize {
        self.plan.graph.values()[value.0].width
    }

    /// Addresses of a value.
    fn range(&self, value: ValueId) -> Range<u64> {
        let start = self.plan.values.address + self.plan.layout.offset(value);
        start..start + (4 * self.rows(value) * self.width(value)) as u64
    }

    fn weight(&self, weight: WeightId) -> u64 {
        self.plan.weights.tensors.region(weight.0).address
    }

    fn state(&self, state: StateId) -> Range<u64> {
        let bytes = self.plan.graph.states()[state.0].bytes(self.plan.limits.context);
        let start = self.plan.states.region(state.0).address;
        start..start + bytes
    }

    fn dispatches(&self, node: &Node) -> Result<Vec<Dispatch>> {
        let y = node.output;
        let out = self.range(y);
        let count = self.rows(y) * self.width(y);
        let step = self.plan.step.address;
        let layout = &self.plan.step_layout;
        let call = |shader: &str, constants: &[u32], push, groups, reads, writes| Dispatch {
            key: Key { shader: shader.into(), constants: constants.to_vec() },
            push,
            groups,
            reads,
            writes,
        };
        // Every number on its own, from one or two inputs.
        let each = |op: u32, a: ValueId, b: Option<Operand>| {
            let a = self.range(a);
            let mut reads = vec![a.clone()];
            let (b, repeat) = match b {
                Some(Operand::Value(b)) => {
                    reads.push(self.range(b));
                    (self.range(b).start, count)
                }
                Some(Operand::Weight(w)) => (self.weight(w), self.width(y)),
                None => (a.start, count),
            };
            let push = Push::new(&[a.start, b, out.start], &[count as u32, repeat as u32]);
            call("basic_each", &[op], push, groups(count, 256), reads, vec![out.clone()])
        };
        let norm = |x: ValueId, weight: Option<WeightId>, group: usize, eps: f32| {
            let x = self.range(x);
            let number = count / group;
            let push = Push::new(
                &[x.start, weight.map_or(x.start, |w| self.weight(w)), out.start],
                &[group as u32, number as u32, eps.to_bits()],
            );
            let constants = [u32::from(weight.is_some())];
            call("basic_norm", &constants, push, groups(number, 1), vec![x], vec![out.clone()])
        };
        let slice = |x: Range<u64>, group: usize, offset: usize, len: usize| {
            let push = Push::new(
                &[x.start, out.start],
                &[count as u32, group as u32, offset as u32, len as u32],
            );
            call("basic_slice", &[], push, groups(count, 256), vec![x], vec![out.clone()])
        };
        Ok(match node.op {
            Op::Embed { table } => {
                let width = self.width(y);
                let dtype = self.plan.graph.weights()[table.0].dtype;
                let push = Push::new(
                    &[self.weight(table), step + layout.tokens, out.start],
                    &[width as u32],
                );
                let parts = width.div_ceil(if dtype.block_len() == 1 { 64 } else { 64 * 32 });
                let name = format!("embed_{}", suffix(dtype));
                let size = [parts as u32, self.tokens as u32];
                vec![call(&name, &[], push, size, vec![], vec![out])]
            }
            Op::MatMul { weight, x } => self.mat_mul(weight, x, y),
            Op::RmsNorm { x, weight, eps } => {
                let group = self.plan.graph.weights()[weight.0].row_len();
                vec![norm(x, Some(weight), group, eps)]
            }
            Op::L2Norm { x, group, eps } => vec![norm(x, None, group, eps)],
            Op::Add { a, b } => vec![each(0, a, Some(b))],
            Op::Mul { a, b } => vec![each(1, a, Some(b))],
            Op::Unary { function, x } => {
                let op = match function {
                    Unary::Silu => 2,
                    Unary::Sigmoid => 3,
                    Unary::Softplus => 4,
                    Unary::Exp => 5,
                };
                vec![each(op, x, None)]
            }
            Op::Slice { x, group, offset, len } => {
                vec![slice(self.range(x), group, offset, len)]
            }
            Op::SelectRows { x } => {
                let all = self.range(x);
                let last = all.end - (out.end - out.start)..all.end;
                vec![slice(last, count, 0, count)]
            }
            Op::Rope { x, head_dim, dims, base } => {
                let x = self.range(x);
                let turns = layout.turns.iter().find(|&&(d, b, _)| (d, b) == (dims, base));
                let turns = turns.map_or(0, |&(_, _, start)| step + start);
                let push = Push::new(
                    &[x.start, turns, out.start],
                    &[count as u32, self.width(y) as u32, head_dim as u32, dims as u32 / 2],
                );
                let size = groups(count, 256);
                vec![call("attention_rope", &[], push, size, vec![x], vec![out])]
            }
            Op::Attention(a) => {
                let (keys, values) = (self.state(a.k_cache), self.state(a.v_cache));
                let width = a.kv_heads * a.head_dim;
                let store = |x: ValueId, cache: &Range<u64>| {
                    let count = self.tokens * width;
                    let x = self.range(x);
                    let push =
                        Push::new(&[step, x.start, cache.start], &[count as u32, width as u32]);
                    let size = groups(count, 256);
                    call("attention_store", &[], push, size, vec![x], vec![cache.clone()])
                };
                let q = self.range(a.q);
                let number = self.tokens * a.heads;
                let scale = 1.0 / (a.head_dim as f32).sqrt();
                let addresses = [step, q.start, keys.start, values.start, out.start];
                let mut work = vec![store(a.k, &keys), store(a.v, &values)];
                let reads = vec![q.clone(), keys, values];
                // The matrix shader takes whole tiles of tokens, and the other
                // one the rest.
                let mut tiled = 0;
                if let Some(size) = self.matrix() {
                    let tile = size.m.max(size.n) as usize;
                    // The queries are changed in place.
                    let nodes = self.plan.graph.nodes().iter();
                    let only_here = nodes.filter(|n| n.op.inputs().contains(&a.q)).count() == 1;
                    if a.head_dim.is_multiple_of(tile.max(size.k as usize)) && only_here {
                        tiled = self.tokens / tile * tile;
                    }
                }
                let row = (4 * a.heads * a.head_dim) as u64;
                let middle = out.start + tiled as u64 * row;
                if let Some(size) = self.matrix().filter(|_| tiled > 0) {
                    let rows = tiled * a.heads;
                    let part = q.start..q.start + tiled as u64 * row;
                    work.push(call(
                        "attention_split",
                        &[a.head_dim as u32],
                        Push::new(&[q.start], &[rows as u32]),
                        groups(rows, 1),
                        vec![],
                        only(part),
                    ));
                    let push = Push::new(
                        &addresses,
                        &[a.heads as u32, a.kv_heads as u32, tiled as u32, scale.to_bits()],
                    );
                    let subgroups = 256 / self.plan.gpu.subgroup_size;
                    work.push(call(
                        "attention_coop",
                        &[size.m, size.n, size.k, subgroups, a.head_dim as u32],
                        push,
                        [a.heads as u32, tiled.div_ceil(KEY_TILE) as u32],
                        reads.clone(),
                        only(out.start..middle),
                    ));
                }
                if tiled < self.tokens {
                    let start = tiled * a.heads;
                    let count = number - start;
                    let pieces = attention_pieces(count, self.plan.limits.context);
                    let parts = self.plan.pieces.address;
                    let parts = parts..parts + (4 * count * pieces * (a.head_dim + 2)) as u64;
                    let mut addresses = addresses.to_vec();
                    addresses.push(parts.start);
                    let push = Push::new(
                        &addresses,
                        &[
                            a.heads as u32,
                            a.kv_heads as u32,
                            number as u32,
                            scale.to_bits(),
                            start as u32,
                            pieces as u32,
                        ],
                    );
                    let writes = if pieces > 1 { parts.clone() } else { middle..out.end };
                    work.push(call(
                        "attention_each",
                        &[a.head_dim as u32],
                        push,
                        groups(count * pieces, 1),
                        reads,
                        only(writes),
                    ));
                    if pieces > 1 {
                        let push =
                            Push::new(&[parts.start, middle], &[count as u32, pieces as u32]);
                        work.push(call(
                            "attention_merge",
                            &[a.head_dim as u32],
                            push,
                            groups(count, 1),
                            only(parts),
                            only(middle..out.end),
                        ));
                    }
                }
                work
            }
            Op::CausalConv { x, weight, state } => {
                let x = self.range(x);
                let state = self.state(state);
                let channels = self.width(y);
                let kernel = self.plan.graph.weights()[weight.0].row_len();
                let push = Push::new(
                    &[x.start, self.weight(weight), state.start, out.start],
                    &[self.tokens as u32, channels as u32],
                );
                vec![call(
                    "linear_attention_conv",
                    &[kernel as u32],
                    push,
                    [channels.div_ceil(128) as u32, 1],
                    vec![x, state.clone()],
                    vec![out, state],
                )]
            }
            Op::GatedDelta(d) => {
                let state = self.state(d.state);
                let inputs = [d.q, d.k, d.v, d.beta, d.decay].map(|v| self.range(v));
                let mut addresses: Vec<u64> = inputs.iter().map(|r| r.start).collect();
                addresses.extend([state.start, out.start]);
                let push = Push::new(
                    &addresses,
                    &[
                        self.tokens as u32,
                        d.key_heads as u32,
                        d.value_heads as u32,
                        d.scale.to_bits(),
                    ],
                );
                let subgroup = self.plan.gpu.subgroup_size;
                let rows = (d.value_heads * d.dim) as u32;
                let mut reads = inputs.to_vec();
                reads.push(state.clone());
                vec![call(
                    "linear_attention_delta",
                    &[d.dim as u32, (d.dim as u32).div_ceil(subgroup)],
                    push,
                    [rows.div_ceil(128 / subgroup), 1],
                    reads,
                    vec![out, state],
                )]
            }
        })
    }

    /// The size for matrix hardware, if it is to be used.
    fn matrix(&self) -> Option<MatrixSize> {
        self.plan.gpu.matrix.filter(|_| self.plan.matrix == MatrixPath::Best)
    }

    /// Multiplies whole tiles of tokens with a matrix shader, and the rest with
    /// the vector shader if there are only a few.
    fn mat_mul(&self, weight: WeightId, x: ValueId, y: ValueId) -> Vec<Dispatch> {
        let info = &self.plan.graph.weights()[weight.0];
        let (cols, rows, tokens) = (info.row_len(), info.rows(), self.rows(y));
        let (x, out) = (self.range(x), self.range(y));
        let block = info.dtype.block_len();
        let dtype = suffix(info.dtype);
        let tile = if self.matrix().is_some() { 128 } else { 64 };
        let tiled = if self.plan.matrix == MatrixPath::Vectors
            || block == 1
            || !cols.is_multiple_of(MATRIX_COLUMNS)
        {
            0
        } else if tokens % tile < MATRIX_TOKENS {
            tokens / tile * tile
        } else {
            tokens
        };
        let (middle_x, middle_out) =
            (x.start + (4 * tiled * cols) as u64, out.start + (4 * tiled * rows) as u64);
        let mut work = Vec::with_capacity(2);
        if tiled > 0 {
            let addresses = [self.weight(weight), x.start, out.start];
            let (shader, constants) = match self.matrix() {
                Some(s) => {
                    let subgroups = 256 / self.plan.gpu.subgroup_size;
                    let kind = if self.plan.half { "half" } else { "coop" };
                    (format!("mul_mat_{kind}_{dtype}"), vec![s.m, s.n, s.k, subgroups])
                }
                None => (format!("mul_mat_shared_{dtype}"), vec![]),
            };
            work.push(Dispatch {
                key: Key { shader, constants },
                push: Push::new(&addresses, &[cols as u32, rows as u32, tiled as u32]),
                groups: [rows.div_ceil(64) as u32, tiled.div_ceil(tile) as u32],
                reads: only(x.start..middle_x),
                writes: only(out.start..middle_out),
            });
        }
        let left = tokens - tiled;
        if left > 0 {
            // Found by measuring: several rows per thread save memory traffic,
            // but small matrices have too few rows to keep all threads busy.
            let (lanes, each) = if rows >= 2048 { (16, 4) } else { (32, 1) };
            let across = if rows >= 2048 && left > 1 { 4 } else { 1 };
            // A power of two, because it divides the 128 threads of a group.
            let parts = if block == 1 { cols } else { cols / 32 };
            let lanes = 1 << parts.min(lanes).ilog2();
            let addresses = [self.weight(weight), middle_x, middle_out];
            work.push(Dispatch {
                key: Key {
                    shader: format!("mul_vec_{dtype}"),
                    constants: vec![lanes as u32, each as u32, across as u32],
                },
                push: Push::new(&addresses, &[cols as u32, rows as u32, left as u32]),
                groups: [rows.div_ceil(128 / lanes * each) as u32, left.div_ceil(across) as u32],
                reads: only(middle_x..x.end),
                writes: only(middle_out..out.end),
            });
        }
        work
    }
}
