# Contract: The backend boundary

Internal to the workspace, in `varangian-core`. It exists so that a backend can be added or replaced without touching model code or the public interface.

## Shape

```rust
trait Backend: Send + Sync {
    fn name(&self) -> String;
    fn capabilities(&self) -> &Capabilities;   // types, operations, batch size, whether it uses RAM
    fn memory(&self) -> Result<MemoryInfo>;
    fn measure(&self, graph: &Graph, limits: &Limits) -> Result<MemoryEstimate>;
    fn allocate_weights(&self, graph: &Graph) -> Result<Box<dyn WeightStore>>;
    fn reserve(&self, bytes: u64) -> Result<Reservation>;   // for the tokenizer, if it uses RAM
    fn prepare(&self, graph: Arc<Graph>, weights: Arc<dyn WeightStore>, limits: Limits)
        -> Result<Box<dyn Plan>>;
}

trait WeightStore: Any + Send + Sync {
    fn write(&mut self, weight: WeightId, offset: u64, data: &[u8]) -> Result<()>;
    fn finish(&mut self) -> Result<()>;
}

trait Plan: Send {
    fn run(&mut self, input: &StepInput) -> Result<()>;
    fn scores(&self) -> &[f32];
    fn read_state(&mut self, state: StateId, out: &mut [u8]) -> Result<()>;
    fn write_state(&mut self, state: StateId, data: &[u8]) -> Result<()>;
}
```

A model family turns its settings into a `Graph` once. The weights are shared by all sessions. Each session has its own `Plan`, which owns the session's states. `run` receives only what changes: the tokens, the position and how many rows of scores are needed.

Names and ownership details may change during implementation. The rules below may not.

## Operations

Only what Qwen3.5 needs. Each is defined by its result, not by how to compute it.

| Operation | Result |
|---|---|
| `Embed` | Rows of the embedding table, as F32 |
| `MatMul` | Weights of any supported type times values |
| `RmsNorm` | Normalized values times a weight |
| `Add`, `Mul` | Element by element |
| `Silu`, `Sigmoid`, `Softplus`, `Exp` | Element by element |
| `L2Norm` | `x / sqrt(sum(x²) + eps)` |
| `Rope` | Rotary positions on the first *n* dimensions |
| `Attention` | Causal attention that adds to and reads the cache |
| `CausalConv` | Per-channel convolution that reads and updates its saved inputs |
| `GatedDelta` | The linear attention update in [research R3](../research.md#r3-model-calculations) |
| `Slice` | A part of every group of numbers |
| `SelectRows` | Keeps only the positions whose scores are needed |

## Rules

1. Model code never asks which backend it has. It may read `Capabilities`.
2. Backend code never sees a model name or family.
3. No Vulkan or `ash` type appears outside `varangian-vulkan`.
4. An unsupported operation or type makes `prepare` fail, and the error names it.
5. A backend may combine operations internally, as long as the results stay within the GPU limit in [research R4](../research.md#r4-correctness-tolerances).
6. Processing tokens in different batch sizes gives results within the checkpoint limit in the same section, and identical results on the CPU.
7. A failed `run` leaves the session in the Failed state. It never returns partial scores.

Model families follow the same idea: a `ModelFamily` trait covers name matching, settings, expected tensors and graph building, and each family registers in one list.

## Shared test set

One set of tests runs against every backend and compares it with the reference. It covers each operation and type, with one token, a partial batch, a full batch and a continued state. A new backend is finished only when it passes the whole set.
