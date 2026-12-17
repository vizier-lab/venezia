# Contract: The backend boundary

Internal to the workspace, in `varangian-core`. It exists so that a backend can be added or replaced without touching model code or the public interface.

## Shape

```rust
trait Backend: Send + Sync {
    fn capabilities(&self) -> &Capabilities;
    fn memory(&self) -> Result<MemoryInfo>;
    fn measure(&self, request: &AllocationRequest) -> Result<MemoryEstimate>;
    fn allocate(&self, request: &AllocationRequest) -> Result<Box<dyn Storage>>;
    fn prepare(&self, graph: &Graph, storage: &dyn Storage) -> Result<Box<dyn Plan>>;
}

trait Storage: Send {
    fn read(&self, tensor: TensorId, range: Range<u64>, out: &mut [u8]) -> Result<()>;
    fn write(&mut self, tensor: TensorId, range: Range<u64>, data: &[u8]) -> Result<()>;
}

trait Plan: Send {
    fn run(&mut self, input: &StepInput) -> Result<()>;
}
```

A model family turns its settings into a `Graph` once. `prepare` turns that into something the backend can run repeatedly. `run` receives only what changes: the tokens, the position and whether scores are needed.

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
| `View` | Reshape or slice without copying |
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
