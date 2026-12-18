# Contract: Public interface of `venezia`

The shape of the interface for the PoC. Names may change during implementation, but the guarantees may not. The interface is not stable until a later release.

```rust
// Opening checks the whole header. No weights are read.
let file = ModelFile::open(path)?;

let backend = Backend::vulkan(VulkanOptions {
    device: None,                   // None: the first suitable discrete GPU
    memory_limit: Some(8 << 30),    // bytes. None: only free memory counts
    precision: MatrixPrecision::Exact, // Half reads prompts faster and changes the scores
})?;                                // or Backend::cpu(CpuOptions { threads, memory_limit })?

let need: MemoryEstimate = file.estimate(&backend, context_length)?;
let model = Model::load(file, &backend, LoadOptions::new(context_length))?;  // also takes a CancelToken
let placement: &[TensorPlacement] = model.placement();

// Text
let tokens = model.tokenize(text)?;
let prompt: Prompt = model.render(&messages, RenderOptions { thinking: false })?;
prompt.tokens();                    // everything, including the assistant marker
prompt.stable_len();                // tokens up to the end of the last user message

// Reading, with a checkpoint at the end of the last user message
let mut session = model.session(SessionOptions { context_length })?;
let (stable, rest) = prompt.tokens().split_at(prompt.stable_len());
session.read(stable, &cancel)?;
let checkpoint = session.checkpoint()?;
session.read(rest, &cancel)?;

// Generating
let mut reply = session.generate(GenerateOptions { max_tokens, sampling, cancel })?;
while let Some(piece) = reply.next_text()? { /* &str */ }
let reason: StopReason = reply.finish();

// Continuing later, in this session or another one
session.restore(&checkpoint)?;
let scores: &[f32] = session.scores()?;     // after the last token read
```

## Guarantees

| Area | Guarantee | Spec |
|---|---|---|
| Opening | A bad file gives an error. It never causes a panic or an allocation from an unchecked size | FR-007, FR-008 |
| Estimate | Real use is never above it | FR-018 |
| Loading | If it does not fit in the limit or the free memory, `OutOfMemory` is returned before any weights are loaded. Vulkan checks GPU memory, and the CPU backend checks system RAM | FR-019 |
| Sessions | The first session's memory is part of loading. Creating another one can return `OutOfMemory`. Its context length cannot exceed the one the model was loaded with | FR-019 |
| Text | Tokens match the model's published tokenizer, and formatted conversations match the template in the model file. Accent marks may be merged with their letters first, so the model may write back a different byte form. Message content that contains a control token is refused | FR-009 |
| Reading | An empty prompt, or one that does not fit the context, is an error, and nothing is processed | Edge cases |
| Generating | Text arrives in order and never contains half a character | FR-010 |
| Repeatability | Same machine, setup, input and seed: same tokens | FR-011 |
| Cancelling | A `CancelToken` works from any thread. It takes effect before the next token or prompt batch, and the session stays usable | FR-012 |
| Checkpoints | Independent, reusable, and refused by a session that does not match | FR-016, FR-017 |
| Backends | Same calls and results. Only the `Backend` constructor differs | FR-015 |
| Dropping | Releases the memory | FR-021 |
| Host program | No network, environment, global state, process exit or logger setup | FR-022 |

Calls block the current thread. A `Model` can be shared between threads, and a `Session` can be moved to another thread. Calls on the same GPU wait for each other.

## Choosing the next token

```rust
enum Sampling {
    Greedy,
    Random { seed: u64, temperature: f32, top_k: u32, top_p: f32, presence_penalty: f32 },
}
```

These are the settings Qwen recommends for this model, without the two it leaves at "no effect" (`min_p` and `repetition_penalty`). Invalid values are an error. The library has no hidden defaults.

## Errors

One `Error` type for the library. Callers can tell these apart:

| Kind | Carries |
|---|---|
| `Io` | The underlying error |
| `InvalidFile` | What is wrong and where |
| `Unsupported` | The model family, tokenizer type, tensor type, operation or device feature |
| `OutOfMemory` | Needed and available bytes |
| `ContextFull` | Requested and available tokens |
| `CheckpointMismatch` | What differs |
| `InvalidInput` | Which argument, without its text |
| `Template` | What the template rejected, without message text |
| `Cancelled` | Returned by `load` and `read`. `generate` reports it as a stop reason |
| `DeviceLost`, `Backend` | The driver's message. The model must be loaded again |

## Cargo features

| Feature | Default | Adds |
|---|---|---|
| `cpu` | Yes | `Backend::cpu` |
| `vulkan` | No | `Backend::vulkan` |

Features only add things. A program built with `vulkan` still starts on a machine without Vulkan, and gets an error only when it asks for that backend.
