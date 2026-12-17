# Varangian

A Rust library that runs local language models inside your own program, on consumer hardware. It reads a GGUF file and runs the model on a GPU through Vulkan, or on the CPU. There is no other inference engine inside, and it never uses the network.

> **This is a proof of concept.** It supports one model family, has been tested on one GPU, and its interface will change. Do not build on it yet.

## What works

- **Models**: text generation with Qwen3.5, tested with the 2B and 9B in Q4_K_M. Files may contain F32, Q4_K, Q5_K, Q6_K and Q8_0.
- **Backends**: `vulkan`, for speed, and `cpu`, which is simple, slow and exists to check the GPU.
- **Replies** that stream, can be cancelled, and repeat exactly with the same seed.
- **Checkpoints**: save a conversation in RAM and continue from it, instead of reading everything again.
- **Memory**: ask how much a model needs before loading, and set a limit. If it does not fit, loading fails with the numbers. Nothing moves to slower memory silently.

## Using it

It is not on crates.io. Clone this repository and point to it:

```toml
[dependencies]
varangian = { path = "../varangian/crates/varangian", features = ["vulkan"] }
```

```rust
use varangian::*;

fn main() -> Result<()> {
    let backend = Backend::vulkan(VulkanOptions::default())?;
    let file = ModelFile::open("Qwen3.5-9B-Q4_K_M.gguf")?;
    let model = Model::load(file, &backend, LoadOptions::new(4096))?;

    let messages = [Message::new(Role::User, "Why is the sky blue?")];
    let prompt = model.render(&messages, RenderOptions { thinking: false })?;
    let mut session = model.session(SessionOptions { context_length: 4096 })?;
    session.read(prompt.tokens(), &CancelToken::new())?;

    let mut reply = session.generate(GenerateOptions {
        max_tokens: 500,
        sampling: Sampling::Greedy,
        cancel: CancelToken::new(),
    })?;
    while let Some(text) = reply.next_text()? {
        print!("{text}");
    }
    Ok(())
}
```

`cargo doc --open -p varangian --all-features` shows the whole interface. [`examples/chat.rs`](crates/varangian/examples/chat.rs) is a small chat program that uses only that:

```powershell
cargo run --release --features vulkan --example chat -- Qwen3.5-9B-Q4_K_M.gguf
```

**You need** Rust 1.99, and for the GPU a driver with Vulkan 1.3. The compiled shaders are in the repository, so the Vulkan SDK is only needed to change them.

## What has not been tested or shown

- Any GPU other than an RTX 4070 SUPER on Windows: no AMD, no Intel, no Linux, and no real 8 GB card
- That the scores of real models equal those of another engine. The GPU matches our own CPU reference, and each calculation matches separately written formulas
- That it is fast compared to other engines. The reports have measurements, not comparisons

The results, and how they were measured, are in [`docs/reports/001-poc.md`](docs/reports/001-poc.md).

## The code

| Folder | What it is |
|---|---|
| `crates/varangian` | The public interface, text handling and checkpoints |
| `crates/varangian-core` | Tensor types, the model graph and the boundary to backends |
| `crates/varangian-gguf` | Reading model files |
| `crates/varangian-models` | What Qwen3.5 calculates |
| `crates/varangian-cpu`, `crates/varangian-vulkan` | The backends |
| `testkit` | Tests that every backend must pass, and the known answers |
| `xtask` | Project tools: downloads, comparisons and measurements |

```powershell
cargo test --workspace
```

This needs no GPU, network or model. Tests that do are marked as ignored.

## Licence

[MIT](LICENSE). Parts based on other projects name them in the code.
