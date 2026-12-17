# Contract: Tools and measurement records

These tools are for the project itself and are not published. They produce the evidence behind the final report.

## Commands

| Command | What it does |
|---|---|
| `cargo xtask fetch` | Lists the pinned model files and Qwen's `tokenizer.json` with sources and sizes. With `--accept`, downloads them to a folder outside git and checks their SHA-256 |
| `cargo xtask compare tokens` | Compares tokens with Qwen's tokenizer, and formatted conversations with the committed examples |
| `cargo xtask compare gpu` | Compares GPU scores with the reference and prints the worst position |
| `cargo xtask compare checkpoint` | Compares continuing from a checkpoint with a full reread |
| `cargo xtask bench` | With `--out <file>`, saves the record below. With `--profile`, shows where the time goes on the GPU. Measures Varangian's speed in the cases of [research R11](../research.md#r11-speed-measurement) |
| `cargo xtask memory` | Compares the memory estimate with the use that the GPU's driver reports |
| `cargo xtask kernels` | Times the GPU multiplication with and without matrix hardware |
| `cargo xtask shaders` | Rebuilds the shaders. With `--check`, compares them with their recorded checksums |

Every command takes an optional `--data <folder>` for the downloaded files. Each one exits with an error code if a check fails or an input is missing.

## Example program

```text
cargo run --release --features vulkan --example chat -- <model.gguf>
    [--backend cpu|vulkan] [--context 16384] [--memory-limit-mib 8192]
    [--prompt-file <text>] [--thinking] [--seed <n>]
```

It uses only the public interface. The memory limit applies to GPU memory or RAM, depending on the backend. It prints the memory estimate, streams replies, stops a reply on Ctrl+C, saves a checkpoint after each user message, and shows how long each reply took to start. `--no-checkpoints` turns saving off, to compare the two.

## Speed record (JSON)

| Field | Content |
|---|---|
| `date`, `command` | When and how |
| `machine` | GPU, driver, CPU, RAM, operating system |
| `model` | File name and SHA-256 |
| `varangian` | Version, commit and whether there were uncommitted changes |
| `cases[]` | Case name, all runs in tokens per second, median and spread |

The format leaves room for a second engine, so the later comparison can reuse it.

## Score file (binary)

A short header (format version, model checksum, and the numbers of tokens, positions and scores), then the token ids and positions, then the scores as F32. Files are only compared if the checksum, tokens and positions are the same.

## Final report

`docs/reports/001-poc.md` contains:

1. What works, and what does not
2. Every success criterion with its result
3. Short and long speeds, and where the time goes
4. Memory: estimated, real, and how much room is left on an 8 GB card
5. Commands, versions, hardware and checksums
6. What was not tested: AMD, Intel, a GPU on Linux, and a real 8 GB card
7. What is still unproven until the comparison with llama.cpp is done
