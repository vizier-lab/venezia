# Contract: Tools and measurement records

These tools are for the project itself and are not published. They produce the evidence behind the final report.

## Commands

| Command | What it does |
|---|---|
| `cargo xtask fetch` | Lists the pinned baseline, model files and Qwen's `tokenizer.json` with sources and sizes. With `--accept`, downloads them to a folder outside git and checks their SHA-256 |
| `cargo xtask baseline scores` | Builds the score program from the pinned commit and runs it |
| `cargo xtask baseline speed` | Runs `llama-bench` with the settings in [research R11](../research.md#r11-speed-measurement) |
| `cargo xtask compare tokens` | Compares tokens with Qwen's tokenizer, which must match, and with the baseline, where each difference must be explained by the NFC step |
| `cargo xtask compare <T0, T1, T2 or T3>` | Compares scores and prints the worst position |
| `cargo xtask bench` | Measures Varangian and the baseline in turn, and prints ratios |
| `cargo xtask spike` | Runs the early GPU speed test |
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
| `baseline` | Version, commit and settings |
| `cases[]` | Case name, all runs, median and spread for both engines, and the ratio |

No ratio is given if the model checksum, context or machine differs between the two sides.

## Score file (binary)

A short header (format version, vocabulary size, number of positions, model checksum and prompt checksum), then the token ids and positions, then the scores as F32. The checksums prevent comparing files from different setups.

## Final report

`docs/reports/001-poc.md` contains:

1. The decision and the reasons for it
2. Every success criterion with its target, its result, and whether it was met
3. Short and long speed ratios
4. Where the time goes, if a speed target was missed, and the known token differences from the baseline
5. Memory: estimated, real, and how much room is left on an 8 GB card
6. Commands, versions, hardware and checksums
7. What was not tested: AMD, Intel, a GPU on Linux, and a real 8 GB card
