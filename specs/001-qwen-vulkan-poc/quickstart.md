# Quickstart: checking the PoC

How to confirm that the PoC works, once it is built. The commands are defined in [contracts/measurements.md](contracts/measurements.md).

## You need

- The test machine: RTX 4070 SUPER, Windows and a current driver
- Rust 1.99 or newer
- For the baseline scores and for shader changes: the [Vulkan SDK](https://vulkan.lunarg.com/), CMake and Visual Studio's C++ tools
- About 7 GB of disk space for the downloads, plus room for builds

## 1. Without a GPU or a model

```powershell
cargo fmt --check
```

```powershell
cargo clippy --workspace --all-targets
```

```powershell
cargo test --workspace
```

**Expected**: all pass. Tests that need a GPU or a real model are listed as ignored, with the reason. The rest cover damaged files, T0, checkpoints, cancelling and refusing a model that does not fit in RAM.

## 2. Get the baseline and models

```powershell
cargo xtask fetch
```

This lists what would be downloaded. Add `--accept` to download it.

```powershell
cargo xtask baseline scores
```

```powershell
cargo xtask baseline speed
```

**Expected**: a score file per prompt, a speed record, and the T1 limit, which comes from the difference between the baseline's own CPU and Vulkan results.

## 3. Correctness (SC-001, SC-002)

```powershell
cargo xtask compare tokens
```

```powershell
cargo xtask compare T1
```

```powershell
cargo xtask compare T2
```

**Expected**: tokens are identical to Qwen's tokenizer. Differences from the baseline appear only in texts with separate accent marks. Formatted conversations are identical to the baseline's, and the worst score position is within the limit. Run on the 2B first, then the 9B.

## 4. Speed (SC-003, SC-004)

Close other programs that use the GPU.

```powershell
cargo xtask bench
```

**Expected**: ratios for prompt reading and generation, short and long. The targets apply to the short ones: at least 0.5x for prompt reading and 0.7x for generation.

## 5. Continuing without rereading (SC-005)

```powershell
cargo xtask compare T3
```

Then run the chat example on the 9B with a 10,000-token prompt file, and send a second message.

**Expected**: T3 passes, and the second reply starts in under 1 second.

## 6. Memory (SC-006, SC-007)

Run the chat example on the 9B with `--context 16384 --memory-limit-mib 8192`.

**Expected**: it loads and replies. Real use is at or below the estimate, and the estimate is at most 10% too high.

Run it again with `--memory-limit-mib 4096`.

**Expected**: it refuses before loading any weights, and states the memory needed and available. Adding `--backend cpu` gives the same refusal for RAM.

## 7. The decision (SC-010)

Read `docs/reports/001-poc.md`. It lists every target with its result and ends in one decision.
