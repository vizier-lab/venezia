# Quickstart: checking the PoC

How to confirm that the PoC works, once it is built. The commands are defined in [contracts/measurements.md](contracts/measurements.md).

## You need

- The test machine: RTX 4070 SUPER, Windows and a current driver
- Rust 1.99 or newer
- For shader changes: the [Vulkan SDK](https://vulkan.lunarg.com/)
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

**Expected**: all pass. Tests that need a GPU or a real model are listed as ignored, with the reason. The rest cover damaged files, each calculation, checkpoints, cancelling and refusing a model that does not fit in RAM.

## 2. Get the models

```powershell
cargo xtask fetch
```

This lists what would be downloaded, about 7 GB. Add `--accept` to download it.

## 3. Correctness (SC-001, SC-002)

```powershell
cargo xtask compare tokens
```

```powershell
cargo xtask compare gpu
```

**Expected**: tokens are identical to Qwen's tokenizer, and the worst score position is within the limit. Run on the 2B first, then the 9B.

This does not compare Varangian with another engine. That is a separate spec.

## 4. Speed (SC-003, SC-004)

Close other programs that use the GPU.

```powershell
cargo xtask bench
```

**Expected**: tokens per second for prompt reading and generation, short and long. There is no target.

## 5. Continuing without rereading (SC-005)

```powershell
cargo xtask compare checkpoint
```

Then run the chat example on the 9B with a 10,000-token prompt file, and send a second message.

**Expected**: the comparison passes, its last line starts in under 1 second, and the second reply starts far sooner than the first.

## 6. Memory (SC-006, SC-007)

```powershell
cargo xtask memory
```

**Expected**: real use is at or below every estimate, and the estimates are at most 10% too high.

Run the chat example on the 9B with `--context 16384 --memory-limit-mib 8192`.

**Expected**: it loads and replies.

Run it again with `--memory-limit-mib 4096`.

**Expected**: it refuses before loading any weights, and states the memory needed and available. Adding `--backend cpu` gives the same refusal for RAM.

## 7. The report (SC-010)

Read `docs/reports/001-poc.md`. It lists every result, what was not tested and what is still unproven.
