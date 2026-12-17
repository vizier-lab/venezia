# Implementation Plan: PoC, Qwen3.5-9B on the GPU, correct and fast enough

**Branch**: `001-qwen-vulkan-poc` | **Date**: 2026-12-17 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `/specs/001-qwen-vulkan-poc/spec.md`

## Summary

Build a Rust library that runs Qwen3.5 from a GGUF file, first on a simple CPU reference and then on Vulkan. Compare both with a fixed llama.cpp build, then decide whether to continue.

The order follows the risk. The baseline and a small GPU speed test come first, because they can show a dead end early. The CPU reference comes next, because nothing can be trusted without it. The full GPU backend, checkpoints and memory limit follow, and the report ends the PoC.

## Technical Context

**Language/Version**: Rust 1.99, edition 2024. Shaders in GLSL, compiled to SPIR-V ahead of time

**Primary Dependencies**: `ash` 0.38, `tokenizers` 0.23.2 (no default features, `fancy-regex`), `minijinja` 3 and `minijinja-contrib`, `half`, `bytemuck`, `rayon` (own pool only), `sysinfo` 0.40 (`system` feature only, to read free RAM), `thiserror` 2, `tracing`. All have permissive licences

**Storage**: none. Model files are read from a path given by the caller

**Testing**: `cargo test` with generated tiny models; correctness: tokens compared with Qwen's published tokenizer ([research R6](research.md#r6-text-handling)), scores compared with llama.cpp v1.2.0 (`b13368`) for the reference, and with the reference for Vulkan, using tolerances T0 to T3 in [research R4](research.md#r4-correctness-tolerances); speed: alternating runs against the same build's Vulkan backend, as set out in [research R11](research.md#r11-speed-measurement)

**Target Platform**: Windows with an RTX 4070 SUPER for all GPU results. CI builds and runs the CPU tests on Windows and Linux

**Project Type**: library, with an example program and unpublished project tools

**Performance Goals**: on the 9B, at least 0.7x of the baseline for generation and 0.5x for prompt reading; under 1 second to the next reply after a 10,000-token prompt

**Constraints**: 9B with a 16,384-token context under 8 GiB of GPU memory; no network; no panics on bad files; `unsafe` only in the Vulkan crate

**Scale/Scope**: one model family in two sizes, one tokenizer type, five tensor types, two backends, one request at a time

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

| Principle | How the plan meets it | Before research | After design |
|---|---|---|---|
| I. Narrow by Design | One family, one format, and only the five types found in the actual files. Memory mapping and a GPU allocator were dropped as not needed | Pass | Pass |
| II. Correct Before Fast | CPU reference before the Vulkan backend. Scores compared, tolerances set first, checkpoint test included | Pass | Pass |
| III. Measured, Not Claimed | Pinned build and files, ratios only, full record per run. Estimates are labelled | Pass | Pass |
| IV. A Good Guest | No network, globals or environment. Own thread pool. Cancelling between tokens and batches | Pass | Pass |
| V. Honest About Memory | Estimate and allocation share one calculation. Both backends refuse before loading weights: the GPU checks its own memory, the CPU checks RAM. Placement can be inspected | Pass | Pass |
| VI. One Seam per Kind | `Backend` and `ModelFamily` traits, with one shared test set for backends | Pass | Pass |
| VII. Untrusted Files | Header fully checked before use, tests with damaged files, ordinary reads instead of mapping | Pass | Pass |
| Technology constraints | llama.cpp only in unpublished tools. Compiled shaders ship with source and a rebuild command. No weights in git | Pass | Pass |
| Quality gates | The three required commands run in CI. Hardware tests are ignored with a reason | Pass | Pass |

**The early GPU speed test and Principle II**: the test in phase 1 runs a single multiplication and is checked against a plain CPU version. It is not a backend and runs no model, so the rule that the reference comes first still holds.

No violations.

## Project Structure

### Documentation (this feature)

```text
specs/001-qwen-vulkan-poc/
├── spec.md
├── plan.md              # This file
├── research.md          # Decisions, versions and tolerances
├── data-model.md        # Values, rules and states
├── quickstart.md        # How to check the result
├── contracts/
│   ├── public-api.md    # What a host program uses
│   ├── backend.md       # The boundary between models and hardware
│   └── measurements.md  # Tools, records and the report
├── checklists/
└── tasks.md             # Created by /speckit-tasks
```

### Source Code (repository root)

```text
Cargo.toml                      # Workspace, shared versions
LICENSE                         # MIT
.github/workflows/ci.yml
crates/
├── varangian-core/             # Tensor types, graph, Backend trait, memory sizes, errors
├── varangian-gguf/             # File reading and checks
├── varangian-cpu/              # Reference backend
├── varangian-vulkan/
│   ├── src/                    # Device, memory, plans, commands
│   └── shaders/                # GLSL, compiled SPIR-V, checksums
├── varangian-models/
│   └── src/qwen35/             # Settings, expected tensors, graph
└── varangian/                  # Public interface, text handling, sessions, checkpoints
    ├── examples/chat.rs
    └── tests/
xtask/                          # Unpublished: fetch, baseline, compare, bench, spike, shaders
├── baseline/                   # Score program built against llama.cpp
└── prompts/                    # Test texts and conversations
testkit/                        # Unpublished: tiny model generator, shared backend tests, expected scores
docs/reports/001-poc.md         # Final report
```

**Structure Decision**: the six crates proposed in the Vizier issue, plus two unpublished ones. Dependencies point towards `varangian-core`:

```text
varangian ──► varangian-models ──► varangian-core
    ├───────► varangian-gguf ────► varangian-core
    ├───────► varangian-cpu ─────► varangian-core
    └───────► varangian-vulkan ──► varangian-core
```

`varangian-models` and the backends never depend on each other. Text handling stays in `varangian` until something else needs it. It holds one tokenizer recipe, `qwen35`, chosen by the tokenizer name in the model file. Adding a model with another tokenizer, such as Gemma, means adding its recipe and its own test texts.

## Order of work

Each phase ends in something that can be checked. Story numbers refer to the spec.

| Phase | Builds | Done when |
|---|---|---|
| 0. Setup | Workspace, licence, CI, pinned downloads | CI passes on the new workspace |
| 1. Evidence (Story 1) | Baseline scores and speeds, early GPU speed test | Baseline recorded, T1 set, and the speed test judged with the table in research R12 |
| 2. Correct output (Story 2) | File reader, tokenizer, template, graph, size calculation, CPU reference with its RAM check, sessions, public interface | Tokens identical to Qwen's tokenizer. T0 passes, then T1 on the 2B and the 9B |
| 3. GPU (Story 3) | Vulkan backend, then profiling and speed work | T2 passes, and the targets are met or the gap is explained |
| 4. Checkpoints (Story 4) | Save and restore on both backends | T3 passes and the next reply starts in under 1 second |
| 5. Memory (Story 5) | Limit, refusal, placement, checked estimate | The 9B runs under 8 GiB, the estimate is at most 10% too high, and both backends refuse a model that does not fit |
| 6. Report (Story 1) | Final measurements and the decision | `docs/reports/001-poc.md` is complete |

**Two points where the work can stop early**:

1. After phase 1, if the speed test still projects generation below 0.5x of the baseline after improving the kernel.
2. In phase 3, if generation stays below 0.5x after serious profiling. The next step is then to look at building on infr.

**What can overlap**: in phase 2, the tokenizer and template do not depend on the CPU backend. The size calculation is built in phase 2, where the CPU backend uses it to check RAM before loading. Phase 3 reuses it for GPU allocation. Phase 5 adds the GPU limit and refusal, and the accuracy check.

## Main risks

| Risk | Early sign | Response |
|---|---|---|
| Linear attention reads prompts slowly, because each head must take tokens in order | Profile in phase 3 | Work in parallel across heads and state rows (research R3) |
| The baseline's prompt speed depends on an NVIDIA-only extension | Our prompt ratio stays low while the multiplication itself is fast | Add that extension behind the same boundary, only if profiling points to it |
| Differences from llama.cpp are hard to trace | T0 fails | Compare layer by layer with llama.cpp's debug output on the tiny model |
| Continuing takes longer than 1 second | Restore and prompt times in phase 4 | Reading the 500 new tokens is likely the largest part, so improve prompt speed first |
| Results hold for one GPU only | Known from the start | The report says so and claims nothing for other cards |

## Complexity Tracking

No violations to justify.
