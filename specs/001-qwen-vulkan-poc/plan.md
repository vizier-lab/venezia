# Implementation Plan: PoC, Qwen3.5-9B on the GPU

**Branch**: `001-qwen-vulkan-poc` | **Date**: 2026-12-17 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `/specs/001-qwen-vulkan-poc/spec.md`

## Summary

Build a Rust library that runs Qwen3.5 from a GGUF file, first on a simple CPU reference and then on Vulkan, with checkpoints and memory checks. Comparing it with llama.cpp is a separate spec.

Each step gives something that runs: a slow but complete library on the CPU, then the GPU, then checkpoints and memory limits. The CPU reference comes first, because the GPU backend is checked against it.

## Technical Context

**Language/Version**: Rust 1.99, edition 2024. Shaders in GLSL, compiled to SPIR-V ahead of time

**Primary Dependencies**: `ash` 0.38, `tokenizers` 0.23.2 (no default features, `fancy-regex`), `minijinja` 3 and `minijinja-contrib`, `half`, `bytemuck`, `rayon` (own pool only), `sysinfo` 0.40 (`system` feature only, to read free RAM), `thiserror` 2, `tracing`. All have permissive licences

**Storage**: none. Model files are read from a path given by the caller

**Testing**: `cargo test` with generated tiny models; correctness: tokens compared with Qwen's published tokenizer ([research R6](research.md#r6-text-handling)), each operation with known answers, and Vulkan with the CPU reference, using the tolerances in [research R4](research.md#r4-correctness-tolerances). The reference is not compared with llama.cpp in this feature (see Complexity Tracking); speed: Varangian's own tokens per second, as set out in [research R11](research.md#r11-speed-measurement)

**Target Platform**: Windows with an RTX 4070 SUPER for all GPU results. CI builds and runs the CPU tests on Windows and Linux

**Project Type**: library, with an example program and unpublished project tools

**Performance Goals**: under 1 second to the next reply after a 10,000-token prompt. Other speeds are recorded without a target

**Constraints**: 9B with a 16,384-token context under 8 GiB of GPU memory; no network; no panics on bad files; `unsafe` only in the Vulkan crate

**Scale/Scope**: one model family in two sizes, one tokenizer type, five tensor types, two backends, one request at a time

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

| Principle | How the plan meets it | Before research | After design |
|---|---|---|---|
| I. Narrow by Design | One family, one format, and only the five types found in the actual files. Memory mapping and a GPU allocator were dropped as not needed | Pass | Pass |
| II. Correct Before Fast | CPU reference before the Vulkan backend. Scores compared, tolerances set first, checkpoint test included. The comparison with llama.cpp is deferred | Deviation | Deviation, justified below |
| III. Measured, Not Claimed | Own speeds recorded in full and labelled as measurements. No speed claim is made. Speed changes show before and after | Pass | Pass |
| IV. A Good Guest | No network, globals or environment. Own thread pool. Cancelling between tokens and batches | Pass | Pass |
| V. Honest About Memory | Estimate and allocation share one calculation. Both backends refuse before loading weights: the GPU checks its own memory, the CPU checks RAM. Placement can be inspected | Pass | Pass |
| VI. One Seam per Kind | `Backend` and `ModelFamily` traits, with one shared test set for backends | Pass | Pass |
| VII. Untrusted Files | Header fully checked before use, tests with damaged files, ordinary reads instead of mapping | Pass | Pass |
| Technology constraints | No other engine in any crate or tool. Compiled shaders ship with source and a rebuild command. No weights in git | Pass | Pass |
| Quality gates | The three required commands run in CI. Hardware tests are ignored with a reason | Pass | Pass |

One deviation, justified in [Complexity Tracking](#complexity-tracking).

## Project Structure

### Documentation (this feature)

```text
specs/001-qwen-vulkan-poc/
├── spec.md
├── plan.md              # This file
├── research.md          # Decisions, versions and tolerances
├── data-model.md        # Values, rules and states
├── deferred-comparison.md  # Notes for the later llama.cpp spec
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
    ├── examples/chat.rs        # Shows the library in use, not a product
    └── tests/
xtask/                          # Unpublished: fetch, compare, bench, kernels, shaders
└── prompts/                    # Test texts and conversations
testkit/                        # Unpublished: tiny model generator, shared backend tests
├── reference/                  # Python scripts that work out known answers
└── expected/                   # Known answers and saved scores
docs/reports/                   # Results per topic, and the final report 001-poc.md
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
| 1. Setup | Workspace, licence, CI, pinned downloads | CI passes on the new workspace |
| 2. Groundwork | Errors, tensor types, unpacking, test texts | Unit tests pass |
| 3. CPU (Story 1) | File reader, tokenizer, template, graph, size calculation, CPU reference with its RAM check, sessions, public interface | Tokens are identical to Qwen's tokenizer, operation tests pass, and the 2B chats on the CPU |
| 4. GPU (Story 2) | Multiplication test, Vulkan backend, speed measurement | The GPU matches the reference, and the 9B chats on the GPU |
| 5. Checkpoints (Story 3) | Save and restore on both backends | Results match a full reread, and the next reply starts in under 1 second |
| 6. Memory (Story 4) | GPU limit, refusal, placement, checked estimate | The 9B runs under 8 GiB, the estimate is at most 10% too high, and both backends refuse a model that does not fit |
| 7. Report | Results and what is still unproven | `docs/reports/001-poc.md` is complete |

**Speed work is limited on purpose.** Phase 4 fixes large, clear losses that profiling shows. Fine tuning waits for the comparison, which shows how much is left to gain.

**What can overlap**: in phase 3, the tokenizer and template do not depend on the CPU backend. The size calculation is built in phase 3, where the CPU backend uses it to check RAM before loading. Phase 4 reuses it for GPU allocation. Phase 6 adds the GPU limit and refusal, and the accuracy check.

## Main risks

| Risk | Early sign | Response |
|---|---|---|
| Linear attention reads prompts slowly, because each head must take tokens in order | Profile in phase 4 | Work in parallel across heads and state rows (research R3) |
| The reference has a mistake that no test catches, and the GPU copies it | None: the text may still look fluent | Test each operation and each weight change against known answers now, and compare with llama.cpp in the next spec |
| Continuing takes longer than 1 second | Restore and prompt times in phase 5 | Reading the 500 new tokens is likely the largest part, so improve prompt speed first |
| Results hold for one GPU only | Known from the start | The report says so and claims nothing for other cards |

## Complexity Tracking

| Violation | Why needed | Simpler alternative rejected because |
|---|---|---|
| Principle II: the CPU reference is not compared with a pinned llama.cpp build in this feature | The maintainer decided to focus this feature on building and to do the comparison in its own spec | Doing it here was the original plan and was set aside on purpose. Leaving it out for good is not acceptable either, so the comparison must be done before another model family is added, a crate is published, or results are called correct or fast |
