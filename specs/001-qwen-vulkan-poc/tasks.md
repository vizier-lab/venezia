# Tasks: PoC, Qwen3.5-9B on the GPU, correct and fast enough

**Input**: Design documents from `/specs/001-qwen-vulkan-poc/`

**Prerequisites**: [plan.md](plan.md), [spec.md](spec.md), [research.md](research.md), [data-model.md](data-model.md), [contracts/](contracts/), [quickstart.md](quickstart.md)

**Tests**: included, because the spec (FR-026, SC-008) and the constitution require them. Where a test task comes before its implementation, write it first and see it fail.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: can run in parallel with the neighbouring [P] tasks (different files, no dependency between them)
- **[Story]**: the user story in the spec, US1 to US5
- **(test machine)**: needs the RTX 4070 SUPER, the downloaded files, or both
- **R1 to R14** are sections of research.md. Do not cite task, spec or research ids in code comments

---

## Phase 1: Setup

**Purpose**: a workspace that builds, and pinned downloads

- [ ] T001 Create the workspace in `Cargo.toml` with members `crates/varangian-core`, `crates/varangian-gguf`, `crates/varangian-cpu`, `crates/varangian-vulkan`, `crates/varangian-models`, `crates/varangian`, `xtask` and `testkit` (the last two with `publish = false`), each with a `Cargo.toml` and a `src/lib.rs` or `src/main.rs`. Set edition 2024, `rust-version = "1.99"`, licence, shared versions and shared dependency versions in the root. Give `crates/varangian` the features `cpu` (default) and `vulkan`
- [ ] T002 [P] Add the MIT licence text in `LICENSE`
- [ ] T003 [P] Add the `cargo xtask` alias in `.cargo/config.toml`, and ignore `target/` and the default data folder `.data/` in `.gitignore`
- [ ] T004 [P] Add CI for Windows and Linux in `.github/workflows/ci.yml`: the three commands from the constitution, a clippy and test run with `--all-features`, `cargo xtask shaders --check`, and a step that fails if `cargo tree -p varangian --all-features` contains another inference engine or an HTTP client
- [ ] T005 Write the pins in `xtask/pins.toml` (URL, size and SHA-256 of the baseline zip, both model files and Qwen's `tokenizer.json`, plus the llama.cpp commit, all from R1, R2 and R6), and implement `cargo xtask fetch [--accept] [--data <folder>]` in `xtask/src/fetch.rs` with command parsing in `xtask/src/main.rs`. Without `--accept` it only lists
- [ ] T006 (test machine, needs the maintainer) Install the Vulkan SDK, confirm Visual Studio's C++ compiler works, run `cargo xtask fetch --accept` (about 7 GB), and record the tool versions in `xtask/pins.toml`

**Checkpoint**: CI passes on the new workspace and the pinned files are present

---

## Phase 2: Foundational

**Purpose**: what more than one story needs

- [ ] T007 Define the library's `Error` type and `Result` in `crates/varangian-core/src/error.rs` with the kinds listed in `contracts/public-api.md`. No kind may carry prompt or reply text
- [ ] T008 Define the tensor types F32, Q4_K, Q5_K, Q6_K and Q8_0 in `crates/varangian-core/src/dtype.rs`, with block sizes and overflow-safe byte-size calculation, and unit tests for overflow and partial blocks
- [ ] T009 Implement unpacking of a row of each type to F32 in `crates/varangian-core/src/quant.rs`, crediting llama.cpp where a block layout comes from it, with unit tests on hand-computed blocks
- [ ] T010 [P] Write the test texts and conversations in `xtask/prompts/`: short chat, multi-turn chat, code, non-English text, emoji, text with separate accent marks, and one prompt of at least 10,240 tokens. Use text we wrote or that is in the public domain
- [ ] T011 Implement the score file format, the speed record and the error measure from R4 in `xtask/src/record.rs`, refusing comparisons with different checksums, with unit tests

**Checkpoint**: shared types and record formats are ready

---

## Phase 3: User Story 1 - Decide from evidence (Priority: P1) 🎯 MVP

**Goal**: trustworthy baseline numbers and an early answer on whether the GPU approach can be fast enough

**Independent Test**: with no engine built, `cargo xtask baseline scores`, `cargo xtask baseline speed` and `cargo xtask spike` each produce numbers that can be repeated

### Baseline

- [ ] T012 [US1] Write the score program in `xtask/baseline/CMakeLists.txt` and `xtask/baseline/scores.cpp`, built against the pinned llama.cpp commit. It takes a model, token ids and a backend (CPU or Vulkan), and writes F32 scores for the requested positions in the format from T011
- [ ] T013 [US1] Produce the expected prompts in `xtask/src/prompts.rs`: format conversations through the pinned `llama-server`'s `/apply-template` with thinking passed explicitly (on and off), then get token ids by loading Qwen's `tokenizer.json` with `tokenizers`
- [ ] T014 [US1] Implement `cargo xtask baseline scores` in `xtask/src/baseline.rs`: build the score program, run it on the token ids from T013 with the CPU and Vulkan backends, and compute the T1 limit by the rule in R4
- [ ] T015 [US1] Add `cargo xtask baseline speed` to `xtask/src/baseline.rs`, running `llama-bench` with the settings in R11, including the 2,048-token batch run, and saving a speed record
- [ ] T016 [US1] (test machine) Run both commands for the 2B and 9B. Save the speed records in `docs/reports/data/`, write all tolerances with the measured T1 in `xtask/tolerances.toml`, and add the T1 value to R4 in `specs/001-qwen-vulkan-poc/research.md`. If T1 reaches 0.05, investigate before continuing

### Early GPU speed test

- [ ] T017 [P] [US1] Implement device selection, capability reading (cooperative matrix sizes, 16-bit floats, memory budget, limits) and clear errors for missing features in `crates/varangian-vulkan/src/device.rs`. Load Vulkan at run time, so a program still starts without it
- [ ] T018 [P] [US1] Implement `cargo xtask shaders [--check]` in `xtask/src/shaders.rs`: compile `crates/varangian-vulkan/shaders/*.comp` with `glslc`, and store the SPIR-V, source checksums and compiler version. `--check` must work without the Vulkan SDK
- [ ] T019 [P] [US1] Write the Q4_K matrix × vector shader in `crates/varangian-vulkan/shaders/mul_vec_q4k.comp`
- [ ] T020 [P] [US1] Write the Q4_K matrix × matrix shader with shared memory in `crates/varangian-vulkan/shaders/mul_mat_q4k_shared.comp`
- [ ] T021 [P] [US1] Write the Q4_K matrix × matrix shader with cooperative matrix in `crates/varangian-vulkan/shaders/mul_mat_q4k_coop.comp`
- [ ] T022 [US1] Implement `cargo xtask spike` in `xtask/src/spike.rs`: run the three shaders on a generated 4,096 × 12,288 Q4_K matrix, check the results against the plain unpacking from T009, time them with GPU timestamps, and project the caps described in R12
- [ ] T023 [US1] (test machine) Run the speed test and write the results and the conclusion from the R12 table in `docs/reports/001-spike.md`

**Checkpoint, decision point 1**: if generation is still projected below 0.5x after improving the kernel, stop and discuss before Phase 5. The CPU work in Phase 4 does not depend on this result

---

## Phase 4: User Story 2 - Get correct output from a local model file (Priority: P2)

**Goal**: a Rust program loads a model file and gets a streamed reply from the CPU reference, with proven scores

**Independent Test**: on a machine without a GPU, `cargo xtask compare tokens`, `compare T0` and `compare T1` pass

### Test models

- [ ] T024 [US2] Write the tiny model generator in `testkit/src/tiny.rs`, from a fixed seed: a GGUF writer, and three `qwen35` models with a small vocabulary. One has F32 weights, one uses all five types, and one shares its input embedding as the output layer like the 2B. The first two have a separate output layer and twice as many value heads as key heads, like the 9B
- [ ] T025 [US2] (test machine) Generate the expected scores for the tiny models with the score program, and commit only the scores in `testkit/expected/`, with a command in `xtask/src/baseline.rs` to repeat it

### File reading

- [ ] T026 [P] [US2] Write damaged-file tests in `crates/varangian-gguf/tests/damaged.rs`: wrong magic or version, cut off at every section, huge counts and sizes, overflowing offsets, overlapping or misaligned tensors, duplicate names, deep nesting, invalid text, and random byte changes. Each must give an error without a panic or a large allocation
- [ ] T027 [US2] Implement header reading and checking with ordinary file reads in `crates/varangian-gguf/src/reader.rs`, following the checks in R9
- [ ] T028 [US2] Implement reading weights in pieces in `crates/varangian-gguf/src/weights.rs`, returning an error if the file became shorter

### Model description

- [ ] T029 [US2] Define the graph and the operations from `contracts/backend.md` in `crates/varangian-core/src/graph.rs`, with shape checking
- [ ] T030 [US2] Define the `Backend`, `Storage` and `Plan` traits, `Capabilities` and `MemoryInfo` in `crates/varangian-core/src/backend.rs`
- [ ] T031 [US2] Implement the size calculation behind both the estimate and the allocation in `crates/varangian-core/src/memory.rs`, with tests against the 9B figures in R8
- [ ] T032 [US2] Define the `ModelFamily` trait and the one list where families register in `crates/varangian-models/src/lib.rs`
- [ ] T033 [P] [US2] Read and check the family's settings in `crates/varangian-models/src/qwen35/config.rs`
- [ ] T034 [P] [US2] List the expected tensors and shapes in `crates/varangian-models/src/qwen35/tensors.rs`. Missing, unexpected or wrongly shaped tensors and unsupported types are errors that name the tensor
- [ ] T035 [US2] Build the graph in `crates/varangian-models/src/qwen35/graph.rs` from R3, using the GGUF weight layout: `ssm_a` already negative, 1 already added to the normalization weights, and value head `i` paired with key head `i mod key_heads`

### CPU reference

- [ ] T036 [US2] Write the shared backend test set in `testkit/src/ops.rs`: each operation and type, with one token, a partial batch, a full batch and a continued state
- [ ] T037 [P] [US2] Implement embedding, matrix multiply, normalization, element-wise, view and row selection in `crates/varangian-cpu/src/ops/basic.rs` with plain loops
- [ ] T038 [P] [US2] Implement rotary positions and causal attention with its F16 cache in `crates/varangian-cpu/src/ops/attention.rs`
- [ ] T039 [P] [US2] Implement the causal convolution and the linear attention update, with their saved state, in `crates/varangian-cpu/src/ops/linear_attention.rs`
- [ ] T040 [US2] Implement the CPU backend in `crates/varangian-cpu/src/lib.rs`: storage, plans, its own thread pool, the caller's memory limit, and the check against available RAM with `sysinfo`. Pass the shared test set, and give identical results for any thread count or batch size

### Text

- [ ] T041 [P] [US2] Implement the `qwen35` tokenizer recipe in `crates/varangian/src/text/tokenizer.rs` as described in R6, chosen by the tokenizer name in the file. Refuse unknown names. Include tests on a small vocabulary for separate accents, special tokens and emoji
- [ ] T042 [P] [US2] Implement the chat template in `crates/varangian/src/text/template.rs` with `minijinja`, including `stable_len` at the end of the last user message and refusal of control tokens in messages. Test that `stable_len` splits the text without changing the tokens, with thinking on and off
- [ ] T043 [P] [US2] Implement greedy and seeded random choice with Qwen's recommended settings in `crates/varangian/src/sampling.rs`, with tests for repeatability and invalid values
- [ ] T044 [P] [US2] Implement streaming of complete characters in `crates/varangian/src/text/stream.rs`, with tests for characters split across tokens and replies that end inside one

### Public interface

- [ ] T045 [US2] Implement `ModelFile`, the `Backend` constructors, `estimate` and `Model::load` with cancelling in `crates/varangian/src/model.rs`. Check memory before any weights are loaded
- [ ] T046 [US2] Implement `Session` in `crates/varangian/src/session.rs`: reading in batches of up to 512 tokens, scores, `CancelToken`, context checks, and the Ready, Busy and Failed states from `data-model.md`
- [ ] T047 [US2] Implement `generate` with text streaming and the four stop reasons in `crates/varangian/src/generation.rs`
- [ ] T048 [US2] Write interface tests on the tiny models in `crates/varangian/tests/cpu.rs`: T0 against `testkit/expected/`, streaming, length limit, full context, empty and too-long prompts, cancelling while reading and generating, and refusal for too little RAM through the memory limit
- [ ] T049 [US2] Write the example in `crates/varangian/examples/chat.rs` using only the public interface, with the options in `contracts/measurements.md` except those for Vulkan and checkpoints

### Proof on real files

- [ ] T050 [US2] Implement `cargo xtask compare tokens`, `compare T0` and `compare T1` in `xtask/src/compare.rs`. Print the worst position and how often the top token agrees. Token differences from llama.cpp pass only if they come from text that the NFC step changes
- [ ] T051 [US2] (test machine) Run all three on the 2B, then on the 9B, and record the results in `docs/reports/001-correctness.md`. If one fails, compare layer by layer with llama.cpp's debug output on the tiny model

**Checkpoint**: the reference is proven, and a Rust program can use Varangian without a GPU

---

## Phase 5: User Story 3 - Chat at a usable speed on the GPU (Priority: P3)

**Goal**: the same results on the GPU, at 0.7x of the baseline for generation and 0.5x for prompt reading

**Independent Test**: `cargo xtask compare T2` passes and `cargo xtask bench` reports ratios

### Backend

- [ ] T052 [US3] Implement large-block allocation, upload in pieces and read-back in `crates/varangian-vulkan/src/memory.rs`, using the size calculation from T031
- [ ] T053 [US3] Implement pipelines and commands that are recorded once and reused, one submission per prompt batch or token, and lost-device errors in `crates/varangian-vulkan/src/plan.rs`
- [ ] T054 [P] [US3] Extend the multiply shaders from T019 to T021 to Q5_K, Q6_K and Q8_0 through shared unpacking code in `crates/varangian-vulkan/shaders/unpack.glsl`
- [ ] T055 [P] [US3] Write the embedding, normalization, element-wise and row-selection shaders in `crates/varangian-vulkan/shaders/basic_*.comp`
- [ ] T056 [P] [US3] Write the rotary position and attention shaders in `crates/varangian-vulkan/shaders/attention_*.comp`
- [ ] T057 [P] [US3] Write the convolution and linear attention shaders in `crates/varangian-vulkan/shaders/linear_attention_*.comp`, working on a few state rows per workgroup as described in R3
- [ ] T058 [US3] Implement the `Backend` trait in `crates/varangian-vulkan/src/lib.rs`, choosing the shared-memory path when cooperative matrix is missing, and add an option for tests to force that path
- [ ] T059 [US3] Run the shared test set on Vulkan in `crates/varangian-vulkan/tests/ops.rs`, with and without cooperative matrix, marked `#[ignore]` with the reason
- [ ] T060 [US3] Add `Backend::vulkan` behind the `vulkan` feature in `crates/varangian/src/model.rs`, run the interface tests on it in `crates/varangian/tests/vulkan.rs` (ignored without a GPU), and add `--backend` to `crates/varangian/examples/chat.rs`
- [ ] T061 [US3] (test machine) Add `compare T2` to `xtask/src/compare.rs`, run it on the 2B and then the 9B, and add the results to `docs/reports/001-correctness.md`

### Speed

- [ ] T062 [US3] Implement `cargo xtask bench` in `xtask/src/bench.rs`: alternate the two engines five times, and report medians, spread and ratios for the four cases in R11
- [ ] T063 [P] [US3] Add per-operation GPU timings, off by default, in `crates/varangian-vulkan/src/profile.rs`
- [ ] T064 [US3] (test machine) Measure the 9B and profile it, and record where the time goes in `docs/reports/001-speed.md`
- [ ] T065 [US3] (test machine) Improve the largest cost first, one change at a time, in `crates/varangian-vulkan/`, until the targets are met or the gap is explained. Keep a change only if it measurably helps and T2 still passes. Record before and after in `docs/reports/001-speed.md`

**Checkpoint, decision point 2**: if generation stays under 0.5x after serious profiling, stop and rethink, starting with infr. Go straight to the report in Phase 8

---

## Phase 6: User Story 4 - Continue without rereading (Priority: P4)

**Goal**: the next reply after a 10,000-token prompt starts in under 1 second, with the same result

**Independent Test**: `cargo xtask compare T3` passes, and the chat example shows the time to reply with and without checkpoints

- [ ] T066 [US4] Write checkpoint tests in `crates/varangian/tests/checkpoint.rs`: identical scores to a full reread on the CPU, two branches from one checkpoint, restoring into another session, outliving its session, continuing after a cancelled reply, and refusal for another model, backend or too small a context
- [ ] T067 [US4] Implement `Checkpoint`, `Session::checkpoint` and `Session::restore` in `crates/varangian/src/checkpoint.rs` as an independent copy in RAM with its identity and last scores (R7). Copy only the used part of the attention cache. A refused restore must leave the session unchanged
- [ ] T068 [US4] Make state copies to and from the GPU fast enough for the 1-second target in `crates/varangian-vulkan/src/memory.rs`, and run the checkpoint tests on Vulkan (ignored without a GPU)
- [ ] T069 [US4] Save a checkpoint after each user message in `crates/varangian/examples/chat.rs`, add `--no-checkpoints`, and show how long each reply took to start
- [ ] T070 [US4] (test machine) Add `compare T3` to `xtask/src/compare.rs` and run it on the 9B. Measure the time to reply after a 10,000-token prompt with 500 new tokens, and record both in `docs/reports/001-checkpoints.md`

**Checkpoint**: the main expected advantage for Vizier is measured

---

## Phase 7: User Story 5 - Know whether it fits before loading (Priority: P5)

**Goal**: the GPU backend refuses what does not fit, and its estimate is proven. The CPU backend already checks RAM (T040)

**Independent Test**: the 9B runs with a 16,384-token context under an 8 GiB limit, and is refused under 4 GiB before any weights are uploaded

- [ ] T071 [US5] Write refusal tests in `crates/varangian/tests/memory.rs` for both backends: the error states the need and what is available, nothing is uploaded, a second session that does not fit is refused, and dropping models, sessions and checkpoints releases their memory
- [ ] T072 [US5] Apply the caller's limit and the free budget from `VK_EXT_memory_budget` before allocating in `crates/varangian-vulkan/src/memory.rs`. Never fall back to system memory
- [ ] T073 [P] [US5] Implement `Model::placement` in `crates/varangian/src/model.rs`
- [ ] T074 [US5] (test machine) Measure the driver overhead and set the stated allowance in `crates/varangian-vulkan/src/memory.rs`
- [ ] T075 [US5] Add `--memory-limit-mib` to `crates/varangian/examples/chat.rs`, and print the estimate and the real use
- [ ] T076 [US5] (test machine) Run the checks in section 6 of `quickstart.md`, and record estimate, real use and room left on an 8 GB card in `docs/reports/001-memory.md`

**Checkpoint**: all stories work

---

## Phase 8: Report and finish

**Purpose**: the decision, and a clean result

- [ ] T077 [P] Write doc comments with compiling examples for every public item in `crates/varangian/src/lib.rs` and the files it exports, including the note about accent marks, and turn on the `missing_docs` lint
- [ ] T078 [P] Write `README.md`: what it is, its PoC status, how to use it from source, and what has not been tested
- [ ] T079 Check the host rules in `crates/`: no network, environment, global state, `println!`, `unwrap` or `expect` outside tests, no prompt text in logs, and a `// SAFETY:` comment on every `unsafe` block. Fix what is found
- [ ] T080 (test machine) Follow `quickstart.md` from the start on a clean checkout, and fix any step that does not work as written
- [ ] T081 (test machine) Run the final measurements on the final commit with `cargo xtask compare` and `cargo xtask bench`, and save the records in `docs/reports/data/`
- [ ] T082 (test machine) Repeat the speed run from the written commands alone, and confirm that the ratios are within 10% in `docs/reports/001-poc.md`
- [ ] T083 Write `docs/reports/001-poc.md` with the seven parts listed in `contracts/measurements.md`, ending in one decision made by the team

---

## Dependencies & Execution Order

```text
Setup ──► Foundational ──► US1 evidence ──► decision 1 ──┐
                │              │                         ▼
                │              └─ baseline ──► US2 ──► US3 ──► decision 2 ──► US4 ──► US5 ──► Report
                └─ most of US2 can start here ┘                    │                            ▲
                                                                   └────────── if stopped ──────┘
```

- **US1** needs only Phases 1 and 2.
- **US2** can start beside US1. Only T025, T050 and T051 need the baseline (T012 to T016).
- **US3** needs the proven reference (T051) and decision 1.
- **US4** can be built and tested on the CPU after US2. T068 and T070 need US3.
- **US5** can start after T060. T073 needs only US2.
- **Report** needs every story, or an early stop. If the work stops early, T081 to T083 cover what was built.

These stories build on each other more than usual, because correctness must come before speed. Each one can still be tested by itself at its checkpoint.

### Parallel work

| Where | Tasks |
|---|---|
| Setup | T002, T003, T004 |
| US1 | T017 to T021, beside the baseline work in T012 to T015 |
| US2, text | T041 to T044, beside the file and model work |
| US2, CPU | T037 to T039, after T029 and T036 |
| US3, shaders | T054 to T057 |
| Report | T077, T078 |

### Example: three people during US2

```text
Person A: T026, T027, T028   file reading
Person B: T029 to T032, then T036 to T040   graph and CPU reference
Person C: T041, T042, T043, T044   text and choosing tokens
```

---

## Implementation Strategy

1. **First result (MVP)**: Phases 1 to 3. There is no engine yet, but there is a fair baseline and an early answer on GPU speed, before most of the work is spent.
2. **First usable library**: Phase 4. Correct, slow, and works without a GPU.
3. **The main question**: Phase 5, ending in decision 2.
4. **What makes it worth having**: Phases 6 and 7.
5. **The decision**: Phase 8.

## Notes

- Commit after each task or small group, with a conventional commit message.
- A tolerance is changed only with an explanation of where the difference comes from.
- A pull request names the hardware it ran on, and what it did not run on.
