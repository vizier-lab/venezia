# Tasks: PoC, Qwen3.5-9B on the GPU

**Input**: Design documents from `/specs/001-qwen-vulkan-poc/`

**Prerequisites**: [plan.md](plan.md), [spec.md](spec.md), [research.md](research.md), [data-model.md](data-model.md), [contracts/](contracts/), [quickstart.md](quickstart.md)

**Not here**: any comparison with llama.cpp. It gets its own spec, and the notes for it are in [deferred-comparison.md](deferred-comparison.md).

**Tests**: included, because the spec (FR-026, SC-008) and the constitution require them. Where a test task comes before its implementation, write it first and see it fail.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: can run in parallel with the neighbouring [P] tasks (different files, no dependency between them)
- **[Story]**: the user story in the spec, US1 to US4
- **(test machine)**: needs the RTX 4070 SUPER, the downloaded files, or both
- **R1 to R14** are sections of research.md. Do not cite task, spec or research ids in code comments

---

## Phase 1: Setup

**Purpose**: a workspace that builds, and pinned downloads

- [X] T001 Create the workspace in `Cargo.toml` with members `crates/varangian-core`, `crates/varangian-gguf`, `crates/varangian-cpu`, `crates/varangian-vulkan`, `crates/varangian-models`, `crates/varangian`, `xtask` and `testkit` (the last two with `publish = false`), each with a `Cargo.toml` and a `src/lib.rs` or `src/main.rs`. Set edition 2024, `rust-version = "1.99"`, licence, shared versions and shared dependency versions in the root. Give `crates/varangian` the features `cpu` (default) and `vulkan`
- [X] T002 [P] Add the MIT licence text in `LICENSE`
- [X] T003 [P] Add the `cargo xtask` alias in `.cargo/config.toml`, and ignore `target/` and the default data folder `.data/` in `.gitignore`
- [X] T004 [P] Add CI for Windows and Linux in `.github/workflows/ci.yml`: the three commands from the constitution, a clippy and test run with `--all-features`, and a step that fails if `cargo tree -p varangian --all-features` contains another inference engine or an HTTP client
- [X] T005 Write the pins in `xtask/pins.toml` (URL, size and SHA-256 of both model files and Qwen's `tokenizer.json`, from R2 and R6), and implement `cargo xtask fetch [--accept] [--data <folder>]` in `xtask/src/fetch.rs` with command parsing in `xtask/src/main.rs`. Without `--accept` it only lists

**Checkpoint**: CI passes on the new workspace

---

## Phase 2: Groundwork

**Purpose**: what more than one story needs

- [X] T006 [P] Define the library's `Error` type and `Result` in `crates/varangian-core/src/error.rs` with the kinds listed in `contracts/public-api.md`. No kind may carry prompt or reply text
- [X] T007 Define the tensor types F32, Q4_K, Q5_K, Q6_K and Q8_0 in `crates/varangian-core/src/dtype.rs`, with block sizes and overflow-safe byte-size calculation, and unit tests for overflow and partial blocks
- [X] T008 Implement unpacking of a row of each type to F32 in `crates/varangian-core/src/quant.rs`, crediting llama.cpp where a block layout comes from it, with unit tests on hand-computed blocks
- [X] T009 [P] Write the test texts and conversations in `xtask/prompts/`: short chat, multi-turn chat, code, non-English text, emoji, text with separate accent marks, and one prompt of at least 10,240 tokens. Use text we wrote or that is in the public domain

**Checkpoint**: shared types and test texts are ready

---

## Phase 3: User Story 1 - Get correct output from a local model file (Priority: P1) 🎯 MVP

**Goal**: the library can be added to a Rust project, load a model file and stream a reply from the CPU reference

**Independent Test**: on a machine without a GPU, `cargo test --workspace` and `cargo xtask compare tokens` pass, and the chat example answers on the 2B

### Test models and known answers

- [X] T010 [P] [US1] Write the tiny model generator in `testkit/src/tiny.rs`, from a fixed seed: a GGUF writer, and three `qwen35` models with a small vocabulary. One has F32 weights, one uses all five types, and one shares its input embedding as the output layer like the 2B. The first two have a separate output layer and twice as many value heads as key heads, like the 9B
- [X] T011 [P] [US1] Write a small NumPy script in `testkit/reference/operations.py` that calculates each operation in `contracts/backend.md` directly from the formulas in R3, and commit its small inputs and answers in `testkit/expected/operations/`. Include rotary positions from the three-part formula. Do not derive any answer from Varangian's own code
- [X] T012 [P] [US1] Render the test conversations with Jinja2 and the template from the model file, with thinking on and off, using `testkit/reference/template.py`, and commit the results in `testkit/expected/conversations/`

### File reading

- [X] T013 [P] [US1] Write damaged-file tests in `crates/varangian-gguf/tests/damaged.rs`: wrong magic or version, cut off at every section, huge counts and sizes, overflowing offsets, overlapping or misaligned tensors, duplicate names, deep nesting, invalid text, and random byte changes. Each must give an error without a panic or a large allocation
- [X] T014 [US1] Implement header reading and checking with ordinary file reads in `crates/varangian-gguf/src/reader.rs`, following the checks in R9
- [X] T015 [US1] Implement reading weights in pieces in `crates/varangian-gguf/src/weights.rs`, returning an error if the file became shorter

### Model description

- [X] T016 [US1] Define the graph and the operations from `contracts/backend.md` in `crates/varangian-core/src/graph.rs`, with shape checking
- [X] T017 [US1] Define the `Backend`, `Storage` and `Plan` traits, `Capabilities` and `MemoryInfo` in `crates/varangian-core/src/backend.rs`
- [X] T018 [US1] Implement the size calculation behind both the estimate and the allocation in `crates/varangian-core/src/memory.rs`, with tests against the 9B figures in R8
- [X] T019 [US1] Define the `ModelFamily` trait and the one list where families register in `crates/varangian-models/src/lib.rs`
- [X] T020 [P] [US1] Read and check the family's settings in `crates/varangian-models/src/qwen35/config.rs`
- [X] T021 [P] [US1] List the expected tensors and shapes in `crates/varangian-models/src/qwen35/tensors.rs`. Missing, unexpected or wrongly shaped tensors and unsupported types are errors that name the tensor
- [X] T022 [US1] Build the graph in `crates/varangian-models/src/qwen35/graph.rs` from R3, using the GGUF weight layout: `ssm_a` already negative, 1 already added to the normalization weights except the linear attention one, and value head `i` paired with key head `i mod key_heads`. Give each of the three changes its own test that fails if the change is missed

### CPU reference

- [X] T023 [US1] Write the shared backend test set in `testkit/src/ops.rs`, using the answers from T011 and, for backends other than the reference, the reference's own results: each operation and type, with one token, a partial batch, a full batch and a continued state
- [X] T024 [P] [US1] Implement embedding, matrix multiply, normalization, element-wise, view and row selection in `crates/varangian-cpu/src/ops/basic.rs` with plain loops
- [X] T025 [P] [US1] Implement rotary positions and causal attention with its F16 cache in `crates/varangian-cpu/src/ops/attention.rs`
- [X] T026 [P] [US1] Implement the causal convolution and the linear attention update, with their saved state, in `crates/varangian-cpu/src/ops/linear_attention.rs`
- [X] T027 [US1] Implement the CPU backend in `crates/varangian-cpu/src/lib.rs`: storage, plans, its own thread pool, the caller's memory limit, and the check against available RAM with `sysinfo`. Pass the shared test set, and give identical results for any thread count or batch size

### Text

- [X] T028 [P] [US1] Implement the `qwen35` tokenizer recipe in `crates/varangian/src/text/tokenizer.rs` as described in R6, chosen by the tokenizer name in the file. Refuse unknown names. Include tests on a small vocabulary for separate accents, special tokens and emoji
- [X] T029 [P] [US1] Implement the chat template in `crates/varangian/src/text/template.rs` with `minijinja`, including `stable_len` at the end of the last user message and refusal of control tokens in messages. Test it against the conversations from T012, and test that `stable_len` splits the text without changing the tokens
- [X] T030 [P] [US1] Implement greedy and seeded random choice with Qwen's recommended settings in `crates/varangian/src/sampling.rs`, with tests for repeatability and invalid values
- [X] T031 [P] [US1] Implement streaming of complete characters in `crates/varangian/src/text/stream.rs`, with tests for characters split across tokens and replies that end inside one

### Public interface

- [X] T032 [US1] Implement `ModelFile`, the CPU `Backend` constructor, `estimate` and `Model::load` with cancelling in `crates/varangian/src/model.rs`. Check memory before any weights are loaded
- [X] T033 [US1] Implement `Session` in `crates/varangian/src/session.rs`: reading in batches of up to 512 tokens, scores, `CancelToken`, context checks, and the Ready, Busy and Failed states from `data-model.md`
- [X] T034 [US1] Implement `generate` with text streaming and the four stop reasons in `crates/varangian/src/generation.rs`
- [X] T035 [US1] Write interface tests on the tiny models in `crates/varangian/tests/cpu.rs`: streaming, length limit, full context, empty and too-long prompts, cancelling while reading and generating, and refusal for too little RAM through the memory limit. Save the tiny models' scores in `testkit/expected/scores/` and fail if they change
- [X] T036 [US1] Write the example in `crates/varangian/examples/chat.rs` using only the public interface, with the options in `contracts/measurements.md` except those for Vulkan, checkpoints and the memory limit

### Real files

- [X] T037 [US1] Implement `cargo xtask compare tokens` in `xtask/src/compare.rs`: tokens against Qwen's `tokenizer.json`, and conversations against the examples from T012
- [X] T038 [US1] (test machine, needs the maintainer) Approve and run `cargo xtask fetch --accept` (about 7 GB)
- [X] T039 [US1] (test machine) Run `compare tokens`, then chat with the 2B on the CPU. Check that the 9B also loads and gives a short reply. Record both in `docs/reports/001-correctness.md`

**Checkpoint**: the library works end to end without a GPU

---

## Phase 4: User Story 2 - Chat at a usable speed on the GPU (Priority: P2)

**Goal**: the same results on the GPU, with measured speeds

**Independent Test**: `cargo xtask compare gpu` passes, `cargo xtask bench` records speeds, and the 9B chats on the GPU

### Choosing the multiplication

- [X] T040 [US2] (test machine, needs the maintainer) Install the Vulkan SDK, and record the `glslc` version in `xtask/pins.toml`
- [X] T041 [P] [US2] Implement device selection, capability reading (cooperative matrix sizes, 16-bit floats, memory budget, limits) and clear errors for missing features in `crates/varangian-vulkan/src/device.rs`. Load Vulkan at run time, so a program still starts without it
- [X] T042 [P] [US2] Implement `cargo xtask shaders [--check]` in `xtask/src/shaders.rs`: compile `crates/varangian-vulkan/shaders/*.comp` with `glslc`, and store the SPIR-V, source checksums and compiler version. `--check` must work without the Vulkan SDK. Add it to `.github/workflows/ci.yml`
- [X] T043 [P] [US2] Write the Q4_K matrix × vector shader in `crates/varangian-vulkan/shaders/mul_vec_q4k.comp`
- [X] T044 [P] [US2] Write the Q4_K matrix × matrix shader with shared memory in `crates/varangian-vulkan/shaders/mul_mat_q4k_shared.comp`
- [X] T045 [P] [US2] Write the Q4_K matrix × matrix shader with cooperative matrix in `crates/varangian-vulkan/shaders/mul_mat_q4k_coop.comp`
- [X] T046 [US2] Implement `cargo xtask kernels` in `xtask/src/kernels.rs`: run the three shaders on a generated 4,096 × 12,288 Q4_K matrix, check the results against the plain unpacking from T008, and time them with GPU timestamps
- [ ] T047 [US2] (test machine) Run it, and record the times, the rough ceilings and the chosen default path in `docs/reports/001-speed.md`

### Backend

- [X] T048 [US2] Implement large-block allocation, upload in pieces and read-back in `crates/varangian-vulkan/src/memory.rs`, using the size calculation from T018
- [X] T049 [US2] Implement pipelines and commands that are recorded once and reused, one submission per prompt batch or token, and lost-device errors in `crates/varangian-vulkan/src/plan.rs`
- [X] T050 [P] [US2] Extend the multiply shaders to Q5_K, Q6_K and Q8_0 through shared unpacking code in `crates/varangian-vulkan/shaders/unpack.glsl`
- [X] T051 [P] [US2] Write the embedding, normalization, element-wise and row-selection shaders in `crates/varangian-vulkan/shaders/basic_*.comp`
- [X] T052 [P] [US2] Write the rotary position and attention shaders in `crates/varangian-vulkan/shaders/attention_*.comp`
- [X] T053 [P] [US2] Write the convolution and linear attention shaders in `crates/varangian-vulkan/shaders/linear_attention_*.comp`, working on a few state rows per workgroup as described in R3
- [X] T054 [US2] Implement the `Backend` trait in `crates/varangian-vulkan/src/lib.rs`, choosing the shared-memory path when cooperative matrix is missing, and add an option for tests to force that path
- [X] T055 [US2] Run the shared test set on Vulkan in `crates/varangian-vulkan/tests/ops.rs`, with and without cooperative matrix, marked `#[ignore]` with the reason
- [X] T056 [US2] Add `Backend::vulkan` behind the `vulkan` feature in `crates/varangian/src/model.rs`, run the interface tests on it in `crates/varangian/tests/vulkan.rs` (ignored without a GPU), and add `--backend` to `crates/varangian/examples/chat.rs`

### Real files and speed

- [X] T057 [US2] Implement the score file format and the error measure from R4 in `xtask/src/scores.rs`, refusing comparisons with different checksums, with unit tests. Write the two limits in `xtask/tolerances.toml`, and add `compare gpu` to `xtask/src/compare.rs`
- [X] T058 [US2] (test machine) Run `compare gpu` on the 2B and then the 9B, and add the results to `docs/reports/001-correctness.md`
- [X] T059 [P] [US2] Add per-operation GPU timings, off by default, in `crates/varangian-vulkan/src/profile.rs`
- [ ] T060 [P] [US2] Implement `cargo xtask bench` in `xtask/src/bench.rs`: five runs of each case in R11, with median and spread, saved as the speed record in `contracts/measurements.md`
- [ ] T061 [US2] (test machine) Measure and profile the 9B, then fix only large, clear losses in `crates/varangian-vulkan/`, one change at a time. Keep a change only if it measurably helps and `compare gpu` still passes. Record before and after, and where the time goes, in `docs/reports/001-speed.md`

**Checkpoint**: the 9B chats on the GPU with the reference's results. Fine tuning waits for the comparison spec

---

## Phase 5: User Story 3 - Continue without rereading (Priority: P3)

**Goal**: the next reply after a 10,000-token prompt starts in under 1 second, with the same result

**Independent Test**: `cargo xtask compare checkpoint` passes, and the chat example shows the time to reply with and without checkpoints

- [X] T062 [US3] Write checkpoint tests in `crates/varangian/tests/checkpoint.rs`: identical scores to a full reread on the CPU, two branches from one checkpoint, restoring into another session, outliving its session, continuing after a cancelled reply, and refusal for another model, backend or too small a context
- [X] T063 [US3] Implement `Checkpoint`, `Session::checkpoint` and `Session::restore` in `crates/varangian/src/checkpoint.rs` as an independent copy in RAM with its identity and last scores (R7). Copy only the used part of the attention cache. A refused restore must leave the session unchanged
- [ ] T064 [US3] Make state copies to and from the GPU fast enough for the 1-second target in `crates/varangian-vulkan/src/memory.rs`, and run the checkpoint tests on Vulkan (ignored without a GPU)
- [X] T065 [US3] Save a checkpoint after each user message in `crates/varangian/examples/chat.rs`, add `--no-checkpoints`, and show how long each reply took to start
- [ ] T066 [US3] (test machine) Add `compare checkpoint` to `xtask/src/compare.rs` and run it on the 9B. Measure the time to reply after a 10,000-token prompt with 500 new tokens, and record both in `docs/reports/001-checkpoints.md`

**Checkpoint**: the main expected advantage for Vizier is measured

---

## Phase 6: User Story 4 - Know whether it fits before loading (Priority: P4)

**Goal**: the GPU backend refuses what does not fit, and its estimate is checked. The CPU backend already checks RAM (T027)

**Independent Test**: the 9B runs with a 16,384-token context under an 8 GiB limit, and is refused under 4 GiB before any weights are uploaded

- [ ] T067 [US4] Write refusal tests in `crates/varangian/tests/memory.rs` for both backends: the error states the need and what is available, nothing is uploaded, a second session that does not fit is refused, and dropping models, sessions and checkpoints releases their memory
- [ ] T068 [US4] Apply the caller's limit and the free budget from `VK_EXT_memory_budget` before allocating in `crates/varangian-vulkan/src/memory.rs`. Never fall back to system memory
- [X] T069 [P] [US4] Implement `Model::placement` in `crates/varangian/src/model.rs`
- [ ] T070 [US4] (test machine) Measure the driver overhead and set the stated allowance in `crates/varangian-vulkan/src/memory.rs`
- [X] T071 [US4] Add `--memory-limit-mib` to `crates/varangian/examples/chat.rs`, and print the estimate and the real use
- [ ] T072 [US4] (test machine) Run the checks in section 6 of `quickstart.md`, and record estimate, real use and room left on an 8 GB card in `docs/reports/001-memory.md`

**Checkpoint**: all stories work

---

## Phase 7: Report and finish

- [ ] T073 [P] Write doc comments with compiling examples for every public item in `crates/varangian/src/lib.rs` and the files it exports, including the note about accent marks, and turn on the `missing_docs` lint
- [ ] T074 [P] Write `README.md`: what it is, its PoC status, how to use it from source, and what has not been tested or proven
- [ ] T075 Check the host rules in `crates/`: no network, environment, global state, `println!`, `unwrap` or `expect` outside tests, no prompt text in logs, and a `// SAFETY:` comment on every `unsafe` block. Fix what is found
- [ ] T076 (test machine) Follow `specs/001-qwen-vulkan-poc/quickstart.md` from the start on a clean checkout of the final commit. Fix any step that does not work as written, and save the speed records in `docs/reports/data/`
- [ ] T077 (test machine) Repeat the speed run from the written commands alone, and record in `docs/reports/001-poc.md` whether the speeds are within 10%
- [ ] T078 Write `docs/reports/001-poc.md` with the seven parts listed in `contracts/measurements.md`. It must not claim that the results are proven correct or fast

---

## Dependencies & Execution Order

```text
Setup ──► Groundwork ──► US1 CPU ──► US2 GPU ──► US3 checkpoints ──► US4 memory ──► Report
```

- **US1** needs only Phases 1 and 2. The download (T038) is needed only for T039.
- **US2** needs the CPU reference (T027), and the public interface (T032 to T035) from T056 on. T040 to T047 can start right after Phase 2, beside US1.
- **US3** can be built and tested on the CPU after US1. T064 and T066 need US2.
- **US4** can start after T056. T069 needs only US1.
- **Report** needs every story.

### Parallel work

| Where | Tasks |
|---|---|
| Setup | T002, T003, T004 |
| Groundwork | T006 and T009, beside T007 and T008 |
| US1, test data | T010 to T013 |
| US1, CPU | T024 to T026, after T016 and T023 |
| US1, text | T028 to T031, beside the file and model work |
| US2, first shaders | T041 to T045 |
| US2, remaining shaders | T050 to T053 |
| US2, measuring | T059, T060 |
| Report | T073, T074 |

### Example: three people during US1

```text
Person A: T010, T013, T014, T015             test models and file reading
Person B: T011, T016 to T019, T023 to T027   graph and CPU reference
Person C: T012, T028 to T031                 text and choosing tokens
```

---

## Implementation Strategy

1. **First usable library (MVP)**: Phases 1 to 3. Slow, but complete, and it works without a GPU.
2. **The demo at a usable speed**: Phase 4.
3. **What makes it worth having**: Phases 5 and 6.
4. **Write it up**: Phase 7. The comparison with llama.cpp then follows in its own spec.

## Notes

- Commit after each task or small group, with a conventional commit message.
- A tolerance is changed only with an explanation of where the difference comes from.
- A pull request names the hardware it ran on, and what it did not run on.
