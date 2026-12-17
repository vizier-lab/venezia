# Feature Specification: PoC, Qwen3.5-9B on the GPU, correct and fast enough

**Feature Branch**: `001-qwen-vulkan-poc`

**Created**: 2026-12-17

**Status**: Draft

**Input**: User description: "let's kickstart the PoC of varangian (https://github.com/vizier-lab/varangian/issues/1), an initiative of Vizier (https://github.com/vizier-lab/vizier/issues/248). Basically an inference library that is available as Rust crates, to be used by Vizier in a later version."

## Overview

Varangian is a library that lets a Rust program run a language model on the user's own computer, with no separate server and no network. This proof of concept (PoC) finds out, with measurements, whether it is worth building further.

**The demo:** a small example program chats with Qwen3.5-9B on the GPU. It then answers a second message on a 10,000-token prompt without rereading that prompt.

**Finishing and passing are different.** The PoC is finished when every check has a measured result and a decision is written down. A missed target, with its cause explained, is a valid result.

| Term | Meaning |
|---|---|
| Token | A piece of text, often a word or part of one |
| Scores | The numbers a model gives every possible next token (logits) |
| Prompt reading | Taking in the conversation before the reply starts |
| Generation | Writing the reply |
| Checkpoint | A saved copy of the model's state at one point in the conversation |
| Baseline | One fixed build of llama.cpp, the engine Varangian is compared with |
| Reference | Varangian's own simple, slow CPU path, used to check the GPU path |

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Decide from evidence (Priority: P1)

The Varangian team wants to know whether to continue, change direction or stop. They need trustworthy baseline numbers, an early sign of whether the GPU approach can be fast, and a final report that leads to a decision.

**Why this priority**: The decision is the purpose of the PoC. The baseline is also needed by every other story, and the early speed test can show a dead end before most of the work is done.

**Independent Test**: With no engine built, run the baseline script and the GPU speed test on the test machine. Both produce numbers that can be repeated.

**Acceptance Scenarios**:

1. **Given** the test machine and the two model files, **When** someone runs the baseline script, **Then** it records the baseline's scores on the test prompts and its prompt reading and generation speeds, at short and long context.
2. **Given** one matrix multiplication on weights compressed as in the model file, **When** the speed test runs with and without the GPU's matrix hardware (cooperative matrix), **Then** both speeds are recorded, along with what they suggest about reaching the targets.
3. **Given** all checks have been measured, **When** the report is written, **Then** it shows each target beside its result and states one decision: continue, continue with changes, or stop and rethink.

---

### User Story 2 - Get correct output from a local model file (Priority: P2)

A developer adds Varangian to a Rust program, gives it a model file and a conversation, and receives the reply piece by piece. They can trust that the model is being run correctly, not just that the text reads well.

**Why this priority**: A wrong engine still writes fluent text, so speed means nothing until the output is proven correct. This story also creates the reference that the GPU path is checked against.

**Independent Test**: On a machine without a GPU, run the test prompts through the reference and compare the tokens with the model's published tokenizer, and the formatted conversations and scores with the baseline's.

**Acceptance Scenarios**:

1. **Given** the test texts and conversations, **When** Varangian formats them and splits them into tokens, **Then** the tokens are identical to those of the model's published tokenizer, and the formatted conversations are identical to the baseline's.
2. **Given** a test prompt, **When** the reference processes it, **Then** its scores match the baseline's within the stated tolerance.
3. **Given** a loaded model, **When** the developer asks for a reply, **Then** text arrives as it is generated and stops at the model's end marker or at the caller's length limit.
4. **Given** a reply in progress, **When** the developer cancels it, **Then** it stops before the next token and the program keeps running.
5. **Given** a damaged, cut-off or hostile model file, **When** the developer tries to load it, **Then** they receive an error that says what is wrong, and the program does not crash.

---

### User Story 3 - Chat at a usable speed on the GPU (Priority: P3)

A person chats with Qwen3.5-9B through the example program. Replies appear at a comfortable speed, and the results are as correct as the reference's.

**Why this priority**: This is the main unknown. The rest of the project depends on reaching a useful share of the baseline's speed.

**Independent Test**: Run the same model file and prompts on the GPU with Varangian and with the baseline, then compare speeds. Compare the GPU scores with the reference's.

**Acceptance Scenarios**:

1. **Given** the test prompts, **When** they run on the GPU, **Then** the scores match the reference's within the stated tolerance.
2. **Given** the same machine, model file and settings, **When** both engines are measured, **Then** Varangian's speeds are reported as ratios to the baseline, for prompt reading and generation separately.
3. **Given** a program that uses the reference, **When** the developer switches it to the GPU, **Then** only the choice of backend changes in their code.

---

### User Story 4 - Continue without rereading (Priority: P4)

A developer knows which part of a conversation will stay the same. They save a checkpoint there and continue from it later, so the next reply starts almost at once instead of after the whole prompt is read again.

**Why this priority**: This is the advantage Varangian expects to have for agent programs such as Vizier. It needs a correct and reasonably fast engine first.

**Independent Test**: Read a 10,000-token prompt, save a checkpoint and continue from it with a new message. Then process the same full text from the start, and compare the waiting times and the scores.

**Acceptance Scenarios**:

1. **Given** a checkpoint after a 10,000-token prompt, **When** a new message continues from it, **Then** the reply starts in under 1 second.
2. **Given** that same continuation, **When** the full text is processed from the start instead, **Then** the scores match within the stated tolerance.
3. **Given** one checkpoint, **When** two different messages each continue from it, **Then** neither affects the other or the checkpoint.

---

### User Story 5 - Know whether it fits before loading (Priority: P5)

A developer asks how much memory a model needs at a chosen context length. If it will not fit, loading is refused with a clear reason, so the computer does not become mysteriously slow.

**Why this priority**: Memory decides what runs at all on the 8 GB cards this project is for. It comes last because the test machine has 12 GB and can run the other stories without it.

**Independent Test**: On both backends, ask for estimates at several context lengths and memory limits, then compare them with the memory actually used and with which loads were refused.

**Acceptance Scenarios**:

1. **Given** a model file and a context length, **When** the developer asks for an estimate, **Then** they get the memory needed without loading the model.
2. **Given** a limit of 8 GB, **When** Qwen3.5-9B is loaded with a 16,000-token context, **Then** it runs and stays under the limit.
3. **Given** a limit or free memory that is too small, on the GPU or on the CPU, **When** the developer tries to load the model, **Then** loading fails with an error that states the memory needed and the memory available.
4. **Given** a loaded model, **When** the developer asks where its parts are stored, **Then** they can see what is in GPU memory and what is in system memory.

### Edge Cases

- **Another model, tokenizer or data type:** a valid file with an unsupported model family, tokenizer type or compressed type is refused before loading, and the error names it. The library never guesses a tokenizer, because wrong tokens can still produce text that looks fine.
- **No suitable GPU:** the GPU option returns an error that names what is missing. It never switches to the CPU without being asked.
- **No matrix hardware:** the GPU path still gives correct results, more slowly.
- **GPU lost or out of memory mid-reply:** the caller gets an error and the host program keeps running.
- **Full context:** when the conversation reaches the chosen context length, generation stops and says why. Older text is never dropped silently.
- **Empty prompt, or one longer than the context:** this is refused with an error before any processing.
- **Cancelling during prompt reading:** it stops without reading the rest of the prompt.
- **Continuing after a cancelled reply:** the model's state cannot be rewound, so the caller continues from what was already processed or from a checkpoint.
- **Checkpoint from another model or context setup:** this is refused with an error.
- **Text joined at a checkpoint:** splitting text in two can produce different tokens than the whole text does. The "same result" comparison uses the same tokens on both sides.
- **Characters split across tokens:** streamed text never contains a broken character, including for emoji and non-Latin scripts.

## Requirements *(mandatory)*

### Functional Requirements

**Evidence**

- **FR-001**: The project MUST fix one llama.cpp build and the exact model files as the baseline, identified well enough for someone else to obtain the same ones.
- **FR-002**: A script MUST measure the baseline's scores and speeds on the project's test prompts. The baseline MUST use its GPU path with its fast settings on, so the comparison is fair.
- **FR-003**: The GPU speed test MUST be run, with and without matrix hardware, before the GPU backend is built.
- **FR-004**: Every speed result MUST be a ratio to the baseline using the same machine, model file and settings. It MUST report prompt reading and generation separately, at short and long context.
- **FR-005**: The final report MUST give the results, the hardware and software versions, the commands used, what was not tested, and the decision.

**Model files**

- **FR-006**: The library MUST load the model files named in "Scope additions" from a path given by the caller.
- **FR-007**: The library MUST check everything it reads from a model file before using it. A damaged or hostile file MUST produce an error, never a crash.
- **FR-008**: The library MUST refuse unsupported model families, tokenizer types and data types before loading the weights, and name what is unsupported.

**Text and generation**

- **FR-009**: The library MUST split text into tokens exactly as the model's own published tokenizer does, using the steps that belong to the tokenizer type named in the model file. It MUST format conversations exactly as the baseline does with the template in the model file.
- **FR-010**: Callers MUST be able to receive the reply as it is generated, set a length limit, and learn why it stopped: end of reply, length limit, full context or cancellation.
- **FR-011**: Callers MUST be able to choose between always taking the highest-scoring token and random choice with a seed. On the same machine and setup, the same input and seed MUST give the same reply.
- **FR-012**: Callers MUST be able to cancel during prompt reading and during generation.

**Backends and correctness**

- **FR-013**: The library MUST provide a simple CPU backend as the reference and one GPU backend.
- **FR-014**: The reference MUST match the baseline, and the GPU backend MUST match the reference, within tolerances that are written down before the comparison is run. A tolerance MUST NOT be widened without explaining where the difference comes from.
- **FR-015**: Both backends MUST offer the same features through the same public interface. Adding or replacing a backend MUST NOT require changes to model code or to the public interface.

**Checkpoints**

- **FR-016**: Callers MUST be able to save a checkpoint at a point they choose, continue from it more than once, and release it.
- **FR-017**: Continuing from a checkpoint MUST give the same scores as processing the full text, within the stated tolerance.

**Memory**

- **FR-018**: Callers MUST be able to get a memory estimate for a model file and context length before loading, and to set a limit on the memory used: GPU memory for the GPU backend, and system RAM for the CPU backend.
- **FR-019**: Loading MUST fail if the model does not fit in the limit or in the free memory of the chosen backend: GPU memory for the GPU backend, and system RAM for the CPU backend. The error MUST state both the need and what is available. The library MUST NOT spill silently into slower memory.
- **FR-020**: Callers MUST be able to see where the model's parts are stored.
- **FR-021**: Releasing a model, conversation or checkpoint MUST free its memory.

**Behaviour inside a host program**

- **FR-022**: The library MUST NOT use the network, stop the host program, or read settings from anywhere but the caller. Its logs MUST NOT contain prompt or reply text.
- **FR-023**: The library MUST NOT depend on Vizier or use Vizier's concepts in its public interface.

**Delivery**

- **FR-024**: The result MUST be a set of Rust crates under the MIT licence that another Rust project can use from source, without llama.cpp or another inference engine inside.
- **FR-025**: The example chat program MUST use only the public interface.
- **FR-026**: Automated checks MUST run on every proposed change, with no GPU, network or downloaded model needed. Checks that do need them MUST be visibly marked as skipped.

### Scope additions

The constitution requires each new model family, format, data type, backend and public option to name who needs it now.

| Addition | What is included | Needed by |
|---|---|---|
| Model family | Qwen3.5, text only: the 2B for development, the 9B for the final results | The demo. It is also Vizier's first planned local model |
| File format | GGUF | Both test models are in this format |
| Tokenizer type | `qwen35` | Both test models name it |
| Compressed types | Only those found in the two Q4_K_M test files | Both test models |
| CPU backend | Simple and slow | Correctness checks (User Story 2) |
| GPU backend | Vulkan | The speed targets (User Story 3) |
| Memory limit | Set by the caller, on both backends | The 8 GB check, and tests of the refusal without a GPU (User Story 5) |
| Random choice with a seed | Only the settings the model's publisher recommends | The example chat |

### Key Entities

- **Model**: the weights and description loaded from one file. Several conversations can use it.
- **Session**: one conversation in progress, with its state and its context length.
- **Checkpoint**: a saved copy of a session's state at one point. It belongs to the model and setup it came from.
- **Memory estimate**: the memory needed for a model at a context length, split into weights, conversation state and working space.
- **Backend**: the part that does the calculations on one type of hardware.
- **Baseline record**: the baseline's scores and speeds, with the versions, files and settings that produced them.

## Success Criteria *(mandatory)*

### Measurable Outcomes

| ID | Check | Target |
|---|---|---|
| **SC-001** | Tokens and formatted conversations | Tokens identical to the model's published tokenizer, and formatted conversations identical to the baseline's, on every test text. Any token difference from the baseline is listed and explained |
| **SC-002** | Scores | Reference against baseline, and GPU against reference: within the stated tolerance at every compared position |
| **SC-003** | Generation speed, 9B | At least 0.7x of the baseline |
| **SC-004** | Prompt reading speed, 9B | At least 0.5x of the baseline |
| **SC-005** | Prompt reuse, 9B | After a 10,000-token prompt, the next reply starts in under 1 second when up to 500 tokens follow the checkpoint, with the same result as a full reread |
| **SC-006** | Memory, 9B | Runs with a 16,000-token context under a simulated 8 GB limit |
| **SC-007** | Estimate accuracy | Real GPU memory use is never above the estimate, and the estimate is at most 10% too high. On the CPU, the library never allocates more RAM than the estimate |
| **SC-008** | Bad model files | Every file in the damaged-file test set gives an error, with no crash |
| **SC-009** | Repeatability | Someone else can rerun the measurements on the test machine from the report alone and get ratios within 10% |
| **SC-010** | Decision | The report states one decision and the results behind it |

**How speed leads to a decision**

Speed counts only for a version that passes SC-001 and SC-002.

| Generation speed | What happens |
|---|---|
| 0.7x or more | Target met |
| 0.5x to just under 0.7x | Target missed. The report shows where the time goes, and the team decides |
| Under 0.5x after serious profiling | Stop and rethink, starting with building on [infr](https://github.com/kryptic-sh/infr) |

If prompt reading misses its target, the report explains why and the team decides.

## Assumptions

**Defaults chosen in this spec.** The issues do not settle these:

- **Speed targets are judged at short context,** as in section 5.2 of the Vizier issue. Long-context ratios are reported beside them but do not decide the result.
- **The 500-token limit in SC-005 is ours.** Text after a checkpoint still has to be read, so "under 1 second" needs a limit. It covers the new message and any earlier reply that follows the checkpoint.
- **The 10% figures in SC-007 and SC-009 are ours.**
- **Numeric tolerances are set during planning,** before any comparison is run.
- **The model's own tokenizer decides what is correct, not the baseline's.** The PoC issue asks for an exact match with llama.cpp, but llama.cpp skips a step that Qwen's tokenizer has: merging separate accent marks into one character. Score comparisons give both engines the same tokens, so they are not affected.
- **Test prompts** include a short chat, code, non-English text, text with separate accent marks and one prompt of at least 10,000 tokens. The long one may be checked against the reference on the 2B only, because the reference is slow.
- **Checkpoints stay in memory.** Saving them to disk is not included.

**Conditions**

- **Available as crates** means usable from source during the PoC. A crates.io release and a stable interface come later.
- **The PoC issue takes priority over the Vizier issue** where they differ. For example, the early speed test covers Vulkan only, without the CubeCL comparison.
- **The only test machine** is an RTX 4070 SUPER (12 GB) on Windows. Results say nothing certain about AMD, Intel, Linux or a real 8 GB card.
- **The 8 GB limit is simulated.** On a real 8 GB card, the desktop and other apps also use part of the memory, so the report states how much room is left.
- **Model files are downloaded by the person running the tests** and never stored in the repository.
- **One request runs at a time.**

**Not included:** the Vizier integration, tool-call grammars, image input, other model families including mixture-of-experts, other GPU backends, a fast CPU backend, an 8-bit conversation cache, speculative decoding and batching.
