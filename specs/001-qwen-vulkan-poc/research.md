# Research: PoC, Qwen3.5-9B on the GPU

**Date**: 2026-12-17 | **Plan**: [plan.md](plan.md)

Facts marked *read* come from the named source. Facts marked *measured* were observed on the test machine. *Estimate* means arithmetic that has not been tested.

## Findings that change the work

1. **Both test files contain Q5_K weights.** The Vizier issue lists Q4_K, Q6_K, Q8_0 and F16. The files actually use F32, Q4_K, Q5_K, Q6_K and Q8_0, and no F16 (R2).
2. **The 2B does not test everything the 9B needs.** It reuses the input embedding as its output layer, and its linear attention has equal key and value head counts. The 9B does neither (R2).
3. **The converter changes some weights.** Following the official model code alone would give wrong results with GGUF files (R3).
4. **Qwen's template changes the prompt after a reply, even with thinking off.** The safe place for a checkpoint is the end of the last user message (R7).
5. **llama.cpp and Qwen's own tokenizer treat some accented text differently.** We follow Qwen's, because it is the tokenizer published with the model (R6).

## R1. Comparison with llama.cpp

**Decision**: not part of this spec. The pinned version, the score and speed methods and the tolerances already worked out are in [deferred-comparison.md](deferred-comparison.md).

**Rationale**: the maintainer wants this spec to focus on building. The consequence is stated in the spec: without the comparison, the reference is tested but not independently proven.

## R2. Model files

**Decision**: the Unsloth Q4_K_M files, fixed by revision and checksum.

| | Qwen3.5-2B | Qwen3.5-9B |
|---|---|---|
| Repository | `unsloth/Qwen3.5-2B-GGUF` | `unsloth/Qwen3.5-9B-GGUF` |
| Revision | `f6d5376be1edb4d416d56da11e5397a961aca8ae` | `3885219b6810b007914f3a7950a8d1b469d598a5` |
| Size in bytes | 1,280,835,840 | 5,680,522,464 |
| SHA-256 | `aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223` | `03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8` |
| Layers (full attention) | 24 (6) | 32 (8) |
| Width / feed-forward | 2,048 / 6,144 | 4,096 / 12,288 |
| Attention heads (key/value) | 8 (2) | 16 (4) |
| Linear attention heads, key / value | 16 / 16 | 16 / 32 |
| Output layer | Shares the input embedding | Separate, Q6_K |
| Tensor types | F32 133, Q4_K 98, Q5_K 36, Q8_0 36, Q6_K 17 | F32 177, Q4_K 132, Q5_K 48, Q8_0 48, Q6_K 22 |

The layout was *read* from the two file headers, and the sizes and checksums from Hugging Face. Neither file contains image or speculative-decoding tensors. The chat templates are identical.

**Consequence**: the generated tiny test model must have a separate output layer and twice as many value heads as key heads, so this path is tested before the 9B.

**Alternatives considered**: bartowski's 9B file is 0.5 GB larger for the same Q4_K_M label, which leaves less room on 8 GB.

## R3. Model calculations

**Decision**: calculate what the official Qwen3.5 code in Hugging Face Transformers calculates, using the weight layout that llama.cpp's converter writes. The two were compared on 2026-12-17 and their text calculations match. If they ever differ, the official code decides and the difference is recorded.

| Source | Used for | Files | Version | Licence |
|---|---|---|---|---|
| Transformers | What to calculate | `models/qwen3_5/modeling_qwen3_5.py` | Commit `6829bfa6a398c5c0cfab26a4f652586c2a2641c2` | Apache-2.0 |
| llama.cpp | How the file stores the weights, and a second description of the calculations. Read only, never run here | `conversion/qwen.py`, `src/models/qwen35.cpp`, `src/models/delta-net-base.cpp`, `ggml/src/ggml-cpu/ops.cpp` | Build `b13368`, commit `7b923e60af99239b876f33c192b736623ab573cf` | MIT |

The comparison was made by reading the code (*read*), not by running the official version. We write our own code. Any adapted code credits its source beside it and keeps the licence notice.

**Rationale**: a GGUF file holds weights and settings, but not the calculations. The official code is the authority on those, as with the tokenizer (R6). It is not enough alone, because the converter changes some weights:

| Weight | Official model | GGUF file | If missed |
|---|---|---|---|
| Linear attention decay (`A_log`, stored as `ssm_a`) | Logarithm of a positive value | `-exp(A_log)`, ready to use | Wrong decay |
| Normalization weights, except the one inside linear attention | Stored without the 1 that the code adds | 1 already added | 1 added twice |
| Linear attention value heads, in every weight that has them | Grouped by key head: heads 0 and 1 use key head 0 | Reordered: heads 0 and 16 use key head 0 | Values paired with the wrong keys |

The reordering happens only when the head counts differ, so it affects the 9B and not the 2B. The tiny test model uses the same head layout as the 9B, so it covers this (R2).

**Alternatives considered**: llama.cpp alone (a mistake in it would be copied without anyone noticing); the official code alone (wrong results with GGUF weights).

Every layer is: normalize, attention, add, normalize, feed-forward, add. Every fourth layer uses full attention and the others use gated linear attention. A final normalization and the output layer follow.

**Full attention**: the query projection is twice as wide and also carries a gate. Query and key are normalized per head, and the first 64 of 256 dimensions get a rotary position (base 10,000,000). The result is multiplied by the sigmoid of the gate before the output projection. The published position scheme has three parts, for images. For text all three are equal, so it reduces to ordinary rotary positions. A unit test checks this against the three-part formula.

**Linear attention**, per token and per value head, with state `M` (128 × 128), key `k`, query `q` and value `v`:

```text
q, k, v  = split(silu(causal_conv4(project(x))))      conv state: last 3 inputs
q, k     = q / sqrt(sum(q²) + eps), k / sqrt(sum(k²) + eps)
beta     = sigmoid(project_beta(x))
decay    = exp(ssm_a * softplus(project_alpha(x) + ssm_dt))
M        = M * decay
delta[j] = (v[j] - dot(M[j], k)) * beta
M[j]     = M[j] + delta[j] * k
out[j]   = dot(M[j], q) / sqrt(128)
result   = project_out(rms_norm(out) * silu(project_gate(x)))
```

With the GGUF layout, value head `i` uses key head `i mod key_heads`, and `ssm_a` is already negative.

**Useful property**: each row of `M` is updated without reading the other rows. One head's state is 64 KiB, but this GPU offers only 48 KiB of shared memory per workgroup (*measured*). A shader can still process a few rows per workgroup, in parallel across rows and heads.

**State that cannot be rewound**: `M` and the convolution inputs. They take 50.2 MiB for the 9B and 19.3 MiB for the 2B (*estimate* from the shapes).

## R4. Correctness tolerances

**Decision**: compare raw scores position by position, with one measure. Subtract each vector's mean, then:

```text
error = ‖ours − theirs‖ / ‖theirs‖
```

| Name | Comparison | Limit at every compared position |
|---|---|---|
| GPU | GPU against the reference | 0.01 |
| Checkpoint | Continuing from a checkpoint against a full reread, same backend | CPU: identical. GPU: 0.005 |

Reports also show how often the top-scoring token agrees. That is information, not a pass mark, because near-ties can flip.

**How the reference itself is tested**: each operation is checked against small examples with answers worked out separately from the formulas in R3, and the three weight changes have their own tests. The scores of the tiny models are also saved, so that a later change cannot alter them unnoticed. Saved scores show that nothing changed, not that they are right.

**Status**: both limits are our starting values, not measured ones. Under the constitution, they can only be loosened with an explanation of where the difference comes from.

**Compared positions**: all positions for prompts up to 512 tokens, and the last 64 for the long prompt. The long prompt is compared on the 2B only, because the reference is slow.

**Alternatives considered**: judging generated text (forbidden by the constitution).

## R5. GPU approach

**Decision**: Vulkan 1.3 through `ash` 0.38, with our own GLSL shaders compiled ahead of time. The compiled files are committed.

| Topic | Choice |
|---|---|
| Matrix hardware | `VK_KHR_cooperative_matrix`, using a size the driver reports. A shared-memory version is the fallback |
| Two multiply paths | Matrix × matrix for reading prompts, matrix × vector for generation |
| Compressed weights | Unpacked inside the shader. They are uploaded as stored in the file |
| Number formats | F16 for the attention cache, F32 for everything else. Matrix hardware only takes F16, so each number is split into its F16 value and the rest. With plain F16, the 9B was outside the limit of R4 at a few positions ([report](../../docs/reports/001-correctness.md)) |
| Prompt batches | Up to 512 tokens |
| Submission | One per generated token. Commands are recorded once and reused, with positions and counts read from a small buffer |
| Choosing the token | On the CPU. The scores are about 1 MB per token. Move it to the GPU only if profiling shows a need |

*Measured* on the test machine: RTX 4070 SUPER, driver 617.42, Vulkan 1.4, cooperative matrix, 16-bit floats, memory budget reporting, 256 bytes of push constants and fixed 32-wide subgroups.

**Rationale**: `ash` 0.38 includes both extensions we need (*read*, crate source). The matrix × vector path does not need matrix hardware, because generation is mostly limited by memory speed.

**Left for later**: NVIDIA's own extension, `VK_NV_cooperative_matrix2`, may be faster, but `ash` 0.38 does not include it. We start with the cross-vendor one.

**Windows limit**: a GPU job that runs for about 2 seconds can trigger a driver reset. Work is submitted per prompt batch, which also gives regular points for cancelling.

**Alternatives considered**: CubeCL and `wgpu` (the PoC issue settles on Vulkan); compiling shaders in `build.rs` (every user would need the Vulkan SDK or a C++ compiler).

## R6. Text handling

**Decision**: `tokenizers` 0.23.2 without default features, with `fancy-regex`, built from the vocabulary and merges in the model file. `minijinja` 3 with the Python-style string methods from `minijinja-contrib`, which the template needs (`startswith`, `split`, `lstrip`).

**The model's published tokenizer is the authority.** For Qwen3.5 that is `tokenizer.json`, which is the same file for the 2B and the 9B:

| | |
|---|---|
| Source | `Qwen/Qwen3.5-9B`, revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a` |
| SHA-256 | `5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42` |

**Where the parts come from**:

| Part | Source |
|---|---|
| Vocabulary, merges, special tokens, chat template | The model file |
| The steps around them: cleaning up, splitting, byte handling | A recipe in our code, chosen by `tokenizer.ggml.model` and `tokenizer.ggml.pre` |

The recipe has to be in our code because these GGUF files name the tokenizer but do not describe its steps. It belongs to the tokenizer type, not to the model family or size.

**The `qwen35` recipe**: NFC normalization, then the split pattern from `tokenizer.json`, then byte-level BPE. No start token is added.

- **Same vocabulary**: all 248,070 tokens in `tokenizer.json` have the same ids in both model files, and the merges are identical (*measured*). The files add 7 audio control tokens and 243 unused placeholders.
- **Difference from llama.cpp**: llama.cpp has no NFC step for this model (*read*). It affects only text that NFC changes, such as "e" followed by a separate accent mark. This matters for the later comparison. A comment in llama.cpp's code plans to apply this step more widely, based on a flag in the model file. Our two files do not have that flag.
- **Side effect**: the model sees the merged form, so it may write back a name that is not byte-for-byte what the caller gave. The public documentation says so.
- **One recipe, no plugin system**: the PoC has one recipe in one module. An unknown tokenizer name is refused. A shared structure is added when a second recipe needs it.
- **Why not one global set of steps**: Gemma 4 replaces spaces with `▁`, does no NFC, barely splits the text, uses special tokens for unknown bytes and needs a start token (*read*, its `tokenizer.json` and GGUF header). Qwen's steps would give it wrong tokens.

**How it is checked**: expected tokens come from loading Qwen's `tokenizer.json` itself. Our recipe uses the same library, so this checks the recipe and the vocabulary from the model file, not the library.

**Formatted conversations** are checked against examples rendered once with Jinja2, the original implementation of the template language, and then committed.

**Other choices**:

- **Control tokens in messages**: the template produces one string, so a literal `<|im_end|>` typed by a user would look like a real marker. Message content that contains a control token is refused with an error.
- **Thinking**: the template in both model files treats an unset `enable_thinking` as off, while Qwen's own 9B template treats it as on (*read*). The caller always passes it explicitly, so this difference has no effect.

**Rationale**: version 1.0.0 of `tokenizers` came out two days ago, and its documentation describes loading from `tokenizer.json`, which a GGUF file does not contain. The 0.23 builder takes the vocabulary directly. The choice stays inside one module.

**Alternatives considered**: matching llama.cpp's tokens exactly, as the PoC issue says (it skips a step the model's publisher specifies); `tokenizers` 1.0 (revisit once settled); writing our own tokenizer (against "borrow solved problems").

## R7. Checkpoints

**Decision**: a checkpoint is an independent copy in system RAM. It holds the attention cache up to its position, the linear attention state, the convolution inputs, the last scores, the token position and an identifier of the model and setup. It can be restored into any session with the same model and setup.

**Where to save**: at the end of the last user message, before the assistant marker. That marker is followed by a thinking block, which the template leaves out of earlier replies. With thinking off the block is empty, and it is left out too (*read*, template). Any later point would not match the next prompt.

```text
first prompt:  [system][user 1]│[assistant marker, thinking block] → reply
                               └ checkpoint
next prompt:   [system][user 1]│[reply without thinking][user 2][assistant marker, thinking block]
                               └ restore, then read only what follows (up to 500 tokens for SC-005)
```

The next piece starts with a special token, so splitting the text here gives the same tokens as the whole text.

**Cost** (*estimate*): 32 KiB per token plus 50.2 MiB for the 9B, so about 363 MiB at 10,000 tokens.

**Alternatives considered**: leave the attention cache in place and save only the rest. That is about seven times smaller, but starting a second branch would invalidate later checkpoints, and it could not serve a new conversation. It remains an option if RAM use becomes a problem.

## R8. Memory

**Decision**: everything is allocated when a model or session is created, in a few large blocks that we divide ourselves. The estimate uses the same size calculation as the allocation.

*Estimate* for the 9B with a 16,384-token context, all on the GPU:

| Part | GiB |
|---|---|
| Weights (file size, an upper bound) | 5.29 |
| Attention cache, F16 | 0.50 |
| Linear attention state | 0.05 |
| Working space and driver overhead, assumed | 0.50 |
| **Total** | **6.34** |

This leaves about 1.7 GiB under the limit. In this plan, "8 GB" means 8 GiB (8,192 MiB).

- **Before loading**, the need is compared with the caller's limit and with the free budget from `VK_EXT_memory_budget`. The smaller one counts.
- **Only GPU memory is used for GPU tensors.** There is no automatic fallback to system memory.
- **SC-007 is checked** by comparing the estimate with the increase in reported memory use. Driver overhead is measured first, then added to the estimate as a stated allowance.

**On the CPU backend**, the same rules apply to system RAM:

- The need is compared with the caller's limit and with the RAM that is available now, and the smaller one counts. RAM that the system can free at once, such as file cache, counts as available. Swap space does not.
- Available RAM is read with `sysinfo`, using only its `system` feature. It is MIT-licensed and keeps `unsafe` system calls out of our code.
- The 9B with a 16,384-token context needs about 5.8 GiB plus working space (*estimate*).
- The tokenizer and the file's header are in RAM too, so they are part of the estimate and of the limit. The PoC first left them out, and used 97 MiB too much ([report](../../docs/reports/001-memory.md)).
- The check is a snapshot. Another program can still take the memory afterwards, so a failed allocation also returns an error.

**Alternatives considered**: `gpu-allocator` (solves changing allocations, which we do not have); keeping the input embedding in RAM (saves 0.53 GiB but is not needed to fit); calling the operating system directly for free RAM (needs `unsafe` code per system).

## R9. Reading model files

**Decision**: ordinary file reads, without memory mapping. The header is read and checked completely first. Weights are then copied in pieces.

**Rationale**: if another program shortens a mapped file, the host can crash, which the constitution forbids. Ordinary reads return an error instead, and the crate needs no `unsafe`. This departs from the `memmap2` suggestion in the Vizier issue, which was marked as open to change.

**Cost**: the CPU reference holds the whole file in RAM, so it checks the available RAM first (R8). The test machine has 31.6 GiB (*measured*).

**Checks**: magic and version, counts against the file size before allocating, overflow-safe arithmetic, alignment, duplicate names, overlapping or out-of-range tensors, expected shapes and nesting depth of arrays.

**Alternatives considered**: `memmap2` (faster repeat loads; revisit if load time matters).

## R10. CPU reference

**Decision**: unpack each weight row to F32 and use plain loops. Rows are spread over a thread pool that belongs to the backend, with the thread count set by the caller. There is no SIMD code.

**Rationale**: it has to be easy to check. Splitting by rows does not change the order of additions within a result, so the output does not depend on the thread count. `rayon`'s global pool is avoided because it belongs to the host program.

## R11. Speed measurement

**Decision**: measure Varangian alone, in tokens per second.

| | Short | Long |
|---|---|---|
| Prompt reading | 512 tokens | 10,240 tokens |
| Generation | 128 tokens, empty context | 128 tokens after 10,240 |

- Five runs each. The median and the spread are reported.
- Each record has the hardware, driver, operating system, file checksum, version and command.
- These are measurements, not speed claims. The constitution requires a claim to be a ratio to llama.cpp, which the later spec provides. The cases are the same there, so the records can be reused.

## R12. Choosing the GPU multiplication

**Decision**: before the rest of the GPU backend, time one Q4_K multiplication of the 9B's feed-forward size (4,096 × 12,288), as matrix × vector and as matrix × 512 columns, with and without matrix hardware. Results are checked against a plain CPU version.

**How it is used**: it picks the default path, and it gives a rough ceiling for each speed. Later, measured speed far below that ceiling shows that time is lost elsewhere.

## R13. Tests without special hardware

**Decision**: Rust code generates tiny `qwen35` files from a fixed seed: one with F32 weights, and one that uses all five types. Scores from our reference are saved and committed to catch unintended changes. No weights are committed.

**Rationale**: CI can then check the model calculations, the file reader, checkpoints and cancelling on every change, with no download or GPU.

**CI**: Windows and Linux, running the three commands from the constitution plus a check that each compiled shader matches the recorded checksum of its source. Tests that need a GPU or a real model are `#[ignore]`d with a reason.

## R14. Tools needed on the test machine

| Tool | Status on 2026-12-17 |
|---|---|
| Rust 1.99.1 | Present |
| Vulkan SDK (`glslc`, validation layers) | **Not found.** Needed to compile shaders, so only from the GPU phase on |
| The two model files and Qwen's `tokenizer.json` | Not downloaded to the project's data folder |
