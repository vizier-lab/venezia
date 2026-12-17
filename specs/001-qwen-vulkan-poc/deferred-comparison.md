# Notes for the later comparison with llama.cpp

These notes were worked out while planning the PoC, then moved out of it so that the PoC can focus on building. They are input for a separate spec, not work for this one. The earlier task breakdown is in commit `67a450d`.

## What moved out

| Check | Target in the [PoC issue](https://github.com/vizier-lab/varangian/issues/1) |
|---|---|
| Reference scores match llama.cpp | Within a stated tolerance |
| Generation speed, 9B | At least 0.7x of llama.cpp Vulkan |
| Prompt reading speed, 9B | At least 0.5x of llama.cpp Vulkan |
| Decision | Under 0.5x generation after serious profiling: stop and rethink, starting with [infr](https://github.com/kryptic-sh/infr) |

The issue does not cover generation between 0.5x and 0.7x. The proposal was to count it as a missed target, explain where the time goes, and let the team decide.

**When it must be done**: before another model family is added, a crate is published, or results are called correct or fast. The constitution requires the comparison, and [plan.md](plan.md#complexity-tracking) records the delay as a deviation.

## Pinned version

llama.cpp v1.2.0, which is build `b13368`, commit `7b923e60af99239b876f33c192b736623ab573cf`. It was the newest versioned release on 2026-12-17.

| File | SHA-256 |
|---|---|
| `llama-b13368-bin-win-vulkan-x64.zip` | `77549767d85ad0fa04d8c5823394baad7b24ee032e2f444b065c65d51e125a07` |

## Scores

- **A small program is needed.** `llama-debug --save-logits` writes final scores only, and `llama-perplexity` stores them in reduced precision. A program using the public `llama.h`, built from the pinned commit, can save full scores for every position. Building it needs CMake and a C++ compiler, and the Vulkan SDK for the Vulkan path.
- **It should take token ids, not text,** so both engines read the same tokens. llama.cpp does not merge separate accent marks for this model, so its own tokens differ for such text.
- **llama.cpp's CPU path is not exact for compressed weights.** It multiplies them by 8-bit versions of the intermediate values. Even a perfect reference will differ from it on real files.

Proposed limits, with the measure from [research R4](research.md#r4-correctness-tolerances):

| Comparison | Limit at every compared position |
|---|---|
| Reference against llama.cpp CPU, tiny model with F32 weights | 0.0001 |
| Reference against llama.cpp CPU, real Q4_K_M files | 1.5 × the largest difference between llama.cpp's own CPU and Vulkan results on the same prompts, and never above 0.05 |

The second limit must be measured and written down before Varangian is compared.

If the strict check on the tiny model fails, compare layer by layer with llama.cpp's debug output.

## Speed

- Use the same cases as [research R11](research.md#r11-speed-measurement), so existing records can be reused.
- Run `llama-bench` with all layers on the GPU, flash attention on, F16 cache and 512-token batches. Also record 2,048-token batches, so a faster llama.cpp setting cannot go unnoticed.
- Run the engines alternately, five times each, and report the median ratio.
- Judge the targets at short context and report long context beside them.
- llama.cpp also has shaders for an NVIDIA-only extension, `VK_NV_cooperative_matrix2`. Part of its prompt speed may come from it.
