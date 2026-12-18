# Correctness

Measured on 2026-12-17 on the test machine: RTX 4070 SUPER (driver 617.42), Windows 11, the pinned files in `xtask/pins.toml`.

These checks show that the GPU agrees with our CPU reference, and that each calculation agrees with separately written formulas. They do not show that real models give the same scores as another engine. That needs the comparison with llama.cpp, which is a separate spec.

## Tokens and conversations

`cargo xtask compare tokens`: on both models, all tokens are the same as from Qwen's own `tokenizer.json`, for the 8 texts in `xtask/prompts/texts` and for 6 conversations, each with and without thinking. The 12 formatted conversations are identical to those from Jinja2.

## Single calculations

Every operation matches answers worked out in double precision by `testkit/reference/operations.py`, within 2e-6 on the CPU and on the GPU. The GPU tests run with matrix hardware, with shared memory and with one vector at a time.

## Short replies on the CPU

The question was "What is the capital of France? Answer in one short sentence." Both models answered "The capital of France is Paris."

| | Needs | Reply started after | Written |
|---|---|---|---|
| 2B | 1,404 MiB | 0.87 s | 5.3 tokens per second |
| 9B | 5,663 MiB | 3.27 s | 1.7 tokens per second |

## GPU against the CPU reference

`cargo xtask compare gpu`, with the limit of 0.01 that was set before the first run. The error of a position is the length of the difference between the two rows of scores, divided by the length of the expected row, after taking away each row's mean.

| | Worst error | Same top token |
|---|---|---|
| 2B, 13 prompts, every position | 0.00013 | 100% |
| 2B, prompt of 13,549 tokens, last 64 positions | 0.00010 | 100% |
| 2B, 4,096 positions of a long text, against the GPU's vector shader | 0.00013 | 100% |
| 9B, 13 prompts, every position | 0.00021 | 100% |
| 9B, 4,096 positions of a long text, against the GPU's vector shader | 0.00211 | 100% |

Each prompt is read twice: in one piece, and with its last tokens one by one, as when writing a reply. The table has the worse of the two.

The last row of each model uses the GPU's vector shader as the expected answer, because the CPU would need hours. That shader calculates in 32 bits and was within 0.0002 of the CPU where both were run.

## What the first run found

The first run on the 9B **failed**: error 0.031 at one position of the `chat-emoji` prompt.

- **Cause**: the matrix shaders rounded weights and inputs to 16 bits. Most positions showed an error of about 0.0006, but a few magnify small errors a lot. Among 4,952 positions of the 9B, 45 were above 0.005, and the worst was 0.18. The 2B had none above 0.005.
- **A wrong turn**: calculating only the first layer's query, key and value weights in 32 bits fixed the failing prompt, but not the other positions. So it was not the fix.
- **Fix**: the matrix hardware only takes 16-bit numbers, so each number is now split into its 16-bit value and the rest. The partial sums are added outside of the matrix hardware, whose own sum loses digits. The shader without matrix hardware now uses 32 bits.
- **Result**: the worst error fell from 0.18 to 0.0011 in that test. The limit was not changed.

The check over 4,096 positions was added because of this. The short prompts found the problem at one position only.

## A second find

Later, a faster attention shader gave results that were not numbers, for prompts whose length is no multiple of 64. `compare gpu` refused them. The shared backend tests had missed it, because their batch sizes hid it. They now use sizes that show it.

## The 16-bit fast mode

`VulkanOptions::precision` can be set to `MatrixPrecision::Half`. Prompts are then multiplied with the old 16-bit numbers, without the rest. Exact remains the default, and single tokens are always exact. Sums stay in 32 bits: 16-bit sums were 5% faster in `cargo xtask kernels` and raised its error from 2.9e-4 to 4.4e-4, so they were not used.

`cargo xtask compare gpu --half` measures it but applies no limit. On this GPU (RTX 4070 SUPER, driver 617.42):

| Model | Worst error, short prompts | Worst error, 4,096 positions | Same top token |
|---|--:|--:|--:|
| 2B | 0.0028 | 0.0038 | 100% |
| 9B | 0.042 (`chat-emoji`) | 0.17 | 100% |

So it fails the 0.01 limit on the 9B, as in the first run above. The top token never changed in these tests, but that was not checked with sampling, so a reply can still differ.

Reading speed of the 9B, same day and machine, other programs using 13-16% of the GPU:

| | Exact | 16-bit |
|---|--:|--:|
| Prompt of 512 | 1,062 tokens/s | 1,871 tokens/s |
| Prompt of 10,240 | 956 tokens/s | 1,567 tokens/s |

Writing is unchanged (62.8 and 53.4 tokens/s).

## Not checked

- The 9B with a long prompt against the CPU. The 2B was.
- Any GPU other than this one.
- The 16-bit mode on models other than the 2B and 9B, and its effect on replies.
