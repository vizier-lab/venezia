# Speed

Measured on 2026-12-17 on the test machine: RTX 4070 SUPER (driver 617.42), Ryzen 7 8700F, 32 GB RAM, Windows 11. These are measurements of one machine, not a claim of being fast. Such a claim needs a comparison with another engine.

## Results, 9B in Q4_K_M

`cargo xtask bench`, median of five runs, in tokens per second. The spread is the fastest minus the slowest run, divided by the median.

| | First version | Now | Spread |
|---|---|---|---|
| Reading a prompt of 512 tokens | 358 | 645 | 0.4% |
| Reading a prompt of 10,240 tokens | 239 | 604 | 0.2% |
| Writing 128 tokens from the start | 19.5 | 34.0 | 0.8% |
| Writing 128 tokens after 10,240 | 14.1 | 25.3 | 0.2% |

The records are [`data/001-speed-before.json`](data/001-speed-before.json) and [`data/001-speed.json`](data/001-speed.json). Writing always takes the token with the highest score.

## Repeating it

The same command, six more times, on the same code for the GPU. Medians in tokens per second.

| Run | Prompt of 512 | Prompt of 10,240 | Writing from the start | Writing after 10,240 |
|---|---|---|---|---|
| Recorded | 645 | 604 | 34.0 | 25.3 |
| 1 | 617 | 575 | 33.3 | 22.9 |
| 2 | 625 | 588 | 33.8 | 24.9 |
| 3 | 627 | 589 | 33.8 | 25.0 |
| 4 | 626 | 588 | 35.9 | 26.3 |
| 5 | 610 | 572 | 31.4 | **20.8** |
| 6 | 627 | 585 | 33.3 | 24.6 |

Prompt reading was always 3 to 5% slower than recorded, so the recorded run was a good one. All medians are within 10%, except writing after 10,240 tokens in run 5, which was 18% slower. Runs 1, 5 and 6 also had single results up to 19% apart.

**The cause was not found.** The GPU's clock fell by about 3% when it reached its power limit in run 6, which is too little. A browser was open and used the GPU a little during the repeats, although the instructions say to close such programs. Whether that is the cause was not tested.

The records of runs 2 to 6 are in [`data/`](data/). The file of run 1 was not kept.

## One matrix multiplication

`cargo xtask kernels`: 4,096 × 12,288 weights in Q4_K, the feed-forward size of the 9B, median of 20 runs.

| | 512 tokens | 1 token |
|---|---|---|
| Matrix hardware | 4.9 ms | |
| Shared memory | 12.8 ms | |
| Vector shader | 28.0 ms | 0.093 ms |

All of them are exact to about 4e-7 or better. **Default**: matrix hardware for prompts, and the vector shader for fewer than 24 tokens, because a matrix shader always takes the time of a whole tile of 128.

**Rough ceilings**: the 9B has about 5,100 MB of weights in matrices. At the 504 GB/s of this card's memory, writing could reach about 99 tokens per second. We reach about a third of that. For reading prompts, the multiplication alone allows about 680 tokens per second, and we reach 645.

## Where the time goes

`cargo xtask bench --profile`, in milliseconds on the GPU.

| | 512 tokens | 512 after 9,728 | 1 token | 1 after 10,240 |
|---|---|---|---|---|
| Matrix multiplications | 749 | 745 | 24.3 | 24.3 |
| Attention | 3 | 110 | 0.6 | 10.3 |
| Linear attention | 22 | 22 | 0.2 | 0.2 |
| Everything else | 14 | 14 | 1.6 | 1.5 |
| **Total** | **789** | **892** | **26.7** | **36.4** |

## What was changed, and what it gave

| Change | Before | After |
|---|---|---|
| Split numbers for matrix hardware, for correctness (see [Correctness](001-correctness.md)) | 5.8 ms | 9.5 ms for one multiplication |
| Load weights 16 bytes at a time | 51 ms | 47 ms per written token |
| Fewer threads per row, and four rows per thread, so that inputs are loaded once for four rows | 47 ms | 27 ms per written token |
| Attention of many tokens with matrix hardware | 1,259 ms | 106 ms per batch, late in a conversation |
| Tiles of 64 rows by 128 tokens, 32 columns at a time | 9.5 ms | 4.9 ms for one multiplication |
| Attention of one token reads four numbers at a time | 14.0 ms | 10.3 ms per token |
| Vector shader for short batches | 260 ms | about 95 ms for 7 tokens late in a conversation |

**Tried and dropped**, because they did not help: one row block per group of threads, sharing the unpacking between more threads, 128 or 512 threads per group, and handing out checkpoints in pieces.

## Known gaps

- Writing uses about a third of the memory's speed.
- Attention of a single token keeps too few threads busy, so writing slows down in long conversations.
- Reading is limited by the matrix shader. Removing its parts one by one showed no single cause.
