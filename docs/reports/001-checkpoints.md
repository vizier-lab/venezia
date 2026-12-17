# Checkpoints

Measured on 2026-12-17 on the test machine, with the 9B in Q4_K_M on the GPU.

## Same result as reading everything again

`cargo xtask compare checkpoint`, with the limit of 0.005 that was set before the first run. After saving, the session reads something else, and then goes back five times.

| Kept | New | Worst error | Reply can start after | Full reread | Saving | Size in RAM |
|---|---|---|---|---|---|---|
| 100 | 1 | 0.00000 | 38 ms | 275 ms | 19 ms | 54 MiB |
| 511 | 50 | 0.00003 | 266 ms | 1,035 ms | 22 ms | 67 MiB |
| 700 | 324 | 0.00001 | 625 ms | 1,578 ms | 24 ms | 73 MiB |
| 10,000 | 100 | 0.00003 | 351 ms | 16.6 s | 94 ms | 363 MiB |
| 10,000 | 500 | 0.00002 | **964 ms** | 17.4 s | 87 ms | 363 MiB |

The times are the slowest of five, and include going back. On the CPU, the scores are identical, not only close.

## The one-second target

**Not reliably met.** Continuing from a checkpoint with 500 new tokens was measured seven times, and the slowest of five starts took 0.96, 0.97, 0.99, 0.99, 1.00, 1.01 and 1.01 s. The target is under one second, so two of the seven runs missed it.

**Missed by the example chat program with messages that long.** After 9,468 tokens, a message with 470 new tokens took 1.22 to 1.25 s. The program also saves the next checkpoint before it replies, reads the text around the message separately, and shows the first text only after the token is read. Shorter messages were below a second: 126 new tokens took 0.81 s.
