# Memory

Measured on 2026-12-17 on the test machine: RTX 4070 SUPER with 12 GB, driver 617.42.

## Estimate and real use

`cargo xtask memory` loads each model, reads enough to use every shader, and compares the estimate with what the driver reports for the process (`VK_EXT_memory_budget`).

| | Context | Estimate | Used | Too high by |
|---|---|---|---|---|
| 2B | 1,024 | 1,354 MiB | 1,313 MiB | 3.1% |
| 2B | 16,384 | 1,534 MiB | 1,493 MiB | 2.8% |
| 9B | 1,024 | 5,649 MiB | 5,607 MiB | 0.8% |
| 9B | 16,384 | 6,129 MiB | 6,087 MiB | 0.7% |

The estimate was never too low, and at most 3.1% too high. The limit is 10%.

**As a second check**, `nvidia-smi` showed the use of the whole card grow by 6,107 MiB while the chat example ran the 9B with 16,384 tokens. That is also below the estimate.

**The allowance for the driver is 64 MiB.** It took 21 to 23 MiB beyond our own buffers. The rest is room for other drivers, which have not been tested.

## The 9B under a limit of 8 GB

It loads and replies with a context of 16,384 tokens and `--memory-limit-mib 8192`. It needs 6,129 MiB: 5,407 for weights, 562 for the session, 96 to work in and 64 for the driver.

**Room left on an 8 GB card**: about 2,060 MiB, for the screen and other programs. This was simulated with the limit. A real 8 GB card has not been tested.

With a limit of 4,096 MiB, loading is refused before any weights are read. The error has both numbers: 6,427,027,712 bytes needed, 4,294,967,296 available. The CPU backend refuses in the same way for RAM, and needs 6,144 MiB.

## The CPU backend

The estimate covers the weights, the session, room to work in, and 150 MiB for the tokenizer, the file's header and other small things. "Allocated" counts every allocation inside the process (`crates/varangian/tests/cpu_memory.rs`). "Process" is the most private memory that Windows reported for the chat example.

| | Context | Estimate | Allocated | Process |
|---|---|---|---|---|
| 2B | 1,024 | 1,404 MiB | 1,328 MiB | 1,351 MiB |
| 2B | 16,384 | 1,586 MiB | | 1,534 MiB |
| 9B | 1,024 | 5,663 MiB | 5,585 MiB | 5,640 MiB |
| 9B | 16,384 | 6,144 MiB | 6,066 MiB | 6,122 MiB |

**The first version failed this check.** It left out the tokenizer, so the 2B used 97 MiB more than its estimate. No test noticed, because the estimate and the limit used the same incomplete calculation. The test that counts allocations was added because of this.

## System RAM with the GPU

The estimate covers GPU memory. A loaded model also uses system RAM for the tokenizer, 16 MiB for copies, and small buffers. The chat example with the 9B had at most 190 MiB of RAM in use. The limit does not cover this, and checkpoints come on top. Each one reports its own size.

Windows also counts GPU memory as reserved by the process, so tools that show "private" or "committed" memory show about 6,270 MiB.
