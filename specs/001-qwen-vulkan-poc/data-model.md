# Data Model: PoC, Qwen3.5-9B on the GPU

**Date**: 2026-12-17 | **Plan**: [plan.md](plan.md)

The library stores nothing on disk. These are the values it works with in memory.

```text
ModelFile ──► Model ──► Session ──► Checkpoint
                │          │
                │          └──► Generation
                └──► Backend
```

## ModelFile

The checked header of one GGUF file. Opening it does not read the weights.

| Field | Meaning |
|---|---|
| metadata | Names and typed values |
| tensors | Name, shape, type, offset and size of each |
| family | The matching model family |
| tokenizer type | The tokenizer named in the file, which selects the recipe |
| config | The family's settings (layers, widths, heads and so on) |

**Rules**: every count, size and offset is checked against the file size before use. The family must be `qwen35`, and so must the tokenizer type. Each tensor type must be F32, Q4_K, Q5_K, Q6_K or Q8_0. All tensors the family needs must exist with the expected shapes. An unexpected tensor is an error, because ignoring it could hide a difference in the model.

## MemoryEstimate

| Field | Meaning |
|---|---|
| weights | Bytes for the weights |
| session state | Attention cache and linear attention state for the context length |
| working space | Temporary buffers |
| overhead | On a GPU, a stated allowance for the driver. On the CPU, the tokenizer and other small things |
| total | Sum of the above |

**Rules**: calculated from a `ModelFile`, a context length and a backend, without loading. It uses the same calculation as the real allocation and covers one session. Real use is never above the total (SC-007).

## Model

Loaded weights, tokenizer and chat template, on one backend. Several sessions can share it.

**Rules**: loading fails if the total is above the caller's limit or the free memory of its backend (GPU memory or system RAM). A model cannot change after loading. Its memory is released when the model and all its sessions are dropped.

## Session

One conversation in progress.

| Field | Meaning |
|---|---|
| context length | Fixed when created |
| position | Number of tokens processed |
| state | Attention cache, linear attention state and convolution inputs |

**Rules**: the position never exceeds the context length. Only one operation runs at a time. A session never compares a new prompt with an old one; the caller decides what to continue from. Each session after the first needs its own memory, so creating one can fail in the same way as loading.

```text
        create
           │
           ▼
         Ready ◄──── restore(checkpoint), finished or cancelled
           │                         ▲
           │ read / generate         │
           ▼                         │
          Busy ──────────────────────┘
           │
           │ backend error
           ▼
         Failed   (can only be dropped)
```

After a cancellation, the position is the last fully processed batch or token, and the session stays usable.

## Checkpoint

An independent copy in system RAM.

| Field | Meaning |
|---|---|
| position | Tokens covered |
| state | Copy of the session's state up to that position |
| last scores | Scores after the last token, so generation can start without new text |
| identity | The loaded model it came from. Loading the same file again gives another one |

**Rules**: it never changes. It can be restored any number of times, into any session with the same identity and enough context. Otherwise restoring fails and the session stays as it was. It can outlive the session it came from.

## Generation

| Field | Meaning |
|---|---|
| options | Length limit, and how the next token is chosen |
| text | Pieces made of complete characters |
| stop reason | End of reply, length limit, full context or cancelled |

**Rules**: the length limit is at least 1. Incomplete characters are held back until complete. If a reply ends inside one, the rest is returned as the Unicode replacement character.

## Backend

| Field | Meaning |
|---|---|
| name and device | For display and reports |
| capabilities | Supported tensor types and operations |
| memory | Total and free: GPU memory for Vulkan, system RAM for the CPU |

**Rules**: model code can read the capabilities but never the backend's identity. Anything unsupported is an error when the plan is prepared, never a silent fallback.

## Speed record

A JSON file made by the project tools, described in [contracts/measurements.md](contracts/measurements.md).
