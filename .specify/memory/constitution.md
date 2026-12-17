<!--
Sync Impact Report
==================
Version: 1.0.0 -> 1.0.1
1.0.1: the project was renamed from Varangian to Venezia. Wording only, no rule
changed, and no template is affected.
1.0.0: first version.
Adapted from the Vizier constitution 2.6.0. Kept: lean scope, traits over
branching, portability, one error type, lint, comment and commit rules.
Dropped: everything about the WebUI, design mockups, storage backends,
submodules, fleet roles and the dummyplug harness. New: correctness against a
reference, measured speed, memory honesty, and untrusted model files.
Templates:
  - .specify/templates/plan-template.md ✅ Testing line names the reference and the ratio
  - .specify/templates/tasks-template.md ✅ polish phase has correctness and speed checks
  - .specify/templates/spec-template.md ✅ no change needed
-->

# Venezia Constitution

Venezia is an embeddable Rust library that runs local language models on
ordinary consumer hardware. It is shaped for Vizier first and usable by any
Rust project. It is not an app or a server.

## Core Principles

### I. Narrow by Design
Venezia MUST run a few models well rather than many models somehow. A new
model family, file format, tensor type, backend or public option needs a real
user for it now, named in its spec; "llama.cpp has it" is not a reason. GGUF
is the only weight format until a spec shows a need it cannot meet. An HTTP
server, a chat app, a model downloader and a general graph runner are out of
scope. An abstraction is added when its second real use appears, not before,
except for the seams named in Principle VI.

**Rationale**: established engines have years of work and many contributors
behind their breadth. A small project can only win by covering less.

### II. Correct Before Fast (NON-NEGOTIABLE)
A wrong engine still produces fluent text, so reading the output proves
nothing.

- Every model family MUST work on the plain CPU reference backend before it is
  built on any other backend. The reference stays simple: it is never
  optimized at the cost of being easy to check.
- Correctness MUST be shown by comparing numbers (logits, token ids, rendered
  chat templates), not by judging generated text. The reference backend is
  compared with a pinned llama.cpp build; other backends are compared with
  the reference backend. Each comparison states its tolerance.
- A tolerance MUST NOT be widened to make a test pass without an explanation
  of where the difference comes from.
- Resuming from a checkpoint MUST give the same result as processing the full
  prompt, within the stated tolerance, and every family needs a test for it.
- An optimization that can change the output MUST say so in its public
  documentation and MUST be possible to turn off.

**Rationale**: a wrong graph and a wrong GPU kernel look the same from outside.
Without a trusted slow path, neither can be found.

### III. Measured, Not Claimed
- A speed claim, in a pull request, a document or a release note, MUST be a
  ratio to a pinned llama.cpp build using the same model file, machine and
  settings. Prompt reading and generation are reported separately, at short
  and long context.
- The report MUST name the hardware, driver, operating system, model file,
  both versions and the command, so that someone else can repeat it.
- A change made for speed MUST show before and after numbers. If it does not
  measurably help, it is not merged.
- Estimates and other projects' published numbers MUST be labelled as such.
- Each milestone ends in a measurement that decides whether and how to
  continue. Speed targets live in the specs, not here.

**Rationale**: tokens per second mean little without the card and the file, and
a target only guides the work if missing it can change the plan.

### IV. A Good Guest in Its Host
Venezia runs inside someone else's process.

- No crate may depend on a Vizier crate, and the public API MUST NOT use
  Vizier's concepts. Vizier's needs set the priorities; the API expresses them
  in general terms, such as a checkpoint named by the caller.
- The library MUST NOT use the network. It loads the files it is given; it
  never downloads, reports usage or phones home.
- It MUST NOT exit the process, install a global logger or signal handler, or
  look for configuration in the environment or home directory. The caller
  passes everything in. State belongs to a value the caller owns, not to a
  global.
- Long work MUST be cancellable between tokens, and dropping a model or
  session MUST release its memory.

**Rationale**: privacy is a main reason this project exists, and an engine that
cannot reach the network is easy to trust. A host application cannot recover
from a library that takes over its process.

### V. Honest About Memory
The reference machine is a consumer PC with 8 GB of VRAM, shared with a
desktop and other apps.

- The memory a model needs MUST be estimated before loading. If it will not
  fit, loading MUST fail with a clear error that states the need and what is
  available. It MUST NOT spill silently into slower memory.
- Where each tensor lives (GPU, system RAM or disk) MUST be an explicit
  decision the caller can inspect.
- A change that raises memory use MUST say by how much, for a named model and
  context length. Estimates MUST be tested against real usage.

**Rationale**: on this hardware, memory decides what runs at all. A silent spill
looks like a slow engine, and nobody can tell why.

### VI. One Seam per Kind
Backends and model families MUST each sit behind one trait. Model code MUST NOT
check which backend it runs on, and backend code MUST NOT check which model it
serves; a backend reports its capabilities instead. Adding either means a new
implementation and its registration, with no change to existing dispatch code.
Logic needed by two implementations lives in one place.

The public API and its behavior MUST be the same on every supported operating
system and GPU vendor. Hardware may change the speed, not the features.
Platform-specific code stays inside the backend or module that needs it.

**Rationale**: models and backends multiply. Without this seam, every new model
must be checked against every backend by hand.

### VII. Model Files Are Untrusted Input
- Every size, offset, count and type read from a model file MUST be checked
  before use, with overflow-safe arithmetic. A damaged or hostile file MUST
  produce an error, never a panic, a crash or an out-of-bounds read. Parsers
  MUST have tests with malformed input.
- `unsafe` MUST stay in the few modules that need it (GPU calls, memory
  mapping, SIMD), behind a safe interface, and every block MUST have a
  `// SAFETY:` comment saying why it is sound.
- Fallible public functions MUST return the library's typed error. `unwrap()`
  and `expect()` are for tests only. Logging goes through `tracing`, never
  `println!`, and MUST NOT include prompt or output text.

**Rationale**: people download model files from strangers, and a fault here
takes the host application down with it.

## Technology Constraints

- **Rust, without another engine underneath**: Venezia MUST NOT wrap or link
  llama.cpp, ggml or another inference engine. llama.cpp is a test and
  benchmark tool, never a dependency of a published crate.
- **Borrow solved problems**: tokenization, templates, grammars and memory
  mapping use established crates. Before adding one, check that no current
  dependency covers the need, and weigh its build time and size: the download
  is part of the host app's.
- **Permissive licences only**: dependencies and borrowed code MUST allow
  commercial redistribution (MIT, Apache-2.0, BSD and similar). Copied or
  adapted code MUST credit its source beside the code and keep its licence
  notice. Code under a restrictive licence MUST NOT be copied.
- **One Cargo workspace**: crates live in `crates/`, with versions and shared
  dependencies in the root `Cargo.toml`. Dependencies point one way, towards
  the core crate. Every optional backend sits behind a Cargo feature, and
  features only add: enabling one never changes or removes an existing API.
- **Publishable at any time**: crates are released on crates.io, so a published
  crate MUST NOT need a git or path-only dependency. Versions follow semantic
  versioning, and a breaking API change is marked as one, also before 1.0.
- **Reproducible GPU code**: if compiled kernels are committed or shipped, their
  source and the exact way to rebuild them MUST be in the repository.
- **No model weights in git**: tests use tiny generated models. Tests that need
  a real model take its path from the person running them.

## Development Workflow & Quality Gates

- **Clean baseline**: `cargo fmt --check`, `cargo clippy --workspace
  --all-targets` with zero warnings, and `cargo test --workspace` MUST pass. A
  lint is silenced only per item, on the narrowest scope, with a one-line
  reason.
- **Tests run without special hardware**: the default test run MUST need no GPU,
  no network and no downloaded model. Tests that do need them are marked
  `#[ignore]` with the reason, so a skipped check is visible.
- **Say what was not tested**: a change to a backend or kernel MUST be run on
  real hardware. The pull request names the cards and operating systems it ran
  on, and the supported ones it did not.
- **Comments carry the why**: a comment explains intent, a constraint or a
  non-obvious consequence, briefly. It does not restate the code, narrate
  history or cite spec, research or task ids. A formula or layout taken from a
  paper or another project names its source. Commented-out code is deleted.
- **Public items are documented**: every public item has a doc comment, and
  examples in it compile.
- **Conventional commits**: every commit message and pull request title follows
  Conventional Commits v1.0.0, `type(scope): subject`, with `!` for a breaking
  change. Tool-generated commits follow the same rule.

## Governance

This constitution takes precedence over informal practice and over other
guidance files in this repository, which MUST be updated when they conflict
with it.

**Amendments** are pull requests that edit this file, explain the reason, update
the Sync Impact Report at the top and bump the version:

- **MAJOR**: a principle is removed, or changed so that earlier work that
  followed it no longer does.
- **MINOR**: a principle or rule is added or materially widened.
- **PATCH**: wording only.

**Compliance**: every plan and review checks the change against these
principles, Principle II first. A deviation is justified in the plan's
Complexity Tracking table or the pull request, or the change is revised.

**Version**: 1.0.1 | **Ratified**: 2026-12-17 | **Last Amended**: 2026-12-17
