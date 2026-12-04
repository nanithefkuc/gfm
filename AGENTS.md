# AGENTS.md

Working rules for `gfm`. Rustdoc owns API contracts, `README.md` owns adoption
and usage, `BENCHMARKS.md` owns public measurements, and `CHANGELOG.md` owns
release changes and migration guidance.

## Scope and ownership

`gfm` owns matrices and linear systems over 𝔽q: dense matrices over valid
`fgf::FieldBuffer` presentations and bit-packed GF(2) matrices, rank-revealing
PLUQ and its derived queries, incremental echelon under row insertion and
leading-column eviction, and sparse-to-dense inactivation solving. It receives
equations and returns matrix facts or solutions; it is not a codec.

Field arithmetic and packed row operations belong to `fgf`. Structured
Cauchy and Vandermonde matrices belong to `structmat`; polynomial-matrix
reduction belongs to `polymat`. Wire formats, shards, graph generation,
rate adaptation, and recovery protocols belong to consumers.

## Required workflow

Run routine commands from the crate root through `just`:

```sh
just doctor
just test [ARGS]
just features
just test-tiers
just lint
just doc
just msrv
just cover-shard SHARD
just cover-merge
just validate
```

`just validate` is the pull-request gate. It includes the dependency check,
feature tests, backend sweep, unsafe check, and coverage gate. A focused
regression runs before the complete gate. The MSRV is Rust 1.93, edition 2024,
matching the field dependency's feature floor.

`justfile` is a byte-identical shared file; never edit the vendored copy.
Crate-specific values and recipes belong in `crate.just`.

## Algebra and storage contracts

- Batch rank, determinant, RREF, kernel, solve, and inverse derive from one
  `Ple` factorization per storage domain. Do not add another batch pivoting
  engine for a solved problem.
- `SmallMatrix<F, K>` is the bounded compact-matrix exception. Its public
  comparison against `Ple` belongs in `BENCHMARKS.md`; extending its order
  bound or adding another elimination requires independent correctness and
  paired measurements.
- Rank deficiency is a normal factorization result. Inconsistent systems and
  singular inverse requests use the documented `InconsistentError` and
  `SingularError` values.
- `fgf` defines `inv(0) == 0`; test pivots explicitly rather than inferring
  singularity from division.
- Dense storage has a 32-byte-aligned base, pitch divisible by 32, and zero
  padding. Bit storage follows `fgf::ops::bits`'s LSB-first layout with pitch
  divisible by 64. These are type invariants, not caller cleanup duties.
- Logical row swaps update the row map. Physical compaction remains explicit.
- Reusable factorization and mutable execution scratch remain distinct.
  State which calls allocate, which warm workspace, and which reuse it.
- Use the ecosystem mutation vocabulary: `_into` overwrites, `_assign` reads
  and replaces its destination, `_add` accumulates, and `_with` uses prepared
  state. Output-writing free functions take the destination first.

## Modules and features

The `dense`, `bits`, `incremental`, and `hybrid` subtrees use module-named
files (`src/dense.rs` beside `src/dense/`). Keep that style. Parent modules
hold documentation, declarations, re-exports, and genuinely shared items;
concrete implementations belong to their owners.

`src/internals.rs` is the sole feature-gated, re-export-only facade. It contains
no implementation bodies. The extension traits and implementations in private
`src/inspection.rs` compile in every feature configuration and expose
otherwise crate-private inspection and experiment methods without making them
stable inherent methods. The hybrid counter type is reachable only through the
same facade. Combining these files under the facade's gate would make
`internals` control compilation rather than reachability.

`internals = []` activates no dependencies and carries no compatibility promise.
Benchmarks and integration targets using it declare `required-features`;
private unit tests need no facade. Never enable another crate's `internals` in
a runtime dependency.

The runtime dependency set is exact-pinned `fgf` and optional `rayon`.
`simd` implies `std`; `parallel` implies `std` and is off by default.
The crate is always `no_std` plus `alloc`: owning matrix storage allocates and
`extern crate alloc` is unconditional. The explicit `alloc` feature forwards
`fgf/alloc` without requiring `std`, and `std` implies it. Do not introduce
`std` outside its functional gate.

## Public API surface

`gfm` adopts umbrella A1–A10 in full. Public modules are facades: they hold
documentation, attributes, module declarations, and explicit re-exports, never
operation bodies. Each stable item has exactly one path.

The stable module set is closed for the major version: `dense`, `bits`,
`incremental`, `hybrid`, and the feature-gated `internals` facade. `error` is
private and surfaces only `CapacityError`, `InconsistentError`, and
`SingularError` at the crate root. No approval adds a stable module inside the
major.

New stable items are placed by this ordered first-match list:

1. An owned value, borrowed view, scratch workspace, or prepared form over
   packed field elements goes in `dense`.
2. An owned value, borrowed view, scratch workspace, or prepared form over
   GF(2) bits goes in `bits`.
3. An operation over an incrementally maintained echelon, or its verdict or
   retained-row view, goes in `incremental`.
4. An operation over sparse equations or their dense reduction, or its
   solution, goes in `hybrid`.
5. An error type shared across storage domains stays at the crate root.
6. Otherwise, stop and ask the maintainer.

Prepared state, borrowed views, and their capability traits follow their
operation's module; backend representations stay private or behind
`internals`. The stable API exposes no backend queries: no tier list,
threshold, capability boolean, or kernel name appears in it. The committed
inventory under `api/` is the source-level contract, `just api` checks it, and
regenerating it happens only inside an authorized API change.

## Error classification

Umbrella E1–E4 decides whether a broken contract is a compile-time
assertion, a panic, or a value. The classification below is the crate's
table; moving a row is an API change.

- **E1 — compile-time type and const assertions.** `SmallMatrix<F, K>`
  requires `K <= 64` through its associated `ORDER_WITHIN_BOUND` const
  assertion, evaluated by construction. Merely naming the type need not
  evaluate the assertion.
- **E2 — type-dependent runtime construction checks.** None. Every
  type-dependent limit is either an E1 assertion or a representable-range
  check that depends on runtime dimensions (E3).
- **E3 — consuming-operation preconditions and representable limits.**
  These panic, naming the operation and the offending operands, before any
  output is written:
  - index, point, and row queries: `Matrix::{get, set, row, row_mut,
    swap_rows}`, `ViewMut::{get, set, row, row_mut}`, `BitMatrix::{get, set,
    row, swap_rows}`;
  - packed-input shape: `Matrix::from_rows` and `BitMatrix::from_rows`
    reject a byte length that does not match the declared shape;
  - permutation application: `Matrix::{apply_row_perm, apply_row_perm_inv}`,
    `BitMatrix::{apply_row_perm, apply_row_perm_inv}`, and `Perm::{record_swap,
    apply, apply_inv, compose, image_at}`;
  - factorization output shapes: `Ple::{det, rref_into, right_kernel_into,
    solve_into, inverse_into}` and the bit `Ple` counterparts;
  - multiplication and triangular solves: `dense::{mul_into, mul_add}`,
    `dense::{solve_lower_unit_assign, solve_upper_assign}`. A zero diagonal
    in `solve_upper_assign` is checked across the whole triangle before the
    right-hand side is touched;
  - compact matrices: `SmallMatrix::{from_matrix, get, set, solve_into}`;
  - streaming state: `Echelon::{is_pivot, advance_prefix, absorb,
    absorb_unit, recovered_value}`, `RetainedRow::mul_coefficients_add`, and
    `Solution::{value, is_determined}`;
  - sparse solver: `Hybrid::{new, with_initial_inactive}` reject more than
    `u32::MAX` columns, a non-integral payload width, and unrepresentable
    output geometry; `with_initial_inactive` also rejects malformed inactive
    sets. `Hybrid::{push_binary_row, push_field_row, push_deferred_field_row,
    extend_equations}` reject malformed equations and counts above `u32::MAX`.
    `replace_rhs` rejects an invalid row or payload width. `solve_into` and
    `resolve_into` reject invalid output shapes. `Hybrid::{solve, solve_into,
    resolve_into}` reject unrepresentable dense workspace geometry.
- **E4 — recoverable capacity and data-dependent algebraic outcomes.**
  `CapacityError` for geometry that cannot be represented, `InconsistentError`
  for a system with no solution, `SingularError` for a rank-deficient square
  matrix in dense or bit `Ple::inverse_into` or in `SmallMatrix::solve_into`,
  and `Innovation` for the verdict of one absorbed equation. Each error type
  represents one condition.
- **Allocator / OOM.** Allocation failure itself is not classified: the
  allocator aborts, or `Vec` growth panics through `std`'s
  capacity handling. Every allocating method can therefore panic for lack of
  memory even when its operands satisfy the table above.

## Backend selection

`gfm` owns no SIMD kernels. Callers use `fgf::backend_for::<F>()`; the crate's
private blocking policy reads the same answer. `gfm`'s stable API exposes no
backend query or backend type. `simdispatch`, reached through `fgf`, owns CPU
detection, ordering, and the process-startup downgrade-only `SIMD_BACKEND`
request. Do not add a second detector, override, or cache.

`crate.just` declares `v4x v3_gfni_crypto v3 v2 scalar`, the x86-64 tiers
`fgf` routes; `v4x` needs the `simd512` feature, which the all-feature
sweep enables. This is a requested sweep, not proof those tiers executed:
unsupported requests can fall back.
Record resolved field backends when collecting measurements. The fingerprint
test writes the requested override and resolved field backends directly to stderr,
including during captured tier-test runs. Other architecture runs must account
for their actual field backend rather than treating x86 requests as coverage.

Hosted coverage does not rely on the runner CPU for `v4x` and
`v3_gfni_crypto`. The `native` shard runs the unforced all-feature pass, the
forced `v3`, `v2`, and `scalar` passes, and the no-default-feature pass. The
`COV_EMULATED_TIERS` shards route tests through `.github/scripts/sde-runner.sh`
via `CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUNNER` to emulate Sapphire Rapids
with Intel SDE. Every forced pass sets `GFM_REQUIRE_TIER`; `tests/backend.rs`
checks the expected backend for all five binary field presentations, including
the scalar strategies for `Gf32` and `Gf64` on `v3` and `v2`. Any other
fallback fails the pass. `just cover-merge` checks each shard's identity record
and merges the profiles before applying the `COV_MIN` line gate. Coverage paths
are relative to the crate root so profiles can be merged across checkouts.
`just cover` remains the single-host form.

## Safety and tests

Library code uses `#![forbid(unsafe_code)]`; architecture intrinsics stay in
`fgf`. The test-only `GlobalAlloc` adapter in `tests/zero_alloc.rs` is outside
that crate attribute. Its unsafe forwarding operations require per-item
allowances and SINCE–THUS proofs under the umbrella rules; do not treat the
library's attribute as evidence that the entire repository contains no unsafe.

| Item | Residue | Proof |
| --- | --- | --- |
| `tests/zero_alloc.rs`: `CountingAllocator`'s `GlobalAlloc` implementation | Test-only allocator callbacks | Unchanged pointers and layouts forward to `System`; fallible TLS access and wrapping counter arithmetic prevent bookkeeping unwinding. Each forwarding block states its caller-supplied obligations. |

`MIRI` is empty, so `just unsafe-check` reports a skip. `COV_IGNORE` is empty:
every library line counts toward the coverage gate.

- Use the built-in Rust harness and deterministic helpers from `tests/common`.
- Public contracts belong in integration tests; private state belongs in local
  unit tests. Cross-domain comparisons use an independent algebraic oracle.
- Tests assert values, failure variants, boundaries, and state preservation.
  Do not pin source text, Debug formatting, error wording, field copies, or
  forwarding. Panic tests match only a stable operation-specific fragment.
- Allocation promises require counting-allocator coverage. Warmup and output
  allocation occur before the counted execution interval.
- A green forced-tier run is not execution evidence. Inspect the backend used
  by the operation and report unsupported coverage explicitly.

## Benchmarks

Use CPU 3 on the Intel Core Ultra 7 258V, CPU 8 on the Core i7-12700K
available as SSH alias `suisei-cachy`, and CPU 3 on the isolated `zbox` host
(Intel Core i5-1135G7, `V4x` AVX-512). Verify actual process affinity. Do not
constrain a multiworker scaling experiment to one CPU; record worker placement
separately from the serial campaign.

```sh
FEC_GOLDEN_CORE=3 RAYON_NUM_THREADS=1 just bench-save hybrid
FEC_GOLDEN_CORE=3 RAYON_NUM_THREADS=1 just bench hybrid
```

`bench-save NAME` and `bench NAME` select a benchmark target, not a named
baseline. Criterion's saved baseline is `before`. The public targets are
`hybrid` and `rfc_scale`; `tuning` mixes public comparisons with internal
variants, and `parallel` exposes the row dispatcher for threshold work.
Do not publish an entire target's output without classifying its operations.

Record public API and competitor timings only in `BENCHMARKS.md`. Each new run
adds rows to the relevant table, with units in headers and `-` for unavailable
values. Put factual reproduction details and caveats beneath tables, not
result commentary. Internal timers, profiling shares, tuning twins, candidate
journals, and rejected internal experiments belong in git-ignored storage.

A new campaign reruns its baseline in the same session, interleaves variants,
keeps an unchanged control, and records CPU, OS, toolchain, dependency versions,
actual operation backend, affinity, flags, geometry, aggregation, and warmup.
Check correctness before measuring. Never infer a speedup from cross-session
numbers or change a threshold from reasoning alone.

The native competitor harness is a separate ignored package under
`external-bench/competitors/`. FLINT, M4RI, M4RIE, and FFLAS-FFPACK must not
enter the published crate's build or dependency graph. Missing native libraries
must be reported; a successful command is not proof every comparator ran.

## Documentation and release

Public items and modules need summary sentences and complete errors, panics,
layout, and ownership contracts. Use third person, present tense, and plain
words. Keep measurements out of comments and guides, linking the public record
instead. Public files never cite private planning material.

The package allowlist includes sources, tests, benchmarks, and user-facing
release documents. `AGENTS.md`, `BENCHMARKS.md`, the command surface, CI, and
external tools stay outside the package. The changelog keeps an `Unreleased`
section above release entries; breaking entries include migration guidance.

Umbrella patches are for local integration only. Release verification and
lockfile regeneration run outside the umbrella against published dependencies;
do not edit pins or the umbrella patch table to hide a resolution failure.
Further Cargo commands beneath the umbrella can rewrite the registry lock.

Commit subjects use `gfm: short verb phrase`. One crate per pull request,
validation before opening it, dependencies landed and green before consumer
pins, and no publication without explicit authorization.
