# AGENTS.md — `gfm`

Crate-local operating guide for `gfm` (shared ecosystem rules live in root
`AGENTS.md`, `RULES.md`, and `CONTRIBUTING.md`).

- **Unsafe residue ledger:** `UNSAFE.md`
- **Branch model & contribution rules:** `CONTRIBUTING.md`
- **Public measurements:** `BENCHMARKS.md`

---

## Scope & Tooling Quick Start

`gfm` owns dense matrices over `fgf::FieldBuffer` presentations, bit-packed
GF(2) matrices, rank-revealing PLUQ factorizations, incremental echelon
accumulation, and sparse-to-dense hybrid inactivation solving. Field arithmetic
belongs to `fgf`, structured matrices (Cauchy/Vandermonde) to `structmat`,
polynomial-matrix reduction to `polymat`, and codecs/wire formats to consumers.

Run all build, test, and benchmark commands on a remote compute node (`U1`);
run `just --list` for the exact recipe surface:

- `just doctor` — verify required tools and MSRV (`1.93`, edition 2024).
- `just test [ARGS]` / `just test tiers` — host tests, or every tier in `v4x v3_gfni_crypto v3 v2 scalar`.
- `just validate` / `just validate <check>` — full PR gate or single check (`lint`, `doc`, `deps`, `features`, `miri`, `coverage`, `api`, `msrv`, `cross`, `package`, `publish-dry`).
- `just api-update` — regenerate the committed `api/` inventory (only inside an authorized API change).
- `just release-preflight <X.Y.Z> [base]` — advisory audit of release-target Issues and open PRs (`U9`).
- `just bench <mode> [ARGS]` — crate benchmarks (pin to `ETALE_CORE` under `etale-bench` per `B2`).

Normal `cargo` commands are fine for fast inner-loop work.

---

## Closed Public Module Surface (`A1`, `A2`)

Every stable item has one canonical export path behind facade modules. The
module set below is closed for 2.x:

| Module | Holds |
| --- | --- |
| `gfm` | Cross-domain errors only: `CapacityError`, `InconsistentError`, `SingularError` (`src/error.rs` is private) |
| `gfm::dense` | Packed field-element matrices (`Matrix::{gather_rows_into, gather_rows_add}`), views, permutations, `Ple`, `SolveScratch`, `SmallMatrix`, `mul_into`, `mul_add`, `solve_lower_unit_assign`, `solve_upper_assign` |
| `gfm::bits` | Bit-packed GF(2) `BitMatrix`, `Ple`, `PleScratch`, `SolveScratch` |
| `gfm::incremental` | Streaming `Echelon`, `EchelonMode`, `Innovation`, `RetainedRow` |
| `gfm::hybrid` | Sparse-to-dense `Hybrid`, `HybridPlan`, `HybridPlanScratch`, `Solution`, `SparseEquation`, `SparseEquationSource` |
| `gfm::internals` | Feature-gated, visibility-only (`internals = []`), no stability promise: inspection traits and `SolveStats` |

**Placement rules (first match):**
1. Owned value, borrowed view, scratch workspace, or prepared form over packed field elements → `dense`.
2. Same over GF(2) bits → `bits`.
3. Incrementally maintained echelon, verdict, or retained-row view → `incremental`.
4. Sparse equations, dense reduction, or hybrid solution → `hybrid`.
5. Error type shared across storage domains → crate root.
6. Otherwise → stop and ask the maintainer.

**Surface constraints:**
- Subtrees use module-named parent files (`src/dense.rs` beside `src/dense/`); parent modules hold docs, declarations, and re-exports only.
- `src/internals.rs` is the sole `cfg(feature = "internals")` re-export facade (`K5`). Private `src/inspection.rs` compiles unconditionally so `internals` controls visibility, never compilation.
- Stable APIs expose no backend queries, tier lists, thresholds, or kernel names (`A2`).

---

## Error Classification (`A3`)

Changing any row is a breaking API change:

| Check | Class |
| --- | --- |
| `SmallMatrix<F, K>` order bound `K <= 64` (`ORDER_WITHIN_BOUND`, evaluated on construction) | `E1` (const assert) |
| Type-dependent runtime construction checks | `E2` (none) |
| Index/row/view/gather bounds (`Matrix`, `Matrix::gather_rows_{into,add}`, `ViewMut`, `BitMatrix`, `SmallMatrix`, `Echelon`, `RetainedRow`, `Solution`, `Solution::gather_rows_{into,add}`) | `E3` (runtime panic) |
| Packed byte length in `Matrix::from_rows` / `BitMatrix::from_rows` | `E3` (runtime panic) |
| Permutation lengths & indices (`Perm`, `apply_row_perm`, `apply_row_perm_inv`) | `E3` (runtime panic) |
| Output shapes in `Ple::*`, `mul_into`, `mul_add`, `solve_lower_unit_assign`, `solve_upper_assign` (full zero-diagonal check before write) | `E3` (runtime panic) |
| `Hybrid` & `HybridPlan` limits (`> u32::MAX` cols/rows, payload width, inactive sets, malformed equations, output/workspace/gather geometry, `is_determined` bounds) | `E3` (runtime panic) |
| Unrepresentable matrix/echelon geometry | `E4` (`Result<_, CapacityError>`) |
| Inconsistent linear system (`Ple::solve_into`, `Hybrid::{solve, solve_into, resolve_into}`, `HybridPlan::{solve_into, solve_rows_into}`) | `E4` (`Result<_, InconsistentError>`) |
| Rank-deficient square matrix (`Ple::inverse_into`, `SmallMatrix::solve_into`) | `E4` (`Result<_, SingularError>`) |
| Absorbed equation verdict (`Echelon::absorb`, `absorb_unit`) | `E4` (`Innovation`) |

Allocator/OOM failure is unclassified (abort or `Vec` capacity panic). All `E3` checks panic naming the operation and offending operands before writing any output.

---

## Domain Invariants (Frozen for 2.x)

- **Single batch factorization:** Batch rank, det, RREF, kernel, solve, and inverse derive from one `Ple` per storage domain; `SmallMatrix<F, K>` is the bounded compact exception. Rank deficiency is a normal factorization result.
- **Explicit pivot tests:** `fgf` defines `inv(0) == 0`; test pivots explicitly rather than inferring singularity from division.
- **Storage layouts:** `Matrix<F>` has a 32-byte-aligned base, pitch divisible by 32, and zero padding. `BitMatrix` uses `fgf::ops::bits` LSB-first layout with pitch divisible by 64. Logical row swaps update the row map; `compact_rows` is explicit.
- **Reusable state & naming:** Keep factorizations separate from mutable scratch (`SolveScratch`, `bits::PleScratch`). Follow `_into` (overwrite), `_assign` (in-place), `_add` (accumulate), `_with` (prepared state), and destination-first free functions.
- **Dependencies & `no_std`:** Runtime deps use SemVer caret floors for `fgf` and optional `rayon` (`parallel`) (`U4`). Always `no_std` + `alloc` (`extern crate alloc` unconditional); `alloc` forwards `fgf/alloc`; `simd` and `parallel` imply `std`.

---

## Backends, Coverage & Benchmarks

- **Dispatch:** `gfm` owns no SIMD kernels; its private blocking policy reads `fgf::backend_for::<F>()`. `simdispatch` (via `fgf`) owns detection and downgrade-only `SIMD_BACKEND`.
- **Coverage (`U7`):** `COV_IGNORE` is empty (every library line counts toward ≥95%). CI runs the `native` shard plus Intel SDE shards (`v4x`, `v3_gfni_crypto`) via `.github/scripts/sde-runner.sh` with `GFM_REQUIRE_TIER` checked fail-closed in `tests/backend.rs`.
- **Unsafe / Miri:** Library code forbids `unsafe` (`MIRI` is empty); see `UNSAFE.md` for the test-only `CountingAllocator` residue.
- **Benchmarks (`B1–B5`):** Public targets are `hybrid`, `rfc_scale`, `incremental`, and `bits_ops`; `tuning` and `parallel` exercise internal details whose timings stay out of `BENCHMARKS.md`. External competitor harnesses (`FLINT`, `M4RI`, `M4RIE`, `FFLAS-FFPACK`) remain outside the published crate.
