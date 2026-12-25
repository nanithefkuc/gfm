# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and releases follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [2.4.0] - 2026-12-25

### Added

- `gfm::dense::Ple::right_kernel_for_column_into` for zero-allocation
  original-column right-kernel basis extraction bounded by the column rank
  profile.
- `gfm::dense::Ple::redecompose_rect_with` for closure-based active rectangular
  submatrix re-factorization within existing backing capacity.

### Changed

- Added a packed single-right-hand-side fast path to `gfm::bits::Ple::solve_into`
  (plus an immediate return for zero right-hand-side columns), switched
  `nrhs > 1` `solve_into` and `inverse_into` to byte-level `trailing_zeros`
  bit scanning, and routed `BitMatrix::row_is_zero` through
  `fgf::ops::bits::is_zero`.
- Shared right-kernel column back-substitution between
  `gfm::dense::Ple::right_kernel_column_into` and
  `gfm::dense::Ple::right_kernel_for_column_into` (skipping zero accumulators
  and un-permuting only the `0..rank` column-swap prefix), and delegated
  `gfm::dense::Ple::redecompose` to `redecompose_rect_with`.
- Added adaptive M4RI slab widths, trailing-row cutoffs that skip Gray-table
  construction on small remainders, blocked triangular substitution for wide
  right-hand sides in `gfm::bits`, and dedicated `bits_ops` and `incremental`
  benchmarks. [#78](https://github.com/nanithefkuc/gfm/issues/78).

## [2.3.0] - 2026-12-20

### Added

- `gfm::bits::Ple::redecompose` for reusing bit-matrix factorization storage
  and scratch buffers across both plain and striped M4RI decompositions.
  [#67](https://github.com/nanithefkuc/gfm/issues/67).
- `gfm::dense::Ple::redecompose_rect` for active rectangular submatrix
  re-factorization within existing backing capacity, and
  `gfm::dense::Ple::right_kernel_column_into` for zero-allocation single-column
  kernel back-substitution.
  [#68](https://github.com/nanithefkuc/gfm/issues/68).
- `Matrix::gather_rows_into` and `Matrix::gather_rows_add` (`gfm::dense`) and
  `Solution::gather_rows_into` and `Solution::gather_rows_add` (`gfm::hybrid`)
  for summing selected rows through `fgf::ops::add_gather_offsets` with
  pre-write `E3` validation. [#62](https://github.com/nanithefkuc/gfm/issues/62).
- `Hybrid::reserve` to pre-size equation, payload, and deferral buffers ahead
  of batch equation pushes. [#65](https://github.com/nanithefkuc/gfm/issues/65).
- `HybridPlan`, `HybridPlanScratch`, and `Hybrid::compile_plan` (`gfm::hybrid`)
  to compile payload-independent coefficient analyses into an immutable,
  `Send + Sync`, symbol-length-independent plan executable via
  `HybridPlan::solve_into` and `HybridPlan::solve_rows_into`.
  [#60](https://github.com/nanithefkuc/gfm/issues/60).

### Changed

- Routed dense `Ple`, `gemm`, `trsm`, `solve_into`, and `inverse_into` through
  centralized Level-3 `fgf::ops::mul_add_matrix*` tiles above
  `BINARY_BLOCK_MIN_ORDER` for binary fields and across wide fields, added a
  single-pass unblocked path for smaller and unit characteristic-2 matrices,
  and rewrote dense `right_kernel_into` row-wise.
  [#69](https://github.com/nanithefkuc/gfm/issues/69).
- Added L1D column striping and active-suffix table/update bounds to bit-matrix
  M4RI `Ple`, eliminated full-table zeroing and redundant narrow-pivot scans,
  and rewrote bit-matrix `right_kernel_into` row-wise using `fgf::ops::bits`.
  [#70](https://github.com/nanithefkuc/gfm/issues/70).
- Replaced per-row `Vec` allocations in `Hybrid` with flat CSR `InputStore`
  storage, inline `SmallCols` / `SmallWords` working rows, incremental
  union-find / lazy-heap `Components` tie-breaking, and binary-first dense
  residual assembly with single-pass sparse view population, eliminating
  per-row freeze binary searches, intermediate unzip allocations, and
  redundant solution zero-fills.
  [#59](https://github.com/nanithefkuc/gfm/issues/59),
  [#61](https://github.com/nanithefkuc/gfm/issues/61),
  [#64](https://github.com/nanithefkuc/gfm/issues/64),
  [#65](https://github.com/nanithefkuc/gfm/issues/65).
- Updated `Hybrid` deferred-row release to substitute original pivot equations
  in reverse pivot order with adaptive 16/64-lane masking and
  `fgf::ops::mul_add_matrix` RHS replay, replaced `SmallMatrix` dense-block
  dispatch in `Hybrid` with compiled sparse `L`/`U` factors, and switched
  back-substitution and kernel lifting to forward original-row evaluation.
  [#58](https://github.com/nanithefkuc/gfm/issues/58),
  [#63](https://github.com/nanithefkuc/gfm/issues/63),
  [#64](https://github.com/nanithefkuc/gfm/issues/64).

## [2.2.4] - 2026-12-16

### Changed

- Relaxed dependency requirements in `Cargo.toml` from exact (`=`) pins to
  three-component SemVer caret floors (`fgf`, `rayon`, and dev-dependency
  `criterion`), and enforced single-copy ecosystem/SIMD runtime unification in
  `just validate deps`.
- Updated `scripts/api.sh` re-export dependency tracking to record compatibility
  tracks (`compat_track`).

### Added

- Added `minimal-versions` (`-Z direct-minimal-versions`) and advisory
  `release-preflight` CI jobs, `just release-preflight`
  (`scripts/release-preflight.sh`), and the scheduled `weekly-compat`
  fresh-resolution workflow.

## [2.2.3] - 2026-12-14

### Changed

- Pin `fgf = "=4.5.0"`. Consumers with a direct `fgf` dependency must match
  that pin. [#53](https://github.com/nanithefkuc/gfm/issues/53).

## [2.2.2] - 2026-12-10

### Changed

- Pin `fgf = "=4.4.0"`. Consumers with a direct `fgf` dependency must match
  that pin. [#49](https://github.com/nanithefkuc/gfm/issues/49).

## [2.2.1] - 2026-12-09

### Changed

- Pin `fgf = "=4.3.2"`. Consumers with a direct `fgf` dependency must match
  that pin. [#47](https://github.com/nanithefkuc/gfm/issues/47),
  [#48](https://github.com/nanithefkuc/gfm/pull/48).

## [2.2.0] - 2026-12-04

### Added

- Explicit `alloc` feature forwarding `fgf/alloc`. The crate remains `no_std`
  plus `alloc` — matrix storage allocates and `extern crate alloc` stays
  unconditional — and `alloc` does not require `std`; `std` now implies it.
  [#41](https://github.com/nanithefkuc/gfm/issues/41).

### Changed

- Pin `fgf = "=4.3.0"`. Consumers with a direct `fgf` dependency must match
  that pin. [#41](https://github.com/nanithefkuc/gfm/issues/41).

## [2.1.1] - 2026-12-03

### Changed

- Pin `fgf = "=4.2.1"`. Consumers with a direct `fgf` dependency must match
  that pin.

## [2.1.0] - 2026-12-02

### Changed

- Pin `fgf = "=4.2.0"`. Consumers with a direct `fgf` dependency must match
  that pin. [#38](https://github.com/nanithefkuc/gfm/issues/38).

## [2.0.0] - 2026-11-30

### Added

- `simd512` feature, forwarding to `fgf`'s AVX-512 kernels on capable x86-64
  hosts. [#29](https://github.com/nanithefkuc/gfm/issues/29).

### Changed

- **Breaking:** every stable item has one canonical module path; the crate-root
  re-exports are removed. Import `Matrix`, `ViewMut`, `Perm`, `Ple`,
  `SolveScratch`, `SmallMatrix`, `mul_into`, `mul_add`,
  `solve_lower_unit_assign`, and `solve_upper_assign` from `gfm::dense`;
  `BitMatrix` from `gfm::bits`; `Hybrid`, `Solution`, `SparseEquation`, and
  `SparseEquationSource` from `gfm::hybrid`; and `Echelon`, `EchelonMode`,
  `Innovation`, and `RetainedRow` from `gfm::incremental`. The error types
  stay at the crate root, and `SolveStats` moves behind `internals`. Update
  imports, then remove any `gfm::` prefix that named a removed root re-export.
  [#21](https://github.com/nanithefkuc/gfm/issues/21).
- **Breaking:** `GeometryError` and `SolveError` are replaced by one struct per
  failure condition at the crate root: `CapacityError { rows, cols }`,
  `InconsistentError { row }`, and `SingularError { rank, order }`.
  `Matrix::from_rows` and `BitMatrix::from_rows` panic on a byte length that
  does not match the declared shape instead of returning `Ragged`/`Shape`;
  `Matrix::apply_row_perm` and `apply_row_perm_inv` (and their bit-matrix
  counterparts) panic on a length mismatch instead of returning `Shape` and
  are otherwise infallible. `Ple::solve_into` and `Hybrid::{solve, solve_into,
  resolve_into}` return `InconsistentError`; `Ple::inverse_into` and
  `SmallMatrix::solve_into` return `SingularError`. Migrate matches on the old
  variants to the corresponding fields, pass byte-exact `from_rows` input, and
  drop `?`/`unwrap` on row-permutation application.
  [#22](https://github.com/nanithefkuc/gfm/issues/22).
- **Breaking:** `Echelon::absorb_unit` on a column that already carries a pivot
  now reduces the unit row as a general equation, returning `Dependent`,
  `Inconsistent`, or a new `Innovative` pivot instead of panicking. Callers
  that relied on the panic to reject a repeated systematic packet must inspect
  the returned `Innovation`.
  [#18](https://github.com/nanithefkuc/gfm/issues/18).
- **Breaking:** `Hybrid` names its representable limits: at most `u32::MAX`
  columns and `u32::MAX` pushed equations. `Hybrid::new` and
  `Hybrid::with_initial_inactive` panic with the operation name when the
  column count, payload width, inactive set, or output geometry cannot be
  represented, and a solve panics naming any unrepresentable dense work
  matrix before writing the outputs. Inactive-block offsets beyond 4 GiB no
  longer panic during back-substitution.
  [#19](https://github.com/nanithefkuc/gfm/issues/19).
- **Breaking:** move to `fgf = "=4.1.0"`. Bounds are `F: fgf::FieldBuffer` and
  elements are `fgf::Elem<F>`; the dense, hybrid, and incremental domains hold
  over every `FieldBuffer` presentation, including generic prime residues and
  custom extensions. gfm 1.0.2 pinned `fgf = "=1.2.1"`, so migration starts
  from that pin and crosses `fgf` 2.x, 3.x, and 4.x: follow the
  [2.x guide](https://github.com/nanithefkuc/fgf/wiki/Migrating-from-2.x) and
  the [3.x guide](https://github.com/nanithefkuc/fgf/wiki/Migrating-from-3.x).
  The 1.x aliases become `FiniteField` presentations: `fgf::Gf8B` is
  `fgf::FiniteField<2, 8, fgf::binary::Polynomial<{ fgf::binary::AES }>>`,
  `fgf::Gf8D` is
  `fgf::FiniteField<2, 8, fgf::binary::Polynomial<{ fgf::binary::RS }>>`,
  `fgf::Gf16` is
  `fgf::FiniteField<2, 16, fgf::extension::Extension<fgf::binary::Rijndael16, 2>>`,
  and `fgf::Gf32` and `fgf::Gf64` use the `Rijndael32` and `Rijndael64`
  extension presentations. Then pin `gfm = "=2.0.0"` with `fgf = "=4.1.0"`.
  [#29](https://github.com/nanithefkuc/gfm/issues/29).
- Presentation-dependent fast paths are gated by exact field type to the
  measured presentations: dense panel blocking applies only to `Gf8B`, `Gf8D`,
  and `Gf16` on `V3GfniCrypto` and `V4x`, and the compact `SmallMatrix` and
  `Hybrid` octet fast paths apply only to `Gf8B` and `Gf8D`. Every other
  `FieldBuffer` — including one-byte prime residues, Normal/Cantor GF(2^8),
  and sub-octet binary fields — takes the value-correct general path.
  [#25](https://github.com/nanithefkuc/gfm/issues/25).
- Algorithm crossovers and dense blocking thresholds are re-validated on
  `fgf = "=4.1.0"`; see the
  [retained selections](https://github.com/nanithefkuc/gfm/blob/main/BENCHMARKS.md#retained-algorithm-selections-2026-11-29-fgf-410)
  record. [#25](https://github.com/nanithefkuc/gfm/issues/25).
- **Breaking:** `SmallMatrix` checks its order bound `K <= 64` at compile time
  instead of panicking at construction; move larger orders to `Ple`.
  [#16](https://github.com/nanithefkuc/gfm/issues/16).
- **Breaking:** `row_rank_profile` is renamed `pivot_rows` on dense and bit
  `Ple`: it returns the factorization's pivot rows, which need not be the
  lexicographic row rank profile. Rename call sites; code that relied on the
  lexicographic property needs its own query.
  [#17](https://github.com/nanithefkuc/gfm/issues/17).
- **Breaking:** `DenseRow` is renamed `SparseEquation`, `DenseRows` is renamed
  `SparseEquationSource` (its `for_each_row` method becomes
  `for_each_equation`), and `Hybrid::extend_rows` becomes
  `Hybrid::extend_equations`. `kernel_into` becomes `right_kernel_into` on
  dense and bit `Ple`, writing one right-kernel basis vector (`A·x = 0`) per
  output column. Rename call sites, trait implementations, and methods.
  [#23](https://github.com/nanithefkuc/gfm/issues/23).
- **Breaking:** `Echelon::new` takes `(cols, rhs_cols, mode)`, counts the
  right-hand side in field elements instead of bytes, and accepts
  `EchelonMode::Forward` or `EchelonMode::PropagateUnits` instead of a
  `reduced` flag. `PropagateUnits` reports a sound subset of determined
  coordinates, not RREF; use `Ple::rref_into` when every determined coordinate
  is needed. Pass element counts, choose the mode, and keep packed `absorb`
  buffers at `* F::BYTES` bytes.
  [#18](https://github.com/nanithefkuc/gfm/issues/18).
- `Hybrid` documents its answer as a particular solution: rank, consistency,
  determinedness, and determined values match a dense solve, while
  undetermined columns depend on the schedule. On `Err`, outputs hold no
  valid solution. [#19](https://github.com/nanithefkuc/gfm/issues/19).
- **Breaking:** `Ple::redecompose_scratch` is renamed `Ple::redecompose`. Drop
  the scratch argument and adapt the closure to `&mut ViewMut`: it receives a
  zeroed view of the decomposition's storage instead of a `Matrix`. Rename
  call sites and fill the view. [#20](https://github.com/nanithefkuc/gfm/issues/20).

### Removed

- **Breaking:** the `backend` module and its `Backend` and `backend_for`
  re-exports are removed; the stable API exposes no backend query. Call
  `fgf::backend_for::<F>()` and name `fgf::Backend` directly. The public
  `dense::layout` module and its `pitch_for` helper leave the stable surface:
  use `gfm::dense::ALIGN` and `gfm::bits::ALIGN` for the alignment constants
  and obtain pitch through `Matrix::pitch` or `BitMatrix::pitch`.
  [#21](https://github.com/nanithefkuc/gfm/issues/21).
- **Breaking:** `Ple::decompose` takes the matrix without a scratch argument
  and owns its workspace; the `gfm::dense::PleScratch` type is removed. Drop
  the scratch argument and type. [#20](https://github.com/nanithefkuc/gfm/issues/20).
- **Breaking:** the `View` type and its operations (`Matrix::as_view`,
  `Matrix::as_view_mut`, `ViewMut::as_view`, `ViewMut::pitch`,
  `ViewMut::swap_rows`, and `View::split_rows`) are removed. Callers that
  borrowed a standalone view on an owned matrix migrate directly to
  `Matrix::{get, set, row, row_mut, rows, cols}`. `ViewMut` is obtained solely
  as the callback argument of `Ple::redecompose`, exposing
  `ViewMut::{get, set, row, row_mut, rows, cols}` inside that callback.
  [#20](https://github.com/nanithefkuc/gfm/issues/20).

### Fixed

- Elimination subtracts elimination products and determinants include
  permutation signs over odd-characteristic fields.
  [#12](https://github.com/nanithefkuc/gfm/issues/12).
- `Hybrid` drops explicit zero coefficients on entry instead of pivoting on
  them. [#13](https://github.com/nanithefkuc/gfm/issues/13).
- Consistency checks, `Echelon` dependence, `Hybrid` verification, and
  `Matrix` equality compare decoded values, so noncanonical prime-field lanes
  behave like the values they name.
  [#14](https://github.com/nanithefkuc/gfm/issues/14).
- The `parallel` row dispatcher no longer panics for lanes wider than eight
  bytes. [#15](https://github.com/nanithefkuc/gfm/issues/15).
- `SmallMatrix::solve_into` reports the matrix rank in `SingularError`
  for every field width. [#16](https://github.com/nanithefkuc/gfm/issues/16).
- `Echelon::is_pivot` and `recovered_value` panic on a column outside the
  accumulator instead of answering for a wrapped column.
  [#18](https://github.com/nanithefkuc/gfm/issues/18).
- Dense and bit `Ple::solve_into` report the original input row in
  `InconsistentError::row` instead of its position after elimination.
  `Hybrid` continues to report the original push index. Which contradictory
  equation is reported remains unspecified.
  [#22](https://github.com/nanithefkuc/gfm/issues/22).
- `SmallMatrix::solve_into` tests a one-byte pivot's decoded value, so a
  noncanonical encoding of zero is not mistaken for a nonzero pivot.
  [#22](https://github.com/nanithefkuc/gfm/issues/22).
- `solve_upper_assign` checks every diagonal entry before writing the
  right-hand side, so a singular triangle leaves the destination unchanged.
  [#22](https://github.com/nanithefkuc/gfm/issues/22).
- `Hybrid::extend_equations` names itself on malformed input and does not
  retain a partial batch. [#22](https://github.com/nanithefkuc/gfm/issues/22).
- `Hybrid` no longer wraps its column index for a support larger than
  `u32::MAX` arena positions.
  [#19](https://github.com/nanithefkuc/gfm/issues/19).
- `Echelon::newly_recovered_columns` and `newly_recovered` document
  `absorb_unit` as a clearing call, and the packed-packet methods point at the
  noncanonical-lane contract.
  [#18](https://github.com/nanithefkuc/gfm/issues/18).

Release PR: [#37](https://github.com/nanithefkuc/gfm/pull/37).

## [1.0.2] - 2026-11-27

Advisory: 1.0.0 and 1.0.1 return wrong results for the inputs below; upgrade
to 1.0.2. No API change. [#28](https://github.com/nanithefkuc/gfm/issues/28).

### Fixed

- Dense, hybrid, and incremental elimination subtract elimination products
  and determinants include permutation signs, so results hold over
  odd-characteristic fields (`Mersenne31`, `Goldilocks`, `QuadMersenne31`).
  Binary-field results are unchanged.
  [#12](https://github.com/nanithefkuc/gfm/issues/12).
- `Hybrid` drops explicit zero coefficients on entry; such equations could be
  mis-solved or make the solve loop forever in any field.
  [#13](https://github.com/nanithefkuc/gfm/issues/13).

Release PR: [#30](https://github.com/nanithefkuc/gfm/pull/30).

## [1.0.1] - 2026-09-25

### Changed

- The `fgf` pin moves to `=1.2.1`, matching the rest of the published
  closure so one field copy resolves. No API change; results are unchanged.

## [1.0.0] - 2026-09-21

### Added

- `Hybrid::replace_rhs` and `Hybrid::resolve_into`: the schedule, the
  reduced coefficients, the pivot order, and the dense factorization are
  functions of the pushed equations' coefficients alone, so a system whose
  payloads changed pays the payload pass only. The answer, the
  determinedness, and the inconsistency verdict are the ones `solve_into`
  would give, proven by a differential test against a fresh solver. Reuse is
  opt-in — `solve_into` always re-analyzes, so a benchmark that re-solves one
  system keeps measuring solves. See `BENCHMARKS.md`.
- Coefficient-free binary rows in `Hybrid`: binary rows carry implicit unit
  coefficients and widen on first field contact; GF(2) merges degenerate to a
  support XOR. Cached weight-two edges, weight counting folded into the merge
  walk, inactivation decrements through the column index, and a batched
  deferred-row release complete the second scheduling round. See
  `BENCHMARKS.md`.
- `Hybrid::push_deferred_field_row`: dense equations excluded from
  sparse-phase scheduling and released into the dense phase with their
  pivoted-column entries substituted out in one pivot-time-ordered pass.
  Deferral changes the schedule, never the answer — rank, solution, and
  inconsistency verdicts stay identical to the eager push. `SolveStats`
  gains `deferred_rows`.
- Indexed sparse-phase scheduling: incremental active-weight maintenance
  (no per-iteration recount), weight-bucketed minimum selection, and a
  column-to-row index so a pivot's elimination visits only the rows that
  contain its column. RFC-shaped solves improve from quadratic to
  near-linear; see `BENCHMARKS.md`.
- `Hybrid::with_initial_inactive`: solver input that places a validated,
  sorted, distinct column set into the inactive set before sparse-phase
  scheduling, persisting across repeated solves. Permanently-inactive (PI)
  constructions pass their pre-inactivated columns here instead of relying
  on dynamic inactivation to find them. `SolveStats` gains
  `initial_inactivations` separating those from dynamic ones.
- `Ple::redecompose_scratch` reuses a fixed-shape decomposition's matrix,
  permutation, and rank-profile storage for allocation-free repeated
  decompositions. The replacement matrix is supplied through a zeroed
  closure-bound view, preventing stale factors from entering the next solve.
- The streaming accumulator. `Echelon<F>` absorbs one equation at a time,
  returning an `Innovation` verdict (`Innovative { pivot }` / `Dependent` /
  `Inconsistent`), maintaining rank and — with its `reduced` flag —
  substituting recovered unit rows and propagating new units backward so
  decoded variables are readable as soon as they are determined. The flag
  collapses a decoder and a recoder (forward echelon only) into one type;
  `absorb` reuses internal scratch, so a steady-state stream allocates nothing.
  It agrees with a batch `Ple` over the same rows on rank, pivot columns, and
  solution, and is order-independent.
- The hybrid sparse→dense solver. `Hybrid<F>` stores sorted sparse rows in
  binary form until a field-valued operation requires widening, applies the
  largest-component tie-break for weight-two rows, permanently inactivates
  columns into a dense `Ple` block, defers payload operations away from
  redundant rows, and back-substitutes the recovered values. Generated sparse,
  LDPC-shaped, stopping-set-shaped, and mixed-field systems agree with a full
  dense `Ple` on rank, unique solutions, and inconsistency. Deferred and eager
  application are byte-identical while deferred performs fewer counted payload
  row operations; `solve_into` is allocation-free after warm-up. See
  `BENCHMARKS.md`.
- Compact dense blocks. `SmallMatrix<F, K>` stores and factors square
  matrices of order at most 64 without pitch, a row map, or heap allocation.
  Its solve agrees with `Ple` at every order, and the one-byte, full-rank
  hybrid residual path uses it through that bound. See `BENCHMARKS.md`.
- Measured elimination tuning: shape/backend panel-width dispatch, an
  eight-pivot M4RI table path for GF(2) matrices from a measured order, and
  retained Newton–John and unblocked twins behind `internals`. Every
  production result remains byte-identical to its untuned twin. See
  `BENCHMARKS.md`.
- Optional Rayon symbol-axis parallelism for contiguous field-row updates.
  It is off by default and begins at a measured work threshold; pivot
  selection and hybrid sparse scheduling remain serial. See `BENCHMARKS.md`.
- The elimination. `Ple<F>` computes a rank-revealing `A = P·L·U·Q`,
  right-looking blocked with a rank-deficiency-safe panel factorization, and
  every derived query is a reader of it: `rank`, `det`, `rref_into`,
  `kernel_into`, `solve_into` (with a reusable `SolveScratch`), and
  `inverse_into`, plus both rank profiles. The decomposition agrees with the
  unblocked reference byte for byte on `lu`, `p`, `q`, and both profiles,
  independent of panel width.
- The GF(2) elimination. `bits::Ple` computes the same rank-revealing
  `A = P·L·U·Q` over `BitMatrix`, with a separate word-level inner loop:
  pivot search is `trailing_zeros` on the column bitmap and column
  elimination is a masked `u64` XOR with no coefficient and no
  normalization. Its derived queries mirror the dense set — `rank`, `det`
  (a `bool`), `rref_into`, `kernel_into`, `solve_into` (with a reusable
  `SolveScratch`), `inverse_into`, and both rank profiles. The same logical
  matrix carried through `bits::Ple` and through `dense::Ple<Gf8>`
  one-bit-per-byte yields identical rank, RREF, rank profiles, and kernel
  bases.
- Building blocks: triangular solves (`solve_lower_unit_into`,
  `solve_upper_into`) and matrix multiply (`mul_into`, `mul_add_into`),
  composed from `fgf::ops` row kernels.
- Containers. `Matrix<F>` over GF(2^m) with the layout invariants (32-byte
  aligned base, pitch a multiple of 32, padding zero and staying zero),
  `View` / `ViewMut` borrows with `split_rows` / `row` / `row_mut` /
  `swap_rows`, `BitMatrix` over GF(2) with `u64`-packed rows and a 64-byte
  pitch, and `Perm`, a LAPACK-style index-vector permutation with `apply` /
  `apply_inv` / `compose` / `parity`. Row exchange is an index operation on
  a row map; data moves only through `compact_rows`. Constructors validate
  geometry with checked arithmetic and return `GeometryError`.

### Changed

- Replace historical benchmark tables with paired 258V/12700K public-operation
  and competitor results; consolidate environment and reproduction notes.
- **Breaking:** rename `solve_lower_unit_into(l, b)` to
  `solve_lower_unit_assign(b, l)` and `solve_upper_into(u, b)` to
  `solve_upper_assign(b, u)`. Both overwrite their right-hand-side operand.
  Rename matrix `mul_add_into` to `mul_add` and retained-row
  `mul_add_coefficients_into` to `mul_coefficients_add`; both accumulate.
- **Breaking:** rename `Echelon::has_pivot(column)` to
  `Echelon::is_pivot(column)`, querying the retained pivot state.
- Integration tests using the experimental facade declare their feature
  requirements in the manifest. Tier runs report resolved field backends.
- Correct singular-inverse and compact-matrix indexing documentation, document
  the test allocator's unsafe obligations, and remove implementation-pinning tests.

- **Breaking:** the minimum supported Rust version is 1.93, the floor `fgf`'s
  feature gating sets. To migrate, build with 1.93 or newer; no source change
  is required.
- **Breaking:** `fgf` is taken from its published release, pinned to an exact
  version, instead of a git revision. To migrate, a consumer that pinned
  `fgf` by git revision repoints it at the published version — a git pin and
  a registry pin resolve two copies of the field types, which do not
  interoperate.
- `gfm` targets its first stable registry release as `gfm = "=1.0.0"`.
  The package allowlist carries the crate sources, its tests and benches,
  and `README.md`, `LICENSE` and `CHANGELOG.md`; local working files and CI
  stay in the repository. Package keywords describe the finite-field matrix
  surface, and the README covers installation, solving, features, and safety.
  The lockfile resolves published dependencies without local path patches.
- A solve no longer pre-sizes every working row's frozen words to the
  whole inactivated-column space. A row carries a handful of frozen
  words; the reserve asked for one per inactivated column in every row,
  allocated and never read, and paid again by every per-block solver. See
  `BENCHMARKS.md`.
- The sparse phase stops allocating per row and per column at setup. The
  column-to-row index is one arena — a span per column in a flat buffer,
  laid out from the counted supports with slack, moved to a doubled span
  only when a merge overruns it, and reused across solves of the same
  equations — and packed rows share one merge scratch instead of carrying
  two buffers each, which also shrinks every row header the pivot probe
  touches. Freezing a column and widening a row compact in place. See
  `BENCHMARKS.md`.
- A field merge whose source adds no column to the destination runs in
  place, compacting over the entries that cancel, instead of building the
  result in a second buffer and swapping. This is every merge between two
  full-width rows. See `BENCHMARKS.md`.
- The dense solve reads the rank decomposition directly when the residual
  block has full row rank, which is when its independent subset is every
  row it holds. The second assembly and the second elimination of the same
  matrix are gone. See `BENCHMARKS.md`.
- Pivot inverses ride in the pivot list instead of being searched for
  again by the release substitution, back-substitution, and the kernel
  lift. Widened rows carry their pivot coefficient in an `n`-wide list, so
  the search was a full binary search per pivot per pass.
- Back-substitution folds its sources through `fgf`'s blocked XOR
  gather: the packed rows' frozen ordinals stage into a reused `u32`
  scratch, the frozen-ordinal offset table shrinks to `u32`, and one
  `ops::add_gather_offsets` call per pivot row replaces the staged
  fat-pointer groups and all-ones `mul_add_gather`. The group batching and
  its stack array are gone. See `BENCHMARKS.md`.
- `Hybrid`'s deferred-row release accumulates in the word domain. A packed
  pivot row's coefficients are all one, so its substitution is a
  whole-vector addition of the staged factor lanes per support entry
  instead of one scalar field multiply per live lane; dead lanes are staged
  as zero so the lane loop needs no live-lane list, and frozen ordinals
  resolve to their accumulator slot through a flat table. Answers and
  schedules are unchanged. See `BENCHMARKS.md`.
- The sparse phase eliminates a pivot column whose source row is that
  column alone through a fused path: one search, one shift, and the frozen
  word XOR, with the destination's new active weight read off its list
  length instead of recounted. This is the shape of every pivot in a
  peeling schedule; the general sorted merge stays for widened
  destinations and non-unit factors.
- Back-substitution reads its sources from the dense block rather than back
  through the solution matrix. A pivot row carries its pivot column and
  inactivated columns only, so every source is an already-final dense-block
  row reachable through one offset table, with no aliasing split; sources
  are folded in groups by one gather call each, which holds the destination
  row in registers across the group.
- The weight-two tie-break sizes its union-find once and touches only its
  own edge endpoints: component sizes ride along in the union, the endpoint
  sweep is gone, and the edge scan stops at the first edge attaining the
  maximum component size. The partition, every component size, and the
  chosen edge are unchanged.
- `Hybrid`'s per-solve setup stops clearing what it does not read: the lane
  store and mask are sized rather than zeroed (the release pass zeroes the
  slots it reads unconditionally), weight queues span the maximum input
  weight instead of the column count and grow on demand, deferred rows are
  left out of the column index, and the write-only `pivot_time` array is
  removed. See `BENCHMARKS.md`.
- Deferred-row release runs in the inactive column space: substitutions
  accumulate into a `g`-wide accumulator indexed by inactive ordinal
  instead of an `n`-wide lane store, factors read straight from the seeded
  coefficients (substitutions never touch pivot columns), live lanes are
  hoisted out of the per-entry loop, and lane groups widen. Answers stay
  byte-identical under the eager/deferred differentials. See
  `BENCHMARKS.md`.
- Dependent-row verification in `Hybrid` runs in reduced form: released
  deferred rows evaluate their substituted inactive-column coefficients
  against their substituted right-hand side instead of re-walking L-wide
  input supports, and binary rows evaluate as a plain XOR of value rows.
  Per-row verdicts are equivalent identities, so inconsistency reports name
  the same row; deferral semantics and op counters are unchanged. See
  `BENCHMARKS.md`.
- Packed frozen rows in `Hybrid`: each binary sparse row splits its support
  into the columns still active in the schedule and bit-packed words over
  the inactivated columns, keyed by a global frozen ordinal; freezing moves
  entries out of the lists once at inactivation time, so later combinations
  XOR whole words. Field-valued rows keep flat lists and widen packed rows
  exactly once on first contact. Answers, schedules, and stats are
  byte-identical. See `BENCHMARKS.md`.
- GF(2) trailing updates read a panel's L-factor selector in one masked
  byte-window load (`BitMatrix::row_selector`) rather than a bounds-checked
  bit read per pivot column, and walk set bits with `trailing_zeros`.
  Combined with `fgf::bits::XorRange` preparing its XOR backend, both
  changes are byte-for-byte identical and move the M4RI table crossover to
  a higher order. See `BENCHMARKS.md`.
- The GF(2) storage domain delegates to `fgf`'s native GF(2) surface
  instead of hand-rolling its own word loops. `BitMatrix` rows are packed
  in `fgf::bits` layout (one element per bit, LSB-first within each byte),
  and every row-vector operation — whole and masked-range XOR, prefix
  clearing, zero tests — goes through `fgf::bits` kernels; the crate keeps
  only geometry, indexing, and the pivot schedule. Public API follows the
  representation: `from_rows` takes packed bytes, `row` returns `&[u8]`,
  and `row_bytes` replaces `row_words`. `fgf`'s GF(2^8) split renames the
  AES field `Gf8` → `Gf8B` (`gf8` → `gf8b`). The hot applies route through
  `fgf`'s prepared-range split — `bits::XorRange` + `xor_range_with`,
  prepared once per pivot or panel. See `BENCHMARKS.md`.

### Removed

- **Breaking:** the structured-matrix surface — `Cauchy`, `Vandermonde`,
  `batch_invert`, `cauchy_inverse_coefficients_into`, `cauchy_scratch_len`,
  and the `GeometryError::Capacity`/`Collision` variants only it produced —
  moved to the `structmat` crate. To migrate, depend on `structmat` and
  import the items from its root, matching construction failures against its
  `StructureError`; `Matrix`, `Ple`, and every other `GeometryError` variant
  are unchanged.
- **Breaking:** the polynomial-module surface — `PopovLeadingTerm`,
  `WeakPopovRow`, `WeakPopovBasis`, `WeakPopovScratch`, `weak_popov`,
  `weak_popov_scratch`, `weak_popov_basis_scratch`, and the `ReduceError`
  only they produced — moved to the `polymat` crate. To migrate, depend on
  `polymat` and import the items from its root, matching reduction failures
  against its `ReduceError`; matrices over Fq stay here. Cancelling row
  updates in the new owner use the negative leading-coefficient ratio, and a
  collision between rows of equal leading degree reduces the lower-indexed
  row, so an odd-characteristic result is corrected and a tied basis may
  reduce to a different, equally valid weak Popov form.
- **Breaking:** `poly-ring` leaves the dependency set with the Vandermonde
  inverse that needed it. The runtime set is `fgf` and optional `rayon`. To
  migrate, a consumer that reached `poly-ring` types through this crate
  depends on `poly-ring` directly or on `structmat`, which owns that inverse.
- The competitor comparison harness — its benchmark target, build script,
  link shims, and foreign differential tests — leaves this repository and its
  package. M4RI and M4RIE are GPL and FLINT and FFLAS-FFPACK are LGPL, so the
  code that links them is a development tool held outside the published tree,
  in a crate-local, git-ignored `external-bench/competitors/` package.
  `BENCHMARKS.md` keeps the measurements it produced, with the caveat that
  reproducing them means writing that harness against the installed
  libraries.

### Fixed

- Dense and bit-domain kernel, solve, and inverse results now undo multi-step
  column permutations in reverse swap order. The previous forward replay was
  only accidentally correct when the permutation was identity or involutive.
- The optional parallel row dispatcher checks its work threshold before
  asking Rayon for its thread count, so enabling `parallel` does not
  initialize the global pool or allocate on serial-sized steady-state
  operations.

## [0.0.0] - 2026-08-08

Initial scaffold. The crate exists so the containers and the decomposition
have somewhere to land; the only public surface is the error model
(`GeometryError`, `SolveError`, `ReduceError`) and the backend seam
(`backend_for`, re-exported `Backend`). One runtime dependency: `fgf`,
pinned by rev. Features: `std` + `simd` by default, an off-by-default no-op
`parallel` placeholder, and `internals` for this crate's own unstable
surface. Git-only; not published to crates.io.
