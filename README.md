> [!WARNING]
> This library was made with the help of AI. Audit the code yourself, or with
> your own agent before using.

> [!WARNING]
> `gfm` makes no constant-time guarantee. Pivot selection and sparse scheduling
> depend on input values, and field arithmetic comes from variable-time `fgf`.
> Handling secret matrices, coefficients, or payloads requires a separate audit.

# gfm — Galois Field Math

`gfm` provides matrices and linear systems over the finite fields of
[`fgf`](https://github.com/nanithefkuc/fgf): dense matrices over every field
`fgf` packs into byte lanes (`fgf::FieldBuffer`, covering prime residues, the
binary towers, and custom extensions) and bit-packed GF(2) matrices. It
supports batch factorization, streaming equations, and sparse systems with
dense residual blocks for the matrix layer underneath erasure coding.

| Main property | What it provides |
| --- | --- |
| Rank-revealing factorization | Reusable PLE/PLUQ decompositions for rank, determinant, RREF, nullspace, solve, and inverse. |
| Two storage domains | Packed field-element matrices and bit-packed GF(2) matrices. |
| Streaming equations | An echelon accumulator reports innovative, dependent, and inconsistent equations. |
| Hybrid solving | Sparse binary and field-valued equations, initial inactive columns, and deferred dense rows. |
| Reusable workspace | `SolveScratch` for repeated `solve_into`, `bits::PleScratch` for bit decomposition, and fixed-shape refactorization. |
| Runtime SIMD | Row operations use `fgf`'s selected field kernels. |
| Portable builds | `no_std` with `alloc`; no architecture-specific compiler flags required. |

`gfm` is a solver, not a codec. It owns matrix layouts and composes field
arithmetic from [`fgf`](https://github.com/nanithefkuc/fgf). Structured matrices
such as Cauchy and Vandermonde belong to `structmat`; polynomial-matrix
reduction belongs to [`polymat`](https://github.com/nanithefkuc/polymat).
Consumers own wire formats, shards, and recovery protocols.

## Installation

The minimum supported Rust version is 1.93, edition 2024. Examples use the
same `fgf` release as the library so field types match:

```toml
[dependencies]
gfm = "=2.2.0"
fgf = "=4.3.0"
```

For portable `no_std` execution, matrix storage still requires `alloc`:

```toml
[dependencies]
gfm = { version = "=2.2.0", default-features = false }
fgf = { version = "=4.3.0", default-features = false }
```

## Quick start

Factor a matrix once, then solve using reusable workspace. This system is over
GF(256) with the AES reduction polynomial; addition is XOR:

```rust
use fgf::FiniteField;
use fgf::binary::{AES, Polynomial};
use gfm::dense::{Matrix, Ple, SolveScratch};

type Gf8 = FiniteField<2, 8, Polynomial<AES>>;

// x + y = 3, y = 2, so x = 1.
let a = Matrix::<Gf8>::from_rows(2, 2, &[1, 1, 0, 1]).unwrap();
let rhs = Matrix::<Gf8>::from_rows(2, 1, &[3, 2]).unwrap();
let factor = Ple::decompose(a);
assert_eq!(factor.rank(), 2);

let mut solution = Matrix::<Gf8>::zeros(2, 1).unwrap();
let mut solve_scratch = SolveScratch::new();
factor.solve_into(&rhs, &mut solution, &mut solve_scratch).unwrap();
assert_eq!(solution.row(0), &[1]);
assert_eq!(solution.row(1), &[2]);
```

`Ple::decompose` consumes the input matrix. The factorization can solve further
right-hand sides without changing the coefficients. `Ple::redecompose` reuses
its storage for a new matrix of the same shape; its closure receives a zeroed
`ViewMut` to fill. Output storage is separate from the reusable factorization.

## Matrices and decompositions

| Surface | Contract |
| --- | --- |
| `dense::Matrix<F>` | Owning dense matrix of packed field elements. |
| `bits::BitMatrix` | Owning GF(2) matrix with one element per bit. |
| `dense::Perm` | Index-vector permutations with application, inverse application, composition, and parity. |
| `dense::Ple<F>` / `bits::Ple` | Rank-revealing factorization in the dense or bit-packed storage domain; `dense::Ple::redecompose` hands its fill closure a shape-preserving `dense::ViewMut`. |
| `dense::SmallMatrix<F, K>` | Compact square matrices within the documented order bound. |
| `dense::solve_lower_unit_assign` / `dense::solve_upper_assign` | Triangular solves in place, with the destination first. |
| `dense::mul_into` / `dense::mul_add` | Matrix multiplication into an output or accumulated into it. |

A decomposition provides `rank`, `det`, `rref_into`, `right_kernel_into`,
`solve_into`, `inverse_into`, its pivot rows, and the column rank profile. Rank deficiency
is a normal result, not a decomposition error. Dense `solve_into` chooses the
solution with free variables zero; an inconsistent system returns
`InconsistentError` without changing its output, and `inverse_into` returns
`SingularError` for a rank-deficient square matrix. `SmallMatrix::solve_into`
also returns `SingularError` for a rank-deficient coefficient matrix.
Matrix and echelon constructors return `CapacityError` when the requested
geometry cannot be represented. A malformed operand shape panics naming
the operation.

The [dense module](https://docs.rs/gfm/latest/gfm/dense/index.html) defines the
field-element matrix API; the
[bits module](https://docs.rs/gfm/latest/gfm/bits/index.html) provides the GF(2)
counterpart.

## Streaming and sparse systems

`incremental::Echelon<F>` absorbs equations one at a time and returns an
`incremental::Innovation` verdict: innovative, dependent, or inconsistent. The
constructor takes coefficient and right-hand-side widths in field elements,
while the packed buffers passed to `absorb` hold those widths times `F::BYTES`.
`incremental::EchelonMode::Forward` retains forward-echelon rows for recoding;
`incremental::EchelonMode::PropagateUnits` substitutes recovered unit rows and reports a
sound subset of the determined coordinates. It is not RREF and need not
report every determined coordinate; callers that need all of them use an
exact route such as `Ple::rref_into`.

`hybrid::Hybrid<F>` accepts binary or field-valued sparse equations and reduces
the residual system through a dense factorization. Initial inactive columns and
deferred dense rows describe which equations participate in sparse scheduling.
A graph crate or codec feeds its own equation store through
`hybrid::SparseEquationSource`, whose `for_each_equation` method visits
`hybrid::SparseEquation` values.
`solve_into` re-analyzes the system; `replace_rhs` and `resolve_into` explicitly
reuse coefficient analysis for changed payloads.

The [incremental module](https://docs.rs/gfm/latest/gfm/incremental/index.html)
and [hybrid module](https://docs.rs/gfm/latest/gfm/hybrid/index.html) define
input validation, storage reuse, and solution access.

## Features

| Feature | Effect |
| --- | --- |
| default | enables `std` and runtime-dispatched `simd` |
| `alloc` | forwards `fgf/alloc`; does not require `std` |
| `std` | enables `fgf` runtime support; implies `alloc` |
| `simd` | enables `fgf` architecture kernels; implies `std` |
| `simd512` | enables `fgf`'s AVX-512 kernels on capable x86-64 hosts; implies `simd` |
| `parallel` | optional Rayon symbol-axis row updates; implies `std` and is off by default |
| `internals` | re-export-only facade of implementation types and tuning APIs |

The crate is always `no_std` plus `alloc`: owning matrices allocate, and
`extern crate alloc` is unconditional. Enabling `alloc` compiles `fgf`'s
allocator-using surface alongside this crate's; it does not require `std`.
Without default features, portable kernels serve every operation. Nothing
behind `internals` is a compatibility promise; those APIs may change
or disappear in any release.

## Platforms and backends

`fgf::backend_for::<F>()` reports `fgf`'s strategy summary for a particular
field, not the tier serving every individual operation. `gfm`'s stable API
exposes no backend query and no backend type: its blocking policy reads
`fgf`'s answer, adds no detector, and does not re-export the selector.
`fgf` ships SIMD kernels for x86-64 only; every other target runs its portable
scalar bodies, and not every field has a vector strategy.

[`simdispatch`](https://github.com/nanithefkuc/simdispatch) owns detection and
the downgrade-only `SIMD_BACKEND` override. It may request a weaker backend
at process startup; unsupported upgrades are ignored.

## Layout and safety

Dense rows use `fgf`'s little-endian field encodings. `Matrix<F>` owns a
32-byte-aligned base, a pitch that is a multiple of 32 bytes, and zero padding.
`BitMatrix` uses `fgf::ops::bits`'s LSB-first bit encoding with a pitch that is a
multiple of 64 bytes. Logical row exchanges use a row map; `compact_rows`
restores contiguous physical row order.

The library enforces `#![forbid(unsafe_code)]`; its dependencies supply the
architecture-specific row kernels (see [UNSAFE.md](https://github.com/nanithefkuc/gfm/blob/main/UNSAFE.md)
for the test-only allocation-counting adapter). Safe memory access does not
imply constant-time execution: data-dependent pivots, scheduling, and field
operations remain visible to timing analysis.

## Performance

[BENCHMARKS.md](https://github.com/nanithefkuc/gfm/blob/main/BENCHMARKS.md)
records public-operation measurements and competitor comparisons. The public
benchmark targets are `hybrid` and `rfc_scale`; `tuning` and `parallel` also
exercise implementation details whose timings stay outside the public record.
Pin benchmark runs to an isolated core via `ETALE_CORE` with
`RAYON_NUM_THREADS=1`; see `BENCHMARKS.md` for reproduction commands and
competitor harness requirements.

## Building

```sh
cargo build
cargo test --all-features
```

From the repository, [`just`](https://github.com/casey/just) provides the full
verification surface (`just --list`): `just test` runs the test suite and
`just validate` runs the complete pull-request gate, including coverage.

## License

MIT — see [LICENSE](https://github.com/nanithefkuc/gfm/blob/main/LICENSE).
