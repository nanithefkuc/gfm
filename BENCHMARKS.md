# Benchmarks

Public API timings. Two campaigns are recorded: the current 2026-12-20
`gfm` 2.3.0 / `fgf` 4.5.0 campaign and the 2026-09-20 `gfm` 1.0.0 / `fgf`
1.1.1 campaign retained for its low-rank dense and computer-algebra
comparisons. Paired cells are independent per-host measurements, written
`Golden Cove/Willow Cove`, not paired ratios. `-` means unavailable.

## Environment (2026-12-20, `fgf` 4.5.0)

| Host | CPU | Operating system | Rust | Pinned CPU |
| --- | --- | --- | --- | --- |
| Golden Cove | Intel Core i7-12700K | CachyOS, Linux 7.2.6-1-cachyos | 1.100.1 (20ddd0171 2026-11-25) | 8, `ETALE_CORE=8`, isolated |
| Willow Cove | Intel Core i5-1135G7 | Arch Linux, Linux 7.2.7-arch1-1 | 1.100.1 (20ddd0171 2026-11-25) | 3, `ETALE_CORE=3`, isolated |

| Setting | Value |
| --- | --- |
| Crate | `gfm` 2.3.0 working tree on `perf/v2.3-arena-and-level3` (based on `f9812d0`), `fgf = "4.5.0"` |
| Dependencies | Criterion 0.8.2, Rayon 1.12.0 |
| Build | `--all-features` on Willow Cove (all suites) and on Golden Cove `tuning_pub` / `rfc_scale` deferred; `--features internals` on Golden Cove `hybrid` and `rfc_scale` (`lt_only`, `lt_hdpc_eager`); thin LTO, one codegen unit, no custom `RUSTFLAGS` |
| Serial threads | `RAYON_NUM_THREADS=1`, `setarch -R`, pinned to `ETALE_CORE` |
| Resolved field backend | `V3GfniCrypto` on Golden Cove; `V4x` on Willow Cove (both for `gf8b`, `gf8d`, `gf16`, `gf32`, `gf64`) |
| Aggregation | Median of 3 interleaved ABBA paired Criterion medians for `hybrid`, `dense_ple_full_rank_*`, `bits_ple`, and `small_matrix_*`; one interleaved AB Criterion run (10 samples) for `rfc_scale` |
| Precision | Three significant figures |

## Hybrid versus dense solve

1040 equations over 1000 unknowns, 1024-byte symbols, LT-degree binary
coefficients, zero right-hand side.

| Field | `Hybrid::solve_into` (ms) | `Ple::decompose` + `Ple::solve_into` (ms) |
| --- | --- | --- |
| `Gf8B` | 0.456/0.793 | 5.18/7.12 |
| `Gf8D` | 0.456/0.739 | 5.23/6.97 |

Hybrid reuses populated state and output buffers. The dense arm includes
matrix cloning and a fresh decomposition, reusing output and scratch.

## Dense decomposition

### Full-rank (2026-12-20)

Square matrices, including input cloning and result drop. Each fixture is a
verified full-rank unit-lower times unit-upper product.

| Order | `Gf8B` (µs) | `Gf8D` (µs) | `Gf16` (µs) |
| --- | --- | --- | --- |
| 128 | 110/219 | 111/224 | 203/356 |
| 256 | 463/920 | 467/938 | 892/1510 |
| 512 | 2280/4290 | 2240/4410 | 5390/8910 |
| 1024 | 10200/17900 | 10100/18500 | 26200/40200 |

### Low-rank (2026-09-20, historical)

These are the `gfm` 1.0.0 / `fgf` 1.1.1 low-rank fixtures, measured under
the historical environment recorded below. They are not comparable with the
full-rank rows and are retained as the original record.

| Order | Rank | `Ple::decompose` (µs) |
| --- | --- | --- |
| 128 | 2 | 13.9/13.8 |
| 256 | 1 | 53.9/48.9 |
| 512 | 1 | 224/185 |
| 1024 | 1 | 1010/994 |

## Bit-packed GF(2) decomposition

`bits::Ple::decompose` on deterministic dense GF(2) inputs, including input
cloning and result drop, with reused scratch. Decomposition rank is a result
of the input and is not constrained.

| Order | Time (µs) |
| --- | --- |
| 64 | 10.4/22.2 |
| 128 | 57.5/111 |
| 192 | 138/245 |
| 224 | 185/328 |
| 256 | 234/414 |
| 512 | 918/1600 |
| 1024 | 3420/6180 |

## Small-matrix solve

Full-rank square coefficients, 1024 right-hand-side columns. Each call
includes preparation — `SmallMatrix::from_matrix` or `Ple::decompose` — and
the solve; outputs are preallocated and `SolveScratch` is reused. `SmallMatrix`
applies only to the measured octet presentations (`Gf8B`, `Gf8D`).

| Order | `Gf8B` `SmallMatrix` (µs) | `Gf8B` `Ple` (µs) | `Gf8D` `SmallMatrix` (µs) | `Gf8D` `Ple` (µs) |
| --- | --- | --- | --- | --- |
| 4 | 0.258/0.473 | 0.413/0.784 | 0.241/0.478 | 0.389/0.786 |
| 8 | 1.16/2.10 | 1.50/2.80 | 1.10/2.11 | 1.42/2.80 |
| 16 | 5.17/9.17 | 6.37/11.6 | 4.82/9.24 | 6.00/11.7 |
| 24 | 11.4/20.0 | 11.9/20.6 | 10.6/20.1 | 11.5/21.0 |
| 32 | 21.0/36.9 | 21.2/36.9 | 19.5/37.2 | 20.6/37.4 |
| 48 | 46.3/81.9 | 43.2/73.1 | 43.2/83.0 | 42.5/73.7 |
| 64 | 82.1/152 | 76.5/126 | 78.7/150 | 74.9/127 |

## Hybrid scale (`rfc_scale`)

Synthetic LT-degree rows plus `ceil(sqrt(columns)) + 8` overhead rows,
64-byte symbols, zero right-hand side, output allocation included. HDPC rows
repeat one coefficient vector. The eager and deferred arms differ only in
when the dense band is applied. These are solver workloads, not complete
RFC 6330 codec measurements.

| Rows supplied | Columns | HDPC rows | `Gf8B` (ms) | `Gf8D` (ms) |
| --- | --- | --- | --- | --- |
| LT only | 1000 | 0 | 0.236/0.416 | 0.238/0.409 |
| LT only | 5000 | 0 | 1.46/2.65 | 1.37/2.47 |
| LT only | 10000 | 0 | 3.78/6.53 | 3.63/6.16 |
| LT only | 20000 | 0 | 8.82/17.2 | 8.51/16.5 |
| Eager HDPC | 500 | 33 | 6.27/12.3 | 6.03/12.3 |
| Eager HDPC | 1000 | 58 | 34.0/67.2 | 33.3/67.2 |
| Eager HDPC | 2000 | 108 | 243/477 | 234/475 |
| Eager HDPC | 4000 | 208 | 2020/3600 | 2000/3600 |
| Deferred HDPC | 500 | 33 | 0.254/0.433 | 0.251/0.430 |
| Deferred HDPC | 1000 | 58 | 0.548/1.12 | 0.540/1.09 |
| Deferred HDPC | 2000 | 108 | 1.66/3.40 | 1.60/3.37 |
| Deferred HDPC | 4000 | 208 | 5.27/11.1 | 5.07/11.2 |
| Deferred HDPC | 20000 | 1008 | 127/281 | 126/278 |
| Deferred HDPC | 56403 | 108 | 81.0/177 | 79.7/174 |
| Deferred HDPC | 56403 | 2828 | 1050/2300 | 1010/2250 |

The 56403/108 row is the `lt_hdpc_deferred_b108` case, a fixed 108-row band;
the 56403/2828 row is the shaped `8 + columns / 20` band.

## Retained algorithm selections (2026-12-20, `fgf` 4.5.0)

| Selection | Location | Kind | Retained value |
| --- | --- | --- | --- |
| `panel_width` | `src/blocking.rs` | tuned geometry | `BINARY_BLOCK_MIN_ORDER = 257`: `1` (single-pass unblocked) for order `< 257` and for unit characteristic-2 `{0, 1}` matrices; for order `>= 257`, `64`/`32` (`Gf8B`, `Gf8D`) and `32`/`16` (`Gf16`) on (`V4x`, `V3GfniCrypto`) / (`V3`, `V2`) respectively; `32` for `Mersenne31`/`Goldilocks` and `F::BYTES >= 4` with order `>= WIDE_BLOCK_MIN_ORDER` (32) on `V3`+ |
| `M4RI_CROSSOVER` | `src/bits/ple.rs` | algorithm crossover | 192 |
| `SLAB_WIDTH` | `src/bits/ple.rs` | tuned geometry | 8, held fixed in the `M4RI_CROSSOVER` sweep; no width sweep recorded |
| `SmallMatrix` | `src/dense/small.rs` | algorithm crossover | `K <= 64`, measured octet presentations only (`Hybrid` uses compiled sparse `L`/`U` factors) |
| `PAR_MIN_BYTES` | `src/row_ops.rs` | algorithm crossover | 2 MiB |
| `STACK_GATHER` | `src/incremental/echelon.rs` | fixed structural bound | 64, the stack buffer capacity; not a measured crossover |

The internal tuning-twin sweeps behind these selections — `benches/tuning.rs`
`dense_dispatch_*` / `bits_m4ri` and `benches/parallel.rs` — are kept out of
this public record by policy; their reproduction commands appear under
[Reproduction](#reproduction).

### `SmallMatrix`

The `SmallMatrix` versus `Ple` table above covers orders 4 through 64 for
both measured octet presentations on both hosts. `SmallMatrix` is restricted
to `K <= 64` and `is_measured_octet::<F>()`; every other presentation takes
the general decomposition.

## Rank against computer-algebra libraries (2026-09-20)

Square rank over deterministic dense inputs. Every arm builds its own matrix
from one immutable input inside the timed region, so import and allocation
costs are included for all libraries. The `gfm` arms are
`BitMatrix::from_rows` with `bits::Ple::decompose` for GF(2), and
`Matrix::from_rows` with `Ple::decompose` for GF(256).

| Field | Order | `gfm` (µs) | M4RI (µs) | FFLAS-FFPACK (µs) | M4RIE (µs) | FLINT (µs) |
| --- | --- | --- | --- | --- | --- | --- |
| GF(2) | 128 | 52.0/61.5 | 67.4/86.1 | 975/870 | - | - |
| GF(2) | 256 | 337/317 | 344/323 | 4950/4540 | - | - |
| GF(2) | 512 | 1300/1170 | 1530/1340 | 31900/27600 | - | - |
| GF(256) | 128 | 148/129 | - | - | 476/490 | 22400/20500 |
| GF(256) | 256 | 637/540 | - | - | 1320/1230 | 118000/108000 |
| GF(256) | 512 | 3060/2440 | - | - | 5410/4510 | 616000/556000 |

| Library | Version | Entry point | Field | License |
| --- | --- | --- | --- | --- |
| M4RI | 20260122 | `mzd_echelonize` | GF(2) | GPL |
| FFLAS-FFPACK | 2.5.0 | `FFPACK::Rank` over `Givaro::Modular` | GF(2) | LGPL |
| M4RIE | 20250128 | `mzed_ple` | GF(256), `0x11B` | GPL |
| FLINT | 3.6.0 | `fq_nmod_mat_lu` | GF(256), `0x11B` | LGPL |

All four are copyleft, so the comparison harness and its adapters are
neither distributed with this crate nor part of its build; only the measured
numbers appear here. Reproducing the comparison means rebuilding an
equivalent harness against these versions. FLINT and M4RIE were configured
with the `0x11B` reduction polynomial, matching `Gf8B`, so element encodings
agree byte for byte. Each arm's rank was checked against `gfm` before
timing, and all arms ran single-threaded.

## Environment (2026-09-20, historical)

The low-rank dense table and the computer-algebra comparison above were
measured in this campaign.

| Host | CPU | Operating system | Rust | Pinned CPU |
| --- | --- | --- | --- | ---: |
| Lunar Lake | Intel Core Ultra 7 258V | Arch Linux, Linux 7.2.4 | 1.98.0 | 3 |
| Golden Cove | Intel Core i7-12700K | CachyOS, Linux 7.2.3 | 1.98.1 | 8, isolated |

| Setting | Value |
| --- | --- |
| Crate | `gfm` 1.0.0 working tree, fingerprint `2a0ca732b0de086b` |
| Dependencies | `fgf` 1.1.1, Criterion 0.8.2 |
| Build | `--all-features`, thin LTO, one codegen unit, no custom `RUSTFLAGS` |
| Threads | `RAYON_NUM_THREADS=1`; affinity verified per process |
| Field | `Gf8B` — GF(256) under the AES polynomial `0x11B` |
| Resolved backend | `v3_gfni_crypto` on both hosts |
| Aggregation | Median of five per-run Criterion medians, three significant figures |

The measured tree is a working snapshot rather than a release commit, and
`just test` passed on both hosts before timing.

## Unavailable coverage

| Operation | Scope | Time |
| --- | --- | ---: |
| `bits::Ple` solve, kernel, inverse | GF(2) factorization outputs | - |
| `Ple::decompose` | `Gf32`, `Gf64` | - |
| `Echelon` | Incremental row insertion | - |

`bits::Ple::decompose` and dense `Ple::decompose` for `Gf8B`, `Gf8D`, and
`Gf16` are covered above. `SmallMatrix` is measured only for `Gf8B` and
`Gf8D`. The benchmark targets carry no public-path cases for the remaining
operations.

## Reproduction

Set `ETALE_CORE` to the host's pinned core and run from the crate root.
The regression runs save three baselines; the scale and tuning-twin runs save
one.

```sh
export ETALE_CORE=<cpu> RAYON_NUM_THREADS=1
for run in 1 2 3; do
    just _bench-run hybrid --noplot --save-baseline "pub-$run"
    just _bench-run tuning --noplot --save-baseline "pub-$run" \
        "'^(dense_ple_full_rank_(gf8b|gf8d|gf16)/|bits_ple/|small_matrix_(gf8b|gf8d)/)'"
done
just _bench-run rfc_scale --noplot --save-baseline pub-1
just _bench-run tuning --noplot --save-baseline fgf410-1 \
    "'^(dense_dispatch_|bits_m4ri/)'"

# Parallel placement: unpinned, all 8 logical CPUs, explicit pools.
unset ETALE_CORE RAYON_NUM_THREADS
just _bench-run parallel --noplot --save-baseline fgf410-1
```

| Detail | Value |
| --- | --- |
| Source of each number | `median.point_estimate` in `target/criterion/**/<baseline>/estimates.json`, in nanoseconds |
| Samples | 10 per case per run |
| Warm-up / measurement | hybrid 3 s/5 s; full-rank dense 3 s/3 s; bit decomposition 3 s/3 s; small 0.5 s/1 s; scale 1 ms/5 s; crossover 3 s/3 s; parallel scaling 1 s/3 s, threshold 1 s/2 s; Criterion extends slow cases |

Paired cells are independent per-host measurements, not paired ratios, and
no cross-host speedup or across-run confidence interval is reported.
