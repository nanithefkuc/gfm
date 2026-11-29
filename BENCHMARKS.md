# Benchmarks

Public API timings. Two campaigns are recorded: the current 2026-11-29
`gfm` 2.0.0 / `fgf` 4.1.0 campaign and the 2026-09-20 `gfm` 1.0.0 / `fgf`
1.1.1 campaign retained for its low-rank dense and computer-algebra
comparisons. Paired cells are independent per-host measurements, written
`Lunar Lake/zbox`, not paired ratios. `-` means unavailable.

## Environment (2026-11-29, `fgf` 4.1.0)

| Host | CPU | Operating system | Rust | Pinned CPU |
| --- | --- | --- | --- | --- |
| Lunar Lake | Intel Core Ultra 7 258V | Arch Linux, Linux 7.3.6-arch1-1 | 1.99.1 (58cf8f9c3 2026-10-13) | 3, `taskset -c 3`, not isolated |
| Tiger Lake (`zbox`) | Intel Core i5-1135G7 | Arch Linux, Linux 7.2.7-arch1-1 | 1.98.1 (48a229cea 2026-09-01) | 3, `nosmt` + `isolcpus=3`, locked 3.0 GHz |

| Setting | Value |
| --- | --- |
| Crate | `gfm` 2.0.0 working tree on `v2/tuning`, `fgf = "=4.1.0"` |
| Dependencies | Criterion 0.8.2, Rayon 1.12.0 |
| Build | `--all-features`, thin LTO, one codegen unit, no custom `RUSTFLAGS` |
| Serial threads | `RAYON_NUM_THREADS=1`, pinned to CPU 3 on both hosts |
| Resolved field backend | `V3GfniCrypto` on 258V; `V4x` on `zbox` (both for `gf8b`, `gf8d`, `gf16`, `gf32`, `gf64`) |
| Aggregation | Median of 3 per-run Criterion medians (`pub-1`..`pub-3`) for `hybrid`, `dense_ple_full_rank_*`, `bits_ple`, and `small_matrix_*`; one Criterion run (10 samples) for `rfc_scale`, `parallel`, and the crossover sweeps |
| Precision | Three significant figures |

Parallel worker placement is recorded separately from the serial campaign:
the parallel row-update measurements are unpinned across all 8 logical CPUs
of the Core Ultra 7 258V, with `FEC_GOLDEN_CORE` and `RAYON_NUM_THREADS`
unset and explicit `ThreadPoolBuilder` pools of 1, 2, 4, and 8 threads.
`zbox` is a single-core isolated host and has no parallel placement
measurement.

## Hybrid versus dense solve

1040 equations over 1000 unknowns, 1024-byte symbols, LT-degree binary
coefficients, zero right-hand side.

| Field | `Hybrid::solve_into` (ms) | `Ple::decompose` + `Ple::solve_into` (ms) |
| --- | --- | --- |
| `Gf8B` | 0.431/0.631 | 10.3/12.1 |
| `Gf8D` | 0.423/0.612 | 10.1/12.1 |

Hybrid reuses populated state and output buffers. The dense arm includes
matrix cloning and a fresh decomposition, reusing output and scratch.

## Dense decomposition

### Full-rank (2026-11-29)

Square matrices, including input cloning and result drop, with reused
scratch. Each fixture is a verified full-rank unit-lower times unit-upper
product.

| Order | `Gf8B` (µs) | `Gf8D` (µs) | `Gf16` (µs) |
| --- | --- | --- | --- |
| 128 | 212/357 | 215/352 | 408/478 |
| 256 | 992/1570 | 1010/1560 | 1840/2230 |
| 512 | 4560/6510 | 4820/6460 | 8340/9620 |
| 1024 | 23200/27700 | 23600/27900 | 43100/47500 |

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
| 64 | 18.1/28.7 |
| 128 | 78.4/144 |
| 192 | 241/366 |
| 224 | 340/495 |
| 256 | 469/639 |
| 512 | 1860/2400 |
| 1024 | 7400/9400 |

## Small-matrix solve

Full-rank square coefficients, 1024 right-hand-side columns. Each call
includes preparation — `SmallMatrix::from_matrix` or `Ple::decompose` — and
the solve; outputs are preallocated and PLE scratch is reused. `SmallMatrix`
and the `Hybrid` compact-block path apply only to the measured octet
presentations (`Gf8B`, `Gf8D`).

| Order | `Gf8B` `SmallMatrix` (µs) | `Gf8B` `Ple` (µs) | `Gf8D` `SmallMatrix` (µs) | `Gf8D` `Ple` (µs) |
| --- | --- | --- | --- | --- |
| 4 | 0.319/0.474 | 0.540/0.803 | 0.333/0.482 | 0.551/0.800 |
| 8 | 1.44/2.04 | 1.96/2.81 | 1.46/2.04 | 2.00/2.83 |
| 16 | 6.38/9.25 | 8.32/11.8 | 6.49/9.15 | 8.28/11.8 |
| 24 | 14.4/20.3 | 17.8/24.6 | 14.4/19.8 | 17.8/24.5 |
| 32 | 26.0/35.9 | 32.0/43.7 | 26.0/35.9 | 32.2/44.1 |
| 48 | 59.0/83.6 | 72.4/97.7 | 59.5/82.9 | 72.0/97.8 |
| 64 | 109/149 | 131/175 | 111/153 | 132/176 |

## Hybrid scale (`rfc_scale`)

Synthetic LT-degree rows plus `ceil(sqrt(columns)) + 8` overhead rows,
64-byte symbols, zero right-hand side, output allocation included. HDPC rows
repeat one coefficient vector. The eager and deferred arms differ only in
when the dense band is applied. These are solver workloads, not complete
RFC 6330 codec measurements.

| Rows supplied | Columns | HDPC rows | `Gf8B` (ms) | `Gf8D` (ms) |
| --- | --- | --- | --- | --- |
| LT only | 1000 | 0 | 0.240/0.344 | 0.256/0.351 |
| LT only | 5000 | 0 | 1.59/2.35 | 1.69/2.30 |
| LT only | 10000 | 0 | 3.87/5.84 | 4.04/5.75 |
| LT only | 20000 | 0 | 8.81/15.0 | 9.24/14.9 |
| Eager HDPC | 500 | 33 | 7.10/11.9 | 7.17/12.0 |
| Eager HDPC | 1000 | 58 | 41.5/64.4 | 42.8/68.8 |
| Eager HDPC | 2000 | 108 | 287/443 | 298/476 |
| Eager HDPC | 4000 | 208 | 2200/3340 | 2230/3590 |
| Deferred HDPC | 500 | 33 | 0.382/0.670 | 0.388/0.665 |
| Deferred HDPC | 1000 | 58 | 1.01/2.05 | 1.06/2.12 |
| Deferred HDPC | 2000 | 108 | 3.53/7.12 | 3.54/7.18 |
| Deferred HDPC | 4000 | 208 | 13.1/26.5 | 13.8/26.4 |
| Deferred HDPC | 20000 | 1008 | 314/641 | 314/590 |
| Deferred HDPC | 56403 | 108 | 137/278 | 138/256 |
| Deferred HDPC | 56403 | 2828 | 2620/5340 | 2670/5340 |

The 56403/108 row is the `lt_hdpc_deferred_b108` case, a fixed 108-row band;
the 56403/2828 row is the shaped `8 + columns / 20` band.

## Parallel row update

Separate from the serial campaign: unpinned Core Ultra 7 258V, 8 logical
CPUs, explicit Rayon pools. `zbox` is single-core isolated and reports `-`.

### Threshold (`64 KiB`..`8 MiB`)

Contiguous `mul_add` over one row; the parallel arms call the chunk splitter
directly, bypassing the `PAR_MIN_BYTES` short-circuit.

| Contiguous bytes | `Gf8B` serial (µs) | `Gf8B` 4 threads (µs) | `Gf8B` 8 threads (µs) | `Gf8D` serial (µs) | `Gf8D` 4 threads (µs) | `Gf8D` 8 threads (µs) | `zbox` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 65536 | 1.54 | 9.52 | 9.33 | 1.72 | 9.19 | 9.82 | - |
| 131072 | 3.57 | 14.2 | 11.6 | 3.43 | 12.7 | 12.4 | - |
| 262144 | 7.14 | 18.5 | 14.9 | 8.28 | 18.8 | 16.8 | - |
| 524288 | 13.4 | 18.8 | 22.5 | 12.7 | 24.2 | 27.2 | - |
| 1048576 | 27.2 | 38.9 | 37.5 | 29.6 | 36.5 | 42.5 | - |
| 2097152 | 153 | 70.9 | 61.2 | 127 | 71.2 | 66.7 | - |
| 4194304 | 286 | 182 | 120 | 338 | 177 | 131 | - |
| 8388608 | 629 | 417 | 273 | 747 | 423 | 286 | - |

### Thread scaling at 8 MiB

| Threads | `Gf8B` (ms) | `Gf8B` `zbox` | `Gf8D` (ms) | `Gf8D` `zbox` |
| --- | --- | --- | --- | --- |
| 1 | 0.567 | - | 0.556 | - |
| 2 | 0.328 | - | 0.387 | - |
| 4 | 0.256 | - | 0.424 | - |
| 8 | 0.266 | - | 0.275 | - |

## Algorithm selections and crossovers (2026-11-29, `fgf` 4.1.0)

| Selection | Location | Kind | Retained value |
| --- | --- | --- | --- |
| `panel_width` | `src/blocking.rs` | tuned geometry | 64 for order `<= 128` on `V3GfniCrypto` and `V4x` for `Gf8B`, `Gf8D`, `Gf16`; 1 otherwise |
| `M4RI_CROSSOVER` | `src/bits/ple.rs` | algorithm crossover | 192 |
| `SLAB_WIDTH` | `src/bits/ple.rs` | tuned geometry | 8, held fixed in the `M4RI_CROSSOVER` sweep; no width sweep recorded |
| `SmallMatrix` and `Hybrid::use_small` | `src/dense/small.rs`, `src/hybrid/solve.rs` | algorithm crossover | `K <= 64`, measured octet presentations only |
| `PAR_MIN_BYTES` | `src/row_ops.rs` | algorithm crossover | 2 MiB |
| `RELEASE_LANES` | `src/hybrid/solve.rs` | fixed structural bound | 64, the `u64` bitmask width; not a measured crossover |
| `STACK_GATHER` | `src/incremental/echelon.rs` | fixed structural bound | 64, the stack buffer capacity; not a measured crossover |

### `panel_width`

Full-rank decomposition with an explicit panel width of 1 (unblocked AXPY)
against 64. Times are µs, `Lunar Lake/zbox`.

| Order | Field | Unblocked | `blocked_64` |
| --- | --- | --- | --- |
| 32 | `Gf8B` | 15.2/24.9 | 9.55/15.2 |
| 64 | `Gf8B` | 60.3/96.8 | 37.1/60.0 |
| 128 | `Gf8B` | 234/386 | 214/356 |
| 256 | `Gf8B` | 990/1560 | 1040/1530 |
| 32 | `Gf8D` | 15.3/24.7 | 9.31/15.3 |
| 64 | `Gf8D` | 56.7/96.9 | 37.3/61.3 |
| 128 | `Gf8D` | 237/384 | 211/352 |
| 256 | `Gf8D` | 995/1550 | 1160/1540 |
| 32 | `Gf16` | 27.4/32.5 | 16.4/20.8 |
| 64 | `Gf16` | 104/133 | 68.3/85.6 |
| 128 | `Gf16` | 429/538 | 397/485 |
| 256 | `Gf16` | 1810/2260 | 1770/2170 |

The retained shared bound is 128: `blocked_64` is lower at every measured
order through 128. At 256 the comparison is mixed — unblocked is lower for
both fields on 258V, while `zbox` and both `Gf16` hosts favor `blocked_64` —
so 256 does not extend the shared bound.

Noise controls at order 128, unblocked, on the same fixture class. Times are
µs, `Lunar Lake/zbox`.

| Field | `control_a` | `control_b` |
| --- | --- | --- |
| `Gf8B` | 242/386 | 239/388 |
| `Gf8D` | 255/385 | 255/383 |
| `Gf16` | 418/539 | 417/537 |

### `M4RI_CROSSOVER` and `SLAB_WIDTH`

`bits::Ple` decomposition, plain bulk mode against M4RI. Both arms use
`SLAB_WIDTH` 8; the sweep selects the bulk mode at 192. Times are µs,
`Lunar Lake/zbox`.

| Order | Plain | M4RI |
| --- | --- | --- |
| 64 | 19.1/28.8 | 30.5/43.3 |
| 128 | 74.5/143 | 94.0/156 |
| 160 | 144/251 | 148/256 |
| 192 | 240/381 | 228/365 |
| 224 | 372/538 | 341/496 |
| 256 | 501/717 | 467/640 |
| 384 | 1270/1700 | 1070/1390 |
| 512 | 2310/3060 | 1860/2410 |
| 1024 | 9620/12600 | 7500/9420 |

Plain is lower at 160 on both hosts; M4RI is lower at 192 on both.

### `SmallMatrix` and `Hybrid::use_small`

The `SmallMatrix` versus `Ple` table above covers orders 4 through 64 for
both measured octet presentations on both hosts. `SmallMatrix` is lower at
every measured order, and the compact path is restricted to `K <= 64` and
`is_measured_octet::<F>()`; every other presentation takes the general
decomposition.

### `PAR_MIN_BYTES`

From the threshold table: at 1 MiB the serial kernel is faster than both
parallel arms for `Gf8B` and `Gf8D` on the unpinned 258V; at 2 MiB the
4-thread and 8-thread arms are faster. The retained bound is 2 MiB.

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
`Gf16` are covered above. `SmallMatrix` and the `Hybrid` compact-block path
are measured only for `Gf8B` and `Gf8D`. The benchmark targets carry no
public-path cases for the remaining operations.

## Reproduction

Set `FEC_GOLDEN_CORE` to the host's pinned core and run from the crate root.
The regression runs save three baselines; the scale, parallel, and crossover
runs save one.

```sh
export FEC_GOLDEN_CORE=<cpu> RAYON_NUM_THREADS=1
for run in 1 2 3; do
    just _bench-run hybrid --noplot --save-baseline "pub-$run"
    just _bench-run tuning --noplot --save-baseline "pub-$run" \
        "'^(dense_ple_full_rank_(gf8b|gf8d|gf16)/|bits_ple/|small_matrix_(gf8b|gf8d)/)'"
done
just _bench-run rfc_scale --noplot --save-baseline pub-1
just _bench-run tuning --noplot --save-baseline fgf410-1 \
    "'^(dense_dispatch_|bits_m4ri/)'"

# Parallel placement: unpinned, all 8 logical CPUs, explicit pools.
unset FEC_GOLDEN_CORE RAYON_NUM_THREADS
just _bench-run parallel --noplot --save-baseline fgf410-1
```

| Detail | Value |
| --- | --- |
| Source of each number | `median.point_estimate` in `target/criterion/**/<baseline>/estimates.json`, in nanoseconds |
| Samples | 10 per case per run |
| Warm-up / measurement | hybrid 3 s/5 s; full-rank dense 3 s/3 s; bit decomposition 3 s/3 s; small 0.5 s/1 s; scale 1 ms/5 s; crossover 3 s/3 s; parallel scaling 1 s/3 s, threshold 1 s/2 s; Criterion extends slow cases |

Paired cells are independent per-host measurements, not paired ratios, and
no cross-host speedup or across-run confidence interval is reported.
