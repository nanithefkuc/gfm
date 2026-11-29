#![allow(clippy::needless_range_loop)]

//! A/B twins for elimination dispatch, M4RI slabs, and the small-matrix path,
//! over the measured presentations, plus public full-rank dense and bit
//! decomposition timings.

use core::hint::black_box;
use std::time::Duration;

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use fgf::ops;
use fgf::{Elem, FieldBuffer, FieldElem};
type Gf8B = fgf::FiniteField<2, 8, fgf::binary::Polynomial<{ fgf::binary::AES }>>;
type Gf8D = fgf::FiniteField<2, 8, fgf::binary::Polynomial<{ fgf::binary::RS }>>;
type Gf16 = fgf::FiniteField<2, 16, fgf::extension::Extension<fgf::binary::Rijndael16, 2>>;
use gfm::bits::{BitMatrix, Ple as BitPle, PleScratch as BitPleScratch};
use gfm::dense::{Matrix, Ple, SmallMatrix, SolveScratch};
use gfm::internals::{BitPleInternals, PleInternals};

fn next(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1);
    *state
}

fn random_elem<F: FieldBuffer>(state: &mut u64) -> Elem<F> {
    // Take the high bytes of the LCG state: the low byte has short period 256,
    // which previously collapsed one-byte dense fixtures to rank 1-2.
    let bytes = next(state).to_le_bytes();
    F::decode(&bytes[8 - F::BYTES..])
}

fn dense_rect<F: FieldBuffer>(rows: usize, cols: usize, seed: u64) -> Matrix<F> {
    let mut state = seed;
    let mut matrix = Matrix::<F>::zeros(rows, cols).unwrap();
    for row in 0..rows {
        for col in 0..cols {
            matrix.set(row, col, random_elem::<F>(&mut state));
        }
    }
    matrix
}

fn bit_matrix(n: usize, seed: u64) -> BitMatrix {
    let mut state = seed;
    let mut matrix = BitMatrix::zeros(n, n).unwrap();
    for row in 0..n {
        for col in 0..n {
            matrix.set(row, col, next(&mut state) >> 63 != 0);
        }
    }
    matrix
}

/// A full-rank `n × n` matrix as a unit-lower times unit-upper product,
/// with packed row updates through `fgf::ops`. Full rank is verified before
/// any timing uses the result.
fn full_rank_product<F: FieldBuffer>(n: usize, seed: u64) -> Matrix<F> {
    let mut state = seed | 1;
    let mut lower = Matrix::<F>::zeros(n, n).unwrap();
    let mut upper = Matrix::<F>::zeros(n, n).unwrap();
    for row in 0..n {
        lower.set(row, row, Elem::<F>::ONE);
        upper.set(row, row, Elem::<F>::ONE);
        for col in 0..row {
            lower.set(row, col, random_elem::<F>(&mut state));
        }
        for col in (row + 1)..n {
            upper.set(row, col, random_elem::<F>(&mut state));
        }
    }
    let mut matrix = Matrix::<F>::zeros(n, n).unwrap();
    for row in 0..n {
        let dst = matrix.row_mut(row);
        for term in 0..n {
            let factor = lower.get(row, term);
            if !factor.is_zero() {
                ops::mul_add::<F>(dst, factor, upper.row(term));
            }
        }
    }
    matrix
}

fn bench_dense<F: FieldBuffer>(c: &mut Criterion, suffix: &str) {
    let mut group = c.benchmark_group(format!("dense_dispatch_{suffix}"));
    group.sample_size(10);
    group.measurement_time(Duration::from_secs(3));
    for n in [32usize, 64, 128, 256] {
        let matrix = full_rank_product::<F>(n, 0xD15A ^ n as u64);
        assert_eq!(
            Ple::decompose(matrix.clone()).rank(),
            n,
            "dense_dispatch fixture must be full rank"
        );
        group.bench_with_input(BenchmarkId::new("axpy", n), &n, |b, _| {
            b.iter(|| {
                black_box(Ple::decompose_with_panel_width(
                    black_box(matrix.clone()),
                    1,
                ));
            });
        });
        for (name, width) in [("blocked_8", 8), ("blocked_16", 16), ("blocked_64", 64)] {
            group.bench_with_input(BenchmarkId::new(name, n), &n, |b, _| {
                b.iter(|| {
                    black_box(Ple::decompose_with_panel_width(
                        black_box(matrix.clone()),
                        width,
                    ));
                });
            });
        }
    }
    let control = full_rank_product::<F>(128, 0xC017);
    for name in ["control_a", "control_b"] {
        group.bench_function(name, |b| {
            b.iter(|| {
                black_box(Ple::decompose_with_panel_width(
                    black_box(control.clone()),
                    1,
                ));
            });
        });
    }
    group.finish();
}

/// Public full-rank dense decomposition at production orders. The fixture
/// is a verified full-rank unit-lower times unit-upper product.
fn bench_dense_ple_full_rank<F: FieldBuffer>(c: &mut Criterion, suffix: &str) {
    let mut group = c.benchmark_group(format!("dense_ple_full_rank_{suffix}"));
    group.sample_size(10);
    group.measurement_time(Duration::from_secs(3));
    for n in [128usize, 256, 512, 1024] {
        let matrix = full_rank_product::<F>(n, 0xF11_5A11 ^ n as u64);
        assert_eq!(
            Ple::decompose(matrix.clone()).rank(),
            n,
            "full-rank fixture must verify at order {n}"
        );
        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |b, _| {
            b.iter(|| {
                black_box(Ple::decompose(black_box(matrix.clone())));
            });
        });
    }
    group.finish();
}

fn bench_bits(c: &mut Criterion) {
    let mut group = c.benchmark_group("bits_m4ri");
    group.sample_size(10);
    group.measurement_time(Duration::from_secs(3));
    for n in [64usize, 128, 160, 192, 224, 256, 384, 512, 1024] {
        let matrix = bit_matrix(n, 0x4A41 ^ n as u64);
        group.bench_with_input(BenchmarkId::new("plain", n), &n, |b, _| {
            let mut scratch = BitPleScratch::new();
            b.iter(|| {
                black_box(BitPle::decompose_plain(
                    black_box(matrix.clone()),
                    &mut scratch,
                ));
            });
        });
        group.bench_with_input(BenchmarkId::new("m4ri", n), &n, |b, _| {
            let mut scratch = BitPleScratch::new();
            b.iter(|| {
                black_box(BitPle::decompose_m4ri(
                    black_box(matrix.clone()),
                    &mut scratch,
                ));
            });
        });
    }
    group.finish();

    let mut group = c.benchmark_group("bits_ple");
    group.sample_size(10);
    group.measurement_time(Duration::from_secs(3));
    for n in [64usize, 128, 192, 224, 256, 512, 1024] {
        let matrix = bit_matrix(n, 0x4A41 ^ n as u64);
        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |b, _| {
            let mut scratch = BitPleScratch::new();
            b.iter(|| {
                black_box(BitPle::decompose(black_box(matrix.clone()), &mut scratch));
            });
        });
    }
    group.finish();
}

fn bench_small_order<F: FieldBuffer, const K: usize>(
    group: &mut criterion::BenchmarkGroup<'_, criterion::measurement::WallTime>,
) {
    let mut state = 0x5A11 ^ K as u64;
    let mut lower = [[Elem::<F>::ZERO; K]; K];
    let mut upper = lower;
    for row in 0..K {
        lower[row][row] = Elem::<F>::ONE;
        upper[row][row] = Elem::<F>::ONE;
        for col in 0..row {
            lower[row][col] = random_elem::<F>(&mut state);
        }
        for col in (row + 1)..K {
            upper[row][col] = random_elem::<F>(&mut state);
        }
    }
    let mut matrix = Matrix::<F>::zeros(K, K).unwrap();
    for row in 0..K {
        for col in 0..K {
            let mut value = Elem::<F>::ZERO;
            for term in 0..K {
                value = value.add(lower[row][term].mul(upper[term][col]));
            }
            matrix.set(row, col, value);
        }
    }
    let rhs = dense_rect::<F>(K, 1024, 0x0052_4853 ^ K as u64);
    let mut out = Matrix::<F>::zeros(K, 1024).unwrap();
    assert_eq!(
        SmallMatrix::<F, K>::from_matrix(&matrix).rank(),
        K,
        "benchmark matrix must be full rank"
    );
    group.bench_with_input(BenchmarkId::new("small", K), &K, |b, _| {
        b.iter(|| {
            let small = SmallMatrix::<F, K>::from_matrix(black_box(&matrix));
            small
                .solve_into(black_box(&rhs), black_box(&mut out))
                .unwrap();
            black_box(&out);
        });
    });
    group.bench_with_input(BenchmarkId::new("ple", K), &K, |b, _| {
        let mut solve_scratch = SolveScratch::new();
        b.iter(|| {
            let ple = Ple::decompose(black_box(matrix.clone()));
            ple.solve_into(black_box(&rhs), black_box(&mut out), &mut solve_scratch)
                .unwrap();
            black_box(&out);
        });
    });
}

macro_rules! bench_small_orders {
    ($group:expr; $($k:literal),+ $(,)?) => {
        $(bench_small_order::<F, $k>($group);)+
    };
}

fn bench_small<F: FieldBuffer>(c: &mut Criterion, suffix: &str) {
    let mut group = c.benchmark_group(format!("small_matrix_{suffix}"));
    group.sample_size(10);
    group.warm_up_time(Duration::from_millis(500));
    group.measurement_time(Duration::from_secs(1));
    bench_small_orders!(
        &mut group;
        4, 8, 16, 24, 32, 48, 64,
    );
    group.finish();
}

fn benchmarks(c: &mut Criterion) {
    bench_dense::<Gf8B>(c, "gf8b");
    bench_dense::<Gf8D>(c, "gf8d");
    bench_dense::<Gf16>(c, "gf16");
    bench_dense_ple_full_rank::<Gf8B>(c, "gf8b");
    bench_dense_ple_full_rank::<Gf8D>(c, "gf8d");
    bench_dense_ple_full_rank::<Gf16>(c, "gf16");
    bench_bits(c);
    bench_small::<Gf8B>(c, "gf8b");
    bench_small::<Gf8D>(c, "gf8d");
}

criterion_group!(benches, benchmarks);
criterion_main!(benches);
