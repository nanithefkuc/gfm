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
use gfm::bits::{
    BitMatrix, Ple as BitPle, PleScratch as BitPleScratch, SolveScratch as BitSolveScratch,
};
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

fn bit_rect(rows: usize, cols: usize, seed: u64) -> BitMatrix {
    let mut state = seed;
    let mut matrix = BitMatrix::zeros(rows, cols).unwrap();
    for row in 0..rows {
        for col in 0..cols {
            matrix.set(row, col, next(&mut state) >> 63 != 0);
        }
    }
    matrix
}

fn bit_matrix(n: usize, seed: u64) -> BitMatrix {
    bit_rect(n, n, seed)
}

/// A dense full-rank `n × n` GF(2) matrix as a unit-lower times unit-upper
/// product, exercising both `L` and `U` during substitution.
fn full_rank_bit_matrix(n: usize, seed: u64) -> BitMatrix {
    let mut state = seed | 1;
    let row_bytes = n.div_ceil(8);
    let mut upper = vec![0u8; n * row_bytes];
    for row in 0..n {
        let u_row = &mut upper[row * row_bytes..(row + 1) * row_bytes];
        u_row[row / 8] |= 1u8 << (row % 8);
        for col in (row + 1)..n {
            if next(&mut state) >> 63 != 0 {
                u_row[col / 8] |= 1u8 << (col % 8);
            }
        }
    }
    let mut data = vec![0u8; n * row_bytes];
    for row in 0..n {
        let dst = &mut data[row * row_bytes..(row + 1) * row_bytes];
        for term in 0..row {
            if next(&mut state) >> 63 != 0 {
                let src = &upper[term * row_bytes..(term + 1) * row_bytes];
                ops::bits::xor_assign(dst, src);
            }
        }
        let diag = &upper[row * row_bytes..(row + 1) * row_bytes];
        ops::bits::xor_assign(dst, diag);
    }
    BitMatrix::from_rows(n, n, &data).unwrap()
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
    for n in [64usize, 96, 128, 160, 192, 256, 512, 1024] {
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
    let rect = bit_rect(128, 1024, 0x4A41 ^ (128u64 << 16) ^ 1024);
    group.bench_with_input(BenchmarkId::new("plain", "128x1024"), &rect, |b, m| {
        let mut scratch = BitPleScratch::new();
        b.iter(|| {
            black_box(BitPle::decompose_plain(black_box(m.clone()), &mut scratch));
        });
    });
    group.bench_with_input(BenchmarkId::new("m4ri", "128x1024"), &rect, |b, m| {
        let mut scratch = BitPleScratch::new();
        b.iter(|| {
            black_box(BitPle::decompose_m4ri(black_box(m.clone()), &mut scratch));
        });
    });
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

fn bench_bits_solve(c: &mut Criterion) {
    let mut group = c.benchmark_group("bits_ple_solve");
    group.sample_size(10);
    group.measurement_time(Duration::from_secs(3));
    for n in [64usize, 128, 256, 512, 1024] {
        let matrix = full_rank_bit_matrix(n, 0x5017 ^ n as u64);
        let mut state = 0x5017_8855 ^ n as u64;
        let mut rhs = BitMatrix::zeros(n, 1).unwrap();
        for row in 0..n {
            rhs.set(row, 0, next(&mut state) >> 63 != 0);
        }
        let ple = BitPle::decompose(matrix, &mut BitPleScratch::new());
        assert_eq!(ple.rank(), n, "bits_ple_solve fixture must be full rank");
        let mut out = BitMatrix::zeros(n, 1).unwrap();
        let mut scratch = BitSolveScratch::new();
        ple.solve_into(&rhs, &mut out, &mut scratch).unwrap();
        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |b, _| {
            b.iter(|| {
                ple.solve_into(black_box(&rhs), black_box(&mut out), &mut scratch)
                    .unwrap();
                black_box(&out);
            });
        });
    }
    group.finish();
}

fn bench_dense_orig_col_kernel(c: &mut Criterion) {
    let mut group = c.benchmark_group("dense_ple_orig_col_kernel");
    group.sample_size(10);
    group.measurement_time(Duration::from_secs(3));
    for (rows, cols) in [(64usize, 96usize), (128, 192)] {
        let rank = rows - 4;
        let col = rows / 2;
        let (cap_r, cap_c) = (rows + 16, cols + 16);
        let mut state = 0xA600 ^ ((rows << 8 | cols) as u64);
        let mut src = Matrix::<Gf8B>::zeros(rows, cols).unwrap();
        // Build a rank-deficient AG-shaped fixture where `col` is a linear
        // combination of earlier columns `0..col`.
        let mut basis = vec![vec![Elem::<Gf8B>::ZERO; cols]; rank];
        for r in 0..rank {
            for c_idx in 0..cols {
                basis[r][c_idx] = if c_idx == col {
                    Elem::<Gf8B>::ZERO
                } else {
                    random_elem::<Gf8B>(&mut state)
                };
            }
            if r < col {
                basis[r][r] = Elem::<Gf8B>::ONE;
            }
        }
        // Make column `col` depend on columns `0..col.min(rank)`.
        for r in 0..rank {
            let mut acc = Elem::<Gf8B>::ZERO;
            for k in 0..col.min(rank) {
                if k % 3 == 0 {
                    acc = acc.add(basis[r][k]);
                }
            }
            basis[r][col] = acc;
        }
        for r in 0..rows {
            for c_idx in 0..cols {
                if r < rank {
                    src.set(r, c_idx, basis[r][c_idx]);
                } else {
                    // Dependent trailing row: sum of two basis rows.
                    let v = basis[r % rank][c_idx].add(basis[(r + 1) % rank][c_idx]);
                    src.set(r, c_idx, v);
                }
            }
        }
        let id = format!("{rows}x{cols}");
        let mut fill_mat = Matrix::<Gf8B>::zeros(rows, cols).unwrap();
        let mut ple_full = Ple::decompose(Matrix::<Gf8B>::zeros(cap_r, cap_c).unwrap());
        let mut ple_prefix = Ple::decompose(Matrix::<Gf8B>::zeros(cap_r, cap_c).unwrap());
        let mut ple_new = Ple::decompose(Matrix::<Gf8B>::zeros(cap_r, cap_c).unwrap());
        let mut k_old = vec![Elem::<Gf8B>::ZERO; cols];
        let mut k_new = vec![Elem::<Gf8B>::ZERO; cols];

        // Confirm both paths produce the exact same kernel vector.
        for r in 0..rows {
            fill_mat.row_mut(r).copy_from_slice(src.row(r));
        }
        ple_full.redecompose_rect(&fill_mat, rows, cols);
        assert!(!ple_full.col_rank_profile().contains(&col));
        ple_prefix.redecompose_rect(&fill_mat, rows, col + 1);
        let prefix_free = col - ple_prefix.rank();
        ple_prefix.right_kernel_column_into(prefix_free, &mut k_old[..=col]);
        ple_new.redecompose_rect_with(rows, cols, |view| {
            for r in 0..rows {
                view.row_mut(r).copy_from_slice(src.row(r));
            }
        });
        ple_new.right_kernel_for_column_into(col, &mut k_new);
        assert_eq!(k_old, k_new);

        group.bench_with_input(BenchmarkId::new("old_2fact_copy", &id), &id, |b, _| {
            b.iter(|| {
                for r in 0..rows {
                    fill_mat.row_mut(r).copy_from_slice(black_box(src.row(r)));
                }
                ple_full.redecompose_rect(&fill_mat, rows, cols);
                ple_prefix.redecompose_rect(&fill_mat, rows, col + 1);
                k_old.fill(Elem::<Gf8B>::ZERO);
                let free_idx = col - ple_prefix.rank();
                ple_prefix.right_kernel_column_into(free_idx, &mut k_old[..=col]);
                black_box(&k_old);
            });
        });
        group.bench_with_input(
            BenchmarkId::new("new_rect_with_orig_col", &id),
            &id,
            |b, _| {
                b.iter(|| {
                    ple_new.redecompose_rect_with(rows, cols, |view| {
                        for r in 0..rows {
                            view.row_mut(r).copy_from_slice(black_box(src.row(r)));
                        }
                    });
                    ple_new.right_kernel_for_column_into(col, &mut k_new);
                    black_box(&k_new);
                });
            },
        );
    }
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
    bench_bits_solve(c);
    bench_dense_orig_col_kernel(c);
    bench_small::<Gf8B>(c, "gf8b");
    bench_small::<Gf8D>(c, "gf8d");
}

criterion_group!(benches, benchmarks);
criterion_main!(benches);
