#![allow(clippy::needless_range_loop)]

//! Public benchmarks for [`gfm::bits::Ple`] derived operations: single- and
//! wide-RHS solve, inversion, right kernel, and RREF on dense full-rank
//! `L * U` fixtures.

use core::hint::black_box;
use std::time::Duration;

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use fgf::ops;
use gfm::bits::{BitMatrix, Ple, PleScratch, SolveScratch};

fn next(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1);
    *state
}

fn random_bit_matrix(rows: usize, cols: usize, seed: u64) -> BitMatrix {
    let mut state = seed;
    let row_bytes = cols.div_ceil(8);
    let mut data = vec![0u8; rows * row_bytes];
    for row in 0..rows {
        let dst = &mut data[row * row_bytes..(row + 1) * row_bytes];
        for byte in dst.iter_mut() {
            *byte = (next(&mut state) >> 56) as u8;
        }
    }
    BitMatrix::from_rows(rows, cols, &data).unwrap()
}

/// Builds a dense full-row-rank `rows × cols` GF(2) matrix (`rows <= cols`) as
/// a unit-lower `rows × rows` factor times a unit-upper `rows × cols` factor.
fn full_rank_bit_rect(rows: usize, cols: usize, seed: u64) -> BitMatrix {
    assert!(rows <= cols);
    let mut state = seed | 1;
    let row_bytes = cols.div_ceil(8);
    let mut upper = vec![0u8; rows * row_bytes];
    for row in 0..rows {
        let u_row = &mut upper[row * row_bytes..(row + 1) * row_bytes];
        u_row[row / 8] |= 1u8 << (row % 8);
        for col in (row + 1)..cols {
            if next(&mut state) >> 63 != 0 {
                u_row[col / 8] |= 1u8 << (col % 8);
            }
        }
    }
    let mut data = vec![0u8; rows * row_bytes];
    for row in 0..rows {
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
    BitMatrix::from_rows(rows, cols, &data).unwrap()
}

fn bench_solve_single(c: &mut Criterion) {
    let mut group = c.benchmark_group("bits_solve_single");
    group.sample_size(10);
    group.measurement_time(Duration::from_secs(2));
    for n in [64usize, 128, 256, 512, 1024] {
        let matrix = full_rank_bit_rect(n, n, 0xB151 ^ n as u64);
        let rhs = random_bit_matrix(n, 1, 0xB152 ^ n as u64);
        let ple = Ple::decompose(matrix, &mut PleScratch::new());
        assert_eq!(ple.rank(), n, "bits_solve_single fixture must be full rank");
        let mut out = BitMatrix::zeros(n, 1).unwrap();
        let mut scratch = SolveScratch::new();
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

fn bench_solve_wide(c: &mut Criterion) {
    let mut group = c.benchmark_group("bits_solve_wide");
    group.sample_size(10);
    group.measurement_time(Duration::from_secs(2));
    for n in [128usize, 256, 512, 1024] {
        let matrix = full_rank_bit_rect(n, n, 0xB251 ^ n as u64);
        let ple = Ple::decompose(matrix, &mut PleScratch::new());
        assert_eq!(ple.rank(), n, "bits_solve_wide fixture must be full rank");
        for nrhs in [8usize, 64, 128, 512, 1024] {
            let rhs = random_bit_matrix(n, nrhs, 0xB252 ^ ((n as u64) << 16) ^ nrhs as u64);
            let mut out = BitMatrix::zeros(n, nrhs).unwrap();
            let mut scratch = SolveScratch::new();
            ple.solve_into(&rhs, &mut out, &mut scratch).unwrap();
            let id = format!("{n}x{nrhs}");
            group.bench_with_input(BenchmarkId::from_parameter(&id), &id, |b, _| {
                b.iter(|| {
                    ple.solve_into(black_box(&rhs), black_box(&mut out), &mut scratch)
                        .unwrap();
                    black_box(&out);
                });
            });
        }
    }
    group.finish();
}

fn bench_inverse(c: &mut Criterion) {
    let mut group = c.benchmark_group("bits_inverse");
    group.sample_size(10);
    group.measurement_time(Duration::from_secs(2));
    for n in [64usize, 128, 256, 512, 1024] {
        let matrix = full_rank_bit_rect(n, n, 0xB351 ^ n as u64);
        let ple = Ple::decompose(matrix, &mut PleScratch::new());
        assert_eq!(ple.rank(), n, "bits_inverse fixture must be full rank");
        let mut out = BitMatrix::zeros(n, n).unwrap();
        ple.inverse_into(&mut out).unwrap();
        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |b, _| {
            b.iter(|| {
                ple.inverse_into(black_box(&mut out)).unwrap();
                black_box(&out);
            });
        });
    }
    group.finish();
}

fn bench_right_kernel(c: &mut Criterion) {
    let mut group = c.benchmark_group("bits_right_kernel");
    group.sample_size(10);
    group.measurement_time(Duration::from_secs(2));
    for (rows, cols) in [
        (64usize, 128usize),
        (128, 256),
        (256, 512),
        (512, 1024),
        (504, 512),
        (511, 512),
    ] {
        let matrix = full_rank_bit_rect(rows, cols, 0xB451 ^ ((rows as u64) << 16) ^ cols as u64);
        let ple = Ple::decompose(matrix, &mut PleScratch::new());
        assert_eq!(
            ple.rank(),
            rows,
            "bits_right_kernel fixture must be full row rank"
        );
        let mut out = BitMatrix::zeros(cols, cols - rows).unwrap();
        ple.right_kernel_into(&mut out);
        let id = format!("{rows}x{cols}");
        group.bench_with_input(BenchmarkId::from_parameter(&id), &id, |b, _| {
            b.iter(|| {
                ple.right_kernel_into(black_box(&mut out));
                black_box(&out);
            });
        });
    }
    group.finish();
}

fn bench_rref(c: &mut Criterion) {
    let mut group = c.benchmark_group("bits_rref");
    group.sample_size(10);
    group.measurement_time(Duration::from_secs(2));
    for (rows, cols) in [(128usize, 256usize), (256, 512), (512, 1024), (512, 512)] {
        let matrix = full_rank_bit_rect(rows, cols, 0xB551 ^ ((rows as u64) << 16) ^ cols as u64);
        let ple = Ple::decompose(matrix, &mut PleScratch::new());
        assert_eq!(ple.rank(), rows, "bits_rref fixture must be full row rank");
        let mut out = BitMatrix::zeros(rows, cols).unwrap();
        ple.rref_into(&mut out);
        let id = format!("{rows}x{cols}");
        group.bench_with_input(BenchmarkId::from_parameter(&id), &id, |b, _| {
            b.iter(|| {
                ple.rref_into(black_box(&mut out));
                black_box(&out);
            });
        });
    }
    group.finish();
}

fn benchmarks(c: &mut Criterion) {
    bench_solve_single(c);
    bench_solve_wide(c);
    bench_inverse(c);
    bench_right_kernel(c);
    bench_rref(c);
}

criterion_group!(benches, benchmarks);
criterion_main!(benches);
