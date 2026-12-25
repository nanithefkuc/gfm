#![allow(clippy::needless_range_loop)]

//! Public benchmarks for [`gfm::incremental::Echelon`] across dense absorb,
//! systematic mixed unit/repair streams, and sliding-window ring wrapping.

use core::hint::black_box;
use std::time::Duration;

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use fgf::{Elem, FieldBuffer, FieldElem, ops};
use gfm::incremental::{Echelon, EchelonMode};

type Gf8B = fgf::FiniteField<2, 8, fgf::binary::Polynomial<{ fgf::binary::AES }>>;
type Gf16 = fgf::FiniteField<2, 16, fgf::extension::Extension<fgf::binary::Rijndael16, 2>>;

fn next(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1);
    *state
}

fn random_elem<F: FieldBuffer>(state: &mut u64) -> Elem<F> {
    let bytes = next(state).to_le_bytes();
    F::decode(&bytes[8 - F::BYTES..])
}

fn random_payload<F: FieldBuffer>(rhs_cols: usize, state: &mut u64) -> Vec<u8> {
    let mut row = vec![0u8; rhs_cols * F::BYTES];
    for i in 0..rhs_cols {
        F::encode(
            &mut row[i * F::BYTES..(i + 1) * F::BYTES],
            random_elem::<F>(state),
        );
    }
    row
}

/// Builds `cols` linearly independent dense coefficient rows as a unit-lower
/// times unit-upper product, paired with random RHS payloads.
fn full_rank_stream<F: FieldBuffer>(
    cols: usize,
    rhs_cols: usize,
    seed: u64,
) -> (Vec<Vec<u8>>, Vec<Vec<u8>>) {
    let mut state = seed | 1;
    let mut upper = vec![vec![0u8; cols * F::BYTES]; cols];
    for row in 0..cols {
        F::encode(
            &mut upper[row][row * F::BYTES..(row + 1) * F::BYTES],
            Elem::<F>::ONE,
        );
        for col in (row + 1)..cols {
            let val = random_elem::<F>(&mut state);
            F::encode(&mut upper[row][col * F::BYTES..(col + 1) * F::BYTES], val);
        }
    }
    let mut coeffs = Vec::with_capacity(cols);
    let mut payloads = Vec::with_capacity(cols);
    for row in 0..cols {
        let mut dst = vec![0u8; cols * F::BYTES];
        for term in 0..row {
            let factor = random_elem::<F>(&mut state);
            if !factor.is_zero() {
                ops::mul_add::<F>(&mut dst, factor, &upper[term]);
            }
        }
        ops::mul_add::<F>(&mut dst, Elem::<F>::ONE, &upper[row]);
        coeffs.push(dst);
        payloads.push(random_payload::<F>(rhs_cols, &mut state));
    }
    (coeffs, payloads)
}

fn bench_absorb<F: FieldBuffer>(c: &mut Criterion, suffix: &str) {
    let mut group = c.benchmark_group(format!("echelon_absorb_{suffix}"));
    group.sample_size(10);
    group.measurement_time(Duration::from_secs(2));
    for (cols, rhs_cols) in [(16usize, 1024usize), (32, 1024), (64, 1024), (128, 1024)] {
        let (coeffs, payloads) = full_rank_stream::<F>(
            cols,
            rhs_cols,
            0xEC10 ^ ((cols as u64) << 16) ^ rhs_cols as u64,
        );
        for (mode_name, mode) in [
            ("forward", EchelonMode::Forward),
            ("propagate_units", EchelonMode::PropagateUnits),
        ] {
            let mut ech = Echelon::<F>::new(cols, rhs_cols, mode).unwrap();
            for r in 0..cols {
                ech.absorb(&coeffs[r], &payloads[r]);
            }
            assert_eq!(ech.rank(), cols, "absorb fixture must be full rank");
            ech.advance_prefix(cols);
            let id = format!("{cols}x{rhs_cols}");
            group.bench_with_input(BenchmarkId::new(mode_name, &id), &id, |b, _| {
                b.iter(|| {
                    ech.advance_prefix(cols);
                    for r in 0..cols {
                        black_box(ech.absorb(black_box(&coeffs[r]), black_box(&payloads[r])));
                    }
                    black_box(ech.rank());
                });
            });
        }
    }
    group.finish();
}

fn bench_systematic_mixed(c: &mut Criterion) {
    let mut group = c.benchmark_group("echelon_systematic_mixed_gf8b");
    group.sample_size(10);
    group.measurement_time(Duration::from_secs(2));
    let rhs_cols = 1024usize;
    for cols in [32usize, 64, 128] {
        let unit_count = (cols * 3) / 4;
        let (coeffs, payloads) =
            full_rank_stream::<Gf8B>(cols, rhs_cols, 0x5757 ^ (cols as u64) << 8);
        let mut ech = Echelon::<Gf8B>::new(cols, rhs_cols, EchelonMode::PropagateUnits).unwrap();
        for col in 0..unit_count {
            ech.absorb_unit(col, &payloads[col]);
        }
        for row in unit_count..cols {
            ech.absorb(&coeffs[row], &payloads[row]);
        }
        assert_eq!(ech.rank(), cols, "mixed fixture must reach full rank");
        ech.advance_prefix(cols);
        group.bench_with_input(BenchmarkId::from_parameter(cols), &cols, |b, _| {
            b.iter(|| {
                ech.advance_prefix(cols);
                for col in 0..unit_count {
                    black_box(ech.absorb_unit(col, black_box(&payloads[col])));
                }
                for row in unit_count..cols {
                    black_box(ech.absorb(black_box(&coeffs[row]), black_box(&payloads[row])));
                }
                black_box(ech.rank());
            });
        });
    }
    group.finish();
}

fn bench_sliding_window(c: &mut Criterion) {
    let mut group = c.benchmark_group("echelon_sliding_window_gf8b");
    group.sample_size(10);
    group.measurement_time(Duration::from_secs(2));
    let cols = 64usize;
    let step = 16usize;
    let rhs_cols = 1024usize;
    let mut state = 0x511D_0064u64;
    let mut coeffs = Vec::with_capacity(step);
    let mut payloads = Vec::with_capacity(step);
    for r in 0..step {
        let mut row = vec![0u8; cols];
        // Dense coupling across existing columns plus unit-upper tail so every
        // window step stays full-rank after advancing the ring offset.
        for c_idx in 0..(cols - step) {
            row[c_idx] = next(&mut state) as u8;
        }
        row[cols - step + r] = 1;
        for c_idx in (cols - step + r + 1)..cols {
            row[c_idx] = next(&mut state) as u8;
        }
        coeffs.push(row);
        payloads.push(random_payload::<Gf8B>(rhs_cols, &mut state));
    }
    for (mode_name, mode) in [
        ("forward", EchelonMode::Forward),
        ("propagate_units", EchelonMode::PropagateUnits),
    ] {
        let mut ech = Echelon::<Gf8B>::new(cols, rhs_cols, mode).unwrap();
        for _ in 0..(cols / step) {
            ech.advance_prefix(step);
            for r in 0..step {
                ech.absorb(&coeffs[r], &payloads[r]);
            }
        }
        group.bench_function(mode_name, |b| {
            b.iter(|| {
                ech.advance_prefix(step);
                for r in 0..step {
                    black_box(ech.absorb(black_box(&coeffs[r]), black_box(&payloads[r])));
                }
                black_box(ech.rank());
            });
        });
    }
    group.finish();
}

fn benchmarks(c: &mut Criterion) {
    bench_absorb::<Gf8B>(c, "gf8b");
    bench_absorb::<Gf16>(c, "gf16");
    bench_systematic_mixed(c);
    bench_sliding_window(c);
}

criterion_group!(benches, benchmarks);
criterion_main!(benches);
