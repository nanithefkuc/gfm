//! Scheduler cost on RFC 6330-shaped systems: LT-degree rows alone, and
//! LT rows plus a dense HDPC-style field band (the shape that makes the
//! generic schedule quadratic). Slow configurations run through
//! `iter_custom` single-shot timing instead of criterion's sampling.

use core::hint::black_box;
use std::cell::RefCell;
use std::time::{Duration, Instant};

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use fgf::{Elem, FieldBuffer, FieldElem};
type Gf8B = fgf::FiniteField<2, 8, fgf::binary::Polynomial<{ fgf::binary::AES }>>;
type Gf8D = fgf::FiniteField<2, 8, fgf::binary::Polynomial<{ fgf::binary::RS }>>;
use gfm::hybrid::Hybrid;

const DEGREE_THRESHOLDS: [u32; 31] = [
    0, 5_243, 529_531, 704_294, 791_675, 844_104, 879_057, 904_023, 922_747, 937_311, 948_962,
    958_494, 966_438, 973_160, 978_921, 983_914, 988_283, 992_138, 995_565, 998_631, 1_001_391,
    1_003_887, 1_006_157, 1_008_229, 1_010_129, 1_011_876, 1_013_490, 1_014_983, 1_016_370,
    1_017_662, 1_048_576,
];

fn draw(state: &mut u64, modulo: usize) -> usize {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1);
    if modulo == 0 {
        0
    } else {
        (*state >> 33) as usize % modulo
    }
}

fn degree(value: usize, columns: usize) -> usize {
    DEGREE_THRESHOLDS
        .partition_point(|&threshold| threshold <= value as u32)
        .min(columns.saturating_sub(2).max(1))
}

fn support(columns: usize, weight: usize, state: &mut u64) -> Vec<u32> {
    let mut result = Vec::with_capacity(weight);
    while result.len() < weight {
        let column = draw(state, columns) as u32;
        if !result.contains(&column) {
            result.push(column);
        }
    }
    result.sort_unstable();
    result
}

/// An RFC 6330-shaped system: `columns` LT-degree binary rows plus
/// overhead, optionally a dense `band`-row HDPC-style field block over
/// every column (coefficient powers of alpha), with the trailing `band`
/// columns pre-inactivated as RaptorQ PI columns.
fn system<F: FieldBuffer>(
    columns: usize,
    band: usize,
    symbol_bytes: usize,
    defer_band: bool,
) -> Hybrid<F> {
    let mut state = 0x6330_5CA1u64;
    let overhead = (columns as f64).sqrt().ceil() as usize + 8;
    let initial: Vec<u32> = ((columns - band)..columns).map(|c| c as u32).collect();
    let mut hybrid = Hybrid::<F>::with_initial_inactive(columns, symbol_bytes, &initial);
    let zero_rhs = vec![0u8; symbol_bytes];
    for _ in 0..(columns + overhead) {
        let row_support = support(
            columns - band,
            degree(draw(&mut state, 1 << 20), columns - band),
            &mut state,
        );
        hybrid.push_binary_row(&row_support, &zero_rhs);
    }
    if band > 0 {
        // The integer two is a valid nonzero element in every binary field;
        // in the RS presentation `0x11D` it is primitive, so the band rows
        // sweep the whole field.
        let alpha = <F as FieldBuffer>::decode(&[2]);
        let mut coefficient = Elem::<F>::ONE;
        let coeffs: Vec<_> = (0..columns)
            .map(|_| {
                let c = coefficient;
                coefficient = coefficient.mul(alpha);
                c
            })
            .collect();
        let support: Vec<u32> = (0..columns as u32).collect();
        for _ in 0..band {
            if defer_band {
                hybrid.push_deferred_field_row(&support, &coeffs, &zero_rhs);
            } else {
                hybrid.push_field_row(&support, &coeffs, &zero_rhs);
            }
        }
    }
    hybrid
}

fn solve<F: FieldBuffer>(hybrid: &mut Hybrid<F>, columns: usize, symbol_bytes: usize) {
    let mut values = gfm::dense::Matrix::<F>::zeros(columns, symbol_bytes).unwrap();
    let mut determined = vec![false; columns];
    let rank = hybrid.solve_into(&mut values, &mut determined).unwrap();
    black_box((rank, &values, &determined));
}

fn bench_rfc_scale<F: FieldBuffer>(c: &mut Criterion, group_name: &str) {
    let mut group = c.benchmark_group(group_name);
    group.sample_size(10);
    group.warm_up_time(Duration::from_millis(1));
    let lt_only = |group: &mut criterion::BenchmarkGroup<'_, criterion::measurement::WallTime>| {
        for &columns in &[1_000usize, 5_000, 10_000, 20_000] {
            let hybrid = RefCell::new(system::<F>(columns, 0, 64, false));
            group.bench_with_input(
                BenchmarkId::new("lt_only", columns),
                &hybrid,
                |b, hybrid| {
                    b.iter_custom(|iters| {
                        let start = Instant::now();
                        for _ in 0..iters {
                            solve(&mut hybrid.borrow_mut(), columns, 64);
                        }
                        start.elapsed()
                    })
                },
            );
        }
    };
    // The eager and deferred pairs share one closure so the two arms of a
    // pair can never drift into different IDs or different bands.
    let lt_hdpc_pairs = |group: &mut criterion::BenchmarkGroup<
        '_,
        criterion::measurement::WallTime,
    >| {
        for &columns in &[500usize, 1_000, 2_000, 4_000] {
            let band = 8 + columns / 20;
            for (name, defer_band) in [("lt_hdpc_eager", false), ("lt_hdpc_deferred", true)] {
                let hybrid = RefCell::new(system::<F>(columns, band, 64, defer_band));
                group.bench_with_input(BenchmarkId::new(name, columns), &hybrid, |b, hybrid| {
                    b.iter_custom(|iters| {
                        let start = Instant::now();
                        for _ in 0..iters {
                            solve(&mut hybrid.borrow_mut(), columns, 64);
                        }
                        start.elapsed()
                    })
                });
            }
        }
    };
    // The deferred shape at the RFC 6330 maximum, both with the shaped band
    // (`8 + columns / 20`) and with a fixed 108-row band; the two bands are
    // distinct IDs.
    let lt_hdpc_max =
        |group: &mut criterion::BenchmarkGroup<'_, criterion::measurement::WallTime>| {
            let columns = 56_403usize;
            for (name, band) in [
                ("lt_hdpc_deferred_b108", 108usize),
                ("lt_hdpc_deferred", 8 + columns / 20),
            ] {
                let hybrid = RefCell::new(system::<F>(columns, band, 64, true));
                group.bench_with_input(BenchmarkId::new(name, columns), &hybrid, |b, hybrid| {
                    b.iter_custom(|iters| {
                        let start = Instant::now();
                        for _ in 0..iters {
                            solve(&mut hybrid.borrow_mut(), columns, 64);
                        }
                        start.elapsed()
                    })
                });
            }
        };
    lt_only(&mut group);
    lt_hdpc_pairs(&mut group);
    // The shaped band stays tractable further up the scale.
    {
        let columns = 20_000usize;
        let band = 8 + columns / 20;
        let hybrid = RefCell::new(system::<F>(columns, band, 64, true));
        group.bench_with_input(
            BenchmarkId::new("lt_hdpc_deferred", columns),
            &hybrid,
            |b, hybrid| {
                b.iter_custom(|iters| {
                    let start = Instant::now();
                    for _ in 0..iters {
                        solve(&mut hybrid.borrow_mut(), columns, 64);
                    }
                    start.elapsed()
                })
            },
        );
    }
    lt_hdpc_max(&mut group);
    group.finish();
}

fn rfc_scale(c: &mut Criterion) {
    bench_rfc_scale::<Gf8B>(c, "rfc_scale_gf8b");
    bench_rfc_scale::<Gf8D>(c, "rfc_scale_gf8d");
}

criterion_group!(benches, rfc_scale);
criterion_main!(benches);
