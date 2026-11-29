//! Symbol-axis row-update scaling through fixed-size Rayon pools.
//!
//! The 8 MiB groups measure thread scaling at the production crossover;
//! the threshold groups measure the serial/parallel crossover itself. The
//! parallel arms call the chunk splitter directly, bypassing the
//! `PAR_MIN_BYTES` short-circuit, so sizes below the crossover are honestly
//! measurable.

use core::hint::black_box;
use std::time::Duration;

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use fgf::{FieldBuffer, ops};
type Gf8B = fgf::FiniteField<2, 8, fgf::binary::Polynomial<{ fgf::binary::AES }>>;
type Gf8D = fgf::FiniteField<2, 8, fgf::binary::Polynomial<{ fgf::binary::RS }>>;
use gfm::internals::row_ops::mul_add_parallel;
use rayon::ThreadPoolBuilder;

const ROW_BYTES: usize = 8 * 1024 * 1024;

fn thread_scaling<F: FieldBuffer>(c: &mut Criterion, group_name: &str) {
    let src = vec![0xA7; ROW_BYTES];
    let mut dst = vec![0x39; ROW_BYTES];
    let factor = F::decode(&[0x53]);
    let mut group = c.benchmark_group(group_name);
    group.sample_size(10);
    group.warm_up_time(Duration::from_secs(1));
    group.measurement_time(Duration::from_secs(3));
    for threads in [1usize, 2, 4, 8] {
        let pool = ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        group.bench_with_input(BenchmarkId::from_parameter(threads), &threads, |b, _| {
            b.iter(|| {
                pool.install(|| {
                    mul_add_parallel::<F>(black_box(&mut dst), black_box(factor), black_box(&src));
                });
                black_box(&dst);
            });
        });
    }
    group.finish();
}

fn threshold<F: FieldBuffer>(c: &mut Criterion, group_name: &str) {
    let pool_4 = ThreadPoolBuilder::new().num_threads(4).build().unwrap();
    let pool_8 = ThreadPoolBuilder::new().num_threads(8).build().unwrap();
    let factor = F::decode(&[0x53]);
    let mut group = c.benchmark_group(group_name);
    group.sample_size(10);
    group.warm_up_time(Duration::from_secs(1));
    group.measurement_time(Duration::from_secs(2));
    for bytes in [64, 128, 256, 512, 1024, 2048, 4096, 8192].map(|kib| kib * 1024) {
        let src = vec![0xA7; bytes];
        let mut dst = vec![0x39; bytes];
        group.bench_with_input(BenchmarkId::new("serial", bytes), &bytes, |b, _| {
            b.iter(|| {
                ops::mul_add::<F>(black_box(&mut dst), black_box(factor), black_box(&src));
                black_box(&dst);
            });
        });
        for (name, pool) in [("parallel_4", &pool_4), ("parallel_8", &pool_8)] {
            group.bench_with_input(BenchmarkId::new(name, bytes), &bytes, |b, _| {
                b.iter(|| {
                    pool.install(|| {
                        mul_add_parallel::<F>(
                            black_box(&mut dst),
                            black_box(factor),
                            black_box(&src),
                        );
                    });
                    black_box(&dst);
                });
            });
        }
    }
    group.finish();
}

fn benchmark(c: &mut Criterion) {
    thread_scaling::<Gf8B>(c, "parallel_row_gf8b_8mib");
    thread_scaling::<Gf8D>(c, "parallel_row_gf8d_8mib");
}

fn threshold_bench(c: &mut Criterion) {
    threshold::<Gf8B>(c, "parallel_row_threshold_gf8b");
    threshold::<Gf8D>(c, "parallel_row_threshold_gf8d");
}

criterion_group!(benches, benchmark, threshold_bench);
criterion_main!(benches);
