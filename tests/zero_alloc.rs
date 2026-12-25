//! Steady-state container operations perform no allocation, proven under a
//! counting global allocator. Setup allocates; the measured section — mutable
//! view access, row access, swaps, permutations, and the one physical
//! compaction — must not.

mod common;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;

use common::Gf8B;
use common::noise;
use fgf::Elem;
use gfm::bits::{
    BitMatrix, Ple as BitPle, PleScratch as BitPleScratch, SolveScratch as BitSolveScratch,
};
use gfm::dense::{Matrix, Perm, Ple, SolveScratch};
use gfm::hybrid::{Hybrid, HybridPlanScratch};
use gfm::incremental::{Echelon, EchelonMode};

/// A global allocator that counts calls to `alloc` on the current thread.
struct CountingAllocator;

thread_local! {
    // Per-thread tally: libtest runs each `#[test]` on its own worker thread,
    // so a process-global counter would also see the harness thread's
    // allocations and flake. A const initializer keeps this off the lazy-init
    // path, so touching it inside the allocator hook never re-enters `alloc`.
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

/// The current thread's allocation tally since process start.
fn alloc_count() -> usize {
    ALLOCATIONS.with(Cell::get)
}

// SAFETY:
// ALLOCATION CONTRACT
// SINCE: allocation and deallocation forward unchanged layouts and pointers to
//        `System`, and the default zeroed/reallocation methods use those hooks.
// THUS: returned storage and its release obey the `GlobalAlloc` contract.
// THREAD SAFETY
// SINCE: the counter is thread-local and `System` supports concurrent calls.
// THUS: allocator calls do not race on shared mutable state.
// UNWINDING
// SINCE: the const `Cell` has no destructor, `try_with` handles unavailable TLS,
//        and the counter uses wrapping arithmetic.
// THUS: bookkeeping cannot unwind from an allocator callback.
#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = ALLOCATIONS.try_with(|n| n.set(n.get().wrapping_add(1)));
        // SAFETY:
        // ALLOCATION CONTRACT
        // SINCE: the `GlobalAlloc::alloc` caller supplies a nonzero valid layout.
        // THUS: forwarding that layout satisfies `System.alloc`'s requirements.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY:
        // MEMORY VALIDITY
        // SINCE: the `GlobalAlloc::dealloc` caller supplies a live pointer returned
        //        by this allocator, whose storage comes exclusively from `System`.
        // THUS: `System.dealloc` receives a pointer it owns and may release.
        // ALIGNMENT
        // SINCE: the caller supplies the original allocation layout unchanged.
        // THUS: the size and alignment match the allocation being released.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

/// Exercises warmed container and solver operations on the counted thread.
#[test]
fn steady_state_ops_do_not_allocate() {
    // Setup: allocation is expected and allowed here.
    let rows = 37;
    let mut m = Matrix::<Gf8B>::zeros(rows, 100).unwrap();
    for r in 0..rows {
        m.row_mut(r).copy_from_slice(&noise(100, r as u64 + 1));
    }
    let mut p = Perm::identity(rows);
    for i in 0..rows {
        p.record_swap(i, i + (rows - i) / 2);
    }
    let mut bm = BitMatrix::zeros(rows, 100).unwrap();
    for r in 0..rows {
        for c in 0..100 {
            bm.set(r, c, (r * 100 + c).is_multiple_of(3));
        }
    }
    let mut probe: Vec<usize> = (0..rows).collect();
    // `ViewMut` is reachable only through the `Ple::redecompose` callback.
    // Warm the fill path so the counted interval sees no first-touch cost.
    let mut view_owner = Ple::decompose(Matrix::<Gf8B>::zeros(rows, 100).unwrap());
    view_owner.redecompose(|view| {
        view.set(5, 6, Elem::<Gf8B>::from_raw(0x5A));
        black_box(view.get(5, 6));
    });

    let start = alloc_count();

    // The measured section: every non-constructor container operation.
    view_owner.redecompose(|view| {
        view.set(5, 6, Elem::<Gf8B>::from_raw(0x5A));
        black_box(view.get(5, 6));
        black_box(view.row(7));
        black_box(view.row_mut(8));
    });
    m.swap_rows(0, 36);
    m.apply_row_perm(&p);
    m.compact_rows();
    p.apply(&mut probe);
    p.apply_inv(&mut probe);
    black_box(p.parity());
    black_box(p.len());
    bm.swap_rows(1, 35);
    bm.apply_row_perm(&p);
    bm.compact_rows();
    bm.set(2, 99, true);
    black_box(bm.get(2, 99));
    black_box(bm.row(4));

    assert_eq!(
        alloc_count() - start,
        0,
        "steady-state container operations allocated",
    );

    // Second section: the derived queries. Construction allocates; the
    // measured section must not.
    let n = 12;
    let mut m = Matrix::<Gf8B>::zeros(n, n).unwrap();
    for r in 0..n {
        m.row_mut(r).copy_from_slice(&noise(n, r as u64 + 3));
    }
    let ple = Ple::decompose(m);
    let rank = ple.rank();
    let mut rref_out = Matrix::<Gf8B>::zeros(n, n).unwrap();
    let mut kernel_out = Matrix::<Gf8B>::zeros(n, n - rank).unwrap();
    let mut inv_out = Matrix::<Gf8B>::zeros(n, n).unwrap();
    let rhs_data = noise(n * 2, 0xCAFE);
    let rhs = Matrix::<Gf8B>::from_rows(n, 2, &rhs_data).unwrap();
    let mut sol = Matrix::<Gf8B>::zeros(n, 2).unwrap();
    let mut solve_scratch = SolveScratch::new();
    // Warm the scratch: the first solve sizes its workspace.
    let _ = ple.solve_into(&rhs, &mut sol, &mut solve_scratch);

    let start = alloc_count();

    ple.rref_into(&mut rref_out);
    ple.right_kernel_into(&mut kernel_out);
    black_box(ple.det());
    black_box(ple.pivot_rows());
    black_box(ple.col_rank_profile());
    let _ = ple.inverse_into(&mut inv_out);
    let _ = ple.solve_into(&rhs, &mut sol, &mut solve_scratch);

    assert_eq!(
        alloc_count() - start,
        0,
        "derived queries allocated in steady state",
    );

    // Third section: the bit domain's derived queries. Construction
    // allocates; every `*_into` form must not in steady state.
    let n = 12;
    let mut bm = BitMatrix::zeros(n, n).unwrap();
    for r in 0..n {
        for c in 0..n {
            // Unit upper triangular: full rank, so the inverse path runs.
            if r == c || (c > r && (r * n + c).is_multiple_of(2)) {
                bm.set(r, c, true);
            }
        }
    }
    let bple = BitPle::decompose(bm, &mut BitPleScratch::new());
    let brank = bple.rank();
    let mut brref = BitMatrix::zeros(n, n).unwrap();
    let mut bkernel = BitMatrix::zeros(n, n - brank).unwrap();
    let mut binv = BitMatrix::zeros(n, n).unwrap();
    let mut brhs = BitMatrix::zeros(n, 2).unwrap();
    for r in 0..n {
        brhs.set(r, 0, r.is_multiple_of(2));
        brhs.set(r, 1, true);
    }
    let mut bsol = BitMatrix::zeros(n, 2).unwrap();
    let mut bscratch = BitSolveScratch::new();
    // Warm the scratch: the first solve sizes its workspace.
    let _ = bple.solve_into(&brhs, &mut bsol, &mut bscratch);

    let start = alloc_count();

    bple.rref_into(&mut brref);
    bple.right_kernel_into(&mut bkernel);
    black_box(bple.det());
    black_box(bple.pivot_rows());
    black_box(bple.col_rank_profile());
    let _ = bple.inverse_into(&mut binv);
    let _ = bple.solve_into(&brhs, &mut bsol, &mut bscratch);

    assert_eq!(
        alloc_count() - start,
        0,
        "bit-domain derived queries allocated in steady state",
    );

    // Fourth section: the streaming accumulator. Construction allocates its
    // state and scratch once; steady-state absorb must not allocate.
    let cols = 24;
    let s = 4;
    let mut ech = Echelon::<Gf8B>::new(cols, s, EchelonMode::PropagateUnits).unwrap();
    // Wire rows: coefficients and payload as packed bytes.
    let rows: Vec<Vec<u8>> = (0..cols).map(|r| noise(cols, 0x700 + r as u64)).collect();
    let payloads: Vec<Vec<u8>> = (0..cols).map(|r| noise(s, 0x900 + r as u64)).collect();
    // Warm: absorb the first row so any first-touch settling is outside the
    // measured window (there is none, but this matches the other sections).
    ech.absorb(&rows[0], &payloads[0]);

    let start = alloc_count();

    for r in 1..cols {
        black_box(ech.absorb(&rows[r], &payloads[r]));
    }
    for pair in ech.recovered() {
        black_box(pair);
    }

    assert_eq!(
        alloc_count() - start,
        0,
        "streaming absorb allocated in steady state",
    );
    // Fifth section: the complete sparse→dense solve. The first call sizes
    // every sparse, schedule, decomposition, and solution workspace.
    let cols = 64;
    let symbol_bytes = 32;
    let mut hybrid = Hybrid::<Gf8B>::new(cols, symbol_bytes);
    let zero = vec![0; symbol_bytes];
    for column in 0..cols {
        hybrid.push_binary_row(&[column as u32], &zero);
    }
    for column in 0..cols {
        let mut pair = [column as u32, ((column + 1) % cols) as u32];
        pair.sort_unstable();
        hybrid.push_binary_row(&pair, &zero);
    }
    let mut hybrid_values = Matrix::<Gf8B>::zeros(cols, symbol_bytes).unwrap();
    let mut hybrid_determined = vec![false; cols];
    hybrid
        .solve_into(&mut hybrid_values, &mut hybrid_determined)
        .unwrap();

    let start = alloc_count();
    black_box(
        hybrid
            .solve_into(&mut hybrid_values, &mut hybrid_determined)
            .unwrap(),
    );
    assert_eq!(
        alloc_count() - start,
        0,
        "hybrid solve allocated in steady state",
    );
}

#[test]
fn wave2_gather_resolve_and_plan_do_not_allocate() {
    // Warm `fgf`'s one-time backend dispatch cache before measuring.
    let _ = fgf::backend_for::<Gf8B>();

    let cols = 48usize;
    let sym = 32usize;
    let mat = Matrix::<Gf8B>::from_rows(cols, sym, &noise(cols * sym, 0xA011)).unwrap();
    let gather_list: Vec<u32> = (0..40).map(|i| (i % cols) as u32).collect();
    let mut dst = vec![0u8; sym];

    let mut hybrid =
        Hybrid::<Gf8B>::with_initial_inactive(cols, sym, &[40, 41, 42, 43, 44, 45, 46, 47]);
    hybrid.reserve(cols + 16);
    let zero = vec![0u8; sym];
    for c in 0..40 {
        hybrid.push_binary_row(&[c as u32], &zero);
    }
    for c in 0..8 {
        let sup: Vec<u32> = (0..cols as u32).collect();
        let coeffs: Vec<Elem<Gf8B>> = (0..cols)
            .map(|k| {
                let v = if k >= 40 && k - 40 == c {
                    2
                } else if k >= 40 {
                    1
                } else {
                    (c + k) % 255 + 1
                };
                Elem::<Gf8B>::from_raw(v as u8)
            })
            .collect();
        hybrid.push_deferred_field_row(&sup, &coeffs, &zero);
    }
    // Redundant binary rows so steady-state verification also executes.
    hybrid.push_binary_row(&[0, 1], &zero);
    hybrid.push_binary_row(&[2, 3], &zero);
    let mut hybrid_values = Matrix::<Gf8B>::zeros(cols, sym).unwrap();
    let mut hybrid_determined = vec![false; cols];
    hybrid
        .solve_into(&mut hybrid_values, &mut hybrid_determined)
        .unwrap();
    let sol = hybrid.solve().unwrap();

    let plan = hybrid.compile_plan();
    let mut scratch = HybridPlanScratch::<Gf8B>::new();
    let eqs = plan.equations();
    let flat_rhs = vec![0u8; eqs * sym];
    let mut plan_values = Matrix::<Gf8B>::zeros(cols, sym).unwrap();
    // Warm scratch.
    let _ = plan
        .solve_into(&flat_rhs, sym, &mut plan_values, &mut scratch)
        .unwrap();
    let _ = plan
        .solve_rows_into(
            |r| Some(&flat_rhs[r * sym..(r + 1) * sym]),
            sym,
            &mut plan_values,
            &mut scratch,
        )
        .unwrap();

    let start = alloc_count();

    mat.gather_rows_into(&gather_list[..16], &mut dst);
    mat.gather_rows_add(&gather_list, &mut dst);
    sol.gather_rows_into(&gather_list[..16], &mut dst);
    sol.gather_rows_add(&gather_list, &mut dst);

    hybrid.replace_rhs(0, &zero);
    black_box(
        hybrid
            .resolve_into(&mut hybrid_values, &mut hybrid_determined)
            .unwrap(),
    );
    black_box(
        plan.solve_into(&flat_rhs, sym, &mut plan_values, &mut scratch)
            .unwrap(),
    );
    black_box(
        plan.solve_rows_into(
            |r| {
                if r == 0 {
                    None
                } else {
                    Some(&flat_rhs[r * sym..(r + 1) * sym])
                }
            },
            sym,
            &mut plan_values,
            &mut scratch,
        )
        .unwrap(),
    );

    assert_eq!(
        alloc_count() - start,
        0,
        "steady-state gather, resolve_into, or HybridPlan solve allocated",
    );
}

#[test]
fn wide_spill_hybrid_solve_does_not_allocate_in_steady_state() {
    let _ = fgf::backend_for::<Gf8B>();

    let active = 24usize;
    let inactive = 140usize;
    let cols = active + inactive;
    let sym = 16usize;
    let initial: Vec<u32> = (active as u32..cols as u32).collect();
    let mut hybrid = Hybrid::<Gf8B>::with_initial_inactive(cols, sym, &initial);
    let zero = vec![0u8; sym];

    for c in 0..active as u32 {
        hybrid.push_binary_row(&[c, (active + 128 + (c as usize % 12)) as u32], &zero);
    }
    // Wide rows (> 8 active cols) spilling `SmallCols` and `SmallWords`.
    for r in 0..8usize {
        let mut sup: Vec<u32> = (r..r + 12).map(|c| c as u32).collect();
        sup.push((active + 130 + r) as u32);
        hybrid.push_binary_row(&sup, &zero);
    }
    // 20 deferred rows exercising deferred release in steady state.
    for d in 0..20usize {
        let sup = vec![(d % active) as u32, (active + d) as u32];
        let coeffs = vec![Elem::<Gf8B>::from_raw(3), Elem::<Gf8B>::from_raw(5)];
        hybrid.push_deferred_field_row(&sup, &coeffs, &zero);
    }
    for d in 20..inactive {
        hybrid.push_binary_row(&[(active + d) as u32], &zero);
    }

    let mut values = Matrix::<Gf8B>::zeros(cols, sym).unwrap();
    let mut determined = vec![false; cols];
    // Warm up retained spill capacities and scratch buffers.
    assert_eq!(
        hybrid.solve_into(&mut values, &mut determined).unwrap(),
        cols
    );

    let start = alloc_count();
    assert_eq!(
        black_box(hybrid.solve_into(&mut values, &mut determined).unwrap()),
        cols
    );
    assert_eq!(
        alloc_count() - start,
        0,
        "steady-state wide spill hybrid solve allocated",
    );
}

#[test]
fn occupied_units_do_not_allocate_after_advancing() {
    use gfm::incremental::Innovation;

    // Warm `fgf`'s one-time backend dispatch cache before the counted interval
    // so process-isolated runs (e.g. `nextest` with `SIMD_BACKEND` set) do not
    // attribute `simdispatch`'s env lookup to `absorb_unit`.
    let _ = fgf::backend_for::<Gf8B>();

    for mode in [EchelonMode::Forward, EchelonMode::PropagateUnits] {
        let mut ech = Echelon::<Gf8B>::new(3, 2, mode).unwrap();
        ech.advance_prefix(2);
        ech.absorb(&[1, 1, 0], &[7, 9]);

        let start = alloc_count();
        let innovative = ech.absorb_unit(0, &[3, 5]);
        let dependent = ech.absorb_unit(1, &[4, 12]);
        let allocated = alloc_count() - start;

        assert_eq!(innovative, Innovation::Innovative { pivot: 1 });
        assert_eq!(dependent, Innovation::Dependent);
        assert_eq!(allocated, 0, "{mode:?}");
    }
}

#[test]
fn redecompose_rect_bits_redecompose_and_level3_queries_do_not_allocate() {
    let _ = fgf::backend_for::<Gf8B>();

    // 1. bits::Ple::redecompose in Plain mode (37 × 100).
    let (p_rows, p_cols) = (37usize, 100usize);
    let mut b_plain_mat = BitMatrix::zeros(p_rows, p_cols).unwrap();
    for r in 0..p_rows {
        for c in 0..p_cols {
            b_plain_mat.set(r, c, (r * 13 + c * 7).is_multiple_of(5) || r == c);
        }
    }
    let mut b_scratch = BitPleScratch::new();
    let mut b_plain_ple =
        BitPle::decompose(BitMatrix::zeros(p_rows, p_cols).unwrap(), &mut b_scratch);
    b_plain_ple.redecompose(&b_plain_mat, &mut b_scratch);

    // 2. bits::Ple::redecompose in multi-stripe M4RI mode (200 × 1100).
    let (m_rows, m_cols) = (200usize, 1100usize);
    let mut b_m4ri_mat = BitMatrix::zeros(m_rows, m_cols).unwrap();
    for r in 0..m_rows {
        b_m4ri_mat.set(r, r, true);
        b_m4ri_mat.set(r, (r * 17 + 11) % m_cols, true);
        b_m4ri_mat.set(r, (r * 29 + 1025) % m_cols, true);
    }
    let mut b_m4ri_ple =
        BitPle::decompose(BitMatrix::zeros(m_rows, m_cols).unwrap(), &mut b_scratch);
    b_m4ri_ple.redecompose(&b_m4ri_mat, &mut b_scratch);

    let start = alloc_count();
    b_plain_ple.redecompose(&b_plain_mat, &mut b_scratch);
    b_m4ri_ple.redecompose(&b_m4ri_mat, &mut b_scratch);
    assert_eq!(
        alloc_count() - start,
        0,
        "bits::Ple::redecompose allocated in steady state"
    );

    // 3. dense::Ple::redecompose_rect + right_kernel_column_into.
    // Warm `Ple` on an all-zero backing matrix to ensure `MatrixWork` is
    // preallocated even before the first nonzero panel runs.
    let (cap_r, cap_c) = (96usize, 96usize);
    let mut full = Matrix::<Gf8B>::zeros(cap_r, cap_c).unwrap();
    for r in 0..cap_r {
        full.row_mut(r)
            .copy_from_slice(&noise(cap_c, 0xD100 + r as u64));
    }
    // Zero last two columns in the active 64 × 66 window so nullity >= 2.
    let mut rect_src = full.clone();
    for r in 0..64 {
        rect_src.set(r, 64, Elem::<Gf8B>::ZERO);
        rect_src.set(r, 65, Elem::<Gf8B>::ZERO);
    }
    let mut ple = Ple::decompose(Matrix::<Gf8B>::zeros(cap_r, cap_c).unwrap());
    let mut kcol = vec![Elem::<Gf8B>::ZERO; 66];

    // 4. Level-3 inverse_into and solve_into above TRSM_BLOCK (n = 40).
    let n = 40usize;
    let mut inv_src = Matrix::<Gf8B>::zeros(n, n).unwrap();
    for r in 0..n {
        inv_src.set(r, r, Elem::<Gf8B>::ONE);
        for c in (r + 1)..n {
            if (r + c).is_multiple_of(3) {
                inv_src.set(
                    r,
                    c,
                    Elem::<Gf8B>::from_raw(((r * 5 + c * 3) % 255 + 1) as u8),
                );
            }
        }
        for c in 0..r {
            if (r * 2 + c).is_multiple_of(5) {
                inv_src.set(r, c, Elem::<Gf8B>::from_raw(((r + c * 7) % 255 + 1) as u8));
            }
        }
    }
    let big_ple = Ple::decompose(inv_src);
    assert_eq!(big_ple.rank(), n);
    let mut big_inv = Matrix::<Gf8B>::zeros(n, n).unwrap();
    let big_rhs = Matrix::<Gf8B>::from_rows(n, 4, &noise(n * 4, 0xE222)).unwrap();
    let mut big_sol = Matrix::<Gf8B>::zeros(n, 4).unwrap();
    let mut big_scratch = SolveScratch::<Gf8B>::new();
    big_ple
        .solve_into(&big_rhs, &mut big_sol, &mut big_scratch)
        .unwrap();

    let start = alloc_count();
    ple.redecompose_rect(&rect_src, 64, 66);
    ple.right_kernel_column_into(0, &mut kcol);
    big_ple.inverse_into(&mut big_inv).unwrap();
    big_ple
        .solve_into(&big_rhs, &mut big_sol, &mut big_scratch)
        .unwrap();
    assert_eq!(
        alloc_count() - start,
        0,
        "redecompose_rect, right_kernel_column_into, or Level-3 solve/inverse allocated"
    );
    black_box(kcol);
    black_box(ple.rank());
}

#[test]
fn wave2_bits_single_solve_and_rect_with_kernel_do_not_allocate() {
    use common::Mersenne31;

    let _ = fgf::backend_for::<Gf8B>();
    let _ = fgf::backend_for::<Mersenne31>();

    // 1. bits::Ple::solve_into (nrhs == 1): warm on rank 0, then redecompose
    //    to full rank across a 64-bit word boundary and re-solve with 0 allocs.
    let n = 73usize;
    let mut b_scratch = BitPleScratch::new();
    let mut b_ple = BitPle::decompose(BitMatrix::zeros(n, n).unwrap(), &mut b_scratch);
    assert_eq!(b_ple.rank(), 0);
    let zero_rhs = BitMatrix::zeros(n, 1).unwrap();
    let mut b_sol = BitMatrix::zeros(n, 1).unwrap();
    let mut b_solve_scratch = BitSolveScratch::new();
    b_ple
        .solve_into(&zero_rhs, &mut b_sol, &mut b_solve_scratch)
        .unwrap();

    let mut b_full = BitMatrix::zeros(n, n).unwrap();
    for r in 0..n {
        b_full.set(r, r, true);
        for c in (r + 1)..n {
            if (r * 7 + c * 3).is_multiple_of(5) {
                b_full.set(r, c, true);
            }
        }
    }
    b_ple.redecompose(&b_full, &mut b_scratch);
    assert_eq!(b_ple.rank(), n);
    let mut b_rhs = BitMatrix::zeros(n, 1).unwrap();
    for r in 0..n {
        b_rhs.set(r, 0, (r * 3 + 1).is_multiple_of(2));
    }

    let start = alloc_count();
    b_ple
        .solve_into(&b_rhs, &mut b_sol, &mut b_solve_scratch)
        .unwrap();
    assert_eq!(
        alloc_count() - start,
        0,
        "bits::Ple::solve_into (nrhs == 1) allocated after rank-0 warm-up"
    );
    for r in 0..n {
        let mut acc = false;
        for c in 0..n {
            acc ^= b_full.get(r, c) && b_sol.get(c, 0);
        }
        assert_eq!(acc, b_rhs.get(r, 0));
    }

    // 2. dense::Ple::redecompose_rect_with + right_kernel_for_column_into
    //    for Gf8B and Mersenne31.
    let (cap_r, cap_c) = (96usize, 96usize);
    let (act_r, act_c) = (64usize, 66usize);

    let mut ple_gf8 = Ple::decompose(Matrix::<Gf8B>::zeros(cap_r, cap_c).unwrap());
    let gf8_data = noise(act_r * act_c, 0xF101);
    let mut kcol_gf8 = vec![Elem::<Gf8B>::ZERO; act_c];

    let mut ple_m31 = Ple::decompose(Matrix::<Mersenne31>::zeros(cap_r, cap_c).unwrap());
    let m31_rows: Vec<Vec<Elem<Mersenne31>>> = (0..act_r)
        .map(|r| {
            let bytes = noise(act_c * 4, 0xF201 + r as u64);
            (0..act_c)
                .map(|c| {
                    if c == 0 || c == act_c - 1 {
                        Elem::<Mersenne31>::ZERO
                    } else {
                        <Mersenne31 as fgf::FieldBuffer>::decode(&bytes[c * 4..(c + 1) * 4])
                    }
                })
                .collect()
        })
        .collect();
    let mut kcol_m31 = vec![Elem::<Mersenne31>::ZERO; act_c];

    let start = alloc_count();
    ple_gf8.redecompose_rect_with(act_r, act_c, |view| {
        for r in 0..act_r {
            let row = view.row_mut(r);
            row.copy_from_slice(&gf8_data[r * act_c..(r + 1) * act_c]);
            row[0] = 0;
            row[act_c - 1] = 0;
        }
    });
    ple_gf8.right_kernel_for_column_into(0, &mut kcol_gf8);
    ple_gf8.right_kernel_for_column_into(act_c - 1, &mut kcol_gf8);

    ple_m31.redecompose_rect_with(act_r, act_c, |view| {
        for (r, src) in m31_rows.iter().enumerate() {
            for (c, &val) in src.iter().enumerate() {
                view.set(r, c, val);
            }
        }
    });
    ple_m31.right_kernel_for_column_into(0, &mut kcol_m31);
    ple_m31.right_kernel_for_column_into(act_c - 1, &mut kcol_m31);
    assert_eq!(
        alloc_count() - start,
        0,
        "redecompose_rect_with or right_kernel_for_column_into allocated"
    );
    black_box((kcol_gf8, kcol_m31));
}

#[test]
fn wave3b_bits_m4ri_and_trsm_do_not_allocate() {
    let _ = fgf::backend_for::<Gf8B>();

    let n = 200usize;
    let mut ple_scratch = BitPleScratch::new();
    // Warm M4RI `PleScratch` on a rank-0 matrix above `M4RI_CROSSOVER`.
    let mut b_ple = BitPle::decompose(BitMatrix::zeros(n, n).unwrap(), &mut ple_scratch);
    assert_eq!(b_ple.rank(), 0);

    // Dense full-rank `L * U` fixture of order 200.
    let row_bytes = n.div_ceil(8);
    let mut upper = vec![0u8; n * row_bytes];
    for r in 0..n {
        upper[r * row_bytes + r / 8] |= 1u8 << (r % 8);
        for c in (r + 1)..n {
            if (r * 7 + c * 3).is_multiple_of(5) {
                upper[r * row_bytes + c / 8] |= 1u8 << (c % 8);
            }
        }
    }
    let mut data = vec![0u8; n * row_bytes];
    for r in 0..n {
        let dst = &mut data[r * row_bytes..(r + 1) * row_bytes];
        for term in 0..r {
            if (r * 3 + term * 11).is_multiple_of(4) {
                fgf::ops::bits::xor_assign(dst, &upper[term * row_bytes..(term + 1) * row_bytes]);
            }
        }
        fgf::ops::bits::xor_assign(dst, &upper[r * row_bytes..(r + 1) * row_bytes]);
    }
    let b_full = BitMatrix::from_rows(n, n, &data).unwrap();

    // Rank-deficient rectangular fixture for wide kernel & unaligned-rank RREF.
    let (def_m, def_n, def_rank) = (200usize, 260usize, 185usize);
    let def_rb = def_n.div_ceil(8);
    let mut def_data = vec![0u8; def_m * def_rb];
    for r in 0..def_rank {
        let dst = &mut def_data[r * def_rb..(r + 1) * def_rb];
        dst[r / 8] |= 1u8 << (r % 8);
        for c in (r + 1)..def_n {
            if (r * 5 + c * 13).is_multiple_of(7) {
                dst[c / 8] |= 1u8 << (c % 8);
            }
        }
    }
    let b_def = BitMatrix::from_rows(def_m, def_n, &def_data).unwrap();
    let mut b_def_ple =
        BitPle::decompose(BitMatrix::zeros(def_m, def_n).unwrap(), &mut ple_scratch);
    b_def_ple.redecompose(&b_def, &mut ple_scratch);
    assert_eq!(b_def_ple.rank(), def_rank);

    // Narrow-nullity fixture exercising the stack `[u64; 256]` kernel path.
    let (nk_m, nk_n) = (180usize, 200usize);
    let nk_rb = nk_n.div_ceil(8);
    let mut nk_data = vec![0u8; nk_m * nk_rb];
    for r in 0..nk_m {
        let dst = &mut nk_data[r * nk_rb..(r + 1) * nk_rb];
        dst[r / 8] |= 1u8 << (r % 8);
        for c in (r + 1)..nk_n {
            if (r * 11 + c * 3).is_multiple_of(6) {
                dst[c / 8] |= 1u8 << (c % 8);
            }
        }
    }
    let b_nk = BitMatrix::from_rows(nk_m, nk_n, &nk_data).unwrap();
    let b_nk_ple = BitPle::decompose(b_nk, &mut ple_scratch);
    assert_eq!(b_nk_ple.rank(), nk_m);

    // Pre-size RHS, output, and per-width solve scratches.
    let rhs16 = BitMatrix::from_rows(n, 16, &noise(n * 2, 0x3B10)).unwrap();
    let rhs128 = BitMatrix::from_rows(n, 128, &noise(n * 16, 0x3B11)).unwrap();
    let rhs1100 = BitMatrix::from_rows(n, 1100, &noise(n * 1100usize.div_ceil(8), 0x3B12)).unwrap();
    let mut sol16 = BitMatrix::zeros(n, 16).unwrap();
    let mut sol128 = BitMatrix::zeros(n, 128).unwrap();
    let mut sol1100 = BitMatrix::zeros(n, 1100).unwrap();
    let mut scratch16 = BitSolveScratch::new();
    let mut scratch128 = BitSolveScratch::new();
    let mut scratch1100 = BitSolveScratch::new();
    let mut inv_out = BitMatrix::zeros(n, n).unwrap();
    let mut rref_sq = BitMatrix::zeros(n, n).unwrap();
    let mut rref_def = BitMatrix::zeros(def_m, def_n).unwrap();
    let mut kern_wide = BitMatrix::zeros(def_n, def_n - def_rank).unwrap();
    let mut kern_narrow = BitMatrix::zeros(nk_n, nk_n - nk_m).unwrap();

    // Warm each solve scratch on the rank-0 factorization first.
    let zero16 = BitMatrix::zeros(n, 16).unwrap();
    let zero128 = BitMatrix::zeros(n, 128).unwrap();
    let zero1100 = BitMatrix::zeros(n, 1100).unwrap();
    b_ple
        .solve_into(&zero16, &mut sol16, &mut scratch16)
        .unwrap();
    b_ple
        .solve_into(&zero128, &mut sol128, &mut scratch128)
        .unwrap();
    b_ple
        .solve_into(&zero1100, &mut sol1100, &mut scratch1100)
        .unwrap();

    let start = alloc_count();
    b_ple.redecompose(&b_full, &mut ple_scratch);
    b_ple
        .solve_into(&rhs16, &mut sol16, &mut scratch16)
        .unwrap();
    b_ple
        .solve_into(&rhs128, &mut sol128, &mut scratch128)
        .unwrap();
    b_ple
        .solve_into(&rhs1100, &mut sol1100, &mut scratch1100)
        .unwrap();
    b_ple.inverse_into(&mut inv_out).unwrap();
    b_ple.rref_into(&mut rref_sq);
    b_def_ple.redecompose(&b_def, &mut ple_scratch);
    b_def_ple.right_kernel_into(&mut kern_wide);
    b_def_ple.rref_into(&mut rref_def);
    b_nk_ple.right_kernel_into(&mut kern_narrow);
    assert_eq!(
        alloc_count() - start,
        0,
        "Wave 3B M4RI redecompose or TRSM allocated in steady state"
    );
    assert_eq!(b_ple.rank(), n);
    black_box((
        sol16,
        sol128,
        sol1100,
        inv_out,
        rref_sq,
        rref_def,
        kern_wide,
        kern_narrow,
    ));
}
