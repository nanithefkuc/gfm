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
