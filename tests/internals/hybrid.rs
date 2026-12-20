//! `Hybrid` and a full dense `Ple` over the same system agree on rank, on the
//! solution, and on the inconsistency verdict — across generated system
//! families, hand-built elimination shapes, initially inactive column sets,
//! deferred rows, the hot GF(2) merge paths, and payload-only replay. The
//! schedule is checked alongside the answer: deferral stays byte-identical
//! while doing fewer row operations, widening touches exactly the rows it
//! must, and inactivation stays at the square-root scale.

// Index arithmetic across several matrices at once; iterators would obscure it.
#![allow(clippy::needless_range_loop)]

use crate::common;

use common::{Gf8B, Gf8D, Gf16, draw};
use fgf::{Elem, FieldBuffer, FieldElem};
use gfm::InconsistentError;
use gfm::dense::{Matrix, Ple, SolveScratch};
use gfm::hybrid::{Hybrid, HybridPlan, HybridPlanScratch, SparseEquation, SparseEquationSource};
use gfm::internals::HybridInternals;

type Equation<F> = (Vec<u32>, Vec<Elem<F>>, Vec<u8>);
type E = Elem<Gf8B>;

/// A generated sparse system over `n` unknowns with `sym` symbol elements per
/// row. Each row is `(support, coeffs, rhs)` with `rhs` packed bytes.
struct System<F: FieldBuffer> {
    n: usize,
    sym: usize,
    rows: Vec<Equation<F>>,
}

impl<F: FieldBuffer> System<F> {
    fn new(n: usize, sym: usize) -> Self {
        Self {
            n,
            sym,
            rows: Vec::new(),
        }
    }

    fn sym_len(&self) -> usize {
        self.sym * F::BYTES
    }

    /// Packs a row of symbol elements to bytes.
    fn pack(row: &[Elem<F>]) -> Vec<u8> {
        let mut out = vec![0u8; row.len() * F::BYTES];
        for (i, &e) in row.iter().enumerate() {
            F::encode(&mut out[i * F::BYTES..(i + 1) * F::BYTES], e);
        }
        out
    }

    /// Adds a row with the given coefficients and a right-hand side induced by
    /// the true solution `x`, so the system stays consistent.
    fn push_consistent(&mut self, support: Vec<u32>, coeffs: Vec<Elem<F>>, x: &[Vec<Elem<F>>]) {
        let mut rhs = vec![Elem::<F>::ZERO; self.sym];
        for (&c, &co) in support.iter().zip(&coeffs) {
            for s in 0..self.sym {
                rhs[s] = rhs[s].add(co.mul(x[c as usize][s]));
            }
        }
        self.rows.push((support, coeffs, Self::pack(&rhs)));
    }

    fn build_hybrid(&self) -> Hybrid<F> {
        self.build_hybrid_with(&[])
    }

    /// Builds the solver with `initial_inactive` pre-inactivated.
    fn build_hybrid_with(&self, initial_inactive: &[u32]) -> Hybrid<F> {
        let mut hybrid =
            Hybrid::<F>::with_initial_inactive(self.n, self.sym_len(), initial_inactive);
        hybrid.extend_equations(self);
        hybrid
    }

    fn dense(&self) -> (Matrix<F>, Matrix<F>) {
        let m = self.rows.len();
        let mut a = Matrix::<F>::zeros(m, self.n).unwrap();
        let mut b = Matrix::<F>::zeros(m, self.sym).unwrap();
        for (i, (support, coeffs, rhs)) in self.rows.iter().enumerate() {
            for (&c, &co) in support.iter().zip(coeffs) {
                a.set(i, c as usize, co);
            }
            b.row_mut(i).copy_from_slice(rhs);
        }
        (a, b)
    }

    /// Checks that `x` (per-column symbols) satisfies every equation.
    fn satisfied_by(&self, value: impl Fn(usize) -> Vec<Elem<F>>) -> bool {
        let cache: Vec<Vec<Elem<F>>> = (0..self.n).map(&value).collect();
        for (support, coeffs, rhs) in &self.rows {
            let mut acc = vec![Elem::<F>::ZERO; self.sym];
            for (&c, &co) in support.iter().zip(coeffs) {
                for s in 0..self.sym {
                    acc[s] = acc[s].add(co.mul(cache[c as usize][s]));
                }
            }
            if Self::pack(&acc) != *rhs {
                return false;
            }
        }
        true
    }
}

impl<F: FieldBuffer> SparseEquationSource<F> for System<F> {
    fn for_each_equation(&self, visit: &mut impl FnMut(SparseEquation<'_, F>)) {
        for (support, coeffs, rhs) in &self.rows {
            if coeffs.iter().all(|coefficient| coefficient.is_one()) {
                visit(SparseEquation::Binary { support, rhs });
            } else {
                visit(SparseEquation::Field {
                    support,
                    coeffs,
                    rhs,
                });
            }
        }
    }
}

/// A random true solution.
fn random_solution<F: FieldBuffer>(n: usize, sym: usize, seed: u64) -> Vec<Vec<Elem<F>>> {
    let mut st = seed | 1;
    (0..n)
        .map(|_| {
            (0..sym)
                .map(|_| {
                    let mut bytes = [0u8; 8];
                    for b in bytes.iter_mut().take(F::BYTES) {
                        *b = draw(&mut st, 256) as u8;
                    }
                    F::decode(&bytes[..F::BYTES])
                })
                .collect()
        })
        .collect()
}

/// A sorted, distinct random support of the given weight over `0..n`.
fn support(n: usize, weight: usize, st: &mut u64) -> Vec<u32> {
    let mut cols = Vec::new();
    let mut guard = 0;
    while cols.len() < weight && guard < weight * 20 {
        let c = draw(st, n) as u32;
        if !cols.contains(&c) {
            cols.push(c);
        }
        guard += 1;
    }
    cols.sort_unstable();
    cols
}

/// Pushes `m` random consistent binary rows over `sys.n` columns; each row's
/// weight is drawn by `w`.
fn push_random_binary_rows<F: FieldBuffer>(
    sys: &mut System<F>,
    m: usize,
    w: impl Fn(&mut u64) -> usize,
    x: &[Vec<Elem<F>>],
    st: &mut u64,
) {
    for _ in 0..m {
        let sup = support(sys.n, w(st), st);
        let coeffs = vec![Elem::<F>::ONE; sup.len()];
        sys.push_consistent(sup, coeffs, x);
    }
}

/// Pushes `n` unit rows pinning each column to its planted value.
fn push_identity_rows<F: FieldBuffer>(sys: &mut System<F>, x: &[Vec<Elem<F>>]) {
    for column in 0..sys.n {
        sys.push_consistent(vec![column as u32], vec![Elem::<F>::ONE], x);
    }
}

/// The packed payload induced by `support`/`coeffs` at the true solution `x`,
/// for tests that push rows straight into a `Hybrid`.
fn payload(support: &[u32], coeffs: &[E], x: &[Vec<E>], sym: usize) -> Vec<u8> {
    let mut rhs = vec![E::ZERO; sym];
    for (&c, &co) in support.iter().zip(coeffs) {
        for s in 0..sym {
            rhs[s] = rhs[s].add(co.mul(x[c as usize][s]));
        }
    }
    System::<Gf8B>::pack(&rhs)
}

/// The oracle system behind explicit `(support, coeffs)` rows: the same
/// equations, with right-hand sides induced by the true solution `x`.
fn system_of(n: usize, sym: usize, rows: &[(Vec<u32>, Vec<E>)], x: &[Vec<E>]) -> System<Gf8B> {
    let mut sys = System::<Gf8B>::new(n, sym);
    for (support, coeffs) in rows {
        sys.push_consistent(support.clone(), coeffs.clone(), x);
    }
    sys
}

fn read_row<F: FieldBuffer>(bytes: &[u8], sym: usize) -> Vec<Elem<F>> {
    (0..sym)
        .map(|s| F::decode(&bytes[s * F::BYTES..(s + 1) * F::BYTES]))
        .collect()
}

/// The seam each row enters the solver through; tests pin the ingress they
/// exercise. `Mixed` is what `extend_equations` does: binary for all-one rows,
/// field otherwise.
#[derive(Clone, Copy)]
enum Ingress {
    Binary,
    Field,
    Mixed,
}

/// Builds a solver with `rows` pushed through `ingress`, payloads induced by
/// the true solution `x`.
fn hybrid_from_rows(
    n: usize,
    sym: usize,
    rows: &[(Vec<u32>, Vec<E>)],
    ingress: Ingress,
    x: &[Vec<E>],
) -> Hybrid<Gf8B> {
    let mut hybrid = Hybrid::<Gf8B>::new(n, sym);
    for (support, coeffs) in rows {
        let rhs = payload(support, coeffs, x, sym);
        match ingress {
            Ingress::Binary => hybrid.push_binary_row(support, &rhs),
            Ingress::Field => hybrid.push_field_row(support, coeffs, &rhs),
            Ingress::Mixed => {
                if coeffs.iter().all(|c| c.is_one()) {
                    hybrid.push_binary_row(support, &rhs);
                } else {
                    hybrid.push_field_row(support, coeffs, &rhs);
                }
            }
        }
    }
    hybrid
}

/// Solves `rows` through `ingress` and checks the planted solution against the
/// dense oracle.
fn assert_rows_match_ple(
    n: usize,
    sym: usize,
    rows: &[(Vec<u32>, Vec<E>)],
    ingress: Ingress,
    x: &[Vec<E>],
) {
    let solved = hybrid_from_rows(n, sym, rows, ingress, x).solve();
    assert_solution_matches_ple(&system_of(n, sym, rows, x), &solved, Some(x));
}

/// Dense-`Ple` reference: rank, consistency, solution, and the columns whose
/// values are invariant across every solution.
fn ple_reference<F: FieldBuffer>(sys: &System<F>) -> (usize, bool, Option<Matrix<F>>, Vec<bool>) {
    let (a, b) = sys.dense();
    let ple = Ple::decompose(a);
    let rank = ple.rank();
    let mut kernel = Matrix::<F>::zeros(sys.n, sys.n - rank).unwrap();
    ple.right_kernel_into(&mut kernel);
    let determined = (0..sys.n)
        .map(|row| kernel.row(row).iter().all(|&byte| byte == 0))
        .collect();
    let mut out = Matrix::<F>::zeros(sys.n, sys.sym).unwrap();
    match ple.solve_into(&b, &mut out, &mut SolveScratch::new()) {
        Ok(()) => (rank, true, Some(out), determined),
        Err(InconsistentError { .. }) => (rank, false, None, determined),
    }
}

/// The whole property, on one already-solved system: the inconsistency verdict,
/// the rank, that the answer satisfies every original equation, determinedness
/// column by column, the value of every determined column — and, when the
/// planted solution is supplied, that every determined column reads that
/// planted value back exactly.
fn assert_solution_matches_ple<F: FieldBuffer>(
    sys: &System<F>,
    solved: &Result<gfm::hybrid::Solution<F>, InconsistentError>,
    planted: Option<&[Vec<Elem<F>>]>,
) {
    let (rank_p, consistent_p, sol_p, determined_p) = ple_reference(sys);
    match solved {
        Ok(sol) => {
            assert!(consistent_p, "hybrid solved an inconsistent system");
            assert_eq!(sol.rank(), rank_p, "rank");
            // The hybrid solution satisfies every original equation.
            assert!(
                sys.satisfied_by(|c| read_row::<F>(sol.value(c), sys.sym)),
                "hybrid solution does not satisfy the system"
            );
            let p = sol_p.unwrap();
            assert!(
                sys.satisfied_by(|column| read_row::<F>(p.row(column), sys.sym)),
                "dense Ple solution does not satisfy the {}x{} rank-{} system",
                sys.rows.len(),
                sys.n,
                rank_p
            );
            for (column, &expected_determined) in determined_p.iter().enumerate() {
                assert_eq!(
                    sol.is_determined(column),
                    expected_determined,
                    "determinedness mismatch at col {column}"
                );
                if expected_determined {
                    assert_eq!(
                        sol.value(column),
                        p.row(column),
                        "determined solution mismatch at col {column}"
                    );
                    if let Some(x) = planted {
                        let packed = System::<F>::pack(&x[column]);
                        assert_eq!(
                            sol.value(column),
                            &packed[..],
                            "determined column {column} does not recover the planted solution"
                        );
                    }
                }
            }
        }
        Err(InconsistentError { .. }) => {
            assert!(!consistent_p, "hybrid rejected a consistent system");
        }
    }
}

/// The whole property, on one system.
fn assert_matches_ple<F: FieldBuffer>(sys: &System<F>) {
    assert_matches_ple_with(sys, &[])
}

/// The whole property, on one system whose `initial_inactive` columns start in
/// the inactive set.
fn assert_matches_ple_with<F: FieldBuffer>(sys: &System<F>, initial_inactive: &[u32]) {
    let mut hybrid = sys.build_hybrid_with(initial_inactive);
    let solved = hybrid.solve();
    assert_solution_matches_ple(sys, &solved, None);
}

/// Asserts every column of `solved` reads the planted value `x` exactly.
fn assert_reads_planted(solved: &gfm::hybrid::Solution<Gf8B>, x: &[Vec<E>], n: usize, sym: usize) {
    for c in 0..n {
        let mut expected = vec![0u8; sym];
        for s in 0..sym {
            Gf8B::encode(&mut expected[s..=s], x[c][s]);
        }
        assert_eq!(solved.value(c), &expected[..], "column {c}");
    }
}

/// Asserts two solutions of the same system agree on rank, determinedness, and
/// the value of every determined column. Undetermined columns hold a
/// schedule-dependent particular solution, so their values are not compared.
fn assert_agree_on_determined<F: FieldBuffer>(
    left: &gfm::hybrid::Solution<F>,
    right: &gfm::hybrid::Solution<F>,
    n: usize,
) {
    assert_eq!(left.rank(), right.rank());
    for column in 0..n {
        assert_eq!(left.is_determined(column), right.is_determined(column));
        if left.is_determined(column) {
            assert_eq!(left.value(column), right.value(column));
        }
    }
}

#[test]
fn random_sparse_matches_ple() {
    for seed in 0..40u64 {
        let mut st = 0x5A5A_0000 ^ seed;
        let n = 8 + draw(&mut st, 40);
        let m = n + draw(&mut st, 20); // over-determined-ish
        let sym = 1 + draw(&mut st, 3);
        let x = random_solution::<Gf8B>(n, sym, seed ^ 0x1234);
        let mut sys = System::<Gf8B>::new(n, sym);
        push_random_binary_rows(&mut sys, m, |st| 1 + draw(st, 5), &x, &mut st);
        assert_matches_ple(&sys);
    }
}

#[test]
fn ldpc_shaped_matches_ple() {
    // Regular low-density: fixed small row weight, enough rows for full rank.
    for seed in 0..20u64 {
        let mut st = 0x1D0C_0000 ^ seed;
        let n = 20 + draw(&mut st, 40);
        let sym = 2;
        let x = random_solution::<Gf8B>(n, sym, seed);
        let mut sys = System::<Gf8B>::new(n, sym);
        push_random_binary_rows(&mut sys, n + n / 2, |_| 3, &x, &mut st);
        assert_matches_ple(&sys);
    }
}

#[test]
fn stopping_set_shaped_matches_ple() {
    // An adversarial cluster S: every row that touches S touches >= 2 of it,
    // so weight-1 peeling stalls on S and the schedule must inactivate.
    for seed in 0..20u64 {
        let mut st = 0x5700_0000u64.wrapping_add(seed);
        let n = 24 + draw(&mut st, 20);
        let sym = 2;
        let s_size = 4 + draw(&mut st, 4);
        let s: Vec<u32> = (0..s_size as u32).collect();
        let x = random_solution::<Gf8B>(n, sym, seed);
        let mut sys = System::<Gf8B>::new(n, sym);
        // Rows over S (each two S-columns plus an outside column).
        for _ in 0..(n) {
            let a = s[draw(&mut st, s.len())];
            let mut b = s[draw(&mut st, s.len())];
            if b == a {
                b = s[(a as usize + 1) % s.len()];
            }
            let outside = (s_size + draw(&mut st, n - s_size)) as u32;
            let mut sup = vec![a, b, outside];
            sup.sort_unstable();
            sup.dedup();
            let coeffs = vec![Elem::<Gf8B>::ONE; sup.len()];
            sys.push_consistent(sup, coeffs, &x);
        }
        // Plenty of light rows elsewhere for overall solvability.
        push_random_binary_rows(&mut sys, n, |_| 2, &x, &mut st);
        assert_matches_ple(&sys);
    }
}

#[test]
fn field_band_matches_ple() {
    // Binary sparse rows plus a band of dense GF(2^8) rows (the HDPC shape).
    for seed in 0..20u64 {
        let mut st = 0xF1E1_0000 ^ seed;
        let n = 16 + draw(&mut st, 24);
        let sym = 2;
        let x = random_solution::<Gf8B>(n, sym, seed);
        let mut sys = System::<Gf8B>::new(n, sym);
        push_random_binary_rows(&mut sys, n, |_| 3, &x, &mut st);
        // A few dense field rows over all columns.
        for _ in 0..6 {
            let sup: Vec<u32> = (0..n as u32).collect();
            let coeffs: Vec<_> = (0..n)
                .map(|_| {
                    let v = 1 + draw(&mut st, 255);
                    <Gf8B as FieldBuffer>::decode(&[v as u8])
                })
                .collect();
            sys.push_consistent(sup, coeffs, &x);
        }
        assert_matches_ple(&sys);
    }
}

#[test]
fn compact_dispatch_covers_max_order() {
    // A = J + 3I at odd order 65 is nonsingular in characteristic two: every
    // coefficient is nonzero, so peeling inactivates 64 columns before the
    // final pivot.
    let n = 65;
    let sym = 2;
    let x = random_solution::<Gf8B>(n, sym, 0x64_C0FF);
    let support: Vec<u32> = (0..n as u32).collect();
    let one = Elem::<Gf8B>::ONE;
    let diagonal = Gf8B::decode(&[2]);
    let mut sys = System::<Gf8B>::new(n, sym);
    for row in 0..n {
        let mut coefficients = vec![one; n];
        coefficients[row] = diagonal;
        sys.push_consistent(support.clone(), coefficients, &x);
    }

    let (solution, stats) = sys.build_hybrid().solve_reported(true).unwrap();
    assert!(solution.is_full_rank());
    assert_eq!(stats.inactivations, 64);
    assert!(sys.satisfied_by(|column| read_row::<Gf8B>(solution.value(column), sym)));
}

#[test]
fn inconsistent_systems_are_rejected() {
    for seed in 0..20u64 {
        let mut st = 0x1FC0_0000 ^ seed;
        let n = 10 + draw(&mut st, 20);
        let sym = 2;
        let x = random_solution::<Gf8B>(n, sym, seed);
        let mut sys = System::<Gf8B>::new(n, sym);
        push_random_binary_rows(&mut sys, n + 5, |_| 3, &x, &mut st);
        // Duplicate an existing row's coefficients with a corrupted RHS.
        let (sup, co, mut rhs) = sys.rows[0].clone();
        rhs[0] ^= 0xFF;
        sys.rows.push((sup, co, rhs));
        assert_matches_ple(&sys);
    }
}

#[test]
fn wider_field_matches_ple() {
    for seed in 0..15u64 {
        let mut st = 0x16A0_0000 ^ seed;
        let n = 10 + draw(&mut st, 20);
        let sym = 2;
        let x = random_solution::<Gf16>(n, sym, seed);
        let mut sys = System::<Gf16>::new(n, sym);
        push_random_binary_rows(&mut sys, n + 8, |st| 1 + draw(st, 4), &x, &mut st);
        assert_matches_ple(&sys);
    }
}

#[test]
fn identity_system_solves_exactly() {
    let (n, sym) = (5usize, 3usize);
    let x = random_solution::<Gf8B>(n, sym, 0x1D);
    let rows: Vec<(Vec<u32>, Vec<E>)> = (0..n).map(|c| (vec![c as u32], vec![E::ONE])).collect();
    let solved = hybrid_from_rows(n, sym, &rows, Ingress::Binary, &x)
        .solve()
        .unwrap();
    assert_eq!(solved.rank(), n);
    assert!(solved.is_full_rank());
    for c in 0..n {
        assert!(solved.is_determined(c));
    }
    assert_reads_planted(&solved, &x, n, sym);
}

/// Duplicate equations force cancelled pivot probes: the column index still
/// lists rows whose entries already cancelled, and those probes change nothing
/// observable.
#[test]
fn duplicate_rows_leave_rank_solution_and_determinedness() {
    let (n, sym) = (24usize, 3usize);
    let x = random_solution::<Gf8B>(n, sym, 0xD401);
    let mut st = 0xD402u64;
    let mut rows: Vec<(Vec<u32>, Vec<E>)> = Vec::new();
    for _ in 0..(n + 10) {
        let cols = support(n, 1 + draw(&mut st, 4), &mut st);
        let coeffs = vec![E::ONE; cols.len()];
        rows.push((cols, coeffs));
    }
    // Duplicate the first six rows verbatim: every duplicate's entries cancel
    // against the original during elimination.
    for i in 0..6 {
        rows.push(rows[i].clone());
    }
    assert_rows_match_ple(n, sym, &rows, Ingress::Binary, &x);
}

/// Field rows whose supports nest force merges past every input weight and
/// cancellation probes in the frozen migration.
#[test]
fn nested_field_rows_match_ple() {
    let (n, sym) = (20usize, 2usize);
    let x = random_solution::<Gf8B>(n, sym, 0xD411);
    let alpha = Gf8B::decode(&[0x1B]);
    let beta = Gf8B::decode(&[0x36]);
    // Nested supports: each row contains the previous one plus a fresh column,
    // so merges widen past every input weight and later probes revisit
    // cancelled entries.
    let mut rows: Vec<(Vec<u32>, Vec<E>)> = Vec::new();
    for k in 2..=10 {
        let support: Vec<u32> = (0..k as u32).collect();
        let coeffs: Vec<E> = (0..k)
            .map(|i| if i % 2 == 0 { alpha } else { beta })
            .collect();
        rows.push((support, coeffs));
    }
    for c in 0..n {
        rows.push((vec![c as u32], vec![E::ONE]));
    }
    assert_rows_match_ple(n, sym, &rows, Ingress::Field, &x);
}

/// One dense field row sharing its columns with many binary rows: the same
/// column is probed after its entries moved to frozen words.
#[test]
fn dense_row_over_binaries_matches_ple() {
    let (n, sym) = (16usize, 2usize);
    let x = random_solution::<Gf8B>(n, sym, 0xD421);
    let mut st = 0xD422u64;
    let mut rows: Vec<(Vec<u32>, Vec<E>)> = Vec::new();
    for _ in 0..(n + 4) {
        let cols = support(n, 2 + draw(&mut st, 3), &mut st);
        let coeffs = vec![E::ONE; cols.len()];
        rows.push((cols, coeffs));
    }
    // A full-width field row: after inactivation its entries migrate to frozen
    // words, and later probes revisit them.
    let support: Vec<u32> = (0..n as u32).collect();
    let coeffs: Vec<E> = (0..n)
        .map(|i| Gf8B::decode(&[0x01 + (i as u8 % 0x7F) + 1]))
        .collect();
    rows.push((support, coeffs));
    assert_rows_match_ple(n, sym, &rows, Ingress::Mixed, &x);
}

#[test]
fn field_rows_with_distant_inactivation_match_ple() {
    // Two field rows on disjoint pairs plus identities elsewhere: the first
    // weight-2 edge inactivates a column the other field row never touches, so
    // its queue entry is re-parked at the same weight.
    let (n, sym) = (8usize, 2usize);
    let x = random_solution::<Gf8B>(n, sym, 0x4C);
    let (alpha, beta) = (Gf8B::decode(&[0x1B]), Gf8B::decode(&[0x36]));
    let (gamma, delta) = (Gf8B::decode(&[0x5D]), Gf8B::decode(&[0xA6]));
    let rows: Vec<(Vec<u32>, Vec<E>)> = vec![
        (vec![0, 1], vec![alpha, beta]),
        (vec![2, 3], vec![gamma, delta]),
        (vec![0, 1], vec![beta, alpha]),
        (vec![2, 3], vec![delta, gamma]),
        (vec![4], vec![E::ONE]),
        (vec![5], vec![E::ONE]),
        (vec![6], vec![E::ONE]),
        (vec![7], vec![E::ONE]),
    ];
    let solved = hybrid_from_rows(n, sym, &rows, Ingress::Field, &x).solve();
    assert_solution_matches_ple(&system_of(n, sym, &rows, &x), &solved, Some(&x));
    assert!(solved.unwrap().is_full_rank());
}

#[test]
fn field_pivot_with_frozen_entries_matches_ple() {
    // A field pivot carrying far inactive columns merges them into a wide
    // binary destination through the cold list-merge path.
    let (n, sym) = (12usize, 2usize);
    let x = random_solution::<Gf8B>(n, sym, 0x6E);
    let initial: Vec<u32> = vec![7, 8, 9];
    let mut hybrid = Hybrid::<Gf8B>::with_initial_inactive(n, sym, &initial);
    let alpha = Gf8B::decode(&[0x1B]);
    // Weight-1 active support over column 0 with three frozen entries: it
    // pivots first and its snapshot spans five columns.
    hybrid.push_field_row(
        &[0, 7, 8, 9],
        &[E::ONE, E::ONE, alpha, E::ONE],
        &payload(&[0, 7, 8, 9], &[E::ONE, E::ONE, alpha, E::ONE], &x, sym),
    );
    hybrid.push_binary_row(
        &[0, 1, 2, 3],
        &payload(&[0, 1, 2, 3], &[E::ONE; 4], &x, sym),
    );
    let rows: Vec<(Vec<u32>, Vec<E>)> = (0..n).map(|c| (vec![c as u32], vec![E::ONE])).collect();
    for (support, coeffs) in &rows {
        hybrid.push_binary_row(support, &payload(support, coeffs, &x, sym));
    }
    let solved = hybrid.solve().unwrap();
    assert!(solved.is_full_rank());
    assert_reads_planted(&solved, &x, n, sym);
}

/// A rank-deficient band: the dense block is singular, so the kernel lift runs
/// and undetermined columns read zero.
#[test]
fn rank_deficient_band_reports_rank_and_zero_free_columns() {
    let (n, sym) = (14usize, 2usize);
    let x = random_solution::<Gf8B>(n, sym, 0xD431);
    // Only columns 0..8 ever appear: rank is at most 8 and columns 8..14 are
    // free.
    let mut st = 0xD432u64;
    let mut rows: Vec<(Vec<u32>, Vec<E>)> = Vec::new();
    for _ in 0..20 {
        let cols = support(8, 1 + draw(&mut st, 4), &mut st);
        let coeffs = vec![E::ONE; cols.len()];
        rows.push((cols, coeffs));
    }
    let sys = system_of(n, sym, &rows, &x);
    let (rank, .., determined) = ple_reference(&sys);
    assert!(rank < n, "test needs a deficient system, got rank {rank}");
    let solved = hybrid_from_rows(n, sym, &rows, Ingress::Binary, &x).solve();
    assert_solution_matches_ple(&sys, &solved, Some(&x));
    let solved = solved.unwrap();
    assert!(!solved.is_full_rank());
    for c in 0..n {
        if !determined[c] {
            assert!(
                solved.value(c).iter().all(|&b| b == 0),
                "free column {c} is not zero"
            );
        }
    }
}

/// The hot GF(2) merge (`axpy_xor_parts`): binary-on-binary elimination that
/// cannot take the fused singleton path. A weight-two system has no weight-one
/// row to peel, so it must inactivate a column before pivoting; the supports
/// are drawn so overlaps both cancel (a shared column drops out of the XOR)
/// and widen (a new column enters the destination). The system must solve to
/// the same rank, determinedness, and determined values as a dense `Ple`, and
/// recover the planted solution.
#[test]
fn weight_two_systems_eliminate_through_the_hot_binary_merge() {
    let (n, sym) = (16usize, 2usize);
    let x = random_solution::<Gf8B>(n, sym, 0x60A1);
    // Three redundant full covers of the column set (each cover sums to one
    // equation per column, and their union keeps every column degree high
    // enough that no inactivation strands a weight-one row), plus cross-links
    // that each share one column with a pair above (cancels in the merge) and
    // pair it with a distant one (widens it).
    let supports: Vec<Vec<u32>> = vec![
        vec![0, 1],
        vec![2, 3],
        vec![4, 5],
        vec![6, 7],
        vec![8, 9],
        vec![10, 11],
        vec![12, 13],
        vec![14, 15],
        vec![0, 2],
        vec![4, 6],
        vec![8, 10],
        vec![12, 14],
        vec![1, 3],
        vec![5, 7],
        vec![9, 11],
        vec![13, 15],
        vec![0, 8],
        vec![1, 9],
        vec![2, 10],
        vec![3, 11],
        vec![4, 12],
        vec![5, 13],
        vec![6, 14],
        vec![7, 15],
        vec![0, 4],
        vec![8, 12],
        vec![1, 5],
        vec![9, 13],
    ];
    for support in &supports {
        assert_eq!(support.len(), 2);
    }
    let rows: Vec<(Vec<u32>, Vec<E>)> = supports
        .iter()
        .map(|s| (s.clone(), vec![E::ONE; s.len()]))
        .collect();
    assert_rows_match_ple(n, sym, &rows, Ingress::Binary, &x);
}

/// The two residual `continue` arms around the merge call site are live
/// elimination facts, not dead code: a duplicate equation leaves a stale
/// column-index listing whose entry already cancelled, and a singleton pivot
/// still probes rows that never carried its column. Both probes change nothing
/// observable — rank, solution, and determinedness still match the dense
/// oracle.
#[test]
fn stale_and_absent_pivot_probes_change_nothing() {
    let (n, sym) = (16usize, 2usize);
    let x = random_solution::<Gf8B>(n, sym, 0x60B2);
    let mut supports: Vec<Vec<u32>> = vec![
        vec![0, 1],
        vec![2, 3],
        vec![4, 5],
        vec![6, 7],
        vec![8, 9],
        vec![10, 11],
        vec![12, 13],
        vec![14, 15],
        vec![0, 2],
        vec![4, 6],
        vec![8, 10],
        vec![12, 14],
        vec![1, 3],
        vec![5, 7],
        vec![9, 11],
        vec![13, 15],
        vec![0, 8],
        vec![1, 9],
        vec![2, 10],
        vec![3, 11],
        vec![4, 12],
        vec![5, 13],
        vec![6, 14],
        vec![7, 15],
    ];
    // A verbatim duplicate of the first equation: after the original
    // eliminates, the copy's entry under the same pivot column has already
    // cancelled, so the probe hits the stale-listing `continue`.
    supports.push(supports[0].clone());
    // Weight-one rows on columns the singleton branch never pivots: their
    // listings stay live under other columns and probe pivots they do not
    // carry, exercising the singleton-path `continue`.
    supports.push(vec![0]);
    supports.push(vec![15]);
    assert_eq!(supports.len(), 27);

    let rows: Vec<(Vec<u32>, Vec<E>)> = supports
        .iter()
        .map(|s| (s.clone(), vec![E::ONE; s.len()]))
        .collect();
    assert_rows_match_ple(n, sym, &rows, Ingress::Binary, &x);
}

/// The cold list-merge path (`axpy_coeffs_slices`): a field coefficient on a
/// binary row widens it, and the widened row's later elimination against a
/// binary pivot merges explicit coefficients through the out-of-place path. The
/// system still solves to the same rank, determinedness, and determined values
/// as a dense `Ple` over the same equations.
#[test]
fn widened_rows_merge_through_the_cold_list_path() {
    let (n, sym) = (16usize, 2usize);
    let x = random_solution::<Gf8B>(n, sym, 0x60C3);
    let alpha = Gf8B::decode(&[0x1B]);
    // A field row whose coefficients force the binary rows it touches to widen:
    // elimination against it leaves packed rows carrying explicit coefficients,
    // and their later binary-pivot merges run cold.
    let field_support: Vec<u32> = (0..8u32).collect();
    let field_coeffs: Vec<E> = (0..8)
        .map(|i| if i % 2 == 0 { alpha } else { E::ONE })
        .collect();
    // Binary rows overlapping the field row's support and reaching past it: the
    // merge both cancels shared columns and widens past them.
    let binary_supports: Vec<Vec<u32>> = vec![
        vec![0, 8],
        vec![1, 9],
        vec![2, 10],
        vec![3, 11],
        vec![4, 12],
        vec![5, 13],
        vec![6, 14],
        vec![7, 15],
        vec![8, 9],
        vec![10, 11],
        vec![12, 13],
        vec![14, 15],
        vec![0, 1],
        vec![2, 3],
        vec![4, 5],
        vec![6, 7],
    ];
    let mut rows: Vec<(Vec<u32>, Vec<E>)> = vec![(field_support, field_coeffs)];
    rows.extend(
        binary_supports
            .iter()
            .map(|support| (support.clone(), vec![E::ONE; support.len()])),
    );
    assert_rows_match_ple(n, sym, &rows, Ingress::Mixed, &x);
}

/// The frozen-word half of the hot merge (`xor_frozen`) only runs once columns
/// have been inactivated into bit words: a weight-two system with a scheduled
/// inactivation merges frozen words wholesale, including a word that fully
/// cancels. The observable claim is the same dense-`Ple` agreement, plus the
/// reported schedule showing the inactivation the frozen path requires.
#[test]
fn frozen_word_merge_matches_ple() {
    let (n, sym) = (24usize, 2usize);
    let x = random_solution::<Gf8B>(n, sym, 0x60D4);
    // A stopping-set cluster over columns 0..6: every row touching the cluster
    // touches at least two of it, so weight-one peeling stalls and the schedule
    // inactivates before it can pivot. Rows pair cluster columns with outside
    // ones, so frozen words accumulate several ordinals and later merges XOR
    // multi-word spans.
    let cluster: Vec<u32> = (0..6u32).collect();
    let mut supports: Vec<Vec<u32>> = Vec::new();
    for i in 0..6u32 {
        for j in (i + 1)..6u32 {
            supports.push(vec![i, j]);
        }
    }
    for (i, &a) in cluster.iter().enumerate() {
        supports.push(vec![a, 6 + i as u32]);
        supports.push(vec![a, 12 + i as u32]);
    }
    for c in 6..n {
        let (mut a, mut b) = (c as u32, ((c + 3) % n) as u32);
        if a > b {
            core::mem::swap(&mut a, &mut b);
        }
        if a != b {
            supports.push(vec![a, b]);
        }
    }
    let rows: Vec<(Vec<u32>, Vec<E>)> = supports
        .iter()
        .map(|s| (s.clone(), vec![E::ONE; s.len()]))
        .collect();
    let (solved, stats) = hybrid_from_rows(n, sym, &rows, Ingress::Binary, &x)
        .solve_reported(true)
        .unwrap();
    assert!(
        stats.inactivations > 0,
        "the frozen path needs an inactivation"
    );
    assert_solution_matches_ple(&system_of(n, sym, &rows, &x), &Ok(solved), Some(&x));
}

fn assert_same_solution<F: FieldBuffer>(
    left: &gfm::hybrid::Solution<F>,
    right: &gfm::hybrid::Solution<F>,
    n: usize,
) {
    assert_eq!(left.rank(), right.rank());
    for column in 0..n {
        assert_eq!(left.is_determined(column), right.is_determined(column));
        assert_eq!(left.value(column), right.value(column));
    }
}

#[test]
fn deferred_is_byte_identical_and_uses_fewer_row_ops() {
    let n = 32;
    let sym = 64;
    let x = random_solution::<Gf8B>(n, sym, 0xD3FE_0001);
    let mut sys = System::<Gf8B>::new(n, sym);
    push_identity_rows(&mut sys, &x);
    // Redundant received equations: eager application updates each duplicate;
    // deferred replay omits them from the independent dense/pivot set.
    for repeat in 0..4 {
        for column in 0..n {
            let other = (column + repeat + 1) % n;
            let mut support = vec![column as u32, other as u32];
            support.sort_unstable();
            sys.push_consistent(support, vec![Elem::<Gf8B>::ONE; 2], &x);
        }
    }

    let (eager_solution, eager) = sys.build_hybrid().solve_reported(false).unwrap();
    let (deferred_solution, deferred) = sys.build_hybrid().solve_reported(true).unwrap();
    assert_same_solution(&eager_solution, &deferred_solution, n);
    assert!(
        deferred.row_ops < eager.row_ops,
        "deferred={} eager={}",
        deferred.row_ops,
        eager.row_ops
    );
}

#[test]
fn field_band_widens_exactly_the_rows_it_touches() {
    let band = 8;
    let n = band * 2;
    let sym = 4;
    let x = random_solution::<Gf8B>(n, sym, 0xBADD_0001);
    let mut sys = System::<Gf8B>::new(n, sym);
    let alpha = <Gf8B as FieldBuffer>::decode(&[2]);

    // All field pivots precede their binary targets. Each pivot touches one
    // distinct binary row, so exactly `band` transitions are necessary.
    for index in 0..band {
        sys.push_consistent(vec![(2 * index) as u32], vec![alpha], &x);
    }
    for index in 0..band {
        sys.push_consistent(
            vec![(2 * index) as u32, (2 * index + 1) as u32],
            vec![Elem::<Gf8B>::ONE; 2],
            &x,
        );
    }

    let (solution, stats) = sys.build_hybrid().solve_reported(true).unwrap();
    assert!(solution.is_full_rank());
    assert_eq!(stats.widenings, band);
}

const RFC_DEGREE_THRESHOLDS: [u32; 31] = [
    0, 5_243, 529_531, 704_294, 791_675, 844_104, 879_057, 904_023, 922_747, 937_311, 948_962,
    958_494, 966_438, 973_160, 978_921, 983_914, 988_283, 992_138, 995_565, 998_631, 1_001_391,
    1_003_887, 1_006_157, 1_008_229, 1_010_129, 1_011_876, 1_013_490, 1_014_983, 1_016_370,
    1_017_662, 1_048_576,
];

fn rfc_degree(value: usize, columns: usize) -> usize {
    let degree = RFC_DEGREE_THRESHOLDS.partition_point(|&threshold| threshold <= value as u32);
    degree.min(columns.saturating_sub(2).max(1))
}

fn rfc_degree_system(columns: usize, seed: u64) -> System<Gf8B> {
    let mut state = seed;
    let mut system = System::<Gf8B>::new(columns, 1);
    push_rfc_lt_rows(&mut system, columns, &mut state);
    system
}

/// Pushes RFC-degree LT rows with a zero right-hand side over `columns`
/// columns, plus a sqrt-scale overhead.
fn push_rfc_lt_rows(sys: &mut System<Gf8B>, columns: usize, state: &mut u64) {
    let overhead = (columns as f64).sqrt().ceil() as usize + 8;
    for _ in 0..(columns + overhead) {
        let degree = rfc_degree(draw(state, 1 << 20), columns);
        let support = support(columns, degree, state);
        sys.rows.push((
            support.clone(),
            vec![Elem::<Gf8B>::ONE; support.len()],
            vec![0],
        ));
    }
}

#[test]
fn rfc_degree_inactivation_scales_with_square_root() {
    let sizes = [10, 25, 50, 100, 250, 500, 1_000];
    let mut worst = 0.0f64;
    for &columns in &sizes {
        let mut maximum = 0;
        for seed in 0..8 {
            let (_, stats) = rfc_degree_system(columns, seed)
                .build_hybrid()
                .solve_reported(true)
                .unwrap();
            maximum = maximum.max(stats.inactivations);
        }
        let ratio = maximum as f64 / (columns as f64).sqrt();
        worst = worst.max(ratio);
        eprintln!("k={columns} max_g={maximum} g/sqrt(k)={ratio:.3}");
    }
    assert!(worst <= 3.0, "g/sqrt(k) grew to {worst:.3}");
}

/// A sorted, distinct random subset of `0..n`.
fn subset(n: usize, size: usize, st: &mut u64) -> Vec<u32> {
    let size = size.min(n);
    let mut pool: Vec<u32> = (0..n as u32).collect();
    for i in 0..size {
        let j = i + draw(st, n - i);
        pool.swap(i, j);
    }
    pool.truncate(size);
    pool.sort_unstable();
    pool
}

#[test]
fn initial_inactive_matches_ple() {
    // Random sparse systems with a random pre-inactivated subset, mixing binary
    // and field-valued rows, rectangular and rank-deficient shapes: the answer
    // must still match a dense Ple.
    for seed in 0..40u64 {
        let mut st = 0x6330_0000 ^ seed;
        let n = 8 + draw(&mut st, 40);
        let m = n / 2 + draw(&mut st, n);
        let sym = 1 + draw(&mut st, 3);
        let x = random_solution::<Gf8B>(n, sym, seed ^ 0x6330);
        let mut sys = System::<Gf8B>::new(n, sym);
        for _ in 0..m {
            let sup = support(n, 1 + draw(&mut st, 5), &mut st);
            if draw(&mut st, 4) == 0 {
                let coeffs: Vec<Elem<Gf8B>> = sup
                    .iter()
                    .map(|_| <Gf8B as FieldBuffer>::decode(&[(1 + draw(&mut st, 255)) as u8]))
                    .collect();
                sys.push_consistent(sup, coeffs, &x);
            } else {
                let coeffs = vec![Elem::<Gf8B>::ONE; sup.len()];
                sys.push_consistent(sup, coeffs, &x);
            }
        }
        let initial = subset(n, draw(&mut st, n + 1), &mut st);
        assert_matches_ple_with(&sys, &initial);
    }
}

#[test]
fn all_initially_inactive_matches_ple() {
    // Every column starts inactive: the sparse phase peels nothing and the
    // whole solve is the dense block.
    for seed in 0..10u64 {
        let mut st = 0x0A11_0000 ^ seed;
        let n = 6 + draw(&mut st, 20);
        let sym = 2;
        let x = random_solution::<Gf8B>(n, sym, seed);
        let mut sys = System::<Gf8B>::new(n, sym);
        push_random_binary_rows(&mut sys, n + 3, |st| 1 + draw(st, 4), &x, &mut st);
        let initial: Vec<u32> = (0..n as u32).collect();
        assert_matches_ple_with(&sys, &initial);
    }
}

#[test]
fn initial_inactive_inconsistent_systems_are_rejected() {
    for seed in 0..20u64 {
        let mut st = 0x1FC0_6330 ^ seed;
        let n = 10 + draw(&mut st, 20);
        let sym = 1;
        let x = random_solution::<Gf8B>(n, sym, seed);
        let mut sys = System::<Gf8B>::new(n, sym);
        // The identity rows force a unique solution; a unit row on column 0
        // with a flipped payload makes the system inconsistent.
        push_identity_rows(&mut sys, &x);
        sys.rows.push((
            vec![0],
            vec![Elem::<Gf8B>::ONE],
            System::<Gf8B>::pack(&[x[0][0].add(Elem::<Gf8B>::ONE)]),
        ));
        let initial = subset(n, draw(&mut st, n), &mut st);
        let mut hybrid = sys.build_hybrid_with(&initial);
        assert!(matches!(hybrid.solve(), Err(InconsistentError { .. })));
    }
}

#[test]
fn all_inactive_inconsistent_system_is_rejected() {
    // Every column starts inactive, so the whole solve is the dense block; a
    // corrupted duplicate row makes it inconsistent.
    let (n, sym) = (6usize, 2usize);
    let x = random_solution::<Gf8B>(n, sym, 0x2E);
    let initial: Vec<u32> = (0..n as u32).collect();
    let mut hybrid = Hybrid::<Gf8B>::with_initial_inactive(n, sym, &initial);
    for c in 0..n {
        hybrid.push_binary_row(&[c as u32], &payload(&[c as u32], &[E::ONE], &x, sym));
    }
    let mut bad = payload(&[0], &[E::ONE], &x, sym);
    bad[0] ^= 0xFF;
    hybrid.push_binary_row(&[0], &bad);
    assert!(matches!(hybrid.solve(), Err(InconsistentError { .. })));
}

#[test]
fn initial_inactive_set_is_counted_once_and_stable_across_solves() {
    let n = 40;
    let sym = 8;
    let mut st = 0x0517_0001u64;
    let x = random_solution::<Gf8B>(n, sym, 0x0517_0002);
    let mut sys = System::<Gf8B>::new(n, sym);
    push_identity_rows(&mut sys, &x);
    push_random_binary_rows(&mut sys, n, |_| 3, &x, &mut st);
    let initial: Vec<u32> = (30..n as u32).collect();
    let mut hybrid = sys.build_hybrid_with(&initial);
    let (first_solution, first) = hybrid.solve_reported(true).unwrap();
    assert_eq!(first.initial_inactivations, initial.len());
    assert!(first.inactivations >= first.initial_inactivations);
    // Re-solving must reproduce the same schedule and answer, with every
    // initial column still inactive exactly once.
    let (second_solution, second) = hybrid.solve_reported(true).unwrap();
    assert_eq!(first, second);
    assert_same_solution(&first_solution, &second_solution, n);
}

/// An RFC-shaped system: RFC-degree LT rows over the leading `W` columns plus a
/// dense field-valued band over the trailing `band` columns (the HDPC shape).
fn rfc_shaped_system(columns: usize, band: usize, seed: u64) -> System<Gf8B> {
    let mut state = seed;
    let lt_columns = columns - band;
    let mut system = System::<Gf8B>::new(columns, 1);
    push_rfc_lt_rows(&mut system, lt_columns, &mut state);
    let alpha = <Gf8B as FieldBuffer>::decode(&[2]);
    for index in 0..band {
        let support: Vec<u32> = ((lt_columns + index)..columns).map(|c| c as u32).collect();
        let mut coefficient = Elem::<Gf8B>::ONE;
        let coeffs: Vec<_> = support
            .iter()
            .map(|_| {
                let c = coefficient;
                coefficient = coefficient.mul(alpha);
                c
            })
            .collect();
        system.rows.push((support, coeffs, vec![0]));
    }
    system
}

#[test]
fn rfc_shaped_pi_initialization_keeps_sqrt_dense_block() {
    // Pre-inactivating the trailing band on an RFC-shaped system keeps the
    // dense block at the sqrt scale the generic schedule achieves, and the
    // answer still matches a dense Ple.
    let sizes = [50usize, 100, 250];
    let mut worst = 0.0f64;
    for &columns in &sizes {
        let band = 8 + columns / 20;
        let initial: Vec<u32> = ((columns - band)..columns).map(|c| c as u32).collect();
        for seed in 0..4u64 {
            let sys = rfc_shaped_system(columns, band, 0x6330_0000 ^ seed);
            assert_matches_ple_with(&sys, &initial);
            let (_, stats) = sys
                .build_hybrid_with(&initial)
                .solve_reported(true)
                .unwrap();
            assert_eq!(stats.initial_inactivations, band);
            let ratio = stats.inactivations as f64 / (columns as f64).sqrt();
            worst = worst.max(ratio);
            eprintln!("columns={columns} band={band} g={}", stats.inactivations);
        }
    }
    assert!(worst <= 4.0, "g/sqrt(n) grew to {worst:.3}");
}

#[test]
fn sparse_deferred_row_matches_ple() {
    // Identity binary rows plus one sparse deferred field row on column 0:
    // most pivots never touch a deferred lane, and the binary pivot on column 0
    // substitutes its own column out of the lane.
    let (n, sym) = (8usize, 2usize);
    let x = random_solution::<Gf8B>(n, sym, 0x3D);
    let alpha = Gf8B::decode(&[0x1B]);
    let mut hybrid = Hybrid::<Gf8B>::new(n, sym);
    for c in 0..n {
        hybrid.push_binary_row(&[c as u32], &payload(&[c as u32], &[E::ONE], &x, sym));
    }
    hybrid.push_deferred_field_row(&[0], &[alpha], &payload(&[0], &[alpha], &x, sym));
    let solved = hybrid.solve().unwrap();
    assert!(solved.is_full_rank());
    assert_reads_planted(&solved, &x, n, sym);
    // The eager push of the same row agrees.
    let mut eager = Hybrid::<Gf8B>::new(n, sym);
    for c in 0..n {
        eager.push_binary_row(&[c as u32], &payload(&[c as u32], &[E::ONE], &x, sym));
    }
    eager.push_field_row(&[0], &[alpha], &payload(&[0], &[alpha], &x, sym));
    let eager_solved = eager.solve().unwrap();
    assert_agree_on_determined(&eager_solved, &solved, n);
}

/// Deferred wide rows over an underdetermined system: release, emit, and the
/// kernel lift agree with the dense oracle.
#[test]
fn deferred_rows_over_deficient_system_match_ple() {
    let (n, sym) = (18usize, 2usize);
    let x = random_solution::<Gf8B>(n, sym, 0xD441);
    let alpha = Gf8B::decode(&[0x1B]);
    let mut rows: Vec<(Vec<u32>, Vec<E>)> =
        (0..10).map(|c| (vec![c as u32], vec![E::ONE])).collect();
    // Wide deferred rows confined to columns 0..12: the system stays deficient
    // and the release path emits over a singular block.
    let mut st = 0xD442u64;
    let mut deferred: Vec<(Vec<u32>, Vec<E>)> = Vec::new();
    for _ in 0..4 {
        let cols = support(12, 8, &mut st);
        let coeffs = vec![alpha; cols.len()];
        deferred.push((cols, coeffs));
    }
    rows.extend(deferred.clone());
    let sys = system_of(n, sym, &rows, &x);
    let (rank, ..) = ple_reference(&sys);
    assert!(rank < n, "test needs a deficient system, got rank {rank}");
    let mut hybrid = Hybrid::<Gf8B>::new(n, sym);
    for (support, coeffs) in &rows[..10] {
        hybrid.push_binary_row(support, &payload(support, coeffs, &x, sym));
    }
    for (support, coeffs) in &deferred {
        hybrid.push_deferred_field_row(support, coeffs, &payload(support, coeffs, &x, sym));
    }
    let solved = hybrid.solve();
    assert_solution_matches_ple(&sys, &solved, Some(&x));
}

/// Builds the solver with the last `band` rows deferred instead of eager.
fn build_hybrid_deferring<F: FieldBuffer>(
    sys: &System<F>,
    band: usize,
    initial_inactive: &[u32],
) -> Hybrid<F> {
    let mut hybrid = Hybrid::<F>::with_initial_inactive(sys.n, sys.sym_len(), initial_inactive);
    let defer_from = sys.rows.len() - band;
    for (index, (support, coeffs, rhs)) in sys.rows.iter().enumerate() {
        if index >= defer_from {
            hybrid.push_deferred_field_row(support, coeffs, rhs);
        } else if coeffs.iter().all(|c| c.is_one()) {
            hybrid.push_binary_row(support, rhs);
        } else {
            hybrid.push_field_row(support, coeffs, rhs);
        }
    }
    hybrid
}

/// A system with a dense GF(2^8) band, the HDPC shape: LT-degree binary rows
/// over the leading columns plus `band` dense field rows over all columns, with
/// the trailing `band` columns pre-inactivated.
fn dense_band_system(
    n: usize,
    band: usize,
    seed: u64,
) -> (System<Gf8B>, Vec<u32>, Vec<Vec<Elem<Gf8B>>>) {
    let mut state = seed | 1;
    let mut x: Vec<Vec<E>> = Vec::with_capacity(n);
    for _ in 0..n {
        x.push(
            (0..2)
                .map(|_| Gf8B::decode(&[draw(&mut state, 256) as u8]))
                .collect(),
        );
    }
    let mut sys = System::<Gf8B>::new(n, 2);
    for _ in 0..(n + 4) {
        let sup = support(n - band, 1 + draw(&mut state, 4), &mut state);
        let coeffs = vec![Elem::<Gf8B>::ONE; sup.len()];
        sys.push_consistent(sup, coeffs, &x);
    }
    for _ in 0..band {
        let sup: Vec<u32> = (0..n as u32).collect();
        let coeffs: Vec<E> = (0..n)
            .map(|_| Gf8B::decode(&[1 + draw(&mut state, 256) as u8 % 255]))
            .collect();
        sys.push_consistent(sup, coeffs, &x);
    }
    let initial: Vec<u32> = ((n - band)..n).map(|c| c as u32).collect();
    (sys, initial, x)
}

#[test]
fn deferred_dense_band_matches_eager_and_ple() {
    // Deferral changes the schedule, never the answer: the deferred solve must
    // match both the eager push and a dense Ple on rank, solution, and
    // determinedness across mixed, deficient, and full-rank systems.
    for seed in 0..30u64 {
        let mut st = 0xD3F3_0000 ^ seed;
        let n = 20 + draw(&mut st, 40);
        let band = 2 + draw(&mut st, 6);
        let (sys, initial, _x) = dense_band_system(n, band, seed);
        assert_matches_ple_with(&sys, &initial);
        let eager = sys.build_hybrid_with(&initial).solve().unwrap();
        let deferred = build_hybrid_deferring(&sys, band, &initial)
            .solve()
            .unwrap();
        assert_agree_on_determined(&eager, &deferred, n);
    }
}

#[test]
fn deferred_dense_band_inconsistent_is_rejected() {
    let (mut sys, initial, x) = dense_band_system(24, 4, 0x1C_0001);
    // Identity rows pin the true solution; a deferred row with a poisoned
    // payload contradicts it, and the post-release verification must catch the
    // inconsistency.
    push_identity_rows(&mut sys, &x);
    let mut poisoned = vec![0u8; sys.sym_len()];
    poisoned[0] ^= 1;
    sys.rows.push((
        (0..sys.n as u32).collect(),
        vec![Elem::<Gf8B>::ONE; sys.n],
        poisoned,
    ));
    let mut hybrid = build_hybrid_deferring(&sys, 1, &initial);
    assert!(matches!(hybrid.solve(), Err(InconsistentError { .. })));
}

#[test]
fn deferred_rows_are_counted_and_releases_are_stable() {
    let (sys, initial, _x) = dense_band_system(40, 5, 0x5D_0001);
    let mut hybrid = build_hybrid_deferring(&sys, 5, &initial);
    let (first_solution, first) = hybrid.solve_reported(true).unwrap();
    assert_eq!(first.deferred_rows, 5);
    let (second_solution, second) = hybrid.solve_reported(true).unwrap();
    assert_eq!(first, second, "deferral release is deterministic");
    assert_same_solution(&first_solution, &second_solution, sys.n);
}

#[test]
fn more_than_lane_width_deferred_rows_still_solve() {
    // The batched release processes deferred rows in lane groups of the
    // accumulator width; a wider dense band must still match the dense Ple,
    // across group boundaries.
    for seed in 0..6u64 {
        let mut st = 0x0FF_0000 ^ seed;
        let band = 65 + draw(&mut st, 8);
        let n = 2 * band + 10 + draw(&mut st, 30);
        let (sys, initial, _x) = dense_band_system(n, band, seed);
        assert_matches_ple_with(&sys, &initial);
        let eager = sys.build_hybrid_with(&initial).solve().unwrap();
        let deferred = build_hybrid_deferring(&sys, band, &initial)
            .solve()
            .unwrap();
        assert_agree_on_determined(&eager, &deferred, n);
    }
}

/// The allocation-free reported solve answers exactly like the allocating one
/// on the same system under the same reduction setting.
#[test]
fn solve_into_reported_matches_solve_reported() {
    let (n, sym) = (16usize, 3usize);
    let x = random_solution::<Gf8B>(n, sym, 0x9A);
    let mut st = 0x9A00u64;
    let mut rows: Vec<(Vec<u32>, Vec<E>)> = Vec::new();
    for _ in 0..(n + 6) {
        let cols = support(n, 1 + draw(&mut st, 4), &mut st);
        let coeffs = vec![E::ONE; cols.len()];
        rows.push((cols, coeffs));
    }

    let (expected_solution, expected_stats) = hybrid_from_rows(n, sym, &rows, Ingress::Binary, &x)
        .solve_reported(true)
        .unwrap();

    let mut in_place = hybrid_from_rows(n, sym, &rows, Ingress::Binary, &x);
    let mut values = Matrix::<Gf8B>::zeros(n, sym).unwrap();
    let mut determined = vec![false; n];
    let stats = in_place
        .solve_into_reported(true, &mut values, &mut determined)
        .unwrap();

    assert_eq!(stats.rank, expected_stats.rank);
    assert_eq!(stats.rank, expected_solution.rank());
    for c in 0..n {
        assert_eq!(
            determined[c],
            expected_solution.is_determined(c),
            "column {c}"
        );
        assert_eq!(values.row(c), expected_solution.value(c), "column {c}");
    }
}

/// A payload-only re-solve must be the solve it replaces: same rank, same
/// determinedness, same bytes — including through a deferred dense band.
#[test]
fn replayed_solve_matches_a_fresh_solve() {
    let (n, band) = (120usize, 12usize);
    let (sys, initial, _x) = dense_band_system(n, band, 0x4E9A_0011);
    let y = random_solution::<Gf8B>(n, sys.sym, 0x4E9A_0022);
    let mut updated = System::<Gf8B>::new(n, sys.sym);
    for (support, coeffs, _) in &sys.rows {
        updated.push_consistent(support.clone(), coeffs.clone(), &y);
    }

    let mut solver = build_hybrid_deferring(&sys, band, &initial);
    let mut values = Matrix::<Gf8B>::zeros(n, sys.sym).unwrap();
    let mut determined = vec![false; n];
    solver.solve_into(&mut values, &mut determined).unwrap();
    for (row, (_, _, rhs)) in updated.rows.iter().enumerate() {
        solver.replace_rhs(row, rhs);
    }
    let replayed = solver.resolve_into(&mut values, &mut determined).unwrap();

    let expected = build_hybrid_deferring(&updated, band, &initial)
        .solve()
        .unwrap();
    assert_eq!(replayed, expected.rank());
    for column in 0..n {
        assert_eq!(determined[column], expected.is_determined(column));
        assert_eq!(values.row(column), expected.value(column));
    }
}

/// The replay path verifies the rows outside the independent set against the
/// new payloads, so it rejects exactly what a fresh solve rejects.
#[test]
fn replayed_solve_reports_the_same_inconsistency() {
    let (n, band) = (60usize, 6usize);
    let (mut sys, initial, _x) = dense_band_system(n, band, 0x4E9A_0033);
    // A duplicate of the first equation: redundant while its payload agrees,
    // contradictory the moment it does not.
    let (support, coeffs, _) = sys.rows[0].clone();
    sys.rows.push((support, coeffs, sys.rows[0].2.clone()));
    let duplicate = sys.rows.len() - 1;

    let mut solver = build_hybrid_deferring(&sys, band, &initial);
    let mut values = Matrix::<Gf8B>::zeros(n, sys.sym).unwrap();
    let mut determined = vec![false; n];
    solver.solve_into(&mut values, &mut determined).unwrap();

    let mut corrupt = sys.rows[duplicate].2.clone();
    corrupt[0] ^= 0xFF;
    solver.replace_rhs(duplicate, &corrupt);
    let replayed = solver.resolve_into(&mut values, &mut determined);

    sys.rows[duplicate].2 = corrupt;
    let fresh = build_hybrid_deferring(&sys, band, &initial).solve();
    match (replayed, fresh) {
        (Err(InconsistentError { row: left, .. }), Err(InconsistentError { row, .. })) => {
            assert_eq!(left, row);
        }
        other => panic!("expected matching inconsistency, got {other:?}"),
    }
}

/// The single-threaded Rayon boundary behind `internals`: with a two-megabyte
/// row the dispatcher would parallelize, but a one-thread pool takes the serial
/// fallback — and the arithmetic is identical.
#[cfg(feature = "parallel")]
#[test]
fn single_thread_pool_takes_the_serial_row_update() {
    use crate::common::noise;
    use gfm::internals::row_ops;
    let len = 2 * 1024 * 1024 + 64;
    let factor = Gf8B::decode(&[0x53]);
    let src = noise(len, 0xBA11);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    pool.install(|| {
        assert_eq!(rayon::current_num_threads(), 1);
        let mut dst = noise(len, 0xBA12);
        let expected_first = Gf8B::decode(&dst[0..1]).add(factor.mul(Gf8B::decode(&src[0..1])));
        row_ops::mul_add::<Gf8B>(&mut dst, factor, &src);
        assert_eq!(Gf8B::decode(&dst[0..1]), expected_first);
        // The whole row matches the scalar reference computed inline.
        let mut reference = noise(len, 0xBA12);
        for i in 0..len {
            let d = Gf8B::decode(&reference[i..=i]);
            let s = Gf8B::decode(&src[i..=i]);
            Gf8B::encode(&mut reference[i..=i], d.add(factor.mul(s)));
        }
        assert_eq!(dst, reference);
    });
}

/// A narrow system with wide binary rows: column listings stay non-singleton,
/// so binary pivots merge through the packed XOR path instead of the singleton
/// peel.
#[test]
fn narrow_binary_system_merges_through_the_packed_xor_path() {
    let (n, sym) = (5usize, 2usize);
    let x = random_solution::<Gf8B>(n, sym, 0xE501);
    let rows: Vec<(Vec<u32>, Vec<E>)> = [
        vec![0, 1],
        vec![0, 1, 2],
        vec![1, 3],
        vec![2, 4],
        vec![3, 4],
        vec![0, 2, 4],
    ]
    .iter()
    .map(|support| (support.clone(), vec![E::ONE; support.len()]))
    .collect();
    assert_rows_match_ple(n, sym, &rows, Ingress::Binary, &x);
}

/// Pushes `rows` (support, coefficients, one-byte payload) eagerly, deferred,
/// or through the `SparseEquationSource` seam.
fn zero_coefficient_hybrid(rows: &[(&[u32], &[u8], u8)], ingress: usize) -> Hybrid<Gf8B> {
    let mut hybrid = Hybrid::<Gf8B>::new(2, 1);
    let mut sys = System::<Gf8B>::new(2, 1);
    for &(support, coeffs, rhs) in rows {
        let coeffs: Vec<E> = coeffs.iter().map(|&c| E::from_raw(c)).collect();
        match ingress {
            0 => hybrid.push_field_row(support, &coeffs, &[rhs]),
            1 => hybrid.push_deferred_field_row(support, &coeffs, &[rhs]),
            _ => sys.rows.push((support.to_vec(), coeffs, vec![rhs])),
        }
    }
    if ingress == 2 {
        hybrid.extend_equations(&sys);
    }
    hybrid
}

#[test]
fn zero_coefficients_never_pivot() {
    for ingress in 0..3 {
        // `0 · x0 = 5` has no solution.
        let mut hybrid = zero_coefficient_hybrid(&[(&[0], &[0], 5)], ingress);
        assert!(matches!(hybrid.solve(), Err(InconsistentError { .. })));

        // `0 · x0 + x1 = 3` determines x1 alone.
        let mut hybrid = zero_coefficient_hybrid(&[(&[0, 1], &[0, 1], 3)], ingress);
        let solution = hybrid.solve().unwrap();
        assert_eq!(solution.rank(), 1);
        assert!(!solution.is_determined(0));
        assert!(solution.is_determined(1));
        assert_eq!(solution.value(1), &[3]);

        // Adding `x0 = 9` completes the system.
        let mut hybrid =
            zero_coefficient_hybrid(&[(&[0, 1], &[0, 1], 3), (&[0], &[1], 9)], ingress);
        let solution = hybrid.solve().unwrap();
        assert_eq!(solution.rank(), 2);
        assert_eq!(solution.value(0), &[9]);
        assert_eq!(solution.value(1), &[3]);
    }
}

#[test]
fn hybrid_preconditions_panic() {
    #[cfg(target_pointer_width = "64")]
    {
        common::assert_panics_with("Hybrid::push_binary_row", || {
            let mut solver = Hybrid::<Gf8B>::new(u32::MAX as usize, 0);
            solver.push_binary_row(&[u32::MAX], &[]);
        });
        common::assert_panics_with("Hybrid::new", || {
            let _ = Hybrid::<Gf8B>::new(u32::MAX as usize + 1, 0);
        });
    }
    common::assert_panics_with("Hybrid::new", || {
        let _ = Hybrid::<Gf8B>::new(2, usize::MAX);
    });
    common::assert_panics_with("Hybrid::with_initial_inactive", || {
        _ = Hybrid::<Gf8B>::with_initial_inactive(4, 1, &[2, 2]);
    });
    common::assert_panics_with("Hybrid::with_initial_inactive", || {
        _ = Hybrid::<Gf8B>::with_initial_inactive(4, 1, &[4]);
    });
    common::assert_panics_with("Hybrid::push_binary_row", || {
        Hybrid::<Gf8B>::new(3, 1).push_binary_row(&[2, 1], &[0]);
    });
    common::assert_panics_with("Hybrid::push_field_row", || {
        Hybrid::<Gf8B>::new(3, 1).push_field_row(&[0, 1], &[E::ONE], &[0]);
    });
    common::assert_panics_with("Hybrid::push_deferred_field_row", || {
        Hybrid::<Gf8B>::new(3, 1).push_deferred_field_row(&[0], &[E::ONE], &[]);
    });
    common::assert_panics_with("Hybrid::replace_rhs", || {
        Hybrid::<Gf8B>::new(3, 1).replace_rhs(0, &[0]);
    });
    common::assert_panics_with("Hybrid::solve_into", || {
        let mut solver = Hybrid::<Gf8B>::new(3, 1);
        for column in 0..3u32 {
            solver.push_binary_row(&[column], &[1]);
        }
        let mut values = Matrix::<Gf8B>::zeros(2, 1).unwrap();
        let _ = solver.solve_into(&mut values, &mut [false; 3]);
    });
    common::assert_panics_with("Hybrid::resolve_into", || {
        let mut solver = Hybrid::<Gf8B>::new(3, 1);
        let mut values = Matrix::<Gf8B>::zeros(3, 1).unwrap();
        let _ = solver.resolve_into(&mut values, &mut [false; 2]);
    });
    common::assert_panics_with("Solution::value", || {
        let mut solver = Hybrid::<Gf8B>::new(2, 1);
        for column in 0..2u32 {
            solver.push_binary_row(&[column], &[1]);
        }
        let _ = solver.solve().unwrap().value(2);
    });
    common::assert_panics_with("Solution::is_determined", || {
        let mut solver = Hybrid::<Gf8B>::new(2, 1);
        for column in 0..2u32 {
            solver.push_binary_row(&[column], &[1]);
        }
        let _ = solver.solve().unwrap().is_determined(2);
    });
}

#[test]
fn extend_equations_reports_its_own_error_and_leaves_the_system_unchanged() {
    let mut solver = Hybrid::<Gf8B>::new(2, 1);
    solver.push_binary_row(&[0], &[7]);
    let mut values = Matrix::<Gf8B>::zeros(2, 1).unwrap();
    let mut determined = [false; 2];
    assert_eq!(solver.solve_into(&mut values, &mut determined).unwrap(), 1);

    let mut source = System::new(2, 1);
    source.rows.push((vec![1], vec![E::ONE], vec![9]));
    source.rows.push((vec![2], vec![E::ONE], vec![3]));
    common::assert_panics_with(
        "Hybrid::extend_equations",
        std::panic::AssertUnwindSafe(|| {
            solver.extend_equations(&source);
        }),
    );

    assert_eq!(
        solver.resolve_into(&mut values, &mut determined).unwrap(),
        1
    );
    assert_eq!(determined, [true, false]);
    assert_eq!(values.row(0), &[7]);
    // Rebuilding rather than replaying must also see only the original row.
    assert_eq!(solver.solve_into(&mut values, &mut determined).unwrap(), 1);
}

#[cfg(target_pointer_width = "32")]
#[test]
fn dense_workspace_capacity_panics_before_writing_outputs() {
    let cols = 50_000;
    let mut solver = Hybrid::<Gf8B>::new(cols, 1);
    let mut values = Matrix::<Gf8B>::from_rows(cols, 1, &vec![7; cols]).unwrap();
    let mut determined = vec![true; cols];
    common::assert_panics_with(
        "Hybrid::resolve_into",
        std::panic::AssertUnwindSafe(|| {
            let _ = solver.resolve_into(&mut values, &mut determined);
        }),
    );
    assert!(determined.iter().all(|&bit| bit));
    assert!((0..cols).all(|row| values.row(row) == [7]));
}

// Presentation-dependent dispatch: the compact dense-block path applies to the
// measured octet presentations only (GF(2^8) over AES `0x11B` and RS `0x11D`);
// other presentations take the general decomposition. All agree with dense
// `Ple`.

fn check_dense_band<F: FieldBuffer>(n: usize, band: usize, seed: u64, label: &str) {
    let mut state = seed | 1;
    let x = random_solution::<F>(n, 2, seed ^ 0xB4);
    let mut sys = System::<F>::new(n, 2);
    for _ in 0..(n + 4) {
        let sup = support(n - band, 1 + draw(&mut state, 4), &mut state);
        let coeffs = vec![Elem::<F>::ONE; sup.len()];
        sys.push_consistent(sup, coeffs, &x);
    }
    for _ in 0..band {
        let sup: Vec<u32> = (0..n as u32).collect();
        let coeffs: Vec<_> = (0..n)
            .map(|_| {
                loop {
                    let candidate = F::decode(
                        &draw(&mut state, u64::MAX as usize).to_le_bytes()
                            [..<F as FieldBuffer>::BYTES],
                    );
                    if !candidate.is_zero() {
                        return candidate;
                    }
                }
            })
            .collect();
        sys.push_consistent(sup, coeffs, &x);
    }
    let initial: Vec<u32> = ((n - band)..n).map(|c| c as u32).collect();
    assert_matches_ple_with(&sys, &initial);
    let eager = sys.build_hybrid_with(&initial).solve().unwrap();
    let deferred = build_hybrid_deferring(&sys, band, &initial)
        .solve()
        .unwrap();
    assert_agree_on_determined(&eager, &deferred, n);
    let _ = label;
}

#[test]
fn dense_band_matches_ple_across_presentations() {
    for seed in 0..12u64 {
        let mut st = 0xB4B4_0000 ^ seed;
        let n = 24 + draw(&mut st, 24);
        let s = 0x0F_5EED ^ seed;
        check_dense_band::<Gf8B>(n, 8, s, "gf8b");
        check_dense_band::<Gf8D>(n, 8, s, "gf8d");
        check_dense_band::<common::Residue8>(n, 8, s, "residue8");
        check_dense_band::<common::NormalGf8>(n, 8, s, "normal8");
        check_dense_band::<common::Gf4Poly13>(n, 8, s, "gf4");
    }
}

#[test]
fn reserve_preallocates_without_changing_answers() {
    let (n, sym) = (32usize, 4usize);
    let x = random_solution::<Gf8B>(n, sym, 0x7E5E);
    let (sys, initial, _) = dense_band_system(n, 6, 0x7E5E_0001);

    let mut reserved = Hybrid::<Gf8B>::with_initial_inactive(n, sys.sym_len(), &initial);
    reserved.reserve(sys.rows.len());
    let defer_from = sys.rows.len() - 6;
    for (i, (support, coeffs, rhs)) in sys.rows.iter().enumerate() {
        if i >= defer_from {
            reserved.push_deferred_field_row(support, coeffs, rhs);
        } else if coeffs.iter().all(|c| c.is_one()) {
            reserved.push_binary_row(support, rhs);
        } else {
            reserved.push_field_row(support, coeffs, rhs);
        }
    }
    let solved = reserved.solve().unwrap();
    assert_solution_matches_ple(&sys, &Ok(solved), None);

    // Reserve on an already-analyzed solver keeps cached analysis intact.
    let mut simple = Hybrid::<Gf8B>::new(n, sym);
    simple.reserve(n);
    for c in 0..n {
        simple.push_binary_row(&[c as u32], &payload(&[c as u32], &[E::ONE], &x, sym));
    }
    let mut values = Matrix::<Gf8B>::zeros(n, sym).unwrap();
    let mut det = vec![false; n];
    simple.solve_into(&mut values, &mut det).unwrap();
    simple.reserve(8);
    assert_eq!(simple.resolve_into(&mut values, &mut det).unwrap(), n);
    for c in 0..n {
        assert_eq!(values.row(c), &payload(&[c as u32], &[E::ONE], &x, sym)[..]);
    }
}

#[test]
fn solution_gather_rows_into_and_add_and_panics() {
    let (n, sym) = (40usize, 5usize);
    let x = random_solution::<Gf8B>(n, sym, 0x5016);
    let mut solver = Hybrid::<Gf8B>::new(n, sym);
    for c in 0..n {
        solver.push_binary_row(&[c as u32], &payload(&[c as u32], &[E::ONE], &x, sym));
    }
    let sol = solver.solve().unwrap();

    let many: Vec<u32> = (0..68).map(|i| ((i * 7 + 1) % n) as u32).collect();
    let cases: [&[u32]; 5] = [&[], &[3], &[0, 5, 5, 19], &many[..33], &many];
    let init = common::noise(sym, 0x5017);

    for cols in cases {
        let mut expected_into = vec![0u8; sym];
        for &c in cols {
            fgf::ops::add_assign::<Gf8B>(&mut expected_into, sol.value(c as usize));
        }
        let mut dst_into = vec![0xA5u8; sym];
        sol.gather_rows_into(cols, &mut dst_into);
        assert_eq!(dst_into, expected_into);

        let mut expected_add = init.clone();
        for &c in cols {
            fgf::ops::add_assign::<Gf8B>(&mut expected_add, sol.value(c as usize));
        }
        let mut dst_add = init.clone();
        sol.gather_rows_add(cols, &mut dst_add);
        assert_eq!(dst_add, expected_add);
    }

    // E3 checks name Solution::gather_rows_* and leave dst untouched.
    let mut sentinel = [0x11, 0x22, 0x33, 0x44, 0x55];
    common::assert_panics_with(
        "Solution::gather_rows_into",
        std::panic::AssertUnwindSafe(|| {
            sol.gather_rows_into(&[0, n as u32], &mut sentinel);
        }),
    );
    assert_eq!(sentinel, [0x11, 0x22, 0x33, 0x44, 0x55]);

    common::assert_panics_with(
        "Solution::gather_rows_add",
        std::panic::AssertUnwindSafe(|| {
            sol.gather_rows_add(&[0, n as u32], &mut sentinel);
        }),
    );
    assert_eq!(sentinel, [0x11, 0x22, 0x33, 0x44, 0x55]);

    let mut short = [0x99u8; 4];
    common::assert_panics_with(
        "Solution::gather_rows_into",
        std::panic::AssertUnwindSafe(|| {
            sol.gather_rows_into(&[], &mut short);
        }),
    );
    assert_eq!(short, [0x99u8; 4]);

    common::assert_panics_with(
        "Solution::gather_rows_add",
        std::panic::AssertUnwindSafe(|| {
            sol.gather_rows_add(&[1], &mut short);
        }),
    );
    assert_eq!(short, [0x99u8; 4]);
}

#[test]
fn hybrid_plan_matches_hybrid_across_symbol_lengths_and_none_rows() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<HybridPlan<Gf8B>>();
    assert_send_sync::<HybridPlanScratch<Gf8B>>();

    // Mixed system: binary peeling, stopping set, field rows, and deferred rows.
    let (n, band) = (36usize, 8usize);
    let (sys, initial, _) = dense_band_system(n, band, 0x91A4_0001);
    let mut hybrid_before = build_hybrid_deferring(&sys, band, &initial);
    // Compile BEFORE any solve runs.
    let plan_before = hybrid_before.compile_plan();
    // Solve with defer == false (invalidates cached analysis), then compile again.
    let _ = hybrid_before.solve_reported(false).unwrap();
    let plan_after_eager = hybrid_before.compile_plan();
    // Solve with defer == true (caches analysis), then compile again.
    let _ = hybrid_before.solve().unwrap();
    let plan_after_cached = hybrid_before.compile_plan();

    assert_eq!(plan_before.cols(), n);
    assert_eq!(plan_before.equations(), sys.rows.len());
    assert_eq!(plan_before.rank(), plan_after_eager.rank());
    assert_eq!(plan_before.rank(), plan_after_cached.rank());
    assert_eq!(plan_before.determined(), plan_after_cached.determined());
    assert_eq!(plan_before.is_full_rank(), plan_before.rank() == n);

    let mut scratch = HybridPlanScratch::<Gf8B>::new();
    for sym_len in [0usize, 1, 7, 32, 97] {
        let x = random_solution::<Gf8B>(n, sym_len, 0x91A4_1000 ^ sym_len as u64);
        let mut flat_rhs = Vec::with_capacity(sys.rows.len() * sym_len);
        let mut expected_hybrid = Hybrid::<Gf8B>::with_initial_inactive(n, sym_len, &initial);
        let defer_from = sys.rows.len() - band;
        for (i, (support, coeffs, _)) in sys.rows.iter().enumerate() {
            let p = payload(support, coeffs, &x, sym_len);
            flat_rhs.extend_from_slice(&p);
            if i >= defer_from {
                expected_hybrid.push_deferred_field_row(support, coeffs, &p);
            } else if coeffs.iter().all(|c| c.is_one()) {
                expected_hybrid.push_binary_row(support, &p);
            } else {
                expected_hybrid.push_field_row(support, coeffs, &p);
            }
        }
        let expected_sol = expected_hybrid.solve().unwrap();

        let mut values = Matrix::<Gf8B>::from_rows(n, sym_len, &vec![0xA5u8; n * sym_len]).unwrap();
        let rank = plan_before
            .solve_into(&flat_rhs, sym_len, &mut values, &mut scratch)
            .unwrap();
        assert_eq!(rank, expected_sol.rank());
        for col in 0..n {
            assert_eq!(
                plan_before.is_determined(col),
                expected_sol.is_determined(col)
            );
            if plan_before.is_determined(col) {
                assert_eq!(
                    values.row(col),
                    expected_sol.value(col),
                    "sym_len={sym_len} col={col}"
                );
            }
        }

        // `solve_rows_into` with `None` agrees with explicit zero payloads in
        // `solve_into`, including reporting identical errors on an inconsistent
        // overdetermined slice and identical values on an independent system.
        let mut zeroed_flat = flat_rhs.clone();
        let zero_slice = vec![0u8; sym_len];
        for r in 0..sys.rows.len() {
            if r % 3 == 0 {
                zeroed_flat[r * sym_len..(r + 1) * sym_len].copy_from_slice(&zero_slice);
            }
        }
        let mut values_flat = Matrix::<Gf8B>::zeros(n, sym_len).unwrap();
        let mut values_rows =
            Matrix::<Gf8B>::from_rows(n, sym_len, &vec![0x5Au8; n * sym_len]).unwrap();
        let r_flat =
            plan_after_cached.solve_into(&zeroed_flat, sym_len, &mut values_flat, &mut scratch);
        let r_rows = plan_after_cached.solve_rows_into(
            |r| {
                if r % 3 == 0 {
                    None
                } else {
                    Some(&flat_rhs[r * sym_len..(r + 1) * sym_len])
                }
            },
            sym_len,
            &mut values_rows,
            &mut scratch,
        );
        assert_eq!(r_flat, r_rows);
        if r_flat.is_ok() {
            assert_eq!(values_flat, values_rows);
        }

        // Consistent full-rank system mixing non-deferred and deferred rows
        // where zero RHS rows come via `None` vs `&[0; sym_len]`.
        let mut h_indep = Hybrid::<Gf8B>::with_initial_inactive(10, sym_len, &[8, 9]);
        let mut indep_rhs = Vec::new();
        for c in 0..8usize {
            let p: Vec<u8> = (0..sym_len)
                .map(|b| {
                    if c % 3 == 0 {
                        0
                    } else {
                        ((c * 7 + b + 1) & 0xFF) as u8
                    }
                })
                .collect();
            h_indep.push_binary_row(&[c as u32], &p);
            indep_rhs.extend_from_slice(&p);
        }
        let d_a = vec![Gf8B::decode(&[0x03]), E::ONE, E::ONE];
        let d_b = vec![Gf8B::decode(&[0x05]), Gf8B::decode(&[0x07])];
        let p_a = vec![0u8; sym_len];
        let p_b: Vec<u8> = (0..sym_len).map(|b| (0x41 ^ b) as u8).collect();
        h_indep.push_deferred_field_row(&[0, 8, 9], &d_a, &p_a);
        indep_rhs.extend_from_slice(&p_a);
        h_indep.push_deferred_field_row(&[8, 9], &d_b, &p_b);
        indep_rhs.extend_from_slice(&p_b);
        let plan_indep = h_indep.compile_plan();
        let mut indep_flat_vals = Matrix::<Gf8B>::zeros(10, sym_len).unwrap();
        let mut indep_row_vals =
            Matrix::<Gf8B>::from_rows(10, sym_len, &vec![0x5Au8; 10 * sym_len]).unwrap();
        let ri_flat = plan_indep
            .solve_into(&indep_rhs, sym_len, &mut indep_flat_vals, &mut scratch)
            .unwrap();
        let ri_rows = plan_indep
            .solve_rows_into(
                |r| {
                    if (r < 8 && r % 3 == 0) || r == 8 {
                        None
                    } else {
                        Some(&indep_rhs[r * sym_len..(r + 1) * sym_len])
                    }
                },
                sym_len,
                &mut indep_row_vals,
                &mut scratch,
            )
            .unwrap();
        assert_eq!(ri_flat, ri_rows);
        assert_eq!(indep_flat_vals, indep_row_vals);
    }
}

#[test]
fn deferred_band_sizes_16_64_and_above_with_eager_deferred_and_plan() {
    for band in [5usize, 16, 17, 40, 64, 65, 80] {
        let n = 2 * band + 14;
        let (sys, initial, _) = dense_band_system(n, band, 0xBAD0_0000 ^ band as u64);
        assert_matches_ple_with(&sys, &initial);

        let (deferred_sol, deferred_stats) = build_hybrid_deferring(&sys, band, &initial)
            .solve_reported(true)
            .unwrap();
        let (eager_sol, eager_stats) = build_hybrid_deferring(&sys, band, &initial)
            .solve_reported(false)
            .unwrap();
        assert_eq!(deferred_stats.deferred_rows, band);
        assert_eq!(eager_stats.deferred_rows, band);
        assert_agree_on_determined(&deferred_sol, &eager_sol, n);

        let mut hybrid = build_hybrid_deferring(&sys, band, &initial);
        let plan = hybrid.compile_plan();
        let mut flat_rhs = Vec::with_capacity(sys.rows.len() * sys.sym);
        for (_, _, rhs) in &sys.rows {
            flat_rhs.extend_from_slice(rhs);
        }
        let mut values = Matrix::<Gf8B>::zeros(n, sys.sym).unwrap();
        let mut scratch = HybridPlanScratch::new();
        let rank = plan
            .solve_into(&flat_rhs, sys.sym, &mut values, &mut scratch)
            .unwrap();
        assert_eq!(rank, deferred_sol.rank());
        for c in 0..n {
            if plan.is_determined(c) {
                assert_eq!(values.row(c), deferred_sol.value(c), "band={band} col={c}");
            }
        }
    }
}

#[test]
fn hybrid_plan_rank_deficient_degenerate_and_inconsistent() {
    // 1. Rank-deficient with deferred and non-deferred rows.
    let (n, sym) = (18usize, 3usize);
    let x = random_solution::<Gf8B>(n, sym, 0x00D4_4199);
    let alpha = Gf8B::decode(&[0x1B]);
    let mut hybrid = Hybrid::<Gf8B>::new(n, sym);
    let mut flat_rhs = Vec::new();
    for c in 0..10u32 {
        let p = payload(&[c], &[E::ONE], &x, sym);
        hybrid.push_binary_row(&[c], &p);
        flat_rhs.extend_from_slice(&p);
    }
    let mut st = 0x00D4_4299_u64;
    for _ in 0..4 {
        let cols = support(12, 6, &mut st);
        let coeffs = vec![alpha; cols.len()];
        let p = payload(&cols, &coeffs, &x, sym);
        hybrid.push_deferred_field_row(&cols, &coeffs, &p);
        flat_rhs.extend_from_slice(&p);
    }
    let plan = hybrid.compile_plan();
    let sol = hybrid.solve().unwrap();
    assert!(!plan.is_full_rank());
    let mut values = Matrix::<Gf8B>::from_rows(n, sym, &vec![0xFFu8; n * sym]).unwrap();
    let mut scratch = HybridPlanScratch::new();
    let rank = plan
        .solve_into(&flat_rhs, sym, &mut values, &mut scratch)
        .unwrap();
    assert_eq!(rank, sol.rank());
    for c in 0..n {
        assert_eq!(plan.is_determined(c), sol.is_determined(c));
        if plan.is_determined(c) {
            assert_eq!(values.row(c), sol.value(c));
        }
    }

    // 2. Degenerate: 0 equations over >0 cols, and >0 equations over 0 cols.
    let mut empty_eq = Hybrid::<Gf8B>::new(5, 2);
    let plan_empty = empty_eq.compile_plan();
    assert_eq!(plan_empty.rank(), 0);
    assert_eq!(plan_empty.determined(), &[false; 5]);
    let mut vals_empty = Matrix::<Gf8B>::from_rows(5, 2, &[0x77u8; 10]).unwrap();
    plan_empty
        .solve_into(&[], 2, &mut vals_empty, &mut scratch)
        .unwrap();
    assert_eq!(vals_empty, Matrix::<Gf8B>::zeros(5, 2).unwrap());

    let mut zero_cols = Hybrid::<Gf8B>::new(0, 1);
    zero_cols.push_binary_row(&[], &[0]);
    zero_cols.push_deferred_field_row(&[], &[], &[0]);
    let plan_zc = zero_cols.compile_plan();
    assert!(plan_zc.is_full_rank());
    let mut vals_zc = Matrix::<Gf8B>::zeros(0, 1).unwrap();
    assert_eq!(
        plan_zc
            .solve_into(&[0, 0], 1, &mut vals_zc, &mut scratch)
            .unwrap(),
        0
    );
    assert_eq!(
        plan_zc
            .solve_into(&[0, 1], 1, &mut vals_zc, &mut scratch)
            .unwrap_err()
            .row,
        1
    );
    assert_eq!(
        plan_zc
            .solve_rows_into(
                |r| if r == 0 { None } else { Some(&[1u8]) },
                1,
                &mut vals_zc,
                &mut scratch
            )
            .unwrap_err()
            .row,
        1
    );

    // 3. Non-deferred + deferred inconsistencies match Hybrid::solve.
    let (n, band) = (32usize, 6usize);
    let (mut sys, initial, _) = dense_band_system(n, band, 0x001F_C044);
    let (dup_sup, dup_coeff, dup_rhs) = sys.rows[0].clone();
    sys.rows.push((dup_sup, dup_coeff, dup_rhs));
    // Defer the last (band + 1) dense rows while keeping the duplicate non-deferred, then corrupt it.
    let mut h_nondef = Hybrid::<Gf8B>::with_initial_inactive(n, sys.sym, &initial);
    for (i, (sup, co, rhs)) in sys.rows.iter().enumerate() {
        if i >= sys.rows.len() - band - 1 && i < sys.rows.len() - 1 {
            h_nondef.push_deferred_field_row(sup, co, rhs);
        } else if co.iter().all(|c| c.is_one()) {
            h_nondef.push_binary_row(sup, rhs);
        } else {
            h_nondef.push_field_row(sup, co, rhs);
        }
    }
    let p_nondef = h_nondef.compile_plan();
    let mut bad_rhs = Vec::new();
    for (_, _, rhs) in &sys.rows {
        bad_rhs.extend_from_slice(rhs);
    }
    let last = sys.rows.len() - 1;
    bad_rhs[last * sys.sym] ^= 0xFF;
    h_nondef.replace_rhs(last, &bad_rhs[last * sys.sym..(last + 1) * sys.sym]);
    let expected_err = h_nondef.solve().unwrap_err();
    let mut vals = Matrix::<Gf8B>::zeros(n, sys.sym).unwrap();
    let got_err = p_nondef
        .solve_into(&bad_rhs, sys.sym, &mut vals, &mut scratch)
        .unwrap_err();
    assert_eq!(got_err, expected_err);

    // Also test `None` vs `Some` on an inconsistent non-deferred equation (row 0 = nonzero).
    let mut h_none_inc = Hybrid::<Gf8B>::new(2, 1);
    h_none_inc.push_binary_row(&[0], &[1]);
    h_none_inc.push_binary_row(&[0], &[1]);
    let p_none_inc = h_none_inc.compile_plan();
    let mut v2 = Matrix::<Gf8B>::zeros(2, 1).unwrap();
    let mut sc2 = HybridPlanScratch::new();
    assert_eq!(
        p_none_inc
            .solve_rows_into(
                |r| if r == 0 { Some(&[1]) } else { None },
                1,
                &mut v2,
                &mut sc2
            )
            .unwrap_err()
            .row,
        1
    );
}

#[test]
fn hybrid_plan_e3_panics_before_writing_values() {
    let mut solver = Hybrid::<Gf16>::new(3, 2);
    solver.push_binary_row(&[0], &[1, 0]);
    solver.push_binary_row(&[1], &[2, 0]);
    let plan = solver.compile_plan();
    let mut scratch = HybridPlanScratch::<Gf16>::new();

    common::assert_panics_with("HybridPlan::is_determined", || {
        let _ = plan.is_determined(3);
    });

    let sentinel = [0xA5u8; 6];
    let mut values = Matrix::<Gf16>::from_rows(3, 1, &sentinel).unwrap();

    // Unaligned sym_len.
    common::assert_panics_with(
        "HybridPlan::solve_into",
        std::panic::AssertUnwindSafe(|| {
            let _ = plan.solve_into(&[0; 6], 3, &mut values, &mut scratch);
        }),
    );
    assert_eq!(values, Matrix::<Gf16>::from_rows(3, 1, &sentinel).unwrap());

    // Wrong rhs slice length.
    common::assert_panics_with(
        "HybridPlan::solve_into",
        std::panic::AssertUnwindSafe(|| {
            let _ = plan.solve_into(&[0; 2], 2, &mut values, &mut scratch);
        }),
    );
    assert_eq!(values, Matrix::<Gf16>::from_rows(3, 1, &sentinel).unwrap());

    // Wrong values shape.
    let mut wrong_rows = Matrix::<Gf16>::from_rows(2, 1, &[0x5Au8; 4]).unwrap();
    common::assert_panics_with(
        "HybridPlan::solve_into",
        std::panic::AssertUnwindSafe(|| {
            let _ = plan.solve_into(&[0; 4], 2, &mut wrong_rows, &mut scratch);
        }),
    );
    assert_eq!(
        wrong_rows,
        Matrix::<Gf16>::from_rows(2, 1, &[0x5Au8; 4]).unwrap()
    );

    let mut wrong_cols = Matrix::<Gf16>::from_rows(3, 2, &[0x3Cu8; 12]).unwrap();
    common::assert_panics_with(
        "HybridPlan::solve_rows_into",
        std::panic::AssertUnwindSafe(|| {
            let _ = plan.solve_rows_into(|_| None, 2, &mut wrong_cols, &mut scratch);
        }),
    );
    assert_eq!(
        wrong_cols,
        Matrix::<Gf16>::from_rows(3, 2, &[0x3Cu8; 12]).unwrap()
    );

    // Wrong slice length on the last row must panic before writing values.
    common::assert_panics_with(
        "HybridPlan::solve_rows_into",
        std::panic::AssertUnwindSafe(|| {
            let _ = plan.solve_rows_into(
                |r| if r == 0 { Some(&[1, 0]) } else { Some(&[1]) },
                2,
                &mut values,
                &mut scratch,
            );
        }),
    );
    assert_eq!(values, Matrix::<Gf16>::from_rows(3, 1, &sentinel).unwrap());
}

#[test]
fn incremental_resolve_extends_rank_across_single_and_batch_pushes() {
    let (n, band, sym) = (64usize, 8usize, 16usize);
    let initial: Vec<u32> = ((n - band) as u32..n as u32).collect();
    let x = random_solution::<Gf8B>(n, sym, 0x1C01_0001);
    let mut state = 0x1C01_0002u64;

    // Build an initially underdetermined system (skipping 4 rows of the band
    // and several LT rows) so initial rank < n while keeping a nontrivial
    // sparse pivot set and dense residual.
    let mut sys = System::<Gf8B>::new(n, sym);
    for r in 0..(n - band - 4) {
        let mut sup = vec![r as u32];
        if r + 1 < n - band {
            sup.push((r + 1) as u32);
        }
        sup.push((n - band + (r % band)) as u32);
        sup.sort_unstable();
        sup.dedup();
        let coeffs = vec![E::ONE; sup.len()];
        sys.push_consistent(sup, coeffs, &x);
    }
    let alpha = Gf8B::decode(&[2]);
    let deferred_start = sys.rows.len();
    for b in 0..(band / 2) {
        let sup: Vec<u32> = (0..n as u32).collect();
        let mut c = E::ONE;
        let coeffs: Vec<_> = sup
            .iter()
            .map(|_| {
                let v = c;
                c = c.mul(alpha.add(Gf8B::decode(&[(b + 1) as u8])));
                v
            })
            .collect();
        sys.push_consistent(sup, coeffs, &x);
    }

    let mut solver = Hybrid::<Gf8B>::with_initial_inactive(n, sym, &initial);
    for (idx, (sup, coeffs, rhs)) in sys.rows.iter().enumerate() {
        if idx >= deferred_start {
            solver.push_deferred_field_row(sup, coeffs, rhs);
        } else {
            solver.push_binary_row(sup, rhs);
        }
    }

    let mut values = Matrix::<Gf8B>::zeros(n, sym).unwrap();
    let mut det = vec![false; n];
    let r0 = solver.resolve_into(&mut values, &mut det).unwrap();
    assert!(r0 < n, "initial system should be rank-deficient");

    let check_matches_fresh = |solver_rank: usize,
                               solver_det: &[bool],
                               solver_vals: &Matrix<Gf8B>,
                               reference_sys: &System<Gf8B>| {
        let expected = reference_sys.build_hybrid_with(&initial).solve().unwrap();
        assert_eq!(solver_rank, expected.rank());
        for c in 0..n {
            assert_eq!(solver_det[c], expected.is_determined(c), "col {c}");
            if expected.is_determined(c) {
                assert_eq!(solver_vals.row(c), expected.value(c), "col {c}");
            }
        }
    };
    check_matches_fresh(r0, &det, &values, &sys);

    // Stage 1: push single binary rows one at a time (`delta == 1`, 1-lane release).
    for extra in 0..4 {
        let sup = support(n, 3 + (extra % 4), &mut state);
        let coeffs = vec![E::ONE; sup.len()];
        let rhs = payload(&sup, &coeffs, &x, sym);
        solver.push_binary_row(&sup, &rhs);
        sys.rows.push((sup, coeffs, rhs));
        let rank = solver.resolve_into(&mut values, &mut det).unwrap();
        check_matches_fresh(rank, &det, &values, &sys);
    }

    // Stage 2: push a mixed 4-row batch (binary + field + deferred + empty 0=0)
    // exercising the 16-lane release path.
    {
        let s1 = support(n, 5, &mut state);
        let c1 = vec![E::ONE; s1.len()];
        let r1 = payload(&s1, &c1, &x, sym);
        solver.push_binary_row(&s1, &r1);
        sys.rows.push((s1, c1, r1));

        let s2 = support(n, 6, &mut state);
        let c2: Vec<_> = (0..s2.len())
            .map(|i| Gf8B::decode(&[(i * 7 + 3) as u8]))
            .collect();
        let r2 = payload(&s2, &c2, &x, sym);
        solver.push_field_row(&s2, &c2, &r2);
        sys.rows.push((s2, c2, r2));

        let s3 = support(n, 8, &mut state);
        let c3: Vec<_> = (0..s3.len())
            .map(|i| Gf8B::decode(&[(i * 11 + 5) as u8]))
            .collect();
        let r3 = payload(&s3, &c3, &x, sym);
        solver.push_deferred_field_row(&s3, &c3, &r3);
        sys.rows.push((s3, c3, r3));

        // Consistent empty row `0 = 0`.
        let z = vec![0u8; sym];
        solver.push_binary_row(&[], &z);
        sys.rows.push((Vec::new(), Vec::new(), z));

        let rank = solver.resolve_into(&mut values, &mut det).unwrap();
        check_matches_fresh(rank, &det, &values, &sys);
    }

    // Stage 3: push a 20-row batch (including basis-completing unit rows)
    // exercising the 64-lane release path and reaching full rank.
    for j in 0..20usize {
        let sup = if j < band {
            vec![(n - band + j) as u32]
        } else {
            support(n, 4, &mut state)
        };
        let coeffs = vec![E::ONE; sup.len()];
        let rhs = payload(&sup, &coeffs, &x, sym);
        solver.push_binary_row(&sup, &rhs);
        sys.rows.push((sup, coeffs, rhs));
    }
    let full_rank = solver.resolve_into(&mut values, &mut det).unwrap();
    assert_eq!(full_rank, n);
    check_matches_fresh(full_rank, &det, &values, &sys);

    // Compiling a plan from the incrementally extended analysis must solve
    // arbitrary new payloads identically to a fresh solve.
    let plan = solver.compile_plan();
    let y = random_solution::<Gf8B>(n, sym, 0x1C01_9999);
    let mut flat_y = Vec::with_capacity(sys.rows.len() * sym);
    for (sup, coeffs, _) in &sys.rows {
        flat_y.extend_from_slice(&payload(sup, coeffs, &y, sym));
    }
    let mut plan_vals = Matrix::<Gf8B>::zeros(n, sym).unwrap();
    let mut scratch = HybridPlanScratch::<Gf8B>::new();
    assert_eq!(
        plan.solve_into(&flat_y, sym, &mut plan_vals, &mut scratch)
            .unwrap(),
        n
    );
    for c in 0..n {
        assert_eq!(plan_vals.row(c), System::<Gf8B>::pack(&y[c]).as_slice());
    }

    // A full `solve_into` after incremental extension must reset cleanly and match.
    let fresh_after = solver.solve_into(&mut values, &mut det).unwrap();
    assert_eq!(fresh_after, n);
    check_matches_fresh(fresh_after, &det, &values, &sys);

    // Pushing an inconsistent row incrementally must report `InconsistentError`.
    let mut bad = payload(&[0, 1], &[E::ONE, E::ONE], &x, sym);
    bad[0] ^= 0x55;
    solver.push_binary_row(&[0, 1], &bad);
    assert!(matches!(
        solver.resolve_into(&mut values, &mut det),
        Err(InconsistentError { .. })
    ));
}

#[test]
fn incremental_resolve_prime_field_and_fallback_thresholds() {
    use fgf::prime::Mersenne31;

    // Prime field (characteristic > 2): single-row incremental completion and inconsistency.
    let n = 16usize;
    let sym = 2usize;
    let sym_len = sym * Mersenne31::BYTES;
    let x = random_solution::<Mersenne31>(n, sym, 0x3100_0001);
    let mut sys = System::<Mersenne31>::new(n, sym);
    let mut solver = Hybrid::<Mersenne31>::with_initial_inactive(n, sym_len, &[14, 15]);
    for c in 0..14u32 {
        let sup = vec![c, 14];
        let coeffs = vec![Elem::<Mersenne31>::ONE, Elem::<Mersenne31>::from_raw(3)];
        sys.push_consistent(sup.clone(), coeffs.clone(), &x);
        let rhs = &sys.rows.last().unwrap().2;
        solver.push_field_row(&sup, &coeffs, rhs);
    }
    let s14 = vec![14u32];
    let c14 = vec![Elem::<Mersenne31>::from_raw(5)];
    sys.push_consistent(s14.clone(), c14.clone(), &x);
    solver.push_field_row(&s14, &c14, &sys.rows.last().unwrap().2);

    let mut values = Matrix::<Mersenne31>::zeros(n, sym).unwrap();
    let mut det = vec![false; n];
    assert_eq!(solver.resolve_into(&mut values, &mut det).unwrap(), 15);
    assert!(!det[15]);

    // Push the missing 16th equation via binary (all-ones) push on a prime field.
    let s15 = vec![0u32, 15];
    let c15 = vec![Elem::<Mersenne31>::ONE, Elem::<Mersenne31>::ONE];
    sys.push_consistent(s15.clone(), c15, &x);
    solver.push_binary_row(&s15, &sys.rows.last().unwrap().2);
    assert_eq!(solver.resolve_into(&mut values, &mut det).unwrap(), n);
    let expected = sys.build_hybrid().solve().unwrap();
    for c in 0..n {
        assert!(det[c]);
        assert_eq!(values.row(c), expected.value(c));
    }

    // Fallback when initial solve had 0 pivots (`pivots.is_empty()`), plus >64 delta fallback.
    let mut zero_start = Hybrid::<Gf8B>::new(4, 1);
    let mut zvals = Matrix::<Gf8B>::zeros(4, 1).unwrap();
    let mut zdet = [false; 4];
    assert_eq!(zero_start.resolve_into(&mut zvals, &mut zdet).unwrap(), 0);
    for c in 0..4u32 {
        zero_start.push_binary_row(&[c], &[(c + 1) as u8]);
    }
    assert_eq!(zero_start.resolve_into(&mut zvals, &mut zdet).unwrap(), 4);
    for c in 0..4 {
        assert_eq!(zvals.row(c), &[(c + 1) as u8]);
    }

    // Large batch (> 64 rows) after a cached solve takes the full re-analysis fallback.
    let mut batch = Hybrid::<Gf8B>::new(4, 1);
    batch.push_binary_row(&[0], &[0x11]);
    assert_eq!(batch.resolve_into(&mut zvals, &mut zdet).unwrap(), 1);
    for _ in 0..66 {
        batch.push_binary_row(&[0], &[0x11]);
    }
    for c in 1..4u32 {
        batch.push_binary_row(&[c], &[(0x20 + c) as u8]);
    }
    assert_eq!(batch.resolve_into(&mut zvals, &mut zdet).unwrap(), 4);
    assert_eq!(zvals.row(0), &[0x11]);
    assert_eq!(zvals.row(3), &[0x23]);
}

#[test]
fn incremental_resolve_in_place_lu_update_covers_column_swap_and_dependent_rows() {
    // Square system where the dense inactive block (cols 4..8) has 4 rows of
    // rank 2 (leaving 2 spare slots in `rank_ple` for in-place `try_extend_row`).
    let n = 8usize;
    let sym = 4usize;
    let initial = [4u32, 5, 6, 7];
    let x = random_solution::<Gf8B>(n, sym, 0xFACE_0001);
    let mut sys = System::<Gf8B>::new(n, sym);
    let mut solver = Hybrid::<Gf8B>::with_initial_inactive(n, sym, &initial);

    // 4 sparse pivots on cols 0..4 coupled into inactive cols 4..8.
    for c in 0..4u32 {
        let sup = vec![c, 4 + (c % 4)];
        let coeffs = vec![E::ONE; 2];
        sys.push_consistent(sup.clone(), coeffs, &x);
        solver.push_binary_row(&sup, &sys.rows.last().unwrap().2);
    }
    // 4 dense rows on cols 4..8 with rank 2 (col 4 and col 6 pivoted via column swap,
    // plus 2 dependent duplicates so `rank_ple.rows() == 4 > rank == 2`).
    let dense_rows: [(Vec<u32>, Vec<u8>); 4] = [
        (vec![5, 7], vec![2, 3]), // pivots on col 5 (triggers q swap 0 <-> 1)
        (vec![4, 5, 6], vec![1, 4, 5]),
        (vec![5, 7], vec![2, 3]),             // duplicate -> dependent
        (vec![4, 5, 6, 7], vec![1, 6, 5, 3]), // sum of rows 0 and 1 -> dependent
    ];
    for (sup, raw) in &dense_rows {
        let coeffs: Vec<_> = raw.iter().map(|&b| Gf8B::decode(&[b])).collect();
        sys.push_consistent(sup.clone(), coeffs.clone(), &x);
        solver.push_field_row(sup, &coeffs, &sys.rows.last().unwrap().2);
    }

    let mut values = Matrix::<Gf8B>::zeros(n, sym).unwrap();
    let mut det = vec![false; n];
    assert_eq!(solver.resolve_into(&mut values, &mut det).unwrap(), 6);

    // 1. Push a dependent row -> `try_extend_row` returns `false`, rank stays 6.
    {
        let dep_sup = vec![5, 7];
        let dep_coeffs = vec![Gf8B::decode(&[4]), Gf8B::decode(&[6])]; // 2 * dense[0]
        sys.push_consistent(dep_sup.clone(), dep_coeffs.clone(), &x);
        solver.push_field_row(&dep_sup, &dep_coeffs, &sys.rows.last().unwrap().2);
        assert_eq!(solver.resolve_into(&mut values, &mut det).unwrap(), 6);
    }

    // 2. Push a row pivoting on the last column `c == 3 != r == 2` (column swap in `try_extend_row`).
    {
        let sup = vec![0, 7];
        let coeffs = vec![E::ONE, Gf8B::decode(&[7])];
        sys.push_consistent(sup.clone(), coeffs.clone(), &x);
        solver.push_field_row(&sup, &coeffs, &sys.rows.last().unwrap().2);
        let rank = solver.resolve_into(&mut values, &mut det).unwrap();
        assert_eq!(rank, 7);
        let expected = sys.build_hybrid_with(&initial).solve().unwrap();
        assert_eq!(expected.rank(), 7);
        for c in 0..n {
            assert_eq!(det[c], expected.is_determined(c));
            if expected.is_determined(c) {
                assert_eq!(values.row(c), expected.value(c));
            }
        }
    }

    // 3. Push the final independent row completing full rank 8 (`free == 0`).
    {
        let sup = vec![1, 6];
        let coeffs = vec![E::ONE, Gf8B::decode(&[9])];
        sys.push_consistent(sup.clone(), coeffs.clone(), &x);
        solver.push_field_row(&sup, &coeffs, &sys.rows.last().unwrap().2);
        let rank = solver.resolve_into(&mut values, &mut det).unwrap();
        assert_eq!(rank, n);
        for c in 0..n {
            assert!(det[c]);
            assert_eq!(values.row(c), System::<Gf8B>::pack(&x[c]).as_slice());
        }
    }

    // 4. Push a consistent redundant row onto the already full-rank system
    // (`dense_rank == g` early break in `extend_analysis`).
    {
        let sup = vec![0, 2, 5, 7];
        let coeffs = vec![E::ONE; 4];
        sys.push_consistent(sup.clone(), coeffs, &x);
        solver.push_binary_row(&sup, &sys.rows.last().unwrap().2);
        assert_eq!(solver.resolve_into(&mut values, &mut det).unwrap(), n);
        for c in 0..n {
            assert_eq!(values.row(c), System::<Gf8B>::pack(&x[c]).as_slice());
        }
    }

    // 5. Compile a plan directly from the in-place extended analysis and verify it.
    let plan = solver.compile_plan();
    let y = random_solution::<Gf8B>(n, sym, 0xFACE_0002);
    let mut flat_y = Vec::with_capacity(sys.rows.len() * sym);
    for (sup, coeffs, _) in &sys.rows {
        flat_y.extend_from_slice(&payload(sup, coeffs, &y, sym));
    }
    let mut pvals = Matrix::<Gf8B>::zeros(n, sym).unwrap();
    let mut scratch = HybridPlanScratch::<Gf8B>::new();
    assert_eq!(
        plan.solve_into(&flat_y, sym, &mut pvals, &mut scratch)
            .unwrap(),
        n
    );
    for c in 0..n {
        assert_eq!(pvals.row(c), System::<Gf8B>::pack(&y[c]).as_slice());
    }
}

#[test]
fn wide_inactive_spill_retention_and_deferred_release() {
    // 150 initially inactive columns force `SmallWords` past 2 words (128 bits),
    // and rows with > 8 active entries force `SmallCols` to spill and retain capacity.
    // 70 deferred rows exercise both 64-lane and 16-lane deferred release
    // with binary and field pivot rows and `HybridPlan` replay.
    let active_cols = 32usize;
    let inactive_cols = 150usize;
    let n = active_cols + inactive_cols;
    let sym = 4usize;
    let initial: Vec<u32> = (active_cols as u32..n as u32).collect();
    let x = random_solution::<Gf8B>(n, sym, 0x5911_0001);
    let mut sys = System::<Gf8B>::new(n, sym);
    let mut solver = Hybrid::<Gf8B>::with_initial_inactive(n, sym, &initial);

    // Binary pivots covering active cols 0..16, touching > 128 inactive ordinals.
    for c in 0..16u32 {
        let mut sup = vec![c];
        sup.push((active_cols + (c as usize) * 3) as u32);
        sup.push((active_cols + 130 + (c as usize)) as u32);
        let coeffs = vec![E::ONE; sup.len()];
        sys.push_consistent(sup.clone(), coeffs, &x);
        solver.push_binary_row(&sup, &sys.rows.last().unwrap().2);
    }
    // Field pivots covering active cols 16..32, touching inactive cols > 128.
    for c in 16..active_cols {
        let sup = vec![
            c as u32,
            (active_cols + c) as u32,
            (active_cols + 128 + (c - 16)) as u32,
        ];
        let coeffs = vec![
            Gf8B::decode(&[2]),
            Gf8B::decode(&[3]),
            Gf8B::decode(&[(c as u8) + 1]),
        ];
        sys.push_consistent(sup.clone(), coeffs.clone(), &x);
        solver.push_field_row(&sup, &coeffs, &sys.rows.last().unwrap().2);
    }
    // Wide binary rows spanning > 8 active columns plus inactive columns > 128.
    for r in 0..10usize {
        let mut sup: Vec<u32> = (r..r + 12).map(|c| c as u32).collect();
        sup.push((active_cols + r * 5) as u32);
        sup.push((active_cols + 132 + r) as u32);
        let coeffs = vec![E::ONE; sup.len()];
        sys.push_consistent(sup.clone(), coeffs, &x);
        solver.push_binary_row(&sup, &sys.rows.last().unwrap().2);
    }
    // 70 deferred rows pinning the first 70 inactive columns (chunk of 64 + chunk of 6)
    // while coupling through active binary and field pivots.
    for d in 0..70usize {
        let mut sup = vec![
            (d % 16) as u32,
            (16 + (d % 16)) as u32,
            (active_cols + d) as u32,
        ];
        sup.sort_unstable();
        let coeffs = vec![
            Gf8B::decode(&[((d * 5) % 253 + 1) as u8]),
            Gf8B::decode(&[((d * 7) % 253 + 2) as u8]),
            Gf8B::decode(&[((d * 3) % 253 + 3) as u8]),
        ];
        sys.push_consistent(sup.clone(), coeffs.clone(), &x);
        solver.push_deferred_field_row(&sup, &coeffs, &sys.rows.last().unwrap().2);
    }
    // Pin remaining inactive columns 70..150 directly with binary rows so the
    // system is full rank and exercises `back_substitute_binary_row` and
    // `SmallWords` spill/reset cleanly.
    for d in 70..inactive_cols {
        let sup = vec![(active_cols + d) as u32];
        let coeffs = vec![E::ONE];
        sys.push_consistent(sup.clone(), coeffs, &x);
        solver.push_binary_row(&sup, &sys.rows.last().unwrap().2);
    }

    let mut values = Matrix::<Gf8B>::zeros(n, sym).unwrap();
    let mut det = vec![false; n];
    // Run twice to exercise spill-capacity retention and reset across solves.
    for _ in 0..2 {
        let rank = solver.solve_into(&mut values, &mut det).unwrap();
        assert_eq!(rank, n);
        for c in 0..n {
            assert!(det[c]);
            assert_eq!(values.row(c), System::<Gf8B>::pack(&x[c]).as_slice());
        }
    }

    let plan = solver.compile_plan();
    let y = random_solution::<Gf8B>(n, sym, 0x5911_0002);
    let mut flat_y = Vec::with_capacity(sys.rows.len() * sym);
    for (sup, coeffs, _) in &sys.rows {
        flat_y.extend_from_slice(&payload(sup, coeffs, &y, sym));
    }
    let mut pvals = Matrix::<Gf8B>::zeros(n, sym).unwrap();
    let mut scratch = HybridPlanScratch::<Gf8B>::new();
    let rank = plan
        .solve_into(&flat_y, sym, &mut pvals, &mut scratch)
        .unwrap();
    assert_eq!(rank, n);
    for c in 0..n {
        assert_eq!(pvals.row(c), System::<Gf8B>::pack(&y[c]).as_slice());
    }
}

#[test]
fn deferred_release_prime_field_matches_ple() {
    use fgf::prime::Mersenne31;

    // 20 deferred rows (64-lane chunk) + 4 deferred rows (16-lane chunk) with
    // both binary-pushed (all-ones) and field pivots over Mersenne31.
    let active = 6usize;
    let inactive = 24usize;
    let n = active + inactive;
    let sym = 2usize;
    let sym_len = sym * Mersenne31::BYTES;
    let initial: Vec<u32> = (active as u32..n as u32).collect();
    let x = random_solution::<Mersenne31>(n, sym, 0x9F11_0001);
    let mut sys = System::<Mersenne31>::new(n, sym);
    let mut solver = Hybrid::<Mersenne31>::with_initial_inactive(n, sym_len, &initial);

    for c in 0..active as u32 {
        let sup = vec![c, active as u32 + c];
        let coeffs = vec![Elem::<Mersenne31>::ONE, Elem::<Mersenne31>::from_raw(c + 2)];
        sys.push_consistent(sup.clone(), coeffs.clone(), &x);
        solver.push_field_row(&sup, &coeffs, &sys.rows.last().unwrap().2);
    }
    for d in 0..inactive {
        let mut sup = vec![
            (d % active) as u32,
            ((d + 1) % active) as u32,
            (active + d) as u32,
        ];
        sup.sort_unstable();
        let coeffs = vec![
            Elem::<Mersenne31>::from_raw((d as u32 % 17) + 1),
            Elem::<Mersenne31>::from_raw((d as u32 % 13) + 2),
            Elem::<Mersenne31>::from_raw((d as u32 % 11) + 3),
        ];
        sys.push_consistent(sup.clone(), coeffs.clone(), &x);
        solver.push_deferred_field_row(&sup, &coeffs, &sys.rows.last().unwrap().2);
    }

    let mut values = Matrix::<Mersenne31>::zeros(n, sym).unwrap();
    let mut det = vec![false; n];
    let rank = solver.solve_into(&mut values, &mut det).unwrap();
    assert_eq!(rank, n);
    for c in 0..n {
        assert!(det[c]);
        assert_eq!(values.row(c), System::<Mersenne31>::pack(&x[c]).as_slice());
    }
}
