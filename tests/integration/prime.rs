//! The public generic operations over the prime fields, against independent
//! oracles. Every elimination-sensitive path — the dense PLE decomposition and
//! its derived queries, triangular solves, matrix multiply, the compact
//! solver, the hybrid inactivation solver, and the streaming echelon — runs
//! over `Mersenne31`, `Goldilocks`, and `QuadMersenne31`, where addition and
//! subtraction differ and elimination signs are observable. The binary-field
//! suites cover the characteristic-two behavior of the same paths.

use crate::{common, oracles};

use common::draw;
use fgf::extension::QuadMersenne31;
use fgf::prime::{Goldilocks, Mersenne31, PrimeIdentity};
use fgf::{Elem, Field, FieldBuffer, FieldElem};
use gfm::InconsistentError;
use gfm::dense::{
    ALIGN, Matrix, Ple, SmallMatrix, SolveScratch, mul_add, mul_into, solve_lower_unit_assign,
    solve_upper_assign,
};
use gfm::hybrid::{Hybrid, HybridPlanScratch};
use gfm::incremental::{Echelon, EchelonMode, Innovation};
use oracles::{
    Naive, matrix_of, naive_det, naive_identity, naive_mul, naive_of, oracle_ple, oracle_rref,
    pack, reassemble,
};

/// A prime field with a deterministic canonical element stream, so oracle
/// comparisons see one spelling per value; aliases have their own suite in
/// `tests/noncanonical.rs`.
trait PrimeField: FieldBuffer {
    /// One canonical element, zero included, drawn from `state`.
    fn elem(state: &mut u64) -> Elem<Self>;
}

impl PrimeField for Mersenne31 {
    fn elem(state: &mut u64) -> Elem<Self> {
        let p = <<Mersenne31 as Field>::Characteristic as PrimeIdentity>::CHARACTERISTIC as usize;
        Elem::<Self>::from_raw(draw(state, p) as u32)
    }
}

impl PrimeField for Goldilocks {
    fn elem(state: &mut u64) -> Elem<Self> {
        // Two draws under 2^30 combine into a lane below the modulus.
        let lo = draw(state, 1 << 30) as u64;
        let hi = draw(state, 1 << 30) as u64;
        Elem::<Self>::from_raw((hi << 30) | lo)
    }
}

impl PrimeField for QuadMersenne31 {
    fn elem(state: &mut u64) -> Elem<Self> {
        let re = Elem::<Mersenne31>::from_raw(draw(state, u32::MAX as usize) as u32).to_raw();
        let im = Elem::<Mersenne31>::from_raw(draw(state, u32::MAX as usize) as u32).to_raw();
        Elem::<Self>::from_raw([re, im])
    }
}

/// A canonical noise matrix over `F`.
fn naive_field<F: PrimeField>(rows: usize, cols: usize, seed: u64) -> Naive<F> {
    let mut state = seed | 1;
    (0..rows)
        .map(|_| (0..cols).map(|_| F::elem(&mut state)).collect())
        .collect()
}

/// Unit-triangular matrix (`lower` = unit lower, `!lower` = unit upper).
fn unit_tri<F: PrimeField>(rows: usize, cols: usize, lower: bool, state: &mut u64) -> Naive<F> {
    (0..rows)
        .map(|i| {
            (0..cols)
                .map(|j| {
                    if j == i {
                        Elem::<F>::ONE
                    } else if (lower && j < i) || (!lower && j > i) {
                        F::elem(state)
                    } else {
                        Elem::<F>::ZERO
                    }
                })
                .collect()
        })
        .collect()
}

/// A nonsingular `n × n` matrix: the product of two unit triangles.
fn naive_invertible<F: PrimeField>(n: usize, seed: u64) -> Naive<F> {
    naive_rank_of::<F>(n, n, n, seed)
}

/// An exact-rank `rows × cols` matrix: `L·U` with unit-triangular factors.
fn naive_rank_of<F: PrimeField>(rows: usize, cols: usize, rank: usize, seed: u64) -> Naive<F> {
    assert!(rank <= rows.min(cols));
    if rank == 0 {
        return (0..rows).map(|_| vec![Elem::<F>::ZERO; cols]).collect();
    }
    let mut state = seed | 1;
    let l = unit_tri::<F>(rows, rank, true, &mut state);
    let u = unit_tri::<F>(rank, cols, false, &mut state);
    naive_mul::<F>(&l, &u)
}

/// Gauss–Jordan solve of a nonsingular square system, one pivot at a time.
// The augmented row spans coefficients plus right-hand sides; the split
// index `n` is the algorithm.
#[allow(clippy::needless_range_loop)]
fn naive_solve<F: FieldBuffer>(a: &Naive<F>, b: &Naive<F>) -> Naive<F> {
    let n = a.len();
    let s = b.first().map_or(0, Vec::len);
    let mut aug: Naive<F> = (0..n)
        .map(|i| {
            let mut row = a[i].clone();
            row.extend(b[i].iter().copied());
            row
        })
        .collect();
    for col in 0..n {
        let piv = (col..n)
            .find(|&r| !aug[r][col].is_zero())
            .expect("nonsingular system");
        aug.swap(piv, col);
        let inv = aug[col][col].inv();
        for cell in aug[col].iter_mut() {
            *cell = cell.mul(inv);
        }
        for r in 0..n {
            let f = aug[r][col];
            if r != col && !f.is_zero() {
                for c in 0..(n + s) {
                    aug[r][c] = aug[r][c].sub(f.mul(aug[col][c]));
                }
            }
        }
    }
    aug.into_iter().map(|row| row[n..].to_vec()).collect()
}

/// Evaluates one sparse equation against per-column solution rows.
fn eval_eq<F: FieldBuffer>(
    support: &[u32],
    coeffs: &[Elem<F>],
    sol: &[Vec<Elem<F>>],
) -> Vec<Elem<F>> {
    let s = sol.first().map_or(0, Vec::len);
    let mut acc = vec![Elem::<F>::ZERO; s];
    for (&col, &c) in support.iter().zip(coeffs) {
        for (k, slot) in acc.iter_mut().enumerate() {
            *slot = slot.add(c.mul(sol[col as usize][k]));
        }
    }
    acc
}

/// The dense coefficient matrix of pushed sparse equations.
fn dense_of_system<F: FieldBuffer>(rows: &[(Vec<u32>, Vec<Elem<F>>)], n: usize) -> Naive<F> {
    let mut out: Naive<F> = (0..rows.len()).map(|_| vec![Elem::<F>::ZERO; n]).collect();
    for (i, (support, coeffs)) in rows.iter().enumerate() {
        for (&col, &c) in support.iter().zip(coeffs) {
            out[i][col as usize] = c;
        }
    }
    out
}

/// Byte width of `sym_cols` field elements.
fn sym_bytes<F: FieldBuffer>(sym_cols: usize) -> usize {
    sym_cols * F::BYTES
}

/// The dense reference verdict for a hybrid system: rank, consistency, the
/// packed solution, and per-column determinedness from the kernel support.
fn hybrid_reference<F: PrimeField>(
    rows: &[(Vec<u32>, Vec<Elem<F>>)],
    rhs: &[Vec<u8>],
    n: usize,
    sym_cols: usize,
) -> (usize, bool, Option<Matrix<F>>, Vec<bool>) {
    let dense = dense_of_system::<F>(rows, n);
    let ple = Ple::decompose(to_matrix::<F>(&dense, n));
    let rank = ple.rank();
    let mut kernel = Matrix::<F>::zeros(n, n - rank).unwrap();
    ple.right_kernel_into(&mut kernel);
    let determined = (0..n)
        .map(|c| (0..n - rank).all(|j| kernel.get(c, j).is_zero()))
        .collect();
    let b: Naive<F> = rhs
        .iter()
        .map(|bytes| bytes.chunks(F::BYTES).map(F::decode).collect())
        .collect();
    let mut out = Matrix::<F>::zeros(n, sym_cols).unwrap();
    match ple.solve_into(
        &to_matrix::<F>(&b, sym_cols),
        &mut out,
        &mut SolveScratch::new(),
    ) {
        Ok(()) => (rank, true, Some(out), determined),
        Err(InconsistentError { .. }) => (rank, false, None, determined),
    }
}

/// Packs one naive row into its little-endian bytes.
fn pack_row<F: FieldBuffer>(row: &[Elem<F>]) -> Vec<u8> {
    pack::<F>(&vec![row.to_vec()]).pop().unwrap()
}

/// Asserts the packed solution satisfies every equation exactly.
fn assert_system_satisfied<F: PrimeField>(
    rows: &[(Vec<u32>, Vec<Elem<F>>)],
    rhs: &[Vec<u8>],
    sol: &[Vec<Elem<F>>],
) {
    for (i, (support, coeffs)) in rows.iter().enumerate() {
        assert_eq!(
            pack_row::<F>(&eval_eq::<F>(support, coeffs, sol)),
            rhs[i],
            "equation {i} unsatisfied"
        );
    }
}

/// Packs naive rows into a crate matrix of the given column count. `cols` is
/// explicit because an empty row list carries no column count of its own.
fn to_matrix<F: FieldBuffer>(a: &Naive<F>, cols: usize) -> Matrix<F> {
    matrix_of::<F>(&pack::<F>(a), cols)
}

/// Appends one sparse equation evaluated against the solution `x` to the
/// hybrid system under construction.
fn push_eq<F: PrimeField>(
    rows: &mut Vec<(Vec<u32>, Vec<Elem<F>>)>,
    rhs: &mut Vec<Vec<u8>>,
    support: Vec<u32>,
    coeffs: Vec<Elem<F>>,
    x: &[Vec<Elem<F>>],
) {
    rhs.push(pack_row::<F>(&eval_eq::<F>(&support, &coeffs, x)));
    rows.push((support, coeffs));
}

/// A sorted random support of the drawn size inside `0..n`.
fn random_support(n: usize, state: &mut u64) -> Vec<u32> {
    let want = (*state % 5 + 2) as usize;
    let mut s: Vec<u32> = (0..want).map(|_| draw(state, n) as u32).collect();
    s.sort_unstable();
    s.dedup();
    if s.is_empty() {
        s.push(0);
    }
    s
}

/// Field coefficients parallel to `support`, never zero: a zero would not be
/// part of a support.
fn random_coeffs<F: PrimeField>(len: usize, state: &mut u64) -> Vec<Elem<F>> {
    (0..len)
        .map(|_| {
            let c = F::elem(state);
            if c.is_zero() { Elem::<F>::ONE } else { c }
        })
        .collect()
}

// ── Dense decomposition and derived queries ─────────────────────────────────

/// The full dense sweep for one prime field: rank, factor storage, RREF,
/// kernel, and determinant against the independent oracles.
fn check_ple<F: PrimeField>() {
    let mut dims = vec![
        (0, 0),
        (0, 5),
        (5, 0),
        (1, 1),
        (1, 2),
        (2, 1),
        (2, 2),
        (2, 3),
        (3, 2),
        (3, 3),
        (4, 7),
        (7, 4),
        (8, 8),
        (9, 6),
    ];
    // Column counts whose byte width straddles the alignment boundary.
    let base = ALIGN / F::BYTES;
    for cols in [base - 1, base, base + 1] {
        dims.extend([(1, cols), (3, cols)]);
    }
    for &(rows, cols) in &dims {
        for rank in 0..=rows.min(cols) {
            let seed = 0x1000 ^ ((rows as u64) << 16) ^ ((cols as u64) << 8) ^ (rank as u64);
            let a = naive_rank_of::<F>(rows, cols, rank, seed);
            let o = oracle_ple::<F>(&a);
            let ple = Ple::decompose(to_matrix::<F>(&a, cols));
            assert_eq!(ple.rank(), o.rank, "rank at ({rows}, {cols}, r{rank})");
            assert_eq!(reassemble(&o), a, "oracle certificate");
            let mut rref = Matrix::<F>::zeros(rows, cols).unwrap();
            ple.rref_into(&mut rref);
            assert_eq!(
                naive_of::<F>(&rref),
                oracle_rref::<F>(&a),
                "rref at ({rows}, {cols})"
            );
            if rows > 0 && cols > rank {
                let mut kernel = Matrix::<F>::zeros(cols, cols - rank).unwrap();
                ple.right_kernel_into(&mut kernel);
                let product = naive_mul::<F>(&a, &naive_of::<F>(&kernel));
                assert!(
                    product.iter().flatten().all(|cell| cell.is_zero()),
                    "A·kernel must vanish at ({rows}, {cols}, r{rank})"
                );
            }
            if rows == cols {
                assert_eq!(ple.det(), naive_det::<F>(&a), "det at ({rows}, {cols})");
            }
            let lu = naive_of::<F>(&ple.into_matrix());
            assert_eq!(lu, o.lu, "factor storage at ({rows}, {cols}, r{rank})");
        }
    }
    reversed_identity_negative_det::<F>();
}

/// Solves over one prime field: unique solutions against the textbook
/// oracle, rank-deficient consistency, and the inconsistent verdict.
fn check_solve<F: PrimeField>() {
    for n in 1..=6 {
        let s = 1 + (n % 3);
        let a = naive_invertible::<F>(n, 0x5101 ^ n as u64);
        let x = naive_field::<F>(n, s, 0x5E01 ^ n as u64);
        let b = naive_mul::<F>(&a, &x);
        let mut out = Matrix::<F>::zeros(n, s).unwrap();
        Ple::decompose(to_matrix::<F>(&a, n))
            .solve_into(&to_matrix::<F>(&b, s), &mut out, &mut SolveScratch::new())
            .unwrap();
        assert_eq!(naive_of::<F>(&out), naive_solve::<F>(&a, &b), "n={n}");
        assert_eq!(naive_of::<F>(&out), x, "unique solution at n={n}");
    }

    // Rank-deficient consistent systems: a solution is produced and every
    // equation holds.
    let a = naive_rank_of::<F>(5, 7, 3, 0x51D1);
    let x = naive_field::<F>(7, 2, 0x51D2);
    let b = naive_mul::<F>(&a, &x);
    let mut out = Matrix::<F>::zeros(7, 2).unwrap();
    Ple::decompose(to_matrix::<F>(&a, 7))
        .solve_into(&to_matrix::<F>(&b, 2), &mut out, &mut SolveScratch::new())
        .unwrap();
    assert_eq!(naive_mul::<F>(&a, &naive_of::<F>(&out)), b);

    // Zero-row edge: a 0 × 0 system solves trivially.
    let ple = Ple::decompose(Matrix::<F>::zeros(0, 0).unwrap());
    ple.solve_into(
        &Matrix::<F>::zeros(0, 0).unwrap(),
        &mut Matrix::<F>::zeros(0, 0).unwrap(),
        &mut SolveScratch::new(),
    )
    .unwrap();

    // An inconsistent system: the eliminated extra row is zero on the left
    // and nonzero on the right, and the oracle's ranks agree.
    let a = naive_invertible::<F>(4, 0x51AA);
    let b = naive_field::<F>(4, 2, 0x51BB);
    let mut tall_a = a.clone();
    let mut tall_b = b.clone();
    tall_a.push(a[0].clone());
    tall_b.push(b[0].iter().map(|e| e.add(Elem::<F>::ONE)).collect());
    let aug: Naive<F> = tall_a
        .iter()
        .zip(&tall_b)
        .map(|(l, r)| {
            let mut row = l.clone();
            row.extend(r.iter().copied());
            row
        })
        .collect();
    assert_eq!(
        oracle_ple::<F>(&tall_a).rank,
        oracle_ple::<F>(&aug).rank - 1,
        "the oracle must agree the augmented system is inconsistent"
    );
    let ple = Ple::decompose(to_matrix::<F>(&tall_a, 4));
    let err = ple
        .solve_into(
            &to_matrix::<F>(&tall_b, 2),
            &mut Matrix::<F>::zeros(4, 2).unwrap(),
            &mut SolveScratch::new(),
        )
        .unwrap_err();
    assert!(matches!(err, InconsistentError { .. }));
}

/// Inverses over one prime field: both products are the identity.
fn check_inverse<F: PrimeField>() {
    for n in 1..=6 {
        let a = naive_invertible::<F>(n, 0x1A50 + n as u64);
        let mut inv = Matrix::<F>::zeros(n, n).unwrap();
        Ple::decompose(to_matrix::<F>(&a, n))
            .inverse_into(&mut inv)
            .unwrap();
        let inv_naive = naive_of::<F>(&inv);
        assert_eq!(
            naive_mul::<F>(&a, &inv_naive),
            naive_identity::<F>(n),
            "A·A⁻¹ at n={n}"
        );
        assert_eq!(
            naive_mul::<F>(&inv_naive, &a),
            naive_identity::<F>(n),
            "A⁻¹·A at n={n}"
        );
    }

    // Rank deficiency is the Singular error.
    let mut a = naive_invertible::<F>(3, 0x1A00);
    a[2] = vec![Elem::<F>::ZERO; 3];
    let err = Ple::decompose(to_matrix::<F>(&a, 3))
        .inverse_into(&mut Matrix::<F>::zeros(3, 3).unwrap())
        .unwrap_err();
    assert!(matches!(err, gfm::SingularError { .. }));
}

/// Determinants over one prime field against cofactor expansion.
fn check_det<F: PrimeField>() {
    for n in 0..=5 {
        let a = naive_field::<F>(n, n, 0xDE17 ^ n as u64);
        let ple = Ple::decompose(to_matrix::<F>(&a, n));
        assert_eq!(ple.det(), naive_det::<F>(&a), "det at n={n}");
    }

    // A singular matrix has determinant zero on both sides.
    let mut a = naive_field::<F>(3, 3, 0xDE00);
    a[2] = a[0].clone();
    let ple = Ple::decompose(to_matrix::<F>(&a, 3));
    assert!(ple.det().is_zero());
    assert!(naive_det::<F>(&a).is_zero());

    // Odd permutation: the reversed identity carries determinant minus one.
    reversed_identity_negative_det::<F>();
}

/// The reversed identity is an odd permutation: its determinant is minus
/// one, and the decomposition reproduces the signed value.
fn reversed_identity_negative_det<F: PrimeField>() {
    let a: Naive<F> = vec![
        vec![Elem::<F>::ZERO, Elem::<F>::ONE],
        vec![Elem::<F>::ONE, Elem::<F>::ZERO],
    ];
    let ple = Ple::decompose(to_matrix::<F>(&a, 2));
    assert_eq!(naive_det::<F>(&a), Elem::<F>::ONE.neg());
    assert_eq!(ple.det(), Elem::<F>::ONE.neg());
}

// ── Row kernels ──────────────────────────────────────────────────────────────

/// Matrix multiply over one prime field against the naive oracle, empty
/// shapes included.
fn check_gemm<F: PrimeField>() {
    for (m, k, n) in [
        (0usize, 3usize, 2usize),
        (3, 0, 2),
        (2, 3, 0),
        (2, 3, 4),
        (7, 5, 6),
    ] {
        let a = naive_field::<F>(m, k, 0x6E21 ^ ((m as u64) << 8) ^ (k as u64));
        let b = naive_field::<F>(k, n, 0x6E22 ^ ((k as u64) << 8) ^ (n as u64));
        // The oracle cannot read a dimension from an empty operand: a
        // zero-row product is the empty matrix, a zero-length product is the
        // zero matrix.
        let product: Naive<F> = if m == 0 {
            Vec::new()
        } else if k == 0 {
            (0..m).map(|_| vec![Elem::<F>::ZERO; n]).collect()
        } else {
            naive_mul::<F>(&a, &b)
        };
        let mut out = Matrix::<F>::zeros(m, n).unwrap();
        mul_into(&mut out, &to_matrix::<F>(&a, k), &to_matrix::<F>(&b, n));
        assert_eq!(
            naive_of::<F>(&out),
            product,
            "overwrite shape ({m},{k},{n})"
        );

        // Accumulation adds onto the previous contents.
        let seed = naive_field::<F>(m, n, 0x6E23);
        let mut acc = to_matrix::<F>(&seed, n);
        mul_add(&mut acc, &to_matrix::<F>(&a, k), &to_matrix::<F>(&b, n));
        let sum: Naive<F> = seed
            .iter()
            .zip(&product)
            .map(|(l, r)| l.iter().zip(r).map(|(x, y)| x.add(*y)).collect())
            .collect();
        assert_eq!(naive_of::<F>(&acc), sum, "accumulate shape ({m},{k},{n})");
    }
}

/// Triangular solves over one prime field, verified by naive products.
fn check_trsm<F: PrimeField>() {
    let n = 5;
    let mut state = 0x7E51 | 1;
    let l = unit_tri::<F>(n, n, true, &mut state);
    let mut u = unit_tri::<F>(n, n, false, &mut state);
    // The upper triangle needs a nonzero diagonal.
    for (i, row) in u.iter_mut().enumerate() {
        if row[i].is_zero() {
            row[i] = Elem::<F>::ONE;
        }
    }
    let b = naive_field::<F>(n, 3, 0x7E52);

    let mut x = to_matrix::<F>(&b, 3);
    solve_lower_unit_assign(&mut x, &to_matrix::<F>(&l, n));
    assert_eq!(naive_mul::<F>(&l, &naive_of::<F>(&x)), b, "L·X = B");

    let mut y = to_matrix::<F>(&b, 3);
    solve_upper_assign(&mut y, &to_matrix::<F>(&u, n));
    assert_eq!(naive_mul::<F>(&u, &naive_of::<F>(&y)), b, "U·X = B");
}

// ── Compact solver ───────────────────────────────────────────────────────────

/// The compact solver over one prime field at fixed order `K`.
fn check_small_k<F: PrimeField, const K: usize>() {
    let a = naive_invertible::<F>(K, 0x5A11 ^ K as u64);
    let b = naive_field::<F>(K, 3, 0x50F1 ^ K as u64);
    let small = SmallMatrix::<F, K>::from_matrix(&to_matrix::<F>(&a, K));
    assert_eq!(small.rank(), K);

    let mut out = Matrix::<F>::zeros(K, 3).unwrap();
    small.solve_into(&to_matrix::<F>(&b, 3), &mut out).unwrap();
    assert_eq!(naive_of::<F>(&out), naive_solve::<F>(&a, &b), "K={K}");

    // A rank-deficient block answers Singular.
    let mut sing = a.clone();
    sing[K - 1] = vec![Elem::<F>::ZERO; K];
    let small = SmallMatrix::<F, K>::from_matrix(&to_matrix::<F>(&sing, K));
    let err = small
        .solve_into(&to_matrix::<F>(&b, 3), &mut out)
        .unwrap_err();
    assert!(matches!(err, gfm::SingularError { .. }), "K={K}");
}

fn check_small<F: PrimeField>() {
    check_small_k::<F, 1>();
    check_small_k::<F, 2>();
    check_small_k::<F, 3>();
    check_small_k::<F, 4>();
    check_small_k::<F, 5>();
    check_small_k::<F, 6>();
}

// ── Hybrid sparse/dense solver ───────────────────────────────────────────────

/// Solves a consistent hybrid system and checks the verdict against the
/// dense reference: rank, determinedness, the determined values, and that
/// the solution satisfies every original equation. Returns the rank and the
/// naive solution.
fn solve_consistent<F: PrimeField>(
    hybrid: &mut Hybrid<F>,
    rows: &[(Vec<u32>, Vec<Elem<F>>)],
    rhs: &[Vec<u8>],
    n: usize,
    sym_cols: usize,
) -> (usize, Naive<F>) {
    let mut values = Matrix::<F>::zeros(n, sym_cols).unwrap();
    let mut determined = vec![false; n];
    let rank = hybrid.solve_into(&mut values, &mut determined).unwrap();
    let plan = hybrid.compile_plan();
    let mut plan_values = Matrix::<F>::zeros(n, sym_cols).unwrap();
    let mut scratch = HybridPlanScratch::<F>::new();
    let sym_len = sym_bytes::<F>(sym_cols);
    let flat_rhs: Vec<u8> = rhs.iter().flatten().copied().collect();
    let plan_rank = plan
        .solve_into(&flat_rhs, sym_len, &mut plan_values, &mut scratch)
        .unwrap();
    assert_eq!(plan_rank, rank);
    assert_eq!(plan.determined(), &determined[..]);
    let (rank_ref, consistent, sol_ref, determined_ref) =
        hybrid_reference::<F>(rows, rhs, n, sym_cols);
    assert!(consistent, "the case must be consistent");
    assert_eq!(rank, rank_ref, "rank against the dense reference");
    for (col, &expected) in determined_ref.iter().enumerate() {
        assert_eq!(determined[col], expected, "determinedness at col {col}");
        if expected {
            assert_eq!(values.row(col), sol_ref.as_ref().unwrap().row(col));
            assert_eq!(plan_values.row(col), sol_ref.as_ref().unwrap().row(col));
        }
    }
    let sol = naive_of::<F>(&values);
    assert_system_satisfied::<F>(rows, rhs, &sol);
    assert_system_satisfied::<F>(rows, rhs, &naive_of::<F>(&plan_values));

    // Also verify `solve_rows_into` with `None` rows matches explicit zero
    // payloads (returning the same solution when consistent or same error
    // when zeroing breaks overdetermined consistency) and verify `Solution::gather_rows_*`.
    let mut row_vals = Matrix::<F>::zeros(n, sym_cols).unwrap();
    let mut zeroed_flat = flat_rhs.clone();
    let zero_sym = vec![0u8; sym_len];
    for r in 0..rhs.len() {
        if r % 2 == 0 {
            zeroed_flat[r * sym_len..(r + 1) * sym_len].copy_from_slice(&zero_sym);
        }
    }
    let mut flat_zero_vals = Matrix::<F>::zeros(n, sym_cols).unwrap();
    let r1 = plan.solve_into(&zeroed_flat, sym_len, &mut flat_zero_vals, &mut scratch);
    let r2 = plan.solve_rows_into(
        |r| if r % 2 == 0 { None } else { Some(&rhs[r]) },
        sym_len,
        &mut row_vals,
        &mut scratch,
    );
    assert_eq!(r1, r2);
    if r1.is_ok() {
        assert_eq!(flat_zero_vals, row_vals);
    }

    // All-`None` payloads solve a consistent zero-RHS system cleanly across any field.
    let mut all_none_vals = Matrix::<F>::from_rows(n, sym_cols, &vec![1u8; n * sym_len]).unwrap();
    let r_none = plan
        .solve_rows_into(|_| None, sym_len, &mut all_none_vals, &mut scratch)
        .unwrap();
    assert_eq!(r_none, rank);
    for (col, &is_det) in determined[..n].iter().enumerate() {
        if is_det {
            assert!(fgf::ops::is_zero::<F>(all_none_vals.row(col)));
        }
    }

    let full_sol = hybrid.solve().unwrap();
    let gather_cols: Vec<u32> = (0..n as u32).step_by(2).collect();
    let mut gathered_into = vec![0xFFu8; sym_len];
    full_sol.gather_rows_into(&gather_cols, &mut gathered_into);
    let mut expected_gather = vec![Elem::<F>::ZERO; sym_cols];
    for &c in &gather_cols {
        for (s, slot) in expected_gather.iter_mut().enumerate() {
            *slot = slot.add(F::decode(
                &full_sol.value(c as usize)[s * F::BYTES..(s + 1) * F::BYTES],
            ));
        }
    }
    assert!(fgf::ops::is_equal::<F>(
        &gathered_into,
        &pack_row::<F>(&expected_gather)
    ));
    let mut gathered_add = pack_row::<F>(&expected_gather);
    full_sol.gather_rows_add(&gather_cols, &mut gathered_add);
    let doubled: Vec<Elem<F>> = expected_gather.iter().map(|e| e.add(*e)).collect();
    assert!(fgf::ops::is_equal::<F>(
        &gathered_add,
        &pack_row::<F>(&doubled)
    ));
    (rank, sol)
}

/// One mixed hybrid system over a known solution: binary rows (a duplicated
/// support included), field rows, and deferred rows.
fn hybrid_consistent_case<F: PrimeField>(n: usize, sym_cols: usize, initial: &[u32]) {
    let sym_len = sym_bytes::<F>(sym_cols);
    let mut state = (0x6E10 ^ n as u64) | 1;
    let x: Vec<Vec<Elem<F>>> = (0..n)
        .map(|_| (0..sym_cols).map(|_| F::elem(&mut state)).collect())
        .collect();
    let mut rows: Vec<(Vec<u32>, Vec<Elem<F>>)> = Vec::new();
    let mut rhs: Vec<Vec<u8>> = Vec::new();

    // Binary rows, two of them on the same support: eliminating one against
    // the other must cancel them exactly, which packed XOR-assumption code
    // would get right by accident but widened arithmetic must reproduce.
    let shared: Vec<u32> = (0..4).map(|c| (c * 3) as u32).collect();
    for support in [
        shared.clone(),
        shared,
        (1..6).map(|c| (c * 2) as u32).collect(),
    ] {
        let coeffs = vec![Elem::<F>::ONE; support.len()];
        push_eq::<F>(&mut rows, &mut rhs, support, coeffs, &x);
    }
    // Field rows with canonical noise coefficients.
    for _ in 0..6 {
        let support = random_support(n, &mut state);
        let coeffs = random_coeffs::<F>(support.len(), &mut state);
        push_eq::<F>(&mut rows, &mut rhs, support, coeffs, &x);
    }

    let mut hybrid = Hybrid::<F>::with_initial_inactive(n, sym_len, initial);
    for (i, (support, coeffs)) in rows.iter().enumerate() {
        // `push_binary_row` asserts all-ones coefficients; the random rows
        // carry explicit coefficients and go through the field push.
        let all_ones = coeffs.iter().all(|c| c.is_one());
        if !all_ones && i % 3 == 2 {
            hybrid.push_deferred_field_row(support, coeffs, &rhs[i]);
        } else if all_ones && i % 2 == 0 {
            hybrid.push_binary_row(support, &rhs[i]);
        } else {
            hybrid.push_field_row(support, coeffs, &rhs[i]);
        }
    }
    solve_consistent::<F>(&mut hybrid, &rows, &rhs, n, sym_cols);
}

/// Rank-deficient and inconsistent hybrid verdicts over one prime field.
fn hybrid_deficient_and_inconsistent_case<F: PrimeField>() {
    let n = 8usize;
    let sym_cols = 2usize;
    let sym_len = sym_bytes::<F>(sym_cols);
    let mut state = 0x6E77 | 1;
    let x: Vec<Vec<Elem<F>>> = (0..n)
        .map(|_| (0..sym_cols).map(|_| F::elem(&mut state)).collect())
        .collect();

    // Equations only over the first six columns: the last two stay free.
    // Even rows are all-ones equations, odd rows carry explicit coefficients.
    let mut rows: Vec<(Vec<u32>, Vec<Elem<F>>)> = Vec::new();
    let mut rhs: Vec<Vec<u8>> = Vec::new();
    for i in 0..6usize {
        let support: Vec<u32> = (0..6)
            .filter(|_| draw(&mut state, 2) == 1)
            .map(|c| c as u32)
            .collect();
        let support = if support.is_empty() { vec![0] } else { support };
        let coeffs = if i % 2 == 0 {
            vec![Elem::<F>::ONE; support.len()]
        } else {
            random_coeffs::<F>(support.len(), &mut state)
        };
        push_eq::<F>(&mut rows, &mut rhs, support, coeffs, &x);
    }
    let mut hybrid = Hybrid::<F>::new(n, sym_len);
    for (i, (support, coeffs)) in rows.iter().enumerate() {
        if i % 2 == 0 {
            hybrid.push_binary_row(support, &rhs[i]);
        } else {
            hybrid.push_field_row(support, coeffs, &rhs[i]);
        }
    }
    let (rank, sol) = solve_consistent::<F>(&mut hybrid, &rows, &rhs, n, sym_cols);
    assert!(rank < n, "the case must be rank-deficient");

    // An extra contradictory equation makes the system inconsistent.
    let (support, coeffs) = rows[0].clone();
    let mut bumped = eval_eq::<F>(&support, &coeffs, &sol);
    bumped[0] = bumped[0].add(Elem::<F>::ONE);
    let bumped = pack_row::<F>(&bumped);
    let mut hybrid = Hybrid::<F>::new(n, sym_len);
    for (i, (support, coeffs)) in rows.iter().enumerate() {
        hybrid.push_field_row(support, coeffs, &rhs[i]);
    }
    hybrid.push_field_row(&support, &coeffs, &bumped);
    let mut wrong_out = Matrix::<F>::zeros(n, sym_cols).unwrap();
    let mut wrong_det = vec![false; n];
    let err = hybrid
        .solve_into(&mut wrong_out, &mut wrong_det)
        .unwrap_err();
    assert!(matches!(err, InconsistentError { .. }));
    let mut all_rows = rows.clone();
    all_rows.push((support, coeffs));
    let mut all_rhs = rhs.clone();
    all_rhs.push(bumped);
    let (_, consistent_ref, _, _) = hybrid_reference::<F>(&all_rows, &all_rhs, n, sym_cols);
    assert!(!consistent_ref, "the reference must agree on inconsistency");
}

fn check_hybrid<F: PrimeField>() {
    // Symbol widths straddling the alignment boundary of the dense block.
    let base = ALIGN / F::BYTES;
    for sym_cols in [1, base - 1, base] {
        hybrid_consistent_case::<F>(12, sym_cols.max(1), &[]);
    }
    hybrid_consistent_case::<F>(14, 2, &[10, 11, 12, 13]);
    hybrid_deficient_and_inconsistent_case::<F>();
}

// ── Streaming echelon ────────────────────────────────────────────────────────

/// Builds a nonsingular system of size `n`, absorbs it row by row into a
/// fresh echelon in `mode`, and returns the echelon with the system's true
/// solution. Every row must be innovative, the rank must grow by one per
/// row, and the echelon must complete.
fn absorb_system<F: PrimeField>(
    n: usize,
    sym_cols: usize,
    mode: EchelonMode,
    seed_c: u64,
    seed_x: u64,
) -> (Echelon<F>, Naive<F>) {
    let c = naive_invertible::<F>(n, seed_c);
    let x = naive_field::<F>(n, sym_cols, seed_x);
    let rhs = naive_mul::<F>(&c, &x);
    let mut ech = Echelon::<F>::new(n, sym_cols, mode).unwrap();
    for i in 0..n {
        let verdict = ech.absorb(&pack_row::<F>(&c[i]), &pack_row::<F>(&rhs[i]));
        assert!(
            matches!(verdict, Innovation::Innovative { .. }),
            "row {i} of n={n} must be innovative"
        );
        assert_eq!(ech.rank(), i + 1);
    }
    assert!(ech.is_complete());
    (ech, x)
}

/// Absorbs a nonsingular system into a propagating echelon and checks the
/// recovered payloads, then probes the dependent and inconsistent verdicts,
/// the forward mode, the wide-coefficient path, and the unit shortcut.
fn check_echelon<F: PrimeField>() {
    for n in [1usize, 2, 3, 6, 12] {
        let (ech, x) = absorb_system::<F>(
            n,
            2,
            EchelonMode::PropagateUnits,
            0xEC10 ^ n as u64,
            0xEC20 ^ n as u64,
        );
        for (col, xv) in x.iter().enumerate() {
            assert_eq!(
                ech.recovered_value(col).unwrap(),
                pack_row::<F>(xv),
                "recovered value at n={n}, col={col}"
            );
        }
    }

    // A dependent absorption with a consistent payload, then an inconsistent
    // one.
    let n = 6;
    let sym_len = sym_bytes::<F>(1);
    let r0 = naive_field::<F>(1, n, 0xECA0);
    let r1 = naive_field::<F>(1, n, 0xECA1);
    let sum: Naive<F> = vec![r0[0].iter().zip(&r1[0]).map(|(a, b)| a.add(*b)).collect()];
    let zero = vec![0u8; sym_len];
    let mut ech = Echelon::<F>::new(n, 1, EchelonMode::PropagateUnits).unwrap();
    ech.absorb(&pack_row::<F>(&r0[0]), &zero);
    ech.absorb(&pack_row::<F>(&r1[0]), &zero);
    assert!(matches!(
        ech.absorb(&pack_row::<F>(&sum[0]), &zero),
        Innovation::Dependent
    ));
    let one = pack_row::<F>(&[Elem::<F>::ONE]);
    assert!(matches!(
        ech.absorb(&pack_row::<F>(&sum[0]), &one),
        Innovation::Inconsistent
    ));

    // Forward mode: rank fills without recovery, and every retained row
    // still evaluates to its payload against the true solution.
    let (ech, x) = absorb_system::<F>(5, 2, EchelonMode::Forward, 0xECB0, 0xECB1);
    for row in ech.retained_rows() {
        let (head, tail) = row.coefficient_slices();
        let coeffs: Vec<Elem<F>> = head
            .chunks(F::BYTES)
            .chain(tail.chunks(F::BYTES))
            .map(F::decode)
            .collect();
        let mut acc = vec![Elem::<F>::ZERO; 2];
        for (t, &c) in coeffs.iter().enumerate() {
            for (k, slot) in acc.iter_mut().enumerate() {
                *slot = slot.add(c.mul(x[row.pivot() + t][k]));
            }
        }
        assert_eq!(
            pack_row::<F>(&acc),
            row.rhs(),
            "retained row {}",
            row.pivot()
        );
    }

    // Wide coefficient rows exercise the per-pivot right-hand-side path past
    // the stack gather window.
    let (ech, x) = absorb_system::<F>(70, 1, EchelonMode::PropagateUnits, 0xECC0, 0xECC1);
    for (col, xv) in x.iter().enumerate() {
        assert_eq!(ech.recovered_value(col).unwrap(), pack_row::<F>(xv));
    }

    // The systematic unit path.
    let mut ech = Echelon::<F>::new(4, 1, EchelonMode::PropagateUnits).unwrap();
    let payload = pack_row::<F>(&naive_field::<F>(1, 1, 0xECD0)[0]);
    assert!(matches!(
        ech.absorb_unit(2, &payload),
        Innovation::Innovative { pivot: 2 }
    ));
    assert_eq!(ech.recovered_value(2).unwrap(), payload);
}

/// The whole public surface over one prime field.
fn run_all<F: PrimeField>() {
    check_ple::<F>();
    check_solve::<F>();
    check_inverse::<F>();
    check_det::<F>();
    check_gemm::<F>();
    check_trsm::<F>();
    check_small::<F>();
    check_hybrid::<F>();
    check_echelon::<F>();
}

#[test]
fn prime_field_operations_match_oracles() {
    run_all::<Mersenne31>();
    run_all::<Goldilocks>();
    run_all::<QuadMersenne31>();
}

#[test]
fn small_matrix_singular_error_reports_rank() {
    fn check<F: FieldBuffer>() {
        // [[0, 1], [0, 0]] has rank one; its first column has no pivot.
        let mut a = SmallMatrix::<F, 2>::zeros();
        a.set(0, 1, Elem::<F>::ONE);
        assert_eq!(a.rank(), 1);
        let rhs = Matrix::<F>::zeros(2, 1).unwrap();
        let mut out = Matrix::<F>::zeros(2, 1).unwrap();
        let err = a.solve_into(&rhs, &mut out).unwrap_err();
        assert_eq!((err.rank, err.order), (1, 2));
    }
    check::<Mersenne31>();
    check::<Goldilocks>();
    check::<QuadMersenne31>();
}

#[test]
fn hybrid_plan_and_gather_over_residue_and_noncanonical_lanes() {
    fn check_noncanonical<F: FieldBuffer>(modulus: u64) {
        let sym_cols = 2;
        let sym_len = sym_cols * F::BYTES;
        let mut hybrid = Hybrid::<F>::new(4, sym_len);
        let c2 = Elem::<F>::from_raw_u64(2);
        let c3 = Elem::<F>::from_raw_u64(3);
        let c5 = Elem::<F>::from_raw_u64(5);
        // Noncanonical aliases: modulus == 0, modulus + 7 == 7.
        let mut rhs0 = vec![0u8; sym_len];
        rhs0[..F::BYTES].copy_from_slice(&modulus.to_le_bytes()[..F::BYTES]);
        rhs0[F::BYTES..].copy_from_slice(&(modulus + 7).to_le_bytes()[..F::BYTES]);
        let rhs1 = pack_row::<F>(&[c3, c5]);
        let mut rhs2 = vec![0u8; sym_len];
        rhs2[..F::BYTES].copy_from_slice(&(modulus + 4).to_le_bytes()[..F::BYTES]);
        rhs2[F::BYTES..].copy_from_slice(&(modulus + 1).to_le_bytes()[..F::BYTES]);

        hybrid.push_binary_row(&[0, 1], &rhs0);
        hybrid.push_field_row(&[1, 2], &[c2, Elem::<F>::ONE], &rhs1);
        hybrid.push_deferred_field_row(&[0, 2, 3], &[c3, c2, c5], &rhs2);
        hybrid.push_binary_row(&[3], &rhs0);

        let sol = hybrid.solve().unwrap();
        assert!(sol.is_full_rank());
        let plan = hybrid.compile_plan();
        assert!(plan.is_full_rank());
        let mut flat = Vec::new();
        flat.extend_from_slice(&rhs0);
        flat.extend_from_slice(&rhs1);
        flat.extend_from_slice(&rhs2);
        flat.extend_from_slice(&rhs0);

        let mut plan_vals = Matrix::<F>::zeros(4, sym_cols).unwrap();
        let mut scratch = HybridPlanScratch::<F>::new();
        assert_eq!(
            plan.solve_into(&flat, sym_len, &mut plan_vals, &mut scratch)
                .unwrap(),
            4
        );
        for c in 0..4 {
            assert!(fgf::ops::is_equal::<F>(plan_vals.row(c), sol.value(c)));
        }

        let mut gathered = vec![0u8; sym_len];
        sol.gather_rows_into(&[0, 1, 3], &mut gathered);
        let mut expected = [0u8; 16];
        let exp = &mut expected[..sym_len];
        fgf::ops::add_assign::<F>(exp, sol.value(0));
        fgf::ops::add_assign::<F>(exp, sol.value(1));
        fgf::ops::add_assign::<F>(exp, sol.value(3));
        assert!(fgf::ops::is_equal::<F>(&gathered, exp));
        sol.gather_rows_add(&[2], &mut gathered);
        fgf::ops::add_assign::<F>(exp, sol.value(2));
        assert!(fgf::ops::is_equal::<F>(&gathered, exp));
    }

    trait FromRawU64: Sized {
        fn from_raw_u64(v: u64) -> Self;
    }
    impl<F: FieldBuffer> FromRawU64 for Elem<F> {
        fn from_raw_u64(v: u64) -> Self {
            F::decode(&v.to_le_bytes()[..F::BYTES])
        }
    }

    check_noncanonical::<common::Residue8>(251);
    check_noncanonical::<Mersenne31>(0x7FFF_FFFF);
}
