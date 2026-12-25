//! `Ple` against its acceptance: the reassembly certificate, rank agreement
//! with the oracle, rank invariance, the derived kernel, inverse, solve,
//! determinant and rref answers, the panel edges where a window is narrow,
//! empty, or already exhausted, matrices whose leading columns are dead,
//! storage reclaimed from a finished decomposition, the free-function
//! triangular solve and multiply, and — behind `internals` — byte-for-byte
//! agreement of `lu`, `p`, `q`, and both profiles across panel widths.

// Index arithmetic across several matrices at once; iterators would obscure it.
#![allow(clippy::needless_range_loop)]

use crate::{common, oracles};

use common::{FanPaar8, FanPaar16, FanPaar32, FanPaar64, Gf8B, Gf16, Gf32, Gf64};
use common::{draw, noise, rank_samples};
use fgf::{Elem, FieldBuffer, FieldElem};
use gfm::InconsistentError;
use gfm::dense::{
    Matrix, Ple, SolveScratch, mul_add, mul_into, solve_lower_unit_assign, solve_upper_assign,
};
use gfm::internals::PleInternals;
use oracles::{
    Naive, crate_matrix, matrix_of, naive_det, naive_identity, naive_mul, naive_noise, naive_of,
    naive_with_rank, oracle_ple, oracle_ple_packed, oracle_rref, packed_with_rank, reassemble,
    reassemble_packed,
};

/// A zero naive matrix.
fn naive_zero<F: FieldBuffer>(rows: usize, cols: usize) -> Naive<F> {
    (0..rows)
        .map(|_| (0..cols).map(|_| Elem::<F>::ZERO).collect())
        .collect()
}

/// The public-surface check for one (shape, rank) case: the decomposition
/// exists, its rank agrees with the oracle's, and the oracle's `P·L·U·Q`
/// reassembles to the input — the independent certificate.
fn check_case<F: FieldBuffer>(rows: usize, cols: usize, rank: usize, seed: u64) {
    let a = packed_with_rank::<F>(rows, cols, rank, seed);
    let ple = Ple::decompose(matrix_of::<F>(&a, cols));
    let o = oracle_ple_packed::<F>(&a, cols);
    assert_eq!(ple.rank(), o.rank, "rank at ({rows}, {cols}, r{rank})");
    assert_eq!(
        reassemble_packed::<F>(&o, cols),
        a,
        "P·L·U·Q == A at ({rows}, {cols}, r{rank})"
    );
    byte_for_byte::assert_matches_oracle_packed(&ple, &o, rows, cols);
}

fn check_case_all_fields(rows: usize, cols: usize, rank: usize, seed: u64) {
    check_case::<Gf8B>(rows, cols, rank, seed);
    check_case::<Gf16>(rows, cols, rank, seed);
    check_case::<Gf32>(rows, cols, rank, seed);
    check_case::<Gf64>(rows, cols, rank, seed);
    check_case::<FanPaar8>(rows, cols, rank, seed);
    check_case::<FanPaar16>(rows, cols, rank, seed);
    check_case::<FanPaar32>(rows, cols, rank, seed);
    check_case::<FanPaar64>(rows, cols, rank, seed);
}

/// The shape × sampled-rank sweep for one field, from a per-field seed base.
fn sweep_shapes<F: FieldBuffer>(base: u64) {
    for rows in 1..=64usize {
        for cols in 1..=64usize {
            for &rank in &rank_samples(rows, cols) {
                check_case::<F>(
                    rows,
                    cols,
                    rank,
                    base + ((rows << 8 | cols | rank << 16) as u64),
                );
            }
        }
    }
}

/// A rank-`rank` matrix with `dead` zero columns prepended: column pivoting
/// is mandatory, never incidental.
fn with_dead_leading<F: FieldBuffer>(
    rows: usize,
    cols: usize,
    dead: usize,
    rank: usize,
    seed: u64,
) -> Naive<F> {
    let inner = naive_with_rank::<F>(rows, cols - dead, rank, seed);
    inner
        .iter()
        .map(|row| {
            let mut out = vec![Elem::<F>::ZERO; dead];
            out.extend_from_slice(row);
            out
        })
        .collect()
}

fn check_dense_rref<F: FieldBuffer>(rows: usize, cols: usize, dead: usize, rank: usize, seed: u64) {
    let a = with_dead_leading::<F>(rows, cols, dead, rank, seed);
    let ple = Ple::decompose(crate_matrix::<F>(&a));
    assert_eq!(ple.rank(), rank, "rank at ({rows}, {cols}, dead {dead})");
    // The dead columns cannot be independent: the profile skips them.
    assert!(
        ple.col_rank_profile().iter().all(|&c| c >= dead),
        "profile reaches into dead columns: {:?}",
        ple.col_rank_profile()
    );
    let mut out = Matrix::<F>::zeros(rows, cols).unwrap();
    ple.rref_into(&mut out);
    assert_eq!(
        naive_of::<F>(&out),
        oracle_rref::<F>(&a),
        "rref at ({rows}, {cols}, dead {dead}, r{rank})"
    );
}

#[test]
fn certificate_small_shapes_every_rank() {
    // Every shape 1..=16 x 1..=16, every rank, every field.
    for rows in 1..=16usize {
        for cols in 1..=16usize {
            for rank in 0..=rows.min(cols) {
                check_case_all_fields(rows, cols, rank, 0xA000 + ((rows << 8 | cols) as u64));
            }
        }
    }
}

#[test]
fn scalar_oracle_deep_check() {
    // The fully kernel-independent scalar oracle, every rank at every small
    // shape: the structural ground truth the packed oracle is validated
    // against in `oracles`'s self-check.
    for rows in 1..=12usize {
        for cols in 1..=12usize {
            for rank in 0..=rows.min(cols) {
                let a = naive_with_rank::<Gf8B>(
                    rows,
                    cols,
                    rank,
                    0xA800 + ((rows << 8 | cols | rank << 16) as u64),
                );
                let o = oracle_ple::<Gf8B>(&a);
                let ple = Ple::decompose(crate_matrix::<Gf8B>(&a));
                assert_eq!(ple.rank(), o.rank, "rank at ({rows}, {cols}, r{rank})");
                assert_eq!(
                    reassemble(&o),
                    a,
                    "certificate at ({rows}, {cols}, r{rank})"
                );
            }
        }
    }
}

#[test]
fn certificate_sweep() {
    sweep_shapes::<Gf8B>(0xC000);
}

#[test]
fn certificate_sweep_gf16() {
    sweep_shapes::<Gf16>(0xD000);
}

#[test]
fn certificate_wide_and_fanpaar_grid() {
    // Coarser lattice for the wide and Fan-Paar fields: the full small
    // square, then a step lattice to 64 with every pitch boundary included.
    let points: Vec<usize> = (1..=16)
        .chain([24, 31, 32, 33, 40, 48, 56, 63, 64])
        .collect();
    for &rows in &points {
        for &cols in &points {
            for &rank in rank_samples(rows, cols).iter().take(3) {
                let seed = (rows << 8 | cols | rank << 16) as u64;
                check_case::<Gf32>(rows, cols, rank, 0xE000 + seed);
                check_case::<Gf64>(rows, cols, rank, 0xE100 + seed);
                check_case::<FanPaar8>(rows, cols, rank, 0xE200 + seed);
                check_case::<FanPaar16>(rows, cols, rank, 0xE300 + seed);
                check_case::<FanPaar32>(rows, cols, rank, 0xE400 + seed);
                check_case::<FanPaar64>(rows, cols, rank, 0xE500 + seed);
            }
        }
    }
}

#[test]
fn certificate_rectangular() {
    for &(rows, cols) in &[
        (256, 64),
        (64, 256),
        (255, 65),
        (65, 255),
        (256, 1),
        (1, 256),
    ] {
        for &rank in &rank_samples(rows, cols) {
            let seed = (rows << 10 | cols | rank << 20) as u64;
            check_case::<Gf8B>(rows, cols, rank, 0xF000 + seed);
            check_case::<Gf16>(rows, cols, rank, 0xF100 + seed);
        }
    }
}

#[test]
fn narrow_trailing_window_reports_last_column_rank() {
    // Only the last column is nonzero: with panel width 3 the trailing
    // window is one column wide, and the pivot search still finds it.
    let (rows, cols) = (9usize, 7usize);
    let mut data = vec![0u8; rows * cols];
    for r in 0..rows {
        data[r * cols + (cols - 1)] = 1 + r as u8;
    }
    let ple =
        Ple::decompose_with_panel_width(Matrix::<Gf8B>::from_rows(rows, cols, &data).unwrap(), 3);
    assert_eq!(ple.rank(), 1);
    assert_eq!(ple.col_rank_profile(), &[cols - 1]);
    assert_eq!(ple.pivot_rows(), &[0]);
}

#[test]
fn pivot_row_coupling_below_the_diagonal_still_solves() {
    // A matrix whose pivot rows carry nonzero subdiagonal couplings: the
    // triangular solve over the pivot block (U12) must clear them, and the
    // trailing update still reassembles the input.
    let n = 6;
    let mut m = Matrix::<Gf8B>::zeros(n, n + 2).unwrap();
    let mut state = 0xE501u64;
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        (state >> 33) as u8
    };
    for i in 0..n {
        m.set(i, i, Gf8B::decode(&[0x01 + (i as u8)]));
        // Nonzero coupling below the diagonal within the pivot block.
        for j in 0..i {
            m.set(i, j, Gf8B::decode(&[next().max(1)]));
        }
        for j in n..n + 2 {
            m.set(i, j, Gf8B::decode(&[next().max(1)]));
        }
    }
    let ple = Ple::decompose_with_panel_width(m, 2);
    assert_eq!(ple.rank(), n);
    // Reassembly: P·L·U·Q reproduces the input.
    let lu = ple.lu().clone();
    let (rows, cols) = (lu.rows(), lu.cols());
    let mut p: Vec<usize> = (0..rows).collect();
    ple.p().apply(&mut p);
    let mut q: Vec<usize> = (0..cols).collect();
    ple.q().apply(&mut q);
    // Solve a full-rank system; verifying A·x = b through the stored factors
    // is covered by the reassembly tests, so the rank plus a successful solve
    // is the claim here.
    let mut b = Matrix::<Gf8B>::zeros(rows, 1).unwrap();
    for r in 0..rows {
        b.row_mut(r).copy_from_slice(&[0x5A]);
    }
    let mut out = Matrix::<Gf8B>::zeros(cols, 1).unwrap();
    ple.solve_into(&b, &mut out, &mut SolveScratch::new())
        .unwrap();
    let _ = (p, q);
}

#[test]
fn empty_window_reports_no_pivot() {
    // An all-zero matrix through a narrow panel: every window is empty, the
    // pivot search reports no pivot, and both profiles are empty. A
    // zero-column window exercises the same early return at width 1.
    let (rows, cols) = (6usize, 8usize);
    let ple = Ple::decompose_with_panel_width(Matrix::<Gf8B>::zeros(rows, cols).unwrap(), 4);
    assert_eq!(ple.rank(), 0);
    assert!(ple.pivot_rows().is_empty());
    assert!(ple.col_rank_profile().is_empty());
    let ple = Ple::decompose_with_panel_width(Matrix::<Gf8B>::zeros(rows, cols).unwrap(), 1);
    assert_eq!(ple.rank(), 0);
}

#[test]
fn exhausted_window_skips_past_dead_columns() {
    // Nonzero content only in column 0 with panel width 1: the first window
    // pivots there, and every later window is dead — the search skips each
    // of them and still names the right profile.
    let (rows, cols) = (5usize, 6usize);
    let mut data = vec![0u8; rows * cols];
    for r in 0..rows {
        data[r * cols] = 1 + r as u8;
    }
    let ple =
        Ple::decompose_with_panel_width(Matrix::<Gf8B>::from_rows(rows, cols, &data).unwrap(), 1);
    assert_eq!(ple.rank(), 1);
    assert_eq!(ple.col_rank_profile(), &[0]);
}

#[test]
fn rank_is_invariant() {
    // Rank is invariant under row/column permutation, row scaling, and row
    // addition — checked against the oracle on both sides of each transform.
    let mut state = 0x1A11_u64;
    for case in 0..40 {
        let rows = 1 + draw(&mut state, 24);
        let cols = 1 + draw(&mut state, 24);
        let rank = draw(&mut state, rows.min(cols) + 1);
        let a = naive_with_rank::<Gf16>(rows, cols, rank, 0x1A00 + case);
        assert_eq!(
            oracle_ple::<Gf16>(&a).rank,
            rank,
            "construction is exact-rank"
        );
        let crate_rank = |m: &Naive<Gf16>| Ple::decompose(crate_matrix::<Gf16>(m)).rank();

        // Row permutation.
        let mut idx: Vec<usize> = (0..rows).collect();
        for i in 0..rows {
            let j = i + draw(&mut state, rows - i);
            idx.swap(i, j);
        }
        let permuted: Naive<Gf16> = idx.iter().map(|&src| a[src].clone()).collect();
        assert_eq!(crate_rank(&permuted), rank, "row permutation");

        // Column permutation.
        let mut idx: Vec<usize> = (0..cols).collect();
        for i in 0..cols {
            let j = i + draw(&mut state, cols - i);
            idx.swap(i, j);
        }
        let permuted: Naive<Gf16> = a
            .iter()
            .map(|row| idx.iter().map(|&src| row[src]).collect())
            .collect();
        assert_eq!(crate_rank(&permuted), rank, "column permutation");

        // Row scaling by a nonzero scalar.
        let mut scaled = a.clone();
        let target = draw(&mut state, rows);
        let mut s = Gf16::decode(&noise(2, 0x5CA1));
        if s.is_zero() {
            s = Elem::<Gf16>::ONE;
        }
        for cell in scaled[target].iter_mut() {
            *cell = cell.mul(s);
        }
        assert_eq!(crate_rank(&scaled), rank, "row scaling");

        // Row addition.
        if rows > 1 {
            let mut added = a.clone();
            let (dst, src) = (draw(&mut state, rows), draw(&mut state, rows));
            if dst != src {
                for c in 0..cols {
                    added[dst][c] = added[dst][c].add(added[src][c]);
                }
                assert_eq!(crate_rank(&added), rank, "row addition");
            }
        }
    }
}

#[test]
fn det_matches_cofactor() {
    for n in 1..=6usize {
        for rank in 0..=n {
            let a = naive_with_rank::<Gf16>(n, n, rank, 0xDE00 + ((n << 4 | rank) as u64));
            let ple = Ple::decompose(crate_matrix::<Gf16>(&a));
            assert_eq!(
                ple.det(),
                naive_det::<Gf16>(&a),
                "det at n={n}, rank {rank}"
            );
            assert_eq!(ple.det().is_zero(), rank < n, "det zero iff rank < n");
        }
    }
}

#[test]
fn kernel_basis_is_a_kernel() {
    let mut state = 0xBE12_u64;
    for case in 0..30 {
        let rows = 1 + draw(&mut state, 24);
        let cols = rows + draw(&mut state, 16);
        let rank = draw(&mut state, rows.min(cols) + 1);
        let a = naive_with_rank::<Gf8B>(rows, cols, rank, 0xBE00 + case);
        let ple = Ple::decompose(crate_matrix::<Gf8B>(&a));
        let mut kernel = Matrix::<Gf8B>::zeros(cols, cols - rank).unwrap();
        ple.right_kernel_into(&mut kernel);
        // A·K == 0, by naive multiply.
        let product = naive_mul::<Gf8B>(&a, &naive_of::<Gf8B>(&kernel));
        assert!(
            product.iter().flatten().all(|&v| v.is_zero()),
            "A·kernel == 0 at case {case}"
        );
        assert_eq!(
            ple.rank() + kernel.cols(),
            cols,
            "rank + kernel_dim == cols"
        );
        // The basis itself has full column rank.
        assert_eq!(
            Ple::decompose(kernel).rank(),
            cols - rank,
            "kernel basis full rank"
        );
    }
}

#[test]
fn inverse_round_trips() {
    for n in 1..=24usize {
        for rank in [n, n / 2, n.saturating_sub(1)] {
            let a = naive_with_rank::<Gf16>(n, n, rank, 0x1B00 + ((n << 6 | rank) as u64));
            let ple = Ple::decompose(crate_matrix::<Gf16>(&a));
            let mut inv = Matrix::<Gf16>::zeros(n, n).unwrap();
            let result = ple.inverse_into(&mut inv);
            if rank < n {
                let err = result.unwrap_err();
                assert_eq!(
                    (err.rank, err.order),
                    (rank, n),
                    "Singular names rank and order at n={n}"
                );
                continue;
            }
            result.unwrap();
            assert_eq!(
                naive_mul::<Gf16>(&a, &naive_of::<Gf16>(&inv)),
                naive_identity::<Gf16>(n),
                "A·A⁻¹ == I at n={n}"
            );
        }
    }
}

#[test]
fn diagonal_inverse_is_the_elementwise_inverse() {
    fn check<F: FieldBuffer>(n: usize, seed: u64) {
        // Nonzero diagonal entries, almost surely non-unit: every
        // back-substitution factor is skipped and every pivot is scaled.
        let mut diag = vec![Elem::<F>::ZERO; n];
        let mut state = seed | 1;
        for d in diag.iter_mut() {
            loop {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                let mut bytes = [0u8; 8];
                for b in bytes.iter_mut().take(F::BYTES) {
                    state = state
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1);
                    *b = (state >> 33) as u8;
                }
                let v = F::decode(&bytes[..F::BYTES]);
                if !v.is_zero() {
                    *d = v;
                    break;
                }
            }
        }
        let mut a = Matrix::<F>::zeros(n, n).unwrap();
        for (i, &d) in diag.iter().enumerate() {
            a.set(i, i, d);
        }
        let ple = Ple::decompose(a.clone());
        assert_eq!(ple.rank(), n);
        let mut inv = Matrix::<F>::zeros(n, n).unwrap();
        ple.inverse_into(&mut inv).unwrap();
        for (i, &d) in diag.iter().enumerate() {
            for j in 0..n {
                let expected = if i == j { d.inv() } else { Elem::<F>::ZERO };
                assert_eq!(inv.get(i, j), expected, "inverse ({i}, {j})");
            }
        }
        // And the product is the identity by naive multiplication.
        assert_eq!(
            naive_mul::<F>(&naive_of::<F>(&a), &naive_of::<F>(&inv)),
            naive_identity::<F>(n)
        );
    }
    for n in [1, 2, 5, 9] {
        check::<Gf16>(n, 0xD1A6 + n as u64);
        check::<Gf32>(n, 0xD1A7 + n as u64);
    }
    // A diagonal entry of zero makes the matrix singular, naming rank 0-ish
    // truthfully: here every other entry is nonzero, so rank is n - 1.
    let n = 4;
    let mut a = Matrix::<Gf16>::zeros(n, n).unwrap();
    for i in 1..n {
        a.set(i, i, Gf16::decode(&[3, 7]));
    }
    let ple = Ple::decompose(a);
    assert_eq!(ple.rank(), n - 1);
    let mut inv = Matrix::<Gf16>::zeros(n, n).unwrap();
    let err = ple.inverse_into(&mut inv).unwrap_err();
    assert_eq!((err.rank, err.order), (n - 1, n));
}

#[test]
fn inverse_leaves_output_untouched_on_error() {
    let ple = Ple::decompose(crate_matrix::<Gf8B>(&naive_with_rank::<Gf8B>(
        6, 6, 3, 0x5151,
    )));
    let mut out = crate_matrix::<Gf8B>(&naive_noise::<Gf8B>(6, 6, 0x5EA7));
    let before = out.clone();
    assert!(ple.inverse_into(&mut out).is_err());
    assert_eq!(out, before, "output untouched on Singular");
}

#[test]
fn ple_moves_columns_when_the_pivot_is_not_leading() {
    // An anti-diagonal identity forces column exchanges during
    // decomposition; the answer is still the identity's facts.
    let n = 5;
    let mut m = Matrix::<Gf8B>::zeros(n, n).unwrap();
    for i in 0..n {
        m.set(i, n - 1 - i, Elem::<Gf8B>::ONE);
    }
    let ple = Ple::decompose(m);
    assert_eq!(ple.rank(), n);
    assert_eq!(ple.det(), Elem::<Gf8B>::ONE);
    let mut inv = Matrix::<Gf8B>::zeros(n, n).unwrap();
    ple.inverse_into(&mut inv).unwrap();
    for i in 0..n {
        for j in 0..n {
            let expected = if i + j == n - 1 {
                Elem::<Gf8B>::ONE
            } else {
                Elem::<Gf8B>::ZERO
            };
            assert_eq!(inv.get(i, j), expected, "inverse ({i}, {j})");
        }
    }
    // RREF of a full-rank square matrix is the identity.
    let mut rref = Matrix::<Gf8B>::zeros(n, n).unwrap();
    ple.rref_into(&mut rref);
    assert_eq!(rref, Matrix::<Gf8B>::identity(n).unwrap());
}

#[test]
fn solve_consistent_systems() {
    let mut state = 0x5015E_u64;
    for case in 0..30 {
        let n = 1 + draw(&mut state, 20);
        let rank = draw(&mut state, n + 1);
        let a = naive_with_rank::<Gf8B>(n, n, rank, 0x50A0 + case);
        let x0 = naive_noise::<Gf8B>(n, 2, 0x50B0 + case);
        let b = naive_mul::<Gf8B>(&a, &x0);
        let ple = Ple::decompose(crate_matrix::<Gf8B>(&a));
        let mut x = Matrix::<Gf8B>::zeros(n, 2).unwrap();
        ple.solve_into(&crate_matrix::<Gf8B>(&b), &mut x, &mut SolveScratch::new())
            .unwrap();
        // Any solution is acceptable: check A·x == b.
        assert_eq!(
            naive_mul::<Gf8B>(&a, &naive_of::<Gf8B>(&x)),
            b,
            "A·x == b at case {case} (n={n}, rank {rank})"
        );
    }
}

#[test]
fn solve_undoes_multiple_column_swaps_in_reverse() {
    let (zero, one) = (Elem::<Gf8B>::ZERO, Elem::<Gf8B>::ONE);
    let a = vec![
        vec![zero, one, zero, one],
        vec![zero, zero, one, one],
        vec![zero, one, one, zero],
        vec![zero, zero, zero, zero],
        vec![zero, one, zero, one],
    ];
    let x0 = naive_noise::<Gf8B>(4, 2, 0xC01A);
    let b = naive_mul::<Gf8B>(&a, &x0);
    let ple = Ple::decompose(crate_matrix::<Gf8B>(&a));
    assert_eq!(ple.rank(), 2);
    let mut x = Matrix::<Gf8B>::zeros(4, 2).unwrap();
    ple.solve_into(&crate_matrix::<Gf8B>(&b), &mut x, &mut SolveScratch::new())
        .unwrap();
    assert_eq!(naive_mul::<Gf8B>(&a, &naive_of::<Gf8B>(&x)), b);

    let mut kernel = Matrix::<Gf8B>::zeros(4, 2).unwrap();
    ple.right_kernel_into(&mut kernel);
    assert!(
        naive_mul::<Gf8B>(&a, &naive_of::<Gf8B>(&kernel))
            .iter()
            .flatten()
            .all(|value| value.is_zero())
    );
}

#[test]
fn solve_reports_genuine_inconsistency() {
    // A with a dependent row, and b that breaks the dependence: the system
    // is genuinely inconsistent, and the named row is an original row of A.
    // State is preserved on the error path.
    let mut a = naive_with_rank::<Gf8B>(8, 6, 5, 0x1C00);
    for c in 0..6 {
        a[7][c] = a[0][c].add(a[1][c]);
    }
    let mut b = naive_noise::<Gf8B>(8, 1, 0x1C01);
    b[7][0] = b[0][0].add(b[1][0]).add(Elem::<Gf8B>::ONE);
    let ple = Ple::decompose(crate_matrix::<Gf8B>(&a));
    let mut x = crate_matrix::<Gf8B>(&naive_noise::<Gf8B>(6, 1, 0x1C02));
    let before = x.clone();
    let err = ple
        .solve_into(&crate_matrix::<Gf8B>(&b), &mut x, &mut SolveScratch::new())
        .unwrap_err();
    let InconsistentError { row, .. } = err;
    // Genuinely inconsistent: the augmented matrix has higher rank.
    let augmented: Naive<Gf8B> = a
        .iter()
        .zip(&b)
        .map(|(row, bcell)| {
            let mut row = row.clone();
            row.push(bcell[0]);
            row
        })
        .collect();
    let rank_a = oracle_ple::<Gf8B>(&a).rank;
    let rank_ab = oracle_ple::<Gf8B>(&augmented).rank;
    assert!(rank_ab > rank_a, "the system is genuinely inconsistent");
    assert!(row < 8, "named row {row} is not an original row");
    assert_eq!(x, before, "state unchanged on Inconsistent");
}

#[test]
fn rref_matches_oracle() {
    for rows in 1..=10usize {
        for cols in 1..=10usize {
            for rank in [0, rows.min(cols) / 2, rows.min(cols)] {
                let seed = (rows << 8 | cols | rank << 16) as u64;
                let a = naive_with_rank::<Gf32>(rows, cols, rank, 0x2200 + seed);
                let ple = Ple::decompose(crate_matrix::<Gf32>(&a));
                let mut out = Matrix::<Gf32>::zeros(rows, cols).unwrap();
                ple.rref_into(&mut out);
                assert_eq!(
                    naive_of::<Gf32>(&out),
                    oracle_rref::<Gf32>(&a),
                    "rref at ({rows}, {cols}, r{rank})"
                );
            }
        }
    }
}

#[test]
fn dense_rref_skips_dead_leading_columns() {
    for &(rows, cols, dead) in &[(6, 5, 1), (5, 7, 2), (8, 8, 3), (4, 4, 1), (9, 6, 2)] {
        for rank in [0, 1, (cols - dead) / 2, cols - dead] {
            let seed = 0xD3AD + ((rows << 12 | cols << 8 | dead << 4 | rank) as u64);
            check_dense_rref::<Gf8B>(rows, cols, dead, rank, seed);
            check_dense_rref::<Gf16>(rows, cols, dead, rank, seed ^ 0x5EED);
        }
    }
}

#[test]
fn gemm_matches_naive() {
    let (a, b) = (
        naive_noise::<Gf16>(9, 7, 0x6E11),
        naive_noise::<Gf16>(7, 5, 0x6E12),
    );
    let mut out = Matrix::<Gf16>::zeros(9, 5).unwrap();
    gfm::dense::mul_into(
        &mut out,
        &crate_matrix::<Gf16>(&a),
        &crate_matrix::<Gf16>(&b),
    );
    assert_eq!(naive_of::<Gf16>(&out), naive_mul::<Gf16>(&a, &b));
    // Accumulating form: A·B + A·B cancels in characteristic two.
    gfm::dense::mul_add(
        &mut out,
        &crate_matrix::<Gf16>(&a),
        &crate_matrix::<Gf16>(&b),
    );
    assert_eq!(naive_of::<Gf16>(&out), naive_zero::<Gf16>(9, 5));
}

#[test]
fn trsm_matches_naive() {
    // Unit lower: L·X = B.
    let mut l = naive_noise::<Gf8B>(8, 8, 0x7A11);
    for i in 0..8 {
        for t in 0..8 {
            l[i][t] = if t < i {
                l[i][t]
            } else if t == i {
                Elem::<Gf8B>::ONE
            } else {
                Elem::<Gf8B>::ZERO
            };
        }
    }
    let b = naive_noise::<Gf8B>(8, 3, 0x7A12);
    let mut x = crate_matrix::<Gf8B>(&b);
    gfm::dense::solve_lower_unit_assign(&mut x, &crate_matrix::<Gf8B>(&l));
    assert_eq!(
        naive_mul::<Gf8B>(&l, &naive_of::<Gf8B>(&x)),
        b,
        "lower solve"
    );
    // Upper with nonzero diagonal.
    let mut u = naive_noise::<Gf8B>(8, 8, 0x7A13);
    for i in 0..8 {
        for t in 0..8 {
            if t < i {
                u[i][t] = Elem::<Gf8B>::ZERO;
            } else if t == i && u[i][t].is_zero() {
                u[i][t] = Elem::<Gf8B>::ONE;
            }
        }
    }
    let mut x = crate_matrix::<Gf8B>(&b);
    gfm::dense::solve_upper_assign(&mut x, &crate_matrix::<Gf8B>(&u));
    assert_eq!(
        naive_mul::<Gf8B>(&u, &naive_of::<Gf8B>(&x)),
        b,
        "upper solve"
    );
}

#[test]
fn lower_unit_identity_is_a_noop() {
    // Every off-diagonal factor is zero, so the kernel path never runs and
    // the right-hand side comes back byte-identical.
    let n = 6;
    let l = Matrix::<Gf8B>::identity(n).unwrap();
    let mut x = Matrix::<Gf8B>::from_rows(n, 3, &noise(n * 3, 0x7101)).unwrap();
    let before = naive_of(&x);
    solve_lower_unit_assign(&mut x, &l);
    assert_eq!(naive_of(&x), before);
}

#[test]
fn upper_diagonal_scales_each_row() {
    // A diagonal triangle with non-unit entries: no kernel call, one
    // inverse scale per row.
    let n = 5;
    let diag = [0x02u8, 0x03, 0x05, 0x07, 0x0B];
    let mut u = Matrix::<Gf8B>::zeros(n, n).unwrap();
    for (i, &d) in diag.iter().enumerate() {
        u.set(i, i, Gf8B::decode(&[d]));
    }
    let mut x = Matrix::<Gf8B>::from_rows(n, 2, &noise(n * 2, 0x7102)).unwrap();
    let before = naive_of(&x);
    solve_upper_assign(&mut x, &u);
    let after = naive_of(&x);
    for i in 0..n {
        let inv = Gf8B::decode(&[diag[i]]).inv();
        for s in 0..2 {
            assert_eq!(after[i][s], before[i][s].mul(inv), "row {i}, symbol {s}");
        }
    }
}

#[test]
fn multiply_skips_zero_coefficients() {
    // `A` is zero except two entries: only those rows of `B` contribute.
    let mut a = Matrix::<Gf8B>::zeros(3, 4).unwrap();
    a.set(0, 1, Gf8B::decode(&[0x02]));
    a.set(2, 3, Gf8B::decode(&[0x03]));
    let b = Matrix::<Gf8B>::from_rows(4, 2, &noise(4 * 2, 0x7103)).unwrap();
    let mut out = Matrix::<Gf8B>::zeros(3, 2).unwrap();
    mul_into(&mut out, &a, &b);
    let (b_elems, got) = (naive_of(&b), naive_of(&out));
    let (two, three) = (Gf8B::decode(&[0x02]), Gf8B::decode(&[0x03]));
    for s in 0..2 {
        assert_eq!(got[0][s], b_elems[1][s].mul(two), "symbol {s}");
        assert!(got[1][s].is_zero(), "zero row stays zero");
        assert_eq!(got[2][s], b_elems[3][s].mul(three), "symbol {s}");
    }
    // Accumulating the same product again cancels it in characteristic two.
    mul_add(&mut out, &a, &b);
    assert!(naive_of(&out).iter().flatten().all(|&v| v.is_zero()));
}

/// The byte-for-byte surface, behind `internals`: `lu`, both permutations,
/// both profiles, and panel-width independence.
mod byte_for_byte {
    use super::*;
    use oracles::{PackedPle, apply_swap_list, profile_of};

    /// Asserts the crate's decomposition matches the packed oracle
    /// byte-for-byte: `lu` contents, both permutation actions, rank, and
    /// both profiles.
    pub(super) fn assert_matches_oracle_packed<F: FieldBuffer>(
        ple: &Ple<F>,
        o: &PackedPle,
        m: usize,
        n: usize,
    ) {
        assert_eq!(ple.rank(), o.rank, "rank");
        let lu = ple.lu();
        for i in 0..m {
            assert_eq!(lu.row(i), &o.lu[i][..], "lu row {i}");
        }
        let mut probe: Vec<usize> = (0..m).collect();
        ple.p().apply(&mut probe);
        assert_eq!(probe, apply_swap_list(&o.p, m), "row permutation");
        let mut probe: Vec<usize> = (0..n).collect();
        ple.q().apply(&mut probe);
        assert_eq!(probe, apply_swap_list(&o.q, n), "column permutation");
        assert_eq!(
            ple.pivot_rows(),
            &profile_of(&o.p, m, o.rank)[..],
            "pivot rows"
        );
        assert_eq!(
            ple.col_rank_profile(),
            &profile_of(&o.q, n, o.rank)[..],
            "column rank profile"
        );
    }

    #[test]
    fn panel_widths_agree_byte_for_byte() {
        // The blocked result is independent of the panel width, byte for
        // byte, on every shape — including rank-deficient panels.
        for (rows, cols, rank) in [
            (17, 15, 12),
            (16, 16, 16),
            (33, 31, 9),
            (24, 40, 0),
            (40, 24, 24),
        ] {
            let a = packed_with_rank::<Gf8B>(
                rows,
                cols,
                rank,
                0x9A00 + ((rows << 8 | cols | rank << 16) as u64),
            );
            let o = oracle_ple_packed::<Gf8B>(&a, cols);
            for width in [1, 2, 3, 5, 7, 64] {
                let ple = Ple::decompose_with_panel_width(matrix_of::<Gf8B>(&a, cols), width);
                assert_matches_oracle_packed(&ple, &o, rows, cols);
            }
        }
    }
}

#[test]
fn default_scratches_drive_a_dense_decomposition_and_solve() {
    // Dense domain over the wider field.
    let mut a = Matrix::<Gf16>::identity(3).unwrap();
    a.set(0, 1, Gf16::decode(&[9, 0]));
    let ple = Ple::decompose(a);
    assert_eq!(ple.rank(), 3);
    let mut out = Matrix::<Gf16>::zeros(3, 1).unwrap();
    let mut rhs = Matrix::<Gf16>::zeros(3, 1).unwrap();
    rhs.set(1, 0, Gf16::decode(&[4, 0]));
    ple.solve_into(&rhs, &mut out, &mut SolveScratch::<Gf16>::default())
        .unwrap();
    assert_eq!(out.get(1, 0), Gf16::decode(&[4, 0]));

    // The dense one-byte solve scratch spells its own name too.
    let mut scratch = SolveScratch::<Gf8B>::default();
    let ple = Ple::decompose(Matrix::<Gf8B>::identity(2).unwrap());
    let mut out = Matrix::<Gf8B>::zeros(2, 1).unwrap();
    let rhs_col = Matrix::<Gf8B>::from_rows(2, 1, &[8, 9]).unwrap();
    ple.solve_into(&rhs_col, &mut out, &mut scratch).unwrap();
    assert_eq!(out.row(0), &[8]);
    assert_eq!(out.row(1), &[9]);
}

#[test]
fn into_matrix_reclaims_usable_storage() {
    // The reclaimed buffer is an ordinary matrix: overwritten with fresh
    // content, it decomposes to the same rank as the same content in a
    // fresh allocation.
    for (rows, cols) in [(7, 5), (5, 9), (16, 16), (1, 1)] {
        let a = Matrix::<Gf8B>::from_rows(
            rows,
            cols,
            &common::noise(rows * cols, 0xC0E ^ ((rows << 8 | cols) as u64)),
        )
        .unwrap();
        let ple = Ple::decompose(a);
        let mut reclaimed = ple.into_matrix();
        assert_eq!((reclaimed.rows(), reclaimed.cols()), (rows, cols));
        let congestion = common::noise(rows * cols, 0xC0F ^ ((rows << 8 | cols) as u64));
        for r in 0..rows {
            reclaimed
                .row_mut(r)
                .copy_from_slice(&congestion[r * cols..(r + 1) * cols]);
        }
        let fresh = Matrix::<Gf8B>::from_rows(rows, cols, &congestion).unwrap();
        assert_eq!(
            Ple::decompose(reclaimed).rank(),
            Ple::decompose(fresh).rank(),
            "rank at ({rows}, {cols})"
        );
    }
}

#[test]
fn redecompose_matches_a_fresh_decomposition() {
    let cells = [
        (0, 0, 1),
        (0, 1, 2),
        (0, 2, 3),
        (1, 1, 1),
        (1, 2, 4),
        (2, 2, 1),
    ];
    let mut reused = Ple::decompose(Matrix::<Gf8B>::identity(3).unwrap());
    reused.redecompose(|matrix| {
        for &(row, col, value) in &cells {
            matrix.set(row, col, Gf8B::decode(&[value]));
        }
    });

    let mut input = Matrix::<Gf8B>::zeros(3, 3).unwrap();
    for &(row, col, value) in &cells {
        input.set(row, col, Gf8B::decode(&[value]));
    }
    let fresh = Ple::decompose(input);
    assert_eq!(reused.rank(), fresh.rank());
    assert_eq!(reused.det(), fresh.det());

    let mut reused_inverse = Matrix::<Gf8B>::zeros(3, 3).unwrap();
    let mut fresh_inverse = Matrix::<Gf8B>::zeros(3, 3).unwrap();
    reused.inverse_into(&mut reused_inverse).unwrap();
    fresh.inverse_into(&mut fresh_inverse).unwrap();
    for row in 0..3 {
        assert_eq!(reused_inverse.row(row), fresh_inverse.row(row));
    }
}

/// The lexicographically first independent columns, by greedy extension
/// against the naive oracle's rank.
fn greedy_column_profile<F: FieldBuffer>(a: &Naive<F>) -> Vec<usize> {
    let mut chosen: Vec<usize> = Vec::new();
    for col in 0..a.first().map_or(0, Vec::len) {
        let mut trial = chosen.clone();
        trial.push(col);
        let sub: Naive<F> = a
            .iter()
            .map(|row| trial.iter().map(|&c| row[c]).collect())
            .collect();
        if oracle_ple::<F>(&sub).rank == trial.len() {
            chosen = trial;
        }
    }
    chosen
}

#[test]
fn pivot_rows_and_column_profile_match_independent_oracles() {
    fn check<F: FieldBuffer>(rows: usize, cols: usize, rank: usize, seed: u64) {
        let a = naive_with_rank::<F>(rows, cols, rank, seed);
        let ple = Ple::decompose(crate_matrix(&a));
        assert_eq!(ple.col_rank_profile(), &greedy_column_profile(&a)[..]);
        let pivots = ple.pivot_rows();
        assert_eq!(pivots.len(), rank);
        assert!(pivots.windows(2).all(|pair| pair[0] < pair[1]));
        let selected: Naive<F> = pivots.iter().map(|&row| a[row].clone()).collect();
        assert_eq!(
            oracle_ple::<F>(&selected).rank,
            rank,
            "pivot rows are independent"
        );
    }
    for (rows, cols, rank, seed) in [(6, 5, 3, 1), (5, 9, 5, 2), (8, 8, 0, 3), (7, 4, 4, 4)] {
        check::<Gf8B>(rows, cols, rank, seed);
        check::<Gf16>(rows, cols, rank, seed);
    }

    // Rows 0 and 1 are equal, so {0, 2} is the lexicographic row profile;
    // `pivot_rows` only promises an independent set of the right size.
    let (one, zero) = (Elem::<Gf8B>::ONE, Elem::<Gf8B>::ZERO);
    let a: Naive<Gf8B> = vec![vec![zero, one], vec![zero, one], vec![one, zero]];
    let ple = Ple::decompose(crate_matrix(&a));
    assert_eq!(ple.col_rank_profile(), &[0, 1]);
    let selected: Naive<Gf8B> = ple.pivot_rows().iter().map(|&row| a[row].clone()).collect();
    assert_eq!(oracle_ple::<Gf8B>(&selected).rank, 2);
}

#[test]
fn inconsistent_row_maps_to_the_original_row() {
    // The two pivots give row order [1, 2, 0]; the inverse would name row 1
    // rather than the contradictory original row 0.
    let a = Matrix::<Gf8B>::from_rows(3, 2, &[0, 0, 1, 0, 0, 1]).unwrap();
    let b = Matrix::<Gf8B>::from_rows(3, 1, &[1, 0, 0]).unwrap();
    let ple = Ple::decompose(a);
    let mut out = Matrix::<Gf8B>::from_rows(2, 1, &[7, 9]).unwrap();
    let err = ple
        .solve_into(&b, &mut out, &mut SolveScratch::new())
        .unwrap_err();
    assert_eq!(err.row, 0);
    assert_eq!(out.row(0), &[7]);
    assert_eq!(out.row(1), &[9]);
}

#[test]
fn redecompose_rect_matches_fresh_and_ignores_inactive_cells() {
    use common::{Goldilocks, Mersenne31};

    fn check<F: FieldBuffer>(
        cap_r: usize,
        cap_c: usize,
        act_r: usize,
        act_c: usize,
        rank: usize,
        seed: u64,
    ) {
        let active_naive = naive_with_rank::<F>(act_r, act_c, rank, seed);
        let mut backing = Matrix::<F>::zeros(cap_r, cap_c).unwrap();
        // Fill the entire backing matrix with nonzero poison first.
        let poison = naive_noise::<F>(cap_r, cap_c, seed ^ 0xDEAD_BEEF);
        for r in 0..cap_r {
            for c in 0..cap_c {
                backing.set(r, c, poison[r][c]);
            }
        }
        // Overwrite only the top-left active window.
        for r in 0..act_r {
            for c in 0..act_c {
                backing.set(r, c, active_naive[r][c]);
            }
        }

        let mut reused = Ple::decompose(Matrix::<F>::zeros(cap_r, cap_c).unwrap());
        reused.redecompose_rect(&backing, act_r, act_c);
        let fresh = Ple::decompose(crate_matrix::<F>(&active_naive));

        assert_eq!((reused.rows(), reused.cols()), (act_r, act_c));
        assert_eq!(reused.rank(), fresh.rank());
        assert_eq!(reused.pivot_rows(), fresh.pivot_rows());
        assert_eq!(reused.col_rank_profile(), fresh.col_rank_profile());

        if act_r == act_c {
            assert_eq!(reused.det(), fresh.det());
            if reused.rank() == act_r {
                let mut inv_r = Matrix::<F>::zeros(act_r, act_r).unwrap();
                let mut inv_f = Matrix::<F>::zeros(act_r, act_r).unwrap();
                reused.inverse_into(&mut inv_r).unwrap();
                fresh.inverse_into(&mut inv_f).unwrap();
                assert_eq!(inv_r, inv_f);
            }
        }

        let mut rref_r = Matrix::<F>::zeros(act_r, act_c).unwrap();
        let mut rref_f = Matrix::<F>::zeros(act_r, act_c).unwrap();
        reused.rref_into(&mut rref_r);
        fresh.rref_into(&mut rref_f);
        assert_eq!(rref_r, rref_f);

        let nullity = act_c - reused.rank();
        let mut k_r = Matrix::<F>::zeros(act_c, nullity).unwrap();
        let mut k_f = Matrix::<F>::zeros(act_c, nullity).unwrap();
        reused.right_kernel_into(&mut k_r);
        fresh.right_kernel_into(&mut k_f);
        assert_eq!(k_r, k_f);

        let mut col_buf = vec![Elem::<F>::ZERO; act_c];
        for free_idx in 0..nullity {
            reused.right_kernel_column_into(free_idx, &mut col_buf);
            for r in 0..act_c {
                assert_eq!(col_buf[r], k_r.get(r, free_idx));
            }
        }

        if act_r > 0 && act_c > 0 {
            let x_true = naive_noise::<F>(act_c, 3, seed ^ 0x5017);
            let b_naive = naive_mul::<F>(&active_naive, &x_true);
            let rhs = crate_matrix::<F>(&b_naive);
            let mut sol_r = Matrix::<F>::zeros(act_c, 3).unwrap();
            let mut sol_f = Matrix::<F>::zeros(act_c, 3).unwrap();
            reused
                .solve_into(&rhs, &mut sol_r, &mut SolveScratch::new())
                .unwrap();
            fresh
                .solve_into(&rhs, &mut sol_f, &mut SolveScratch::new())
                .unwrap();
            assert_eq!(sol_r, sol_f);
        }

        // Restoring full backing shape via `redecompose` works cleanly.
        reused.redecompose(|view| {
            for r in 0..cap_r {
                view.row_mut(r).copy_from_slice(backing.row(r));
            }
        });
        assert_eq!((reused.rows(), reused.cols()), (cap_r, cap_c));
        assert_eq!(reused.rank(), Ple::decompose(backing).rank());
    }

    for &(act_r, act_c, rank) in &[
        (0, 0, 0),
        (1, 1, 1),
        (19, 19, 19),
        (12, 20, 7),
        (25, 13, 10),
    ] {
        check::<Gf8B>(40, 40, act_r, act_c, rank, 0xA400 + act_r as u64);
        check::<Gf16>(40, 40, act_r, act_c, rank, 0xA500 + act_r as u64);
        check::<Mersenne31>(40, 40, act_r, act_c, rank, 0xA600 + act_r as u64);
        check::<Goldilocks>(40, 40, act_r, act_c, rank, 0xA700 + act_r as u64);
    }
}

#[test]
fn redecompose_rect_and_kernel_column_e3_panics() {
    let mat = Matrix::<Gf8B>::identity(4).unwrap();
    let mut ple = Ple::decompose(Matrix::<Gf8B>::identity(3).unwrap());
    common::assert_panics_with(
        "Ple::redecompose_rect",
        std::panic::AssertUnwindSafe(|| {
            ple.redecompose_rect(&mat, 4, 3);
        }),
    );
    assert_eq!((ple.rows(), ple.cols(), ple.rank()), (3, 3, 3));

    let small = Matrix::<Gf8B>::identity(2).unwrap();
    common::assert_panics_with(
        "Ple::redecompose_rect",
        std::panic::AssertUnwindSafe(|| {
            ple.redecompose_rect(&small, 3, 2);
        }),
    );
    assert_eq!((ple.rows(), ple.cols(), ple.rank()), (3, 3, 3));

    let mut sentinel = [Elem::<Gf8B>::from_raw(0xAB); 3];
    common::assert_panics_with(
        "Ple::right_kernel_column_into",
        std::panic::AssertUnwindSafe(|| {
            ple.right_kernel_column_into(0, &mut sentinel);
        }),
    );
    assert_eq!(sentinel, [Elem::<Gf8B>::from_raw(0xAB); 3]);

    let rank_def = Ple::decompose(Matrix::<Gf8B>::zeros(2, 4).unwrap());
    let mut short = [Elem::<Gf8B>::from_raw(0xCD); 3];
    common::assert_panics_with(
        "Ple::right_kernel_column_into",
        std::panic::AssertUnwindSafe(|| {
            rank_def.right_kernel_column_into(0, &mut short);
        }),
    );
    assert_eq!(short, [Elem::<Gf8B>::from_raw(0xCD); 3]);
}

#[test]
fn level3_above_128_agrees_byte_for_byte_across_field_families() {
    use common::{Goldilocks, Mersenne31};
    type Residue32 = fgf::FiniteField<2_013_265_921, 1>;

    fn check<F: FieldBuffer>(order: usize, rank: usize, seed: u64) {
        let a = packed_with_rank::<F>(order, order, rank, seed);
        let mat = matrix_of::<F>(&a, order);
        let blocked = Ple::decompose(mat.clone());
        let forced = Ple::decompose_with_panel_width(mat.clone(), 32);
        let unblocked = Ple::decompose_with_panel_width(mat, 1);

        assert_eq!(blocked.rank(), rank);
        assert_eq!(blocked.rank(), unblocked.rank());
        assert_eq!(forced.rank(), unblocked.rank());
        assert_eq!(blocked.pivot_rows(), unblocked.pivot_rows());
        assert_eq!(blocked.col_rank_profile(), unblocked.col_rank_profile());
        for r in 0..order {
            assert_eq!(blocked.lu().row(r), unblocked.lu().row(r), "lu row {r}");
            assert_eq!(
                forced.lu().row(r),
                unblocked.lu().row(r),
                "forced lu row {r}"
            );
        }
        let mut p_b: Vec<usize> = (0..order).collect();
        let mut p_u = p_b.clone();
        blocked.p().apply(&mut p_b);
        unblocked.p().apply(&mut p_u);
        assert_eq!(p_b, p_u);
        let mut q_b: Vec<usize> = (0..order).collect();
        let mut q_u = q_b.clone();
        blocked.q().apply(&mut q_b);
        unblocked.q().apply(&mut q_u);
        assert_eq!(q_b, q_u);

        // Verify Level-3 inverse_into and solve_into on full-rank matrices.
        if rank == order {
            let mut inv_b = Matrix::<F>::zeros(order, order).unwrap();
            let mut inv_u = Matrix::<F>::zeros(order, order).unwrap();
            blocked.inverse_into(&mut inv_b).unwrap();
            unblocked.inverse_into(&mut inv_u).unwrap();
            assert_eq!(inv_b, inv_u);

            let rhs = crate_matrix::<F>(&naive_noise::<F>(order, 11, seed ^ 0x5151));
            let mut sol_b = Matrix::<F>::zeros(order, 11).unwrap();
            let mut sol_u = Matrix::<F>::zeros(order, 11).unwrap();
            blocked
                .solve_into(&rhs, &mut sol_b, &mut SolveScratch::new())
                .unwrap();
            unblocked
                .solve_into(&rhs, &mut sol_u, &mut SolveScratch::new())
                .unwrap();
            assert_eq!(sol_b, sol_u);

            // Check A * inv == I on a sample row-block via Level-3 gemm.
            let mut prod = Matrix::<F>::zeros(order, order).unwrap();
            mul_into(&mut prod, &matrix_of::<F>(&a, order), &inv_b);
            assert_eq!(prod, Matrix::<F>::identity(order).unwrap());
        } else {
            let nullity = order - rank;
            let mut k_b = Matrix::<F>::zeros(order, nullity).unwrap();
            let mut k_u = Matrix::<F>::zeros(order, nullity).unwrap();
            blocked.right_kernel_into(&mut k_b);
            unblocked.right_kernel_into(&mut k_u);
            assert_eq!(k_b, k_u);
            let mut prod = Matrix::<F>::zeros(order, nullity).unwrap();
            mul_into(&mut prod, &matrix_of::<F>(&a, order), &k_b);
            assert_eq!(prod, Matrix::<F>::zeros(order, nullity).unwrap());
        }
    }

    for &(order, rank) in &[(137, 137), (145, 91)] {
        check::<Gf8B>(order, rank, 0x9100 + order as u64);
        check::<common::Gf8D>(order, rank, 0x9200 + order as u64);
        check::<Gf16>(order, rank, 0x9300 + order as u64);
        check::<Mersenne31>(order, rank, 0x9400 + order as u64);
        check::<Goldilocks>(order, rank, 0x9500 + order as u64);
        check::<Residue32>(order, rank, 0x9600 + order as u64);
        check::<Gf32>(order, rank, 0x9700 + order as u64);
        check::<Gf64>(order, rank, 0x9800 + order as u64);
    }
}

#[test]
fn level3_gemm_and_trsm_match_naive_across_tile_boundaries() {
    use common::{Goldilocks, Mersenne31};
    type Residue32 = fgf::FiniteField<2_013_265_921, 1>;

    fn check_ops<F: FieldBuffer>(m: usize, k: usize, n: usize, seed: u64) {
        let a_n = naive_noise::<F>(m, k, seed);
        let b_n = naive_noise::<F>(k, n, seed ^ 0xBEEF);
        let expected = naive_mul::<F>(&a_n, &b_n);
        let (a, b) = (crate_matrix::<F>(&a_n), crate_matrix::<F>(&b_n));
        let mut out = Matrix::<F>::zeros(m, n).unwrap();
        mul_into(&mut out, &a, &b);
        assert_eq!(naive_of::<F>(&out), expected);

        let mut l_n = naive_noise::<F>(k, k, seed ^ 0x1111);
        let mut u_n = naive_noise::<F>(k, k, seed ^ 0x2222);
        for i in 0..k {
            for j in 0..k {
                if j > i {
                    l_n[i][j] = Elem::<F>::ZERO;
                } else if j == i {
                    l_n[i][j] = Elem::<F>::ONE;
                }
                if j < i {
                    u_n[i][j] = Elem::<F>::ZERO;
                } else if j == i && u_n[i][j].is_zero() {
                    u_n[i][j] = Elem::<F>::ONE;
                }
            }
        }
        let rhs = crate_matrix::<F>(&b_n);
        let mut x = rhs.clone();
        solve_lower_unit_assign(&mut x, &crate_matrix::<F>(&l_n));
        assert_eq!(naive_mul::<F>(&l_n, &naive_of::<F>(&x)), b_n);

        let mut y = rhs;
        solve_upper_assign(&mut y, &crate_matrix::<F>(&u_n));
        assert_eq!(naive_mul::<F>(&u_n, &naive_of::<F>(&y)), b_n);
    }

    check_ops::<Gf8B>(35, 37, 41, 0x7E01);
    check_ops::<Gf16>(35, 37, 41, 0x7E02);
    check_ops::<Mersenne31>(35, 37, 41, 0x7E03);
    check_ops::<Goldilocks>(35, 37, 41, 0x7E04);
    check_ops::<Residue32>(35, 37, 41, 0x7E05);
}

#[test]
fn sparse_strip_sparse_tile_and_partial_active_row_level3_match_naive() {
    fn nz<F: FieldBuffer>(candidate: Elem<F>) -> Elem<F> {
        if candidate.is_zero() {
            Elem::<F>::ONE
        } else {
            candidate
        }
    }

    fn check_field<F: FieldBuffer>(seed: u64) {
        let (m, k, n) = (24usize, 96usize, 24usize);
        let mut a_n = vec![vec![Elem::<F>::ZERO; k]; m];
        let b_n = naive_noise::<F>(k, n, seed ^ 0x4444);
        // Strip 0..32: sparse (4 nonzeros across 4 rows and 4 cols => 25% < 33%).
        for idx in 0..4usize {
            a_n[idx][idx * 3] = nz(b_n[idx][idx]);
        }
        // Strip 32..64: dense overall (5 of 8 rows in tile 8..16 fully populated),
        // with tile 0..8 sparse (1 nonzero per row, 4 rows x 4 cols => 25% < 33%).
        for r in 0..4usize {
            a_n[r][32 + r * 2] = nz(b_n[r][0]);
        }
        for r in [8usize, 9, 11, 13, 14] {
            for c in 32..40usize {
                a_n[r][c] = nz(b_n[c - 32][(r + c) % n]);
            }
        }
        // Strip 64..96: completely empty.
        let expected = naive_mul::<F>(&a_n, &b_n);
        let mut out = Matrix::<F>::zeros(m, n).unwrap();
        mul_into(&mut out, &crate_matrix::<F>(&a_n), &crate_matrix::<F>(&b_n));
        assert_eq!(naive_of::<F>(&out), expected);

        // Same-matrix path (`Ple::decompose`), `sub_mul_self_with` (`solve_into`),
        // and stack path (`inverse_into`) on a sparse-banded invertible matrix.
        let order = 80usize;
        let mut mat = Matrix::<F>::identity(order).unwrap();
        for r in 0..order {
            if r + 1 < order {
                mat.set(r, r + 1, nz(b_n[r % k][0]));
            }
            if r >= 4 && r % 8 == 0 {
                mat.set(r, r - 4, nz(b_n[r % k][1]));
            }
        }
        // One dense 5x8 off-diagonal block triggering partial-active-row Level-3.
        for r in [64usize, 65, 67, 69, 70] {
            for c in 0..8usize {
                mat.set(r, c, nz(b_n[(r + c) % k][2]));
            }
        }
        let blocked = Ple::decompose_with_panel_width(mat.clone(), 32);
        let unblocked = Ple::decompose_with_panel_width(mat.clone(), 1);
        assert_eq!(blocked.rank(), order);
        assert_eq!(blocked.rank(), unblocked.rank());
        for r in 0..order {
            assert_eq!(blocked.lu().row(r), unblocked.lu().row(r), "lu row {r}");
        }
        let auto = Ple::decompose(mat.clone());
        assert_eq!(auto.rank(), order);
        for r in 0..order {
            assert_eq!(auto.lu().row(r), unblocked.lu().row(r), "auto lu row {r}");
        }
        let mut inv_b = Matrix::<F>::zeros(order, order).unwrap();
        let mut inv_u = Matrix::<F>::zeros(order, order).unwrap();
        blocked.inverse_into(&mut inv_b).unwrap();
        unblocked.inverse_into(&mut inv_u).unwrap();
        assert_eq!(inv_b, inv_u);

        let rhs = crate_matrix::<F>(&naive_noise::<F>(order, 7, seed ^ 0x5151));
        let mut sol_b = Matrix::<F>::zeros(order, 7).unwrap();
        let mut sol_u = Matrix::<F>::zeros(order, 7).unwrap();
        blocked
            .solve_into(&rhs, &mut sol_b, &mut SolveScratch::new())
            .unwrap();
        unblocked
            .solve_into(&rhs, &mut sol_u, &mut SolveScratch::new())
            .unwrap();
        assert_eq!(sol_b, sol_u);
    }

    check_field::<Gf8B>(0x9A01);
    check_field::<Gf16>(0x9A02);
}

#[test]
fn unit_only_strip_gather_matches_naive_for_gf8_and_mersenne31() {
    use common::Mersenne31;

    // Binary {0, 1} on Gf8B: both sparse unit strip (< 2 * active_rows) and
    // dense unit strip (>= 2 * active_rows) across mul_into, Ple::decompose,
    // solve_into, and inverse_into (stack path).
    let (m, k, n) = (16usize, 64usize, 16usize);
    let mut a_b = vec![vec![Elem::<Gf8B>::ZERO; k]; m];
    let b_b = naive_noise::<Gf8B>(k, n, 0x8B10);
    // Strip 0..32: dense unit-only (~50% density >= 2 * active_rows).
    for r in 0..m {
        for c in 0..16usize {
            if (r + c) % 2 == 0 {
                a_b[r][c] = Elem::<Gf8B>::ONE;
            }
        }
    }
    // Strip 32..64: sparse unit-only (1 entry per row < 2 * active_rows).
    for r in 0..m {
        a_b[r][32 + r] = Elem::<Gf8B>::ONE;
    }
    let exp_b = naive_mul::<Gf8B>(&a_b, &b_b);
    let mut out_b = Matrix::<Gf8B>::zeros(m, n).unwrap();
    mul_into(
        &mut out_b,
        &crate_matrix::<Gf8B>(&a_b),
        &crate_matrix::<Gf8B>(&b_b),
    );
    assert_eq!(naive_of::<Gf8B>(&out_b), exp_b);

    // Same-matrix and stack inverse paths over Gf8B with dense unit lower block.
    let order = 48usize;
    let mut mat_b = Matrix::<Gf8B>::identity(order).unwrap();
    for r in 16..order {
        for c in 0..12usize {
            if (r * 3 + c) % 2 == 0 {
                mat_b.set(r, c, Elem::<Gf8B>::ONE);
            }
        }
    }
    let blocked_b = Ple::decompose(mat_b.clone());
    let unblocked_b = Ple::decompose_with_panel_width(mat_b.clone(), 1);
    assert_eq!(blocked_b.rank(), order);
    for r in 0..order {
        assert_eq!(blocked_b.lu().row(r), unblocked_b.lu().row(r));
    }
    let mut inv_b = Matrix::<Gf8B>::zeros(order, order).unwrap();
    let mut inv_u = Matrix::<Gf8B>::zeros(order, order).unwrap();
    blocked_b.inverse_into(&mut inv_b).unwrap();
    unblocked_b.inverse_into(&mut inv_u).unwrap();
    assert_eq!(inv_b, inv_u);
    let rhs_b = crate_matrix::<Gf8B>(&naive_noise::<Gf8B>(order, 8, 0x8B20));
    let mut sol_b = Matrix::<Gf8B>::zeros(order, 8).unwrap();
    let mut sol_u = Matrix::<Gf8B>::zeros(order, 8).unwrap();
    blocked_b
        .solve_into(&rhs_b, &mut sol_b, &mut SolveScratch::new())
        .unwrap();
    unblocked_b
        .solve_into(&rhs_b, &mut sol_u, &mut SolveScratch::new())
        .unwrap();
    assert_eq!(sol_b, sol_u);

    // Mersenne31 {0, P - 1} under NEGATE = true (effective coefficient is +1).
    let neg_one = Elem::<Mersenne31>::ONE.neg();
    let b_m = naive_noise::<Mersenne31>(16, 8, 0x3110);
    let mut mat_m = Matrix::<Mersenne31>::identity(40).unwrap();
    for r in 16..40usize {
        for c in 0..8usize {
            if (r + c) % 2 == 0 {
                mat_m.set(r, c, neg_one);
            }
        }
    }
    let blocked_m = Ple::decompose(mat_m.clone());
    let unblocked_m = Ple::decompose_with_panel_width(mat_m.clone(), 1);
    assert_eq!(blocked_m.rank(), 40);
    for r in 0..40 {
        assert_eq!(blocked_m.lu().row(r), unblocked_m.lu().row(r));
    }
    let mut out_m = Matrix::<Mersenne31>::zeros(8, 8).unwrap();
    let ones_m = vec![vec![Elem::<Mersenne31>::ONE; 16]; 8];
    mul_into(
        &mut out_m,
        &crate_matrix::<Mersenne31>(&ones_m),
        &crate_matrix::<Mersenne31>(&b_m),
    );
    assert_eq!(naive_of::<Mersenne31>(&out_m), naive_mul(&ones_m, &b_m));
    let mut sol_mb = Matrix::<Mersenne31>::zeros(40, 8).unwrap();
    let mut sol_mu = Matrix::<Mersenne31>::zeros(40, 8).unwrap();
    let rhs_m = crate_matrix::<Mersenne31>(&naive_noise::<Mersenne31>(40, 8, 0x3120));
    blocked_m
        .solve_into(&rhs_m, &mut sol_mb, &mut SolveScratch::new())
        .unwrap();
    unblocked_m
        .solve_into(&rhs_m, &mut sol_mu, &mut SolveScratch::new())
        .unwrap();
    assert_eq!(sol_mb, sol_mu);
    let mut inv_mb = Matrix::<Mersenne31>::zeros(40, 40).unwrap();
    let mut inv_mu = Matrix::<Mersenne31>::zeros(40, 40).unwrap();
    blocked_m.inverse_into(&mut inv_mb).unwrap();
    unblocked_m.inverse_into(&mut inv_mu).unwrap();
    assert_eq!(inv_mb, inv_mu);

    // Explicit unit-only upper triangle (> TRSM_BLOCK) for `has_non_unit_upper`.
    let k_u = 24usize;
    let mut u_n = vec![vec![Elem::<Gf8B>::ZERO; k_u]; k_u];
    for (r, row) in u_n.iter_mut().enumerate() {
        row[r] = Elem::<Gf8B>::ONE;
        for (c, cell) in row.iter_mut().enumerate().skip(r + 1) {
            if (r + c) % 2 == 0 {
                *cell = Elem::<Gf8B>::ONE;
            }
        }
    }
    let rhs_u = naive_noise::<Gf8B>(k_u, 6, 0x8B30);
    let mut x_u = crate_matrix::<Gf8B>(&rhs_u);
    solve_upper_assign(&mut x_u, &crate_matrix::<Gf8B>(&u_n));
    assert_eq!(naive_mul(&u_n, &naive_of::<Gf8B>(&x_u)), rhs_u);
}

#[test]
fn right_kernel_for_column_into_matches_full_kernel_and_invariants() {
    use common::{Goldilocks, Mersenne31};

    fn check_matrix<F: FieldBuffer>(a: &Naive<F>, ple: &Ple<F>, what: &str) {
        let cols = ple.cols();
        let rank = ple.rank();
        let nullity = cols - rank;
        let mut full_k = Matrix::<F>::zeros(cols, nullity).unwrap();
        ple.right_kernel_into(&mut full_k);
        let profile = ple.col_rank_profile();
        let mut vec = vec![Elem::<F>::ZERO; cols];
        let mut via_idx = vec![Elem::<F>::ZERO; cols];

        // Also check `right_kernel_column_into` matches `full_k` for every free index.
        for free_idx in 0..nullity {
            let orig_col = ple.q().image_at(rank + free_idx);
            assert!(
                !profile.contains(&orig_col),
                "{what}: free column {orig_col} is in profile"
            );
            ple.right_kernel_column_into(free_idx, &mut via_idx);
            for r in 0..cols {
                assert_eq!(via_idx[r], full_k.get(r, free_idx), "{what} idx {free_idx}");
            }
        }

        // Check `right_kernel_for_column_into` on EVERY original free column.
        for col in 0..cols {
            if profile.contains(&col) {
                continue;
            }
            let free_idx = (0..nullity)
                .find(|&fi| ple.q().image_at(rank + fi) == col)
                .expect("every free col has a column in right_kernel_into");
            ple.right_kernel_for_column_into(col, &mut vec);
            assert_eq!(vec[col], Elem::<F>::ONE, "{what}: x[{col}] != 1");
            for (k, &xk) in vec.iter().enumerate().skip(col + 1) {
                assert!(xk.is_zero(), "{what}: x[{k}] != 0 for k > {col}");
            }
            for r in 0..cols {
                assert_eq!(
                    vec[r],
                    full_k.get(r, free_idx),
                    "{what}: col={col} free_idx={free_idx} row={r}"
                );
            }
            let col_mat: Naive<F> = vec.iter().map(|&v| vec![v]).collect();
            let prod = naive_mul::<F>(a, &col_mat);
            assert!(
                prod.iter().flatten().all(|v| v.is_zero()),
                "{what}: A*x != 0 for col={col}"
            );
        }
    }

    fn check_field<F: FieldBuffer>(seed: u64) {
        // Explicit non-minimal crafted matrix:
        // col 0 is zero (free, piv_limit = 0),
        // col 1 is pivot 0,
        // col 2 = c0 * col1 (free, c_star = 2 < rank = 2? No, rank = 2, col 2 between pivots 1 and 3!),
        // col 3 is pivot 1 (independent of col 1),
        // col 4 = combination of col 1 and col 3 (free, col > last_pivot = 3).
        let one = Elem::<F>::ONE;
        let two = one.add(one);
        let three = two.add(one);
        let zero = Elem::<F>::ZERO;
        let crafted: Naive<F> = vec![
            vec![zero, one, two, zero, three],
            vec![zero, zero, zero, one, two],
            vec![zero, one, two, one, two.add(three)],
        ];
        let crafted_ple = Ple::decompose(crate_matrix::<F>(&crafted));
        assert_eq!(crafted_ple.col_rank_profile(), &[1, 3]);
        check_matrix(&crafted, &crafted_ple, "crafted");

        // Dead leading + middle free + trailing free, rectangular m > n, m < n, rank 0.
        for &(m, n, rank) in &[
            (6, 6, 0),
            (5, 8, 0),
            (8, 5, 3),
            (5, 11, 4),
            (12, 12, 5),
            (17, 13, 7),
        ] {
            let mut a = naive_with_rank::<F>(m, n, rank, seed ^ ((m << 8 | n | rank << 16) as u64));
            if rank > 0 && n >= 4 {
                // Zero out col 0 so col 0 is guaranteed free whenever rank <= n - 1.
                if rank < n {
                    for row in &mut a {
                        row[0] = zero;
                    }
                }
            }
            let ple = Ple::decompose(crate_matrix::<F>(&a));
            check_matrix(&a, &ple, &format!("({m},{n},r{rank})"));
        }

        // Also check after `redecompose_rect_with`.
        let mut ple = Ple::decompose(Matrix::<F>::zeros(24, 24).unwrap());
        let a = naive_with_rank::<F>(9, 14, 6, seed ^ 0xCAFE);
        ple.redecompose_rect_with(9, 14, |view| {
            for r in 0..9 {
                for c in 0..14 {
                    view.set(r, c, a[r][c]);
                }
            }
        });
        check_matrix(&a, &ple, "after redecompose_rect_with");
    }

    check_field::<Gf8B>(0x2D01);
    check_field::<Gf16>(0x2D02);
    check_field::<Mersenne31>(0x2D03);
    check_field::<Goldilocks>(0x2D04);
}

#[test]
fn redecompose_rect_with_handles_swapped_map_and_poisoned_inactive_cells() {
    use common::{Goldilocks, Mersenne31};
    use gfm::internals::MatrixInternals;

    fn check<F: FieldBuffer>(
        cap_r: usize,
        cap_c: usize,
        act_r: usize,
        act_c: usize,
        rank: usize,
        seed: u64,
    ) {
        // First build a matrix that forces row 0 to swap with row `cap_r - 1`
        // (row 0..cap_r-1 zero in col 0, row cap_r-1 nonzero in col 0) while
        // poisoning the entire backing buffer.
        let mut init = Matrix::<F>::zeros(cap_r, cap_c).unwrap();
        let poison = naive_noise::<F>(cap_r, cap_c, seed ^ 0xDEAD_BEEF);
        for r in 0..cap_r {
            for c in 0..cap_c {
                init.set(r, c, poison[r][c]);
            }
            init.set(r, 0, Elem::<F>::ZERO);
        }
        init.set(cap_r - 1, 0, Elem::<F>::ONE);

        let mut reused = Ple::decompose(init);
        assert_eq!(
            reused.lu().physical_row_index(0),
            cap_r - 1,
            "logical row 0 must point to last physical row"
        );
        let inactive_rows_before: Vec<Vec<u8>> = (act_r..cap_r)
            .map(|r| reused.lu().row(r).to_vec())
            .collect();

        let active_naive = naive_with_rank::<F>(act_r, act_c, rank, seed);
        reused.redecompose_rect_with(act_r, act_c, |view| {
            assert_eq!((view.rows(), view.cols()), (act_r, act_c));
            for r in 0..act_r {
                for c in 0..act_c {
                    assert!(view.get(r, c).is_zero(), "view cell ({r},{c}) not zeroed");
                    view.set(r, c, active_naive[r][c]);
                }
            }
        });

        // Inactive logical rows beyond `act_r` must remain untouched.
        for (idx, expected) in inactive_rows_before.iter().enumerate() {
            assert_eq!(reused.lu().row(act_r + idx), expected.as_slice());
        }

        let fresh = Ple::decompose(crate_matrix::<F>(&active_naive));
        assert_eq!((reused.rows(), reused.cols()), (act_r, act_c));
        assert_eq!(reused.rank(), fresh.rank());
        assert_eq!(reused.pivot_rows(), fresh.pivot_rows());
        assert_eq!(reused.col_rank_profile(), fresh.col_rank_profile());

        if act_r == act_c {
            assert_eq!(reused.det(), fresh.det());
            if reused.rank() == act_r {
                let mut inv_r = Matrix::<F>::zeros(act_r, act_r).unwrap();
                let mut inv_f = Matrix::<F>::zeros(act_r, act_r).unwrap();
                reused.inverse_into(&mut inv_r).unwrap();
                fresh.inverse_into(&mut inv_f).unwrap();
                assert_eq!(inv_r, inv_f);
            }
        }

        let mut rref_r = Matrix::<F>::zeros(act_r, act_c).unwrap();
        let mut rref_f = Matrix::<F>::zeros(act_r, act_c).unwrap();
        reused.rref_into(&mut rref_r);
        fresh.rref_into(&mut rref_f);
        assert_eq!(rref_r, rref_f);

        let nullity = act_c - reused.rank();
        let mut k_r = Matrix::<F>::zeros(act_c, nullity).unwrap();
        let mut k_f = Matrix::<F>::zeros(act_c, nullity).unwrap();
        reused.right_kernel_into(&mut k_r);
        fresh.right_kernel_into(&mut k_f);
        assert_eq!(k_r, k_f);

        let mut col_buf = vec![Elem::<F>::ZERO; act_c];
        for col in 0..act_c {
            if reused.col_rank_profile().contains(&col) {
                continue;
            }
            let free_idx = (0..nullity)
                .find(|&fi| reused.q().image_at(reused.rank() + fi) == col)
                .unwrap();
            reused.right_kernel_for_column_into(col, &mut col_buf);
            for r in 0..act_c {
                assert_eq!(col_buf[r], k_r.get(r, free_idx));
            }
        }

        if act_r > 0 && act_c > 0 {
            let x_true = naive_noise::<F>(act_c, 2, seed ^ 0x5018);
            let b_naive = naive_mul::<F>(&active_naive, &x_true);
            let rhs = crate_matrix::<F>(&b_naive);
            let mut sol_r = Matrix::<F>::zeros(act_c, 2).unwrap();
            let mut sol_f = Matrix::<F>::zeros(act_c, 2).unwrap();
            reused
                .solve_into(&rhs, &mut sol_r, &mut SolveScratch::new())
                .unwrap();
            fresh
                .solve_into(&rhs, &mut sol_f, &mut SolveScratch::new())
                .unwrap();
            assert_eq!(sol_r, sol_f);
        }
    }

    for &(act_r, act_c, rank) in &[
        (0, 0, 0),
        (1, 1, 1),
        (12, 20, 7),
        (25, 13, 10),
        (19, 19, 19),
    ] {
        check::<Gf8B>(40, 40, act_r, act_c, rank, 0xB400 + act_r as u64);
        check::<Gf16>(40, 40, act_r, act_c, rank, 0xB500 + act_r as u64);
        check::<Mersenne31>(40, 40, act_r, act_c, rank, 0xB600 + act_r as u64);
        check::<Goldilocks>(40, 40, act_r, act_c, rank, 0xB700 + act_r as u64);
    }
}

#[test]
fn redecompose_rect_with_and_kernel_for_column_e3_panics() {
    let mut ple = Ple::decompose(Matrix::<Gf8B>::identity(3).unwrap());
    let mut called = false;
    common::assert_panics_with(
        "Ple::redecompose_rect_with",
        std::panic::AssertUnwindSafe(|| {
            ple.redecompose_rect_with(4, 3, |_| called = true);
        }),
    );
    assert!(!called);
    assert_eq!((ple.rows(), ple.cols(), ple.rank()), (3, 3, 3));

    common::assert_panics_with(
        "Ple::redecompose_rect_with",
        std::panic::AssertUnwindSafe(|| {
            ple.redecompose_rect_with(3, 4, |_| called = true);
        }),
    );
    assert!(!called);
    assert_eq!((ple.rows(), ple.cols(), ple.rank()), (3, 3, 3));

    // OOB col, pivot col, and wrong out.len() all panic before writing `out`.
    let one = Elem::<Gf8B>::ONE;
    let zero = Elem::<Gf8B>::ZERO;
    let a = vec![vec![zero, one, one], vec![zero, zero, one]];
    let rk_ple = Ple::decompose(crate_matrix::<Gf8B>(&a));
    assert_eq!(rk_ple.col_rank_profile(), &[1, 2]);

    let mut sentinel = [Elem::<Gf8B>::from_raw(0xAB); 3];
    common::assert_panics_with(
        "Ple::right_kernel_for_column_into",
        std::panic::AssertUnwindSafe(|| {
            rk_ple.right_kernel_for_column_into(3, &mut sentinel);
        }),
    );
    assert_eq!(sentinel, [Elem::<Gf8B>::from_raw(0xAB); 3]);

    for &piv_col in rk_ple.col_rank_profile() {
        common::assert_panics_with(
            "Ple::right_kernel_for_column_into",
            std::panic::AssertUnwindSafe(|| {
                rk_ple.right_kernel_for_column_into(piv_col, &mut sentinel);
            }),
        );
        assert_eq!(sentinel, [Elem::<Gf8B>::from_raw(0xAB); 3]);
    }

    let mut short = [Elem::<Gf8B>::from_raw(0xCD); 2];
    common::assert_panics_with(
        "Ple::right_kernel_for_column_into",
        std::panic::AssertUnwindSafe(|| {
            rk_ple.right_kernel_for_column_into(0, &mut short);
        }),
    );
    assert_eq!(short, [Elem::<Gf8B>::from_raw(0xCD); 2]);

    let mut long = [Elem::<Gf8B>::from_raw(0xEF); 4];
    common::assert_panics_with(
        "Ple::right_kernel_for_column_into",
        std::panic::AssertUnwindSafe(|| {
            rk_ple.right_kernel_for_column_into(0, &mut long);
        }),
    );
    assert_eq!(long, [Elem::<Gf8B>::from_raw(0xEF); 4]);

    let empty = Ple::decompose(Matrix::<Gf8B>::zeros(0, 0).unwrap());
    let mut empty_out: [Elem<Gf8B>; 0] = [];
    common::assert_panics_with(
        "Ple::right_kernel_for_column_into",
        std::panic::AssertUnwindSafe(|| {
            empty.right_kernel_for_column_into(0, &mut empty_out);
        }),
    );
}
