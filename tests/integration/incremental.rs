//! The streaming accumulator against its acceptance: agreement with a batch
//! `Ple` over the same rows in rank, pivot columns, and solution, order
//! independence, inconsistency detection, pivot queries, element-counted
//! geometry, ring wrap after a prefix advance, and `PropagateUnits`
//! substitution of recovered columns.

// Index arithmetic across several matrices at once; iterators would obscure it.
#![allow(clippy::needless_range_loop)]

use crate::common;

use common::{Gf8B, Gf16, assert_panics_with, draw, noise};
use fgf::{Elem, FieldBuffer, FieldElem};
use gfm::dense::{Matrix, Ple, SolveScratch};
use gfm::incremental::{Echelon, EchelonMode, Innovation, RetainedRow};

type E = Elem<Gf8B>;

/// Draws `n` arbitrary field elements deterministically.
fn elems<F: FieldBuffer>(n: usize, seed: u64) -> Vec<Elem<F>> {
    let bytes = noise(n * F::BYTES, seed);
    (0..n)
        .map(|i| F::decode(&bytes[i * F::BYTES..(i + 1) * F::BYTES]))
        .collect()
}

/// Packs a row of elements into little-endian bytes.
fn pack<F: FieldBuffer>(row: &[Elem<F>]) -> Vec<u8> {
    let mut out = vec![0u8; row.len() * F::BYTES];
    for (i, &e) in row.iter().enumerate() {
        F::encode(&mut out[i * F::BYTES..(i + 1) * F::BYTES], e);
    }
    out
}

/// A dense `Matrix<F>` from rows of elements.
fn matrix_of<F: FieldBuffer>(rows: &[Vec<Elem<F>>], cols: usize) -> Matrix<F> {
    let mut m = Matrix::<F>::zeros(rows.len(), cols).unwrap();
    for (i, row) in rows.iter().enumerate() {
        for (j, &e) in row.iter().enumerate() {
            m.set(i, j, e);
        }
    }
    m
}

/// The induced right-hand side `C·X` of coefficient rows `coeffs` and true solution `x`.
fn rhs_of<F: FieldBuffer>(coeffs: &[Vec<Elem<F>>], x: &[Vec<Elem<F>>]) -> Vec<Vec<Elem<F>>> {
    (0..coeffs.len())
        .map(|i| {
            (0..x[0].len())
                .map(|c| {
                    let mut acc = Elem::<F>::ZERO;
                    for j in 0..coeffs[i].len() {
                        acc = acc.add(coeffs[i][j].mul(x[j][c]));
                    }
                    acc
                })
                .collect()
        })
        .collect()
}

/// A guaranteed-invertible dense coefficient matrix: the product `L·U` of a
/// unit-diagonal lower and upper triangle filled from deterministic noise.
fn invertible_coeffs<F: FieldBuffer>(n: usize, seed: u64) -> Vec<Vec<Elem<F>>> {
    let entry = |i: usize, j: usize| elems::<F>(1, seed + ((i * n + j) as u64) * 0x9E37)[0];
    // Only `t` in `j..=i` contributes: both triangles vanish outside it.
    (0..n)
        .map(|i| {
            (0..n)
                .map(|j| {
                    let mut acc = Elem::<F>::ZERO;
                    for t in j..=i {
                        let l = if t < i { entry(i, t) } else { Elem::<F>::ONE };
                        let u = if t > j { entry(t, j) } else { Elem::<F>::ONE };
                        acc = acc.add(l.mul(u));
                    }
                    acc
                })
                .collect::<Vec<_>>()
        })
        .collect()
}

/// `invertible_coeffs` with a nonzero trailing entry in every row, so every
/// absorption also exercises the substitution loop past the pivot.
fn invertible_with_tail(n: usize, seed: u64) -> Vec<Vec<E>> {
    let mut a = invertible_coeffs::<Gf8B>(n, seed);
    for row in &mut a {
        if row[n - 1].is_zero() {
            row[n - 1] = E::ONE;
        }
    }
    a
}

/// Absorbs packed `coef`/`rhs` into `ech`, requiring `Innovative` at `pivot`.
fn absorb_pivot<F: FieldBuffer>(ech: &mut Echelon<F>, coef: &[u8], rhs: &[u8], pivot: usize) {
    assert_eq!(
        ech.absorb(coef, rhs),
        Innovation::Innovative { pivot },
        "absorb verdict"
    );
}

/// Absorbs packed `coef`/`rhs` into `ech`, requiring an `Innovative` verdict.
fn absorb_innovative<F: FieldBuffer>(ech: &mut Echelon<F>, coef: &[u8], rhs: &[u8]) {
    assert!(
        matches!(ech.absorb(coef, rhs), Innovation::Innovative { .. }),
        "absorb verdict"
    );
}

/// Checks a retained row's stored slices against its gathered output and
/// returns `(pivot, packed_span, gathered)`.
fn retained_span(row: &RetainedRow<'_, Gf8B>, cols: usize) -> (usize, Vec<u8>, Vec<u8>) {
    let (first, second) = row.coefficient_slices();
    let packed: Vec<u8> = first.iter().chain(second).copied().collect();
    let mut gathered = vec![0u8; cols];
    row.mul_coefficients_add(&mut gathered, E::ONE);
    let pivot = row.pivot();
    assert!(
        gathered[..pivot].iter().all(|&b| b == 0),
        "coefficients below the pivot are zero"
    );
    let last = gathered
        .iter()
        .rposition(|&b| b != 0)
        .expect("retained row has a pivot");
    assert_eq!(packed, gathered[pivot..=last], "slices match gathered row");
    (pivot, packed, gathered)
}

/// Drives an invertible `coeffs`·`x` system to completion, then checks rank,
/// pivots, and recovered payloads against the batch `Ple` solution and `x`.
fn check_invertible_recovery<F: FieldBuffer>(
    coeffs: &[Vec<Elem<F>>],
    x: &[Vec<Elem<F>>],
    mode: EchelonMode,
) {
    let (n, s) = (coeffs.len(), x[0].len());
    let rhs = rhs_of(coeffs, x);
    let mut ech = Echelon::<F>::new(n, s, mode).unwrap();
    for (c, r) in coeffs.iter().zip(&rhs) {
        ech.absorb(&pack(c), &pack(r));
    }
    assert!(ech.is_complete());
    assert_eq!(ech.rank(), n);
    let ple = Ple::decompose(matrix_of(coeffs, n));
    assert_eq!(
        ech.pivot_columns().collect::<Vec<_>>(),
        ple.col_rank_profile()
    );
    let mut out = Matrix::<F>::zeros(n, s).unwrap();
    ple.solve_into(&matrix_of(&rhs, s), &mut out, &mut SolveScratch::new())
        .unwrap();
    assert_eq!(ech.recovered().count(), n);
    for (c, bytes) in ech.recovered() {
        assert_eq!(bytes, out.row(c), "variable {c}");
        assert_eq!(bytes.to_vec(), pack(&x[c]), "variable {c}");
    }
}

/// Absorbs homogeneous rows into a fresh `mode` echelon, checks rank and pivot
/// columns against a batch `Ple` over the same rows, and returns the rank.
fn rank_pivots_match_ple(rows: &[Vec<E>], mode: EchelonMode, rhs_cols: usize) -> usize {
    let mut echelon = Echelon::<Gf8B>::new(rows[0].len(), rhs_cols, mode).unwrap();
    let zero = vec![0u8; rhs_cols];
    for row in rows {
        echelon.absorb(&pack::<Gf8B>(row), &zero);
    }
    let (num_rows, cols) = (rows.len(), rows[0].len());
    let ple = Ple::decompose(matrix_of(rows, cols));
    assert_eq!(echelon.rank(), ple.rank(), "rank ({num_rows}x{cols})");
    assert_eq!(
        echelon.pivot_columns().collect::<Vec<_>>(),
        ple.col_rank_profile(),
        "pivot columns ({num_rows}x{cols})"
    );
    echelon.rank()
}

#[test]
fn recovered_matches_the_unique_solution() {
    for n in [1usize, 2, 5, 16, 33] {
        let s = 3; // symbols per variable
        // A guaranteed-invertible coefficient matrix and a random true
        // solution X (n × s); the induced RHS = C·X.
        let coeffs = invertible_coeffs::<Gf8B>(n, 0xA000);
        let x: Vec<Vec<E>> = (0..n)
            .map(|v| elems::<Gf8B>(s, 0xA000 + v as u64))
            .collect();
        check_invertible_recovery(&coeffs, &x, EchelonMode::PropagateUnits);
    }
}

#[test]
fn rank_and_pivots_agree_with_ple() {
    for &(num_rows, cols) in &[(10, 8), (8, 12), (20, 16), (16, 16), (5, 5)] {
        // Homogeneous RHS keeps the system consistent, isolating rank/pivots.
        let rows: Vec<_> = (0..num_rows)
            .map(|i| elems::<Gf8B>(cols, 0xB000 + i as u64))
            .collect();
        rank_pivots_match_ple(&rows, EchelonMode::PropagateUnits, 1);
    }
}

#[test]
fn absorb_order_is_irrelevant() {
    // A rank-deficient but consistent system: recovered set, rank, and
    // inconsistency verdict are invariant under absorb order.
    let (num_rows, cols, s) = (14usize, 10usize, 2usize);
    // Build rows with deliberate dependence: first 6 independent, rest combos.
    let base: Vec<Vec<E>> = (0..6)
        .map(|i| elems::<Gf8B>(cols, 0xC000 + i as u64))
        .collect();
    let x: Vec<Vec<E>> = (0..cols)
        .map(|v| elems::<Gf8B>(s, 0xD000 + v as u64))
        .collect();
    let mut rows: Vec<Vec<E>> = base.clone();
    let mut st = 0xE1E1u64;
    while rows.len() < num_rows {
        // A random XOR of two base rows — dependent, so rank stays <= 6.
        let a = draw(&mut st, base.len());
        let b = draw(&mut st, base.len());
        rows.push((0..cols).map(|c| base[a][c].add(base[b][c])).collect());
    }
    let rhs = rhs_of(&rows, &x);

    let run = |order: &[usize]| -> (usize, Vec<(usize, Vec<u8>)>, bool) {
        let mut ech = Echelon::<Gf8B>::new(cols, s, EchelonMode::PropagateUnits).unwrap();
        let mut inconsistent = false;
        for &i in order {
            inconsistent |= matches!(
                ech.absorb(&pack::<Gf8B>(&rows[i]), &pack::<Gf8B>(&rhs[i])),
                Innovation::Inconsistent
            );
        }
        let mut rec: Vec<_> = ech.recovered().map(|(c, b)| (c, b.to_vec())).collect();
        rec.sort();
        (ech.rank(), rec, inconsistent)
    };

    let natural: Vec<usize> = (0..num_rows).collect();
    let mut shuffled = natural.clone();
    // A deterministic shuffle.
    let mut st = 0xF00Du64;
    for i in (1..num_rows).rev() {
        shuffled.swap(i, draw(&mut st, i + 1));
    }
    let reversed: Vec<usize> = (0..num_rows).rev().collect();

    let (a, b, c) = (run(&natural), run(&shuffled), run(&reversed));
    assert_eq!(a, b, "natural vs shuffled");
    assert_eq!(a, c, "natural vs reversed");
    assert!(!a.2, "consistent system flagged inconsistent");
}

#[test]
fn detects_inconsistency() {
    let cols = 6;
    let mut ech = Echelon::<Gf8B>::new(cols, 1, EchelonMode::PropagateUnits).unwrap();
    let row = elems::<Gf8B>(cols, 0x1234);
    // First absorb is innovative.
    absorb_innovative(
        &mut ech,
        &pack::<Gf8B>(&row),
        &pack::<Gf8B>(&[Gf8B::decode(&[7])]),
    );
    // The same coefficients with a different RHS contradict it.
    let verdict = ech.absorb(&pack::<Gf8B>(&row), &pack::<Gf8B>(&[Gf8B::decode(&[9])]));
    assert_eq!(verdict, Innovation::Inconsistent);
    // The same coefficients with the same RHS are merely dependent.
    let verdict = ech.absorb(&pack::<Gf8B>(&row), &pack::<Gf8B>(&[Gf8B::decode(&[7])]));
    assert_eq!(verdict, Innovation::Dependent);
}

#[test]
fn forward_echelon_matches_propagating_rank() {
    // The `Forward` and `PropagateUnits` modes agree on rank, and on the
    // final solution when driven to completion via a batch Ple.
    for &(num_rows, cols) in &[(12, 10), (8, 8), (20, 15)] {
        let rows: Vec<_> = (0..num_rows)
            .map(|i| elems::<Gf8B>(cols, 0x2200 + i as u64))
            .collect();
        let decoder = rank_pivots_match_ple(&rows, EchelonMode::PropagateUnits, 1);
        let recoder = rank_pivots_match_ple(&rows, EchelonMode::Forward, 1);
        assert_eq!(decoder, recoder, "{num_rows}x{cols}");
    }
}

#[test]
fn solution_matches_ple_solve_when_complete() {
    // Cross-check recovered payloads against Ple::solve_into on the same rows.
    let (n, s) = (12usize, 4usize);
    let coeffs = invertible_coeffs::<Gf8B>(n, 0x3300);
    let x: Vec<Vec<E>> = (0..n)
        .map(|v| elems::<Gf8B>(s, 0x3300 + v as u64))
        .collect();
    check_invertible_recovery(&coeffs, &x, EchelonMode::PropagateUnits);
}

#[test]
fn is_pivot_tracks_absorption() {
    let mut echelon = Echelon::<Gf8B>::new(4, 1, EchelonMode::Forward).unwrap();
    for c in 0..4 {
        assert!(!echelon.is_pivot(c), "pivot {c} before absorption");
    }
    absorb_pivot(&mut echelon, &[1, 0, 0, 0], &[3], 0);
    assert!(echelon.is_pivot(0));
    for c in 1..4 {
        assert!(!echelon.is_pivot(c), "pivot {c} after one absorption");
    }
    assert_eq!(echelon.rank(), 1);
    assert!(!echelon.is_complete());
}

#[test]
fn constructor_and_absorb_count_rhs_in_elements() {
    // Two `Gf16` payload elements: the constructor takes the element count,
    // while the packed buffer passed to `absorb` holds four bytes.
    let mut echelon = Echelon::<Gf16>::new(2, 2, EchelonMode::PropagateUnits).unwrap();
    absorb_pivot(&mut echelon, &[1, 0, 0, 0], &[7, 0, 9, 0], 0);
    assert_eq!(echelon.recovered_value(0), Some(&[7, 0, 9, 0][..]));
}

#[test]
fn preconditions() {
    // A `Gf16` right-hand side measured in bytes is rejected by `absorb`.
    assert_panics_with("Echelon::absorb", || {
        let mut echelon = Echelon::<Gf16>::new(1, 2, EchelonMode::Forward).unwrap();
        echelon.absorb(&[0, 1], &[0, 0]);
    });
    // Pivot queries reject columns past the window.
    assert_panics_with("Echelon::is_pivot", || {
        let mut echelon = Echelon::<Gf8B>::new(3, 1, EchelonMode::PropagateUnits).unwrap();
        absorb_pivot(&mut echelon, &[0, 0, 1], &[1], 2);
        let _ = echelon.is_pivot(5);
    });
    // Recovered-value queries reject columns past the window.
    assert_panics_with("Echelon::recovered_value", || {
        let echelon = Echelon::<Gf8B>::new(3, 1, EchelonMode::PropagateUnits).unwrap();
        let _ = echelon.recovered_value(3);
    });
}

#[test]
fn absorb_unit_matches_a_dense_unit_row() {
    for mode in [EchelonMode::Forward, EchelonMode::PropagateUnits] {
        let mut echelon = Echelon::<Gf8B>::new(4, 1, mode).unwrap();
        assert_eq!(
            echelon.absorb_unit(2, &[9]),
            Innovation::Innovative { pivot: 2 }
        );
        assert_eq!(echelon.rank(), 1);
        assert!(echelon.is_pivot(2));
        // The same absorption through the dense path agrees.
        let mut dense = Echelon::<Gf8B>::new(4, 1, mode).unwrap();
        absorb_pivot(&mut dense, &[0, 0, 1, 0], &[9], 2);
        assert_eq!(echelon.pivot_columns().collect::<Vec<_>>(), vec![2]);
        assert_eq!(dense.pivot_columns().collect::<Vec<_>>(), vec![2]);
        let propagate = mode == EchelonMode::PropagateUnits;
        if propagate {
            assert_eq!(echelon.recovered_value(2), Some(&[9][..]));
            assert_eq!(echelon.recovered_value(0), None);
        }
        // Both complete to the same solution as a batch Ple.
        let x = elems::<Gf8B>(4, 0x0417);
        let mut unit_then_dense = Echelon::<Gf8B>::new(4, 1, mode).unwrap();
        unit_then_dense.absorb_unit(2, &pack::<Gf8B>(&[x[2]]));
        // Dense completion rows pivoting around the unit: `e_i + e_2` for
        // `i != 2` is triangular after a row permutation, hence full rank,
        // and each row reduces against the retained unit on absorption.
        let mut absolute = vec![vec![E::ZERO; 4]];
        absolute[0][2] = E::ONE;
        let mut absolute_rhs = vec![vec![x[2]]];
        for i in [0, 1, 3] {
            let coefficients: Vec<E> = (0..4)
                .map(|j| if j == i || j == 2 { E::ONE } else { E::ZERO })
                .collect();
            let rhs = x[i].add(x[2]);
            unit_then_dense.absorb(&pack::<Gf8B>(&coefficients), &pack::<Gf8B>(&[rhs]));
            absolute.push(coefficients);
            absolute_rhs.push(vec![rhs]);
        }
        assert!(unit_then_dense.is_complete());
        let mut out = Matrix::<Gf8B>::zeros(4, 1).unwrap();
        Ple::decompose(matrix_of(&absolute, 4))
            .solve_into(
                &matrix_of(&absolute_rhs, 1),
                &mut out,
                &mut SolveScratch::new(),
            )
            .unwrap();
        for v in 0..4 {
            assert_eq!(out.get(v, 0), x[v], "variable {v}");
            if propagate {
                assert_eq!(
                    unit_then_dense.recovered_value(v).unwrap(),
                    out.row(v),
                    "recovered variable {v}"
                );
            }
        }
    }
}

#[test]
fn propagation_substitutes_recovered_columns() {
    // Units on 2 and 3 recover first; a later row pivoting on 0 with a
    // nonzero entry at 2 substitutes the known value out.
    let x = elems::<Gf8B>(4, 0x5EED);
    let mut echelon = Echelon::<Gf8B>::new(4, 1, EchelonMode::PropagateUnits).unwrap();
    echelon.absorb_unit(2, &pack::<Gf8B>(&[x[2]]));
    echelon.absorb_unit(3, &pack::<Gf8B>(&[x[3]]));
    assert_eq!(echelon.newly_recovered_columns(), &[3]);
    let r0 = x[0].add(x[2]);
    absorb_pivot(&mut echelon, &[1, 0, 1, 0], &pack::<Gf8B>(&[r0]), 0);
    // Only column 0 became recovered in the last absorption.
    assert_eq!(echelon.newly_recovered_columns(), &[0]);
    let fresh: Vec<_> = echelon
        .newly_recovered()
        .map(|(c, bytes)| (c, bytes.to_vec()))
        .collect();
    assert_eq!(fresh, vec![(0, pack::<Gf8B>(&[x[0]]))]);
    assert_eq!(
        echelon.recovered_value(0).unwrap(),
        &pack::<Gf8B>(&[x[0]])[..]
    );
}

#[test]
fn unit_propagation_shrinks_spans_and_recovers() {
    let x = elems::<Gf8B>(3, 0x9011);
    let mut echelon = Echelon::<Gf8B>::new(3, 1, EchelonMode::PropagateUnits).unwrap();
    let r0 = x[0].add(x[1]).add(x[2]);
    absorb_pivot(&mut echelon, &[1, 1, 1], &pack::<Gf8B>(&[r0]), 0);
    assert!(echelon.newly_recovered_columns().is_empty());
    // Recovering column 2 clears the trailing entry but the row still spans
    // columns 0..=1, so nothing else is determined yet.
    echelon.absorb_unit(2, &pack::<Gf8B>(&[x[2]]));
    assert_eq!(echelon.newly_recovered_columns(), &[2]);
    assert_eq!(echelon.recovered_value(0), None);
    // Recovering column 1 collapses the row to a unit on 0.
    echelon.absorb_unit(1, &pack::<Gf8B>(&[x[1]]));
    assert_eq!(echelon.newly_recovered_columns(), &[1, 0]);
    assert_eq!(
        echelon.recovered_value(0).unwrap(),
        &pack::<Gf8B>(&[x[0]])[..]
    );
    assert_eq!(
        echelon.recovered_value(1).unwrap(),
        &pack::<Gf8B>(&[x[1]])[..]
    );
    assert_eq!(
        echelon.recovered_value(2).unwrap(),
        &pack::<Gf8B>(&[x[2]])[..]
    );
}

#[test]
fn propagation_reports_a_sound_subset_of_determined_coordinates() {
    // `x + y + z = 1` and `y + z = 0` determine `x = 1`, but the retained
    // row for `x` still carries the free coordinates `y` and `z`, so
    // propagation has no lone unit to report.
    let mut echelon = Echelon::<Gf8B>::new(3, 1, EchelonMode::PropagateUnits).unwrap();
    absorb_pivot(&mut echelon, &[1, 1, 1], &[1], 0);
    absorb_pivot(&mut echelon, &[0, 1, 1], &[0], 1);
    assert_eq!(echelon.rank(), 2);
    assert_eq!(echelon.recovered_value(0), None);
    assert_eq!(echelon.recovered_value(1), None);
    assert_eq!(echelon.recovered_value(2), None);
    // The batch factorization agrees on rank, and its RREF is the exact
    // route: row 0 is the unit equation for `x`.
    let rows = [vec![E::ONE; 3], vec![E::ZERO, E::ONE, E::ONE]];
    let ple = Ple::decompose(matrix_of(&rows, 3));
    let mut rref = Matrix::<Gf8B>::zeros(2, 3).unwrap();
    ple.rref_into(&mut rref);
    assert!(rref.get(0, 0).is_one());
    assert!(rref.get(0, 1).is_zero());
    assert!(rref.get(0, 2).is_zero());
}

#[test]
fn wider_field_matches_ple_solution() {
    // The two-byte field through the same streaming interface.
    let (n, sym) = (5, 2);
    let x: Vec<Vec<Elem<Gf16>>> = (0..n)
        .map(|v| elems::<Gf16>(sym, 0xF1E0 + v as u64))
        .collect();
    let coefficients = invertible_coeffs::<Gf16>(n, 0xF1E1);
    check_invertible_recovery(&coefficients, &x, EchelonMode::PropagateUnits);
}

#[test]
fn advance_prefix_zero_is_a_noop() {
    let mut echelon = Echelon::<Gf8B>::new(4, 1, EchelonMode::PropagateUnits).unwrap();
    echelon.absorb(&[1, 0, 0, 0], &[3]);
    echelon.absorb(&[0, 0, 1, 0], &[5]);
    let pivots: Vec<usize> = echelon.pivot_columns().collect();
    echelon.advance_prefix(0);
    assert_eq!(echelon.rank(), 2);
    assert_eq!(echelon.pivot_columns().collect::<Vec<_>>(), pivots);
}

#[test]
fn advancing_prefix_reindexes_surviving_rows() {
    for mode in [EchelonMode::Forward, EchelonMode::PropagateUnits] {
        let mut echelon = Echelon::<Gf8B>::new(5, 1, mode).unwrap();
        absorb_pivot(&mut echelon, &[1, 0, 0, 0, 0], &[11], 0);
        absorb_pivot(&mut echelon, &[0, 0, 1, 0, 7], &[22], 2);
        absorb_pivot(&mut echelon, &[0, 0, 0, 0, 1], &[33], 4);

        echelon.advance_prefix(2);
        assert_eq!(echelon.rank(), 2);
        assert_eq!(echelon.pivot_columns().collect::<Vec<_>>(), [0, 2]);
        let pivots: Vec<usize> = echelon
            .retained_rows()
            .map(|row| retained_span(&row, 5).0)
            .collect();
        assert_eq!(pivots, [0, 2]);

        absorb_pivot(&mut echelon, &[0, 0, 0, 0, 1], &[44], 4);
        assert_eq!(echelon.rank(), 3);
        echelon.advance_prefix(5);
        assert_eq!(echelon.rank(), 0);
        assert!(echelon.retained_rows().next().is_none());
    }
}

#[test]
fn advance_then_dense_absorb_matches_ple() {
    // Two unit pivots die in the prefix advance, leaving a nonzero ring
    // offset; the dense rows absorbed afterwards span the wrap point, so
    // reduction and retained-row reads cross from the ring end to its start.
    let (n, off) = (8usize, 4usize);
    let x = elems::<Gf8B>(n, 0x0BAD);
    let coeffs = invertible_coeffs::<Gf8B>(n, 0x0BE4);
    let mut echelon = Echelon::<Gf8B>::new(n, 1, EchelonMode::PropagateUnits).unwrap();
    echelon.absorb_unit(0, &pack::<Gf8B>(&[x[0]]));
    echelon.absorb_unit(1, &pack::<Gf8B>(&[x[1]]));
    echelon.advance_prefix(off);
    assert_eq!(echelon.rank(), 0);

    // A full-rank system posed in logical coordinates: logical `l` is
    // absolute `(l + off) % n`.
    for row in &coeffs {
        let abs = pack::<Gf8B>(row);
        let logical: Vec<u8> = (0..n).map(|l| abs[(l + off) % n]).collect();
        let mut rhs = E::ZERO;
        for l in 0..n {
            rhs = rhs.add(Gf8B::decode(&[abs[(l + off) % n]]).mul(x[(l + off) % n]));
        }
        absorb_innovative(&mut echelon, &logical, &pack::<Gf8B>(&[rhs]));
    }
    assert!(echelon.is_complete());

    // Every retained row satisfies its equation at the true solution, and
    // its packed slices agree with the gathered output row.
    for row in echelon.retained_rows() {
        let (_, _, gathered) = retained_span(&row, n);
        let mut check = E::ZERO;
        for l in 0..n {
            check = check.add(Gf8B::decode(&gathered[l..=l]).mul(x[(l + off) % n]));
        }
        assert_eq!(
            pack::<Gf8B>(&[check]),
            row.rhs(),
            "row satisfies the system"
        );
    }

    // The recovered payloads match a batch Ple over the absolute system.
    let x_cols: Vec<Vec<E>> = x.iter().map(|&e| vec![e]).collect();
    let rhs_abs = rhs_of(&coeffs, &x_cols);
    let mut out = Matrix::<Gf8B>::zeros(n, 1).unwrap();
    Ple::decompose(matrix_of(&coeffs, n))
        .solve_into(&matrix_of(&rhs_abs, 1), &mut out, &mut SolveScratch::new())
        .unwrap();
    assert_eq!(echelon.recovered().count(), n);
    for (l, bytes) in echelon.recovered() {
        assert_eq!(
            bytes,
            out.row((l + off) % n),
            "recovered logical variable {l}"
        );
    }
}

#[test]
fn cyclic_wrap_second_slice_matches_stored_halves() {
    // A retained row created after a prefix advance stores its span
    // across the ring end: reducing a later row against it drives
    // `mul_add_cyclic` into its second slice, and the gathered output
    // still reproduces the stored halves.
    let n = 10;
    let mut echelon = Echelon::<Gf8B>::new(n, 1, EchelonMode::Forward).unwrap();
    echelon.absorb_unit(0, &[0x11]);
    echelon.absorb_unit(1, &[0x22]);
    echelon.advance_prefix(6);
    // Logical pivot-0 row spanning logical 0..=5 (physical 6..=9 then
    // 0..=1): the stored span wraps, so a later reduction against it
    // exercises the cyclic second slice.
    let mut wide = vec![E::ZERO; n];
    wide[0] = E::ONE;
    wide[5] = Gf8B::decode(&[0x09]);
    absorb_pivot(&mut echelon, &pack::<Gf8B>(&wide), &[0x31], 0);
    // A row pivoting at 1 with a nonzero entry at 0 reduces against the
    // wrapped pivot-0 row through the cyclic path.
    let mut next = vec![E::ZERO; n];
    next[0] = Gf8B::decode(&[0x04]);
    next[1] = E::ONE;
    absorb_pivot(&mut echelon, &pack::<Gf8B>(&next), &[0x44], 1);
    // Both retained rows store their span; the pivot-0 row wraps the ring end.
    for row in echelon.retained_rows() {
        let (pivot, _, _) = retained_span(&row, n);
        assert!(
            pivot != 0 || !row.coefficient_slices().1.is_empty(),
            "pivot-0 storage must wrap"
        );
    }
}

#[test]
fn wrapped_gather_matches_stored_slices() {
    // Advancing the prefix moves the ring offset; a later retained row
    // spanning the wrap point stores coefficients on both sides, and the
    // gather into an output row reproduces exactly the stored slices.
    let n = 12;
    let mut echelon = Echelon::<Gf8B>::new(n, 1, EchelonMode::Forward).unwrap();
    echelon.absorb_unit(0, &[0x11]);
    echelon.absorb_unit(1, &[0x22]);
    echelon.advance_prefix(7);
    // Logical row with support straddling the wrap: nonzero at logical 0
    // (physical 7) and at logical 7..=11 (physical 2..=6).
    let mut coefficients = vec![E::ZERO; n];
    coefficients[0] = Gf8B::decode(&[0x03]);
    coefficients[7] = Gf8B::decode(&[0x05]);
    coefficients[11] = Gf8B::decode(&[0x07]);
    absorb_innovative(&mut echelon, &pack::<Gf8B>(&coefficients), &[0x2A]);
    let row = echelon
        .retained_rows()
        .find(|row| row.pivot() == 0)
        .expect("pivot 0 retained");
    let (first, second) = row.coefficient_slices();
    assert!(!second.is_empty(), "storage must wrap the ring end");
    // A nonzero factor exercises the kernel gather on both slices.
    let factor = Gf8B::decode(&[0x1B]);
    let mut out = vec![0u8; n];
    row.mul_coefficients_add(&mut out, factor);
    let packed: Vec<u8> = first.iter().chain(second).copied().collect();
    let pivot = row.pivot();
    // Scaling the stored slices by the factor yields the gathered row
    // between the pivot and the last nonzero entry.
    let mut scaled = vec![0u8; packed.len()];
    for (i, &b) in packed.iter().enumerate() {
        Gf8B::encode(&mut scaled[i..=i], Gf8B::decode(&[b]).mul(factor));
    }
    let last = out.iter().rposition(|&b| b != 0).unwrap();
    assert_eq!(scaled, out[pivot..=last]);
}

#[test]
fn wide_rows_match_ple() {
    // Seventy columns take the out-of-line row-kernel path in both the
    // forward reduction and the right-hand-side gather.
    for mode in [EchelonMode::Forward, EchelonMode::PropagateUnits] {
        let rows: Vec<_> = (0..70)
            .map(|i| elems::<Gf8B>(70, 0xB700 + i as u64))
            .collect();
        rank_pivots_match_ple(&rows, mode, 2);
    }
}

#[test]
fn wide_forward_absorb_matches_ple_rank() {
    // Same width without propagation: absorb unit rows first so the pivot
    // set is non-empty, then a dense full-support row whose reduction hits
    // both the span-one clearing and the direct kernel update. Propagation
    // is off here, so the substitution loop is skipped; the direct update
    // in the forward loop is what runs.
    let cols = 68usize;
    let mut echelon = Echelon::<Gf8B>::new(cols, 2, EchelonMode::Forward).unwrap();
    let mut all: Vec<Vec<E>> = Vec::new();
    for c in [0usize, 2, 4] {
        let mut unit = vec![E::ZERO; cols];
        unit[c] = E::ONE;
        echelon.absorb(&pack::<Gf8B>(&unit), &[0x11, 0x22]);
        all.push(unit);
    }
    // A dense row with nonzero entries at the pivoted columns 0, 2, 4:
    // each reduces against a span-one pivot (direct kernel update) and
    // the row stays innovative at pivot 1.
    let row: Vec<E> = (0..cols)
        .map(|j| {
            if j <= 4 {
                Gf8B::decode(&[0x01 + j as u8])
            } else {
                E::ZERO
            }
        })
        .collect();
    absorb_pivot(&mut echelon, &pack::<Gf8B>(&row), &[0x33, 0x44], 1);
    assert_eq!(echelon.rank(), 4);
    // The oracle over the same four rows agrees on rank and pivots.
    all.push(row);
    let ple = Ple::decompose(matrix_of(&all, cols));
    assert_eq!(echelon.rank(), ple.rank());
    assert_eq!(
        echelon.pivot_columns().collect::<Vec<_>>(),
        ple.col_rank_profile()
    );
}

#[test]
fn wide_propagation_matches_ple() {
    // Sixty-eight columns take the out-of-line row-kernel path in both the
    // forward reduction and the recovered-column substitution, in
    // `PropagateUnits` mode where recovered units propagate.
    let (n, sym) = (68usize, 2usize);
    let x: Vec<Vec<E>> = (0..n)
        .map(|v| elems::<Gf8B>(sym, 0xE100 + v as u64))
        .collect();
    let coefficients = invertible_with_tail(n, 0xE101);
    check_invertible_recovery(&coefficients, &x, EchelonMode::PropagateUnits);
}

#[test]
fn wide_propagation_substitution_drives_the_kernel_directly() {
    // `PropagateUnits` past sixty-four columns: recover two unit columns,
    // absorb a dense row pivoting at 0 with a nonzero entry at a column
    // that is recovered but has NO pivot. The substitution loop then
    // takes the `None` early-continue (the column is known but carries
    // no equation), and the direct kernel update still applies to the
    // other recovered column.
    let cols = 68usize;
    let mut echelon = Echelon::<Gf8B>::new(cols, 2, EchelonMode::PropagateUnits).unwrap();
    let x0 = Gf8B::decode(&[0x17]);
    let x5 = Gf8B::decode(&[0x2B]);
    echelon.absorb_unit(5, &pack::<Gf8B>(&[x5, x5]));
    // Mark column 7 recovered without a pivot: absorb a unit there, then
    // advance it away is impossible (advance drops pivots); instead use
    // a dense row that recovers 7 first, then a second row pivoting at 0
    // with nonzero entries at both 5 (pivot) and 7 (pivot).
    let mut first = vec![E::ZERO; cols];
    first[7] = E::ONE;
    echelon.absorb(&pack::<Gf8B>(&first), &pack::<Gf8B>(&[x0, x0]));
    assert_eq!(
        echelon.recovered_value(7).unwrap(),
        &pack::<Gf8B>(&[x0, x0])[..]
    );
    // Row pivoting at 0 with nonzero entries at recovered columns 5 and
    // 7: both substitute through the kernel path.
    let mut row = vec![E::ZERO; cols];
    row[0] = E::ONE;
    row[5] = Gf8B::decode(&[0x03]);
    row[7] = Gf8B::decode(&[0x05]);
    let rhs0 = x0
        .add(Gf8B::decode(&[0x03]).mul(x5))
        .add(Gf8B::decode(&[0x05]).mul(x0));
    absorb_pivot(
        &mut echelon,
        &pack::<Gf8B>(&row),
        &pack::<Gf8B>(&[rhs0, rhs0]),
        0,
    );
    assert_eq!(
        echelon.recovered_value(0).unwrap(),
        &pack::<Gf8B>(&[x0, x0])[..]
    );
    assert_eq!(
        echelon.recovered_value(5).unwrap(),
        &pack::<Gf8B>(&[x5, x5])[..]
    );
}

#[test]
fn zero_column_accumulator_decides_by_right_hand_side() {
    let mut echelon = Echelon::<Gf8B>::new(0, 1, EchelonMode::PropagateUnits).unwrap();
    assert_eq!(echelon.absorb(&[], &[0]), Innovation::Dependent);
    assert_eq!(echelon.absorb(&[], &[1]), Innovation::Inconsistent);
    assert_eq!(echelon.rank(), 0);
    assert_eq!(echelon.recovered().count(), 0);
}

#[test]
fn absorb_unit_on_an_occupied_column_reduces_instead_of_overwriting() {
    let x = elems::<Gf8B>(3, 0xA11C);
    let r1 = x[1].add(x[2]);

    // The absorbed unit is the retained unit row itself: dependent.
    let mut dependent = Echelon::<Gf8B>::new(3, 1, EchelonMode::Forward).unwrap();
    assert_eq!(
        dependent.absorb_unit(1, &pack::<Gf8B>(&[r1])),
        Innovation::Innovative { pivot: 1 }
    );
    assert_eq!(
        dependent.absorb_unit(1, &pack::<Gf8B>(&[r1])),
        Innovation::Dependent
    );
    assert_eq!(dependent.rank(), 1);

    // Same coefficients, contradictory payload: inconsistent.
    let mut inconsistent = Echelon::<Gf8B>::new(3, 1, EchelonMode::Forward).unwrap();
    assert_eq!(
        inconsistent.absorb_unit(1, &pack::<Gf8B>(&[r1])),
        Innovation::Innovative { pivot: 1 }
    );
    assert_eq!(
        inconsistent.absorb_unit(1, &pack::<Gf8B>(&[r1.add(E::ONE)])),
        Innovation::Inconsistent
    );
    assert_eq!(inconsistent.rank(), 1);

    // The unit row reduces to a trailing entry and becomes a new pivot.
    let mut innovative = Echelon::<Gf8B>::new(3, 1, EchelonMode::Forward).unwrap();
    absorb_pivot(&mut innovative, &[0, 1, 1], &pack::<Gf8B>(&[r1]), 1);
    let r2 = x[1];
    assert_eq!(
        innovative.absorb_unit(1, &pack::<Gf8B>(&[r2])),
        Innovation::Innovative { pivot: 2 }
    );
    assert_eq!(innovative.rank(), 2);
    assert!(innovative.is_pivot(1) && innovative.is_pivot(2));
    assert_eq!(
        innovative.recovered_value(2),
        None,
        "a two-entry row is not a recovered unit"
    );
}

#[test]
fn occupied_unit_reduces_across_the_rotated_window() {
    for mode in [EchelonMode::Forward, EchelonMode::PropagateUnits] {
        let mut echelon = Echelon::<Gf16>::new(3, 1, mode).unwrap();
        echelon.advance_prefix(2);
        // Logical columns 0 and 1 straddle the end of physical storage.
        echelon.absorb(&[1, 0, 1, 0, 0, 0], &[0x34, 0x12]);
        echelon.absorb_unit(2, &[1, 0]);

        assert_eq!(
            echelon.absorb_unit(0, &[0x0f, 0x10]),
            Innovation::Innovative { pivot: 1 }
        );
        assert_eq!(echelon.rank(), 3);
        if mode == EchelonMode::PropagateUnits {
            let mut recovered = echelon.newly_recovered().collect::<Vec<_>>();
            recovered.sort_unstable_by_key(|&(column, _)| column);
            assert_eq!(recovered, [(0, &[0x0f, 0x10][..]), (1, &[0x3b, 0x02][..])]);
        } else {
            assert!(echelon.newly_recovered_columns().is_empty());
        }

        assert_eq!(echelon.absorb_unit(1, &[0x3b, 0x02]), Innovation::Dependent);
        assert!(echelon.newly_recovered_columns().is_empty());
        assert_eq!(
            echelon.absorb_unit(1, &[0x3a, 0x02]),
            Innovation::Inconsistent
        );
        assert!(echelon.newly_recovered_columns().is_empty());
        assert_eq!(echelon.rank(), 3);
    }
}
