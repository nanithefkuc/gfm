//! `bits::Ple` against its acceptance. Every dense `Ple` criterion restated
//! over `BitMatrix`, plus the cross-domain differential that is the real
//! point: the same logical matrix carried through `bits::Ple` and through
//! `dense::Ple<Gf8B>` one-bit-per-byte yields identical rank, RREF, rank
//! profiles, and kernel bases. Narrow panel windows, matrices whose leading
//! columns are dead, storage reclaimed from a finished decomposition, and
//! default scratch answer here too. Two storage layouts, two inner loops,
//! one answer.

// Index arithmetic across several matrices at once; iterators would obscure it.
#![allow(clippy::needless_range_loop)]

use crate::common;

use common::Gf8B;
use common::{draw, noise, rank_samples};

use gfm::InconsistentError;
use gfm::bits::{BitMatrix, Ple, PleScratch, SolveScratch};
use gfm::dense::{Matrix, Ple as DensePle};
use gfm::internals::{BitPleInternals, PleInternals};

/// A GF(2) matrix as plain rows of bits.
type Naive = Vec<Vec<bool>>;

/// A matrix of exactly the given rank: `L·U` with `L` unit lower `m × r` and
/// `U` unit upper `r × n`, so the leading `r × r` minors are unit triangular
/// and the product's rank is exactly `r`.
fn naive_with_rank(rows: usize, cols: usize, rank: usize, seed: u64) -> Naive {
    let mut st = seed | 1;
    let l: Naive = (0..rows)
        .map(|i| {
            (0..rank)
                .map(|j| j == i || (j < i && draw(&mut st, 2) == 1))
                .collect()
        })
        .collect();
    let u: Naive = (0..rank)
        .map(|i| {
            (0..cols)
                .map(|j| j == i || (j > i && draw(&mut st, 2) == 1))
                .collect()
        })
        .collect();
    (0..rows)
        .map(|i| {
            (0..cols)
                .map(|k| (0..rank).fold(false, |acc, j| acc ^ (l[i][j] && u[j][k])))
                .collect()
        })
        .collect()
}

/// A matrix of uniformly random bits.
fn naive_noise(rows: usize, cols: usize, seed: u64) -> Naive {
    let mut st = seed | 1;
    (0..rows)
        .map(|_| (0..cols).map(|_| draw(&mut st, 2) == 1).collect())
        .collect()
}

/// A rank-`rank` matrix with `dead` zero columns prepended: column pivoting
/// is mandatory, never incidental.
fn with_dead_leading(rows: usize, cols: usize, dead: usize, rank: usize, seed: u64) -> Naive {
    naive_with_rank(rows, cols - dead, rank, seed)
        .into_iter()
        .map(|row| vec![false; dead].into_iter().chain(row).collect())
        .collect()
}

/// Packs a naive matrix into `fgf::ops::bits` row bytes.
fn pack(a: &Naive, cols: usize) -> Vec<u8> {
    let live = cols.div_ceil(8);
    let mut out = vec![0u8; a.len() * live];
    for (r, row) in a.iter().enumerate() {
        for (c, &bit) in row.iter().enumerate() {
            if bit {
                out[r * live + c / 8] |= 1 << (c % 8);
            }
        }
    }
    out
}

/// Builds a `BitMatrix` from a naive matrix.
fn bit_matrix(a: &Naive, cols: usize) -> BitMatrix {
    BitMatrix::from_rows(a.len(), cols, &pack(a, cols)).unwrap()
}

/// Builds the one-bit-per-byte `Gf8B` twin.
fn dense_matrix(a: &Naive, cols: usize) -> Matrix<Gf8B> {
    let bytes: Vec<u8> = a
        .iter()
        .flat_map(|row| row.iter().map(|&b| u8::from(b)))
        .collect();
    Matrix::<Gf8B>::from_rows(a.len(), cols, &bytes).unwrap()
}

/// Reads a `BitMatrix` back into naive rows.
fn naive_of(m: &BitMatrix) -> Naive {
    (0..m.rows())
        .map(|r| (0..m.cols()).map(|c| m.get(r, c)).collect())
        .collect()
}

/// Naive GF(2) product.
fn naive_mul(a: &Naive, b: &Naive) -> Naive {
    let n = b.first().map_or(0, Vec::len);
    let inner = b.len();
    a.iter()
        .map(|row| {
            (0..n)
                .map(|c| (0..inner).fold(false, |acc, k| acc ^ (row[k] && b[k][c])))
                .collect()
        })
        .collect()
}

/// The `n × n` identity, naive.
fn naive_identity(n: usize) -> Naive {
    (0..n).map(|i| (0..n).map(|j| i == j).collect()).collect()
}

/// A `BitMatrix` of zeros, `rows × cols`.
fn zeros(rows: usize, cols: usize) -> BitMatrix {
    BitMatrix::zeros(rows, cols).unwrap()
}

/// Asserts a `BitMatrix` and its `Gf8B` twin agree bit-for-bit.
fn assert_bits_eq(bits: &BitMatrix, dense: &Matrix<Gf8B>, what: &str) {
    for i in 0..bits.rows() {
        for j in 0..bits.cols() {
            assert_eq!(bits.get(i, j), dense.get(i, j).is_one(), "{what} ({i},{j})");
        }
    }
}

/// The RREF is genuinely reduced: exactly `rank` nonzero rows, each with a
/// leading one whose column holds no other one.
fn assert_rref_reduced(rref: &Naive, rank: usize) {
    let nonzero: Vec<&Vec<bool>> = rref.iter().filter(|r| r.iter().any(|&b| b)).collect();
    assert_eq!(
        nonzero.len(),
        rank,
        "rref has the wrong number of pivot rows"
    );
    for row in &nonzero {
        let lead = row.iter().position(|&b| b).unwrap();
        let ones = rref.iter().filter(|r| r[lead]).count();
        assert_eq!(ones, 1, "pivot column {lead} is not reduced");
    }
}

/// Asserts a mutated matrix keeps the base decomposition's rank.
fn assert_rank_preserved(mutated: &Naive, cols: usize, base: usize, what: &str) {
    assert_eq!(
        Ple::decompose(bit_matrix(mutated, cols), &mut PleScratch::new()).rank(),
        base,
        "{what} changed rank"
    );
}

/// The public-surface cross-domain check: `bits::Ple` and `dense::Ple<Gf8B>`
/// on the same logical matrix agree on rank, both rank profiles, the RREF,
/// and the kernel basis — plus the independent certificates `A·kernel == 0`
/// and `rank + kernel_dim == cols`.
fn check_case(rows: usize, cols: usize, rank: usize, seed: u64) {
    let a = naive_with_rank(rows, cols, rank, seed);
    let bits = Ple::decompose(bit_matrix(&a, cols), &mut PleScratch::new());
    let dense = DensePle::decompose(dense_matrix(&a, cols));

    assert_eq!(bits.rank(), rank, "constructed rank");
    assert_eq!(bits.rank(), dense.rank(), "rank vs dense");
    assert_eq!(bits.pivot_rows(), dense.pivot_rows(), "pivot rows");
    assert_eq!(
        bits.col_rank_profile(),
        dense.col_rank_profile(),
        "column rank profile"
    );

    // RREF agrees bit-for-bit with the dense domain and is genuinely reduced.
    let mut r_bits = zeros(rows, cols);
    bits.rref_into(&mut r_bits);
    let mut r_dense = Matrix::<Gf8B>::zeros(rows, cols).unwrap();
    dense.rref_into(&mut r_dense);
    assert_bits_eq(&r_bits, &r_dense, "rref");
    let rref = naive_of(&r_bits);
    assert_rref_reduced(&rref, rank);

    // The RREF spans the row space of `A`: same rank when the two row sets
    // are stacked.
    let mut stacked = a.clone();
    stacked.extend(rref.iter().cloned());
    let stacked_rank = Ple::decompose(bit_matrix(&stacked, cols), &mut PleScratch::new()).rank();
    assert_eq!(stacked_rank, rank, "rref does not span the row space of A");

    // Kernel: agrees with dense, is a kernel, has the right dimension, and
    // the basis itself is independent.
    let kdim = cols - rank;
    let mut k_bits = zeros(cols, kdim);
    bits.right_kernel_into(&mut k_bits);
    let mut k_dense = Matrix::<Gf8B>::zeros(cols, kdim).unwrap();
    dense.right_kernel_into(&mut k_dense);
    assert_bits_eq(&k_bits, &k_dense, "kernel");
    let product = naive_mul(&a, &naive_of(&k_bits));
    assert!(
        product.iter().all(|row| row.iter().all(|&b| !b)),
        "A·kernel is not zero"
    );
    if kdim > 0 {
        let basis_rank = Ple::decompose(k_bits.clone(), &mut PleScratch::new()).rank();
        assert_eq!(basis_rank, kdim, "kernel basis is rank-deficient");
    }
}

#[test]
fn cross_domain_small_shapes_every_rank() {
    for m in 0..=16usize {
        for n in 0..=16usize {
            for rank in rank_samples(m, n) {
                check_case(m, n, rank, 0x1B00 ^ ((m << 8 | n | rank << 16) as u64));
            }
        }
    }
}

#[test]
fn cross_domain_rectangular_and_wide() {
    for (m, n) in [(256, 64), (64, 256), (200, 130), (130, 200), (129, 129)] {
        for rank in rank_samples(m, n) {
            check_case(m, n, rank, 0x5C00 ^ ((m << 8 | n | rank << 20) as u64));
        }
    }
}

#[test]
fn cross_domain_word_boundaries() {
    for n in [1, 63, 64, 65, 127, 128, 129] {
        for m in [1, 64, 65] {
            for rank in rank_samples(m, n) {
                check_case(m, n, rank, 0x7A00 ^ ((m << 8 | n | rank << 20) as u64));
            }
        }
    }
}

#[test]
fn rref_skips_dead_leading_columns() {
    for &(rows, cols, dead) in &[(6, 9, 1), (9, 6, 2), (8, 8, 3)] {
        let full = rows.min(cols - dead);
        for rank in [0, 1, full / 2, full] {
            let seed = 0xB17 ^ ((rows << 12 | cols << 8 | dead << 4 | rank) as u64);
            let a = with_dead_leading(rows, cols, dead, rank, seed);
            let bits = Ple::decompose(bit_matrix(&a, cols), &mut PleScratch::new());
            assert_eq!(bits.rank(), rank);
            assert!(
                bits.col_rank_profile().iter().all(|&c| c >= dead),
                "profile reaches into dead columns"
            );
            // The RREF is genuinely reduced and agrees with the dense twin.
            let mut r_bits = zeros(rows, cols);
            bits.rref_into(&mut r_bits);
            assert_rref_reduced(&naive_of(&r_bits), rank);
            let dense = DensePle::decompose(dense_matrix(&a, cols));
            let mut r_dense = Matrix::<Gf8B>::zeros(rows, cols).unwrap();
            dense.rref_into(&mut r_dense);
            assert_bits_eq(&r_bits, &r_dense, "rref");
        }
    }
}

#[test]
fn ple_moves_columns_when_the_pivot_is_not_leading() {
    // The anti-diagonal forces column exchanges, and RREF is the identity.
    let n = 5;
    let mut data = vec![0u8; n];
    for (i, byte) in data.iter_mut().enumerate() {
        *byte |= 1 << (n - 1 - i);
    }
    let a = BitMatrix::from_rows(n, n, &data).unwrap();
    let ple = Ple::decompose(a, &mut PleScratch::new());
    assert_eq!(ple.rank(), n);
    assert!(ple.det());
    let mut rref = zeros(n, n);
    ple.rref_into(&mut rref);
    assert_eq!(rref, BitMatrix::identity(n).unwrap());
}

#[test]
fn rank_is_invariant() {
    // Rank is invariant under row permutation, column permutation, and the
    // addition of one row into another.
    for (m, n) in [(20, 24), (33, 31), (64, 64), (48, 70)] {
        for rank in rank_samples(m, n) {
            let a = naive_with_rank(m, n, rank, 0x9E00 ^ ((m << 8 | n | rank << 16) as u64));
            let base = Ple::decompose(bit_matrix(&a, n), &mut PleScratch::new()).rank();
            assert_eq!(base, rank);

            let mut st = 0xC0FFEEu64 ^ (rank as u64);
            // Row swap.
            let mut b = a.clone();
            if m >= 2 {
                let (i, j) = (draw(&mut st, m), draw(&mut st, m));
                b.swap(i, j);
            }
            assert_rank_preserved(&b, n, base, "row swap");

            // Column swap.
            let mut c = a.clone();
            if n >= 2 {
                let (i, j) = (draw(&mut st, n), draw(&mut st, n));
                for row in &mut c {
                    row.swap(i, j);
                }
            }
            assert_rank_preserved(&c, n, base, "column swap");

            // Add row src into row dst.
            let mut d = a.clone();
            if m >= 2 {
                let dst = draw(&mut st, m);
                let mut src = draw(&mut st, m);
                if src == dst {
                    src = (src + 1) % m;
                }
                for k in 0..n {
                    d[dst][k] ^= d[src][k];
                }
            }
            assert_rank_preserved(&d, n, base, "row addition");
        }
    }
}

#[test]
fn det_matches_full_rank() {
    for n in [0, 1, 2, 5, 13, 64, 65] {
        for rank in rank_samples(n, n) {
            let a = naive_with_rank(n, n, rank, 0xDE00 ^ ((n | rank << 16) as u64));
            let bits = Ple::decompose(bit_matrix(&a, n), &mut PleScratch::new());
            let dense = DensePle::decompose(dense_matrix(&a, n));
            assert_eq!(bits.det(), rank == n, "det value at n={n} rank={rank}");
            assert_eq!(
                bits.det(),
                !dense.det().is_zero(),
                "det vs dense at n={n} rank={rank}"
            );
        }
    }
}

#[test]
fn inverse_round_trips() {
    for n in [1, 2, 3, 8, 33, 63, 64, 65, 100, 129] {
        let a = naive_with_rank(n, n, n, 0x11E00 ^ (n as u64));
        let ple = Ple::decompose(bit_matrix(&a, n), &mut PleScratch::new());
        let mut inv = zeros(n, n);
        ple.inverse_into(&mut inv).expect("full rank inverts");
        let inv_naive = naive_of(&inv);
        assert_eq!(
            naive_mul(&a, &inv_naive),
            naive_identity(n),
            "A·A⁻¹ != I at n={n}"
        );
        assert_eq!(
            naive_mul(&inv_naive, &a),
            naive_identity(n),
            "A⁻¹·A != I at n={n}"
        );
    }
}

#[test]
fn permutation_matrix_inverts_to_its_transpose() {
    // A reversal permutation: `U` has zeros above the diagonal wherever the
    // permutation displaces, and unit pivots throughout.
    let n = 6;
    let mut data = vec![0u8; n];
    for (i, byte) in data.iter_mut().enumerate() {
        *byte |= 1 << (n - 1 - i);
    }
    let a = BitMatrix::from_rows(n, n, &data).unwrap();
    let ple = Ple::decompose(a, &mut PleScratch::new());
    assert_eq!(ple.rank(), n);
    let mut inv = zeros(n, n);
    ple.inverse_into(&mut inv).unwrap();
    for i in 0..n {
        for j in 0..n {
            assert_eq!(inv.get(i, j), i + j == n - 1, "inverse ({i}, {j})");
        }
    }
}

#[test]
fn inverse_reports_singular_and_leaves_output_untouched() {
    for (n, rank) in [(4, 2), (8, 7), (16, 0), (33, 30)] {
        let a = naive_with_rank(n, n, rank, 0x5A5A ^ ((n | rank << 8) as u64));
        let ple = Ple::decompose(bit_matrix(&a, n), &mut PleScratch::new());
        let mut out = bit_matrix(&naive_noise(n, n, 0xABCD ^ n as u64), n);
        let before = out.clone();
        let err = ple.inverse_into(&mut out).unwrap_err();
        assert_eq!((err.rank, err.order), (rank, n));
        assert_eq!(out, before, "output mutated on Singular");
    }
}

#[test]
fn solve_consistent_systems() {
    for (m, n) in [(10, 10), (17, 12), (12, 17), (64, 64), (80, 48)] {
        for rank in rank_samples(m, n) {
            let a = naive_with_rank(m, n, rank, 0x2C00 ^ ((m << 8 | n | rank << 16) as u64));
            let nrhs = 3;
            let x = naive_noise(n, nrhs, 0x3D00 ^ ((m << 8 | n | rank << 16) as u64));
            let b = naive_mul(&a, &x);
            let ple = Ple::decompose(bit_matrix(&a, n), &mut PleScratch::new());
            let mut out = zeros(n, nrhs);
            ple.solve_into(&bit_matrix(&b, nrhs), &mut out, &mut SolveScratch::new())
                .expect("system is consistent by construction");
            // The returned x' need not equal x when rank-deficient, but must
            // satisfy A·x' == b.
            assert_eq!(
                naive_mul(&a, &naive_of(&out)),
                b,
                "A·x' != b at ({m},{n}) rank {rank}"
            );
        }
    }
}

#[test]
fn solve_reports_genuine_inconsistency() {
    // A rank-deficient system whose right-hand side lies outside the column
    // space: force a zero row on the left with a one on the right.
    let (m, n, rank) = (12, 8, 5);
    let a = naive_with_rank(m, n, rank, 0x7799);
    let ple = Ple::decompose(bit_matrix(&a, n), &mut PleScratch::new());
    // Build b as A·x, then flip one entry in a dependent (tail) row so the
    // system becomes inconsistent.
    let x = naive_noise(n, 1, 0x8801);
    let mut b = naive_mul(&a, &x);
    // A tail row of the eliminated system: the last original row is dependent
    // when rank < m. Flip its rhs bit.
    b[m - 1][0] ^= true;
    let mut out = zeros(n, 1);
    let before = out.clone();
    let err = ple
        .solve_into(&bit_matrix(&b, 1), &mut out, &mut SolveScratch::new())
        .unwrap_err();
    let InconsistentError { row, .. } = err;
    assert!(row < m, "named row {row} is not an original row");
    assert_eq!(out, before, "output mutated on Inconsistent");
}

#[test]
fn default_scratch_drives_a_decomposition_and_a_solve() {
    // `default()` scratch is not a placeholder: it carries a real
    // decomposition, its determinant, and a real solve.
    let mut b = BitMatrix::identity(3).unwrap();
    b.set(0, 1, true);
    let bit_ple = Ple::decompose(b, &mut PleScratch::default());
    assert_eq!(bit_ple.rank(), 3);
    let det = bit_ple.det();
    assert!(det);
    let mut bit_out = zeros(3, 1);
    let mut bit_rhs = zeros(3, 1);
    bit_rhs.set(2, 0, true);
    bit_ple
        .solve_into(&bit_rhs, &mut bit_out, &mut SolveScratch::default())
        .unwrap();
    assert!(bit_out.get(2, 0));
}

#[test]
fn empty_and_zero_matrices() {
    // Degenerate shapes: no panics, rank zero, empty profiles.
    for (m, n) in [(0, 0), (0, 5), (5, 0), (7, 9)] {
        let a = vec![vec![false; n]; m];
        let ple = Ple::decompose(bit_matrix(&a, n), &mut PleScratch::new());
        assert_eq!(ple.rank(), 0);
        assert!(ple.pivot_rows().is_empty());
        assert!(ple.col_rank_profile().is_empty());
        let mut r = zeros(m, n);
        ple.rref_into(&mut r);
        assert_eq!(naive_of(&r), a, "rref of zero matrix is zero");
    }
}

#[test]
fn into_matrix_reclaims_usable_storage() {
    for (rows, cols) in [(7usize, 9usize), (16, 16), (65, 33)] {
        let live = cols.div_ceil(8);
        let mut data = noise(rows * live, 0xB17 ^ ((rows << 8 | cols) as u64));
        for chunk in data.chunks_exact_mut(live) {
            if !cols.is_multiple_of(8) {
                chunk[live - 1] &= (1 << (cols % 8)) - 1;
            }
        }
        let a = BitMatrix::from_rows(rows, cols, &data).unwrap();
        let ple = Ple::decompose(a, &mut PleScratch::new());
        let mut reclaimed = ple.into_matrix();
        assert_eq!((reclaimed.rows(), reclaimed.cols()), (rows, cols));
        let mut refill = noise(rows * live, 0xB18 ^ ((rows << 8 | cols) as u64));
        for chunk in refill.chunks_exact_mut(live) {
            if !cols.is_multiple_of(8) {
                chunk[live - 1] &= (1 << (cols % 8)) - 1;
            }
        }
        let fresh = BitMatrix::from_rows(rows, cols, &refill).unwrap();
        for r in 0..rows {
            for c in 0..cols {
                let bit = refill[r * live + c / 8] & (1 << (c % 8)) != 0;
                reclaimed.set(r, c, bit);
            }
        }
        let rank_reclaimed = Ple::decompose(reclaimed, &mut PleScratch::new()).rank();
        let rank_fresh = Ple::decompose(fresh, &mut PleScratch::new()).rank();
        assert_eq!(rank_reclaimed, rank_fresh, "rank at ({rows}, {cols})");
    }
}

#[test]
fn narrow_window_reports_last_column_rank() {
    // Only the last column is nonzero: the window spans two bytes, the
    // panel is narrow, and the masked scan still finds the column.
    let (rows, cols) = (9usize, 15usize);
    let live = cols.div_ceil(8);
    let mut data = vec![0u8; rows * live];
    for r in 0..rows {
        data[r * live + (cols - 1) / 8] |= 1 << ((cols - 1) % 8);
    }
    let matrix = BitMatrix::from_rows(rows, cols, &data).unwrap();
    let ple = Ple::decompose_with_panel_width(matrix, &mut PleScratch::new(), 3);
    assert_eq!(ple.rank(), 1);
    assert_eq!(ple.col_rank_profile(), &[cols - 1]);
    assert_eq!(ple.pivot_rows(), &[0]);
}

#[test]
fn empty_window_reports_no_pivot() {
    // An all-zero matrix through a narrow panel: every window is
    // empty, the pivot search reports no pivot, and both profiles
    // are empty. A one-column window exercises the same early
    // return through the smallest possible panel width.
    let (rows, cols) = (6usize, 8usize);
    let ple = Ple::decompose_with_panel_width(zeros(rows, cols), &mut PleScratch::new(), 4);
    assert_eq!(ple.rank(), 0);
    assert!(ple.pivot_rows().is_empty());
    assert!(ple.col_rank_profile().is_empty());
    let ple = Ple::decompose_with_panel_width(zeros(rows, cols), &mut PleScratch::new(), 1);
    assert_eq!(ple.rank(), 0);
}

#[test]
fn exhausted_window_skips_past_dead_columns() {
    // Nonzero content only in column 0 with panel width 1: the first
    // window pivots there, and every later window is dead — the
    // search skips each of them and still names the right profile.
    let (rows, cols) = (5usize, 6usize);
    let live = cols.div_ceil(8);
    let mut bits = vec![0u8; rows * live];
    for r in 0..rows {
        bits[r * live] |= 1;
    }
    let matrix = BitMatrix::from_rows(rows, cols, &bits).unwrap();
    let ple = Ple::decompose_with_panel_width(matrix, &mut PleScratch::new(), 1);
    assert_eq!(ple.rank(), 1);
    assert_eq!(ple.col_rank_profile(), &[0]);
}

#[test]
fn pivot_row_coupling_still_reassembles() {
    // Pivot rows with subdiagonal bits set, narrow panel so the U12
    // triangular solve runs over a real window.
    let (rows, cols) = (10usize, 12usize);
    let mut m = zeros(rows, cols);
    for i in 0..8 {
        m.set(i, i, true);
        for j in 0..i {
            m.set(i, j, (i + j) % 2 == 0);
        }
        m.set(i, 10, true);
        m.set(i, 11, i % 2 == 0);
    }
    let ple = Ple::decompose_with_panel_width(m, &mut PleScratch::new(), 4);
    assert_eq!(ple.rank(), 8);
    // RREF preserves rank and has zeros below every pivot: the
    // pivot columns carry exactly one nonzero each.
    let mut rref = zeros(rows, cols);
    ple.rref_into(&mut rref);
    assert_eq!(
        Ple::decompose(rref.clone(), &mut PleScratch::new()).rank(),
        8
    );
    for &c in ple.col_rank_profile() {
        let weight = (0..rows).filter(|&r| rref.get(r, c)).count();
        assert_eq!(weight, 1, "pivot column {c} weight");
    }
}

/// The byte-for-byte surface, behind `internals`: `lu`, both permutation
/// actions, rank, both profiles, panel-width independence, and the
/// independent `P·L·U·Q` reassembly certificate.
mod byte_for_byte {
    use super::*;

    /// The naive reassembly `A = P⁻¹·(L·U)·Q⁻¹` from a decomposition's own
    /// `lu`, `p`, and `q` — structurally independent of the elimination.
    fn reassemble(ple: &Ple) -> Naive {
        let (m, n, r) = (ple.rows(), ple.cols(), ple.rank());
        let lu = naive_of(ple.lu());
        let mut out: Naive = (0..m)
            .map(|i| {
                (0..n)
                    .map(|c| {
                        (0..r).fold(false, |acc, t| {
                            let l = if t < i { lu[i][t] } else { t == i };
                            let u = t <= c && lu[t][c];
                            acc ^ (l && u)
                        })
                    })
                    .collect()
            })
            .collect();
        for row in &mut out {
            ple.q().apply_inv(row);
        }
        ple.p().apply_inv(&mut out);
        out
    }

    #[test]
    fn reassembly_certificate() {
        for (m, n) in [(0, 0), (17, 12), (12, 17), (64, 64), (65, 63), (128, 130)] {
            for rank in rank_samples(m, n) {
                let a = naive_with_rank(m, n, rank, 0xBEEF ^ ((m << 8 | n | rank << 16) as u64));
                let ple = Ple::decompose(bit_matrix(&a, n), &mut PleScratch::new());
                assert_eq!(reassemble(&ple), a, "P·L·U·Q != A at ({m},{n}) rank {rank}");
            }
        }
    }

    #[test]
    fn panel_widths_and_dense_agree_byte_for_byte() {
        for (m, n, rank) in [
            (17, 15, 12),
            (16, 16, 16),
            (33, 31, 9),
            (24, 40, 0),
            (40, 24, 24),
            (130, 128, 70),
        ] {
            let a = naive_with_rank(m, n, rank, 0x9A00 ^ ((m << 8 | n | rank << 16) as u64));
            let dense = DensePle::decompose(dense_matrix(&a, n));
            for width in [1, 2, 3, 7, 64, 256] {
                let bits = Ple::decompose_with_panel_width(
                    bit_matrix(&a, n),
                    &mut PleScratch::new(),
                    width,
                );
                assert_eq!(bits.rank(), dense.rank(), "rank at width {width}");
                assert_eq!(bits.pivot_rows(), dense.pivot_rows());
                assert_eq!(bits.col_rank_profile(), dense.col_rank_profile());
                // lu agrees one-bit-per-byte with the dense twin.
                assert_bits_eq(bits.lu(), dense.lu(), &format!("lu at width {width}"));
                // Both permutations act identically.
                let mut probe: Vec<usize> = (0..m).collect();
                bits.p().apply(&mut probe);
                let mut dprobe: Vec<usize> = (0..m).collect();
                dense.p().apply(&mut dprobe);
                assert_eq!(probe, dprobe, "row permutation at width {width}");
                let mut probe: Vec<usize> = (0..n).collect();
                bits.q().apply(&mut probe);
                let mut dprobe: Vec<usize> = (0..n).collect();
                dense.q().apply(&mut dprobe);
                assert_eq!(probe, dprobe, "column permutation at width {width}");
            }
        }
    }

    #[test]
    fn m4ri_and_plain_agree_byte_for_byte() {
        for (m, n, rank) in [
            (64, 64, 64),
            (129, 129, 97),
            (200, 130, 111),
            (130, 200, 73),
        ] {
            let a = naive_with_rank(m, n, rank, 0x4A00 ^ ((m << 8 | n | rank << 20) as u64));
            let plain = Ple::decompose_plain(bit_matrix(&a, n), &mut PleScratch::new());
            let table = Ple::decompose_m4ri(bit_matrix(&a, n), &mut PleScratch::new());
            assert_eq!(naive_of(plain.lu()), naive_of(table.lu()));
            assert_eq!(plain.rank(), table.rank());
            assert_eq!(plain.pivot_rows(), table.pivot_rows());
            assert_eq!(plain.col_rank_profile(), table.col_rank_profile());
            let mut plain_rows: Vec<_> = (0..m).collect();
            let mut table_rows = plain_rows.clone();
            plain.p().apply(&mut plain_rows);
            table.p().apply(&mut table_rows);
            assert_eq!(plain_rows, table_rows);
            let mut plain_cols: Vec<_> = (0..n).collect();
            let mut table_cols = plain_cols.clone();
            plain.q().apply(&mut plain_cols);
            table.q().apply(&mut table_cols);
            assert_eq!(plain_cols, table_cols);
        }
    }
}

#[test]
fn inconsistent_row_maps_to_the_original_row() {
    // The two pivots give row order [1, 2, 0]; the inverse would name row 1
    // rather than the contradictory original row 0.
    let a = BitMatrix::from_rows(3, 2, &[0b00, 0b01, 0b10]).unwrap();
    let b = BitMatrix::from_rows(3, 1, &[1, 0, 0]).unwrap();
    let ple = Ple::decompose(a, &mut PleScratch::new());
    let mut out = BitMatrix::from_rows(2, 1, &[1, 1]).unwrap();
    let err = ple
        .solve_into(&b, &mut out, &mut SolveScratch::new())
        .unwrap_err();
    assert_eq!(err.row, 0);
    assert!(out.get(0, 0) && out.get(1, 0));
}

#[test]
fn redecompose_matches_fresh_across_plain_and_multistripe_m4ri() {
    let mut scratch = PleScratch::new();
    for (m, n, rank) in [
        (0, 0, 0),
        (13, 17, 9),
        (64, 64, 64),
        (100, 120, 80),
        (200, 1153, 147),
        (205, 1027, 199),
    ] {
        let a1 = naive_with_rank(m, n, rank.min(m).min(n), 0xB670 ^ ((m << 8 | n) as u64));
        let a2 = naive_with_rank(
            m,
            n,
            (rank / 2).min(m).min(n),
            0xB671 ^ ((m << 8 | n) as u64),
        );
        let mut reused = Ple::decompose(bit_matrix(&a1, n), &mut scratch);
        let bm2 = bit_matrix(&a2, n);
        reused.redecompose(&bm2, &mut scratch);
        let fresh = Ple::decompose(bm2, &mut PleScratch::new());

        assert_eq!(reused.rank(), fresh.rank(), "rank at ({m},{n})");
        assert_eq!(reused.pivot_rows(), fresh.pivot_rows());
        assert_eq!(reused.col_rank_profile(), fresh.col_rank_profile());
        assert_eq!(naive_of(reused.lu()), naive_of(fresh.lu()));

        let mut p_r: Vec<usize> = (0..m).collect();
        let mut p_f = p_r.clone();
        reused.p().apply(&mut p_r);
        fresh.p().apply(&mut p_f);
        assert_eq!(p_r, p_f);

        let mut q_r: Vec<usize> = (0..n).collect();
        let mut q_f = q_r.clone();
        reused.q().apply(&mut q_r);
        fresh.q().apply(&mut q_f);
        assert_eq!(q_r, q_f);

        if m >= 96 {
            let plain = Ple::decompose_plain(bit_matrix(&a2, n), &mut PleScratch::new());
            assert_eq!(naive_of(reused.lu()), naive_of(plain.lu()));
            assert_eq!(reused.rank(), plain.rank());
            assert_eq!(reused.pivot_rows(), plain.pivot_rows());
            assert_eq!(reused.col_rank_profile(), plain.col_rank_profile());
        }
    }
}

#[test]
fn redecompose_shape_mismatch_panics_leaving_self_unchanged() {
    let mut scratch = PleScratch::new();
    let mut ple = Ple::decompose(BitMatrix::identity(4).unwrap(), &mut scratch);
    let wrong = BitMatrix::identity(5).unwrap();
    common::assert_panics_with(
        "bits::Ple::redecompose",
        std::panic::AssertUnwindSafe(|| {
            ple.redecompose(&wrong, &mut scratch);
        }),
    );
    assert_eq!((ple.rows(), ple.cols(), ple.rank()), (4, 4, 4));
}

#[test]
fn wide_rowwise_right_kernel_matches_dense_and_annihilates() {
    for (m, n, rank) in [
        (32, 64, 32),
        (73, 150, 73),
        (10, 65, 1),
        (12, 12, 0),
        (12, 12, 12),
        (80, 129, 64),
        (90, 135, 67),
    ] {
        let a = naive_with_rank(m, n, rank, 0xB700 ^ ((m << 8 | n | rank << 16) as u64));
        let bits = Ple::decompose(bit_matrix(&a, n), &mut PleScratch::new());
        let dense = DensePle::decompose(dense_matrix(&a, n));
        let kdim = n - rank;
        let mut k_bits = zeros(n, kdim);
        bits.right_kernel_into(&mut k_bits);
        let mut k_dense = Matrix::<Gf8B>::zeros(n, kdim).unwrap();
        dense.right_kernel_into(&mut k_dense);
        assert_bits_eq(&k_bits, &k_dense, &format!("kernel ({m},{n},{rank})"));
        let prod = naive_mul(&a, &naive_of(&k_bits));
        assert!(prod.iter().all(|row| row.iter().all(|&b| !b)));
    }
}

/// Builds a `BitMatrix` of exact rank `rank` directly in bit-packed form
/// without cubic boolean matrix multiplication, so large word-boundary tests
/// stay fast.
fn bit_matrix_with_exact_rank(rows: usize, cols: usize, rank: usize, seed: u64) -> BitMatrix {
    let mut m = zeros(rows, cols);
    let mut st = seed | 1;
    // Start with an upper-echelon matrix of rank `rank`.
    for i in 0..rank {
        m.set(i, i, true);
        // Set a handful of deterministic upper entries, including near byte/word tails.
        for _ in 0..8 {
            if i + 1 < cols {
                let j = i + 1 + draw(&mut st, cols - i - 1);
                m.set(i, j, true);
            }
        }
        if cols > 0 && draw(&mut st, 2) == 1 {
            let tail = cols - 1;
            if tail > i {
                m.set(i, tail, true);
            }
        }
    }
    // Mix rows via invertible unit lower eliminations (adding earlier rows into later ones).
    for dst in 1..rows {
        let src_limit = dst.min(rank);
        if src_limit == 0 {
            continue;
        }
        let taps = draw(&mut st, 4) + 1;
        for _ in 0..taps {
            let src = draw(&mut st, src_limit);
            let (row_src, row_dst) = (m.row(src).to_vec(), m.row(dst).to_vec());
            for (c, byte) in row_src.iter().enumerate() {
                for bit in 0..8 {
                    let col = c * 8 + bit;
                    if col < cols && ((byte >> bit) & 1) != 0 {
                        let cur = ((row_dst[c] >> bit) & 1) != 0;
                        m.set(dst, col, !cur);
                    }
                }
            }
        }
    }
    // Apply deterministic row and column permutations to exercise P and Q.
    for i in 0..rows {
        let j = i + draw(&mut st, rows - i);
        m.swap_rows(i, j);
    }
    for _ in 0..cols.min(32) {
        if cols >= 2 {
            let c0 = draw(&mut st, cols);
            let c1 = draw(&mut st, cols);
            if c0 != c1 {
                for r in 0..rows {
                    let b0 = m.get(r, c0);
                    let b1 = m.get(r, c1);
                    if b0 != b1 {
                        m.set(r, c0, b1);
                        m.set(r, c1, b0);
                    }
                }
            }
        }
    }
    m
}

/// Multiplies `a` (`m × n`) by `x` (`n × s`) directly on `BitMatrix`.
fn bit_mul(a: &BitMatrix, x: &BitMatrix) -> BitMatrix {
    let mut out = zeros(a.rows(), x.cols());
    for r in 0..a.rows() {
        for c in 0..x.cols() {
            let mut acc = false;
            for k in 0..a.cols() {
                acc ^= a.get(r, k) && x.get(k, c);
            }
            out.set(r, c, acc);
        }
    }
    out
}

#[test]
fn solve_nrhs_zero_one_multi_across_boundaries_and_maps() {
    let mut scratch = SolveScratch::new();
    let mut ple_scratch = PleScratch::new();

    // 1. Degenerate shapes across nrhs in {0, 1, 3}.
    for (m, n) in [(0, 0), (0, 1), (0, 9), (1, 0), (9, 0)] {
        let a = zeros(m, n);
        let ple = Ple::decompose(a.clone(), &mut ple_scratch);
        for nrhs in [0, 1, 3] {
            let rhs = zeros(m, nrhs);
            let mut out = zeros(n, nrhs);
            ple.solve_into(&rhs, &mut out, &mut scratch).unwrap();
            assert_eq!(out, zeros(n, nrhs));
        }
    }

    // 2. Differential vs dense::Ple<Gf8B> across nrhs in {0, 1, 3}, ranks,
    //    rectangular shapes, word boundaries, and non-identity rhs/out row maps.
    let mut cases: Vec<(usize, usize, usize)> = Vec::new();
    for &(m, n) in &[
        (1, 1),
        (7, 9),
        (9, 7),
        (8, 8),
        (9, 9),
        (12, 17),
        (17, 12),
        (63, 63),
        (64, 64),
        (65, 65),
        (64, 67),
        (67, 64),
    ] {
        for rank in rank_samples(m, n) {
            cases.push((m, n, rank));
        }
    }
    for &(m, n, rank) in &[
        (127, 127, 0),
        (127, 127, 64),
        (127, 127, 127),
        (128, 128, 127),
        (128, 128, 128),
        (129, 129, 128),
        (129, 129, 129),
    ] {
        cases.push((m, n, rank));
    }
    for (idx, (m, n, rank)) in cases.into_iter().enumerate() {
        let seed = 0x5110 ^ (idx as u64) ^ ((m << 8 | n | rank << 18) as u64);
        let a_naive = naive_with_rank(m, n, rank, seed);
        let a_bits = bit_matrix(&a_naive, n);
        let bits_ple = Ple::decompose(a_bits, &mut ple_scratch);
        let dense_ple = DensePle::decompose(dense_matrix(&a_naive, n));

        for nrhs in [0, 1, 3] {
            let x_true = naive_noise(n, nrhs, seed ^ 0xA11A ^ nrhs as u64);
            let b_naive = naive_mul(&a_naive, &x_true);
            let mut b_bits = bit_matrix(&b_naive, nrhs);
            let mut out_bits = zeros(n, nrhs);
            // Force non-identity row maps on both rhs and out when m/n >= 2.
            if m >= 2 {
                // Swap physical mapping while keeping logical content unchanged.
                let row0 = b_bits.row(0).to_vec();
                let row_last = b_bits.row(m - 1).to_vec();
                b_bits.swap_rows(0, m - 1);
                for bit in 0..nrhs {
                    b_bits.set(0, bit, (row0[bit / 8] >> (bit % 8)) & 1 != 0);
                    b_bits.set(m - 1, bit, (row_last[bit / 8] >> (bit % 8)) & 1 != 0);
                }
            }
            if n >= 2 {
                out_bits.swap_rows(0, n - 1);
            }
            bits_ple
                .solve_into(&b_bits, &mut out_bits, &mut scratch)
                .unwrap();

            let mut out_dense = Matrix::<Gf8B>::zeros(n, nrhs).unwrap();
            let mut d_scratch = gfm::dense::SolveScratch::<Gf8B>::new();
            dense_ple
                .solve_into(
                    &dense_matrix(&b_naive, nrhs),
                    &mut out_dense,
                    &mut d_scratch,
                )
                .unwrap();
            assert_bits_eq(
                &out_bits,
                &out_dense,
                &format!("solve ({m},{n},r{rank},nrhs={nrhs})"),
            );
            assert_eq!(naive_mul(&a_naive, &naive_of(&out_bits)), b_naive);
        }
    }

    // 3. Large word boundaries (511, 512, 513) and rank boundaries
    //    {0, 1, 7, 8, 9, 63, 64, 65, 127, 128, 129, 511, 512, 513}.
    for &(m, n, rank) in &[
        (511, 511, 0),
        (511, 511, 1),
        (511, 511, 7),
        (511, 511, 8),
        (511, 511, 9),
        (511, 511, 63),
        (511, 511, 64),
        (511, 511, 65),
        (511, 511, 127),
        (511, 511, 128),
        (511, 511, 129),
        (511, 511, 511),
        (512, 512, 511),
        (512, 512, 512),
        (513, 513, 512),
        (513, 513, 513),
        (516, 513, 512),
        (510, 513, 509),
    ] {
        let seed = 0x9911 ^ ((m << 10 | n | rank << 20) as u64);
        let a = bit_matrix_with_exact_rank(m, n, rank, seed);
        let ple = Ple::decompose(a.clone(), &mut ple_scratch);
        assert_eq!(ple.rank(), rank, "synthetic rank at ({m},{n})");
        for nrhs in [0, 1, 3] {
            let mut x_true = zeros(n, nrhs);
            let mut st = seed ^ 0xBEEF ^ nrhs as u64;
            for r in 0..n {
                for c in 0..nrhs {
                    x_true.set(r, c, draw(&mut st, 2) == 1);
                }
            }
            let b = bit_mul(&a, &x_true);
            let mut out = zeros(n, nrhs);
            ple.solve_into(&b, &mut out, &mut scratch).unwrap();
            assert_eq!(
                bit_mul(&a, &out),
                b,
                "A*x != b at ({m},{n},r{rank},nrhs={nrhs})"
            );
        }
    }
}

#[test]
fn solve_inconsistent_and_e3_panics_for_single_and_multi_rhs() {
    let mut scratch = SolveScratch::new();
    let mut ple_scratch = PleScratch::new();

    // Rank 0 inconsistency on nrhs = 1 and nrhs = 3 reports exact original row.
    let z = zeros(5, 4);
    let zple = Ple::decompose(z, &mut ple_scratch);
    for nrhs in [1, 3] {
        let mut rhs = zeros(5, nrhs);
        rhs.set(3, nrhs - 1, true);
        let mut out = bit_matrix(&naive_noise(4, nrhs, 0x7777 ^ nrhs as u64), nrhs);
        out.swap_rows(0, 3);
        let before = out.clone();
        let err = zple.solve_into(&rhs, &mut out, &mut scratch).unwrap_err();
        assert_eq!(err.row, 3);
        assert_eq!(out, before);
    }

    // Non-identity P permutation on nrhs = 1 and nrhs = 3, plus non-identity rhs/out maps.
    let a = BitMatrix::from_rows(4, 2, &[0b00, 0b01, 0b10, 0b00]).unwrap();
    let ple = Ple::decompose(a, &mut ple_scratch);
    for nrhs in [1, 3] {
        let mut rhs = zeros(4, nrhs);
        rhs.set(3, nrhs - 1, true);
        // Apply a non-identity map to rhs while keeping its logical rows equal.
        let r0 = rhs.row(0).to_vec();
        let r3 = rhs.row(3).to_vec();
        rhs.swap_rows(0, 3);
        for c in 0..nrhs {
            rhs.set(0, c, (r0[c / 8] >> (c % 8)) & 1 != 0);
            rhs.set(3, c, (r3[c / 8] >> (c % 8)) & 1 != 0);
        }
        let mut out = bit_matrix(&naive_noise(2, nrhs, 0x8888 ^ nrhs as u64), nrhs);
        out.swap_rows(0, 1);
        let before = out.clone();
        let err = ple.solve_into(&rhs, &mut out, &mut scratch).unwrap_err();
        assert_eq!(err.row, 3);
        assert_eq!(out, before);
    }

    // Non-zero rank with word-boundary row inconsistency on nrhs = 1.
    let a = bit_matrix_with_exact_rank(70, 66, 65, 0x6543);
    let ple = Ple::decompose(a.clone(), &mut ple_scratch);
    assert_eq!(ple.rank(), 65);
    let mut x_true = zeros(66, 1);
    for r in 0..66 {
        x_true.set(r, 0, r % 3 == 0);
    }
    let mut rhs = bit_mul(&a, &x_true);
    // Find a row not in pivot_rows and flip its RHS bit.
    let bad_row = (0..70)
        .find(|r| !ple.pivot_rows().contains(r))
        .expect("dependent row exists");
    rhs.set(bad_row, 0, !rhs.get(bad_row, 0));
    let mut out = bit_matrix(&naive_noise(66, 1, 0x1234), 1);
    let before = out.clone();
    let err = ple.solve_into(&rhs, &mut out, &mut scratch).unwrap_err();
    assert!(!ple.pivot_rows().contains(&err.row) && err.row < 70);
    assert_eq!(out, before);

    // E3 shape panics leave out untouched.
    let mut sentinel = bit_matrix(&naive_noise(2, 1, 0x5555), 1);
    let before = sentinel.clone();
    common::assert_panics_with(
        "bits::Ple::solve_into",
        std::panic::AssertUnwindSafe(|| {
            let _ = ple.solve_into(&zeros(3, 1), &mut sentinel, &mut scratch);
        }),
    );
    assert_eq!(sentinel, before);
}

/// Dense `L * U` matrix of exact rank `rank` using packed XORs for fast
/// wide-TRSM and suffix-RREF tests.
fn dense_bit_lu(rows: usize, cols: usize, rank: usize, seed: u64) -> BitMatrix {
    let mut st = seed | 1;
    let row_bytes = cols.div_ceil(8);
    let mut upper = vec![0u8; rank * row_bytes];
    for r in 0..rank {
        let u_row = &mut upper[r * row_bytes..(r + 1) * row_bytes];
        u_row[r / 8] |= 1u8 << (r % 8);
        for c in (r + 1)..cols {
            if draw(&mut st, 2) == 1 {
                u_row[c / 8] |= 1u8 << (c % 8);
            }
        }
    }
    let mut data = vec![0u8; rows * row_bytes];
    for r in 0..rows {
        let dst = &mut data[r * row_bytes..(r + 1) * row_bytes];
        let limit = r.min(rank);
        for term in 0..limit {
            if draw(&mut st, 2) == 1 {
                fgf::ops::bits::xor_assign(dst, &upper[term * row_bytes..(term + 1) * row_bytes]);
            }
        }
        if r < rank {
            fgf::ops::bits::xor_assign(dst, &upper[r * row_bytes..(r + 1) * row_bytes]);
        }
    }
    let mut m = BitMatrix::from_rows(rows, cols, &data).unwrap();
    // Apply deterministic row and column swaps so P and Q are non-identity.
    for i in 0..rows {
        let j = i + draw(&mut st, rows - i);
        m.swap_rows(i, j);
    }
    let col_swaps = cols.min(48);
    for _ in 0..col_swaps {
        if cols >= 2 {
            let c0 = draw(&mut st, cols);
            let c1 = draw(&mut st, cols);
            if c0 != c1 {
                for r in 0..rows {
                    let b0 = m.get(r, c0);
                    let b1 = m.get(r, c1);
                    if b0 != b1 {
                        m.set(r, c0, b1);
                        m.set(r, c1, b0);
                    }
                }
            }
        }
    }
    m
}

/// Fast GF(2) product `A * X` using row XORs.
fn bit_mul_fast(a: &BitMatrix, x: &BitMatrix) -> BitMatrix {
    let cols = x.cols();
    let row_bytes = cols.div_ceil(8);
    let mut out = vec![0u8; a.rows() * row_bytes];
    for r in 0..a.rows() {
        let dst = &mut out[r * row_bytes..(r + 1) * row_bytes];
        for k in 0..a.cols() {
            if a.get(r, k) {
                fgf::ops::bits::xor_assign(dst, x.row(k));
            }
        }
    }
    BitMatrix::from_rows(a.rows(), cols, &out).unwrap()
}

fn random_bits(rows: usize, cols: usize, seed: u64) -> BitMatrix {
    let row_bytes = cols.div_ceil(8);
    let data = noise(rows * row_bytes, seed);
    BitMatrix::from_rows(rows, cols, &data).unwrap()
}

fn assert_bit_rref_reduced(rref: &BitMatrix, rank: usize, profile: &[usize]) {
    let (rows, cols) = (rref.rows(), rref.cols());
    for r in rank..rows {
        assert!(
            rref.row(r).iter().all(|&b| b == 0),
            "tail row {r} is nonzero"
        );
    }
    assert_eq!(profile.len(), rank);
    for (piv, &pcol) in profile.iter().enumerate() {
        assert!(rref.get(piv, pcol), "missing pivot ({piv}, {pcol})");
        for c in 0..pcol {
            assert!(
                !rref.get(piv, c),
                "nonzero before pivot ({piv}, {c}) for pcol={pcol}"
            );
        }
        for r in 0..rows {
            if r != piv {
                assert!(!rref.get(r, pcol), "pivot col {pcol} dirty at row {r}");
            }
        }
    }
    assert!(rank <= cols);
}

#[test]
fn trsm_solve_all_widths_rank_deficient_and_overdetermined() {
    let mut ple_scratch = PleScratch::new();
    let mut scratch = SolveScratch::new();
    let widths = [0usize, 1, 2, 8, 63, 64, 65, 128, 257, 1100];

    for (m, n, rank) in [
        (100, 100, 100),
        (100, 100, 73),
        (140, 100, 100),
        (140, 100, 65),
        (100, 140, 63),
    ] {
        let a = dense_bit_lu(m, n, rank, 0x3B01 ^ ((m << 10 | n | rank << 20) as u64));
        let ple = Ple::decompose(a.clone(), &mut ple_scratch);
        assert_eq!(ple.rank(), rank);

        for &nrhs in &widths {
            // Skip 1100 on all-but-one shape to keep test runtime snappy.
            if nrhs == 1100 && (m, n, rank) != (100, 100, 100) {
                continue;
            }
            let x_true = random_bits(n, nrhs, 0x3B02 ^ nrhs as u64 ^ (m as u64) << 8);
            let b = bit_mul_fast(&a, &x_true);
            let mut out = random_bits(n, nrhs, 0x3B03 ^ nrhs as u64);
            if n >= 2 {
                out.swap_rows(0, n - 1);
            }
            ple.solve_into(&b, &mut out, &mut scratch).unwrap();
            assert_eq!(
                bit_mul_fast(&a, &out),
                b,
                "A*x != b at ({m},{n},r{rank},nrhs={nrhs})"
            );
        }
    }

    // Inconsistency leaves `out` untouched on both u64 and wide-striped paths.
    let a = dense_bit_lu(130, 100, 95, 0x3B99);
    let ple = Ple::decompose(a.clone(), &mut ple_scratch);
    let bad_row = (0..130).find(|r| !ple.pivot_rows().contains(r)).unwrap();
    for nrhs in [64usize, 128] {
        let x_true = random_bits(100, nrhs, 0x3B9A ^ nrhs as u64);
        let mut b = bit_mul_fast(&a, &x_true);
        b.set(bad_row, nrhs - 1, !b.get(bad_row, nrhs - 1));
        let mut out = random_bits(100, nrhs, 0x3B9B ^ nrhs as u64);
        out.swap_rows(0, 99);
        let before = out.clone();
        let err = ple.solve_into(&b, &mut out, &mut scratch).unwrap_err();
        assert!(!ple.pivot_rows().contains(&err.row) && err.row < 130);
        assert_eq!(out, before);
    }
}

#[test]
fn trsm_inverse_kernel_and_rref_wide_and_suffix() {
    let mut ple_scratch = PleScratch::new();

    // Inverse across u64 and wide striped M4RI TRSM paths.
    let inv0 = Ple::decompose(zeros(0, 0), &mut ple_scratch);
    let mut out0 = zeros(0, 0);
    inv0.inverse_into(&mut out0).unwrap();
    for n in [1usize, 2, 64, 65, 128, 200, 256] {
        let a = dense_bit_lu(n, n, n, 0x3C01 ^ n as u64);
        let ple = Ple::decompose(a.clone(), &mut ple_scratch);
        assert_eq!(ple.rank(), n);
        let mut inv = zeros(n, n);
        if n >= 2 {
            inv.swap_rows(0, n - 1);
        }
        ple.inverse_into(&mut inv).unwrap();
        let eye = BitMatrix::identity(n).unwrap();
        assert_eq!(bit_mul_fast(&a, &inv), eye, "A*A^-1 != I at n={n}");
        assert_eq!(bit_mul_fast(&inv, &a), eye, "A^-1*A != I at n={n}");
    }

    // Right kernel across narrow and multi-stripe nullities.
    for (m, n, rank) in [
        (64, 65, 64),
        (100, 108, 100),
        (100, 164, 100),
        (100, 165, 100),
        (120, 248, 120),
        (200, 457, 200),
        (200, 300, 180),
    ] {
        let a = dense_bit_lu(m, n, rank, 0x3D01 ^ ((m << 10 | n | rank << 20) as u64));
        let ple = Ple::decompose(a.clone(), &mut ple_scratch);
        assert_eq!(ple.rank(), rank);
        let nullity = n - rank;
        let mut k = random_bits(n, nullity, 0x3D02 ^ nullity as u64);
        if n >= 2 {
            k.swap_rows(0, n - 1);
        }
        ple.right_kernel_into(&mut k);
        assert_eq!(bit_mul_fast(&a, &k), zeros(m, nullity));
        assert_eq!(Ple::decompose(k, &mut ple_scratch).rank(), nullity);
    }

    // RREF across rank == cols, byte-aligned & unaligned ranks, multi-stripe
    // suffix, dead leading columns, and non-identity `out` row maps.
    for (m, n, rank) in [
        (128, 128, 128),
        (200, 200, 200),
        (200, 128, 128),
        (100, 200, 63),
        (100, 200, 64),
        (100, 200, 65),
        (200, 260, 192),
        (200, 260, 195),
        (200, 1300, 195),
    ] {
        let a = dense_bit_lu(m, n, rank, 0x3E01 ^ ((m << 10 | n | rank << 20) as u64));
        let ple = Ple::decompose(a, &mut ple_scratch);
        assert_eq!(ple.rank(), rank);
        let mut rref = random_bits(m, n, 0x3E02 ^ ((m << 8 | n) as u64));
        if m >= 2 {
            rref.swap_rows(0, m - 1);
        }
        ple.rref_into(&mut rref);
        assert_bit_rref_reduced(&rref, rank, ple.col_rank_profile());
        if (m, n) == (100, 200) && rank == 63 {
            // Also spot-check bit-for-bit against dense RREF at M4RI scale.
            let small_a = naive_with_rank(40, 55, 33, 0x3E55);
            let b_ple = Ple::decompose(bit_matrix(&small_a, 55), &mut ple_scratch);
            let d_ple = DensePle::decompose(dense_matrix(&small_a, 55));
            let mut rb = zeros(40, 55);
            let mut rd = Matrix::<Gf8B>::zeros(40, 55).unwrap();
            b_ple.rref_into(&mut rb);
            d_ple.rref_into(&mut rd);
            assert_bits_eq(&rb, &rd, "rref suffix vs dense");
        }
    }

    // Dead leading columns at M4RI scale with unaligned rank.
    let (m, n, dead, rank) = (120usize, 160usize, 19usize, 97usize);
    let inner = dense_bit_lu(m, n - dead, rank, 0x3E99);
    let mut with_dead = zeros(m, n);
    for r in 0..m {
        for c in 0..(n - dead) {
            if inner.get(r, c) {
                with_dead.set(r, dead + c, true);
            }
        }
    }
    let ple = Ple::decompose(with_dead, &mut ple_scratch);
    assert_eq!(ple.rank(), rank);
    assert!(ple.col_rank_profile().iter().all(|&c| c >= dead));
    let mut rref = zeros(m, n);
    rref.swap_rows(0, m - 1);
    ple.rref_into(&mut rref);
    assert_bit_rref_reduced(&rref, rank, ple.col_rank_profile());
}

#[test]
fn m4ri_adaptive_table_skip_and_short_panel_match_plain() {
    // 1. Just above lowered M4RI_CROSSOVER (96) with rank deficiency.
    let a1 = dense_bit_lu(100, 120, 80, 0x3F01);
    // 2. Sparse zero-column gaps forcing short panels (pivots < wend - wstart)
    //    and pivots in {1, 2} (triggering table-build skip fallback).
    let mut a2 = zeros(100, 100);
    for &(r, c) in &[
        (0, 1),
        (50, 1),
        (1, 9),
        (60, 9),
        (2, 10),
        (70, 10),
        (3, 25),
        (80, 25),
    ] {
        a2.set(r, c, true);
    }
    for r in 4..48 {
        a2.set(r, 30 + (r - 4), true);
        a2.set(r + 48, 30 + (r - 4), true);
    }
    // 3. Tall matrix hitting `adaptive_slab_width(1030) == 8`.
    let a3 = dense_bit_lu(1030, 12, 12, 0x3F03);
    // 4. Square matrix stepping through w = 6 -> 5 -> 4 and tail fallback.
    let a4 = dense_bit_lu(300, 300, 250, 0x3F04);

    for (label, mat) in [
        ("crossover", a1),
        ("short_panel", a2),
        ("tall_w8", a3),
        ("step", a4),
    ] {
        let (m, n) = (mat.rows(), mat.cols());
        let plain = Ple::decompose_plain(mat.clone(), &mut PleScratch::new());
        let m4ri = Ple::decompose_m4ri(mat, &mut PleScratch::new());
        assert_eq!(m4ri.rank(), plain.rank(), "{label} rank");
        assert_eq!(m4ri.pivot_rows(), plain.pivot_rows(), "{label} row_profile");
        assert_eq!(
            m4ri.col_rank_profile(),
            plain.col_rank_profile(),
            "{label} col_profile"
        );
        assert_eq!(m4ri.lu(), plain.lu(), "{label} lu");
        let mut p_m: Vec<usize> = (0..m).collect();
        let mut p_p = p_m.clone();
        m4ri.p().apply(&mut p_m);
        plain.p().apply(&mut p_p);
        assert_eq!(p_m, p_p, "{label} p");
        let mut q_m: Vec<usize> = (0..n).collect();
        let mut q_p = q_m.clone();
        m4ri.q().apply(&mut q_m);
        plain.q().apply(&mut q_p);
        assert_eq!(q_m, q_p, "{label} q");
    }
}
