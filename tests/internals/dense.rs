//! The dense domain against its contracts: layout invariants as properties,
//! index-only row exchange and compaction, borrow views, geometry
//! validation, permutations, and the bounded compact matrix against the
//! general decomposition.

use crate::{common, oracles};

use common::{FanPaar32, Gf8B, Gf16, Gf64};
use common::{all_images, draw, noise, perm_from_image, sample_dims};
use fgf::{Elem, FieldBuffer, FieldElem};
use gfm::dense::{ALIGN, Matrix, Perm, Ple, SmallMatrix, SolveScratch};
use gfm::internals::MatrixInternals;
use oracles::{crate_matrix, naive_mul, naive_noise, naive_of};

/// Fills every row with deterministic noise, one seed per row.
fn fill_noise<F: FieldBuffer>(m: &mut Matrix<F>, seed: u64) {
    for r in 0..m.rows() {
        let live = m.row(r).len();
        m.row_mut(r).copy_from_slice(&noise(live, seed + r as u64));
    }
}

/// A recorded transposition list: step `i` swaps with a deterministic draw
/// in `i..n`.
fn random_perm(n: usize, seed: u64) -> Perm {
    let mut p = Perm::identity(n);
    let mut state = seed | 1;
    for i in 0..n {
        p.record_swap(i, i + draw(&mut state, n - i));
    }
    p
}

/// A square byte matrix of order `K` for the compact-matrix checks; the
/// deficient form zeroes the last row and column.
fn small_source<const K: usize>(seed: u64, deficient: bool) -> Matrix<Gf8B> {
    let mut state = seed | 1;
    let mut matrix = Matrix::<Gf8B>::zeros(K, K).unwrap();
    for row in 0..K {
        for col in 0..K {
            let value = if deficient && (row + 1 == K || col + 1 == K) {
                Elem::<Gf8B>::ZERO
            } else {
                Gf8B::decode(&[draw(&mut state, 256) as u8])
            };
            matrix.set(row, col, value);
        }
    }
    matrix
}

fn check_rank<const K: usize>() {
    for deficient in [false, true] {
        let matrix = small_source::<K>(0x5A11 ^ K as u64, deficient);
        let small = SmallMatrix::<Gf8B, K>::from_matrix(&matrix);
        assert_eq!(
            small.rank(),
            Ple::decompose(matrix).rank(),
            "rank mismatch at K={K}"
        );
    }
}

fn check_solve<const K: usize>() {
    let mut state = 0x501E ^ K as u64;
    let mut matrix = Matrix::<Gf16>::zeros(K, K).unwrap();
    for row in 0..K {
        matrix.set(row, row, Elem::<Gf16>::ONE);
        for col in (row + 1)..K {
            matrix.set(
                row,
                col,
                Gf16::decode(&(draw(&mut state, u16::MAX as usize) as u16).to_le_bytes()),
            );
        }
    }
    let rhs = Matrix::<Gf16>::from_rows(
        K,
        3,
        &noise(K * 3 * <Gf16 as FieldBuffer>::BYTES, 0xB001 ^ K as u64),
    )
    .unwrap();
    let small = SmallMatrix::<Gf16, K>::from_matrix(&matrix);
    let mut small_out = Matrix::<Gf16>::zeros(K, 3).unwrap();
    small.solve_into(&rhs, &mut small_out).unwrap();
    let mut ple_out = Matrix::<Gf16>::zeros(K, 3).unwrap();
    Ple::decompose(matrix)
        .solve_into(&rhs, &mut ple_out, &mut SolveScratch::new())
        .unwrap();
    assert_eq!(small_out, ple_out, "solution mismatch at K={K}");
}

// Every order 0..=64 for the bounded compact matrix checks.
macro_rules! every_order {
    ($check:ident) => {
        every_order!(@each $check,
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14,
            15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29,
            30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45,
            46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61,
            62, 63, 64);
    };
    (@each $check:ident, $($n:literal),+) => {
        $( $check::<$n>(); )+
    };
}

#[test]
fn constructors_and_accessors() {
    fn check<F: FieldBuffer>() {
        for (rows, cols) in sample_dims(0xC0FFEE) {
            let mut m = Matrix::<F>::zeros(rows, cols).unwrap();
            assert_eq!(m.rows(), rows);
            assert_eq!(m.cols(), cols);
            assert_eq!(m.is_square(), rows == cols);
            for r in 0..rows {
                assert_eq!(m.row(r).len(), cols * F::BYTES);
                for c in 0..cols {
                    assert_eq!(m.get(r, c), Elem::<F>::ZERO);
                }
            }
            fill_noise(&mut m, 0xBEEF);
            for r in 0..rows {
                let expected = noise(cols * F::BYTES, 0xBEEF + r as u64);
                assert_eq!(m.row(r), &expected[..]);
                for c in 0..cols {
                    let mut bytes = vec![0u8; F::BYTES];
                    F::encode(&mut bytes, m.get(r, c));
                    assert_eq!(&bytes[..], &expected[c * F::BYTES..(c + 1) * F::BYTES]);
                }
            }
        }
    }
    check::<Gf8B>();
    check::<Gf16>();
    check::<Gf64>();
    check::<FanPaar32>();
}

#[test]
fn identity_has_unit_diagonal() {
    for n in [0, 1, 2, 7, 33] {
        let m = Matrix::<Gf16>::identity(n).unwrap();
        for r in 0..n {
            for c in 0..n {
                let expected = if r == c {
                    Elem::<Gf16>::ONE
                } else {
                    Elem::<Gf16>::ZERO
                };
                assert_eq!(m.get(r, c), expected, "({r}, {c})");
            }
        }
    }
}

#[test]
fn from_rows_round_trips() {
    let (rows, cols) = (5, 9);
    let data = noise(rows * cols * 2, 0xF00D);
    let m = Matrix::<Gf16>::from_rows(rows, cols, &data).unwrap();
    for r in 0..rows {
        assert_eq!(m.row(r), &data[r * cols * 2..(r + 1) * cols * 2]);
    }
}

#[test]
fn swap_rows_exchanges_logical_rows() {
    let mut m = Matrix::<Gf8B>::zeros(13, 17).unwrap();
    fill_noise(&mut m, 0xAAAA);
    let (a, b) = (3usize, 11usize);
    let (before_a, before_b) = (m.row(a).to_vec(), m.row(b).to_vec());
    m.swap_rows(a, b);
    assert_eq!(m.row(a), &before_b[..]);
    assert_eq!(m.row(b), &before_a[..]);
    m.swap_rows(a, b);
    assert_eq!(m.row(a), &before_a[..]);
    m.swap_rows(a, a);
    assert_eq!(m.row(a), &before_a[..]);
}

#[test]
fn self_swaps_leave_the_matrix_unchanged() {
    let mut m = Matrix::<Gf8B>::zeros(4, 5).unwrap();
    fill_noise(&mut m, 0xC303);
    let snapshot = m.clone();
    // `swap_rows` with equal indices is an index no-op.
    m.swap_rows(2, 2);
    assert_eq!(m, snapshot);
    // Compaction after only self-swaps still materializes the same content.
    m.compact_rows();
    assert_eq!(m, snapshot);
}

#[test]
fn apply_row_perm_matches_permutation_of_indices() {
    let rows = 19;
    let mut m = Matrix::<Gf8B>::zeros(rows, 23).unwrap();
    fill_noise(&mut m, 0x1234);
    let p = random_perm(rows, 0x5678);
    // Logical row `x` is the old row `image[x]`.
    let mut image: Vec<usize> = (0..rows).collect();
    p.apply(&mut image);
    let before: Vec<Vec<u8>> = (0..rows).map(|r| m.row(r).to_vec()).collect();
    m.apply_row_perm(&p);
    for (x, &src) in image.iter().enumerate() {
        assert_eq!(m.row(x), &before[src][..], "row {x}");
    }
}

#[test]
fn compact_rows_preserves_logical_content() {
    // Exhaustive over every permutation of up to 4 rows, then a spread of
    // larger ones: regression coverage for the compact path's cycle walking.
    let mut cases: Vec<(usize, Perm)> = Vec::new();
    for n in 1..=4usize {
        for image in all_images(n) {
            cases.push((n, perm_from_image(&image)));
        }
    }
    for seed in 0..20u64 {
        cases.push((64, random_perm(64, 0x8800 + seed)));
    }
    for (rows, p) in cases {
        let mut m = Matrix::<Gf16>::zeros(rows, 10).unwrap();
        fill_noise(&mut m, 0x77);
        let before: Vec<Vec<u8>> = (0..rows).map(|r| m.row(r).to_vec()).collect();
        let mut image: Vec<usize> = (0..rows).collect();
        p.apply(&mut image);
        m.apply_row_perm(&p);
        for (x, &src) in image.iter().enumerate() {
            assert_eq!(m.row(x), &before[src][..], "permuted row {x}");
        }
        let logical: Vec<Vec<u8>> = (0..rows).map(|r| m.row(r).to_vec()).collect();
        m.compact_rows();
        for (r, expected) in logical.iter().enumerate() {
            assert_eq!(m.row(r), &expected[..], "compacted row {r}");
        }
    }
}

#[test]
fn compact_rows_materializes_logical_content() {
    // A row permutation followed by compaction: logical content is unchanged
    // and the map is the identity afterwards.
    let (rows, cols) = (6usize, 5usize);
    let mut m = Matrix::<Gf8B>::zeros(rows, cols).unwrap();
    fill_noise(&mut m, 0xC301);
    let mut permuted = m.clone();
    permuted.swap_rows(0, 5);
    permuted.swap_rows(1, 3);
    let before: Vec<Vec<u8>> = (0..rows).map(|r| permuted.row(r).to_vec()).collect();
    permuted.compact_rows();
    for (r, row) in before.iter().enumerate() {
        assert_eq!(permuted.row(r), &row[..], "row {r}");
    }
    // Swapping through the compacted map still exchanges logical rows.
    permuted.swap_rows(0, 5);
    assert_eq!(permuted.row(0), &before[5][..]);
    assert_eq!(permuted.row(5), &before[0][..]);
}

#[test]
fn compact_rows_on_identity_is_a_noop() {
    let mut m = Matrix::<Gf8B>::zeros(4, 7).unwrap();
    fill_noise(&mut m, 0xC302);
    let snapshot = m.clone();
    m.compact_rows();
    assert_eq!(m, snapshot);
}

#[test]
fn capacity_errors_are_exact() {
    // The indirect row map alone exceeds `isize::MAX`; `cols * BYTES`
    // overflows `usize`; a zero-row matrix still needs a representable
    // pitch; and `rows * pitch` plus alignment slack exceeds `isize::MAX`.
    let zero_pitch = isize::MAX as usize;
    let slack_rows = isize::MAX as usize / 32 + 1;
    let got = [
        Matrix::<Gf8B>::zeros(usize::MAX, 0).unwrap_err(),
        Matrix::<Gf16>::zeros(1, usize::MAX).unwrap_err(),
        Matrix::<Gf8B>::from_rows(0, zero_pitch, &[]).unwrap_err(),
        Matrix::<Gf8B>::zeros(slack_rows, 1).unwrap_err(),
    ];
    let want = [
        (usize::MAX, 0),
        (1, usize::MAX),
        (0, zero_pitch),
        (slack_rows, 1),
    ];
    for (err, expected) in got.iter().zip(want) {
        assert_eq!((err.rows, err.cols), expected);
    }
}

#[test]
fn matrix_from_rows_and_perm_preconditions_panic() {
    common::assert_panics_with("Matrix::from_rows", || {
        let _ = Matrix::<Gf16>::from_rows(2, 3, &[0u8; 7]);
    });
    common::assert_panics_with("Matrix::from_rows", || {
        let _ = Matrix::<Gf8B>::from_rows(2, 3, &[0u8; 5]);
    });
    common::assert_panics_with("Matrix::from_rows", || {
        let _ = Matrix::<Gf8B>::from_rows(usize::MAX, 2, &[]);
    });
    common::assert_panics_with("Matrix::apply_row_perm", || {
        let mut m = Matrix::<Gf8B>::zeros(4, 4).unwrap();
        fill_noise(&mut m, 0x42);
        m.apply_row_perm(&Perm::identity(3));
    });
    common::assert_panics_with("Matrix::apply_row_perm_inv", || {
        let mut m = Matrix::<Gf8B>::zeros(4, 5).unwrap();
        m.apply_row_perm_inv(&Perm::identity(3));
    });
}

#[test]
fn apply_row_perm_inv_round_trips() {
    let mut m = Matrix::<Gf8B>::zeros(4, 5).unwrap();
    fill_noise(&mut m, 0xE100);
    let snapshot = m.clone();
    let mut p = Perm::identity(4);
    p.record_swap(0, 2);
    p.record_swap(1, 3);
    m.apply_row_perm(&p);
    m.apply_row_perm_inv(&p);
    assert_eq!(m, snapshot);
}

#[test]
fn perm_round_trips() {
    for n in [0, 1, 2, 3, 17, 64] {
        let p = random_perm(n, 0xD15E);
        let mut probe: Vec<usize> = (0..n).collect();
        let original = probe.clone();
        p.apply(&mut probe);
        p.apply_inv(&mut probe);
        assert_eq!(probe, original, "round trip at n = {n}");
    }
}

#[test]
fn perm_compose_is_sequential_application() {
    let n = 23;
    let (p, q) = (random_perm(n, 0x1111), random_perm(n, 0x2222));
    let composed = p.compose(&q);
    let mut sequential: Vec<usize> = (0..n).collect();
    p.apply(&mut sequential);
    q.apply(&mut sequential);
    let mut one_shot: Vec<usize> = (0..n).collect();
    composed.apply(&mut one_shot);
    assert_eq!(one_shot, sequential);
}

#[test]
fn perm_compose_is_associative() {
    let n = 15;
    let (p, q, r) = (
        random_perm(n, 0x3333),
        random_perm(n, 0x4444),
        random_perm(n, 0x5555),
    );
    assert_eq!(
        p.compose(&q).compose(&r),
        p.compose(&q.compose(&r)),
        "structural equality of both associations"
    );
}

#[test]
fn perm_parity_matches_inversion_count() {
    for n in [1, 2, 5, 12, 33] {
        let p = random_perm(n, 0x6666 + n as u64);
        let mut image: Vec<usize> = (0..n).collect();
        p.apply(&mut image);
        let inversions = (0..n)
            .map(|i| (0..n).filter(|&j| j > i && image[i] > image[j]).count())
            .sum::<usize>();
        assert_eq!(p.parity(), inversions % 2 == 1, "parity at n = {n}");
    }
}

#[test]
fn perm_identity_is_neutral() {
    let n = 9;
    let id = Perm::identity(n);
    assert!(!id.parity());
    let p = random_perm(n, 0x7777);
    assert_eq!(id.compose(&p), p);
    assert_eq!(p.compose(&id), p);
    let mut probe: Vec<usize> = (0..n).collect();
    let original = probe.clone();
    id.apply(&mut probe);
    assert_eq!(probe, original);
}

#[test]
fn perm_image_and_emptiness() {
    assert!(Perm::identity(0).is_empty());
    assert!(!Perm::identity(4).is_empty());
    // Exhaustive over every permutation of up to 4 positions: the recorded
    // image query agrees with the explicit image, through both swap arms.
    for n in 0..=4usize {
        for image in all_images(n) {
            let p = perm_from_image(&image);
            for (position, &expected) in image.iter().enumerate() {
                assert_eq!(
                    p.image_at(position),
                    expected,
                    "image at {position} of {image:?}"
                );
            }
        }
    }
}

#[test]
fn small_rank_agrees_with_ple_at_every_order() {
    every_order!(check_rank);
}

#[test]
fn small_solve_agrees_with_ple_at_every_order() {
    every_order!(check_solve);
}

#[test]
fn small_get_and_set_round_trip() {
    let mut small = SmallMatrix::<Gf8B, 4>::zeros();
    let mut state = 0x5EEDu64;
    for row in 0..4 {
        for col in 0..4 {
            let v = Gf8B::decode(&[draw(&mut state, 256) as u8]);
            small.set(row, col, v);
            assert_eq!(small.get(row, col), v, "element ({row}, {col})");
        }
    }
    // Setting one cell leaves its neighbours alone.
    let (before_right, before_below) = (small.get(1, 1), small.get(2, 1));
    small.set(1, 2, Gf8B::decode(&[0xAB]));
    assert_eq!(small.get(1, 2), Gf8B::decode(&[0xAB]));
    assert_eq!(small.get(1, 1), before_right);
    assert_eq!(small.get(2, 1), before_below);
}

#[test]
fn small_default_is_zero() {
    let small = SmallMatrix::<Gf8B, 3>::default();
    assert_eq!(small.rank(), 0);
    for row in 0..3 {
        for col in 0..3 {
            assert_eq!(small.get(row, col), Elem::<Gf8B>::ZERO);
        }
    }
}

#[test]
fn small_rank_pivots_past_a_dead_leading_column() {
    // An anti-diagonal identity: the first pivot search finds nothing in
    // column 0 and must exchange columns before eliminating. Zeroing a row
    // drops the rank by exactly one.
    let mut m = Matrix::<Gf8B>::zeros(4, 4).unwrap();
    for i in 0..4 {
        m.set(i, 3 - i, Elem::<Gf8B>::ONE);
    }
    let small = SmallMatrix::<Gf8B, 4>::from_matrix(&m);
    assert_eq!(small.rank(), 4);
    assert_eq!(Ple::decompose(m).rank(), 4);

    let mut m = Matrix::<Gf8B>::zeros(4, 4).unwrap();
    for i in 0..3 {
        m.set(i, 3 - i, Elem::<Gf8B>::ONE);
    }
    assert_eq!(SmallMatrix::<Gf8B, 4>::from_matrix(&m).rank(), 3);
}

#[test]
fn small_singular_byte_matrix_names_rank_and_order() {
    // Rank 2 of order 4: the last two rows duplicate the first two.
    let top = [noise(2, 0x5101), noise(2, 0x5102)];
    let mut a = Matrix::<Gf8B>::zeros(4, 4).unwrap();
    for (r, row) in top.iter().enumerate() {
        for (c, &byte) in row.iter().enumerate() {
            let v = Gf8B::decode(&[byte]);
            a.set(r, c, v);
            a.set(r + 2, c, v);
        }
    }
    let small = SmallMatrix::<Gf8B, 4>::from_matrix(&a);
    assert_eq!(small.rank(), 2);
    let mut out = Matrix::<Gf8B>::zeros(4, 1).unwrap();
    let rhs = Matrix::<Gf8B>::from_rows(4, 1, &noise(4, 0x5103)).unwrap();
    let err = small.solve_into(&rhs, &mut out).unwrap_err();
    assert_eq!((err.rank, err.order), (2, 4));
    // The reported rank agrees with the general decomposition.
    assert_eq!(Ple::decompose(a).rank(), 2);
}

#[test]
fn small_wide_solve_matches_ple_through_swaps_and_scaling() {
    // A permuted diagonal with non-unit entries over the two-byte field:
    // every pivot needs a row exchange and a scale.
    let mut state = 0x1DE0u64;
    let perm: Vec<usize> = {
        let mut p: Vec<usize> = (0..4).collect();
        for i in 0..4 {
            let j = i + draw(&mut state, 4 - i);
            p.swap(i, j);
        }
        p
    };
    let mut a = Matrix::<Gf16>::zeros(4, 4).unwrap();
    for (i, &p) in perm.iter().enumerate() {
        let v = Gf16::decode(&(1 + draw(&mut state, 0xFFFE) as u16).to_le_bytes());
        a.set(i, p, v);
    }
    let rhs = crate_matrix::<Gf16>(&naive_noise::<Gf16>(4, 3, 0x5104));
    let small = SmallMatrix::<Gf16, 4>::from_matrix(&a);
    assert_eq!(small.rank(), 4);
    let mut small_out = Matrix::<Gf16>::zeros(4, 3).unwrap();
    small.solve_into(&rhs, &mut small_out).unwrap();
    let mut ple_out = Matrix::<Gf16>::zeros(4, 3).unwrap();
    Ple::decompose(a.clone())
        .solve_into(&rhs, &mut ple_out, &mut SolveScratch::new())
        .unwrap();
    assert_eq!(small_out, ple_out);
    // The answer satisfies the system by naive multiplication.
    let product = naive_mul::<Gf16>(&naive_of::<Gf16>(&a), &naive_of::<Gf16>(&small_out));
    assert_eq!(product, naive_of::<Gf16>(&rhs));
}

#[test]
fn small_wide_singular_names_rank_and_order() {
    // Rank 1 of order 3 over the two-byte field.
    let mut a = Matrix::<Gf16>::zeros(3, 3).unwrap();
    for c in 0..3 {
        a.set(0, c, Gf16::decode(&[7, 9]));
    }
    for r in 1..3 {
        for c in 0..3 {
            a.set(r, c, a.get(0, c));
        }
    }
    let small = SmallMatrix::<Gf16, 3>::from_matrix(&a);
    assert_eq!(small.rank(), 1);
    let mut out = Matrix::<Gf16>::zeros(3, 2).unwrap();
    let err = small
        .solve_into(&Matrix::<Gf16>::zeros(3, 2).unwrap(), &mut out)
        .unwrap_err();
    assert_eq!((err.rank, err.order), (1, 3));
}

/// Row byte widths of the shapes the benchmark suite exercises.
const SUITE_ROW_BYTES: &[usize] = &[
    32, 64, 128, 256, 512, 560, 1000, 1024, 1100, 1500, 2048, 3000, 4096, 8192, 16384, 65536,
];

#[test]
fn padding_cost_is_bounded() {
    for &w in SUITE_ROW_BYTES {
        // `Gf8B` packs one field element per byte, so a one-row matrix has
        // exactly `w` live bytes and its pitched buffer exposes the pitch.
        let pitch = Matrix::<Gf8B>::zeros(1, w).unwrap().pitched_buffer().len();
        // The absolute bound: less than one lane of padding per row.
        assert!(pitch < w + ALIGN, "row bytes {w}: pitch {pitch}");
        // The suite bound: under 5% for rows above 512 bytes (see
        // BENCHMARKS.md for the recorded ratios).
        if w > 512 {
            assert!(
                pitch * 20 < w * 21,
                "row bytes {w}: pitch {pitch} is >= 5% padding"
            );
        }
    }
}

// ── The rectangular product and the triangular solves ────────────────────────

#[test]
fn mul_into_and_mul_add_match_the_naive_product() {
    let (a_naive, b_naive) = (
        oracles::naive_noise::<Gf16>(7, 5, 0x1A),
        oracles::naive_noise::<Gf16>(5, 6, 0x2B),
    );
    let expected = oracles::naive_mul::<Gf16>(&a_naive, &b_naive);
    let (a, b) = (
        oracles::crate_matrix(&a_naive),
        oracles::crate_matrix(&b_naive),
    );

    let mut out = Matrix::<Gf16>::zeros(7, 6).unwrap();
    gfm::dense::mul_into(&mut out, &a, &b);
    assert_eq!(oracles::naive_of(&out), expected);

    // Accumulation from a zeroed destination is the product; accumulating
    // again doubles it, so `mul_add` folds into the operand's prior value.
    let mut acc = Matrix::<Gf16>::zeros(7, 6).unwrap();
    gfm::dense::mul_add(&mut acc, &a, &b);
    assert_eq!(oracles::naive_of(&acc), expected);
    gfm::dense::mul_add(&mut acc, &a, &b);
    let doubled: oracles::Naive<Gf16> = expected
        .iter()
        .map(|row| row.iter().map(|&v| v.add(v)).collect())
        .collect();
    assert_eq!(oracles::naive_of(&acc), doubled);
}

#[test]
fn dense_op_and_view_preconditions_panic() {
    common::assert_panics_with("mul_into", || {
        let (a, b) = (
            Matrix::<Gf16>::zeros(3, 4).unwrap(),
            Matrix::<Gf16>::zeros(3, 4).unwrap(),
        );
        let mut out = Matrix::<Gf16>::zeros(3, 4).unwrap();
        gfm::dense::mul_into(&mut out, &a, &b);
    });
    common::assert_panics_with("solve_upper_assign", || {
        let mut u = Matrix::<Gf8B>::zeros(2, 2).unwrap();
        u.set(0, 1, Elem::<Gf8B>::ONE);
        let mut b = Matrix::<Gf8B>::zeros(2, 1).unwrap();
        gfm::dense::solve_upper_assign(&mut b, &u);
    });
    common::assert_panics_with("ViewMut::get", || {
        Ple::decompose(Matrix::<Gf8B>::zeros(1, 1).unwrap()).redecompose(|view| {
            let _ = view.get(0, 1);
        });
    });
    common::assert_panics_with("solve_lower_unit_assign", || {
        let l = Matrix::<Gf8B>::zeros(2, 2).unwrap();
        let mut b = Matrix::<Gf8B>::zeros(3, 1).unwrap();
        gfm::dense::solve_lower_unit_assign(&mut b, &l);
    });
}

#[test]
fn triangular_solves_round_trip_against_the_product() {
    let (k, s) = (6usize, 3usize);
    let mut state = 0x51u64;
    let byte = |state: &mut u64| Gf8B::decode(&[(1 + draw(state, 255)) as u8]);
    let mut l = Matrix::<Gf8B>::zeros(k, k).unwrap();
    let mut u = Matrix::<Gf8B>::zeros(k, k).unwrap();
    for r in 0..k {
        for c in 0..k {
            let v = byte(&mut state);
            if c < r {
                l.set(r, c, v);
            }
            if c > r {
                u.set(r, c, v);
            }
        }
        u.set(r, r, byte(&mut state));
    }
    let b_naive = oracles::naive_noise::<Gf8B>(k, s, 0x33);
    let b = oracles::crate_matrix(&b_naive);
    let mut x = b.clone();
    gfm::dense::solve_lower_unit_assign(&mut x, &l);
    let mut l_full = l.clone();
    for i in 0..k {
        l_full.set(i, i, Elem::<Gf8B>::ONE);
    }
    let mut prod = Matrix::<Gf8B>::zeros(k, s).unwrap();
    gfm::dense::mul_into(&mut prod, &l_full, &x);
    assert_eq!(oracles::naive_of(&prod), b_naive, "L·X == B");

    let mut y = b;
    gfm::dense::solve_upper_assign(&mut y, &u);
    gfm::dense::mul_into(&mut prod, &u, &y);
    assert_eq!(oracles::naive_of(&prod), b_naive, "U·Y == B");
}

#[test]
fn inverse_round_trips_through_the_product() {
    let m_naive = oracles::naive_noise::<Gf8B>(5, 5, 0x77);
    let m = oracles::crate_matrix(&m_naive);
    let ple = Ple::decompose(m.clone());
    assert_eq!(ple.rank(), 5, "seed 0x77 must give an invertible matrix");
    let mut inv = Matrix::<Gf8B>::zeros(5, 5).unwrap();
    ple.inverse_into(&mut inv).unwrap();
    let mut prod = Matrix::<Gf8B>::zeros(5, 5).unwrap();
    gfm::dense::mul_into(&mut prod, &m, &inv);
    assert_eq!(
        oracles::naive_of(&prod),
        oracles::naive_of(&Matrix::<Gf8B>::identity(5).unwrap())
    );
}

#[test]
fn redecompose_replaces_the_matrix_in_place() {
    use gfm::internals::PleInternals;

    let a1: Matrix<Gf16> = oracles::crate_matrix(&oracles::naive_noise::<Gf16>(9, 9, 0xA1));
    let mut ple = Ple::decompose(a1);
    let a2: Matrix<Gf16> = oracles::crate_matrix(&oracles::naive_noise::<Gf16>(9, 9, 0xB2));
    let a2_rows = a2.rows();
    let fresh = Ple::decompose(a2.clone());
    ple.redecompose(|lu| {
        for r in 0..a2_rows {
            lu.row_mut(r).copy_from_slice(a2.row(r));
        }
    });
    assert_eq!(ple.rank(), fresh.rank());
    assert_eq!(ple.lu(), fresh.lu());
    assert_eq!(ple.p(), fresh.p());
    assert_eq!(ple.q(), fresh.q());
}

/// The physical half of the contract, behind `internals`: alignment, pitch,
/// zero padding, and index-only row exchange.
mod physical {
    use super::*;
    use common::straddling_dims;
    use common::{FanPaar8, FanPaar16, FanPaar64, Gf32};

    fn check_layout<F: FieldBuffer>() {
        let mut dims = sample_dims(0xFEED);
        dims.extend(straddling_dims(F::BYTES, ALIGN));
        for (rows, cols) in dims {
            let mut m = Matrix::<F>::zeros(rows, cols).unwrap();
            let live = cols * F::BYTES;
            assert_eq!(m.base_addr() % ALIGN, 0, "base at ({rows}, {cols})");
            assert_eq!(m.pitch() % ALIGN, 0, "pitch at ({rows}, {cols})");
            assert!(m.pitch() >= live, "pitch covers at ({rows}, {cols})");
            assert_padding_zero(&m);
            fill_noise(&mut m, 0x5EED);
            assert_padding_zero(&m);
            // A sweep of swaps and permutations must not disturb padding.
            let mut state = 0xD00D_u64;
            if rows > 0 {
                for _ in 0..rows * 2 {
                    m.swap_rows(draw(&mut state, rows), draw(&mut state, rows));
                }
            }
            assert_padding_zero(&m);
            m.apply_row_perm(&random_perm(rows, 0xCACA));
            assert_padding_zero(&m);
            m.compact_rows();
            assert_padding_zero(&m);
            for r in 0..rows {
                assert_eq!(m.physical_row_index(r), r, "compact resets the map");
            }
        }
    }

    fn assert_padding_zero<F: FieldBuffer>(m: &Matrix<F>) {
        let live = m.cols() * F::BYTES;
        for r in 0..m.rows() {
            let phys = m.physical_row_index(r);
            let row = &m.pitched_buffer()[phys * m.pitch()..(phys + 1) * m.pitch()];
            assert!(
                row[live..].iter().all(|&b| b == 0),
                "padding nonzero at row {r} of {:?}",
                m
            );
        }
    }

    #[test]
    fn layout_invariants_hold_for_all_fields() {
        check_layout::<Gf8B>();
        check_layout::<Gf16>();
        check_layout::<Gf32>();
        check_layout::<Gf64>();
        check_layout::<FanPaar8>();
        check_layout::<FanPaar16>();
        check_layout::<FanPaar32>();
        check_layout::<FanPaar64>();
    }

    #[test]
    fn swap_rows_moves_no_data() {
        let rows = 11;
        let mut m = Matrix::<Gf8B>::zeros(rows, 40).unwrap();
        fill_noise(&mut m, 0xBEE0);
        let physical_before = m.pitched_buffer().to_vec();
        let map_before: Vec<usize> = (0..rows).map(|r| m.physical_row_index(r)).collect();
        m.swap_rows(4, 9);
        // Byte-for-byte, the physical buffer is untouched.
        assert_eq!(m.pitched_buffer(), &physical_before[..]);
        // And only the two map entries exchanged places.
        for r in 0..rows {
            let expected = match r {
                4 => map_before[9],
                9 => map_before[4],
                _ => map_before[r],
            };
            assert_eq!(m.physical_row_index(r), expected, "row {r}");
        }
    }
}

#[test]
fn perm_and_small_preconditions_panic() {
    common::assert_panics_with("Perm::record_swap", || {
        Perm::identity(3).record_swap(1, 0);
    });
    common::assert_panics_with("Perm::apply", || {
        Perm::identity(2).apply(&mut [0usize; 3]);
    });
    common::assert_panics_with("Perm::apply_inv", || {
        Perm::identity(2).apply_inv(&mut [0usize; 3]);
    });
    common::assert_panics_with("Perm::compose", || {
        let _ = Perm::identity(2).compose(&Perm::identity(3));
    });
    common::assert_panics_with("SmallMatrix::get", || {
        let _ = SmallMatrix::<Gf8B, 3>::zeros().get(3, 0);
    });
    common::assert_panics_with("SmallMatrix::set", || {
        SmallMatrix::<Gf8B, 3>::zeros().set(0, 3, Elem::<Gf8B>::ONE);
    });
}

#[test]
fn upper_solve_zero_diagonal_leaves_the_rhs_untouched() {
    let mut u = Matrix::<Gf8B>::zeros(3, 3).unwrap();
    u.set(0, 1, Elem::<Gf8B>::ONE);
    u.set(1, 1, Elem::<Gf8B>::ONE);
    u.set(2, 2, Elem::<Gf8B>::ONE);
    let mut b = Matrix::<Gf8B>::zeros(3, 2).unwrap();
    fill_noise(&mut b, 0xBEEF);
    let before = b.clone();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        gfm::dense::solve_upper_assign(&mut b, &u);
    }));
    assert!(result.is_err(), "a zero diagonal must panic");
    assert_eq!(b, before, "the destination changed before the panic");
}

// Presentation-dependent dispatch: the compact one-byte shadow path is
// limited to the measured octet presentations (GF(2^8) over AES `0x11B`
// and RS `0x11D`); every other one-byte presentation takes the general
// `Elem<F>` path. All of them must agree with `Ple`.

fn check_small_solve_over<F: FieldBuffer, const K: usize>(seed: u64) {
    let matrix = oracles::crate_matrix(&oracles::naive_with_rank::<F>(K, K, K, seed));
    let rhs =
        Matrix::<F>::from_rows(K, 3, &noise(K * 3 * F::BYTES, 0x0052 ^ K as u64 ^ seed)).unwrap();
    let small = SmallMatrix::<F, K>::from_matrix(&matrix);
    assert_eq!(small.rank(), K, "fixture must be full rank");
    let mut small_out = Matrix::<F>::zeros(K, 3).unwrap();
    small.solve_into(&rhs, &mut small_out).unwrap();
    let mut ple_out = Matrix::<F>::zeros(K, 3).unwrap();
    Ple::decompose(matrix)
        .solve_into(&rhs, &mut ple_out, &mut SolveScratch::new())
        .unwrap();
    assert_eq!(small_out, ple_out, "solution mismatch at K={K}");
}

fn check_small_rank_over<F: FieldBuffer, const K: usize>(seed: u64) {
    let mut matrix = oracles::crate_matrix(&oracles::naive_with_rank::<F>(K, K, K, seed));
    for col in 0..K {
        matrix.set(K - 1, col, Elem::<F>::ZERO);
    }
    for row in 0..K {
        matrix.set(row, K - 1, Elem::<F>::ZERO);
    }
    let small = SmallMatrix::<F, K>::from_matrix(&matrix);
    assert_eq!(
        small.rank(),
        Ple::decompose(matrix).rank(),
        "rank mismatch at K={K}"
    );
}

#[test]
fn small_matrix_matches_ple_across_presentations() {
    check_small_solve_over::<common::Gf8D, 13>(0x1D01);
    check_small_solve_over::<common::Residue8, 13>(0x1D02);
    check_small_solve_over::<common::NormalGf8, 13>(0x1D03);
    check_small_solve_over::<common::Gf4Poly13, 13>(0x1D04);
    check_small_rank_over::<common::Gf8D, 17>(0x1D11);
    check_small_rank_over::<common::Residue8, 17>(0x1D12);
    check_small_rank_over::<common::NormalGf8, 17>(0x1D13);
    check_small_rank_over::<common::Gf4Poly13, 17>(0x1D14);
}

fn gather_reference<F: FieldBuffer>(m: &Matrix<F>, rows: &[u32], init: Option<&[u8]>) -> Vec<u8> {
    let mut out = vec![0u8; m.cols() * F::BYTES];
    for c in 0..m.cols() {
        let start = c * F::BYTES;
        let end = start + F::BYTES;
        let mut acc = match init {
            Some(bytes) => F::decode(&bytes[start..end]),
            None => Elem::<F>::ZERO,
        };
        for &r in rows {
            acc = acc.add(m.get(r as usize, c));
        }
        F::encode(&mut out[start..end], acc);
    }
    out
}

fn check_matrix_gather<F: FieldBuffer>(mut m: Matrix<F>, init: &[u8]) {
    let row_70: Vec<u32> = (0..70usize)
        .map(|i| ((i * 11 + 3) % m.rows()) as u32)
        .collect();
    let last = (m.rows() - 1) as u32;
    let small_multi = [2.min(last), 2.min(last), last, 2.min(last)];
    let cases: [&[u32]; 6] = [&[], &[0], &[1, last], &small_multi, &row_70[..33], &row_70];

    for round in 0..3 {
        if round == 1 {
            m.swap_rows(0, m.rows() - 1);
            m.swap_rows(2, m.rows() / 2);
        } else if round == 2 {
            m.compact_rows();
        }
        for rows in cases {
            let expected_into = gather_reference(&m, rows, None);
            let mut dst_into = vec![0xA5u8; m.cols() * F::BYTES];
            m.gather_rows_into(rows, &mut dst_into);
            assert!(fgf::ops::is_equal::<F>(&dst_into, &expected_into));

            let expected_add = gather_reference(&m, rows, Some(init));
            let mut dst_add = init.to_vec();
            m.gather_rows_add(rows, &mut dst_add);
            assert!(fgf::ops::is_equal::<F>(&dst_add, &expected_add));
        }
    }
}

#[test]
fn matrix_gather_rows_integration_checks() {
    for cols in [5usize, 32, 65] {
        let mut gf8 = Matrix::<Gf8B>::zeros(36, cols).unwrap();
        fill_noise(&mut gf8, 0x6A70 + cols as u64);
        check_matrix_gather(gf8, &noise(cols, 0x6A80 + cols as u64));

        let mut gf16 = Matrix::<Gf16>::zeros(36, cols).unwrap();
        fill_noise(&mut gf16, 0x6B70 + cols as u64);
        check_matrix_gather(gf16, &noise(cols * 2, 0x6B80 + cols as u64));

        let mut res = Matrix::<common::Residue8>::zeros(36, cols).unwrap();
        fill_noise(&mut res, 0x6C70 + cols as u64);
        check_matrix_gather(res, &noise(cols, 0x6C80 + cols as u64));
    }

    // Noncanonical Mersenne31 zero alias (0x7FFF_FFFF) + zero-column matrix.
    let mut m31_raw = Vec::with_capacity(4 * 3 * 4);
    for idx in 0..12u32 {
        let v = if idx == 0 { 0x7FFF_FFFF } else { idx * 7 + 1 };
        m31_raw.extend_from_slice(&v.to_le_bytes());
    }
    let m31 = Matrix::<common::Mersenne31>::from_rows(4, 3, &m31_raw).unwrap();
    check_matrix_gather(m31, &noise(3 * 4, 0x6D80));

    let zero_cols = Matrix::<Gf8B>::zeros(8, 0).unwrap();
    let mut empty = [];
    zero_cols.gather_rows_into(&[0, 3, 7], &mut empty);
    zero_cols.gather_rows_add(&[0, 3, 7], &mut empty);
}

#[test]
fn matrix_gather_rows_e3_panics_leave_dst_untouched() {
    let mut m = Matrix::<Gf8B>::zeros(4, 5).unwrap();
    fill_noise(&mut m, 0xE301);
    let sentinel = [0xA5, 0x5A, 0x3C, 0xC3, 0x7E];

    let mut dst = sentinel;
    common::assert_panics_with(
        "Matrix::gather_rows_into",
        std::panic::AssertUnwindSafe(|| {
            m.gather_rows_into(&[0, 4], &mut dst);
        }),
    );
    assert_eq!(dst, sentinel);

    common::assert_panics_with(
        "Matrix::gather_rows_add",
        std::panic::AssertUnwindSafe(|| {
            m.gather_rows_add(&[0, 4], &mut dst);
        }),
    );
    assert_eq!(dst, sentinel);

    let mut short = [0x11, 0x22, 0x33];
    common::assert_panics_with(
        "Matrix::gather_rows_into",
        std::panic::AssertUnwindSafe(|| {
            m.gather_rows_into(&[], &mut short);
        }),
    );
    assert_eq!(short, [0x11, 0x22, 0x33]);

    common::assert_panics_with(
        "Matrix::gather_rows_add",
        std::panic::AssertUnwindSafe(|| {
            m.gather_rows_add(&[0], &mut short);
        }),
    );
    assert_eq!(short, [0x11, 0x22, 0x33]);
}
