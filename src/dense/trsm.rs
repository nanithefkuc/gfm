//! Triangular solves, built on `fgf::ops` row kernels.
//!
//! [`solve_lower_unit_assign`] is the forward substitution for a unit lower
//! triangle; [`solve_upper_assign`] is the back substitution for an upper
//! triangle with a nonzero diagonal. Both overwrite the right-hand side:
//! the update `row_i -= f · row_t` is one [`ops::mul_add`] with the negated
//! factor, so the arithmetic is exactly the unblocked elimination's, term
//! for term.

use fgf::{FieldBuffer, FieldElem, ops};

use crate::dense::Matrix;

/// Solves `L·X = B` in place on `b`, where `l` is unit lower triangular:
/// its diagonal is implicitly one, entries above the diagonal are ignored,
/// and `l[(i, t)]` for `t < i` is the factor.
///
/// # Panics
///
/// Panics unless `l` is `k × k` and `b` is `k × s`.
#[track_caller]
pub fn solve_lower_unit_assign<F: FieldBuffer>(b: &mut Matrix<F>, l: &Matrix<F>) {
    assert_eq!(
        l.rows(),
        l.cols(),
        "solve_lower_unit_assign: triangle is {}x{}, not square",
        l.rows(),
        l.cols()
    );
    assert_eq!(
        b.rows(),
        l.rows(),
        "solve_lower_unit_assign: right-hand side has {} rows, triangle has {}",
        b.rows(),
        l.rows()
    );
    for i in 0..l.rows() {
        for t in 0..i {
            let f = l.get(i, t);
            if f.is_zero() {
                continue;
            }
            let (row_i, row_t) = b.two_live_rows(i, t);
            crate::row_ops::mul_add::<F>(row_i, f.neg(), row_t);
        }
    }
}

/// Solves `U·X = B` in place on `b`, where `u` is upper triangular with a
/// nonzero diagonal: `u[(i, t)]` for `t >= i` is the entry, entries below
/// the diagonal are ignored.
///
/// # Panics
///
/// Panics if the shapes are not `k × k` for `u` and `k × s` for `b`, or if
/// a diagonal entry of `u` is zero. In either case `b` is left unchanged.
#[track_caller]
pub fn solve_upper_assign<F: FieldBuffer>(b: &mut Matrix<F>, u: &Matrix<F>) {
    assert_eq!(
        u.rows(),
        u.cols(),
        "solve_upper_assign: triangle is {}x{}, not square",
        u.rows(),
        u.cols()
    );
    assert_eq!(
        b.rows(),
        u.rows(),
        "solve_upper_assign: right-hand side has {} rows, triangle has {}",
        b.rows(),
        u.rows()
    );
    // Reject a singular triangle before touching the right-hand side, so a
    // contract violation leaves the caller's destination unchanged.
    for i in 0..u.rows() {
        assert!(
            !u.get(i, i).is_zero(),
            "solve_upper_assign: zero diagonal entry at row {i}"
        );
    }
    for i in (0..u.rows()).rev() {
        for t in (i + 1)..u.rows() {
            let f = u.get(i, t);
            if f.is_zero() {
                continue;
            }
            let (row_i, row_t) = b.two_live_rows(i, t);
            crate::row_ops::mul_add::<F>(row_i, f.neg(), row_t);
        }
        let d = u.get(i, i);
        if !d.is_one() {
            ops::mul_assign::<F>(b.row_mut(i), d.inv());
        }
    }
}
