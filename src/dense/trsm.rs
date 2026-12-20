//! Triangular solves, recursively blocked onto Level-3 `fgf::ops` matrix
//! kernels above [`TRSM_BLOCK`] and `fgf::ops` row kernels at the leaves.
//!
//! [`solve_lower_unit_assign`] is the forward substitution for a unit lower
//! triangle; [`solve_upper_assign`] is the back substitution for an upper
//! triangle with a nonzero diagonal. Both overwrite the right-hand side.

use fgf::{FieldBuffer, FieldElem, ops};

use crate::dense::Matrix;
use crate::dense::gemm::{
    MatrixWork, has_non_unit_lower, has_non_unit_upper, sub_mul_self_stack, sub_mul_self_with,
};

/// Leaf order for recursive block triangular solves.
pub(crate) const TRSM_BLOCK: usize = 16;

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
    let k = l.rows();
    if k <= TRSM_BLOCK {
        solve_lower_unit_base(b, l, 0, k);
        return;
    }
    let mut work = MatrixWork::<F>::new();
    solve_lower_unit_range_with(b, l, 0, k, &mut work);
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
    let k = u.rows();
    if k <= TRSM_BLOCK {
        solve_upper_base(b, u, 0, k);
        return;
    }
    let mut work = MatrixWork::<F>::new();
    solve_upper_range_with(b, u, 0, k, &mut work);
}

/// Solves `l[lo..hi, lo..hi] · x[lo..hi] = b[lo..hi]` in place using `work`.
pub(crate) fn solve_lower_unit_range_with<F: FieldBuffer>(
    b: &mut Matrix<F>,
    l: &Matrix<F>,
    lo: usize,
    hi: usize,
    work: &mut MatrixWork<F>,
) {
    let n = hi - lo;
    if n <= TRSM_BLOCK || !has_non_unit_lower(l, lo, hi) {
        solve_lower_unit_base(b, l, lo, hi);
        return;
    }
    let mid = lo + n / 2;
    solve_lower_unit_range_with(b, l, lo, mid, work);
    let col_bytes = 0..(b.cols() * F::BYTES);
    sub_mul_self_with(b, mid..hi, l, lo..mid, col_bytes, work);
    solve_lower_unit_range_with(b, l, mid, hi, work);
}

/// Solves `u[lo..hi, lo..hi] · x[lo..hi] = b[lo..hi]` in place using `work`.
pub(crate) fn solve_upper_range_with<F: FieldBuffer>(
    b: &mut Matrix<F>,
    u: &Matrix<F>,
    lo: usize,
    hi: usize,
    work: &mut MatrixWork<F>,
) {
    let n = hi - lo;
    if n <= TRSM_BLOCK || !has_non_unit_upper(u, lo, hi) {
        solve_upper_base(b, u, lo, hi);
        return;
    }
    let mid = lo + n / 2;
    solve_upper_range_with(b, u, mid, hi, work);
    let col_bytes = 0..(b.cols() * F::BYTES);
    sub_mul_self_with(b, lo..mid, u, mid..hi, col_bytes, work);
    solve_upper_range_with(b, u, lo, mid, work);
}

/// Zero-heap-allocation counterpart of [`solve_lower_unit_range_with`].
pub(crate) fn solve_lower_unit_range_stack<F: FieldBuffer>(
    b: &mut Matrix<F>,
    l: &Matrix<F>,
    lo: usize,
    hi: usize,
) {
    let n = hi - lo;
    if n <= TRSM_BLOCK || !has_non_unit_lower(l, lo, hi) {
        solve_lower_unit_base(b, l, lo, hi);
        return;
    }
    let mid = lo + n / 2;
    solve_lower_unit_range_stack(b, l, lo, mid);
    let col_bytes = 0..(b.cols() * F::BYTES);
    sub_mul_self_stack(b, mid..hi, l, lo..mid, col_bytes);
    solve_lower_unit_range_stack(b, l, mid, hi);
}

/// Zero-heap-allocation counterpart of [`solve_upper_range_with`].
pub(crate) fn solve_upper_range_stack<F: FieldBuffer>(
    b: &mut Matrix<F>,
    u: &Matrix<F>,
    lo: usize,
    hi: usize,
) {
    let n = hi - lo;
    if n <= TRSM_BLOCK || !has_non_unit_upper(u, lo, hi) {
        solve_upper_base(b, u, lo, hi);
        return;
    }
    let mid = lo + n / 2;
    solve_upper_range_stack(b, u, mid, hi);
    let col_bytes = 0..(b.cols() * F::BYTES);
    sub_mul_self_stack(b, lo..mid, u, mid..hi, col_bytes);
    solve_upper_range_stack(b, u, lo, mid);
}

pub(crate) fn solve_lower_unit_base<F: FieldBuffer>(
    b: &mut Matrix<F>,
    l: &Matrix<F>,
    lo: usize,
    hi: usize,
) {
    let elem = F::BYTES;
    for i in lo..hi {
        let l_row = l.row(i);
        for t in lo..i {
            let f = F::decode(&l_row[t * elem..(t + 1) * elem]);
            if f.is_zero() {
                continue;
            }
            let (row_i, row_t) = b.two_live_rows(i, t);
            crate::row_ops::sub_mul_add::<F>(row_i, f, row_t);
        }
    }
}

pub(crate) fn solve_upper_base<F: FieldBuffer>(
    b: &mut Matrix<F>,
    u: &Matrix<F>,
    lo: usize,
    hi: usize,
) {
    let elem = F::BYTES;
    for i in (lo..hi).rev() {
        let u_row = u.row(i);
        for t in (i + 1)..hi {
            let f = F::decode(&u_row[t * elem..(t + 1) * elem]);
            if f.is_zero() {
                continue;
            }
            let (row_i, row_t) = b.two_live_rows(i, t);
            crate::row_ops::sub_mul_add::<F>(row_i, f, row_t);
        }
        let d = F::decode(&u_row[i * elem..(i + 1) * elem]);
        if !d.is_one() {
            ops::mul_assign::<F>(b.row_mut(i), d.inv());
        }
    }
}
