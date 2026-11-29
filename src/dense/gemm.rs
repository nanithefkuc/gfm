//! Matrix multiply, built on `fgf::ops` row kernels.
//!
//! `C = A·B` one destination row at a time: each term is one
//! [`fgf::ops::mul_add`] with the coefficient read from `A`. Zero coefficients are
//! skipped before the kernel call, so the per-row cost scales with the
//! nonzero weight of `A`'s row, not its width. Every multiplication goes
//! through `fgf`; nothing here re-hosts field arithmetic.

use fgf::{FieldBuffer, FieldElem};

use crate::dense::Matrix;

/// `out = A · B`.
///
/// Writes every cell of `out`; its previous contents do not matter.
///
/// # Panics
///
/// Panics unless `out` is `a.rows × b.cols` and `a.cols == b.rows`.
#[track_caller]
pub fn mul_into<F: FieldBuffer>(out: &mut Matrix<F>, a: &Matrix<F>, b: &Matrix<F>) {
    check_shapes("mul_into", out, a, b);
    for r in 0..out.rows() {
        out.row_mut(r).fill(0);
    }
    mul_add(out, a, b);
}

/// `C += A · B`, accumulating into `C`.
///
/// # Panics
///
/// Panics unless `c` is `a.rows × b.cols` and `a.cols == b.rows`.
#[track_caller]
pub fn mul_add<F: FieldBuffer>(c: &mut Matrix<F>, a: &Matrix<F>, b: &Matrix<F>) {
    check_shapes("mul_add", c, a, b);
    for i in 0..c.rows() {
        for t in 0..a.cols() {
            let f = a.get(i, t);
            if f.is_zero() {
                continue;
            }
            crate::row_ops::mul_add::<F>(c.row_mut(i), f, b.row(t));
        }
    }
}

#[track_caller]
fn check_shapes<F: FieldBuffer>(op: &str, c: &Matrix<F>, a: &Matrix<F>, b: &Matrix<F>) {
    assert_eq!(
        (c.rows(), c.cols()),
        (a.rows(), b.cols()),
        "{op}: output is {}x{}, expected {}x{}",
        c.rows(),
        c.cols(),
        a.rows(),
        b.cols()
    );
    assert_eq!(
        a.cols(),
        b.rows(),
        "{op}: left operand has {} columns, right operand has {} rows",
        a.cols(),
        b.rows()
    );
}
