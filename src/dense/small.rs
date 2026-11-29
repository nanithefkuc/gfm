#![allow(clippy::needless_range_loop)]

//! Compact square matrices for dense blocks of order at most 64.
//!
//! The const order removes pitch, row-map, and heap-allocation overhead from
//! the small dense blocks produced by inactivation. Field arithmetic remains
//! `fgf`'s; packed right-hand-side row operations use `fgf::ops`.
//!
//! The order bound makes this a second, deliberately bounded pivot loop in
//! the dense domain, beside [`Ple`](crate::dense::Ple)'s: it is retained on the
//! comparison recorded in `BENCHMARKS.md`, and the carve-out is stated in
//! the crate's `AGENTS.md`.
//!
//! The compact one-byte shadow path (`one_byte` storage and
//! [`Self::solve_one_byte`]) applies only to the measured octet
//! presentations — GF(2^8) over AES `0x11B` and RS `0x11D`. Every other
//! `FieldBuffer`, including one-byte prime residues, Normal/Cantor GF(2^8),
//! and sub-octet binary fields, uses the general `Elem<F>` path.

use core::fmt;

use fgf::{Elem, FieldBuffer, FieldElem, ops};

use crate::SingularError;
use crate::dense::Matrix;

/// A compact, stack-owned `K × K` matrix of order at most 64.
///
/// The order bound is checked at compile time: constructing a
/// `SmallMatrix` with `K > 64` does not build.
///
/// ```compile_fail
/// use fgf::FiniteField;
/// use fgf::binary::{AES, Polynomial};
///
/// type Gf8 = FiniteField<2, 8, Polynomial<AES>>;
/// let _ = gfm::dense::SmallMatrix::<Gf8, 65>::zeros();
/// ```
#[derive(Clone)]
pub struct SmallMatrix<F: FieldBuffer, const K: usize> {
    data: [[Elem<F>; K]; K],
    one_byte: [[u8; K]; K],
}

impl<F: FieldBuffer, const K: usize> SmallMatrix<F, K> {
    const ORDER_WITHIN_BOUND: () = assert!(K <= 64, "SmallMatrix order exceeds 64");

    /// A zero matrix.
    #[must_use]
    pub fn zeros() -> Self {
        let () = Self::ORDER_WITHIN_BOUND;
        Self {
            data: [[Elem::<F>::ZERO; K]; K],
            one_byte: [[0; K]; K],
        }
    }

    /// Copies a `K × K` dense matrix into compact storage.
    ///
    /// # Panics
    ///
    /// Panics unless `matrix` is `K × K`.
    #[must_use]
    #[track_caller]
    pub fn from_matrix(matrix: &Matrix<F>) -> Self {
        assert_eq!(
            matrix.rows(),
            K,
            "SmallMatrix::from_matrix: matrix has {} rows, expected {K}",
            matrix.rows()
        );
        assert_eq!(
            matrix.cols(),
            K,
            "SmallMatrix::from_matrix: matrix has {} columns, expected {K}",
            matrix.cols()
        );
        let mut result = Self::zeros();
        for row in 0..K {
            for col in 0..K {
                result.set(row, col, matrix.get(row, col));
            }
        }
        result
    }

    /// The element at `(row, col)`.
    ///
    /// # Panics
    ///
    /// Panics if `row` or `col` is outside `0..K`.
    #[must_use]
    #[track_caller]
    pub fn get(&self, row: usize, col: usize) -> Elem<F> {
        assert!(
            row < K && col < K,
            "SmallMatrix::get: index ({row}, {col}) out of bounds for {K}x{K}"
        );
        self.data[row][col]
    }

    /// Sets the element at `(row, col)`.
    ///
    /// # Panics
    ///
    /// Panics if `row` or `col` is outside `0..K`.
    #[track_caller]
    pub fn set(&mut self, row: usize, col: usize, value: Elem<F>) {
        assert!(
            row < K && col < K,
            "SmallMatrix::set: index ({row}, {col}) out of bounds for {K}x{K}"
        );
        self.data[row][col] = value;
        // Presentation-dependent dispatch keys on the measured octet
        // presentations (GF(2^8) over AES `0x11B` and RS `0x11D`), not on
        // `F::BYTES == 1`; other one-byte presentations take the general
        // `Elem<F>` path.
        if crate::blocking::is_measured_octet::<F>() {
            F::encode(&mut self.one_byte[row][col..=col], value);
        }
    }

    /// Computes the rank without allocating.
    #[must_use]
    pub fn rank(&self) -> usize {
        let mut a = self.data;
        let mut rank = 0;
        while rank < K {
            let mut pivot = None;
            'search: for col in rank..K {
                for row in rank..K {
                    if !a[row][col].is_zero() {
                        pivot = Some((row, col));
                        break 'search;
                    }
                }
            }
            let Some((pivot_row, pivot_col)) = pivot else {
                break;
            };
            a.swap(rank, pivot_row);
            if pivot_col != rank {
                for row in &mut a {
                    row.swap(rank, pivot_col);
                }
            }
            let inverse = a[rank][rank].inv();
            for row in (rank + 1)..K {
                let entry = a[row][rank];
                if entry.is_zero() {
                    continue;
                }
                let factor = entry.mul(inverse);
                a[row][rank] = factor;
                for col in (rank + 1)..K {
                    a[row][col] = a[row][col].sub(factor.mul(a[rank][col]));
                }
            }
            rank += 1;
        }
        rank
    }
    fn solve_one_byte(&self, rhs: &Matrix<F>, out: &mut Matrix<F>) -> Result<(), SingularError> {
        let mut a = self.one_byte;
        for row in 0..K {
            out.row_mut(row).copy_from_slice(rhs.row(row));
        }
        for pivot in 0..K {
            let Some(found) = (pivot..K).find(|&row| !F::decode(&a[row][pivot..=pivot]).is_zero())
            else {
                return Err(SingularError {
                    rank: self.rank(),
                    order: K,
                });
            };
            if found != pivot {
                a.swap(found, pivot);
                out.swap_rows(found, pivot);
            }
            let pivot_value = F::decode(&a[pivot][pivot..=pivot]);
            let inverse = pivot_value.inv();
            for row in (pivot + 1)..K {
                let entry = F::decode(&a[row][pivot..=pivot]);
                if entry.is_zero() {
                    continue;
                }
                let factor = entry.mul(inverse);
                F::encode(&mut a[row][pivot..=pivot], factor);
                let prepared = ops::Coeff::<F>::new(factor.neg());
                let (row_dst, row_src) = two_array_rows(&mut a, row, pivot);
                ops::mul_add_with::<F>(&mut row_dst[pivot + 1..], &prepared, &row_src[pivot + 1..]);
                let (rhs_dst, rhs_src) = out.two_live_rows(row, pivot);
                ops::mul_add_with::<F>(rhs_dst, &prepared, rhs_src);
            }
        }
        for pivot in (0..K).rev() {
            for term in (pivot + 1)..K {
                let factor = F::decode(&a[pivot][term..=term]);
                if !factor.is_zero() {
                    let (rhs_dst, rhs_src) = out.two_live_rows(pivot, term);
                    crate::row_ops::mul_add::<F>(rhs_dst, factor.neg(), rhs_src);
                }
            }
            let pivot_value = F::decode(&a[pivot][pivot..=pivot]);
            if !pivot_value.is_one() {
                ops::mul_assign::<F>(out.row_mut(pivot), pivot_value.inv());
            }
        }
        Ok(())
    }

    /// Solves the full-rank square system `self * x = rhs` into `out`.
    ///
    /// The right-hand side and output may have any common column count. Packed
    /// row updates are delegated to `fgf::ops`; the compact coefficient block
    /// never prepares a vector-kernel table.
    ///
    /// # Errors
    ///
    /// [`SingularError`] if the coefficient matrix is rank-deficient. `out`
    /// may be modified in that case.
    ///
    /// # Panics
    ///
    /// Panics unless `rhs` and `out` both have `K` rows and equal column
    /// counts.
    #[track_caller]
    pub fn solve_into(&self, rhs: &Matrix<F>, out: &mut Matrix<F>) -> Result<(), SingularError> {
        assert_eq!(
            rhs.rows(),
            K,
            "SmallMatrix::solve_into: right-hand side has {} rows, expected {K}",
            rhs.rows()
        );
        assert_eq!(
            out.rows(),
            K,
            "SmallMatrix::solve_into: solution has {} rows, expected {K}",
            out.rows()
        );
        assert_eq!(
            rhs.cols(),
            out.cols(),
            "SmallMatrix::solve_into: right-hand side has {} columns, solution has {}",
            rhs.cols(),
            out.cols()
        );
        // The compact-block crossover is an algorithm selection measured on
        // the octet presentations (see `BENCHMARKS.md`), gated on the exact
        // measured types — not on `F::BYTES == 1`.
        if crate::blocking::is_measured_octet::<F>() {
            return self.solve_one_byte(rhs, out);
        }
        let mut a = self.data;
        for row in 0..K {
            out.row_mut(row).copy_from_slice(rhs.row(row));
        }
        for pivot in 0..K {
            let Some(found) = (pivot..K).find(|&row| !a[row][pivot].is_zero()) else {
                return Err(SingularError {
                    rank: self.rank(),
                    order: K,
                });
            };
            if found != pivot {
                a.swap(found, pivot);
                out.swap_rows(found, pivot);
            }
            let inverse = a[pivot][pivot].inv();
            if !a[pivot][pivot].is_one() {
                for col in pivot..K {
                    a[pivot][col] = a[pivot][col].mul(inverse);
                }
                ops::mul_assign::<F>(out.row_mut(pivot), inverse);
            }
            for row in 0..K {
                if row == pivot {
                    continue;
                }
                let factor = a[row][pivot];
                if factor.is_zero() {
                    continue;
                }
                a[row][pivot] = Elem::<F>::ZERO;
                for col in (pivot + 1)..K {
                    a[row][col] = a[row][col].sub(factor.mul(a[pivot][col]));
                }
                let (row_dst, row_src) = out.two_live_rows(row, pivot);
                crate::row_ops::mul_add::<F>(row_dst, factor.neg(), row_src);
            }
        }
        Ok(())
    }
}

fn two_array_rows<T, const K: usize>(
    rows: &mut [[T; K]; K],
    a: usize,
    b: usize,
) -> (&mut [T; K], &mut [T; K]) {
    debug_assert_ne!(a, b);
    let (lo, hi) = if a < b { (a, b) } else { (b, a) };
    let (head, tail) = rows.split_at_mut(hi);
    let row_lo = &mut head[lo];
    let row_hi = &mut tail[0];
    if a < b {
        (row_lo, row_hi)
    } else {
        (row_hi, row_lo)
    }
}

impl<F: FieldBuffer, const K: usize> fmt::Debug for SmallMatrix<F, K> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SmallMatrix")
            .field("field", &F::NAME)
            .field("order", &K)
            .finish_non_exhaustive()
    }
}

impl<F: FieldBuffer, const K: usize> Default for SmallMatrix<F, K> {
    fn default() -> Self {
        Self::zeros()
    }
}
