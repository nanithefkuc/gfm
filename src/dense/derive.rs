//! The derived queries: every one a reader of a cached [`Ple`], none an
//! elimination of its own (the one-elimination invariant).
//!
//! With `P·A·Q = L·U`, where `P` and `Q` apply the recorded row and column
//! exchanges:
//!
//! - `det` is the permutation-sign product `sign(P)·sign(Q)` times the
//!   product of `U`'s diagonal — the signs are one in characteristic two,
//!   and the product is zero exactly when the rank is short of the order;
//! - a solve is `x = Q·U⁻¹·L⁻¹·P·b`: permute, forward-substitute the unit
//!   triangle, check the tail for consistency, back-substitute, permute;
//! - an inverse is the same pipeline applied to the identity;
//! - the kernel basis lives at the free column positions of the permuted
//!   system, back-substituted row-wise through `U`, then un-permuted.
//!
//! The substitutions add the negated elimination factors, so every result
//! holds over any `fgf` field; in characteristic two negation is the
//! identity and the arithmetic is the XOR the binary fields share.

use fgf::{Elem, FieldBuffer, FieldElem, ops};

use crate::dense::gemm::{MatrixWork, add_self_unit, sub_mul_self_with};
use crate::dense::trsm::{
    TRSM_BLOCK, solve_lower_unit_base, solve_lower_unit_range_stack, solve_lower_unit_range_with,
    solve_upper_base, solve_upper_range_stack, solve_upper_range_with,
};
use crate::dense::{Matrix, Ple};
use crate::{InconsistentError, SingularError};

/// Reusable workspace for [`Ple::solve_into`].
///
/// Holds the eliminated right-hand side (`m × s`) and Level-3 tile scratch.
/// Grow-only: solving repeatedly with the same shape allocates nothing.
pub struct SolveScratch<F: FieldBuffer> {
    ws: Option<Matrix<F>>,
    work: MatrixWork<F>,
}

impl<F: FieldBuffer> SolveScratch<F> {
    /// An empty scratch.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            ws: None,
            work: MatrixWork::new(),
        }
    }

    fn ensure(&mut self, rows: usize, cols: usize) -> (&mut Matrix<F>, &mut MatrixWork<F>) {
        let needs_new = match &self.ws {
            Some(ws) => ws.rows() != rows || ws.cols() != cols,
            None => true,
        };
        if needs_new {
            self.ws = Some(
                Matrix::zeros(rows, cols)
                    .unwrap_or_else(|_| unreachable!("shape comes from an existing matrix")),
            );
        }
        if rows > TRSM_BLOCK {
            self.work.prealloc();
        }
        (
            self.ws.as_mut().unwrap_or_else(|| unreachable!()),
            &mut self.work,
        )
    }
}

impl<F: FieldBuffer> Default for SolveScratch<F> {
    fn default() -> Self {
        Self::new()
    }
}

impl<F: FieldBuffer> core::fmt::Debug for SolveScratch<F> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SolveScratch").finish_non_exhaustive()
    }
}

impl<F: FieldBuffer> Ple<F> {
    /// The determinant: the permutation signs times the product of `U`'s
    /// diagonal for a full-rank square matrix, zero otherwise. In
    /// characteristic two the signs are one and drop out.
    ///
    /// # Panics
    ///
    /// Panics if the decomposed matrix is not square.
    #[must_use]
    #[track_caller]
    pub fn det(&self) -> Elem<F> {
        assert_eq!(
            self.rows(),
            self.cols(),
            "Ple::det: matrix is {}x{}, not square",
            self.rows(),
            self.cols()
        );
        if self.rank() < self.rows() {
            return Elem::<F>::ZERO;
        }
        let mut d = Elem::<F>::ONE;
        let lu = self.lu_matrix();
        for k in 0..self.rank() {
            d = d.mul(lu.get(k, k));
        }
        if self.p_perm().parity() != self.q_perm().parity() {
            d = d.neg();
        }
        d
    }

    /// The reduced row echelon form of the decomposed matrix, written into
    /// `out` (`m × n`, bottom `m - rank` rows zero).
    ///
    /// `out` is filled from the echelon form with the column permutation
    /// undone — RREF is not invariant under column permutation, so the
    /// reduction runs in the original column order — and then Gauss–Jordan
    /// back-substitution through the pivot columns.
    ///
    /// # Panics
    ///
    /// Panics unless `out` is `m × n`.
    #[track_caller]
    pub fn rref_into(&self, out: &mut Matrix<F>) {
        let (rows, cols, rank) = (self.rows(), self.cols(), self.rank());
        assert_eq!(
            (out.rows(), out.cols()),
            (rows, cols),
            "Ple::rref_into: output is {}x{}, expected {rows}x{cols}",
            out.rows(),
            out.cols(),
        );
        for row in 0..rows {
            out.row_mut(row).fill(0);
        }
        let lu = self.lu_matrix();
        let live_bytes = cols * F::BYTES;
        for piv in 0..rank {
            // Copy the U echelon row; the stored L multipliers below the
            // diagonal (permuted columns `0..piv`) are not part of the
            // echelon form and must not enter the back-substitution.
            out.row_mut(piv).copy_from_slice(&lu.row(piv)[..live_bytes]);
            out.row_mut(piv)[..piv * F::BYTES].fill(0);
        }
        // Undo the column permutation on the active prefix so the reduction
        // runs in the original column order; RREF(E·Q⁻¹) is not RREF(E)·Q⁻¹.
        if cols == self.q_perm().len() {
            out.apply_col_perm_inv(self.q_perm());
        } else {
            for (i, &j) in self.q_perm().swaps()[..cols].iter().enumerate().rev() {
                if i != j {
                    out.swap_cols(i, j);
                }
            }
        }
        for piv in (0..rank).rev() {
            let pivot_col = self.q_perm().image_at(piv);
            let pivot_val = out.get(piv, pivot_col);
            if !pivot_val.is_one() {
                ops::mul_assign::<F>(out.row_mut(piv), pivot_val.inv());
            }
            for row in 0..piv {
                let factor = out.get(row, pivot_col);
                if factor.is_zero() {
                    continue;
                }
                let (row_dst, row_src) = out.two_live_rows(row, piv);
                crate::row_ops::mul_add::<F>(row_dst, factor.neg(), row_src);
            }
        }
    }

    /// A basis of the right kernel `A·x = 0`, written into `out`
    /// (`n × (n - rank)`), one basis vector per output column.
    ///
    /// Basis column `j` corresponds to the `(rank + j)`-th column of the
    /// permuted system: it has a one at the original index of that column
    /// and zeros at every other free position. This is the documented basis
    /// convention; the GF(2) domain produces the same one.
    ///
    /// Back-substitution runs row-wise across all kernel columns at once
    /// through `fgf::ops` row kernels.
    ///
    /// # Panics
    ///
    /// Panics unless `out` is `n × (n - rank)`.
    #[track_caller]
    pub fn right_kernel_into(&self, out: &mut Matrix<F>) {
        let (cols, rank) = (self.cols(), self.rank());
        let nullity = cols - rank;
        assert_eq!(
            (out.rows(), out.cols()),
            (cols, nullity),
            "Ple::right_kernel_into: output is {}x{}, expected {cols}x{nullity}",
            out.rows(),
            out.cols(),
        );
        for row in 0..cols {
            out.row_mut(row).fill(0);
        }
        if nullity == 0 {
            return;
        }
        for col in 0..nullity {
            out.set(rank + col, col, Elem::<F>::ONE);
        }
        let lu = self.lu_matrix();
        let free_start = rank * F::BYTES;
        let free_end = cols * F::BYTES;
        for piv in (0..rank).rev() {
            out.row_mut(piv)
                .copy_from_slice(&lu.row(piv)[free_start..free_end]);
            for term in (piv + 1)..rank {
                let factor = lu.get(piv, term);
                if factor.is_zero() {
                    continue;
                }
                let (row_dst, row_src) = out.two_live_rows(piv, term);
                crate::row_ops::mul_add::<F>(row_dst, factor, row_src);
            }
            let scale = lu.get(piv, piv).inv().neg();
            if !scale.is_one() {
                ops::mul_assign::<F>(out.row_mut(piv), scale);
            }
        }
        // x = Q·z: un-permute the active solution entries across all columns.
        for (i, &j) in self.q_perm().swaps()[..cols].iter().enumerate().rev() {
            if i != j {
                out.swap_rows(i, j);
            }
        }
    }

    /// Computes one basis vector of the right kernel `A·x = 0`, writing its
    /// `cols()` entries into `out` without materializing the full kernel
    /// matrix.
    ///
    /// The returned vector equals column `free_index` of
    /// [`Ple::right_kernel_into`]: it corresponds to the `(rank + free_index)`-th
    /// column of the permuted system, with a one at that column's original
    /// index and zeros at every other free position. Performs zero heap
    /// allocations.
    ///
    /// # Panics
    ///
    /// Panics if `free_index >= cols() - rank()` or if `out.len() != cols()`.
    /// Both checks run before writing any element of `out`.
    #[track_caller]
    pub fn right_kernel_column_into(&self, free_index: usize, out: &mut [Elem<F>]) {
        let (cols, rank) = (self.cols(), self.rank());
        let nullity = cols - rank;
        assert!(
            free_index < nullity,
            "Ple::right_kernel_column_into: free index {free_index} out of bounds for nullity {nullity}"
        );
        assert_eq!(
            out.len(),
            cols,
            "Ple::right_kernel_column_into: output length {} does not match {cols} columns",
            out.len()
        );
        self.write_right_kernel_pos(rank + free_index, rank, out);
    }

    /// Computes the right-kernel basis vector (`A·x = 0`) associated with
    /// original free column `col`, writing its `cols()` entries into `out`
    /// without materializing the full kernel matrix or a second
    /// factorization.
    ///
    /// The returned vector equals the column of [`Ple::right_kernel_into`]
    /// corresponding to original column `col`: it has a one at `col`, zeros at
    /// every other free position and at every index strictly greater than
    /// `col`, and depends only on the pivots preceding `col` in the column
    /// rank profile. Performs zero heap allocations.
    ///
    /// # Panics
    ///
    /// Panics if `out.len() != cols()`, if `col >= cols()`, or if `col` is a
    /// pivot column of this factorization. All checks run before writing any
    /// element of `out`.
    #[track_caller]
    pub fn right_kernel_for_column_into(&self, col: usize, out: &mut [Elem<F>]) {
        let (cols, rank) = (self.cols(), self.rank());
        assert_eq!(
            out.len(),
            cols,
            "Ple::right_kernel_for_column_into: output length {} does not match {cols} columns",
            out.len()
        );
        assert!(
            col < cols,
            "Ple::right_kernel_for_column_into: column {col} out of bounds for {cols} columns"
        );
        // Walk the column swaps forward to recover `pos = Q⁻¹(col)`.
        let mut pos = col;
        for (i, &j) in self.q_perm().swaps()[..rank].iter().enumerate() {
            if pos == i {
                pos = j;
            } else if pos == j {
                pos = i;
            }
        }
        assert!(
            pos >= rank,
            "Ple::right_kernel_for_column_into: column {col} is a pivot column"
        );
        let piv_limit = self.col_rank_profile().partition_point(|&p| p < col);
        self.write_right_kernel_pos(pos, piv_limit, out);
    }

    fn write_right_kernel_pos(&self, pos: usize, piv_limit: usize, out: &mut [Elem<F>]) {
        let rank = self.rank();
        out.fill(Elem::<F>::ZERO);
        let lu = self.lu_matrix();
        for piv in (0..piv_limit).rev() {
            let mut acc = lu.get(piv, pos);
            for (term, &already) in out.iter().enumerate().take(piv_limit).skip(piv + 1) {
                if already.is_zero() {
                    continue;
                }
                acc = acc.add(lu.get(piv, term).mul(already));
            }
            if !acc.is_zero() {
                let pivot = lu.get(piv, piv);
                out[piv] = acc.neg().mul(pivot.inv());
            }
        }
        out[pos] = Elem::<F>::ONE;
        // x = Q·z: un-permute the active solution entries across pivot swaps.
        for (i, &j) in self.q_perm().swaps()[..rank].iter().enumerate().rev() {
            if i != j {
                out.swap(i, j);
            }
        }
    }

    /// Solves `A·x = b` for `b` (`m × s`), writing `x` (`n × s`).
    ///
    /// Rank-deficient systems are answered with the solution whose free
    /// variables are zero.
    ///
    /// # Errors
    ///
    /// [`InconsistentError`] if the system has no solution. `row` indexes an
    /// original row of `A` that contradicts the equations the solver kept as
    /// its basis; which inconsistent row is reported is unspecified. `out`
    /// is left untouched in that case.
    ///
    /// # Panics
    ///
    /// Panics unless `rhs` is `m × s` and `out` is `n × s` for some `s`.
    #[track_caller]
    pub fn solve_into(
        &self,
        rhs: &Matrix<F>,
        out: &mut Matrix<F>,
        scratch: &mut SolveScratch<F>,
    ) -> Result<(), InconsistentError> {
        let (rows, cols, rank) = (self.rows(), self.cols(), self.rank());
        assert_eq!(
            rhs.rows(),
            rows,
            "Ple::solve_into: right-hand side has {} rows, expected {rows}",
            rhs.rows()
        );
        assert_eq!(
            out.rows(),
            cols,
            "Ple::solve_into: solution has {} rows, expected {cols}",
            out.rows()
        );
        assert_eq!(
            rhs.cols(),
            out.cols(),
            "Ple::solve_into: right-hand side has {} columns, solution has {}",
            rhs.cols(),
            out.cols()
        );
        let nrhs = rhs.cols();
        let lu = self.lu_matrix();
        let (ws, work) = scratch.ensure(rows, nrhs);
        for row in 0..rows {
            ws.row_mut(row).copy_from_slice(rhs.row(row));
        }
        for (i, &j) in self.p_perm().swaps()[..rows].iter().enumerate() {
            if i != j {
                ws.swap_rows(i, j);
            }
        }
        // Forward substitution through the unit triangle L: b̂ = L⁻¹(P·b).
        if self.is_unit_char2() {
            solve_lower_unit_base(ws, lu, 0, rank);
            if rank < rows {
                let col_bytes = 0..(nrhs * F::BYTES);
                add_self_unit(ws, rank..rows, lu, 0..rank, col_bytes);
            }
        } else {
            solve_lower_unit_range_with(ws, lu, 0, rank, work);
            // Eliminate the dependent tail rows against b̂[0..rank].
            if rank < rows {
                let col_bytes = 0..(nrhs * F::BYTES);
                sub_mul_self_with(ws, rank..rows, lu, 0..rank, col_bytes, work);
            }
        }
        // Consistency: the eliminated tail rows must vanish on the right too.
        for row in rank..rows {
            if !ops::is_zero::<F>(ws.row(row)) {
                return Err(InconsistentError {
                    row: self.p_perm().image_at(row),
                });
            }
        }
        // Back substitution through U into the permuted solution order.
        for row in rank..cols {
            out.row_mut(row).fill(0);
        }
        for piv in 0..rank {
            out.row_mut(piv).copy_from_slice(ws.row(piv));
        }
        if self.is_unit_char2() {
            solve_upper_base(out, lu, 0, rank);
        } else {
            solve_upper_range_with(out, lu, 0, rank, work);
        }
        for (i, &j) in self.q_perm().swaps()[..cols].iter().enumerate().rev() {
            if i != j {
                out.swap_rows(i, j);
            }
        }
        Ok(())
    }

    /// Inverts the decomposed matrix, writing `A⁻¹` into `out` (`n × n`).
    ///
    /// # Errors
    ///
    /// [`SingularError`] with the found rank and the order if the matrix is
    /// rank-deficient; `out` is left untouched in that case.
    ///
    /// # Panics
    ///
    /// Panics unless the decomposed matrix and `out` are square of order `n`.
    #[track_caller]
    pub fn inverse_into(&self, out: &mut Matrix<F>) -> Result<(), SingularError> {
        assert_eq!(
            self.rows(),
            self.cols(),
            "Ple::inverse_into: matrix is {}x{}, not square",
            self.rows(),
            self.cols()
        );
        let order = self.rows();
        assert_eq!(
            (out.rows(), out.cols()),
            (order, order),
            "Ple::inverse_into: output is {}x{}, expected {order}x{order}",
            out.rows(),
            out.cols()
        );
        let rank = self.rank();
        if rank < order {
            return Err(SingularError { rank, order });
        }
        let lu = self.lu_matrix();
        // out := I, then X = Q·U⁻¹·L⁻¹·P applied in place.
        for row in 0..order {
            out.row_mut(row).fill(0);
            out.set(row, row, Elem::<F>::ONE);
        }
        for (i, &j) in self.p_perm().swaps()[..order].iter().enumerate() {
            if i != j {
                out.swap_rows(i, j);
            }
        }
        if self.is_unit_char2() {
            solve_lower_unit_base(out, lu, 0, order);
            solve_upper_base(out, lu, 0, order);
        } else {
            solve_lower_unit_range_stack(out, lu, 0, order);
            solve_upper_range_stack(out, lu, 0, order);
        }
        for (i, &j) in self.q_perm().swaps()[..order].iter().enumerate().rev() {
            if i != j {
                out.swap_rows(i, j);
            }
        }
        Ok(())
    }
}
