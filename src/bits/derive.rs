//! The derived queries over GF(2): every one a reader of a cached [`Ple`],
//! none an elimination of its own (the one-elimination invariant). The
//! bit-domain twin of [`crate::dense`]'s `derive`, with characteristic-two
//! arithmetic throughout — additions are XORs, every pivot is one, and no
//! normalization is ever needed.

use alloc::vec::Vec;

use fgf::ops::bits;

use crate::bits::BitMatrix;
use crate::bits::ple::Ple;
use crate::{InconsistentError, SingularError};

/// Reusable workspace for [`Ple::solve_into`].
///
/// Holds the eliminated right-hand side (`m × s`) for multi-column solves and
/// packed substitution buffers for single-column solves. Grow-only: solving
/// repeatedly within the same shape bounds allocates nothing.
pub struct SolveScratch {
    ws: Option<BitMatrix>,
    packed_y: Vec<u8>,
    packed_z: Vec<u8>,
    unpacked: Vec<u8>,
}

impl SolveScratch {
    /// An empty scratch.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            ws: None,
            packed_y: Vec::new(),
            packed_z: Vec::new(),
            unpacked: Vec::new(),
        }
    }

    fn ensure(&mut self, rows: usize, cols: usize) -> &mut BitMatrix {
        let needs_new = match &self.ws {
            Some(ws) => ws.rows() != rows || ws.cols() != cols,
            None => true,
        };
        if needs_new {
            self.ws = Some(
                BitMatrix::zeros(rows, cols)
                    .unwrap_or_else(|_| unreachable!("shape comes from an existing matrix")),
            );
        }
        self.ws.as_mut().unwrap_or_else(|| unreachable!())
    }

    fn ensure_single(&mut self, rows: usize, cols: usize) -> (&mut [u8], &mut [u8], &mut [u8]) {
        // Size from `rows.min(cols)` rather than `rank` so warming on a
        // rank-deficient or zero matrix stays allocation-free if rank grows
        // after a later `redecompose`.
        let min_bytes = rows.min(cols).div_ceil(8);
        let max_dim = rows.max(cols);
        if self.packed_y.len() < min_bytes {
            self.packed_y.resize(min_bytes, 0);
        }
        if self.packed_z.len() < min_bytes {
            self.packed_z.resize(min_bytes, 0);
        }
        if self.unpacked.len() < max_dim {
            self.unpacked.resize(max_dim, 0);
        }
        (
            &mut self.packed_y[..min_bytes],
            &mut self.packed_z[..min_bytes],
            &mut self.unpacked[..max_dim],
        )
    }
}

/// Visits every set bit index of `lu_row` in `start..end`, ascending, using
/// byte-masked `trailing_zeros` scans.
#[inline]
fn for_each_set_bit(lu_row: &[u8], start: usize, end: usize, mut f: impl FnMut(usize)) {
    let mut c = start;
    while c < end {
        let byte_idx = c / 8;
        let shift = c % 8;
        let valid = (end - c).min(8 - shift);
        let mask = ((1u16 << valid) - 1) as u8;
        let mut bits_byte = (lu_row[byte_idx] >> shift) & mask;
        while bits_byte != 0 {
            let col = c + bits_byte.trailing_zeros() as usize;
            f(col);
            bits_byte &= bits_byte - 1;
        }
        c += valid;
    }
}

impl Default for SolveScratch {
    fn default() -> Self {
        Self::new()
    }
}

impl core::fmt::Debug for SolveScratch {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SolveScratch").finish_non_exhaustive()
    }
}

impl Ple {
    /// The determinant over GF(2): one for a full-rank square matrix, zero
    /// otherwise. The product of `U`'s unit diagonal is one exactly when
    /// every pivot is present, and permutation signs are one in
    /// characteristic two.
    ///
    /// # Panics
    ///
    /// Panics if the decomposed matrix is not square.
    #[must_use]
    #[track_caller]
    pub fn det(&self) -> bool {
        assert_eq!(
            self.rows(),
            self.cols(),
            "bits::Ple::det: matrix is {}x{}, not square",
            self.rows(),
            self.cols()
        );
        self.rank() == self.rows()
    }

    /// The reduced row echelon form of the decomposed matrix, written into
    /// `out` (`m × n`, bottom `m - rank` rows zero).
    ///
    /// The column permutation is undone first — RREF is not invariant under
    /// column permutation — then Gauss–Jordan back-substitution clears each
    /// pivot column upward. Pivots are one, so no row is scaled.
    ///
    /// # Panics
    ///
    /// Panics unless `out` is `m × n`.
    #[track_caller]
    pub fn rref_into(&self, out: &mut BitMatrix) {
        assert_eq!(
            (out.rows(), out.cols()),
            (self.rows(), self.cols()),
            "bits::Ple::rref_into: output is {}x{}, expected {}x{}",
            out.rows(),
            out.cols(),
            self.rows(),
            self.cols()
        );
        let (rows, rank) = (self.rows(), self.rank());
        for row in 0..rows {
            out.zero_row(row);
        }
        let lu = self.lu_matrix();
        for piv in 0..rank {
            // Copy the U echelon row; the stored L multipliers below the
            // diagonal (permuted columns `0..piv`) are not part of the
            // echelon form and must not enter the back-substitution.
            out.copy_row_from(piv, lu, piv);
            let cols = out.cols();
            bits::clear_range(out.live_row_mut(piv), cols, 0, piv);
        }
        out.apply_col_perm_inv(self.q_perm());
        for piv in (0..rank).rev() {
            let pivot_col = self.q_perm().image_at(piv);
            for row in 0..piv {
                if out.get(row, pivot_col) {
                    let (row_dst, row_src) = out.two_live_rows(row, piv);
                    bits::xor_assign(row_dst, row_src);
                }
            }
        }
    }

    /// A basis of the right kernel `A·x = 0`, written into `out`
    /// (`n × (n - rank)`), one basis vector per output column.
    ///
    /// Basis column `j` corresponds to the `(rank + j)`-th column of the
    /// permuted system: it has a one at the original index of that column
    /// and zeros at every other free position — the same convention as the
    /// dense domain.
    ///
    /// Back-substitution runs row-wise across all kernel columns at once
    /// through [`fgf::ops::bits`].
    ///
    /// # Panics
    ///
    /// Panics unless `out` is `n × (n - rank)`.
    #[track_caller]
    pub fn right_kernel_into(&self, out: &mut BitMatrix) {
        let (cols, rank) = (self.cols(), self.rank());
        let nullity = cols - rank;
        assert_eq!(
            (out.rows(), out.cols()),
            (cols, nullity),
            "bits::Ple::right_kernel_into: output is {}x{}, expected {cols}x{nullity}",
            out.rows(),
            out.cols(),
        );
        for row in 0..cols {
            out.zero_row(row);
        }
        if nullity == 0 {
            return;
        }
        for col in 0..nullity {
            out.set(rank + col, col, true);
        }
        let lu = self.lu_matrix();
        for piv in (0..rank).rev() {
            bits::copy_range_into(
                out.live_row_mut(piv),
                nullity,
                0..nullity,
                cols,
                rank,
                lu.row(piv),
            );
            let lu_row = lu.row(piv);
            for_each_set_bit(lu_row, piv + 1, rank, |term| {
                let (row_dst, row_src) = out.two_live_rows(piv, term);
                bits::xor_assign(row_dst, row_src);
            });
        }
        // x = Q·z: un-permute the solution entries across all columns.
        out.apply_row_perm_inv(self.q_perm());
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
        rhs: &BitMatrix,
        out: &mut BitMatrix,
        scratch: &mut SolveScratch,
    ) -> Result<(), InconsistentError> {
        let (rows, cols, rank) = (self.rows(), self.cols(), self.rank());
        assert_eq!(
            rhs.rows(),
            rows,
            "bits::Ple::solve_into: right-hand side has {} rows, expected {rows}",
            rhs.rows()
        );
        assert_eq!(
            out.rows(),
            cols,
            "bits::Ple::solve_into: solution has {} rows, expected {cols}",
            out.rows()
        );
        assert_eq!(
            rhs.cols(),
            out.cols(),
            "bits::Ple::solve_into: right-hand side has {} columns, solution has {}",
            rhs.cols(),
            out.cols()
        );
        let nrhs = rhs.cols();
        if nrhs == 0 {
            return Ok(());
        }
        if nrhs == 1 {
            return self.solve_single_into(rhs, out, scratch);
        }
        let lu = self.lu_matrix();
        let ws = scratch.ensure(rows, nrhs);
        for row in 0..rows {
            ws.copy_row_from(row, rhs, row);
        }
        ws.apply_row_perm(self.p_perm());
        // Forward substitution through the unit triangle L: b̂ = L⁻¹(P·b).
        for row in 0..rows {
            let top = row.min(rank);
            for_each_set_bit(lu.row(row), 0, top, |src| {
                let (row_dst, row_src) = ws.two_live_rows(row, src);
                bits::xor_assign(row_dst, row_src);
            });
        }
        // Consistency: the eliminated tail rows must vanish on the right.
        for row in rank..rows {
            if !ws.row_is_zero(row) {
                return Err(InconsistentError {
                    row: self.p_perm().image_at(row),
                });
            }
        }
        // Back substitution through U into the permuted solution order.
        for row in 0..cols {
            out.zero_row(row);
        }
        for piv in (0..rank).rev() {
            out.copy_row_from(piv, ws, piv);
            for_each_set_bit(lu.row(piv), piv + 1, rank, |term| {
                let (row_dst, row_src) = out.two_live_rows(piv, term);
                bits::xor_assign(row_dst, row_src);
            });
            // Pivot is one; no scaling.
        }
        out.apply_row_perm_inv(self.q_perm());
        Ok(())
    }

    fn solve_single_into(
        &self,
        rhs: &BitMatrix,
        out: &mut BitMatrix,
        scratch: &mut SolveScratch,
    ) -> Result<(), InconsistentError> {
        let (rows, cols, rank) = (self.rows(), self.cols(), self.rank());
        let lu = self.lu_matrix();
        let (packed_y, packed_z, unpacked) = scratch.ensure_single(rows, cols);
        let rank_bytes = rank.div_ceil(8);
        for (dst, r) in unpacked[..rows].iter_mut().zip(0..rows) {
            *dst = rhs.row(r)[0] & 1;
        }
        self.p_perm().apply(&mut unpacked[..rows]);
        // Forward substitution through unit lower L using packed `y`.
        packed_y[..rank_bytes].fill(0);
        for (row, &rhs_bit) in unpacked.iter().enumerate().take(rank) {
            let parity = if row == 0 {
                false
            } else {
                let nbytes = row.div_ceil(8);
                bits::dot_product(&lu.row(row)[..nbytes], &packed_y[..nbytes], row).is_one()
            };
            if (rhs_bit != 0) ^ parity {
                packed_y[row / 8] |= 1u8 << (row % 8);
            }
        }
        // Consistency: the eliminated tail rows must vanish on the right.
        for (row, &rhs_bit) in unpacked.iter().enumerate().take(rows).skip(rank) {
            let parity = if rank == 0 {
                false
            } else {
                bits::dot_product(&lu.row(row)[..rank_bytes], &packed_y[..rank_bytes], rank)
                    .is_one()
            };
            if (rhs_bit != 0) ^ parity {
                return Err(InconsistentError {
                    row: self.p_perm().image_at(row),
                });
            }
        }
        // Back substitution through U using a separate packed `z` buffer.
        packed_z[..rank_bytes].fill(0);
        unpacked[..cols].fill(0);
        for piv in (0..rank).rev() {
            let y_bit = ((packed_y[piv / 8] >> (piv % 8)) & 1) != 0;
            let parity = if piv + 1 < rank {
                let start_byte = ((piv + 1) / 64) * 8;
                let suffix_bits = rank - start_byte * 8;
                bits::dot_product(
                    &lu.row(piv)[start_byte..rank_bytes],
                    &packed_z[start_byte..rank_bytes],
                    suffix_bits,
                )
                .is_one()
            } else {
                false
            };
            if y_bit ^ parity {
                packed_z[piv / 8] |= 1u8 << (piv % 8);
                unpacked[piv] = 1;
            }
        }
        self.q_perm().apply_inv(&mut unpacked[..cols]);
        for (row, &bit) in unpacked[..cols].iter().enumerate() {
            out.live_row_mut(row)[0] = bit;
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
    pub fn inverse_into(&self, out: &mut BitMatrix) -> Result<(), SingularError> {
        assert_eq!(
            self.rows(),
            self.cols(),
            "bits::Ple::inverse_into: matrix is {}x{}, not square",
            self.rows(),
            self.cols()
        );
        let order = self.rows();
        assert_eq!(
            (out.rows(), out.cols()),
            (order, order),
            "bits::Ple::inverse_into: output is {}x{}, expected {order}x{order}",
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
            out.zero_row(row);
            out.set(row, row, true);
        }
        out.apply_row_perm(self.p_perm());
        for row in 0..order {
            for_each_set_bit(lu.row(row), 0, row, |src| {
                let (row_dst, row_src) = out.two_live_rows(row, src);
                bits::xor_assign(row_dst, row_src);
            });
        }
        for piv in (0..order).rev() {
            for_each_set_bit(lu.row(piv), piv + 1, order, |term| {
                let (row_dst, row_src) = out.two_live_rows(piv, term);
                bits::xor_assign(row_dst, row_src);
            });
            // Pivot is one; no scaling.
        }
        out.apply_row_perm_inv(self.q_perm());
        Ok(())
    }
}
