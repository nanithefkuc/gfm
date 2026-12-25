//! The derived queries over GF(2): every one a reader of a cached [`Ple`],
//! none an elimination of its own (the one-elimination invariant). The
//! bit-domain twin of [`crate::dense`]'s `derive`, with characteristic-two
//! arithmetic throughout — additions are XORs, every pivot is one, and no
//! normalization is ever needed.

use alloc::vec::Vec;

use fgf::ops::bits;

use crate::bits::BitMatrix;
use crate::bits::ple::{self, Ple};
use crate::{InconsistentError, SingularError};

/// Stack byte budget for the wide-RHS striped Gray-code combination table.
const TRSM_TABLE_BYTES: usize = 16 * 1024;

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

/// Solves `L · X = B` in place on `b` (`rows × nrhs`), fusing pivot rows
/// `0..rank` and dependent tail rows `rank..rows` in one slab-blocked pass.
fn trsm_lower_unit(b: &mut BitMatrix, lu: &BitMatrix, rank: usize, rows: usize) {
    if rank == 0 {
        return;
    }
    let cols = b.cols();
    debug_assert!(cols >= 1);
    if cols <= 64 {
        let mut table = [0u64; 256];
        let mut base = 0usize;
        while base < rank {
            let w = ple::adaptive_slab_width(rows - base).min(rank - base);
            let slab_end = base + w;
            for row in (base + 1)..slab_end {
                let mut key = lu.row_selector(row, base, row - base);
                let mut acc = 0u64;
                while key != 0 {
                    let src = base + key.trailing_zeros() as usize;
                    acc ^= b.row_u64(src);
                    key &= key - 1;
                }
                if acc != 0 {
                    b.xor_row_u64(row, acc);
                }
            }
            apply_slab_u64(b, lu, base, w, slab_end, rows, &mut table);
            base = slab_end;
        }
    } else {
        let byte_end = b.row_bytes();
        let mut table = [0u8; TRSM_TABLE_BYTES];
        let mut base = 0usize;
        while base < rank {
            let w = ple::adaptive_slab_width(rows - base).min(rank - base);
            let slab_end = base + w;
            for row in (base + 1)..slab_end {
                let mut key = lu.row_selector(row, base, row - base);
                while key != 0 {
                    let src = base + key.trailing_zeros() as usize;
                    let (dst, src_row) = b.two_live_rows(row, src);
                    bits::xor_assign(&mut dst[..byte_end], &src_row[..byte_end]);
                    key &= key - 1;
                }
            }
            apply_slab_striped(b, lu, base, w, slab_end, rows, 0, byte_end, &mut table);
            base = slab_end;
        }
    }
}

/// Solves `U · X = B` in place on `b` (`rows × nrhs`) over pivot rows `0..rank`.
fn trsm_upper_unit(b: &mut BitMatrix, lu: &BitMatrix, rank: usize) {
    if rank == 0 {
        return;
    }
    let cols = b.cols();
    debug_assert!(cols >= 1);
    if cols <= 64 {
        let mut table = [0u64; 256];
        let mut hi = rank;
        while hi > 0 {
            let w = ple::adaptive_slab_width(hi).min(hi);
            let lo = hi - w;
            for piv in (lo..hi - 1).rev() {
                let mut key = lu.row_selector(piv, piv + 1, hi - 1 - piv);
                let mut acc = 0u64;
                while key != 0 {
                    let term = piv + 1 + key.trailing_zeros() as usize;
                    acc ^= b.row_u64(term);
                    key &= key - 1;
                }
                if acc != 0 {
                    b.xor_row_u64(piv, acc);
                }
            }
            apply_slab_u64(b, lu, lo, w, 0, lo, &mut table);
            hi = lo;
        }
    } else {
        trsm_upper_unit_suffix(b, lu, rank, 0, b.row_bytes());
    }
}

/// Byte-striped suffix variant of [`trsm_upper_unit`] operating only on bytes
/// `byte_start..byte_end`. Used by [`Ple::rref_into`] so bits below `rank` stay
/// zero without masking.
fn trsm_upper_unit_suffix(
    b: &mut BitMatrix,
    lu: &BitMatrix,
    rank: usize,
    byte_start: usize,
    byte_end: usize,
) {
    if rank == 0 || byte_start >= byte_end {
        return;
    }
    let mut table = [0u8; TRSM_TABLE_BYTES];
    let mut hi = rank;
    while hi > 0 {
        let w = ple::adaptive_slab_width(hi).min(hi);
        let lo = hi - w;
        for piv in (lo..hi - 1).rev() {
            let mut key = lu.row_selector(piv, piv + 1, hi - 1 - piv);
            while key != 0 {
                let term = piv + 1 + key.trailing_zeros() as usize;
                let (dst, src) = b.two_live_rows(piv, term);
                bits::xor_assign(&mut dst[byte_start..byte_end], &src[byte_start..byte_end]);
                key &= key - 1;
            }
        }
        apply_slab_striped(b, lu, lo, w, 0, lo, byte_start, byte_end, &mut table);
        hi = lo;
    }
}

/// Applies one slab's `w`-bit selector update across `row_start..row_end` on
/// narrow (`1 <= cols <= 64`) matrices using a 2 KiB stack table.
fn apply_slab_u64(
    b: &mut BitMatrix,
    lu: &BitMatrix,
    slab_start: usize,
    w: usize,
    row_start: usize,
    row_end: usize,
    table: &mut [u64; 256],
) {
    let update_len = row_end - row_start;
    if update_len == 0 {
        return;
    }
    if !ple::should_use_m4ri_table(w, update_len) {
        for row in row_start..row_end {
            let mut key = lu.row_selector(row, slab_start, w);
            let mut acc = 0u64;
            while key != 0 {
                let src = slab_start + key.trailing_zeros() as usize;
                acc ^= b.row_u64(src);
                key &= key - 1;
            }
            if acc != 0 {
                b.xor_row_u64(row, acc);
            }
        }
        return;
    }
    let entries = 1usize << w;
    // Entry 0 stays zero across slabs; Gray codes visit `1..entries`.
    let mut prev_gray = 0usize;
    for ordinal in 1..entries {
        let gray = ordinal ^ (ordinal >> 1);
        let changed = (gray ^ prev_gray).trailing_zeros() as usize;
        table[gray] = table[prev_gray] ^ b.row_u64(slab_start + changed);
        prev_gray = gray;
    }
    for row in row_start..row_end {
        let key = lu.row_selector(row, slab_start, w) as usize;
        if key != 0 {
            b.xor_row_u64(row, table[key]);
        }
    }
}

/// Applies one slab's `w`-bit selector update across `row_start..row_end` on
/// bytes `byte_start..byte_end` using a 16 KiB stack striped table.
#[allow(clippy::too_many_arguments)]
fn apply_slab_striped(
    b: &mut BitMatrix,
    lu: &BitMatrix,
    slab_start: usize,
    w: usize,
    row_start: usize,
    row_end: usize,
    byte_start: usize,
    byte_end: usize,
    table: &mut [u8; TRSM_TABLE_BYTES],
) {
    let update_len = row_end - row_start;
    if update_len == 0 {
        return;
    }
    if !ple::should_use_m4ri_table(w, update_len) {
        for row in row_start..row_end {
            let mut key = lu.row_selector(row, slab_start, w);
            while key != 0 {
                let src = slab_start + key.trailing_zeros() as usize;
                let (dst, src_row) = b.two_live_rows(row, src);
                bits::xor_assign(
                    &mut dst[byte_start..byte_end],
                    &src_row[byte_start..byte_end],
                );
                key &= key - 1;
            }
        }
        return;
    }
    let entries = 1usize << w;
    let raw_stripe = (TRSM_TABLE_BYTES / entries).max(64);
    let max_stripe = (raw_stripe / 64) * 64;
    let mut stripe_start = byte_start;
    while stripe_start < byte_end {
        let stripe_end = (stripe_start + max_stripe).min(byte_end);
        let stripe_len = stripe_end - stripe_start;
        // Only entry 0 is read before being overwritten in Gray-code order.
        table[..stripe_len].fill(0);
        let mut prev_gray = 0usize;
        for ordinal in 1..entries {
            let gray = ordinal ^ (ordinal >> 1);
            let changed = (gray ^ prev_gray).trailing_zeros() as usize;
            let prev_off = prev_gray * stripe_len;
            let cur_off = gray * stripe_len;
            table.copy_within(prev_off..prev_off + stripe_len, cur_off);
            let src = &b.row(slab_start + changed)[stripe_start..stripe_end];
            bits::xor_assign(&mut table[cur_off..cur_off + stripe_len], src);
            prev_gray = gray;
        }
        for row in row_start..row_end {
            let key = lu.row_selector(row, slab_start, w) as usize;
            if key != 0 {
                let off = key * stripe_len;
                let dst = &mut b.live_row_mut(row)[stripe_start..stripe_end];
                bits::xor_assign(dst, &table[off..off + stripe_len]);
            }
        }
        stripe_start = stripe_end;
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
        let (rows, cols, rank) = (self.rows(), self.cols(), self.rank());
        for row in 0..rows {
            out.zero_row(row);
        }
        let lu = self.lu_matrix();
        if rank < cols {
            // Row operations commute with `Q⁻¹`, so solve `U₁₁·X = U₁₂` on
            // the byte suffix before restoring the unit diagonal and columns.
            let byte_start = rank / 8;
            let byte_end = out.row_bytes();
            let low_mask = 0xFFu8 << (rank - byte_start * 8);
            for piv in 0..rank {
                let src = &lu.row(piv)[byte_start..byte_end];
                let dst = &mut out.live_row_mut(piv)[byte_start..byte_end];
                dst.copy_from_slice(src);
                dst[0] &= low_mask;
            }
            trsm_upper_unit_suffix(out, lu, rank, byte_start, byte_end);
        }
        for piv in 0..rank {
            out.set(piv, piv, true);
        }
        out.apply_col_perm_inv_rows(self.q_perm(), rank);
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
        for piv in 0..rank {
            bits::copy_range_into(
                out.live_row_mut(piv),
                nullity,
                0..nullity,
                cols,
                rank,
                lu.row(piv),
            );
        }
        trsm_upper_unit(out, lu, rank);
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
        // Forward substitution through the unit triangle L: b̂ = L⁻¹(P·b),
        // fusing dependent tail rows `rank..rows` in the same pass.
        trsm_lower_unit(ws, lu, rank, rows);
        // Consistency: the eliminated tail rows must vanish on the right.
        for row in rank..rows {
            if !ws.row_is_zero(row) {
                return Err(InconsistentError {
                    row: self.p_perm().image_at(row),
                });
            }
        }
        // Back substitution through U into the permuted solution order.
        for row in rank..cols {
            out.zero_row(row);
        }
        for piv in 0..rank {
            out.copy_row_from(piv, ws, piv);
        }
        trsm_upper_unit(out, lu, rank);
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
        trsm_lower_unit(out, lu, order, order);
        trsm_upper_unit(out, lu, order);
        out.apply_row_perm_inv(self.q_perm());
        Ok(())
    }
}
