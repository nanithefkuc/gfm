//! `Ple` over GF(2) — the bit domain's single elimination.
//!
//! Structurally the twin of [`crate::dense::Ple`]: the same `P·A·Q = L·U`
//! decomposition, the same pivot order (leftmost available column, first
//! nonzero row), the same panel-blocked schedule with a locally shrinking
//! window on rank-deficient slabs, and therefore the same `lu`, `p`, `q`,
//! and rank profiles. Only the inner loop differs: a bit is one bit, a pivot
//! is always one, no coefficient exists, and the elimination of a column is
//! a masked range XOR of the pivot row (inline for narrow panels, through
//! [`fgf::ops::bits`] for bulk updates) — no AXPY, no normalization, because
//! the only nonzero element is one. Wide trailing updates combine slabs of
//! pivot rows through L1-striped, active-suffix Method of the Four Russians
//! tables, which leave the result unchanged.

use alloc::vec::Vec;
use core::fmt;

use fgf::ops::bits;

use crate::bits::BitMatrix;
use crate::dense::Perm;

/// A slab of pivots forms one M4RI combination table, amortizing the
/// trailing update over the slab.
///
/// Tunable geometry: matches the plain update's one-byte selector window.
pub(crate) const SLAB_WIDTH: usize = 8;

/// The order at which the bit decomposition switches the trailing update
/// from the plain masked range XOR to the M4RI combination table.
///
/// Tunable algorithm crossover for paired native sweeps.
pub(crate) const M4RI_CROSSOVER: usize = 96;

/// Target L1D byte budget for one M4RI combination-table stripe.
pub(crate) const M4RI_TABLE_BUDGET_BYTES: usize = 32 * 1024;

/// Branchless adaptive slab width in `[4, SLAB_WIDTH]` from remaining rows.
#[inline]
pub(crate) fn adaptive_slab_width(rem_rows: usize) -> usize {
    (rem_rows.max(1).ilog2() as usize)
        .saturating_sub(2)
        .clamp(4, SLAB_WIDTH)
}

/// Closed-form break-even guard for building a `2^pivots - 1` Gray-code table
/// instead of applying plain row XORs directly.
#[inline]
pub(crate) fn should_use_m4ri_table(pivots: usize, trailing_rows: usize) -> bool {
    pivots >= 3 && trailing_rows * (pivots - 2) >= 4 * ((1usize << pivots) - 1)
}

/// A rank-revealing `P·A·Q = L·U` decomposition over GF(2).
///
/// The decomposed matrix had shape `m × n`; `rank() <= min(m, n)`. Rank
/// deficiency is normal, not an error.
#[derive(Clone)]
pub struct Ple {
    lu: BitMatrix,
    p: Perm,
    q: Perm,
    rank: usize,
    row_profile: Vec<usize>,
    col_profile: Vec<usize>,
}

/// Reusable workspace for [`Ple::decompose`] and [`Ple::redecompose`].
///
/// Both buffers are grow-only. Reusing the scratch for repeated
/// decompositions of the same or smaller geometry avoids allocating.
pub struct PleScratch {
    table: Vec<u8>,
    keys: Vec<u8>,
}

impl PleScratch {
    /// A fresh scratch.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            table: Vec::new(),
            keys: Vec::new(),
        }
    }
}

impl Default for PleScratch {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for PleScratch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PleScratch")
            .field("table_bytes", &self.table.len())
            .finish_non_exhaustive()
    }
}

impl fmt::Debug for Ple {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Ple")
            .field("rows", &self.rows())
            .field("cols", &self.cols())
            .field("rank", &self.rank)
            .finish_non_exhaustive()
    }
}

#[derive(Clone, Copy)]
enum BulkMode {
    Plain,
    M4ri,
}

impl Ple {
    /// Decomposes `a`, consuming its storage.
    #[must_use]
    pub fn decompose(a: BitMatrix, scratch: &mut PleScratch) -> Self {
        let (panel, mode) = if a.rows().min(a.cols()) >= M4RI_CROSSOVER {
            (None, BulkMode::M4ri)
        } else {
            (Some(SLAB_WIDTH), BulkMode::Plain)
        };
        Self::decompose_impl(a, panel, mode, scratch)
    }

    /// Reuses this decomposition's storage for another matrix of the same
    /// shape.
    ///
    /// Copies `matrix`'s rows into this decomposition's buffer and recomputes
    /// the factorization, permutations, and rank profiles in place. This is
    /// the allocation-free counterpart of repeated [`Ple::decompose`] calls
    /// for fixed-geometry workloads; `scratch` is reused without allocating
    /// once warmed for this geometry.
    ///
    /// # Panics
    ///
    /// Panics if `matrix.rows() != self.rows()` or
    /// `matrix.cols() != self.cols()`. Checked before modifying `self`.
    #[track_caller]
    pub fn redecompose(&mut self, matrix: &BitMatrix, scratch: &mut PleScratch) {
        let (rows, cols) = (self.rows(), self.cols());
        assert_eq!(
            (matrix.rows(), matrix.cols()),
            (rows, cols),
            "bits::Ple::redecompose: matrix is {}x{}, expected {rows}x{cols}",
            matrix.rows(),
            matrix.cols(),
        );
        for row in 0..rows {
            self.lu.copy_row_from(row, matrix, row);
        }
        let (panel, mode) = if rows.min(cols) >= M4RI_CROSSOVER {
            (None, BulkMode::M4ri)
        } else {
            (Some(SLAB_WIDTH), BulkMode::Plain)
        };
        self.redecompose_impl(panel, mode, scratch);
    }

    /// Decomposes with an explicit panel width. The result is independent of
    /// the width, byte for byte.
    #[must_use]
    #[allow(dead_code)] // Reached through the `internals` facade.
    pub(crate) fn decompose_with_panel_width(
        a: BitMatrix,
        scratch: &mut PleScratch,
        panel_width: usize,
    ) -> Self {
        Self::decompose_impl(a, Some(panel_width.max(1)), BulkMode::Plain, scratch)
    }

    /// Forces the untabled AXPY-style trailing update.
    #[must_use]
    #[allow(dead_code)] // Reached through the `internals` facade.
    pub(crate) fn decompose_plain(a: BitMatrix, scratch: &mut PleScratch) -> Self {
        Self::decompose_impl(a, Some(SLAB_WIDTH), BulkMode::Plain, scratch)
    }

    /// Forces the M4RI combination-table trailing update.
    #[must_use]
    #[allow(dead_code)] // Reached through the `internals` facade.
    pub(crate) fn decompose_m4ri(a: BitMatrix, scratch: &mut PleScratch) -> Self {
        Self::decompose_impl(a, None, BulkMode::M4ri, scratch)
    }

    fn decompose_impl(
        mat: BitMatrix,
        fixed_panel: Option<usize>,
        mode: BulkMode,
        scratch: &mut PleScratch,
    ) -> Self {
        let (rows, cols) = (mat.rows(), mat.cols());
        let mut decomposition = Self {
            lu: mat,
            p: Perm::identity(rows),
            q: Perm::identity(cols),
            rank: 0,
            row_profile: Vec::with_capacity(rows),
            col_profile: Vec::with_capacity(cols),
        };
        decomposition.redecompose_impl(fixed_panel, mode, scratch);
        decomposition
    }

    fn redecompose_impl(
        &mut self,
        fixed_panel: Option<usize>,
        mode: BulkMode,
        scratch: &mut PleScratch,
    ) {
        let (rows, cols) = (self.lu.rows(), self.lu.cols());
        if matches!(mode, BulkMode::M4ri) {
            // Pre-reserve once M4RI activates so a rank-0 warm-up stays
            // allocation-free when a later `redecompose` builds tables.
            scratch
                .keys
                .reserve(rows.saturating_sub(scratch.keys.len()));
            scratch
                .table
                .reserve(M4RI_TABLE_BUDGET_BYTES.saturating_sub(scratch.table.len()));
        }
        self.p.reset_identity();
        self.q.reset_identity();
        let limit = rows.min(cols);
        let mut frontier = 0; // pivot frontier
        let mut wstart = 0; // leftmost column position not known dead
        while frontier < limit && wstart < cols {
            let panel = fixed_panel.unwrap_or_else(|| adaptive_slab_width(rows - frontier));
            let wend = (wstart + panel).min(cols);
            let pivots = factor_panel(
                &mut self.lu,
                &mut self.p,
                &mut self.q,
                frontier,
                wstart,
                wend,
            );
            if pivots == 0 {
                // The whole window is permanently zero below the frontier.
                wstart = wend;
            } else {
                bulk_update(&mut self.lu, frontier, pivots, wend, mode, scratch);
                frontier += pivots;
                // A short panel already proved `[frontier, wend)` zero below
                // the new frontier; skip straight past it.
                wstart = if pivots < wend - wstart {
                    wend
                } else {
                    frontier
                };
            }
        }
        self.rank = frontier;

        self.row_profile.clear();
        self.row_profile.extend(0..rows);
        self.p.apply(&mut self.row_profile);
        self.row_profile.truncate(self.rank);
        self.row_profile.sort_unstable();

        self.col_profile.clear();
        self.col_profile.extend(0..cols);
        self.q.apply(&mut self.col_profile);
        self.col_profile.truncate(self.rank);
        self.col_profile.sort_unstable();
    }

    /// The rank found by the decomposition.
    #[must_use]
    pub const fn rank(&self) -> usize {
        self.rank
    }

    /// Rows of the decomposed matrix.
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.lu.rows()
    }

    /// Columns of the decomposed matrix.
    #[must_use]
    pub const fn cols(&self) -> usize {
        self.lu.cols()
    }

    /// The rows holding the factorization's pivots, ascending: `rank()`
    /// independent row indices of the decomposed matrix. This is the pivot
    /// set the elimination chose, not necessarily the lexicographically
    /// smallest independent row set.
    #[must_use]
    pub fn pivot_rows(&self) -> &[usize] {
        &self.row_profile
    }

    /// The column rank profile: the lexicographically smallest set of
    /// independent column indices, ascending.
    #[must_use]
    pub fn col_rank_profile(&self) -> &[usize] {
        &self.col_profile
    }

    /// Reclaims the decomposed matrix's storage.
    #[must_use]
    pub fn into_matrix(self) -> BitMatrix {
        self.lu
    }

    pub(crate) fn lu_matrix(&self) -> &BitMatrix {
        &self.lu
    }

    pub(crate) fn p_perm(&self) -> &Perm {
        &self.p
    }

    pub(crate) fn q_perm(&self) -> &Perm {
        &self.q
    }
}

/// Factors one panel: up to `wend - wstart` pivot steps starting at the
/// frontier, with the pivot search restricted to column positions
/// `[wstart, wend)`. Returns the number of pivots found; fewer than the
/// window width means every remaining column in the window is zero below the
/// frontier. Identical pivot structure to [`crate::dense`]'s `factor_panel`.
fn factor_panel(
    mat: &mut BitMatrix,
    row_perm: &mut Perm,
    col_perm: &mut Perm,
    frontier: usize,
    wstart: usize,
    wend: usize,
) -> usize {
    let rows = mat.rows();
    let limit = rows.min(mat.cols());
    let cols = mat.cols();
    let mut piv = frontier;
    while piv < limit && piv < wend && piv - frontier < wend - wstart {
        let Some((found_row, found_col)) = locate_pivot(mat, piv, wstart, wend) else {
            break;
        };
        if found_col != piv {
            mat.swap_cols(found_col, piv);
            col_perm.record_swap(piv, found_col);
        }
        if found_row != piv {
            mat.swap_rows(found_row, piv);
            row_perm.record_swap(piv, found_row);
        }
        // The pivot bit at `(piv, piv)` is one; it stays set and becomes the
        // stored `L` factor, because the XOR clears only columns past `piv`.
        let from = piv + 1;
        if from < wend {
            let (b0, b1) = (from / 8, (wend - 1) / 8);
            if b1 - b0 <= 1 {
                // Narrow window (production `SLAB_WIDTH`): inline masked XOR
                // over one or two bytes instead of constructing an `XorRange`.
                let lo = from - b0 * 8;
                let hi = wend - b0 * 8;
                let mask = (u16::MAX << lo) & low_mask16(hi);
                let src_row = mat.row(piv);
                let s0 = src_row[b0] & (mask as u8);
                let s1 = if b1 > b0 {
                    src_row[b1] & ((mask >> 8) as u8)
                } else {
                    0
                };
                if s0 != 0 || s1 != 0 {
                    for row in (piv + 1)..rows {
                        if mat.get(row, piv) {
                            let dst = mat.live_row_mut(row);
                            dst[b0] ^= s0;
                            if b1 > b0 {
                                dst[b1] ^= s1;
                            }
                        }
                    }
                }
            } else {
                let plan = bits::XorRange::new(cols, from, wend);
                for row in (piv + 1)..rows {
                    if mat.get(row, piv) {
                        let (row_dst, row_src) = mat.two_live_rows(row, piv);
                        bits::xor_range_with(row_dst, &plan, row_src);
                    }
                }
            }
        }
        piv += 1;
    }
    piv - frontier
}

/// The first pivot in the unblocked sweep order: the leftmost column
/// position in `[max(step, wstart), wend)` that is nonzero in some row at
/// or below `step`, and that column's first such row.
///
/// The production panel width is eight bits — one to two bytes — so the
/// narrow scan tracks the leftmost hit directly in a 16-bit mask and exits
/// early on a hit in column `start`. Wider windows (custom panel widths
/// through `internals`) fall back to a word-wise accumulation.
fn locate_pivot(
    mat: &BitMatrix,
    step: usize,
    wstart: usize,
    wend: usize,
) -> Option<(usize, usize)> {
    let start = step.max(wstart);
    if start >= wend {
        return None;
    }
    let (b0, b1) = (start / 8, (wend - 1) / 8);
    if b1 - b0 <= 1 {
        return locate_pivot_narrow(mat, step, start, wend, b0, b1);
    }
    let (w_lo, w_hi) = (start / 64, (wend - 1) / 64);
    let rows = mat.rows();
    for w in w_lo..=w_hi {
        let mut acc = 0u64;
        for row in step..rows {
            acc |= row_word(mat.row(row), w);
        }
        let lo = if w == w_lo { start - w * 64 } else { 0 };
        let hi = if w == w_hi { wend - w * 64 } else { 64 };
        acc &= mask_between(lo, hi);
        if acc != 0 {
            return Some(first_set_in_column(
                mat,
                step,
                w * 64 + acc.trailing_zeros() as usize,
            ));
        }
    }
    None
}

/// Single-pass two-byte window scan of [`locate_pivot`]: tracks the leftmost
/// set column and its first row directly, returning immediately on a hit in
/// column `start`.
fn locate_pivot_narrow(
    mat: &BitMatrix,
    step: usize,
    start: usize,
    wend: usize,
    b0: usize,
    b1: usize,
) -> Option<(usize, usize)> {
    let rows = mat.rows();
    let lo = start - b0 * 8;
    let hi = wend - b0 * 8; // at most 16: the window spans two bytes.
    let mask = (u16::MAX << lo) & low_mask16(hi);
    let mut best_tz = 16usize;
    let mut best_row = 0usize;
    for row in step..rows {
        let r = mat.row(row);
        let word = if b1 > b0 {
            u16::from(r[b0]) | (u16::from(r[b1]) << 8)
        } else {
            u16::from(r[b0])
        };
        let masked = word & mask;
        if masked != 0 {
            let tz = masked.trailing_zeros() as usize;
            if tz < best_tz {
                best_tz = tz;
                best_row = row;
                if tz == lo {
                    return Some((best_row, start));
                }
            }
        }
    }
    if best_tz < 16 {
        Some((best_row, b0 * 8 + best_tz))
    } else {
        None
    }
}

/// The first row at or below `step` with a one in `col`. The column
/// bitmap advertised the bit, so it exists.
fn first_set_in_column(mat: &BitMatrix, step: usize, col: usize) -> (usize, usize) {
    for row in step..mat.rows() {
        if mat.get(row, col) {
            return (row, col);
        }
    }
    unreachable!("the column bitmap advertised a set bit")
}

/// The low `n` bits set, `0 <= n <= 16`.
fn low_mask16(n: usize) -> u16 {
    if n >= 16 {
        u16::MAX
    } else {
        (1u16 << n).wrapping_sub(1)
    }
}

/// The little-endian word `w` of a live-byte row, zero-filled past its end.
fn row_word(row: &[u8], w: usize) -> u64 {
    let start = w * 8;
    let end = (start + 8).min(row.len());
    let mut buf = [0u8; 8];
    buf[..end - start].copy_from_slice(&row[start..end]);
    u64::from_le_bytes(buf)
}

/// Bits `[lo, hi)` set within a single word, `0 <= lo < hi <= 64`.
fn mask_between(lo: usize, hi: usize) -> u64 {
    (u64::MAX << lo) & if hi >= 64 { u64::MAX } else { (1u64 << hi) - 1 }
}

/// The trailing update after a panel: the triangular solve of the pivot
/// rows' right parts, then the rank-`pivots` update of the trailing
/// submatrix. Both cover only active suffix bytes starting at `wend / 8`.
fn bulk_update(
    mat: &mut BitMatrix,
    frontier: usize,
    pivots: usize,
    wend: usize,
    mode: BulkMode,
    scratch: &mut PleScratch,
) {
    let cols = mat.cols();
    if wend >= cols {
        return;
    }
    let byte_start = wend / 8;
    let byte_end = mat.row_bytes();
    let local_from = wend - byte_start * 8;
    let local_to = cols - byte_start * 8;
    let suffix_bits = (byte_end - byte_start) * 8;
    let plan = bits::XorRange::new(suffix_bits, local_from, local_to);
    // U12 = L11⁻¹ · A12, in place on the pivot rows' active suffix.
    for row in frontier..(frontier + pivots) {
        for src in frontier..row {
            if mat.get(row, src) {
                let (row_dst, row_src) = mat.two_live_rows(row, src);
                bits::xor_range_with(
                    &mut row_dst[byte_start..byte_end],
                    &plan,
                    &row_src[byte_start..byte_end],
                );
            }
        }
    }
    match mode {
        BulkMode::Plain => {
            update_trailing_plain(mat, frontier, pivots, byte_start, byte_end, &plan);
        }
        BulkMode::M4ri => {
            update_trailing_m4ri(
                mat, frontier, pivots, byte_start, byte_end, wend, &plan, scratch,
            );
        }
    }
}

fn update_trailing_plain(
    mat: &mut BitMatrix,
    frontier: usize,
    pivots: usize,
    byte_start: usize,
    byte_end: usize,
    plan: &bits::XorRange,
) {
    let rows = mat.rows();
    for row in (frontier + pivots)..rows {
        // The production panel is `SLAB_WIDTH` (8) columns, one selector read;
        // wider `internals` panels chunk into 8-column selectors, low to high.
        let mut base = frontier;
        while base < frontier + pivots {
            let width = (frontier + pivots - base).min(8);
            let mut key = mat.row_selector(row, base, width);
            while key != 0 {
                let src = base + key.trailing_zeros() as usize;
                let (row_dst, row_src) = mat.two_live_rows(row, src);
                bits::xor_range_with(
                    &mut row_dst[byte_start..byte_end],
                    plan,
                    &row_src[byte_start..byte_end],
                );
                key &= key - 1;
            }
            base += width;
        }
    }
}

/// Builds active-suffix pivot-row combination tables in Gray-code order over
/// L1D-sized column stripes, then performs one table-row XOR per trailing
/// row per stripe. Only entry `0` is zeroed before Gray-code filling.
/// Low bits below `wend` are masked during table construction so every
/// trailing-row update runs through unconditional [`bits::xor_assign`].
#[allow(clippy::too_many_arguments)]
fn update_trailing_m4ri(
    mat: &mut BitMatrix,
    frontier: usize,
    pivots: usize,
    byte_start: usize,
    byte_end: usize,
    wend: usize,
    plan: &bits::XorRange,
    scratch: &mut PleScratch,
) {
    let rows = mat.rows();
    let trailing_start = frontier + pivots;
    let trailing_rows = rows - trailing_start;
    if trailing_rows == 0 {
        return;
    }
    if !should_use_m4ri_table(pivots, trailing_rows) {
        update_trailing_plain(mat, frontier, pivots, byte_start, byte_end, plan);
        return;
    }
    let suffix_bytes = byte_end - byte_start;
    let entries = 1usize << pivots;
    let raw_stripe = (M4RI_TABLE_BUDGET_BYTES / entries).max(64);
    let max_stripe = (raw_stripe / 64) * 64;
    let multi_stripe = suffix_bytes > max_stripe;

    if multi_stripe {
        scratch.keys.resize(trailing_rows, 0);
        for (i, slot) in scratch.keys[..trailing_rows].iter_mut().enumerate() {
            *slot = mat.row_selector(trailing_start + i, frontier, pivots) as u8;
        }
    }

    let mut stripe_start = byte_start;
    while stripe_start < byte_end {
        let stripe_end = (stripe_start + max_stripe).min(byte_end);
        let stripe_len = stripe_end - stripe_start;
        let local_from = if stripe_start == byte_start {
            wend - stripe_start * 8
        } else {
            0
        };
        let low_mask = 0xFFu8 << local_from;

        scratch.table.resize(entries * stripe_len, 0);
        // Only entry 0 is read before being overwritten in Gray-code order.
        scratch.table[..stripe_len].fill(0);

        let mut previous_gray = 0usize;
        for ordinal in 1..entries {
            let gray = ordinal ^ (ordinal >> 1);
            let changed = (gray ^ previous_gray).trailing_zeros() as usize;
            scratch.table.copy_within(
                previous_gray * stripe_len..(previous_gray + 1) * stripe_len,
                gray * stripe_len,
            );
            let pivot_slice = &mat.row(frontier + changed)[stripe_start..stripe_end];
            let entry_dst = &mut scratch.table[gray * stripe_len..(gray + 1) * stripe_len];
            bits::xor_assign(entry_dst, pivot_slice);
            entry_dst[0] &= low_mask;
            previous_gray = gray;
        }

        for i in 0..trailing_rows {
            let row = trailing_start + i;
            let key = if multi_stripe {
                scratch.keys[i] as usize
            } else {
                mat.row_selector(row, frontier, pivots) as usize
            };
            if key != 0 {
                let table_row = &scratch.table[key * stripe_len..(key + 1) * stripe_len];
                let dst = &mut mat.live_row_mut(row)[stripe_start..stripe_end];
                bits::xor_assign(dst, table_row);
            }
        }
        stripe_start = stripe_end;
    }
}
