//! `Ple` over GF(2) — the bit domain's single elimination.
//!
//! Structurally the twin of [`crate::dense::Ple`]: the same `P·A·Q = L·U`
//! decomposition, the same pivot order (leftmost available column, first
//! nonzero row), the same panel-blocked schedule with a locally shrinking
//! window on rank-deficient slabs, and therefore the same `lu`, `p`, `q`,
//! and rank profiles. Only the inner loop differs: a bit is one bit, a pivot
//! is always one, no coefficient exists, and the elimination of a column is
//! a masked range XOR of the pivot row through [`fgf::ops::bits`] — no AXPY,
//! no normalization, because the only nonzero element is one. Wide
//! trailing updates combine slabs of pivot rows through Method of the Four
//! Russians tables, which leave the result unchanged.

use alloc::vec::Vec;
use core::fmt;

use fgf::ops::bits;

use crate::bits::BitMatrix;
use crate::dense::Perm;

/// A slab of pivots forms one M4RI combination table, amortizing the
/// trailing update over the slab.
///
/// Tuned geometry: the width matches the plain update's one-byte selector
/// window. The retained selection under "Retained algorithm selections" in
/// `BENCHMARKS.md` holds it fixed for both bulk modes; no width sweep is
/// recorded.
const SLAB_WIDTH: usize = 8;

/// The order at which the bit decomposition switches the trailing update
/// from the plain masked range XOR to the M4RI combination table.
///
/// An algorithm crossover: the plain update reads its per-row selector in
/// one masked byte-window load through `fgf::ops::bits::XorRange`. The
/// retained threshold and its reproduction command are recorded under
/// "Retained algorithm selections" in `BENCHMARKS.md`.
const M4RI_CROSSOVER: usize = 192;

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

/// Reusable workspace for [`Ple::decompose`].
///
/// The table is grow-only. Reusing the scratch for repeated decompositions of
/// the same geometry avoids rebuilding its allocation.
pub struct PleScratch {
    table: Vec<u8>,
}

impl PleScratch {
    /// A fresh scratch.
    #[must_use]
    pub const fn new() -> Self {
        Self { table: Vec::new() }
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
            .finish()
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
        let mode = if a.rows().min(a.cols()) >= M4RI_CROSSOVER {
            BulkMode::M4ri
        } else {
            BulkMode::Plain
        };
        Self::decompose_impl(a, SLAB_WIDTH, mode, scratch)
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
        Self::decompose_impl(a, panel_width.max(1), BulkMode::Plain, scratch)
    }

    /// Forces the untabled AXPY-style trailing update.
    #[must_use]
    #[allow(dead_code)] // Reached through the `internals` facade.
    pub(crate) fn decompose_plain(a: BitMatrix, scratch: &mut PleScratch) -> Self {
        Self::decompose_impl(a, SLAB_WIDTH, BulkMode::Plain, scratch)
    }

    /// Forces the M4RI combination-table trailing update.
    #[must_use]
    #[allow(dead_code)] // Reached through the `internals` facade.
    pub(crate) fn decompose_m4ri(a: BitMatrix, scratch: &mut PleScratch) -> Self {
        Self::decompose_impl(a, SLAB_WIDTH, BulkMode::M4ri, scratch)
    }

    fn decompose_impl(
        mut mat: BitMatrix,
        panel: usize,
        mode: BulkMode,
        scratch: &mut PleScratch,
    ) -> Self {
        let (rows, cols) = (mat.rows(), mat.cols());
        let mut row_perm = Perm::identity(rows);
        let mut col_perm = Perm::identity(cols);
        let limit = rows.min(cols);
        let mut frontier = 0; // pivot frontier
        let mut wstart = 0; // leftmost column position not known dead
        while frontier < limit && wstart < cols {
            let wend = (wstart + panel).min(cols);
            let pivots = factor_panel(
                &mut mat,
                &mut row_perm,
                &mut col_perm,
                frontier,
                wstart,
                wend,
            );
            if pivots == 0 {
                // The whole window is permanently zero below the frontier.
                wstart = wend;
            } else {
                bulk_update(&mut mat, frontier, pivots, wend, mode, scratch);
                frontier += pivots;
                wstart = frontier;
            }
        }
        let rank = frontier;
        let mut row_image: Vec<usize> = (0..rows).collect();
        row_perm.apply(&mut row_image);
        let mut row_profile: Vec<usize> = row_image[..rank].to_vec();
        row_profile.sort_unstable();
        let mut col_image: Vec<usize> = (0..cols).collect();
        col_perm.apply(&mut col_image);
        let mut col_profile: Vec<usize> = col_image[..rank].to_vec();
        col_profile.sort_unstable();
        Self {
            lu: mat,
            p: row_perm,
            q: col_perm,
            rank,
            row_profile,
            col_profile,
        }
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
        // The range is per-pivot but applied to many rows: prepare once.
        let plan = bits::XorRange::new(cols, piv + 1, wend);
        for row in (piv + 1)..rows {
            if mat.get(row, piv) {
                let (row_dst, row_src) = mat.two_live_rows(row, piv);
                bits::xor_range_with(row_dst, &plan, row_src);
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
/// column scan ORs the window's bytes of the candidate rows and takes the
/// lowest set bit of the masked accumulator: `trailing_zeros` on the
/// column bitmap, with a zero column costing no per-row scan. Wider
/// windows (custom panel widths through `internals`) fall back to a
/// word-wise accumulation. Either way this is control flow over gfm's own
/// geometry, not arithmetic: the row XORs themselves are [`fgf::ops::bits`]
/// kernels.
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

/// The two-byte window scan of [`locate_pivot`]: OR the window's bytes of
/// every candidate row, mask to `[start, wend)`, and report the lowest
/// set column.
fn locate_pivot_narrow(
    mat: &BitMatrix,
    step: usize,
    start: usize,
    wend: usize,
    b0: usize,
    b1: usize,
) -> Option<(usize, usize)> {
    let rows = mat.rows();
    let (mut acc0, mut acc1) = (0u8, 0u8);
    for row in step..rows {
        let r = mat.row(row);
        acc0 |= r[b0];
        if b1 > b0 {
            acc1 |= r[b1];
        }
    }
    // The window as one little-endian 16-bit bitmap over bytes b0..=b1.
    let lo = start - b0 * 8;
    let hi = wend - b0 * 8; // at most 16: the window spans two bytes.
    let mut acc = u16::from(acc0) | (u16::from(acc1) << 8);
    acc &= (u16::MAX << lo) & low_mask16(hi);
    if acc != 0 {
        let col = b0 * 8 + acc.trailing_zeros() as usize;
        return Some(first_set_in_column(mat, step, col));
    }
    None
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
/// rows' right parts, then the rank-`s` update of the trailing submatrix.
/// Both cover only columns at and past `wend`. Identical structure to
/// [`crate::dense`]'s `bulk_update`.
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
    // One trailing range per panel, applied to every row it touches.
    let plan = bits::XorRange::new(cols, wend, cols);
    // U12 = L11⁻¹ · A12, in place on the pivot rows.
    for row in frontier..(frontier + pivots) {
        for src in frontier..row {
            if mat.get(row, src) {
                let (row_dst, row_src) = mat.two_live_rows(row, src);
                bits::xor_range_with(row_dst, &plan, row_src);
            }
        }
    }
    match mode {
        BulkMode::Plain => update_trailing_plain(mat, frontier, pivots, &plan),
        BulkMode::M4ri => update_trailing_m4ri(mat, frontier, pivots, &plan, scratch),
    }
}

fn update_trailing_plain(
    mat: &mut BitMatrix,
    frontier: usize,
    pivots: usize,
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
                bits::xor_range_with(row_dst, plan, row_src);
                key &= key - 1;
            }
            base += width;
        }
    }
}

/// Builds all pivot-row combinations in Gray-code order, then performs one
/// table-row XOR for each trailing row. The table key is the stored `L21`
/// factor bitset, so this is byte-for-byte the same update as the plain twin.
fn update_trailing_m4ri(
    mat: &mut BitMatrix,
    frontier: usize,
    pivots: usize,
    plan: &bits::XorRange,
    scratch: &mut PleScratch,
) {
    let rows = mat.rows();
    let live_bytes = mat.row_bytes();
    let entries = 1usize << pivots;
    scratch.table.resize(entries * live_bytes, 0);
    scratch.table.fill(0);
    let mut previous_gray = 0usize;
    for ordinal in 1..entries {
        let gray = ordinal ^ (ordinal >> 1);
        let changed = (gray ^ previous_gray).trailing_zeros() as usize;
        scratch.table.copy_within(
            previous_gray * live_bytes..(previous_gray + 1) * live_bytes,
            gray * live_bytes,
        );
        let pivot = mat.row(frontier + changed);
        bits::xor_range_with(
            &mut scratch.table[gray * live_bytes..(gray + 1) * live_bytes],
            plan,
            pivot,
        );
        previous_gray = gray;
    }
    for row in (frontier + pivots)..rows {
        let key = mat.row_selector(row, frontier, pivots) as usize;
        if key != 0 {
            let table_row = &scratch.table[key * live_bytes..(key + 1) * live_bytes];
            bits::xor_range_with(mat.live_row_mut(row), plan, table_row);
        }
    }
}
