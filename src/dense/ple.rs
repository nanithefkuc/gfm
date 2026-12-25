//! `Ple` — the rank-revealing PLE/PLUQ decomposition, and the crate's single
//! elimination.
//!
//! `P·A·Q = L·U`, so `A = P⁻¹·L·U·Q⁻¹`, with `P` applying the recorded row
//! exchanges, `Q` the recorded column exchanges, `L`
//! unit lower `m × r`, and `U` upper `r × n`, stored in place: `lu` holds
//! `L`'s factors below the diagonal and `U` on and above it. Every query the
//! crate answers — rank, determinant, RREF, kernel, solve, inverse — is a
//! reader of this decomposition; there is exactly one pivoting loop per
//! storage domain.
//!
//! Pivot choice is free over a finite field (no numerical stability), so it
//! is chosen for locality: the first nonzero in the leftmost available
//! column, which keeps the permutations short and makes the decomposition
//! deterministic. The panel factorization shrinks the panel locally when a
//! slab is rank-deficient, so the pivot sequence — and therefore `lu`, `p`,
//! `q`, and both rank profiles — is identical to the unblocked sweep's,
//! byte for byte.
//!
//! [`Perm`] keeps row exchange an index operation; column exchange moves data
//! (one element swap per row), because kernels need row-contiguous columns.

use alloc::vec::Vec;
use core::fmt;

use fgf::{FieldBuffer, FieldElem};

use crate::blocking::panel_width;
use crate::dense::gemm::{
    MATRIX_MIN_DIM, MatrixWork, has_non_unit_lower, is_nonzero_binary_char2,
    sub_mul_same_matrix_with,
};
use crate::dense::trsm::TRSM_BLOCK;
use crate::dense::{Matrix, Perm, ViewMut};

/// A rank-revealing `P·A·Q = L·U` decomposition.
///
/// The decomposed matrix had shape `m × n`; `rank() <= min(m, n)`. Rank
/// deficiency is normal: a rank-deficient input produces a rank-deficient
/// decomposition, not an error.
pub struct Ple<F: FieldBuffer> {
    lu: Matrix<F>,
    p: Perm,
    q: Perm,
    rank: usize,
    active_rows: usize,
    active_cols: usize,
    row_profile: Vec<usize>,
    col_profile: Vec<usize>,
    unit_char2: bool,
    work: MatrixWork<F>,
}

impl<F: FieldBuffer> Clone for Ple<F> {
    fn clone(&self) -> Self {
        Self {
            lu: self.lu.clone(),
            p: self.p.clone(),
            q: self.q.clone(),
            rank: self.rank,
            active_rows: self.active_rows,
            active_cols: self.active_cols,
            row_profile: self.row_profile.clone(),
            col_profile: self.col_profile.clone(),
            unit_char2: self.unit_char2,
            work: MatrixWork::new(),
        }
    }
}

impl<F: FieldBuffer> fmt::Debug for Ple<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Ple")
            .field("field", &F::NAME)
            .field("rows", &self.rows())
            .field("cols", &self.cols())
            .field("rank", &self.rank)
            .finish_non_exhaustive()
    }
}

impl<F: FieldBuffer> Ple<F> {
    /// Decomposes `a`, consuming its storage.
    #[must_use]
    pub fn decompose(a: Matrix<F>) -> Self {
        let (rows, cols) = (a.rows(), a.cols());
        Self::decompose_impl(a, panel_width::<F>(rows, cols), true)
    }

    /// Reuses this decomposition's storage for another matrix of the full
    /// backing shape.
    ///
    /// `fill` receives a zeroed view of the decomposition's backing storage
    /// and must write the next input. The active shape is restored to the
    /// backing matrix dimensions, and the decomposition, permutation vectors,
    /// and rank-profile allocations are recomputed in place. This is the
    /// allocation-free counterpart of repeated [`Ple::decompose`] calls for
    /// fixed-geometry workloads.
    pub fn redecompose(&mut self, fill: impl FnOnce(&mut ViewMut<'_, F>)) {
        self.redecompose_rect_with(self.lu.rows(), self.lu.cols(), fill);
    }

    /// Reuses this decomposition's backing storage to factor a `rows × cols`
    /// active submatrix populated by `fill`.
    ///
    /// `fill` receives a zeroed `rows × cols` [`ViewMut`] over the top-left
    /// active window and must write the next input. After `fill` returns, the
    /// active shape becomes `rows × cols` and the decomposition, permutations,
    /// and rank profiles are recomputed in place. Inactive rows and columns
    /// outside that window are neither zeroed, read, nor factored. When `rows`
    /// and `cols` fit within the backing capacity created by
    /// [`Ple::decompose`], steady-state calls perform zero heap allocations.
    ///
    /// [`into_matrix`](Self::into_matrix) still reclaims the full backing
    /// [`Matrix<F>`].
    ///
    /// # Panics
    ///
    /// Panics if `(rows, cols)` exceeds this decomposition's backing capacity.
    /// This check runs before zeroing, modifying `self`, or calling `fill`.
    #[track_caller]
    pub fn redecompose_rect_with(
        &mut self,
        rows: usize,
        cols: usize,
        fill: impl FnOnce(&mut ViewMut<'_, F>),
    ) {
        assert!(
            rows <= self.lu.rows() && cols <= self.lu.cols(),
            "Ple::redecompose_rect_with: active shape {rows}x{cols} exceeds backing capacity {}x{}",
            self.lu.rows(),
            self.lu.cols()
        );
        {
            let mut view = self.lu.as_rect_view_mut(rows, cols);
            for row in 0..rows {
                view.row_mut(row).fill(0);
            }
            fill(&mut view);
        }
        self.active_rows = rows;
        self.active_cols = cols;
        self.redecompose_impl(panel_width::<F>(rows, cols), true);
    }

    /// Reuses this decomposition's backing storage to factor the top-left
    /// `rows × cols` active submatrix of `matrix` in place.
    ///
    /// After this call, [`rows`](Self::rows), [`cols`](Self::cols),
    /// [`rank`](Self::rank), [`pivot_rows`](Self::pivot_rows),
    /// [`col_rank_profile`](Self::col_rank_profile), and every derived query
    /// reflect only the active `rows × cols` window. Inactive rows and columns
    /// outside that window are neither read nor factored. When `rows` and
    /// `cols` fit within the backing capacity created by [`Ple::decompose`],
    /// steady-state calls perform zero heap allocations.
    ///
    /// [`into_matrix`](Self::into_matrix) still reclaims the full backing
    /// [`Matrix<F>`].
    ///
    /// # Panics
    ///
    /// Panics if `rows > matrix.rows()`, `cols > matrix.cols()`, or if
    /// `(rows, cols)` exceeds this decomposition's backing capacity. All
    /// checks run before modifying `self`.
    #[track_caller]
    pub fn redecompose_rect(&mut self, matrix: &Matrix<F>, rows: usize, cols: usize) {
        assert!(
            rows <= matrix.rows() && cols <= matrix.cols(),
            "Ple::redecompose_rect: active shape {rows}x{cols} exceeds input matrix {}x{}",
            matrix.rows(),
            matrix.cols()
        );
        assert!(
            rows <= self.lu.rows() && cols <= self.lu.cols(),
            "Ple::redecompose_rect: active shape {rows}x{cols} exceeds backing capacity {}x{}",
            self.lu.rows(),
            self.lu.cols()
        );
        let live_bytes = cols * F::BYTES;
        for row in 0..rows {
            self.lu.row_mut(row)[..live_bytes].copy_from_slice(&matrix.row(row)[..live_bytes]);
        }
        self.active_rows = rows;
        self.active_cols = cols;
        self.redecompose_impl(panel_width::<F>(rows, cols), true);
    }

    /// Decomposes with an explicit panel width. The result is independent of
    /// the width, byte for byte.
    #[must_use]
    #[allow(dead_code)] // Reached through the `internals` facade.
    pub(crate) fn decompose_with_panel_width(a: Matrix<F>, panel_width: usize) -> Self {
        Self::decompose_impl(a, panel_width.max(1), false)
    }

    fn decompose_impl(mat: Matrix<F>, panel: usize, auto_unit_panel: bool) -> Self {
        let (rows, cols) = (mat.rows(), mat.cols());
        let mut decomposition = Self {
            lu: mat,
            p: Perm::identity(rows),
            q: Perm::identity(cols),
            rank: 0,
            active_rows: rows,
            active_cols: cols,
            row_profile: Vec::with_capacity(rows),
            col_profile: Vec::with_capacity(cols),
            unit_char2: false,
            work: MatrixWork::new(),
        };
        decomposition.redecompose_impl(panel, auto_unit_panel);
        decomposition
    }

    fn redecompose_impl(&mut self, mut panel: usize, auto_unit_panel: bool) {
        let (rows, cols) = (self.active_rows, self.active_cols);
        self.unit_char2 =
            auto_unit_panel && panel > 1 && is_nonzero_binary_char2(&self.lu, rows, cols);
        if self.unit_char2 {
            panel = 1;
        }
        if panel > 1 && cols > panel && rows >= 2 * MATRIX_MIN_DIM {
            self.work.prealloc();
        }
        self.p.reset_identity();
        self.q.reset_identity();
        if panel == 1 {
            self.rank = factor_unblocked(&mut self.lu, rows, cols, &mut self.p, &mut self.q);
        } else {
            let limit = rows.min(cols);
            let mut frontier = 0;
            let mut wstart = 0;
            while frontier < limit && wstart < cols {
                let wend = (wstart + panel).min(cols);
                let pivots = factor_panel(
                    &mut self.lu,
                    rows,
                    cols,
                    &mut self.p,
                    &mut self.q,
                    frontier,
                    wstart,
                    wend,
                );
                if pivots == 0 {
                    wstart = wend;
                } else {
                    bulk_update(
                        &mut self.lu,
                        rows,
                        cols,
                        frontier,
                        pivots,
                        wend,
                        &mut self.work,
                    );
                    frontier += pivots;
                    wstart = frontier;
                }
            }
            self.rank = frontier;
        }

        self.row_profile.clear();
        self.row_profile.extend(0..rows);
        if rows == self.lu.rows() {
            self.p.apply(&mut self.row_profile);
        } else {
            for (i, &j) in self.p.swaps()[..rows].iter().enumerate() {
                self.row_profile.swap(i, j);
            }
        }
        self.row_profile.truncate(self.rank);
        self.row_profile.sort_unstable();

        self.col_profile.clear();
        self.col_profile.extend(0..cols);
        if cols == self.lu.cols() {
            self.q.apply(&mut self.col_profile);
        } else {
            for (i, &j) in self.q.swaps()[..cols].iter().enumerate() {
                self.col_profile.swap(i, j);
            }
        }
        self.col_profile.truncate(self.rank);
        self.col_profile.sort_unstable();
    }

    /// The rank found by the decomposition.
    #[must_use]
    pub const fn rank(&self) -> usize {
        self.rank
    }

    /// Active rows of the decomposed matrix.
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.active_rows
    }

    /// Active columns of the decomposed matrix.
    #[must_use]
    pub const fn cols(&self) -> usize {
        self.active_cols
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

    /// Reclaims the decomposed matrix's full backing storage.
    #[must_use]
    pub fn into_matrix(self) -> Matrix<F> {
        self.lu
    }

    pub(crate) fn lu_matrix(&self) -> &Matrix<F> {
        &self.lu
    }

    pub(crate) fn p_perm(&self) -> &Perm {
        &self.p
    }

    pub(crate) fn q_perm(&self) -> &Perm {
        &self.q
    }

    pub(crate) const fn is_unit_char2(&self) -> bool {
        self.unit_char2
    }

    /// Attempts to incorporate one new dense row (written into logical row
    /// `self.rank` via `fill`) into the cached `L`/`U` factors in place.
    ///
    /// Requires `self.rank < self.rows()` and `self.rank < self.cols()`.
    /// Returns `true` if the row is linearly independent (advancing `self.rank`
    /// by one and updating `self.lu` and `self.q`), or `false` if dependent
    /// (leaving `self.rank`, `self.q`, and rows `0..self.rank` of `self.lu`
    /// unchanged).
    ///
    /// Note: only `rank()`, `lu_matrix()` rows `0..rank()`, and `q_perm()` are
    /// maintained by this fast path (`p_perm()` and cached rank profiles are
    /// not updated; callers track basis-row indices externally).
    pub(crate) fn try_extend_row(&mut self, fill: impl FnOnce(&mut ViewMut<'_, F>, usize)) -> bool {
        let r = self.rank;
        let cols = self.active_cols;
        debug_assert!(r < self.active_rows && r < cols);

        {
            let mut view = self.lu.as_view_mut();
            view.row_mut(r).fill(0);
            fill(&mut view, r);
        }

        // Apply the existing column permutation `Q` (steps `0..r`) to row `r`.
        let bytes = F::BYTES;
        {
            let row_slice = self.lu.row_mut(r);
            for (i, &j) in self.q.swaps()[..r].iter().enumerate() {
                if i != j {
                    let bi = i * bytes;
                    let bj = j * bytes;
                    for w in 0..bytes {
                        row_slice.swap(bi + w, bj + w);
                    }
                }
            }
        }

        // Eliminate columns `0..r` against `U[0..r, 0..cols]`, storing `L[r, 0..r]`.
        for k in 0..r {
            let entry = self.lu.get(r, k);
            if entry.is_zero() {
                continue;
            }
            let factor = entry.mul(self.lu.get(k, k).inv());
            self.lu.set(r, k, factor);
            let (row_dst, row_src) = self.lu.two_live_rows(r, k);
            crate::row_ops::sub_mul_add::<F>(
                &mut row_dst[(k + 1) * bytes..cols * bytes],
                factor,
                &row_src[(k + 1) * bytes..cols * bytes],
            );
        }

        let Some(c) = (r..cols).find(|&col| !self.lu.get(r, col).is_zero()) else {
            return false;
        };
        if c != r {
            swap_cols_rect(&mut self.lu, self.active_rows, c, r);
            self.q.record_swap(r, c);
        }
        self.rank = r + 1;
        self.unit_char2 = false;
        true
    }
}

/// Single-pass unblocked PLE elimination for `panel == 1`.
fn factor_unblocked<F: FieldBuffer>(
    mat: &mut Matrix<F>,
    rows: usize,
    cols: usize,
    row_perm: &mut Perm,
    col_perm: &mut Perm,
) -> usize {
    let limit = rows.min(cols);
    let bytes = F::BYTES;
    let tail_end = cols * bytes;
    let mut piv = 0;
    let mut col = 0;
    while piv < limit && col < cols {
        let Some(found_row) = (piv..rows).find(|&r| !mat.get(r, col).is_zero()) else {
            col += 1;
            continue;
        };
        if col != piv {
            swap_cols_rect(mat, rows, col, piv);
            col_perm.record_swap(piv, col);
        }
        if found_row != piv {
            mat.swap_rows(found_row, piv);
            row_perm.record_swap(piv, found_row);
        }
        let pivot_inv = mat.get(piv, piv).inv();
        let tail_start = (piv + 1) * bytes;
        for row in (piv + 1)..rows {
            let entry = mat.get(row, piv);
            if entry.is_zero() {
                continue;
            }
            let factor = entry.mul(pivot_inv);
            mat.set(row, piv, factor);
            if tail_start < tail_end {
                let (row_dst, row_src) = mat.two_live_rows(row, piv);
                crate::row_ops::sub_mul_add::<F>(
                    &mut row_dst[tail_start..tail_end],
                    factor,
                    &row_src[tail_start..tail_end],
                );
            }
        }
        piv += 1;
        col += 1;
    }
    piv
}

/// Exchanges columns `c0` and `c1` across logical rows `0..active_rows`.
fn swap_cols_rect<F: FieldBuffer>(mat: &mut Matrix<F>, active_rows: usize, c0: usize, c1: usize) {
    if c0 == c1 {
        return;
    }
    if active_rows == mat.rows() {
        mat.swap_cols(c0, c1);
        return;
    }
    let (b0, b1) = (c0 * F::BYTES, c1 * F::BYTES);
    for r in 0..active_rows {
        let row = mat.row_mut(r);
        for w in 0..F::BYTES {
            row.swap(b0 + w, b1 + w);
        }
    }
}

/// Factors one panel: up to `wend - wstart` pivot steps starting at row and
/// column position `frontier`, with the pivot search restricted to column
/// positions `[step, wend)`. Returns the number of pivots found; fewer than
/// requested means every column in the window is zero below the frontier.
#[allow(clippy::too_many_arguments)]
fn factor_panel<F: FieldBuffer>(
    mat: &mut Matrix<F>,
    rows: usize,
    cols: usize,
    row_perm: &mut Perm,
    col_perm: &mut Perm,
    frontier: usize,
    wstart: usize,
    wend: usize,
) -> usize {
    let limit = rows.min(cols);
    let mut piv = frontier;
    let bytes = F::BYTES;
    while piv < limit && piv < wend && piv - frontier < wend - wstart {
        let Some((found_row, found_col)) = find_pivot(mat, rows, piv, wstart, wend) else {
            break;
        };
        if found_col != piv {
            swap_cols_rect(mat, rows, found_col, piv);
            col_perm.record_swap(piv, found_col);
        }
        if found_row != piv {
            mat.swap_rows(found_row, piv);
            row_perm.record_swap(piv, found_row);
        }
        let pivot_inv = mat.get(piv, piv).inv();
        for row in (piv + 1)..rows {
            let entry = mat.get(row, piv);
            if entry.is_zero() {
                continue;
            }
            let factor = entry.mul(pivot_inv);
            mat.set(row, piv, factor);
            let (row_dst, row_src) = mat.two_live_rows(row, piv);
            crate::row_ops::sub_mul_add::<F>(
                &mut row_dst[(piv + 1) * bytes..wend * bytes],
                factor,
                &row_src[(piv + 1) * bytes..wend * bytes],
            );
        }
        piv += 1;
    }
    piv - frontier
}

/// The first pivot in the unblocked sweep order: the leftmost column position
/// in `[max(step, wstart), wend)` with a nonzero entry at or below row
/// `step`, and that column's first nonzero row.
fn find_pivot<F: FieldBuffer>(
    mat: &Matrix<F>,
    rows: usize,
    step: usize,
    wstart: usize,
    wend: usize,
) -> Option<(usize, usize)> {
    for col in step.max(wstart)..wend {
        for row in step..rows {
            if !mat.get(row, col).is_zero() {
                return Some((row, col));
            }
        }
    }
    None
}

/// The trailing update after a panel: the triangular solve of the pivot
/// rows' right parts, then the rank-`pivots` Level-3 update of the trailing
/// submatrix. Both cover only columns `[wend, cols)`.
fn bulk_update<F: FieldBuffer>(
    mat: &mut Matrix<F>,
    rows: usize,
    cols: usize,
    frontier: usize,
    pivots: usize,
    wend: usize,
    work: &mut MatrixWork<F>,
) {
    if wend >= cols {
        return;
    }
    let col_bytes = (wend * F::BYTES)..(cols * F::BYTES);
    if pivots == 1 {
        for row in (frontier + 1)..rows {
            let factor = mat.get(row, frontier);
            if factor.is_zero() {
                continue;
            }
            let (row_dst, row_src) = mat.two_live_rows(row, frontier);
            crate::row_ops::sub_mul_add::<F>(
                &mut row_dst[col_bytes.clone()],
                factor,
                &row_src[col_bytes.clone()],
            );
        }
        return;
    }
    // U12 = L11^-1 · A12, in place on the pivot rows.
    solve_u12_rect(mat, frontier, frontier + pivots, col_bytes.clone(), work);
    // A22 -= L21 · U12 on trailing rows.
    sub_mul_same_matrix_with(
        mat,
        (frontier + pivots)..rows,
        frontier..(frontier + pivots),
        col_bytes,
        work,
    );
}

/// Recursively solves `L11 · U12 = A12` in place over rows `lo..hi` and
/// trailing byte range `col_bytes`.
fn solve_u12_rect<F: FieldBuffer>(
    mat: &mut Matrix<F>,
    lo: usize,
    hi: usize,
    col_bytes: core::ops::Range<usize>,
    work: &mut MatrixWork<F>,
) {
    let n = hi - lo;
    if n <= TRSM_BLOCK || !has_non_unit_lower(mat, lo, hi) {
        for row in lo..hi {
            for src in lo..row {
                let factor = mat.get(row, src);
                if factor.is_zero() {
                    continue;
                }
                let (row_dst, row_src) = mat.two_live_rows(row, src);
                crate::row_ops::sub_mul_add::<F>(
                    &mut row_dst[col_bytes.clone()],
                    factor,
                    &row_src[col_bytes.clone()],
                );
            }
        }
        return;
    }
    let mid = lo + n / 2;
    solve_u12_rect(mat, lo, mid, col_bytes.clone(), work);
    sub_mul_same_matrix_with(mat, mid..hi, lo..mid, col_bytes.clone(), work);
    solve_u12_rect(mat, mid, hi, col_bytes, work);
}
