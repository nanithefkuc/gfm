//! Compiled coefficient factorization plans for payload-independent solving.
//!
//! [`HybridPlan`] captures the sparse schedule, compacted deferred-operation
//! log, compiled dense `L`/`U` factors, forward original-row back-substitution,
//! and verification metadata produced by [`Hybrid::compile_plan`](super::Hybrid::compile_plan).
//! The plan is immutable, `Send + Sync`, and independent of symbol length, so
//! one compiled plan can solve over any whole-element `sym_len` using a
//! caller-owned [`HybridPlanScratch`].

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::fmt;

use fgf::{Elem, FieldBuffer, FieldElem, ops};

use crate::InconsistentError;
use crate::dense::{Matrix, Ple};
use crate::hybrid::deferred::DeferredLog;
use crate::hybrid::sparse::{InputStore, Row};

/// Accumulates `buf[dst * pitch .. dst * pitch + sym_len] += factor * buf[src * pitch .. src * pitch + sym_len]`.
#[inline]
pub(crate) fn row_axpy_pitched<F: FieldBuffer>(
    buf: &mut [u8],
    pitch: usize,
    sym_len: usize,
    dst: usize,
    src: usize,
    factor: Elem<F>,
) {
    debug_assert_ne!(dst, src);
    let (lo, hi) = if dst < src { (dst, src) } else { (src, dst) };
    let (head, tail) = buf.split_at_mut(hi * pitch);
    let (dst_s, src_s) = if dst < src {
        (
            &mut head[lo * pitch..lo * pitch + sym_len],
            &tail[..sym_len],
        )
    } else {
        (
            &mut tail[..sym_len],
            &head[lo * pitch..lo * pitch + sym_len],
        )
    };
    crate::row_ops::mul_add::<F>(dst_s, factor, src_s);
}

/// Accumulates `buf[dst] += factor * buf[src]` over packed rows of width `sym_len`.
pub(crate) fn row_axpy<F: FieldBuffer>(
    buf: &mut [u8],
    sym_len: usize,
    dst: usize,
    src: usize,
    factor: Elem<F>,
) {
    row_axpy_pitched::<F>(buf, sym_len, sym_len, dst, src, factor);
}

/// Adds `matrix.row(col)` into `dst` for every `col` in `cols` where
/// `col as usize != skip_col` (pass `usize::MAX` to include every entry),
/// batching up to 64 row offsets on the stack for [`ops::add_gather_offsets`].
fn gather_add_rows<F: FieldBuffer>(
    dst: &mut [u8],
    matrix: &Matrix<F>,
    cols: &[u32],
    skip_col: usize,
    use_offsets: bool,
) {
    if use_offsets {
        let region = matrix.region();
        let mut offsets = [0u32; 64];
        let mut n = 0usize;
        if matrix.is_identity_map() {
            let pitch = matrix.pitch() as u32;
            for &col in cols {
                if col as usize != skip_col {
                    debug_assert!((col as usize) < matrix.rows());
                    offsets[n] = col * pitch;
                    n += 1;
                    if n == offsets.len() {
                        ops::add_gather_offsets::<F>(dst, &offsets, region);
                        n = 0;
                    }
                }
            }
        } else {
            for &col in cols {
                if col as usize != skip_col {
                    offsets[n] = matrix.row_offset(col as usize) as u32;
                    n += 1;
                    if n == offsets.len() {
                        ops::add_gather_offsets::<F>(dst, &offsets, region);
                        n = 0;
                    }
                }
            }
        }
        if n > 0 {
            ops::add_gather_offsets::<F>(dst, &offsets[..n], region);
        }
    } else {
        for &col in cols {
            if col as usize != skip_col {
                ops::add_assign::<F>(dst, matrix.row(col as usize));
            }
        }
    }
}

/// Substitutes a binary (characteristic-two, unit-coefficient) original pivot
/// equation into `values.row_mut(pivot_col)`, excluding `pivot_col` from `cols`.
pub(crate) fn back_substitute_binary_row<F: FieldBuffer>(
    values: &mut Matrix<F>,
    pivot_col: usize,
    rhs: Option<&[u8]>,
    cols: &[u32],
    off_count: usize,
    use_offsets: bool,
    temp_rhs: &mut [u8],
) {
    if off_count >= 2 && !temp_rhs.is_empty() && use_offsets {
        if let Some(src) = rhs {
            temp_rhs.copy_from_slice(src);
        } else {
            temp_rhs.fill(0);
        }
        gather_add_rows(temp_rhs, values, cols, pivot_col, true);
        values.row_mut(pivot_col).copy_from_slice(temp_rhs);
        return;
    }
    let dst_row = values.row_mut(pivot_col);
    if let Some(src) = rhs {
        dst_row.copy_from_slice(src);
    } else {
        dst_row.fill(0);
    }
    for &col in cols {
        if col as usize != pivot_col {
            let (dst, src) = values.two_live_rows(pivot_col, col as usize);
            ops::add_assign::<F>(dst, src);
        }
    }
}

/// Evaluates the sum of `values` rows indexed by `cols` into `verify_rhs`.
pub(crate) fn eval_binary_sum<F: FieldBuffer>(
    verify_rhs: &mut [u8],
    cols: &[u32],
    values: &Matrix<F>,
    use_offsets: bool,
) {
    verify_rhs.fill(0);
    if cols.len() >= 2 && !verify_rhs.is_empty() && use_offsets {
        gather_add_rows(verify_rhs, values, cols, usize::MAX, true);
    } else {
        for &col in cols {
            ops::add_assign::<F>(verify_rhs, values.row(col as usize));
        }
    }
}

/// One chunk of released deferred rows and its source-major pivot-row RHS
/// multipliers.
#[derive(Clone)]
pub(crate) struct DeferredRhsChunk<F: FieldBuffer> {
    pub(crate) lanes: Vec<u32>,
    pub(crate) sources: Vec<u32>,
    pub(crate) coeffs: Vec<Elem<F>>,
    pub(crate) nonzero_ops: usize,
}

impl<F: FieldBuffer> DeferredRhsChunk<F> {
    /// Replays this chunk's deferred RHS combinations into `slab` (`lanes.len() * sym_len`
    /// bytes) using stack batches of up to 64 sources through [`ops::mul_add_matrix`].
    pub(crate) fn replay<'a>(
        &self,
        sym_len: usize,
        slab: &mut [u8],
        rhs_row: impl Fn(usize) -> Option<&'a [u8]>,
    ) {
        const BATCH: usize = 64;
        let row_cnt = self.lanes.len();
        debug_assert_eq!(slab.len(), row_cnt * sym_len);
        for (j, &lane_row) in self.lanes.iter().enumerate() {
            let dst = &mut slab[j * sym_len..(j + 1) * sym_len];
            if let Some(bytes) = rhs_row(lane_row as usize) {
                dst.copy_from_slice(bytes);
            } else {
                dst.fill(0);
            }
        }
        if sym_len == 0 || self.sources.is_empty() || row_cnt == 0 {
            return;
        }
        if row_cnt == 1 {
            for (s_idx, &src_row) in self.sources.iter().enumerate() {
                if let Some(src_bytes) = rhs_row(src_row as usize) {
                    crate::row_ops::mul_add::<F>(slab, self.coeffs[s_idx], src_bytes);
                }
            }
            return;
        }
        let mut terms: [(&[Elem<F>], &[u8]); BATCH] = [(&[], &[]); BATCH];
        let mut batch_len = 0usize;
        for (s_idx, &src_row) in self.sources.iter().enumerate() {
            if let Some(src_bytes) = rhs_row(src_row as usize) {
                let c_start = s_idx * row_cnt;
                terms[batch_len] = (&self.coeffs[c_start..c_start + row_cnt], src_bytes);
                batch_len += 1;
                if batch_len == BATCH {
                    ops::mul_add_matrix::<F>(slab, sym_len, row_cnt, &terms[..batch_len]);
                    batch_len = 0;
                }
            }
        }
        if batch_len > 0 {
            ops::mul_add_matrix::<F>(slab, sym_len, row_cnt, &terms[..batch_len]);
        }
    }
}

/// Sparse CSR `L`/`U` factors extracted once from a residual `Ple`.
#[derive(Clone)]
pub(crate) struct CompiledDenseFactors<F: FieldBuffer> {
    dense_rank: usize,
    p_rows: Vec<u32>,
    q_cols: Vec<u32>,
    diag_inv: Vec<Elem<F>>,
    l_unit_offsets: Vec<usize>,
    l_unit_srcs: Vec<u32>,
    l_field_offsets: Vec<usize>,
    l_field_srcs: Vec<u32>,
    l_field_factors: Vec<Elem<F>>,
    u_unit_offsets: Vec<usize>,
    u_unit_srcs: Vec<u32>,
    u_field_offsets: Vec<usize>,
    u_field_srcs: Vec<u32>,
    u_field_factors: Vec<Elem<F>>,
}

impl<F: FieldBuffer> Default for CompiledDenseFactors<F> {
    fn default() -> Self {
        Self::new()
    }
}

impl<F: FieldBuffer> CompiledDenseFactors<F> {
    /// Creates an empty factor buffer without allocating.
    pub(crate) fn new() -> Self {
        Self {
            dense_rank: 0,
            p_rows: Vec::new(),
            q_cols: Vec::new(),
            diag_inv: Vec::new(),
            l_unit_offsets: Vec::new(),
            l_unit_srcs: Vec::new(),
            l_field_offsets: Vec::new(),
            l_field_srcs: Vec::new(),
            l_field_factors: Vec::new(),
            u_unit_offsets: Vec::new(),
            u_unit_srcs: Vec::new(),
            u_field_offsets: Vec::new(),
            u_field_srcs: Vec::new(),
            u_field_factors: Vec::new(),
        }
    }

    /// Extracts sparse `L`/`U` factors and row/column permutations from `ple` into a new value.
    #[cfg(test)]
    pub(crate) fn from_ple(ple: &Ple<F>, source_rows: &[usize], inactive: &[u32]) -> Self {
        let mut p_rows: Vec<u32> = source_rows.iter().map(|&r| r as u32).collect();
        ple.p_perm().apply(&mut p_rows);
        p_rows.truncate(ple.rank());
        let mut out = Self::new();
        out.reset_from_lu(ple, &p_rows, inactive);
        out
    }

    /// Replaces the compiled factors from `ple`'s top `ple.rank()` rows using
    /// caller-supplied `p_rows` (aligned 1-to-1 with `lu` rows `0..ple.rank()`),
    /// reusing existing heap capacities.
    pub(crate) fn reset_from_lu(&mut self, ple: &Ple<F>, p_rows: &[u32], inactive: &[u32]) {
        let dense_rank = ple.rank();
        debug_assert_eq!(dense_rank, p_rows.len());
        self.dense_rank = dense_rank;

        self.p_rows.clear();
        self.p_rows.extend_from_slice(p_rows);

        self.q_cols.clear();
        self.q_cols.extend_from_slice(inactive);
        ple.q_perm().apply(&mut self.q_cols);

        let lu = ple.lu_matrix();

        self.l_unit_offsets.clear();
        self.l_unit_srcs.clear();
        self.l_field_offsets.clear();
        self.l_field_srcs.clear();
        self.l_field_factors.clear();
        self.l_unit_offsets.push(0);
        self.l_field_offsets.push(0);

        for row in 0..dense_rank {
            for src in 0..row {
                let f = lu.get(row, src);
                if !f.is_zero() {
                    let neg = f.neg();
                    if neg.is_one() {
                        self.l_unit_srcs.push(src as u32);
                    } else {
                        self.l_field_srcs.push(src as u32);
                        self.l_field_factors.push(neg);
                    }
                }
            }
            self.l_unit_offsets.push(self.l_unit_srcs.len());
            self.l_field_offsets.push(self.l_field_srcs.len());
        }

        self.diag_inv.clear();
        self.u_unit_offsets.clear();
        self.u_unit_srcs.clear();
        self.u_field_offsets.clear();
        self.u_field_srcs.clear();
        self.u_field_factors.clear();
        self.u_unit_offsets.push(0);
        self.u_field_offsets.push(0);

        for piv in 0..dense_rank {
            self.diag_inv.push(lu.get(piv, piv).inv());
            for term in (piv + 1)..dense_rank {
                let f = lu.get(piv, term);
                if !f.is_zero() {
                    let neg = f.neg();
                    if neg.is_one() {
                        self.u_unit_srcs.push(term as u32);
                    } else {
                        self.u_field_srcs.push(term as u32);
                        self.u_field_factors.push(neg);
                    }
                }
            }
            self.u_unit_offsets.push(self.u_unit_srcs.len());
            self.u_field_offsets.push(self.u_field_srcs.len());
        }
    }

    pub(crate) fn p_rows(&self) -> &[u32] {
        &self.p_rows
    }

    /// Solves `dense_work` (already populated in `P`-permuted order for `0..dense_rank`)
    /// through `L` and `U` and scatters the inactive column results into `values`.
    pub(crate) fn solve_into_values(
        &self,
        dense_work: &mut Matrix<F>,
        verify_rhs: &mut [u8],
        values: &mut Matrix<F>,
    ) {
        if self.dense_rank > 0 && !verify_rhs.is_empty() {
            let use_offsets = dense_work.row_offsets_fit_u32();
            self.apply_factors_with_offsets(dense_work, use_offsets, verify_rhs);
        }

        for (j, &col) in self.q_cols[..self.dense_rank].iter().enumerate() {
            values
                .row_mut(col as usize)
                .copy_from_slice(dense_work.row(j));
        }
        for &col in &self.q_cols[self.dense_rank..] {
            values.row_mut(col as usize).fill(0);
        }
    }

    pub(crate) fn apply_factors_with_offsets(
        &self,
        dense_work: &mut Matrix<F>,
        use_offsets: bool,
        verify_rhs: &mut [u8],
    ) {
        for row in 0..self.dense_rank {
            let u_start = self.l_unit_offsets[row];
            let u_end = self.l_unit_offsets[row + 1];
            let f_start = self.l_field_offsets[row];
            let f_end = self.l_field_offsets[row + 1];
            Self::apply_sparse_tri_row(
                dense_work,
                row,
                &self.l_unit_srcs[u_start..u_end],
                &self.l_field_srcs[f_start..f_end],
                &self.l_field_factors[f_start..f_end],
                use_offsets,
                verify_rhs,
            );
        }
        for piv in (0..self.dense_rank).rev() {
            let u_start = self.u_unit_offsets[piv];
            let u_end = self.u_unit_offsets[piv + 1];
            let f_start = self.u_field_offsets[piv];
            let f_end = self.u_field_offsets[piv + 1];
            Self::apply_sparse_tri_row(
                dense_work,
                piv,
                &self.u_unit_srcs[u_start..u_end],
                &self.u_field_srcs[f_start..f_end],
                &self.u_field_factors[f_start..f_end],
                use_offsets,
                verify_rhs,
            );
            let inv = self.diag_inv[piv];
            if !inv.is_one() {
                ops::mul_assign::<F>(dense_work.row_mut(piv), inv);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_sparse_tri_row(
        dense_work: &mut Matrix<F>,
        row: usize,
        unit_srcs: &[u32],
        field_srcs: &[u32],
        field_factors: &[Elem<F>],
        use_offsets: bool,
        verify_rhs: &mut [u8],
    ) {
        if unit_srcs.len() == 1 {
            let (dst, src) = dense_work.two_live_rows(row, unit_srcs[0] as usize);
            ops::add_assign::<F>(dst, src);
        } else if unit_srcs.len() >= 2 {
            if use_offsets {
                verify_rhs.copy_from_slice(dense_work.row(row));
                gather_add_rows(verify_rhs, dense_work, unit_srcs, usize::MAX, true);
                dense_work.row_mut(row).copy_from_slice(verify_rhs);
            } else {
                for &src_idx in unit_srcs {
                    let (dst, src) = dense_work.two_live_rows(row, src_idx as usize);
                    ops::add_assign::<F>(dst, src);
                }
            }
        }
        for (&src_idx, &factor) in field_srcs.iter().zip(field_factors) {
            let (dst, src) = dense_work.two_live_rows(row, src_idx as usize);
            crate::row_ops::mul_add::<F>(dst, factor, src);
        }
    }
}

/// Reusable workspace for [`HybridPlan::solve_into`] and [`HybridPlan::solve_rows_into`].
///
/// Grow-only buffers keep repeated solves over the same or smaller geometry
/// allocation-free after warm-up. One scratch may be reused across solves of
/// different plans or symbol lengths.
pub struct HybridPlanScratch<F: FieldBuffer> {
    deferred_rhs: Vec<u8>,
    dense_work: Option<Matrix<F>>,
    verify_rhs: Vec<u8>,
}

impl<F: FieldBuffer> HybridPlanScratch<F> {
    /// Creates an empty scratch workspace.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            deferred_rhs: Vec::new(),
            dense_work: None,
            verify_rhs: Vec::new(),
        }
    }
}

impl<F: FieldBuffer> Default for HybridPlanScratch<F> {
    fn default() -> Self {
        Self::new()
    }
}

impl<F: FieldBuffer> fmt::Debug for HybridPlanScratch<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HybridPlanScratch")
            .field("field", &F::NAME)
            .finish_non_exhaustive()
    }
}

#[derive(Clone, Copy)]
struct CompactOp<F: FieldBuffer> {
    dst_slot: u32,
    src_slot: u32,
    factor: Elem<F>,
}

#[derive(Clone, Copy)]
enum DenseRhsSource {
    CompactWork(u32),
    Deferred(u32),
    Original(u32),
}

struct VerifyRow {
    orig_row: u32,
    deferred_slot: u32,
    is_binary: bool,
    span_start: usize,
    span_end: usize,
}

/// Borrowed inputs from [`Hybrid`](super::Hybrid) needed to compile a [`HybridPlan`].
pub(crate) struct PlanInputs<'a, F: FieldBuffer> {
    pub(crate) cols: usize,
    pub(crate) rank: usize,
    pub(crate) determined: &'a [bool],
    pub(crate) input: &'a InputStore<F>,
    pub(crate) deferred_slot: &'a [u32],
    pub(crate) release_order: &'a [usize],
    pub(crate) deferred_rhs_chunks: &'a [DeferredRhsChunk<F>],
    pub(crate) log: &'a DeferredLog<F>,
    pub(crate) pivots: &'a [(usize, u32, Elem<F>)],
    pub(crate) basis_rows: &'a [usize],
    pub(crate) in_independent_set: &'a [bool],
    pub(crate) work_rows: &'a [Row<F>],
    pub(crate) compiled_dense: CompiledDenseFactors<F>,
}

/// Immutable, `Send + Sync` compiled coefficient factorization of a
/// [`Hybrid`](super::Hybrid) system.
///
/// Built by [`Hybrid::compile_plan`](super::Hybrid::compile_plan) from the
/// pushed equations' coefficients alone, independent of symbol length `sym_len`.
/// Solving against new payloads via [`Self::solve_into`] or
/// [`Self::solve_rows_into`] replays the compiled plan into caller-owned
/// storage without re-analyzing the sparse structure or re-factoring the dense
/// block.
pub struct HybridPlan<F: FieldBuffer> {
    cols: usize,
    equations: usize,
    rank: usize,
    determined: Box<[bool]>,
    compact_orig_rows: Box<[u32]>,
    compact_ops: Box<[CompactOp<F>]>,
    deferred_chunks: Box<[DeferredRhsChunk<F>]>,
    total_deferred: usize,
    p_row_sources: Box<[DenseRhsSource]>,
    compiled_dense: CompiledDenseFactors<F>,
    pivot_rows: Box<[u32]>,
    pivot_cols: Box<[u32]>,
    pivot_invs: Box<[Elem<F>]>,
    pivot_is_binary: Box<[bool]>,
    bin_offsets: Box<[usize]>,
    bin_cols: Box<[u32]>,
    fld_offsets: Box<[usize]>,
    fld_cols: Box<[u32]>,
    fld_neg_coeffs: Box<[Elem<F>]>,
    verify_rows: Box<[VerifyRow]>,
    verify_bin_cols: Box<[u32]>,
    verify_fld_cols: Box<[u32]>,
    verify_fld_coeffs: Box<[Elem<F>]>,
}

impl<F: FieldBuffer> fmt::Debug for HybridPlan<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HybridPlan")
            .field("field", &F::NAME)
            .field("cols", &self.cols)
            .field("equations", &self.equations)
            .field("rank", &self.rank)
            .finish_non_exhaustive()
    }
}

struct CompactLogBuild<F: FieldBuffer> {
    orig_rows: Box<[u32]>,
    ops: Box<[CompactOp<F>]>,
    p_row_sources: Box<[DenseRhsSource]>,
}

struct BackSubBuild<F: FieldBuffer> {
    pivot_rows: Box<[u32]>,
    pivot_cols: Box<[u32]>,
    pivot_invs: Box<[Elem<F>]>,
    pivot_is_binary: Box<[bool]>,
    bin_offsets: Box<[usize]>,
    bin_cols: Box<[u32]>,
    fld_offsets: Box<[usize]>,
    fld_cols: Box<[u32]>,
    fld_neg_coeffs: Box<[Elem<F>]>,
}

struct VerifyBuild<F: FieldBuffer> {
    rows: Box<[VerifyRow]>,
    bin_cols: Box<[u32]>,
    fld_cols: Box<[u32]>,
    fld_coeffs: Box<[Elem<F>]>,
}

impl<F: FieldBuffer> HybridPlan<F> {
    pub(crate) fn from_analysis(inputs: PlanInputs<'_, F>) -> Self {
        let m = inputs.input.len();
        let compact = Self::build_compact_log(&inputs, m);
        let back_sub = Self::build_back_sub(inputs.input, inputs.pivots);
        let verify = Self::build_verify(&inputs, m);

        Self {
            cols: inputs.cols,
            equations: m,
            rank: inputs.rank,
            determined: inputs.determined.to_vec().into_boxed_slice(),
            compact_orig_rows: compact.orig_rows,
            compact_ops: compact.ops,
            deferred_chunks: inputs.deferred_rhs_chunks.to_vec().into_boxed_slice(),
            total_deferred: inputs.release_order.len(),
            p_row_sources: compact.p_row_sources,
            compiled_dense: inputs.compiled_dense,
            pivot_rows: back_sub.pivot_rows,
            pivot_cols: back_sub.pivot_cols,
            pivot_invs: back_sub.pivot_invs,
            pivot_is_binary: back_sub.pivot_is_binary,
            bin_offsets: back_sub.bin_offsets,
            bin_cols: back_sub.bin_cols,
            fld_offsets: back_sub.fld_offsets,
            fld_cols: back_sub.fld_cols,
            fld_neg_coeffs: back_sub.fld_neg_coeffs,
            verify_rows: verify.rows,
            verify_bin_cols: verify.bin_cols,
            verify_fld_cols: verify.fld_cols,
            verify_fld_coeffs: verify.fld_coeffs,
        }
    }

    fn build_compact_log(inputs: &PlanInputs<'_, F>, m: usize) -> CompactLogBuild<F> {
        let mut has_log_dst = alloc::vec![false; m];
        for op in inputs.log.ops() {
            has_log_dst[op.dst as usize] = true;
        }
        let mut plan_needed = alloc::vec![false; m];
        for &b in inputs.basis_rows {
            if inputs.deferred_slot[b] == u32::MAX && has_log_dst[b] {
                plan_needed[b] = true;
            }
        }
        for op in inputs.log.ops().iter().rev() {
            if plan_needed[op.dst as usize] {
                plan_needed[op.src as usize] = true;
            }
        }

        let mut orig_to_compact = alloc::vec![u32::MAX; m];
        let mut compact_orig_rows = Vec::new();
        for (r, &is_needed) in plan_needed.iter().enumerate() {
            if is_needed {
                orig_to_compact[r] = compact_orig_rows.len() as u32;
                compact_orig_rows.push(r as u32);
            }
        }
        let mut compact_ops = Vec::new();
        for op in inputs.log.ops() {
            if plan_needed[op.dst as usize] {
                compact_ops.push(CompactOp {
                    dst_slot: orig_to_compact[op.dst as usize],
                    src_slot: orig_to_compact[op.src as usize],
                    factor: op.factor,
                });
            }
        }

        let p_row_sources: Vec<DenseRhsSource> = inputs
            .compiled_dense
            .p_rows()
            .iter()
            .map(|&row| {
                let r = row as usize;
                if inputs.deferred_slot[r] != u32::MAX {
                    DenseRhsSource::Deferred(inputs.deferred_slot[r])
                } else if orig_to_compact[r] != u32::MAX {
                    DenseRhsSource::CompactWork(orig_to_compact[r])
                } else {
                    DenseRhsSource::Original(row)
                }
            })
            .collect();

        CompactLogBuild {
            orig_rows: compact_orig_rows.into_boxed_slice(),
            ops: compact_ops.into_boxed_slice(),
            p_row_sources: p_row_sources.into_boxed_slice(),
        }
    }

    fn build_back_sub(input: &InputStore<F>, pivots: &[(usize, u32, Elem<F>)]) -> BackSubBuild<F> {
        let p_len = pivots.len();
        let mut pivot_rows = Vec::with_capacity(p_len);
        let mut pivot_cols = Vec::with_capacity(p_len);
        let mut pivot_invs = Vec::with_capacity(p_len);
        let mut pivot_is_binary = Vec::with_capacity(p_len);
        let mut bin_offsets = Vec::with_capacity(p_len + 1);
        let mut bin_cols = Vec::new();
        let mut fld_offsets = Vec::with_capacity(p_len + 1);
        let mut fld_cols = Vec::new();
        let mut fld_neg_coeffs = Vec::new();
        bin_offsets.push(0);
        fld_offsets.push(0);

        for &(row, pivot_col, pivot_inv) in pivots {
            pivot_rows.push(row as u32);
            pivot_cols.push(pivot_col);
            pivot_invs.push(pivot_inv);
            let source = input.row(row);
            pivot_is_binary.push(source.binary);
            if source.binary {
                for &col in source.cols {
                    if col != pivot_col {
                        bin_cols.push(col);
                    }
                }
            } else {
                for (&col, &coeff) in source.cols.iter().zip(source.coeffs) {
                    if col != pivot_col {
                        fld_cols.push(col);
                        fld_neg_coeffs.push(coeff.neg());
                    }
                }
            }
            bin_offsets.push(bin_cols.len());
            fld_offsets.push(fld_cols.len());
        }

        BackSubBuild {
            pivot_rows: pivot_rows.into_boxed_slice(),
            pivot_cols: pivot_cols.into_boxed_slice(),
            pivot_invs: pivot_invs.into_boxed_slice(),
            pivot_is_binary: pivot_is_binary.into_boxed_slice(),
            bin_offsets: bin_offsets.into_boxed_slice(),
            bin_cols: bin_cols.into_boxed_slice(),
            fld_offsets: fld_offsets.into_boxed_slice(),
            fld_cols: fld_cols.into_boxed_slice(),
            fld_neg_coeffs: fld_neg_coeffs.into_boxed_slice(),
        }
    }

    fn build_verify(inputs: &PlanInputs<'_, F>, m: usize) -> VerifyBuild<F> {
        let mut rows = Vec::new();
        let mut bin_cols = Vec::new();
        let mut fld_cols = Vec::new();
        let mut fld_coeffs = Vec::new();
        for r in 0..m {
            if inputs.in_independent_set[r] {
                continue;
            }
            if inputs.deferred_slot[r] == u32::MAX {
                let source = inputs.input.row(r);
                if source.binary {
                    let span_start = bin_cols.len();
                    bin_cols.extend_from_slice(source.cols);
                    let span_end = bin_cols.len();
                    rows.push(VerifyRow {
                        orig_row: r as u32,
                        deferred_slot: u32::MAX,
                        is_binary: true,
                        span_start,
                        span_end,
                    });
                } else {
                    let span_start = fld_cols.len();
                    fld_cols.extend_from_slice(source.cols);
                    fld_coeffs.extend_from_slice(source.coeffs);
                    let span_end = fld_cols.len();
                    rows.push(VerifyRow {
                        orig_row: r as u32,
                        deferred_slot: u32::MAX,
                        is_binary: false,
                        span_start,
                        span_end,
                    });
                }
            } else {
                let work = &inputs.work_rows[r];
                let span_start = fld_cols.len();
                fld_cols.extend_from_slice(&work.cols);
                fld_coeffs.extend_from_slice(&work.coeffs);
                let span_end = fld_cols.len();
                rows.push(VerifyRow {
                    orig_row: r as u32,
                    deferred_slot: inputs.deferred_slot[r],
                    is_binary: false,
                    span_start,
                    span_end,
                });
            }
        }
        VerifyBuild {
            rows: rows.into_boxed_slice(),
            bin_cols: bin_cols.into_boxed_slice(),
            fld_cols: fld_cols.into_boxed_slice(),
            fld_coeffs: fld_coeffs.into_boxed_slice(),
        }
    }

    /// The number of unknowns (columns) in the compiled system.
    #[must_use]
    pub const fn cols(&self) -> usize {
        self.cols
    }

    /// The number of pushed equations in the compiled system.
    #[must_use]
    pub const fn equations(&self) -> usize {
        self.equations
    }

    /// The system rank.
    #[must_use]
    pub const fn rank(&self) -> usize {
        self.rank
    }

    /// Whether every unknown is determined by the system.
    #[must_use]
    pub const fn is_full_rank(&self) -> bool {
        self.rank == self.cols
    }

    /// Per-column determinedness flags (`cols()` entries).
    #[must_use]
    pub fn determined(&self) -> &[bool] {
        &self.determined
    }

    /// Whether `col` is determined by the system.
    ///
    /// # Panics
    ///
    /// Panics if `col >= self.cols()`.
    #[must_use]
    #[track_caller]
    pub fn is_determined(&self, col: usize) -> bool {
        assert!(
            col < self.determined.len(),
            "HybridPlan::is_determined: column {col} out of bounds for {} columns",
            self.determined.len()
        );
        self.determined[col]
    }

    /// Solves the compiled system against a contiguous packed payload buffer
    /// (`equations * sym_len` bytes) into `values`, reusing `scratch`.
    ///
    /// Returns the system rank. On success, `values` holds a particular
    /// solution whose undetermined columns are schedule-dependent. On an
    /// inconsistent system, `values` may have been overwritten and holds no
    /// valid solution.
    ///
    /// One compiled plan supports any whole-element `sym_len` (`0` included),
    /// independent of the symbol width used when building the source
    /// [`Hybrid`](super::Hybrid).
    ///
    /// # Errors
    ///
    /// [`InconsistentError`] if the system has no solution for `rhs`. `row`
    /// indexes a pushed equation contradicting the independent basis.
    ///
    /// # Panics
    ///
    /// Panics if `sym_len` is not a multiple of `F::BYTES`, `rhs.len()` is not
    /// `self.equations() * sym_len`, `values.rows() != self.cols()`, or
    /// `values.cols() != sym_len / F::BYTES`. All checks run before any byte
    /// of `values` is written.
    #[track_caller]
    pub fn solve_into(
        &self,
        rhs: &[u8],
        sym_len: usize,
        values: &mut Matrix<F>,
        scratch: &mut HybridPlanScratch<F>,
    ) -> Result<usize, InconsistentError> {
        let sym_cols = self.check_solve_geometry("HybridPlan::solve_into", sym_len, values);
        assert_eq!(
            self.equations.checked_mul(sym_len),
            Some(rhs.len()),
            "HybridPlan::solve_into: payload slice has {} bytes, expected {} ({} equations x {sym_len} bytes)",
            rhs.len(),
            self.equations.saturating_mul(sym_len),
            self.equations
        );
        self.solve_rows_unchecked(
            |r| Some(&rhs[r * sym_len..(r + 1) * sym_len]),
            sym_len,
            sym_cols,
            values,
            scratch,
        )
    }

    /// Solves the compiled system against a per-equation payload callback into
    /// `values`, reusing `scratch`.
    ///
    /// `rhs_row(r)` returns `Some(slice)` for equation `r`'s `sym_len`-byte
    /// payload, or `None` to treat equation `r`'s right-hand side as zero.
    /// Returns the system rank. On an inconsistent system, `values` may have
    /// been overwritten and holds no valid solution.
    ///
    /// # Errors
    ///
    /// [`InconsistentError`] if the system has no solution for the supplied
    /// payloads. `row` indexes a pushed equation contradicting the independent
    /// basis.
    ///
    /// # Panics
    ///
    /// Panics if `sym_len` is not a multiple of `F::BYTES`, `values.rows() !=
    /// self.cols()`, `values.cols() != sym_len / F::BYTES`, or any `Some(slice)`
    /// returned by `rhs_row(r)` for `0..self.equations()` does not have length
    /// `sym_len`. All checks run before any byte of `values` is written.
    #[track_caller]
    pub fn solve_rows_into<'a>(
        &self,
        rhs_row: impl Fn(usize) -> Option<&'a [u8]>,
        sym_len: usize,
        values: &mut Matrix<F>,
        scratch: &mut HybridPlanScratch<F>,
    ) -> Result<usize, InconsistentError> {
        let sym_cols = self.check_solve_geometry("HybridPlan::solve_rows_into", sym_len, values);
        for r in 0..self.equations {
            if let Some(bytes) = rhs_row(r) {
                assert_eq!(
                    bytes.len(),
                    sym_len,
                    "HybridPlan::solve_rows_into: payload for row {r} has {} bytes, expected {sym_len}",
                    bytes.len()
                );
            }
        }
        self.solve_rows_unchecked(rhs_row, sym_len, sym_cols, values, scratch)
    }

    #[track_caller]
    fn check_solve_geometry(&self, op: &str, sym_len: usize, values: &Matrix<F>) -> usize {
        assert!(
            sym_len.is_multiple_of(F::BYTES),
            "{op}: symbol length {sym_len} is not a multiple of {}",
            F::BYTES
        );
        let sym_cols = sym_len / F::BYTES;
        assert_eq!(
            values.rows(),
            self.cols,
            "{op}: solution has {} rows, expected {}",
            values.rows(),
            self.cols
        );
        assert_eq!(
            values.cols(),
            sym_cols,
            "{op}: solution has {} columns, expected {sym_cols}",
            values.cols()
        );
        sym_cols
    }

    fn stage_compact_work<'a>(
        &self,
        rhs_row: &impl Fn(usize) -> Option<&'a [u8]>,
        sym_len: usize,
        values: &mut Matrix<F>,
    ) {
        if sym_len == 0 {
            return;
        }
        // Every compacted work row is an independent basis or pivot row
        // (`compact_orig_rows.len() <= rank <= cols`), and `values` is
        // overwritten completely during dense scatter and back-substitution.
        debug_assert!(self.compact_orig_rows.len() <= self.cols);
        if values.is_identity_map() {
            let pitch = values.pitch();
            let region = values.region_mut();
            for (slot, &orig_row) in self.compact_orig_rows.iter().enumerate() {
                let start = slot * pitch;
                let dst = &mut region[start..start + sym_len];
                if let Some(src) = rhs_row(orig_row as usize) {
                    dst.copy_from_slice(src);
                } else {
                    dst.fill(0);
                }
            }
            for op in &self.compact_ops {
                row_axpy_pitched::<F>(
                    region,
                    pitch,
                    sym_len,
                    op.dst_slot as usize,
                    op.src_slot as usize,
                    op.factor,
                );
            }
        } else {
            for (slot, &orig_row) in self.compact_orig_rows.iter().enumerate() {
                let dst = values.row_mut(slot);
                if let Some(src) = rhs_row(orig_row as usize) {
                    dst.copy_from_slice(src);
                } else {
                    dst.fill(0);
                }
            }
            for op in &self.compact_ops {
                let (dst, src) = values.two_live_rows(op.dst_slot as usize, op.src_slot as usize);
                crate::row_ops::mul_add::<F>(dst, op.factor, src);
            }
        }
    }

    fn solve_rows_unchecked<'a>(
        &self,
        rhs_row: impl Fn(usize) -> Option<&'a [u8]>,
        sym_len: usize,
        sym_cols: usize,
        values: &mut Matrix<F>,
        scratch: &mut HybridPlanScratch<F>,
    ) -> Result<usize, InconsistentError> {
        const STACK_VERIFY_CAP: usize = 1280;
        let mut stack_verify = [0u8; STACK_VERIFY_CAP];
        let verify_rhs: &mut [u8] = if sym_len <= STACK_VERIFY_CAP {
            &mut stack_verify[..sym_len]
        } else {
            scratch.verify_rhs.resize(sym_len, 0);
            &mut scratch.verify_rhs[..sym_len]
        };

        self.stage_compact_work(&rhs_row, sym_len, values);

        if self.total_deferred > 0 && sym_len > 0 {
            scratch
                .deferred_rhs
                .resize(self.total_deferred * sym_len, 0);
            let mut offset = 0usize;
            for chunk in &self.deferred_chunks {
                let rows = chunk.lanes.len();
                let end = offset + rows;
                chunk.replay(
                    sym_len,
                    &mut scratch.deferred_rhs[offset * sym_len..end * sym_len],
                    &rhs_row,
                );
                offset = end;
            }
        }

        let dense_rank = self.compiled_dense.dense_rank;
        let need_new_dense = scratch
            .dense_work
            .as_ref()
            .is_none_or(|m| m.rows() != dense_rank || m.cols() != sym_cols);
        if need_new_dense {
            scratch.dense_work = Some(
                Matrix::<F>::zeros(dense_rank, sym_cols)
                    .expect("dense_work geometry bounded by validated values matrix"),
            );
        }
        let dense_work = scratch.dense_work.as_mut().expect("initialized above");
        for (i, &src) in self.p_row_sources.iter().enumerate() {
            let dst = dense_work.row_mut(i);
            match src {
                DenseRhsSource::CompactWork(slot) => {
                    dst.copy_from_slice(values.row(slot as usize));
                }
                DenseRhsSource::Deferred(slot) => {
                    let start = slot as usize * sym_len;
                    dst.copy_from_slice(&scratch.deferred_rhs[start..start + sym_len]);
                }
                DenseRhsSource::Original(orig_row) => {
                    if let Some(bytes) = rhs_row(orig_row as usize) {
                        dst.copy_from_slice(bytes);
                    } else {
                        dst.fill(0);
                    }
                }
            }
        }

        self.compiled_dense
            .solve_into_values(dense_work, verify_rhs, values);

        let offsets_fit = values.row_offsets_fit_u32();

        self.forward_back_substitute(&rhs_row, values, offsets_fit, verify_rhs);
        self.verify_equations(
            &rhs_row,
            sym_len,
            values,
            offsets_fit,
            &scratch.deferred_rhs,
            verify_rhs,
        )?;

        Ok(self.rank)
    }

    fn forward_back_substitute<'a>(
        &self,
        rhs_row: &impl Fn(usize) -> Option<&'a [u8]>,
        values: &mut Matrix<F>,
        offsets_fit: bool,
        verify_rhs: &mut [u8],
    ) {
        for t in 0..self.pivot_rows.len() {
            let orig_row = self.pivot_rows[t] as usize;
            let pivot_col = self.pivot_cols[t] as usize;
            let rhs_opt = rhs_row(orig_row);
            if self.pivot_is_binary[t] {
                let start = self.bin_offsets[t];
                let end = self.bin_offsets[t + 1];
                let off_cols = &self.bin_cols[start..end];
                back_substitute_binary_row(
                    values,
                    pivot_col,
                    rhs_opt,
                    off_cols,
                    off_cols.len(),
                    offsets_fit,
                    verify_rhs,
                );
            } else {
                let dst_row = values.row_mut(pivot_col);
                if let Some(src) = rhs_opt {
                    dst_row.copy_from_slice(src);
                } else {
                    dst_row.fill(0);
                }
                let start = self.fld_offsets[t];
                let end = self.fld_offsets[t + 1];
                for (&col, &neg_coeff) in self.fld_cols[start..end]
                    .iter()
                    .zip(&self.fld_neg_coeffs[start..end])
                {
                    let (dst, src) = values.two_live_rows(pivot_col, col as usize);
                    crate::row_ops::mul_add::<F>(dst, neg_coeff, src);
                }
            }
            let inv = self.pivot_invs[t];
            if !inv.is_one() {
                ops::mul_assign::<F>(values.row_mut(pivot_col), inv);
            }
        }
    }

    fn verify_equations<'a>(
        &self,
        rhs_row: &impl Fn(usize) -> Option<&'a [u8]>,
        sym_len: usize,
        values: &Matrix<F>,
        offsets_fit: bool,
        deferred_rhs: &[u8],
        verify_rhs: &mut [u8],
    ) -> Result<(), InconsistentError> {
        for vr in &self.verify_rows {
            if vr.is_binary {
                let cols = &self.verify_bin_cols[vr.span_start..vr.span_end];
                eval_binary_sum(verify_rhs, cols, values, offsets_fit);
            } else {
                verify_rhs.fill(0);
                let cols = &self.verify_fld_cols[vr.span_start..vr.span_end];
                let coeffs = &self.verify_fld_coeffs[vr.span_start..vr.span_end];
                for (&col, &coeff) in cols.iter().zip(coeffs) {
                    crate::row_ops::mul_add::<F>(verify_rhs, coeff, values.row(col as usize));
                }
            }
            let consistent = if vr.deferred_slot != u32::MAX {
                let slot = vr.deferred_slot as usize;
                let expected = &deferred_rhs[slot * sym_len..(slot + 1) * sym_len];
                ops::is_equal::<F>(verify_rhs, expected)
            } else if let Some(expected) = rhs_row(vr.orig_row as usize) {
                ops::is_equal::<F>(verify_rhs, expected)
            } else {
                ops::is_zero::<F>(verify_rhs)
            };
            if !consistent {
                return Err(InconsistentError {
                    row: vr.orig_row as usize,
                });
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use alloc::format;
    use alloc::vec;
    use alloc::vec::Vec;

    use fgf::binary::{AES, Polynomial};
    use fgf::prime::Mersenne31;
    use fgf::{Elem, FieldBuffer, FiniteField};

    use super::*;
    use crate::hybrid::Hybrid;

    type Gf8B = FiniteField<2, 8, Polynomial<AES>>;

    #[test]
    fn compiled_dense_factors_offset_and_fallback_paths_match() {
        fn check_field<F: FieldBuffer>(entries: &[u8]) {
            let order = 5;
            let sym_cols = 2;
            let mut mat = Matrix::<F>::zeros(order, order).unwrap();
            let mut rhs = Matrix::<F>::zeros(order, sym_cols).unwrap();
            for r in 0..order {
                for c in 0..order {
                    let mut buf = [0u8; 8];
                    buf[0] = entries[(r * order + c) % entries.len()];
                    mat.set(r, c, F::decode(&buf[..F::BYTES]));
                }
                for s in 0..sym_cols {
                    let mut buf = [0u8; 8];
                    buf[0] = (r * 3 + s + 1) as u8;
                    rhs.set(r, s, F::decode(&buf[..F::BYTES]));
                }
            }
            // Ensure full rank by setting strong diagonal if needed; compute via Ple::solve_into.
            let ple = Ple::decompose(mat.clone());
            assert_eq!(ple.rank(), order);
            let source_rows: Vec<usize> = (0..order).collect();
            let inactive: Vec<u32> = (0..order as u32).collect();
            let factors = CompiledDenseFactors::from_ple(&ple, &source_rows, &inactive);

            let mut work_offs = Matrix::<F>::zeros(order, sym_cols).unwrap();
            for (i, &orig) in factors.p_rows().iter().enumerate() {
                work_offs.row_mut(i).copy_from_slice(rhs.row(orig as usize));
            }
            let mut work_fallback = work_offs.clone();

            let mut val_offs = Matrix::<F>::zeros(order, sym_cols).unwrap();
            let mut val_fallback = Matrix::<F>::zeros(order, sym_cols).unwrap();
            let mut verify_rhs = vec![0u8; sym_cols * F::BYTES];

            factors.solve_into_values(&mut work_offs, &mut verify_rhs, &mut val_offs);
            factors.apply_factors_with_offsets(&mut work_fallback, false, &mut verify_rhs);
            for (j, &col) in factors.q_cols[..factors.dense_rank].iter().enumerate() {
                val_fallback
                    .row_mut(col as usize)
                    .copy_from_slice(work_fallback.row(j));
            }
            assert_eq!(val_offs, val_fallback);
        }

        check_field::<Gf8B>(&[
            1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0,
        ]);
        check_field::<Mersenne31>(&[
            2, 3, 5, 7, 1, 1, 4, 2, 3, 5, 3, 1, 2, 4, 7, 5, 2, 1, 3, 4, 4, 3, 2, 5, 1,
        ]);

        // Also cover rank-deficient inactive zeroing (`dense_rank < inactive.len()`).
        let mut mat = Matrix::<Gf8B>::zeros(3, 5).unwrap();
        let mut rhs = Matrix::<Gf8B>::zeros(3, 2).unwrap();
        for r in 0..3 {
            mat.set(r, r, Elem::<Gf8B>::ONE);
            mat.set(r, 3, Gf8B::decode(&[(r as u8) + 2]));
            rhs.set(r, 0, Gf8B::decode(&[(r as u8) + 1]));
            rhs.set(r, 1, Gf8B::decode(&[(r as u8) + 9]));
        }
        let ple = Ple::decompose(mat);
        assert_eq!(ple.rank(), 3);
        let factors = CompiledDenseFactors::from_ple(&ple, &[10, 11, 12], &[0, 1, 2, 3, 4]);
        let mut work = Matrix::<Gf8B>::zeros(3, 2).unwrap();
        for (i, &orig) in factors.p_rows().iter().enumerate() {
            work.row_mut(i)
                .copy_from_slice(rhs.row((orig - 10) as usize));
        }
        let mut val = Matrix::<Gf8B>::from_rows(5, 2, &[0xFFu8; 10]).unwrap();
        let mut verify = [0u8; 2];
        factors.solve_into_values(&mut work, &mut verify, &mut val);
        for &undetermined_col in &factors.q_cols[3..] {
            assert_eq!(val.row(undetermined_col as usize), &[0, 0]);
        }
    }

    #[test]
    fn deferred_rhs_chunk_replay_batches_above_64_sources() {
        let sym_len = 4;
        let num_sources = 130;
        let lanes = vec![200u32, 201, 202];
        let sources: Vec<u32> = (0..num_sources as u32).collect();
        let mut coeffs = Vec::with_capacity(num_sources * lanes.len());
        for s in 0..num_sources {
            for l in 0..lanes.len() {
                coeffs.push(Elem::<Gf8B>::from_raw(((s * 7 + l * 3 + 1) & 0xFF) as u8));
            }
        }
        let chunk = DeferredRhsChunk::<Gf8B> {
            lanes: lanes.clone(),
            sources,
            coeffs: coeffs.clone(),
            nonzero_ops: num_sources * lanes.len(),
        };

        let mut all_rhs = vec![0u8; 203 * sym_len];
        for (i, byte) in all_rhs.iter_mut().enumerate() {
            *byte = ((i * 13 + 5) & 0xFF) as u8;
        }
        // Include both Present and None sources (every 5th source is None).
        let mut slab = vec![0u8; lanes.len() * sym_len];
        chunk.replay(sym_len, &mut slab, |r| {
            if r < num_sources && r % 5 == 0 {
                None
            } else {
                Some(&all_rhs[r * sym_len..(r + 1) * sym_len])
            }
        });

        let mut expected = vec![0u8; lanes.len() * sym_len];
        for (j, &lane_r) in lanes.iter().enumerate() {
            let l = lane_r as usize;
            expected[j * sym_len..(j + 1) * sym_len]
                .copy_from_slice(&all_rhs[l * sym_len..(l + 1) * sym_len]);
        }
        for s in 0..num_sources {
            if s % 5 == 0 {
                continue;
            }
            let src_slice = &all_rhs[s * sym_len..(s + 1) * sym_len];
            for j in 0..lanes.len() {
                let c = coeffs[s * lanes.len() + j];
                ops::mul_add::<Gf8B>(&mut expected[j * sym_len..(j + 1) * sym_len], c, src_slice);
            }
        }
        assert_eq!(slab, expected);

        // Also test empty / sym_len == 0 / None lane edge cases.
        let mut empty_slab = [];
        chunk.replay(0, &mut empty_slab, |_| None);
        let mut none_slab = vec![0xAAu8; lanes.len() * sym_len];
        let no_src_chunk = DeferredRhsChunk::<Gf8B> {
            lanes,
            sources: Vec::new(),
            coeffs: Vec::new(),
            nonzero_ops: 0,
        };
        no_src_chunk.replay(sym_len, &mut none_slab, |_| None);
        assert!(none_slab.iter().all(|&b| b == 0));
    }

    #[test]
    fn binary_sum_and_back_sub_fallback_match_offsets() {
        let mut values =
            Matrix::<Gf8B>::from_rows(4, 2, &[0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0, 0]).unwrap();
        let mut values_fb = values.clone();
        let mut verify_a = [0u8; 2];
        let mut verify_b = [0u8; 2];

        back_substitute_binary_row(
            &mut values,
            3,
            Some(&[0x01, 0x02]),
            &[0, 1, 2, 3],
            3,
            true,
            &mut verify_a,
        );
        back_substitute_binary_row(
            &mut values_fb,
            3,
            Some(&[0x01, 0x02]),
            &[0, 1, 2, 3],
            3,
            false,
            &mut verify_b,
        );
        assert_eq!(values.row(3), values_fb.row(3));

        // Permuted row map path (`!values.is_identity_map()`).
        values.swap_rows(0, 2);
        values_fb.swap_rows(0, 2);
        back_substitute_binary_row(&mut values, 3, None, &[0, 2], 2, true, &mut verify_a);
        back_substitute_binary_row(&mut values_fb, 3, None, &[0, 2], 2, false, &mut verify_b);
        assert_eq!(values.row(3), values_fb.row(3));

        eval_binary_sum(&mut verify_a, &[0, 1, 2], &values, true);
        eval_binary_sum(&mut verify_b, &[0, 1, 2], &values, false);
        assert_eq!(verify_a, verify_b);

        // High-degree gather (> 64 entries) exercises chunked stack offset flushing
        // on both identity-map and row-permuted matrices.
        let big_rows = 70usize;
        let mut big = Matrix::<Gf8B>::zeros(big_rows, 2).unwrap();
        for r in 0..big_rows {
            big.row_mut(r)
                .copy_from_slice(&[((r * 7 + 1) & 0xFF) as u8, ((r * 13 + 3) & 0xFF) as u8]);
        }
        let cols_70: Vec<u32> = (0..big_rows as u32).collect();
        let mut out_id = [0u8; 2];
        let mut out_fb = [0u8; 2];
        eval_binary_sum(&mut out_id, &cols_70, &big, true);
        eval_binary_sum(&mut out_fb, &cols_70, &big, false);
        assert_eq!(out_id, out_fb);

        big.swap_rows(1, 68);
        let mut out_perm = [0u8; 2];
        let mut out_perm_fb = [0u8; 2];
        eval_binary_sum(&mut out_perm, &cols_70, &big, true);
        eval_binary_sum(&mut out_perm_fb, &cols_70, &big, false);
        assert_eq!(out_perm, out_perm_fb);
    }

    #[test]
    fn plan_wide_symbol_and_overdetermined_work_rhs_fallback() {
        // Wide symbols (> 1280 B) exercise heap `scratch.verify_rhs`, and an
        // overdetermined sparse system whose compacted work rows exceed `cols`
        // exercises `scratch.work_rhs`.
        let cols = 4usize;
        let mut h = Hybrid::<Gf8B>::with_initial_inactive(cols, 0, &[2, 3]);
        h.push_binary_row(&[0, 2], &[]);
        h.push_binary_row(&[1, 3], &[]);
        // Three non-deferred rows all modified by pivots 0 and 1 so compact_orig_rows > cols
        // is also checked alongside single-lane deferred replay.
        h.push_binary_row(&[0, 1, 2], &[]);
        h.push_binary_row(&[0, 1, 3], &[]);
        h.push_field_row(
            &[0, 1, 2, 3],
            &[
                Elem::<Gf8B>::from_raw(1),
                Elem::<Gf8B>::from_raw(1),
                Elem::<Gf8B>::from_raw(2),
                Elem::<Gf8B>::from_raw(3),
            ],
            &[],
        );
        let plan = h.compile_plan();
        let mut scratch = HybridPlanScratch::<Gf8B>::new();
        let sym_len = 1312usize;
        let x: Vec<Vec<u8>> = (0..cols)
            .map(|c| {
                (0..sym_len)
                    .map(|i| ((c * 31 + i * 7 + 5) & 0xFF) as u8)
                    .collect()
            })
            .collect();
        let mut flat_rhs = vec![0u8; plan.equations() * sym_len];
        // Compute exact consistent RHS for the 5 equations.
        let eqs: [(&[usize], &[u8]); 5] = [
            (&[0, 2], &[1, 1]),
            (&[1, 3], &[1, 1]),
            (&[0, 1, 2], &[1, 1, 1]),
            (&[0, 1, 3], &[1, 1, 1]),
            (&[0, 1, 2, 3], &[1, 1, 2, 3]),
        ];
        for (r, &(cs, ks)) in eqs.iter().enumerate() {
            let dst = &mut flat_rhs[r * sym_len..(r + 1) * sym_len];
            for (&c, &k) in cs.iter().zip(ks) {
                ops::mul_add::<Gf8B>(dst, Elem::<Gf8B>::from_raw(k), &x[c]);
            }
        }
        let mut values = Matrix::<Gf8B>::zeros(cols, sym_len).unwrap();
        let rank = plan
            .solve_into(&flat_rhs, sym_len, &mut values, &mut scratch)
            .unwrap();
        assert_eq!(rank, cols);
        for (c, expected_row) in x.iter().enumerate() {
            assert_eq!(values.row(c), expected_row.as_slice());
        }

        // Also cover row-permuted destination matrix (`!values.is_identity_map()`).
        values.swap_rows(0, 2);
        let rank_perm = plan
            .solve_into(&flat_rhs, sym_len, &mut values, &mut scratch)
            .unwrap();
        assert_eq!(rank_perm, cols);
        for (c, expected_row) in x.iter().enumerate() {
            assert_eq!(values.row(c), expected_row.as_slice());
        }

        // Single-lane DeferredRhsChunk replay (`row_cnt == 1`).
        let single_chunk = DeferredRhsChunk::<Gf8B> {
            lanes: vec![2],
            sources: vec![0, 1],
            coeffs: vec![Elem::<Gf8B>::from_raw(1), Elem::<Gf8B>::from_raw(3)],
            nonzero_ops: 2,
        };
        let mut slab = vec![0u8; 4];
        let rows_data = [
            [0x10u8, 0x20, 0x30, 0x40],
            [0x01, 0x02, 0x03, 0x04],
            [0x55, 0x66, 0x77, 0x88],
        ];
        single_chunk.replay(4, &mut slab, |r| Some(&rows_data[r]));
        let mut expected = rows_data[2];
        ops::add_assign::<Gf8B>(&mut expected, &rows_data[0]);
        ops::mul_add::<Gf8B>(&mut expected, Elem::<Gf8B>::from_raw(3), &rows_data[1]);
        assert_eq!(slab, expected);
    }

    #[test]
    fn plan_and_scratch_debug_default_and_accessors() {
        let mut hybrid = Hybrid::<Gf8B>::new(2, 1);
        hybrid.push_binary_row(&[0], &[1]);
        let plan = hybrid.compile_plan();
        assert_eq!(plan.cols(), 2);
        assert_eq!(plan.equations(), 1);
        assert_eq!(plan.rank(), 1);
        assert!(!plan.is_full_rank());
        assert_eq!(plan.determined(), &[true, false]);
        assert!(plan.is_determined(0));
        assert!(!plan.is_determined(1));

        let mut scratch = HybridPlanScratch::<Gf8B>::default();
        assert!(format!("{plan:?}").contains("HybridPlan"));
        assert!(format!("{scratch:?}").contains("HybridPlanScratch"));

        let default_factors = CompiledDenseFactors::<Gf8B>::default();
        assert_eq!(default_factors.dense_rank, 0);

        // Non-deferred dense basis row with no log modifications uses `DenseRhsSource::Original`.
        let mut h_orig = Hybrid::<Gf8B>::with_initial_inactive(3, 1, &[1, 2]);
        h_orig.push_binary_row(&[0], &[0x11]);
        h_orig.push_binary_row(&[1, 2], &[0x22]);
        h_orig.push_field_row(&[2], &[Gf8B::decode(&[0x03])], &[0x03]);
        let p_orig = h_orig.compile_plan();
        let mut vals_some = Matrix::<Gf8B>::zeros(3, 1).unwrap();
        p_orig
            .solve_into(&[0x11, 0x22, 0x03], 1, &mut vals_some, &mut scratch)
            .unwrap();
        assert_eq!(vals_some.row(0), &[0x11]);
        assert_eq!(vals_some.row(2), &[0x01]);
        assert_eq!(vals_some.row(1), &[0x23]);

        let orig_rhs = [0x11u8, 0x12, 0x03];
        let mut vals_none = Matrix::<Gf8B>::zeros(3, 1).unwrap();
        p_orig
            .solve_rows_into(
                |r| (r != 2).then_some(&orig_rhs[r..=r]),
                1,
                &mut vals_none,
                &mut scratch,
            )
            .unwrap();
        assert_eq!(vals_none.row(2), &[0x00]);
        assert_eq!(vals_none.row(1), &[0x12]);
    }
}
