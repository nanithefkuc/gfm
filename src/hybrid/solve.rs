//! `Hybrid<F>` — the sparse→dense inactivation solver.
//!
//! Four stages, matching RFC 6330 §5.4.2 in structure:
//!
//! 1. **Sparse phase.** Repeatedly pivot on the lightest active row: weight one
//!    peels, weight two picks inside the largest connected component, heavier
//!    rows inactivate their surplus columns. Coefficient elimination runs
//!    eagerly (it is cheap and sparse); the payload operations are recorded.
//! 2. **Deferred application.** Payload row operations are replayed only onto
//!    the rows the answer reads — the non-deferred independent dense-block
//!    rows and their log ancestors — so redundant received rows are never paid
//!    for.
//! 3. **Dense phase.** The inactivated columns form a small `g`-wide block,
//!    solved through sparse `L`/`U` factors compiled from a single [`Ple`].
//! 4. **Back-substitution.** The inactive solution flows back through the
//!    original pivot rows, in forward pivot order.
//!
//! Correctness does not rest on the schedule: every stage is exact Gaussian
//! elimination. `Hybrid` agrees with a dense `Ple` on rank, consistency,
//! determinedness, and determined values; undetermined columns hold a
//! schedule-dependent particular solution. The schedule sets how large the
//! dense block grows.

use alloc::vec;
use alloc::vec::Vec;

use fgf::{Elem, FieldBuffer, FieldElem, ops};

use super::{HybridPlan, SparseEquation, SparseEquationSource};
use crate::InconsistentError;
use crate::dense::{Matrix, Ple, ViewMut};
use crate::hybrid::colindex::ColumnIndex;
use crate::hybrid::deferred::DeferredLog;
use crate::hybrid::plan::{
    CompiledDenseFactors, DeferredRhsChunk, PlanInputs, back_substitute_binary_row,
    eval_binary_sum, row_axpy, row_axpy_pitched,
};
use crate::hybrid::schedule::Components;
use crate::hybrid::sparse::{InputStore, MergeScratch, NOT_FROZEN, Row};

/// Inactive-ordinal sentinel for a column that is not in the dense block.
const RELEASE_NOT_INACTIVE: u32 = u32::MAX;

/// Largest representable unknown count: columns are addressed as `u32`.
const MAX_COLS: usize = u32::MAX as usize;

/// Largest representable equation count: pushed row indices are `u32`.
const MAX_EQUATIONS: usize = u32::MAX as usize;

#[derive(Clone, Copy)]
enum PushError {
    EquationLimit,
    SupportOrder,
    SupportColumn(u32),
    CoefficientCount { support: usize, coeffs: usize },
    PayloadLength(usize),
}

/// Bitmask abstraction over `u8` (1-lane), `u16` (16-lane), and `u64` (64-lane)
/// deferred release.
trait LaneMask: Copy + Eq {
    const ZERO: Self;
    fn bit(lane: usize) -> Self;
    fn is_zero(self) -> bool;
    fn bit_or(self, other: Self) -> Self;
    fn bit_and(self, other: Self) -> Self;
    fn trailing_zeros(self) -> u32;
    fn clear_lowest(self) -> Self;
}

impl LaneMask for u8 {
    const ZERO: Self = 0;

    #[inline]
    fn bit(lane: usize) -> Self {
        1u8 << lane
    }

    #[inline]
    fn is_zero(self) -> bool {
        self == 0
    }

    #[inline]
    fn bit_or(self, other: Self) -> Self {
        self | other
    }

    #[inline]
    fn bit_and(self, other: Self) -> Self {
        self & other
    }

    #[inline]
    fn trailing_zeros(self) -> u32 {
        Self::trailing_zeros(self)
    }

    #[inline]
    fn clear_lowest(self) -> Self {
        self & self.wrapping_sub(1)
    }
}

impl LaneMask for u16 {
    const ZERO: Self = 0;

    #[inline]
    fn bit(lane: usize) -> Self {
        1u16 << lane
    }

    #[inline]
    fn is_zero(self) -> bool {
        self == 0
    }

    #[inline]
    fn bit_or(self, other: Self) -> Self {
        self | other
    }

    #[inline]
    fn bit_and(self, other: Self) -> Self {
        self & other
    }

    #[inline]
    fn trailing_zeros(self) -> u32 {
        Self::trailing_zeros(self)
    }

    #[inline]
    fn clear_lowest(self) -> Self {
        self & self.wrapping_sub(1)
    }
}

impl LaneMask for u64 {
    const ZERO: Self = 0;

    #[inline]
    fn bit(lane: usize) -> Self {
        1u64 << lane
    }

    #[inline]
    fn is_zero(self) -> bool {
        self == 0
    }

    #[inline]
    fn bit_or(self, other: Self) -> Self {
        self | other
    }

    #[inline]
    fn bit_and(self, other: Self) -> Self {
        self & other
    }

    #[inline]
    fn trailing_zeros(self) -> u32 {
        Self::trailing_zeros(self)
    }

    #[inline]
    fn clear_lowest(self) -> Self {
        self & self.wrapping_sub(1)
    }
}

struct ReleaseScratch<F: FieldBuffer, const LANES: usize, M: LaneMask> {
    lanes: Vec<[Elem<F>; LANES]>,
    mask: Vec<M>,
}

impl<F: FieldBuffer, const LANES: usize, M: LaneMask> ReleaseScratch<F, LANES, M> {
    const fn new() -> Self {
        Self {
            lanes: Vec::new(),
            mask: Vec::new(),
        }
    }
}

impl<F: FieldBuffer, const LANES: usize, M: LaneMask> Default for ReleaseScratch<F, LANES, M> {
    fn default() -> Self {
        Self::new()
    }
}

/// Status of a column during the sparse phase.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Col {
    Active,
    Pivoted,
    Inactive,
}

/// Counters exposed for the acceptance tests.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SolveStats {
    /// Columns moved into the dense block (`g`).
    pub inactivations: usize,
    /// Columns the constructor placed in the inactive set before
    /// scheduling; a subset of `inactivations`.
    pub initial_inactivations: usize,
    /// Payload row updates during sparse elimination and deferred replay.
    pub row_ops: usize,
    /// Rows that widened from binary to field-valued.
    pub widenings: usize,
    /// Rows released from deferral into the dense phase.
    pub deferred_rows: usize,
    /// System rank.
    pub rank: usize,
}

/// What the coefficient analysis leaves for the payload pass: everything a
/// re-solve over the same equations does not have to recompute.
struct Analysis {
    /// Whether the cached analysis describes equations `0..analyzed_rows`.
    valid: bool,
    /// Number of leading equations covered by the cached sparse+dense analysis.
    analyzed_rows: usize,
    /// Counters the analysis produced.
    stats: SolveStats,
    /// Rank of the residual dense block.
    dense_rank: usize,
}

impl Analysis {
    const fn new() -> Self {
        Self {
            valid: false,
            analyzed_rows: 0,
            stats: SolveStats {
                inactivations: 0,
                initial_inactivations: 0,
                row_ops: 0,
                widenings: 0,
                deferred_rows: 0,
                rank: 0,
            },
            dense_rank: 0,
        }
    }
}

/// The recovered unknowns.
pub struct Solution<F: FieldBuffer> {
    values: Matrix<F>,
    determined: Vec<bool>,
    rank: usize,
}

impl<F: FieldBuffer> Solution<F> {
    /// The system rank.
    #[must_use]
    pub fn rank(&self) -> usize {
        self.rank
    }

    /// Whether every unknown was determined.
    #[must_use]
    pub fn is_full_rank(&self) -> bool {
        self.rank == self.values.rows()
    }

    /// The recovered symbol for column `col`, borrowed from the solution
    /// store. For an undetermined (free) column this is that column's entry
    /// of a schedule-dependent particular solution, not necessarily zero.
    ///
    /// # Panics
    ///
    /// Panics if `col` is out of bounds.
    #[must_use]
    #[track_caller]
    pub fn value(&self, col: usize) -> &[u8] {
        assert!(
            col < self.values.rows(),
            "Solution::value: column {col} out of bounds for {} columns",
            self.values.rows()
        );
        self.values.row(col)
    }

    /// Whether `col` was determined.
    ///
    /// # Panics
    ///
    /// Panics if `col` is out of bounds.
    #[must_use]
    #[track_caller]
    pub fn is_determined(&self, col: usize) -> bool {
        assert!(
            col < self.determined.len(),
            "Solution::is_determined: column {col} out of bounds for {} columns",
            self.determined.len()
        );
        self.determined[col]
    }

    /// Overwrites `dst` with the field sum of recovered symbols for the
    /// columns indexed by `rows`: `dst = sum_{c in rows} self.value(c)`.
    ///
    /// `dst` must hold `sym_len` bytes (`self.value(0).len()` when `cols > 0`).
    /// When `rows` is empty, `dst` is filled with zero bytes. Repeated indices
    /// in `rows` are valid and contribute once per occurrence.
    ///
    /// # Panics
    ///
    /// Panics if `dst.len()` does not match the solution's symbol byte width
    /// or if any column index in `rows` is out of bounds (`>= cols`). All
    /// checks run before any byte of `dst` is written.
    #[track_caller]
    pub fn gather_rows_into(&self, rows: &[u32], dst: &mut [u8]) {
        self.check_gather_args("Solution::gather_rows_into", rows, dst);
        self.values.gather_rows_into(rows, dst);
    }

    /// Accumulates the field sum of recovered symbols for the columns indexed
    /// by `rows` into `dst`: `dst += sum_{c in rows} self.value(c)`.
    ///
    /// `dst` must hold `sym_len` bytes (`self.value(0).len()` when `cols > 0`).
    /// When `rows` is empty, `dst` is left unchanged. Repeated indices in
    /// `rows` are valid and contribute once per occurrence.
    ///
    /// # Panics
    ///
    /// Panics if `dst.len()` does not match the solution's symbol byte width
    /// or if any column index in `rows` is out of bounds (`>= cols`). All
    /// checks run before any byte of `dst` is written.
    #[track_caller]
    pub fn gather_rows_add(&self, rows: &[u32], dst: &mut [u8]) {
        self.check_gather_args("Solution::gather_rows_add", rows, dst);
        self.values.gather_rows_add(rows, dst);
    }

    #[track_caller]
    fn check_gather_args(&self, op: &str, rows: &[u32], dst: &[u8]) {
        let expected = self.values.live_bytes();
        assert_eq!(
            dst.len(),
            expected,
            "{op}: destination has {} bytes, expected {expected}",
            dst.len()
        );
        let cols = self.values.rows();
        for &col in rows {
            assert!(
                (col as usize) < cols,
                "{op}: column {col} out of bounds for {cols} columns"
            );
        }
    }
}

impl<F: FieldBuffer> core::fmt::Debug for Solution<F> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Solution")
            .field("cols", &self.values.rows())
            .field("rank", &self.rank)
            .finish_non_exhaustive()
    }
}

/// Populates a zeroed dense view from `work_rows` indexed by `rows_list` in a
/// single sparse pass over frozen bits and explicit entries.
fn fill_dense_view<F: FieldBuffer>(
    rows_list: &[usize],
    work_rows: &[Row<F>],
    frozen_slot: &[u32],
    inactive_ord: &[u32],
    view: &mut ViewMut<'_, F>,
) {
    for (i, &row) in rows_list.iter().enumerate() {
        let work = &work_rows[row];
        if work.binary {
            debug_assert!(work.cols.is_empty());
            work.for_each_frozen_ordinal(|ordinal| {
                let j = frozen_slot[ordinal] as usize;
                view.set(i, j, Elem::<F>::ONE);
            });
        } else {
            for (&column, &coefficient) in work.cols.iter().zip(&work.coeffs) {
                let j = inactive_ord[column as usize];
                debug_assert_ne!(j, RELEASE_NOT_INACTIVE);
                view.set(i, j as usize, coefficient);
            }
        }
    }
}

/// A hybrid sparse→dense linear system over `cols` unknowns with a per-row
/// payload of `sym_len` bytes.
///
/// Unknowns are limited to [`u32::MAX`] and pushed equations to [`u32::MAX`];
/// both are addressed as `u32` internally. The dense block a solve assembles
/// is bounded by the same matrix capacity as [`crate::dense::Matrix`].
pub struct Hybrid<F: FieldBuffer> {
    cols: usize,
    sym_len: usize,
    sym_cols: usize,
    input: InputStore<F>,
    rhs: Vec<u8>,
    work_rows: Vec<Row<F>>,
    work_rhs: Vec<u8>,
    col: Vec<Col>,
    inactivated_cols: Vec<u32>,
    deferred: Vec<bool>,
    deferred_slot: Vec<u32>,
    release_1: ReleaseScratch<F, 1, u8>,
    release_16: ReleaseScratch<F, 16, u16>,
    release_64: ReleaseScratch<F, 64, u64>,
    deferred_rhs_chunks: Vec<DeferredRhsChunk<F>>,
    deferred_chunk_count: usize,
    deferred_rhs: Vec<u8>,
    /// Column → position in the sorted inactive list.
    inactive_ord: Vec<u32>,
    weight_bucket: Vec<Vec<u32>>,
    bucket_pos: Vec<u32>,
    col_rows: ColumnIndex,
    /// The out-of-place buffers a packed row's merge borrows.
    merge: MergeScratch<F>,
    /// Whether a pushed row has invalidated the column index's span layout.
    index_layout_dirty: bool,
    /// What the coefficient analysis left for the payload pass.
    analysis: Analysis,
    row_gen: Vec<u32>,
    generation: u32,
    inactivated_touch: Vec<usize>,
    release_order: Vec<usize>,
    alive: Vec<bool>,
    /// Pivot row, pivot column, and the inverse of that row's pivot
    /// coefficient — read back by release substitution, back-substitution,
    /// and the kernel lift, none of which can search for it more cheaply
    /// than the pivot loop already knew it.
    pivots: Vec<(usize, u32, Elem<F>)>,
    inactive: Vec<u32>,
    initial_inactive: Vec<u32>,
    active_weight: Vec<usize>,
    active_of_pivot: Vec<u32>,
    residual: Vec<usize>,
    basis_rows: Vec<usize>,
    dense_p_rows: Vec<u32>,
    in_independent_set: Vec<bool>,
    needed: Vec<bool>,
    determined: Vec<bool>,
    schedule: Components,
    pivot_cols: Vec<u32>,
    pivot_coeffs: Vec<Elem<F>>,
    /// Snapshot of the packed pivot row's frozen words, applied to each
    /// eliminated row as one whole-word XOR.
    pivot_frozen: Vec<u64>,
    /// Lazily gathered full support (active plus frozen) of a packed pivot
    /// row, built only when a cold (widening or non-unit-factor) merge
    /// needs a flat sorted source.
    pivot_all_cols: Vec<u32>,
    pivot_gathered: bool,
    /// Column → frozen ordinal ([`NOT_FROZEN`] while active).
    frozen_ord: Vec<u32>,
    /// Frozen ordinal → column; indexes bit positions in row word vectors.
    frozen_cols: Vec<u32>,
    /// Frozen ordinal → inactive ordinal, built once the inactive set is
    /// final. Every frozen column is inactive, so dense view assembly reaches
    /// its column ordinal in one load instead of two.
    frozen_slot: Vec<u32>,
    verify_rhs: Vec<u8>,
    log: DeferredLog<F>,
    rank_ple: Option<Ple<F>>,
    compiled_dense: CompiledDenseFactors<F>,
    dense_work: Option<Matrix<F>>,
    dense_kernel: Option<Matrix<F>>,
    dependencies: Option<Matrix<F>>,
}

impl<F: FieldBuffer> Hybrid<F> {
    /// A system over `cols` unknowns whose payloads are `sym_len` bytes each.
    ///
    /// `cols` is limited to [`u32::MAX`] and the pushed equation count to
    /// [`u32::MAX`]; both are addressed as `u32` internally.
    ///
    /// # Panics
    ///
    /// Panics if `sym_len` is not a multiple of `F::BYTES`, `cols` exceeds
    /// [`u32::MAX`], or the `cols × (sym_len / F::BYTES)` output geometry
    /// cannot be represented.
    #[must_use]
    #[track_caller]
    pub fn new(cols: usize, sym_len: usize) -> Self {
        Self::build("Hybrid::new", cols, sym_len, &[])
    }

    /// A system whose columns in `initial_inactive` — sorted, distinct, in
    /// range — enter the inactive set before sparse-phase scheduling and
    /// stay there across every solve of this solver.
    ///
    /// Scheduling never pivots an inactive column in the sparse phase; the
    /// column goes straight to the dense block. This is the input
    /// permanently-inactive constructions need — RFC 6330 §5.4.2.2 starts
    /// its decoder with the last P columns already in U.
    ///
    /// `cols` is limited to [`u32::MAX`] and the pushed equation count to
    /// [`u32::MAX`]; both are addressed as `u32` internally. The dense block
    /// a solve may assemble is limited by the same matrix capacity as
    /// [`crate::dense::Matrix`].
    ///
    /// # Panics
    ///
    /// Panics under the same conditions as [`Self::new`], or if
    /// `initial_inactive` is not sorted and distinct or contains a column
    /// outside `0..cols`.
    #[must_use]
    #[track_caller]
    pub fn with_initial_inactive(cols: usize, sym_len: usize, initial_inactive: &[u32]) -> Self {
        Self::build(
            "Hybrid::with_initial_inactive",
            cols,
            sym_len,
            initial_inactive,
        )
    }

    #[track_caller]
    fn build(op: &'static str, cols: usize, sym_len: usize, initial_inactive: &[u32]) -> Self {
        assert!(
            cols <= MAX_COLS,
            "{op}: column count {cols} exceeds maximum {MAX_COLS}"
        );
        assert!(
            sym_len.is_multiple_of(F::BYTES),
            "{op}: symbol length {sym_len} is not a multiple of {}",
            F::BYTES
        );
        let sym_cols = sym_len / F::BYTES;
        assert!(
            Matrix::<F>::geometry(cols, sym_cols).is_ok(),
            "{op}: output matrix geometry ({cols} x {sym_cols}) exceeds capacity"
        );
        assert!(
            initial_inactive.windows(2).all(|pair| pair[0] < pair[1]),
            "{op}: initial inactive columns must be sorted and distinct"
        );
        assert!(
            initial_inactive.last().is_none_or(|&c| (c as usize) < cols),
            "{op}: initial inactive column {} out of bounds for {cols} columns",
            initial_inactive.last().copied().unwrap_or(0)
        );
        Self {
            cols,
            sym_len,
            sym_cols,
            input: InputStore::new(),
            rhs: Vec::new(),
            work_rows: Vec::new(),
            work_rhs: Vec::new(),
            col: Vec::new(),
            inactivated_cols: Vec::new(),
            deferred: Vec::new(),
            deferred_slot: Vec::new(),
            release_1: ReleaseScratch::new(),
            release_16: ReleaseScratch::new(),
            release_64: ReleaseScratch::new(),
            deferred_rhs_chunks: Vec::new(),
            deferred_chunk_count: 0,
            deferred_rhs: Vec::new(),
            inactive_ord: Vec::new(),
            weight_bucket: Vec::new(),
            bucket_pos: Vec::new(),
            col_rows: ColumnIndex::new(),
            merge: MergeScratch::new(),
            index_layout_dirty: true,
            analysis: Analysis::new(),
            row_gen: Vec::new(),
            generation: 0,
            inactivated_touch: Vec::new(),
            release_order: Vec::new(),
            alive: Vec::new(),
            pivots: Vec::new(),
            inactive: Vec::new(),
            initial_inactive: initial_inactive.to_vec(),
            active_weight: Vec::new(),
            active_of_pivot: Vec::new(),
            residual: Vec::new(),
            basis_rows: Vec::new(),
            dense_p_rows: Vec::new(),
            in_independent_set: Vec::new(),
            needed: Vec::new(),
            determined: Vec::new(),
            schedule: Components::new(),
            pivot_cols: Vec::new(),
            pivot_coeffs: Vec::new(),
            pivot_frozen: Vec::new(),
            pivot_all_cols: Vec::new(),
            pivot_gathered: false,
            frozen_ord: Vec::new(),
            frozen_cols: Vec::new(),
            frozen_slot: Vec::new(),
            verify_rhs: Vec::new(),
            log: DeferredLog::new(),
            rank_ple: None,
            compiled_dense: CompiledDenseFactors::new(),
            dense_work: None,
            dense_kernel: None,
            dependencies: None,
        }
    }

    /// Reserves capacity for at least `additional_equations` more pushed
    /// equations, payloads, and deferral metadata.
    ///
    /// Pre-sizing storage avoids incremental reallocations while pushing a
    /// known batch of equations; it does not alter existing equations or
    /// invalidate a cached coefficient analysis.
    #[track_caller]
    pub fn reserve(&mut self, additional_equations: usize) {
        self.input.reserve(additional_equations);
        self.rhs
            .reserve(additional_equations.saturating_mul(self.sym_len));
        self.deferred.reserve(additional_equations);
    }

    /// Adds a binary (all-ones) equation on the sorted, distinct `support`,
    /// with `rhs` its `sym_len`-byte payload.
    ///
    /// In characteristic two the row keeps the packed unit-coefficient form;
    /// elsewhere it widens immediately, because packed rows cancel entries
    /// pairwise and `1 + 1` does not vanish outside characteristic two.
    ///
    /// At most [`u32::MAX`] equations can be pushed. Payloads accept every
    /// lane the field decoder accepts; see the module documentation for the
    /// noncanonical-lane contract.
    ///
    /// # Panics
    ///
    /// Panics if the solver already holds [`u32::MAX`] equations, `support`
    /// is not sorted, distinct, and in range, or `rhs` is the wrong size.
    #[track_caller]
    pub fn push_binary_row(&mut self, support: &[u32], rhs: &[u8]) {
        self.push_equation(
            "Hybrid::push_binary_row",
            SparseEquation::Binary { support, rhs },
            false,
        );
    }

    /// Adds a field-valued equation with `coeffs` parallel to `support`.
    ///
    /// Zero coefficients are dropped from the support on entry, so they never
    /// take part in scheduling; an equation left with no coefficient is
    /// `0 = rhs` and is checked for consistency like any dependent row.
    ///
    /// At most [`u32::MAX`] equations can be pushed. Payloads accept every
    /// lane the field decoder accepts; see the module documentation for the
    /// noncanonical-lane contract.
    ///
    /// # Panics
    ///
    /// Panics under the same conditions as [`Self::push_binary_row`], or if
    /// `coeffs` and `support` differ in length.
    #[track_caller]
    pub fn push_field_row(&mut self, support: &[u32], coeffs: &[Elem<F>], rhs: &[u8]) {
        self.push_equation(
            "Hybrid::push_field_row",
            SparseEquation::Field {
                support,
                coeffs,
                rhs,
            },
            false,
        );
    }

    /// Adds a field-valued equation that is **deferred**: excluded from
    /// sparse-phase scheduling and elimination, and released into the
    /// dense phase with its pivoted-column entries substituted out in one
    /// reverse pivot pass. Dense rows (HDPC-style bands) pay `O(entries +
    /// fill)` once instead of one full-length merge per pivot they touch.
    ///
    /// Deferral changes the schedule, never the verdicts: rank,
    /// determinedness, determined values, and inconsistency are identical to
    /// pushing the same row through [`Self::push_field_row`]. Zero
    /// coefficients are dropped as there.
    ///
    /// At most [`u32::MAX`] equations can be pushed. Payloads accept every
    /// lane the field decoder accepts; see the module documentation for the
    /// noncanonical-lane contract.
    ///
    /// # Panics
    ///
    /// Panics under the same conditions as [`Self::push_field_row`].
    #[track_caller]
    pub fn push_deferred_field_row(&mut self, support: &[u32], coeffs: &[Elem<F>], rhs: &[u8]) {
        self.push_equation(
            "Hybrid::push_deferred_field_row",
            SparseEquation::Field {
                support,
                coeffs,
                rhs,
            },
            true,
        );
    }

    #[track_caller]
    fn push_equation(&mut self, op: &str, equation: SparseEquation<'_, F>, deferred: bool) {
        if let Err(error) = self.try_push(equation, deferred) {
            self.panic_push(op, error);
        }
    }

    fn try_push(
        &mut self,
        equation: SparseEquation<'_, F>,
        deferred: bool,
    ) -> Result<(), PushError> {
        if self.input.len() >= MAX_EQUATIONS {
            return Err(PushError::EquationLimit);
        }
        let (support, coeffs, rhs) = match equation {
            SparseEquation::Binary { support, rhs } => (support, None, rhs),
            SparseEquation::Field {
                support,
                coeffs,
                rhs,
            } => (support, Some(coeffs), rhs),
        };
        if !support.windows(2).all(|w| w[0] < w[1]) {
            return Err(PushError::SupportOrder);
        }
        if let Some(&column) = support.last()
            && column as usize >= self.cols
        {
            return Err(PushError::SupportColumn(column));
        }
        if let Some(coeffs) = coeffs
            && support.len() != coeffs.len()
        {
            return Err(PushError::CoefficientCount {
                support: support.len(),
                coeffs: coeffs.len(),
            });
        }
        if rhs.len() != self.sym_len {
            return Err(PushError::PayloadLength(rhs.len()));
        }
        if let Some(coeffs) = coeffs {
            self.input.push_field(support, coeffs);
        } else if <F::Characteristic as fgf::prime::PrimeIdentity>::CHARACTERISTIC == 2 {
            self.input.push_binary(support);
        } else {
            self.input.push_ones(support);
        }
        self.rhs.extend_from_slice(rhs);
        self.deferred.push(deferred);
        self.index_layout_dirty = true;
        Ok(())
    }

    #[cold]
    #[track_caller]
    fn panic_push(&self, op: &str, error: PushError) -> ! {
        match error {
            PushError::EquationLimit => panic!("{op}: equation count would exceed {MAX_EQUATIONS}"),
            PushError::SupportOrder => panic!("{op}: support must be sorted and distinct"),
            PushError::SupportColumn(column) => {
                panic!(
                    "{op}: support column {column} out of bounds for {} columns",
                    self.cols
                )
            }
            PushError::CoefficientCount { support, coeffs } => {
                panic!("{op}: support has {support} entries, coefficients have {coeffs}")
            }
            PushError::PayloadLength(got) => {
                panic!("{op}: payload has {got} bytes, expected {}", self.sym_len)
            }
        }
    }

    /// Replaces the payload of an already-pushed equation, leaving its
    /// coefficients alone.
    ///
    /// The schedule, the reduced coefficients, and the dense factorization
    /// depend only on the coefficients, so a solve after nothing but
    /// `replace_rhs` calls replays that analysis instead of recomputing it:
    /// the same system with new payloads costs the payload pass alone.
    /// Pushing a row invalidates the analysis and the next solve rebuilds
    /// it.
    ///
    /// Payloads accept every lane the field decoder accepts; see the module
    /// documentation for the noncanonical-lane contract.
    ///
    /// # Panics
    ///
    /// Panics if `row` is out of range or `rhs` is not `sym_len` bytes.
    #[track_caller]
    pub fn replace_rhs(&mut self, row: usize, rhs: &[u8]) {
        assert!(
            row < self.input.len(),
            "Hybrid::replace_rhs: row {row} out of bounds for {} equations",
            self.input.len()
        );
        assert_eq!(
            rhs.len(),
            self.sym_len,
            "Hybrid::replace_rhs: payload has {} bytes, expected {}",
            rhs.len(),
            self.sym_len
        );
        self.rhs[row * self.sym_len..(row + 1) * self.sym_len].copy_from_slice(rhs);
    }

    /// Appends every equation exposed by `equations`, preserving source order.
    ///
    /// This is the dependency-direction seam for graph crates and codecs:
    /// they implement [`SparseEquationSource`] for their local equation
    /// store, then feed it into `gfm` without `gfm` depending on the
    /// producer.
    ///
    /// # Panics
    ///
    /// Panics under the same conditions as [`Self::push_binary_row`] and
    /// [`Self::push_field_row`], without appending any equations in that case.
    #[track_caller]
    pub fn extend_equations<R: SparseEquationSource<F> + ?Sized>(&mut self, equations: &R) {
        let cp = self.input.checkpoint();
        let bytes = self.rhs.len();
        let rows = cp.0;
        let (dirty, valid) = (self.index_layout_dirty, self.analysis.valid);
        let mut result = Ok(());
        equations.for_each_equation(&mut |equation| {
            if result.is_ok() {
                result = self.try_push(equation, false);
            }
        });
        if let Err(error) = result {
            // Report at the caller, outside the source's callback.
            self.input.truncate(cp);
            self.rhs.truncate(bytes);
            self.deferred.truncate(rows);
            self.index_layout_dirty = dirty;
            self.analysis.valid = valid;
            self.panic_push("Hybrid::extend_equations", error);
        }
    }

    /// Compiles the current equations' coefficient structure into an
    /// immutable, `Send + Sync` [`HybridPlan`] independent of symbol length.
    ///
    /// Analyzes the pushed equations if no valid deferred analysis is cached,
    /// leaving the cached analysis active for subsequent [`Self::resolve_into`]
    /// or [`Self::compile_plan`] calls. Pushing further equations does not
    /// affect an already-compiled plan.
    ///
    /// # Panics
    ///
    /// Panics if a dense coefficient or dependency work matrix exceeds matrix
    /// capacity.
    #[must_use]
    #[track_caller]
    pub fn compile_plan(&mut self) -> HybridPlan<F> {
        let m = self.input.len();
        if !self.analysis.valid || self.analysis.analyzed_rows != m {
            self.analysis.valid = false;
            self.analyze("Hybrid::compile_plan", true);
            self.analysis.valid = true;
            self.analysis.analyzed_rows = m;
        }
        let compiled_dense = self.compiled_dense.clone();
        HybridPlan::from_analysis(PlanInputs {
            cols: self.cols,
            rank: self.analysis.stats.rank,
            determined: &self.determined,
            input: &self.input,
            deferred_slot: &self.deferred_slot,
            release_order: &self.release_order,
            deferred_rhs_chunks: &self.deferred_rhs_chunks[..self.deferred_chunk_count],
            log: &self.log,
            pivots: &self.pivots,
            basis_rows: &self.basis_rows,
            in_independent_set: &self.in_independent_set,
            work_rows: &self.work_rows,
            compiled_dense,
        })
    }

    /// Solves the system, matching a full dense [`Ple`] on rank,
    /// determinedness, determined values, and inconsistency verdict.
    /// Undetermined columns hold a schedule-dependent particular solution.
    ///
    /// # Errors
    ///
    /// [`InconsistentError`] if the system has no solution.
    ///
    /// # Panics
    ///
    /// Panics if a dense work matrix exceeds matrix capacity.
    #[track_caller]
    pub fn solve(&mut self) -> Result<Solution<F>, InconsistentError> {
        let mut values = Matrix::<F>::zeros(self.cols, self.sym_cols)
            .expect("Hybrid::solve: output matrix geometry is validated");
        let mut determined = vec![false; self.cols];
        let stats = self.run_into("Hybrid::solve", true, false, &mut values, &mut determined)?;
        Ok(Solution {
            values,
            determined,
            rank: stats.rank,
        })
    }

    /// Solves into caller-owned storage. Reusing `values`, `determined`, and
    /// this solver after one warm-up solve performs no allocations.
    ///
    /// Returns the system rank. On success `values` holds a particular
    /// solution whose undetermined columns are schedule-dependent, and
    /// `determined` marks the columns every solution shares.
    ///
    /// # Errors
    ///
    /// [`InconsistentError`] if the system has no solution. `row` indexes a
    /// pushed equation that contradicts the basis; which inconsistent
    /// equation is reported is unspecified. `values` and `determined` may
    /// have been overwritten and hold no valid solution.
    ///
    /// # Panics
    ///
    /// Panics if `values` is not `cols × (sym_len / F::BYTES)`,
    /// `determined.len() != cols`, or a dense work matrix exceeds matrix
    /// capacity. In those cases, neither output is written.
    #[track_caller]
    pub fn solve_into(
        &mut self,
        values: &mut Matrix<F>,
        determined: &mut [bool],
    ) -> Result<usize, InconsistentError> {
        Ok(self
            .run_into("Hybrid::solve_into", true, false, values, determined)?
            .rank)
    }

    /// Solves reusing the analysis of the previous solve: the schedule, the
    /// reduced coefficients, the pivot order, and the dense factorization
    /// are all functions of the pushed *coefficients*, so a system whose
    /// payloads changed through [`Self::replace_rhs`] only needs the
    /// payload pass.
    ///
    /// When a small batch of additional equations has been pushed onto an
    /// already-analyzed system (such as streaming extra repair symbols after a
    /// rank-deficient solve), this reduces only the new rows against the
    /// existing sparse pivots and re-factors the small dense residual block
    /// instead of rebuilding the sparse schedule from scratch. When no usable
    /// analysis is cached — or when the residual block would grow too large —
    /// it falls back to a full solve and caches the analysis for the next call.
    ///
    /// The answer matches [`Self::solve_into`] on rank, determinedness,
    /// determined values, and consistency.
    ///
    /// # Errors
    ///
    /// [`InconsistentError`] if the system has no solution. `row` indexes a
    /// pushed equation that contradicts the basis; which inconsistent
    /// equation is reported is unspecified.
    ///
    /// # Panics
    ///
    /// Panics under the same conditions as [`Self::solve_into`].
    #[track_caller]
    pub fn resolve_into(
        &mut self,
        values: &mut Matrix<F>,
        determined: &mut [bool],
    ) -> Result<usize, InconsistentError> {
        Ok(self
            .run_into("Hybrid::resolve_into", true, true, values, determined)?
            .rank)
    }

    /// Solves and reports the schedule/op counters. `defer` selects the
    /// deferred payload path.
    ///
    /// # Errors
    ///
    /// [`InconsistentError`] if the system has no solution.
    ///
    /// # Panics
    ///
    /// Panics under the same conditions as [`Self::solve`].
    #[allow(dead_code)] // Reached through the `internals` facade.
    #[track_caller]
    pub(crate) fn solve_reported(
        &mut self,
        defer: bool,
    ) -> Result<(Solution<F>, SolveStats), InconsistentError> {
        let mut values = Matrix::<F>::zeros(self.cols, self.sym_cols)
            .expect("Hybrid::solve_reported: output matrix geometry is validated");
        let mut determined = vec![false; self.cols];
        let stats = self.run_into(
            "Hybrid::solve_reported",
            defer,
            false,
            &mut values,
            &mut determined,
        )?;
        Ok((
            Solution {
                values,
                determined,
                rank: stats.rank,
            },
            stats,
        ))
    }

    /// Allocation-free form of [`Self::solve_reported`].
    ///
    /// # Errors
    ///
    /// [`InconsistentError`] if the system has no solution.
    ///
    /// # Panics
    ///
    /// Panics under the same conditions as [`Self::solve_into`].
    #[allow(dead_code)] // Reached through the `internals` facade.
    #[track_caller]
    pub(crate) fn solve_into_reported(
        &mut self,
        defer: bool,
        values: &mut Matrix<F>,
        determined: &mut [bool],
    ) -> Result<SolveStats, InconsistentError> {
        self.run_into(
            "Hybrid::solve_into_reported",
            defer,
            false,
            values,
            determined,
        )
    }

    fn prepare_work(&mut self, defer: bool) {
        let (n, m) = (self.cols, self.input.len());
        while self.work_rows.len() < m {
            self.work_rows.push(Row::empty());
        }
        for (r, work) in self.work_rows.iter_mut().enumerate().take(m) {
            work.reset_from_input(self.input.row(r));
        }
        self.work_rows.truncate(m);
        if !defer {
            self.work_rhs.clear();
            self.work_rhs.extend_from_slice(&self.rhs);
        }

        self.col.clear();
        self.col.resize(n, Col::Active);
        self.alive.clear();
        self.alive.resize(m, true);
        self.deferred.resize(m, false);
        self.deferred_slot.clear();
        self.deferred_slot.resize(m, u32::MAX);
        for (r, &is_deferred) in self.deferred.iter().enumerate() {
            if is_deferred {
                self.alive[r] = false;
            }
        }
        self.inactive_ord.clear();
        self.inactive_ord.resize(n, RELEASE_NOT_INACTIVE);
        self.active_weight.clear();
        self.active_weight.resize(m, 0);
        self.in_independent_set.clear();
        self.in_independent_set.resize(m, false);
        self.needed.clear();
        self.needed.resize(m, false);
        self.pivots.clear();
        self.inactive.clear();
        for &column in &self.initial_inactive {
            self.col[column as usize] = Col::Inactive;
            self.inactive.push(column);
        }
        // Frozen-ordinal space: the initially inactive columns take the
        // first ordinals, then packed work rows split their input support.
        self.assign_initial_frozen();

        // Active weights are maintained incrementally from here on: the
        // scheduling loop never recounts them. Rows change weight only
        // when a merge rewrites them or when a column they contain is
        // inactivated. Every live row also sits in the queue for its current
        // weight, so minimum-weight selection is a queue scan.
        self.schedule.reset(n);
        self.bucket_pos.clear();
        self.bucket_pos.resize(m, 0);
        self.seed_weight_queues();
        self.inactivated_cols.clear();
        self.rebuild_column_index();
        self.row_gen.clear();
        self.row_gen.resize(m, 0);
        self.generation = 0;
        self.active_of_pivot.clear();
        self.residual.clear();
        self.basis_rows.clear();
        self.log.clear();
        self.deferred_chunk_count = 0;
        self.release_order.clear();

        if self.pivot_cols.capacity() < n {
            self.pivot_cols
                .reserve(n.saturating_sub(self.pivot_cols.len()));
        }
        if self.pivot_coeffs.capacity() < n {
            self.pivot_coeffs
                .reserve(n.saturating_sub(self.pivot_coeffs.len()));
        }
        self.verify_rhs.clear();
        self.verify_rhs.resize(self.sym_len, 0);
    }

    /// Puts every live row in the queue for its initial active weight.
    ///
    /// Buckets cover the weights actually reached; [`Self::bucket_move`]
    /// grows the span when a merge pushes a row past the current bound, so
    /// the initial span costs the maximum input weight, not the column
    /// count.
    fn seed_weight_queues(&mut self) {
        let bucket_count = (self.input.max_weight() + 2).min(self.cols.saturating_add(2));
        for bucket in &mut self.weight_bucket {
            bucket.clear();
        }
        if self.weight_bucket.len() < bucket_count {
            self.weight_bucket.resize_with(bucket_count, Vec::new);
        }
        for r in 0..self.input.len() {
            if !self.alive[r] {
                continue;
            }
            let weight = self.initial_active_weight(r);
            self.active_weight[r] = weight;
            if weight > 0 {
                self.bucket_pos[r] = self.weight_bucket[weight].len() as u32;
                self.weight_bucket[weight].push(r as u32);
                if weight == 2 {
                    self.schedule.push_edge_row(r as u32);
                }
            }
        }
    }

    /// Rebuilds the column-to-row index over the initial supports: a
    /// pivot's elimination visits exactly the rows listed under its column
    /// (plus merge-time additions) instead of scanning every row.
    /// Cancellations leave stale entries — false positives filtered by the
    /// coefficient lookup — which keeps the index append-only.
    ///
    /// Deferred rows are left out: they never pivot and never merge, so
    /// listing them would only add probes the liveness check throws away.
    fn rebuild_column_index(&mut self) {
        let n = self.cols;
        let m = self.input.len();
        if self.index_layout_dirty || !self.col_rows.covers(n) {
            self.col_rows.begin(n);
            for r in 0..m {
                if !self.alive[r] {
                    continue;
                }
                for &column in &self.work_rows[r].cols {
                    self.col_rows.count(column as usize);
                }
            }
            self.col_rows.finish_counts();
            self.index_layout_dirty = false;
        } else {
            self.col_rows.clear();
        }
        for r in 0..m {
            if !self.alive[r] {
                continue;
            }
            for &column in &self.work_rows[r].cols {
                self.col_rows.place(column as usize, r as u32);
            }
        }
    }

    /// Gives the initially inactive columns the first frozen ordinals and
    /// splits every packed work row's support accordingly: those columns
    /// leave the active lists and become bit words before any scheduling.
    fn assign_initial_frozen(&mut self) {
        self.frozen_ord.clear();
        self.frozen_ord.resize(self.cols, NOT_FROZEN);
        self.frozen_cols.clear();
        for (ordinal, &column) in self.initial_inactive.iter().enumerate() {
            self.frozen_ord[column as usize] = ordinal as u32;
            self.frozen_cols.push(column);
        }
        if self.frozen_cols.is_empty() {
            return;
        }
        let ordinals = &self.frozen_ord;
        for work in &mut self.work_rows {
            if work.binary {
                work.freeze_from_list(ordinals);
            }
        }
    }

    /// The row's active weight at prepare time: a packed row's list is
    /// exactly its active support after the split; a widened row keeps
    /// frozen entries in the list and counts active ones directly.
    fn initial_active_weight(&self, r: usize) -> usize {
        if self.work_rows[r].binary {
            self.work_rows[r].cols.len()
        } else {
            self.work_rows[r]
                .cols
                .iter()
                .filter(|&&c| self.col[c as usize] == Col::Active)
                .count()
        }
    }

    #[track_caller]
    fn prepare_ple<'a>(
        op: &str,
        slot: &'a mut Option<Ple<F>>,
        rows: usize,
        cols: usize,
    ) -> &'a mut Ple<F> {
        let wrong_geometry = slot
            .as_ref()
            .is_none_or(|ple| ple.rows() != rows || ple.cols() != cols);
        if wrong_geometry {
            let matrix = match Matrix::<F>::zeros(rows, cols) {
                Ok(matrix) => matrix,
                Err(error) => panic!("{op}: dense coefficient block: {error}"),
            };
            *slot = Some(Ple::decompose(matrix));
        }
        slot.as_mut().expect("initialized above")
    }

    fn prepare_matrix(slot: &mut Option<Matrix<F>>, rows: usize, cols: usize) -> &mut Matrix<F> {
        let wrong_geometry = slot
            .as_ref()
            .is_none_or(|matrix| matrix.rows() != rows || matrix.cols() != cols);
        if wrong_geometry {
            *slot = Some(
                Matrix::<F>::zeros(rows, cols)
                    .expect("workspace geometry is bounded by validated geometry"),
            );
        }
        let matrix = slot.as_mut().expect("initialized above");
        for row in 0..rows {
            matrix.row_mut(row).fill(0);
        }
        matrix
    }

    fn ensure_matrix_unzeroed(
        slot: &mut Option<Matrix<F>>,
        rows: usize,
        cols: usize,
    ) -> &mut Matrix<F> {
        let wrong_geometry = slot
            .as_ref()
            .is_none_or(|matrix| matrix.rows() != rows || matrix.cols() != cols);
        if wrong_geometry {
            *slot = Some(
                Matrix::<F>::zeros(rows, cols)
                    .expect("workspace geometry is bounded by validated geometry"),
            );
        }
        slot.as_mut().expect("initialized above")
    }

    /// Solves, reusing or incrementally extending the cached coefficient
    /// analysis when `reuse && defer` and an analysis is already cached.
    #[track_caller]
    fn run_into(
        &mut self,
        op: &'static str,
        defer: bool,
        reuse: bool,
        values: &mut Matrix<F>,
        determined: &mut [bool],
    ) -> Result<SolveStats, InconsistentError> {
        const MAX_INCREMENTAL_DELTA: usize = 64;
        const MAX_INCREMENTAL_INACTIVE: usize = 128;
        const MAX_INCREMENTAL_RESIDUAL: usize = 256;

        let n = self.cols;
        assert_eq!(
            values.rows(),
            n,
            "{op}: solution has {} rows, expected {n}",
            values.rows()
        );
        assert_eq!(
            values.cols(),
            self.sym_cols,
            "{op}: solution has {} columns, expected {}",
            values.cols(),
            self.sym_cols
        );
        assert_eq!(
            determined.len(),
            n,
            "{op}: determinedness has {} entries, expected {n}",
            determined.len()
        );
        let m = self.input.len();
        if reuse && defer && self.analysis.valid {
            if self.analysis.analyzed_rows < m {
                let delta = m - self.analysis.analyzed_rows;
                let can_extend = !self.pivots.is_empty()
                    && delta <= MAX_INCREMENTAL_DELTA
                    && self.inactive.len() <= MAX_INCREMENTAL_INACTIVE
                    && self.residual.len() + delta <= MAX_INCREMENTAL_RESIDUAL;
                self.analysis.valid = false;
                if can_extend {
                    self.extend_analysis(op);
                } else {
                    self.analyze(op, true);
                }
                self.analysis.valid = true;
                self.analysis.analyzed_rows = m;
            }
        } else {
            self.analysis.valid = false;
            self.analyze(op, defer);
            self.analysis.valid = defer;
            self.analysis.analyzed_rows = if defer { m } else { 0 };
        }
        self.apply(defer, values, determined)
    }

    /// Incrementally reduces equations `analyzed_rows..input.len()` against
    /// the cached sparse pivots onto `self.inactive`, appends them to the
    /// dense residual, and re-factors only the small dense residual block.
    #[track_caller]
    fn extend_analysis(&mut self, op: &str) {
        let old_m = self.analysis.analyzed_rows;
        let new_m = self.input.len();
        debug_assert!(old_m < new_m);

        while self.work_rows.len() < new_m {
            self.work_rows.push(Row::empty());
        }
        self.alive.resize(new_m, true);
        self.deferred_slot.resize(new_m, u32::MAX);

        let prev_release_len = self.release_order.len();
        for r in old_m..new_m {
            self.deferred_slot[r] = self.release_order.len() as u32;
            self.release_order.push(r);
        }

        let release_order = core::mem::take(&mut self.release_order);
        let mut r1 = core::mem::take(&mut self.release_1);
        let mut r16 = core::mem::take(&mut self.release_16);
        let mut r64 = core::mem::take(&mut self.release_64);
        for chunk in release_order[prev_release_len..].chunks(64) {
            if chunk.len() == 1 {
                self.release_deferred_chunk(&mut r1, chunk);
            } else if chunk.len() <= 16 {
                self.release_deferred_chunk(&mut r16, chunk);
            } else {
                self.release_deferred_chunk(&mut r64, chunk);
            }
        }
        self.release_1 = r1;
        self.release_16 = r16;
        self.release_64 = r64;
        self.release_order = release_order;

        for r in old_m..new_m {
            self.residual.push(r);
        }
        self.analysis.stats.deferred_rows += new_m - old_m;

        // Fast rank-1 LU update: incorporate each newly reduced row into the
        // existing `rank_ple` factors in place when a spare row slot exists
        // (always true for square/overdetermined rank-deficient systems),
        // skipping dense work completely if the dense block is already full
        // rank, and falling back to full residual factorization only when an
        // underdetermined `rank_ple` has no spare row slot.
        let g = self.inactive.len();
        self.in_independent_set.resize(new_m, false);
        self.needed.resize(new_m, false);

        let mut dense_rank = self.analysis.dense_rank;
        let mut rank_changed = false;
        let mut need_full_factor = false;

        for r in old_m..new_m {
            if dense_rank == g {
                break;
            }
            let can_update = self
                .rank_ple
                .as_ref()
                .is_some_and(|ple| dense_rank < ple.rows() && dense_rank < ple.cols());
            if !can_update {
                need_full_factor = true;
                break;
            }
            let work = &self.work_rows[r];
            let inactive_ord = &self.inactive_ord;
            let extended = self
                .rank_ple
                .as_mut()
                .expect("checked above")
                .try_extend_row(|view, target_row| {
                    debug_assert!(!work.binary);
                    for (&column, &coefficient) in work.cols.iter().zip(&work.coeffs) {
                        let j = inactive_ord[column as usize];
                        debug_assert_ne!(j, RELEASE_NOT_INACTIVE);
                        view.set(target_row, j as usize, coefficient);
                    }
                });
            if extended {
                dense_rank += 1;
                self.dense_p_rows.push(r as u32);
                self.basis_rows.push(r);
                self.in_independent_set[r] = true;
                rank_changed = true;
            }
        }

        if need_full_factor {
            dense_rank = self.factor_dense_residual(op);
        } else if rank_changed {
            let free = g - dense_rank;
            if free != 0
                && let Err(error) = Matrix::<F>::geometry(self.cols, free)
            {
                panic!("{op}: dense dependency matrix: {error}");
            }
            let rank_ple = self.rank_ple.as_ref().expect("prepared");
            self.compiled_dense
                .reset_from_lu(rank_ple, &self.dense_p_rows, &self.inactive);
            self.compute_determined(dense_rank);
        }
        self.analysis.stats.rank = self.pivots.len() + dense_rank;
        self.analysis.dense_rank = dense_rank;
    }

    #[track_caller]
    fn analyze(&mut self, op: &str, defer: bool) {
        let m = self.input.len();
        self.prepare_work(defer);
        let mut stats = SolveStats::default();

        self.run_sparse_phase(defer, &mut stats);

        for (column, state) in self.col.iter_mut().enumerate() {
            if *state == Col::Active {
                *state = Col::Inactive;
                self.inactive.push(column as u32);
            }
        }
        self.inactive.sort_unstable();
        for (ordinal, &column) in self.inactive.iter().enumerate() {
            self.inactive_ord[column as usize] = ordinal as u32;
        }
        self.frozen_slot.clear();
        self.frozen_slot.reserve(self.frozen_cols.len());
        for &column in &self.frozen_cols {
            let slot = self.inactive_ord[column as usize];
            debug_assert_ne!(slot, RELEASE_NOT_INACTIVE, "a frozen column is inactive");
            self.frozen_slot.push(slot);
        }
        stats.inactivations = self.inactive.len();
        stats.initial_inactivations = self.initial_inactive.len();
        stats.deferred_rows = self.deferred.iter().filter(|&&d| d).count();

        self.release_deferred();

        // Order residual rows with packed binary rows first so PLE pivots on
        // sparse unit rows before dense field or released-deferred rows.
        for r in 0..m {
            if self.alive[r] && self.work_rows[r].binary {
                self.residual.push(r);
            }
        }
        for r in 0..m {
            if self.alive[r] && !self.work_rows[r].binary {
                self.residual.push(r);
            }
        }

        let dense_rank = self.factor_dense_residual(op);
        stats.rank = self.pivots.len() + dense_rank;
        self.analysis.dense_rank = dense_rank;
        self.analysis.stats = stats;
    }

    fn run_sparse_phase(&mut self, defer: bool, stats: &mut SolveStats) {
        // Active weights are maintained incrementally (initialized in
        // `prepare_work`, recomputed on merge, decremented on inactivation)
        // and never recounted here.
        while let Some(min_weight) =
            (1..self.weight_bucket.len()).find(|&weight| !self.weight_bucket[weight].is_empty())
        {
            let pivot_row = if min_weight == 2 {
                let work_rows = &self.work_rows;
                let cols = &self.col;
                let alive = &self.alive;
                let active_weight = &self.active_weight;
                self.schedule
                    .largest_component_edge(
                        |r| {
                            let mut found = [0u32; 2];
                            let mut seen = 0;
                            for &c in &work_rows[r as usize].cols {
                                if cols[c as usize] == Col::Active {
                                    found[seen] = c;
                                    seen += 1;
                                    if seen == 2 {
                                        break;
                                    }
                                }
                            }
                            (seen == 2).then_some((found[0], found[1]))
                        },
                        |c| cols[c as usize] == Col::Active,
                        |r| alive[r as usize] && active_weight[r as usize] == 2,
                    )
                    .expect("a weight-two row exists")
            } else {
                self.weight_bucket[min_weight][0] as usize
            };

            self.active_of_pivot.clear();
            self.active_of_pivot.extend(
                self.work_rows[pivot_row]
                    .cols
                    .iter()
                    .copied()
                    .filter(|&c| self.col[c as usize] == Col::Active),
            );
            if min_weight > 1 {
                self.inactivated_cols.clear();
                self.inactivated_cols
                    .extend_from_slice(&self.active_of_pivot[1..]);
                for &column in &self.inactivated_cols {
                    self.col[column as usize] = Col::Inactive;
                    self.inactive.push(column);
                }
                self.weights_on_inactivated();
                continue;
            }

            let pivot_col = self.active_of_pivot[0];
            self.col[pivot_col as usize] = Col::Pivoted;
            self.alive[pivot_row] = false;
            self.bucket_move(pivot_row, 0);
            self.eliminate_pivot_row(pivot_row, pivot_col, defer, stats);
        }
    }

    fn eliminate_pivot_row(
        &mut self,
        pivot_row: usize,
        pivot_col: u32,
        defer: bool,
        stats: &mut SolveStats,
    ) {
        self.pivot_cols.clear();
        self.pivot_coeffs.clear();
        self.pivot_frozen.clear();
        self.pivot_gathered = false;
        self.pivot_cols
            .extend_from_slice(&self.work_rows[pivot_row].cols);
        if self.work_rows[pivot_row].binary {
            self.pivot_frozen
                .extend_from_slice(&self.work_rows[pivot_row].frozen);
        } else {
            self.pivot_coeffs
                .extend_from_slice(&self.work_rows[pivot_row].coeffs);
        }
        let pivot_binary = self.work_rows[pivot_row].binary;
        let pivot_inv = self.work_rows[pivot_row].get(pivot_col, NOT_FROZEN).inv();
        self.pivots.push((pivot_row, pivot_col, pivot_inv));
        let singleton = pivot_binary && self.pivot_cols.len() == 1;
        debug_assert!(!singleton || self.pivot_cols[0] == pivot_col);

        self.generation += 1;
        let generation = self.generation;
        let column = pivot_col as usize;
        let listed = self.col_rows.len(column);
        for k in 0..listed {
            let r = self.col_rows.entry(column, k) as usize;
            if self.row_gen[r] == generation {
                continue;
            }
            self.row_gen[r] = generation;
            if !self.alive[r] {
                continue;
            }
            let factor;
            let merged_weight;
            if singleton && self.work_rows[r].binary {
                if !self.work_rows[r].eliminate_singleton(pivot_col, &self.pivot_frozen) {
                    continue;
                }
                factor = Elem::<F>::ONE;
                merged_weight = self.work_rows[r].cols.len();
            } else {
                let entry = self.work_rows[r].get(pivot_col, NOT_FROZEN);
                if entry.is_zero() {
                    continue;
                }
                factor = entry.mul(pivot_inv).neg();
                merged_weight = if self.work_rows[r].binary && pivot_binary && factor.is_one() {
                    self.work_rows[r].axpy_xor_parts(
                        &self.pivot_cols,
                        &self.pivot_frozen,
                        &mut self.merge,
                        |added| {
                            self.col_rows.push(added as usize, r as u32);
                        },
                        |c| self.col[c as usize] == Col::Active,
                    )
                } else {
                    if pivot_binary && !self.pivot_gathered {
                        self.gather_pivot_all_cols();
                        self.pivot_gathered = true;
                    }
                    if self.work_rows[r].binary && self.work_rows[r].materialize(&self.frozen_cols)
                    {
                        stats.widenings += 1;
                    }
                    let src_cols = if pivot_binary {
                        &self.pivot_all_cols
                    } else {
                        &self.pivot_cols
                    };
                    let (_, weight) = self.work_rows[r].axpy_coeffs_slices(
                        factor,
                        src_cols,
                        &self.pivot_coeffs,
                        pivot_binary,
                        &mut self.merge,
                        |added| {
                            self.col_rows.push(added as usize, r as u32);
                        },
                        |c| self.col[c as usize] == Col::Active,
                    );
                    weight
                };
            }
            self.bucket_move(r, merged_weight);
            self.log.record(r as u32, pivot_row as u32, factor);
            if !defer {
                row_axpy::<F>(&mut self.work_rhs, self.sym_len, r, pivot_row, factor);
                stats.row_ops += 1;
            }
        }
    }

    #[track_caller]
    fn factor_dense_residual(&mut self, op: &str) -> usize {
        let (n, g) = (self.cols, self.inactive.len());
        {
            let rank_ple = Self::prepare_ple(op, &mut self.rank_ple, self.residual.len(), g);
            let residual = &self.residual;
            let work_rows = &self.work_rows;
            let frozen_slot = &self.frozen_slot;
            let inactive_ord = &self.inactive_ord;
            rank_ple.redecompose(|matrix| {
                fill_dense_view(residual, work_rows, frozen_slot, inactive_ord, matrix);
            });
        }
        let dense_rank = self.rank_ple.as_ref().expect("prepared").rank();
        let free = g - dense_rank;
        if free != 0
            && let Err(error) = Matrix::<F>::geometry(n, free)
        {
            panic!("{op}: dense dependency matrix: {error}");
        }
        let m = self.input.len();
        self.basis_rows.clear();
        self.basis_rows.extend(
            self.rank_ple
                .as_ref()
                .expect("prepared")
                .pivot_rows()
                .iter()
                .map(|&i| self.residual[i]),
        );

        self.in_independent_set.clear();
        self.in_independent_set.resize(m, false);
        self.needed.clear();
        self.needed.resize(m, false);
        for &(row, _, _) in &self.pivots {
            self.in_independent_set[row] = true;
        }
        for &row in &self.basis_rows {
            self.in_independent_set[row] = true;
            if self.deferred_slot[row] == u32::MAX {
                self.needed[row] = true;
            }
        }
        for op_entry in self.log.ops().iter().rev() {
            if self.needed[op_entry.dst as usize] {
                self.needed[op_entry.src as usize] = true;
            }
        }

        let rank_ple = self.rank_ple.as_ref().expect("prepared");
        self.dense_p_rows.clear();
        self.dense_p_rows
            .extend(self.residual.iter().map(|&r| r as u32));
        rank_ple.p_perm().apply(&mut self.dense_p_rows);
        self.dense_p_rows.truncate(dense_rank);

        self.compiled_dense
            .reset_from_lu(rank_ple, &self.dense_p_rows, &self.inactive);
        self.compute_determined(dense_rank);
        dense_rank
    }

    fn compute_determined(&mut self, dense_rank: usize) {
        let (n, g) = (self.cols, self.inactive.len());
        let free = g - dense_rank;
        if free == 0 {
            self.determined.clear();
            self.determined.resize(n, true);
            return;
        }
        Self::prepare_matrix(&mut self.dense_kernel, g, free);
        let dense_ple = self.rank_ple.as_ref().expect("prepared");
        dense_ple.right_kernel_into(self.dense_kernel.as_mut().expect("prepared"));
        Self::prepare_matrix(&mut self.dependencies, n, free);
        let dense_kernel = self.dense_kernel.as_ref().expect("prepared");
        let dependencies = self.dependencies.as_mut().expect("prepared");
        for (j, &column) in self.inactive.iter().enumerate() {
            dependencies
                .row_mut(column as usize)
                .copy_from_slice(dense_kernel.row(j));
        }
        // Forward original-row kernel lift: every input pivot row `p_t` has
        // support contained in `{c_0..c_t} U inactive`.
        for &(row, pivot_col, pivot_inv) in &self.pivots {
            let source = self.input.row(row);
            let piv = pivot_col as usize;
            if source.binary {
                for &column in source.cols {
                    if column != pivot_col {
                        let (dst, src) = dependencies.two_live_rows(piv, column as usize);
                        ops::add_assign::<F>(dst, src);
                    }
                }
            } else {
                for (&column, &coeff) in source.cols.iter().zip(source.coeffs) {
                    if column != pivot_col {
                        let (dst, src) = dependencies.two_live_rows(piv, column as usize);
                        crate::row_ops::mul_add::<F>(dst, coeff.neg(), src);
                    }
                }
            }
            if !pivot_inv.is_one() {
                ops::mul_assign::<F>(dependencies.row_mut(piv), pivot_inv);
            }
        }
        #[cfg(debug_assertions)]
        for r in 0..self.input.len() {
            let source = self.input.row(r);
            for basis in 0..free {
                let mut sum = Elem::<F>::ZERO;
                for &column in source.cols {
                    let coefficient = source.get(column);
                    sum = sum.add(coefficient.mul(dependencies.get(column as usize, basis)));
                }
                debug_assert!(sum.is_zero(), "lifted dependency is not in the kernel");
            }
        }
        self.determined.clear();
        self.determined.reserve(n);
        for column in 0..n {
            self.determined
                .push(ops::is_zero::<F>(dependencies.row(column)));
        }
    }

    fn replay_deferred_log(
        &mut self,
        defer: bool,
        values: &mut Matrix<F>,
        stats: &mut SolveStats,
    ) -> bool {
        let (n, m) = (self.cols, self.input.len());
        let work_in_values =
            defer && self.sym_len > 0 && self.needed[n.min(m)..m].iter().all(|&need| !need);
        if work_in_values {
            let limit = n.min(m);
            if values.is_identity_map() {
                let pitch = values.pitch();
                let region = values.region_mut();
                for r in 0..limit {
                    if self.needed[r] {
                        let dst_start = r * pitch;
                        let src_start = r * self.sym_len;
                        region[dst_start..dst_start + self.sym_len]
                            .copy_from_slice(&self.rhs[src_start..src_start + self.sym_len]);
                    }
                }
                for index in 0..self.log.ops().len() {
                    let op = self.log.ops()[index];
                    if self.needed[op.dst as usize] {
                        row_axpy_pitched::<F>(
                            region,
                            pitch,
                            self.sym_len,
                            op.dst as usize,
                            op.src as usize,
                            op.factor,
                        );
                        stats.row_ops += 1;
                    }
                }
            } else {
                for r in 0..limit {
                    if self.needed[r] {
                        let start = r * self.sym_len;
                        values
                            .row_mut(r)
                            .copy_from_slice(&self.rhs[start..start + self.sym_len]);
                    }
                }
                for index in 0..self.log.ops().len() {
                    let op = self.log.ops()[index];
                    if self.needed[op.dst as usize] {
                        let (dst, src) = values.two_live_rows(op.dst as usize, op.src as usize);
                        crate::row_ops::mul_add::<F>(dst, op.factor, src);
                        stats.row_ops += 1;
                    }
                }
            }
            return true;
        }
        if defer {
            self.work_rhs.resize(m * self.sym_len, 0);
            for r in 0..m {
                if self.needed[r] {
                    let start = r * self.sym_len;
                    let end = start + self.sym_len;
                    self.work_rhs[start..end].copy_from_slice(&self.rhs[start..end]);
                }
            }
            for index in 0..self.log.ops().len() {
                let op = self.log.ops()[index];
                if self.needed[op.dst as usize] {
                    row_axpy::<F>(
                        &mut self.work_rhs,
                        self.sym_len,
                        op.dst as usize,
                        op.src as usize,
                        op.factor,
                    );
                    stats.row_ops += 1;
                }
            }
        }
        false
    }

    /// Applies the payloads through the cached analysis: the needed log
    /// operations, the deferred RHS chunks, the compiled dense factors,
    /// forward original-row back-substitution, and consistency verification.
    fn apply(
        &mut self,
        defer: bool,
        values: &mut Matrix<F>,
        determined: &mut [bool],
    ) -> Result<SolveStats, InconsistentError> {
        let dense_rank = self.analysis.dense_rank;
        let mut stats = self.analysis.stats;
        determined.copy_from_slice(&self.determined);

        let work_in_values = self.replay_deferred_log(defer, values, &mut stats);

        let total_deferred = self.release_order.len();
        if total_deferred > 0 && self.sym_len > 0 {
            self.deferred_rhs.resize(total_deferred * self.sym_len, 0);
            let mut offset = 0usize;
            for chunk in &self.deferred_rhs_chunks[..self.deferred_chunk_count] {
                let rows = chunk.lanes.len();
                let end = offset + rows;
                let slab = &mut self.deferred_rhs[offset * self.sym_len..end * self.sym_len];
                chunk.replay(self.sym_len, slab, |r| {
                    Some(&self.rhs[r * self.sym_len..(r + 1) * self.sym_len])
                });
                stats.row_ops += chunk.nonzero_ops;
                offset = end;
            }
        }

        {
            let dense_work =
                Self::ensure_matrix_unzeroed(&mut self.dense_work, dense_rank, self.sym_cols);
            for (i, &orig_row) in self.compiled_dense.p_rows().iter().enumerate() {
                let r = orig_row as usize;
                let dst = dense_work.row_mut(i);
                if self.deferred_slot[r] != u32::MAX {
                    let slot = self.deferred_slot[r] as usize;
                    let start = slot * self.sym_len;
                    dst.copy_from_slice(&self.deferred_rhs[start..start + self.sym_len]);
                } else if work_in_values {
                    dst.copy_from_slice(values.row(r));
                } else {
                    let start = r * self.sym_len;
                    dst.copy_from_slice(&self.work_rhs[start..start + self.sym_len]);
                }
            }
            self.compiled_dense
                .solve_into_values(dense_work, &mut self.verify_rhs, values);
        }

        let offsets_fit = values.row_offsets_fit_u32();
        self.forward_back_substitute(values, offsets_fit);
        self.verify_equations(values, offsets_fit)?;

        Ok(stats)
    }

    fn forward_back_substitute(&mut self, values: &mut Matrix<F>, offsets_fit: bool) {
        for &(row, pivot_col, pivot_inv) in &self.pivots {
            let source = self.input.row(row);
            let rhs_slice = &self.rhs[row * self.sym_len..(row + 1) * self.sym_len];
            let piv = pivot_col as usize;
            if source.binary {
                debug_assert!(source.cols.contains(&pivot_col));
                back_substitute_binary_row(
                    values,
                    piv,
                    Some(rhs_slice),
                    source.cols,
                    source.cols.len().saturating_sub(1),
                    offsets_fit,
                    &mut self.verify_rhs,
                );
            } else {
                values.row_mut(piv).copy_from_slice(rhs_slice);
                for (&column, &coeff) in source.cols.iter().zip(source.coeffs) {
                    if column != pivot_col {
                        let (dst, src) = values.two_live_rows(piv, column as usize);
                        crate::row_ops::mul_add::<F>(dst, coeff.neg(), src);
                    }
                }
            }
            if !pivot_inv.is_one() {
                ops::mul_assign::<F>(values.row_mut(piv), pivot_inv);
            }
        }
    }

    fn verify_equations(
        &mut self,
        values: &Matrix<F>,
        offsets_fit: bool,
    ) -> Result<(), InconsistentError> {
        let m = self.input.len();
        for row in 0..m {
            if self.in_independent_set[row] {
                continue;
            }
            if self.deferred_slot[row] != u32::MAX {
                self.verify_rhs.fill(0);
                let work = &self.work_rows[row];
                for (&column, &coefficient) in work.cols.iter().zip(&work.coeffs) {
                    crate::row_ops::mul_add::<F>(
                        &mut self.verify_rhs,
                        coefficient,
                        values.row(column as usize),
                    );
                }
                let slot = self.deferred_slot[row] as usize;
                let expected = &self.deferred_rhs[slot * self.sym_len..(slot + 1) * self.sym_len];
                if !ops::is_equal::<F>(&self.verify_rhs, expected) {
                    return Err(InconsistentError { row });
                }
                continue;
            }
            let source = self.input.row(row);
            if source.binary {
                eval_binary_sum(&mut self.verify_rhs, source.cols, values, offsets_fit);
            } else {
                self.verify_rhs.fill(0);
                for (&column, &coefficient) in source.cols.iter().zip(source.coeffs) {
                    crate::row_ops::mul_add::<F>(
                        &mut self.verify_rhs,
                        coefficient,
                        values.row(column as usize),
                    );
                }
            }
            let expected = &self.rhs[row * self.sym_len..(row + 1) * self.sym_len];
            if !ops::is_equal::<F>(&self.verify_rhs, expected) {
                return Err(InconsistentError { row });
            }
        }
        Ok(())
    }

    /// Freezes the just-inactivated columns (`self.inactivated_cols`): each
    /// takes the next frozen ordinal, and every live row containing one
    /// moves those entries out of its active list and into its bit words.
    fn weights_on_inactivated(&mut self) {
        for &column in &self.inactivated_cols {
            debug_assert_eq!(self.frozen_ord[column as usize], NOT_FROZEN);
            self.frozen_ord[column as usize] = self.frozen_cols.len() as u32;
            self.frozen_cols.push(column);
        }
        self.generation += 1;
        let generation = self.generation;
        let mut seen = core::mem::take(&mut self.inactivated_touch);
        seen.clear();
        for &column in &self.inactivated_cols {
            let listed = self.col_rows.len(column as usize);
            for k in 0..listed {
                let r = self.col_rows.entry(column as usize, k) as usize;
                if self.row_gen[r] == generation || !self.alive[r] {
                    continue;
                }
                if !self.work_rows[r].contains_in_list(column) {
                    continue;
                }
                self.row_gen[r] = generation;
                seen.push(r);
            }
        }
        for &r in &seen {
            let lost = if self.work_rows[r].binary {
                self.work_rows[r].freeze_from_list(&self.frozen_ord)
            } else {
                self.inactivated_cols
                    .iter()
                    .filter(|&&column| self.work_rows[r].contains_in_list(column))
                    .count()
            };
            self.bucket_move(r, self.active_weight[r] - lost);
        }
        self.inactivated_touch = seen;
    }

    /// Flattens a packed pivot row's snapshot into one sorted column list
    /// (active entries plus frozen bits) for the cold list-merge path.
    fn gather_pivot_all_cols(&mut self) {
        self.pivot_all_cols.clear();
        self.pivot_all_cols.extend_from_slice(&self.pivot_cols);
        for (word, &bits) in self.pivot_frozen.iter().enumerate() {
            let mut bits = bits;
            while bits != 0 {
                let bit = bits.trailing_zeros();
                bits &= bits - 1;
                self.pivot_all_cols
                    .push(self.frozen_cols[word * 64 + bit as usize]);
            }
        }
        self.pivot_all_cols.sort_unstable();
    }

    /// Moves row `r` into the queue for `new_weight` (0 parks it). The
    /// queues hold every live row with positive active weight, exactly.
    fn bucket_move(&mut self, r: usize, new_weight: usize) {
        let old = self.active_weight[r];
        if old == new_weight {
            return;
        }
        if old > 0 && old < self.weight_bucket.len() {
            let bucket = &mut self.weight_bucket[old];
            let pos = self.bucket_pos[r] as usize;
            let last = bucket.len() - 1;
            bucket.swap(pos, last);
            self.bucket_pos[bucket[pos] as usize] = pos as u32;
            bucket.pop();
        }
        self.active_weight[r] = new_weight;
        if new_weight > 0 {
            if new_weight == 2 {
                self.schedule.push_edge_row(r as u32);
            }
            if new_weight >= self.weight_bucket.len() {
                self.weight_bucket.resize_with(new_weight + 1, Vec::new);
            }
            let bucket = &mut self.weight_bucket[new_weight];
            self.bucket_pos[r] = bucket.len() as u32;
            bucket.push(r as u32);
        }
    }

    /// Releases every deferred row into the dense phase by substituting
    /// original pivot rows in reverse pivot order, adapting between 1-lane,
    /// 16-lane, and 64-lane masking per chunk.
    fn release_deferred(&mut self) {
        self.release_order.clear();
        self.deferred_chunk_count = 0;
        for (r, &is_deferred) in self.deferred.iter().enumerate() {
            if is_deferred {
                self.deferred_slot[r] = self.release_order.len() as u32;
                self.release_order.push(r);
            }
        }
        if self.release_order.is_empty() {
            return;
        }
        let release_order = core::mem::take(&mut self.release_order);
        let mut r1 = core::mem::take(&mut self.release_1);
        let mut r16 = core::mem::take(&mut self.release_16);
        let mut r64 = core::mem::take(&mut self.release_64);
        for chunk in release_order.chunks(64) {
            if chunk.len() == 1 {
                self.release_deferred_chunk(&mut r1, chunk);
            } else if chunk.len() <= 16 {
                self.release_deferred_chunk(&mut r16, chunk);
            } else {
                self.release_deferred_chunk(&mut r64, chunk);
            }
        }
        self.release_1 = r1;
        self.release_16 = r16;
        self.release_64 = r64;
        self.release_order = release_order;
    }

    fn release_deferred_chunk<const LANES: usize, M: LaneMask>(
        &mut self,
        scratch: &mut ReleaseScratch<F, LANES, M>,
        chunk: &[usize],
    ) {
        let n = self.cols;
        let lane_count = chunk.len();
        if scratch.lanes.len() < n {
            scratch.lanes.resize(n, [Elem::<F>::ZERO; LANES]);
        }
        if scratch.mask.len() < n {
            scratch.mask.resize(n, M::ZERO);
        }
        scratch.mask[..n].fill(M::ZERO);

        for (lane, &r) in chunk.iter().enumerate() {
            self.alive[r] = true;
            let source = self.input.row(r);
            let bit = M::bit(lane);
            if source.binary {
                for &column in source.cols {
                    let c = column as usize;
                    if scratch.mask[c].is_zero() {
                        scratch.lanes[c] = [Elem::<F>::ZERO; LANES];
                    }
                    scratch.lanes[c][lane] = Elem::<F>::ONE;
                    scratch.mask[c] = scratch.mask[c].bit_or(bit);
                }
            } else {
                for (&column, &coeff) in source.cols.iter().zip(source.coeffs) {
                    let c = column as usize;
                    if scratch.mask[c].is_zero() {
                        scratch.lanes[c] = [Elem::<F>::ZERO; LANES];
                    }
                    scratch.lanes[c][lane] = coeff;
                    scratch.mask[c] = scratch.mask[c].bit_or(bit);
                }
            }
        }

        let chunk_idx = self.deferred_chunk_count;
        if chunk_idx == self.deferred_rhs_chunks.len() {
            self.deferred_rhs_chunks.push(DeferredRhsChunk {
                lanes: Vec::new(),
                sources: Vec::new(),
                coeffs: Vec::new(),
                nonzero_ops: 0,
            });
        }
        let mut stored = core::mem::replace(
            &mut self.deferred_rhs_chunks[chunk_idx],
            DeferredRhsChunk {
                lanes: Vec::new(),
                sources: Vec::new(),
                coeffs: Vec::new(),
                nonzero_ops: 0,
            },
        );
        stored.lanes.clear();
        stored.lanes.extend(chunk.iter().map(|&r| r as u32));
        stored.sources.clear();
        stored.coeffs.clear();
        stored.nonzero_ops = 0;
        self.substitute_release_chunk(
            scratch,
            lane_count,
            &mut stored.sources,
            &mut stored.coeffs,
            &mut stored.nonzero_ops,
        );
        self.deferred_rhs_chunks[chunk_idx] = stored;
        self.deferred_chunk_count += 1;

        for (lane, &lane_row) in chunk.iter().enumerate() {
            let work = &mut self.work_rows[lane_row];
            work.cols.clear();
            work.coeffs.clear();
            work.frozen.clear();
            work.binary = false;
            let bit = M::bit(lane);
            for &column in &self.inactive {
                let m = scratch.mask[column as usize];
                if !m.bit_and(bit).is_zero() {
                    let value = scratch.lanes[column as usize][lane];
                    if !value.is_zero() {
                        work.cols.push(column);
                        work.coeffs.push(value);
                    }
                }
            }
        }
    }

    fn substitute_release_chunk<const LANES: usize, M: LaneMask>(
        &self,
        scratch: &mut ReleaseScratch<F, LANES, M>,
        lane_count: usize,
        sources: &mut Vec<u32>,
        coeffs: &mut Vec<Elem<F>>,
        nonzero_ops: &mut usize,
    ) {
        let mut live_lanes = [0usize; LANES];
        for &(pivot_row, pivot_col, pivot_inv) in self.pivots.iter().rev() {
            let piv_col = pivot_col as usize;
            let piv_mask = scratch.mask[piv_col];
            if piv_mask.is_zero() {
                continue;
            }
            let mut factors = [Elem::<F>::ZERO; LANES];
            let mut live_count = 0usize;
            let mut live_mask = M::ZERO;
            let mut m = piv_mask;
            while !m.is_zero() {
                let lane = m.trailing_zeros() as usize;
                m = m.clear_lowest();
                let val = scratch.lanes[piv_col][lane];
                if !val.is_zero() {
                    let factor = val.mul(pivot_inv).neg();
                    factors[lane] = factor;
                    live_lanes[live_count] = lane;
                    live_count += 1;
                    live_mask = live_mask.bit_or(M::bit(lane));
                }
            }
            scratch.mask[piv_col] = M::ZERO;
            if live_count == 0 {
                continue;
            }
            sources.push(pivot_row as u32);
            coeffs.extend_from_slice(&factors[..lane_count]);
            *nonzero_ops += live_count;

            let src_row = self.input.row(pivot_row);
            if src_row.binary {
                for &column in src_row.cols {
                    if column == pivot_col {
                        continue;
                    }
                    let c = column as usize;
                    if scratch.mask[c].is_zero() {
                        scratch.lanes[c] = factors;
                    } else {
                        let acc = &mut scratch.lanes[c];
                        for (slot, &f) in acc.iter_mut().zip(factors.iter()) {
                            *slot = slot.add(f);
                        }
                    }
                    scratch.mask[c] = scratch.mask[c].bit_or(live_mask);
                }
            } else {
                for (&column, &value) in src_row.cols.iter().zip(src_row.coeffs) {
                    if column == pivot_col {
                        continue;
                    }
                    let c = column as usize;
                    if scratch.mask[c].is_zero() {
                        scratch.lanes[c] = [Elem::<F>::ZERO; LANES];
                    }
                    let acc = &mut scratch.lanes[c];
                    for &lane in &live_lanes[..live_count] {
                        acc[lane] = acc[lane].add(factors[lane].mul(value));
                    }
                    scratch.mask[c] = scratch.mask[c].bit_or(live_mask);
                }
            }
        }
    }
}

impl<F: FieldBuffer> core::fmt::Debug for Hybrid<F> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Hybrid")
            .field("cols", &self.cols)
            .field("rows", &self.input.len())
            .field("sym_len", &self.sym_len)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use fgf::FiniteField;
    use fgf::binary::{AES, Polynomial};

    use crate::dense::Matrix;
    use crate::hybrid::plan::back_substitute_binary_row;

    type Gf8 = FiniteField<2, 8, Polynomial<AES>>;

    #[test]
    fn forward_sparse_back_substitution_matches_the_offset_fallback() {
        let mut from_offsets = Matrix::<Gf8>::zeros(4, 1).unwrap();
        from_offsets.row_mut(2).copy_from_slice(&[0x11]);
        from_offsets.row_mut(3).copy_from_slice(&[0x22]);
        let mut from_values = from_offsets.clone();

        let mut verify_offs = [0u8; 1];
        let mut verify_vals = [0u8; 1];

        // Original row support: [0, 2, 3], pivot column = 0, payload = 0x5A.
        // Forward substitution computes x[0] = 0x5A ^ x[2] ^ x[3] = 0x69.
        back_substitute_binary_row(
            &mut from_offsets,
            0,
            Some(&[0x5A]),
            &[0, 2, 3],
            2,
            true,
            &mut verify_offs,
        );
        back_substitute_binary_row(
            &mut from_values,
            0,
            Some(&[0x5A]),
            &[0, 2, 3],
            2,
            false,
            &mut verify_vals,
        );
        assert_eq!(from_offsets.row(0), from_values.row(0));
        assert_eq!(from_values.row(0), &[0x69]);

        // Second pivot column = 1 with original row [0, 1, 2, 3], payload = 0x0F.
        // x[1] = 0x0F ^ x[0] ^ x[2] ^ x[3] = 0x0F ^ 0x69 ^ 0x11 ^ 0x22 = 0x55.
        back_substitute_binary_row(
            &mut from_offsets,
            1,
            Some(&[0x0F]),
            &[0, 1, 2, 3],
            3,
            true,
            &mut verify_offs,
        );
        back_substitute_binary_row(
            &mut from_values,
            1,
            Some(&[0x0F]),
            &[0, 1, 2, 3],
            3,
            false,
            &mut verify_vals,
        );
        assert_eq!(from_offsets.row(1), from_values.row(1));
        assert_eq!(from_values.row(1), &[0x55]);

        // Empty-offset list fallback (no off-diagonals).
        let mut single_offs = [0u8; 1];
        let mut single_vals = [0u8; 1];
        back_substitute_binary_row(
            &mut from_offsets,
            0,
            Some(&[0xA1]),
            &[0],
            0,
            true,
            &mut single_offs,
        );
        back_substitute_binary_row(
            &mut from_values,
            0,
            Some(&[0xA1]),
            &[0],
            0,
            false,
            &mut single_vals,
        );
        assert_eq!(from_offsets.row(0), &[0xA1]);
        assert_eq!(from_values.row(0), &[0xA1]);
    }
}
