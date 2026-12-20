//! The sparse coefficient rows and flat input store the sparse phase pivots
//! over.
//!
//! Input equations sit in [`InputStore`], a flat CSR buffer that keeps pushed
//! supports and coefficients in contiguous vectors instead of one allocation
//! per row. Working rows keep active column lists in [`SmallCols`] (inline up
//! to eight columns) and frozen ordinals in [`SmallWords`] (inline up to two
//! 64-bit words), retaining spill capacities across solves.
//!
//! A binary row keeps two parts: `cols`, the sorted columns still *active*
//! in the schedule, and `frozen`, bit-packed words over the columns that
//! have already been inactivated, indexed by the solver's global frozen
//! ordinal. Inactivation moves a column's entry out of every packed row's
//! list and into its bit words, so later combinations stop walking the
//! accumulated fill one index at a time and XOR whole words instead — the
//! same split the reference PI solvers draw between sparse lists and a
//! dense trailing block. A field operation widens the row once into a
//! flat list (`cols` over *all* columns with parallel `coeffs`), which
//! never packs again: field coefficients cannot ride a bit.
//!
//! Row combination merges two sorted supports through caller-owned scratch,
//! so a reused store allocates nothing after its buffers reach steady size.
//!
//! The right-hand-side payload lives outside the row (a flat per-row byte
//! buffer in the driver), because the deferred log replays payload operations
//! between two rows at once and that needs disjoint mutable borrows the driver
//! owns.
//!
//! This is deliberately narrow: cheap weight queries and support edits, sized
//! for one solve. A general sparse matrix belongs in a separate crate.

use alloc::vec::Vec;

use fgf::{Elem, FieldBuffer, FieldElem};

/// Sentinel frozen ordinal for a column that is not (yet) inactivated.
pub(crate) const NOT_FROZEN: u32 = u32::MAX;

/// Finds `col` inside a sorted column slice, scanning linearly up to
/// [`SmallCols::LINEAR_SCAN_CUTOFF`] and falling back to binary search above.
#[inline]
fn find_sorted_col(cols: &[u32], col: u32) -> Option<usize> {
    if cols.len() <= SmallCols::LINEAR_SCAN_CUTOFF {
        for (i, &c) in cols.iter().enumerate() {
            if c >= col {
                return (c == col).then_some(i);
            }
        }
        None
    } else {
        cols.binary_search(&col).ok()
    }
}

/// Column list with inline storage for rows up to [`Self::INLINE_COLS`]
/// entries, spilling to a retained heap buffer when wider.
///
/// Invariant: when `len <= INLINE_COLS`, entries live in `inline[..len]` and
/// `spill` is empty while retaining its heap capacity; when `len > INLINE_COLS`,
/// entries live in `spill[..len]`.
#[derive(Debug)]
pub(crate) struct SmallCols {
    inline: [u32; 8],
    spill: Vec<u32>,
    len: usize,
}

impl SmallCols {
    /// Maximum entries stored inline without using the spill buffer.
    pub(crate) const INLINE_COLS: usize = 8;

    /// Maximum sorted length scanned linearly before switching to binary
    /// search.
    pub(crate) const LINEAR_SCAN_CUTOFF: usize = 16;

    /// An empty column list.
    pub(crate) const fn new() -> Self {
        Self {
            inline: [0; Self::INLINE_COLS],
            spill: Vec::new(),
            len: 0,
        }
    }

    /// Wraps an owned vector, retaining its heap allocation when it fits inline
    /// or adopting it directly when it spills.
    #[cfg(test)]
    pub(crate) fn from_vec(mut vec: Vec<u32>) -> Self {
        let len = vec.len();
        if len <= Self::INLINE_COLS {
            let mut inline = [0; Self::INLINE_COLS];
            inline[..len].copy_from_slice(&vec);
            vec.clear();
            Self {
                inline,
                spill: vec,
                len,
            }
        } else {
            Self {
                inline: [0; Self::INLINE_COLS],
                spill: vec,
                len,
            }
        }
    }

    /// Empties the column list while retaining any spill capacity.
    pub(crate) fn clear(&mut self) {
        self.len = 0;
        self.spill.clear();
    }

    /// Appends `value`, spilling into the retained heap buffer past
    /// [`Self::INLINE_COLS`].
    pub(crate) fn push(&mut self, value: u32) {
        match self.len.cmp(&Self::INLINE_COLS) {
            core::cmp::Ordering::Less => {
                self.inline[self.len] = value;
                self.len += 1;
            }
            core::cmp::Ordering::Equal => {
                if self.spill.capacity() <= Self::INLINE_COLS {
                    self.spill.reserve(Self::INLINE_COLS + 1);
                }
                self.spill.extend_from_slice(&self.inline);
                self.spill.push(value);
                self.len += 1;
            }
            core::cmp::Ordering::Greater => {
                self.spill.push(value);
                self.len += 1;
            }
        }
    }

    /// Replaces the contents with `src`, retaining spill capacity even when
    /// `src` fits inline.
    pub(crate) fn reset_from_slice(&mut self, src: &[u32]) {
        if src.len() <= Self::INLINE_COLS {
            self.inline[..src.len()].copy_from_slice(src);
            self.spill.clear();
        } else {
            self.spill.clear();
            self.spill.extend_from_slice(src);
        }
        self.len = src.len();
    }

    /// Removes the entry at `index`, shifting later entries left and returning
    /// inline when the length drops to [`Self::INLINE_COLS`].
    pub(crate) fn remove_at(&mut self, index: usize) {
        assert!(
            index < self.len,
            "SmallCols::remove_at: index {index} out of bounds for length {}",
            self.len
        );
        if self.len <= Self::INLINE_COLS {
            self.inline.copy_within(index + 1..self.len, index);
            self.len -= 1;
        } else {
            self.spill.remove(index);
            self.len -= 1;
            if self.len == Self::INLINE_COLS {
                self.inline.copy_from_slice(&self.spill);
                self.spill.clear();
            }
        }
    }

    /// Shortens the list to `new_len`, returning inline when dropping to
    /// [`Self::INLINE_COLS`] or fewer while retaining spill capacity.
    pub(crate) fn truncate(&mut self, new_len: usize) {
        if new_len >= self.len {
            return;
        }
        if self.len > Self::INLINE_COLS {
            if new_len <= Self::INLINE_COLS {
                self.inline[..new_len].copy_from_slice(&self.spill[..new_len]);
                self.spill.clear();
            } else {
                self.spill.truncate(new_len);
            }
        }
        self.len = new_len;
    }

    /// Sorts the entries in ascending order without preserving equal order.
    pub(crate) fn sort_unstable(&mut self) {
        let slice: &mut [u32] = self;
        slice.sort_unstable();
    }

    /// Ensures spill capacity for at least `want` entries when `want` exceeds
    /// [`Self::INLINE_COLS`].
    pub(crate) fn reserve_exact_extra(&mut self, want: usize) {
        if want > Self::INLINE_COLS && self.spill.capacity() < want {
            self.spill.reserve(want.saturating_sub(self.spill.len()));
        }
    }

    /// Adopts the merged columns from `scratch`, copying inline when at most
    /// [`Self::INLINE_COLS`] entries or swapping with the spill buffer
    /// otherwise.
    pub(crate) fn swap_from_scratch(&mut self, scratch: &mut Vec<u32>) {
        if scratch.len() <= Self::INLINE_COLS {
            self.inline[..scratch.len()].copy_from_slice(scratch);
            self.len = scratch.len();
            self.spill.clear();
        } else {
            core::mem::swap(&mut self.spill, scratch);
            self.len = self.spill.len();
        }
    }

    /// Returns the index of `col` in a sorted list, if present.
    #[inline]
    pub(crate) fn find_index(&self, col: u32) -> Option<usize> {
        find_sorted_col(self, col)
    }
}

impl core::ops::Deref for SmallCols {
    type Target = [u32];

    #[inline]
    fn deref(&self) -> &[u32] {
        if self.len <= Self::INLINE_COLS {
            &self.inline[..self.len]
        } else {
            &self.spill[..self.len]
        }
    }
}

impl core::ops::DerefMut for SmallCols {
    #[inline]
    fn deref_mut(&mut self) -> &mut [u32] {
        if self.len <= Self::INLINE_COLS {
            &mut self.inline[..self.len]
        } else {
            &mut self.spill[..self.len]
        }
    }
}

impl<'a> IntoIterator for &'a SmallCols {
    type Item = &'a u32;
    type IntoIter = core::slice::Iter<'a, u32>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<'a> IntoIterator for &'a mut SmallCols {
    type Item = &'a mut u32;
    type IntoIter = core::slice::IterMut<'a, u32>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.iter_mut()
    }
}

/// Bit-packed frozen-ordinal words with inline storage for up to
/// [`Self::INLINE_WORDS`] words, spilling to a retained heap buffer when wider.
///
/// Invariant: when `len <= INLINE_WORDS`, words live in `inline[..len]` and
/// `spill` is empty while retaining its heap capacity; when `len > INLINE_WORDS`,
/// words live in `spill[..len]`.
#[derive(Debug)]
pub(crate) struct SmallWords {
    inline: [u64; 2],
    spill: Vec<u64>,
    len: usize,
}

impl SmallWords {
    /// Maximum 64-bit words stored inline without using the spill buffer.
    pub(crate) const INLINE_WORDS: usize = 2;

    /// An empty bit-word vector.
    pub(crate) const fn new() -> Self {
        Self {
            inline: [0; Self::INLINE_WORDS],
            spill: Vec::new(),
            len: 0,
        }
    }

    /// Clears all words while retaining any spill capacity.
    pub(crate) fn clear(&mut self) {
        self.inline = [0; Self::INLINE_WORDS];
        self.spill.clear();
        self.len = 0;
    }

    /// Sets the bit for frozen `ordinal`, widening the word span if needed.
    pub(crate) fn set_bit(&mut self, ordinal: u32) {
        let word = ordinal as usize / 64;
        if word >= self.len {
            self.grow_to(word + 1);
        }
        self[word] |= 1u64 << (ordinal % 64);
    }

    /// Returns whether the bit for frozen `ordinal` is set.
    #[inline]
    pub(crate) fn get_bit(&self, ordinal: u32) -> bool {
        let word = ordinal as usize / 64;
        let bit = ordinal % 64;
        self.get(word).is_some_and(|&w| (w >> bit) & 1 == 1)
    }

    /// XORs `src` into `self`, widening to `src.len()` if needed and
    /// trimming trailing zero words without freeing spill capacity.
    pub(crate) fn xor_assign(&mut self, src: &[u64]) {
        if src.is_empty() {
            return;
        }
        if self.len < src.len() {
            self.grow_to(src.len());
        }
        for (dst, &word) in self.iter_mut().zip(src) {
            *dst ^= word;
        }
        self.trim_trailing_zeros();
    }

    fn grow_to(&mut self, new_len: usize) {
        debug_assert!(new_len > self.len);
        if new_len <= Self::INLINE_WORDS {
            self.inline[self.len..new_len].fill(0);
        } else if self.len <= Self::INLINE_WORDS {
            if self.spill.capacity() < new_len {
                self.spill.reserve(new_len);
            }
            self.spill.extend_from_slice(&self.inline[..self.len]);
            self.spill.resize(new_len, 0);
        } else {
            self.spill.resize(new_len, 0);
        }
        self.len = new_len;
    }

    fn trim_trailing_zeros(&mut self) {
        if self.len <= Self::INLINE_WORDS {
            while self.len > 0 && self.inline[self.len - 1] == 0 {
                self.len -= 1;
            }
        } else {
            while self.spill.last() == Some(&0) {
                self.spill.pop();
            }
            self.len = self.spill.len();
            if self.len <= Self::INLINE_WORDS {
                self.inline[..self.len].copy_from_slice(&self.spill);
                self.spill.clear();
            }
        }
    }
}

impl core::ops::Deref for SmallWords {
    type Target = [u64];

    #[inline]
    fn deref(&self) -> &[u64] {
        if self.len <= Self::INLINE_WORDS {
            &self.inline[..self.len]
        } else {
            &self.spill[..self.len]
        }
    }
}

impl core::ops::DerefMut for SmallWords {
    #[inline]
    fn deref_mut(&mut self) -> &mut [u64] {
        if self.len <= Self::INLINE_WORDS {
            &mut self.inline[..self.len]
        } else {
            &mut self.spill[..self.len]
        }
    }
}

/// Descriptor of one input row inside [`InputStore`].
struct InputRowMeta {
    col_start: usize,
    col_len: usize,
    coeff_start: usize,
    binary: bool,
}

/// Flat CSR store for pushed input equations.
///
/// Keeps all input column indices and non-unit coefficients in contiguous
/// buffers instead of allocating one `Vec` per pushed row.
pub(crate) struct InputStore<F: FieldBuffer> {
    meta: Vec<InputRowMeta>,
    cols: Vec<u32>,
    coeffs: Vec<Elem<F>>,
}

/// Borrowed view of one input row stored in [`InputStore`].
pub(crate) struct InputRowRef<'a, F: FieldBuffer> {
    pub cols: &'a [u32],
    pub coeffs: &'a [Elem<F>],
    pub binary: bool,
}

// `F` is a marker type that need not implement `Clone` or `Copy`.
#[allow(clippy::expl_impl_clone_on_copy)]
impl<F: FieldBuffer> Clone for InputRowRef<'_, F> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<F: FieldBuffer> Copy for InputRowRef<'_, F> {}

impl<F: FieldBuffer> core::fmt::Debug for InputRowRef<'_, F> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("InputRowRef")
            .field("weight", &self.cols.len())
            .field("binary", &self.binary)
            .finish_non_exhaustive()
    }
}

impl<F: FieldBuffer> InputRowRef<'_, F> {
    /// The coefficient at `col` of this input row: pure list lookup.
    #[cfg(any(test, debug_assertions))]
    pub(crate) fn get(&self, col: u32) -> Elem<F> {
        let Some(t) = find_sorted_col(self.cols, col) else {
            return Elem::<F>::ZERO;
        };
        if self.binary {
            Elem::<F>::ONE
        } else {
            self.coeffs[t]
        }
    }
}

impl<F: FieldBuffer> InputStore<F> {
    /// An empty input equation store.
    pub(crate) const fn new() -> Self {
        Self {
            meta: Vec::new(),
            cols: Vec::new(),
            coeffs: Vec::new(),
        }
    }

    /// Number of stored equations.
    pub(crate) fn len(&self) -> usize {
        self.meta.len()
    }

    /// Whether the store holds no equations.
    #[cfg(test)]
    pub(crate) fn is_empty(&self) -> bool {
        self.meta.is_empty()
    }

    /// Reserves capacity for `additional_rows` equations and an estimated four
    /// support entries per row.
    pub(crate) fn reserve(&mut self, additional_rows: usize) {
        self.meta.reserve(additional_rows);
        self.cols.reserve(additional_rows.saturating_mul(4));
    }

    /// Appends a binary (all-ones) row over sorted `support`.
    pub(crate) fn push_binary(&mut self, support: &[u32]) {
        let col_start = self.cols.len();
        let coeff_start = self.coeffs.len();
        self.cols.extend_from_slice(support);
        self.meta.push(InputRowMeta {
            col_start,
            col_len: support.len(),
            coeff_start,
            binary: true,
        });
    }

    /// Appends a unit-coefficient field row over sorted `support` (for fields
    /// outside characteristic two where packed rows are invalid).
    pub(crate) fn push_ones(&mut self, support: &[u32]) {
        let col_start = self.cols.len();
        let coeff_start = self.coeffs.len();
        self.cols.extend_from_slice(support);
        self.coeffs
            .resize(coeff_start + support.len(), Elem::<F>::ONE);
        self.meta.push(InputRowMeta {
            col_start,
            col_len: support.len(),
            coeff_start,
            binary: false,
        });
    }

    /// Appends a field-valued row, dropping zero coefficients in one pass.
    pub(crate) fn push_field(&mut self, support: &[u32], coeffs: &[Elem<F>]) {
        debug_assert_eq!(support.len(), coeffs.len());
        let col_start = self.cols.len();
        let coeff_start = self.coeffs.len();
        if coeffs.iter().all(|c| !c.is_zero()) {
            self.cols.extend_from_slice(support);
            self.coeffs.extend_from_slice(coeffs);
        } else {
            for (&col, &coeff) in support.iter().zip(coeffs) {
                if !coeff.is_zero() {
                    self.cols.push(col);
                    self.coeffs.push(coeff);
                }
            }
        }
        let col_len = self.cols.len() - col_start;
        debug_assert_eq!(col_len, self.coeffs.len() - coeff_start);
        self.meta.push(InputRowMeta {
            col_start,
            col_len,
            coeff_start,
            binary: false,
        });
    }

    /// Borrows row `r`.
    pub(crate) fn row(&self, r: usize) -> InputRowRef<'_, F> {
        let meta = &self.meta[r];
        let cols = &self.cols[meta.col_start..meta.col_start + meta.col_len];
        let coeffs = if meta.binary {
            &[]
        } else {
            &self.coeffs[meta.coeff_start..meta.coeff_start + meta.col_len]
        };
        InputRowRef {
            cols,
            coeffs,
            binary: meta.binary,
        }
    }

    /// Returns a rollback checkpoint `(rows, cols, coeffs)`.
    pub(crate) fn checkpoint(&self) -> (usize, usize, usize) {
        (self.meta.len(), self.cols.len(), self.coeffs.len())
    }

    /// Rolls back to a checkpoint from [`Self::checkpoint`] while retaining
    /// buffer capacities.
    pub(crate) fn truncate(&mut self, cp: (usize, usize, usize)) {
        self.meta.truncate(cp.0);
        self.cols.truncate(cp.1);
        self.coeffs.truncate(cp.2);
    }

    /// Maximum entry count across all stored rows (`0` when empty).
    pub(crate) fn max_weight(&self) -> usize {
        self.meta.iter().map(|m| m.col_len).max().unwrap_or(0)
    }
}

impl<F: FieldBuffer> core::fmt::Debug for InputStore<F> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("InputStore")
            .field("rows", &self.meta.len())
            .field("nnz", &self.cols.len())
            .finish_non_exhaustive()
    }
}

/// One sparse row: unit coefficients on `cols` until a field operation
/// touches the row.
///
/// A packed row (`binary == true`) carries implicit unit coefficients:
/// `coeffs` is empty, `cols` holds exactly the active columns, and `frozen`
/// holds one bit per inactivated column keyed by the global frozen ordinal
/// (word `w` covers ordinals `[64w, 64w + 64)`, padding zero). Packing
/// assumes characteristic two — combinations cancel entries pairwise and
/// fold the bit words with XOR — so only a field of characteristic two
/// creates or keeps a packed row. A widened row (`binary == false`) carries
/// explicit coefficients parallel to `cols`, which then lists every column —
/// active and frozen alike.
pub(crate) struct Row<F: FieldBuffer> {
    pub cols: SmallCols,
    pub coeffs: Vec<Elem<F>>,
    /// Bit-packed inactivated-column support of a packed row; unused
    /// (empty) once the row widens.
    pub frozen: SmallWords,
    /// Whether every coefficient is one and the row still splits into the
    /// active list plus frozen words — the lazy-widening bit.
    pub binary: bool,
}

/// The merge buffers every row edit borrows.
///
/// A merge builds its result out of place, so it needs somewhere to put it.
/// Per-row storage costs an allocation for every row that merges and widens
/// the row header a probe touches; one shared pair costs a copy back into
/// the row's own buffer, which is already sized for it.
pub(crate) struct MergeScratch<F: FieldBuffer> {
    pub cols: Vec<u32>,
    pub coeffs: Vec<Elem<F>>,
    /// The widest merge seen so far. A swap hands the row the scratch
    /// buffer and takes the row's, so without a high-water mark the
    /// scratch would shrink to whatever the last row happened to need and
    /// grow again on the next wide one.
    high_water: usize,
}

impl<F: FieldBuffer> MergeScratch<F> {
    pub(crate) const fn new() -> Self {
        Self {
            cols: Vec::new(),
            coeffs: Vec::new(),
            high_water: 0,
        }
    }

    /// Restores the scratch buffers to the high-water capacity after a
    /// swap handed their storage to a row (or leaves `cols` untouched if the
    /// inline branch kept scratch's buffer). The swapped-in contents are
    /// dead, so they are dropped first: a reserve over live entries would
    /// copy them.
    fn restore(&mut self, width: usize, with_coeffs: bool) {
        self.high_water = self.high_water.max(width);
        let want = self.high_water;
        self.cols.clear();
        if self.cols.capacity() < want {
            self.cols.reserve(want);
        }
        if with_coeffs {
            self.coeffs.clear();
            if self.coeffs.capacity() < want {
                self.coeffs.reserve(want);
            }
        }
    }
}

impl<F: FieldBuffer> Row<F> {
    /// A binary row: unit coefficients on `support` (assumed sorted, distinct,
    /// and all active — packing splits it later, in `prepare_work`).
    ///
    /// The caller owns the characteristic-two precondition; packed rows are
    /// built only for fields where `1 + 1` is zero.
    #[cfg(test)]
    pub(crate) fn binary(support: Vec<u32>) -> Self {
        Self {
            cols: SmallCols::from_vec(support),
            coeffs: Vec::new(),
            frozen: SmallWords::new(),
            binary: true,
        }
    }

    /// A field row with explicit coefficients (parallel to `support`).
    #[cfg(test)]
    pub(crate) fn field(support: Vec<u32>, coeffs: Vec<Elem<F>>) -> Self {
        debug_assert_eq!(support.len(), coeffs.len());
        Self {
            cols: SmallCols::from_vec(support),
            coeffs,
            frozen: SmallWords::new(),
            binary: false,
        }
    }

    /// An empty packed row.
    pub(crate) const fn empty() -> Self {
        Self {
            cols: SmallCols::new(),
            coeffs: Vec::new(),
            frozen: SmallWords::new(),
            binary: true,
        }
    }

    /// Copies an *input* row from the flat CSR store.
    pub(crate) fn reset_from_input(&mut self, source: InputRowRef<'_, F>) {
        self.cols.reset_from_slice(source.cols);
        self.coeffs.clear();
        self.coeffs.extend_from_slice(source.coeffs);
        self.frozen.clear();
        self.binary = source.binary;
    }

    /// The number of stored (nonzero) entries.
    pub(crate) fn weight(&self) -> usize {
        self.cols.len()
    }

    /// The coefficient at `col`, given the column's global frozen ordinal.
    ///
    /// Callers pass [`NOT_FROZEN`] for columns known active. A packed row
    /// answers a frozen column from its bits; everything else searches the
    /// list. Input rows must go through [`InputRowRef::get`]: a valid
    /// ordinal describes the *working* system, not the untouched input.
    pub(crate) fn get(&self, col: u32, frozen_ordinal: u32) -> Elem<F> {
        if self.binary && frozen_ordinal != NOT_FROZEN {
            return self.frozen_bit(frozen_ordinal);
        }
        let Some(t) = self.cols.find_index(col) else {
            return Elem::<F>::ZERO;
        };
        if self.binary {
            Elem::<F>::ONE
        } else {
            self.coeffs[t]
        }
    }

    /// Whether the row's list still contains `col` — membership in
    /// the *active* list only for packed rows, ignoring frozen bits. Used by
    /// the freeze migration before the entries move.
    pub(crate) fn contains_in_list(&self, col: u32) -> bool {
        self.cols.find_index(col).is_some()
    }

    fn frozen_bit(&self, ordinal: u32) -> Elem<F> {
        if self.frozen.get_bit(ordinal) {
            Elem::<F>::ONE
        } else {
            Elem::<F>::ZERO
        }
    }

    /// Moves every inactivated column (`ordinals[col] != NOT_FROZEN`) out of
    /// the active list and into the frozen bits. The row stays packed.
    /// Returns how many entries moved (the row's active-weight loss).
    pub(crate) fn freeze_from_list(&mut self, ordinals: &[u32]) -> usize {
        debug_assert!(self.binary);
        let mut moved = 0usize;
        let mut kept = 0usize;
        // The active list only loses entries here, so it compacts in place:
        // `kept` never overtakes the read index.
        {
            let slice: &mut [u32] = &mut self.cols;
            for index in 0..slice.len() {
                let col = slice[index];
                let ordinal = ordinals[col as usize];
                if ordinal == NOT_FROZEN {
                    slice[kept] = col;
                    kept += 1;
                } else {
                    self.frozen.set_bit(ordinal);
                    moved += 1;
                }
            }
        }
        self.cols.truncate(kept);
        moved
    }

    /// Widens a packed row into the flat list form: all columns (active plus
    /// frozen, re-sorted) with unit coefficients. Never reverses.
    pub(crate) fn materialize(&mut self, frozen_cols: &[u32]) -> bool {
        if !self.binary {
            return false;
        }
        debug_assert_eq!(self.coeffs.len(), 0, "packed rows carry no coefficients");
        let extra: usize = self.frozen.iter().map(|w| w.count_ones() as usize).sum();
        self.cols.reserve_exact_extra(self.cols.len() + extra);
        for word in 0..self.frozen.len() {
            let mut bits = self.frozen[word];
            while bits != 0 {
                let bit = bits.trailing_zeros();
                bits &= bits - 1;
                self.cols.push(frozen_cols[word * 64 + bit as usize]);
            }
        }
        self.cols.sort_unstable();
        self.coeffs.resize(self.cols.len(), Elem::<F>::ONE);
        self.frozen.clear();
        self.binary = false;
        true
    }

    /// Runs `f` over every frozen ordinal a packed row carries, one word
    /// scan at a time. The caller resolves the ordinal itself, which lets a
    /// consumer that only wants the ordinal's image under one map skip the
    /// column round trip [`Self::for_each_entry`] pays.
    pub(crate) fn for_each_frozen_ordinal(&self, mut f: impl FnMut(usize)) {
        debug_assert!(self.binary);
        for (word, &bits) in self.frozen.iter().enumerate() {
            let mut bits = bits;
            while bits != 0 {
                let bit = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                f(word * 64 + bit);
            }
        }
    }

    /// Runs `f` over every nonzero entry `(column, coefficient)` of the row —
    /// the active list, then the frozen bits of a packed row, then (for a
    /// widened row) nothing further. Order is not column-sorted across the
    /// two parts; every consumer here folds commutatively.
    #[cfg(test)]
    pub(crate) fn for_each_entry(&self, frozen_cols: &[u32], mut f: impl FnMut(u32, Elem<F>)) {
        if self.binary {
            for &col in &self.cols {
                f(col, Elem::<F>::ONE);
            }
            for (word, &bits) in self.frozen.iter().enumerate() {
                let mut bits = bits;
                while bits != 0 {
                    let bit = bits.trailing_zeros();
                    bits &= bits - 1;
                    f(frozen_cols[word * 64 + bit as usize], Elem::<F>::ONE);
                }
            }
        } else {
            for (&col, &value) in self.cols.iter().zip(&self.coeffs) {
                f(col, value);
            }
        }
    }

    /// Eliminates `pivot_col` out of a packed row against a packed pivot
    /// whose only active entry *is* that column — the shape every sparse
    /// pivot takes once its surplus columns have inactivated, and by far
    /// the most common combination in the phase.
    ///
    /// The destination's matching entry cancels, so the active list only
    /// loses one index and the merge collapses to one search, one shift,
    /// and the frozen word XOR. No column can enter the active list, which
    /// is why this needs neither the caller's index callback nor an
    /// active-weight recount: a live packed row's list is exactly its
    /// active support, so its new weight is the list's new length.
    ///
    /// Returns `false` when the destination does not carry the column — a
    /// stale column-index listing — leaving the row untouched.
    pub(crate) fn eliminate_singleton(&mut self, pivot_col: u32, src_frozen: &[u64]) -> bool {
        debug_assert!(self.binary);
        let Some(at) = self.cols.find_index(pivot_col) else {
            return false;
        };
        self.cols.remove_at(at);
        self.frozen.xor_assign(src_frozen);
        true
    }

    /// The packed-row GF(2) combination: `self += src` with unit coefficients
    /// on both sides. The active lists merge as a support XOR; the frozen
    /// words XOR wholesale, cancellation included. Returns the new active
    /// weight. Columns newly added to the active list go through `added`.
    pub(crate) fn axpy_xor_parts(
        &mut self,
        src_cols: &[u32],
        src_frozen: &[u64],
        scratch: &mut MergeScratch<F>,
        mut added: impl FnMut(u32),
        mut is_active: impl FnMut(u32) -> bool,
    ) -> usize {
        debug_assert!(self.binary);
        let mut active = 0usize;
        scratch.cols.clear();
        let dst_cols: &[u32] = &self.cols;
        let (mut i, mut j) = (0usize, 0usize);
        while i < dst_cols.len() || j < src_cols.len() {
            let take_self =
                j >= src_cols.len() || (i < dst_cols.len() && dst_cols[i] <= src_cols[j]);
            let take_src =
                i >= dst_cols.len() || (j < src_cols.len() && src_cols[j] <= dst_cols[i]);
            if take_self && take_src {
                // 1 + 1 = 0: the entry cancels and drops out.
                i += 1;
                j += 1;
            } else if take_self {
                if is_active(dst_cols[i]) {
                    active += 1;
                }
                scratch.cols.push(dst_cols[i]);
                i += 1;
            } else {
                if is_active(src_cols[j]) {
                    active += 1;
                }
                added(src_cols[j]);
                scratch.cols.push(src_cols[j]);
                j += 1;
            }
        }
        let merged_len = scratch.cols.len();
        self.cols.swap_from_scratch(&mut scratch.cols);
        scratch.restore(merged_len, false);
        // Frozen half: bulk XOR over the shared ordinal space, then trim
        // words that fully cancelled.
        self.frozen.xor_assign(src_frozen);
        active
    }

    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    pub(crate) fn axpy_coeffs_slices(
        &mut self,
        factor: Elem<F>,
        src_cols: &[u32],
        src_coeffs: &[Elem<F>],
        src_binary: bool,
        scratch: &mut MergeScratch<F>,
        mut added: impl FnMut(u32),
        mut is_active: impl FnMut(u32) -> bool,
    ) -> (bool, usize) {
        debug_assert!(
            !self.binary,
            "packed rows take axpy_xor_parts or widen first"
        );
        let mut active = 0usize;
        // A source whose columns the destination already carries adds
        // nothing to the support: the update runs in place, compacting
        // over the entries that cancel. This is every merge between two
        // full-width rows, the shape a dense band degenerates to, and it
        // halves the traffic the out-of-place merge pays.
        if contains_all(&self.cols, src_cols) {
            let mut kept = 0usize;
            let mut j = 0usize;
            let dst_cols: &mut [u32] = &mut self.cols;
            for i in 0..dst_cols.len() {
                let column = dst_cols[i];
                let mut value = self.coeffs[i];
                if j < src_cols.len() && src_cols[j] == column {
                    let term = if src_binary {
                        factor
                    } else {
                        factor.mul(src_coeffs[j])
                    };
                    value = value.add(term);
                    j += 1;
                }
                if !value.is_zero() {
                    if is_active(column) {
                        active += 1;
                    }
                    dst_cols[kept] = column;
                    self.coeffs[kept] = value;
                    kept += 1;
                }
            }
            self.cols.truncate(kept);
            self.coeffs.truncate(kept);
            return (false, active);
        }
        let (merged_cols, merged_coeffs) = (&mut scratch.cols, &mut scratch.coeffs);
        merged_cols.clear();
        merged_coeffs.clear();
        let dst_cols: &[u32] = &self.cols;
        let (mut i, mut j) = (0usize, 0usize);
        while i < dst_cols.len() || j < src_cols.len() {
            let take_self =
                j >= src_cols.len() || (i < dst_cols.len() && dst_cols[i] <= src_cols[j]);
            let take_src =
                i >= dst_cols.len() || (j < src_cols.len() && src_cols[j] <= dst_cols[i]);
            if take_self && take_src {
                let term = if src_binary {
                    factor
                } else {
                    factor.mul(src_coeffs[j])
                };
                let value = self.coeffs[i].add(term);
                if !value.is_zero() {
                    if is_active(dst_cols[i]) {
                        active += 1;
                    }
                    merged_cols.push(dst_cols[i]);
                    merged_coeffs.push(value);
                }
                i += 1;
                j += 1;
            } else if take_self {
                if is_active(dst_cols[i]) {
                    active += 1;
                }
                merged_cols.push(dst_cols[i]);
                merged_coeffs.push(self.coeffs[i]);
                i += 1;
            } else {
                let value = if src_binary {
                    factor
                } else {
                    factor.mul(src_coeffs[j])
                };
                if !value.is_zero() {
                    if is_active(src_cols[j]) {
                        active += 1;
                    }
                    added(src_cols[j]);
                    merged_cols.push(src_cols[j]);
                    merged_coeffs.push(value);
                }
                j += 1;
            }
        }
        let merged_len = scratch.cols.len();
        self.cols.swap_from_scratch(&mut scratch.cols);
        core::mem::swap(&mut self.coeffs, &mut scratch.coeffs);
        scratch.restore(merged_len, true);
        (false, active)
    }

    /// Reserves working-buffer capacity against an input row's shape.
    #[cfg(test)]
    pub(crate) fn reserve_like_input(&mut self, source: InputRowRef<'_, F>) {
        self.cols.reserve_exact_extra(source.cols.len());
        if self.coeffs.capacity() < source.coeffs.len() {
            self.coeffs
                .reserve(source.coeffs.len().saturating_sub(self.coeffs.len()));
        }
    }
}

impl<F: FieldBuffer> core::fmt::Debug for Row<F> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Row")
            .field("weight", &self.weight())
            .field("binary", &self.binary)
            .finish_non_exhaustive()
    }
}

/// Whether every column of the sorted list `src` appears in the sorted
/// list `dst`.
fn contains_all(dst: &[u32], src: &[u32]) -> bool {
    if src.len() > dst.len() {
        return false;
    }
    let mut i = 0usize;
    for &column in src {
        while i < dst.len() && dst[i] < column {
            i += 1;
        }
        if i == dst.len() || dst[i] != column {
            return false;
        }
        i += 1;
    }
    true
}

#[cfg(test)]
mod tests {
    use alloc::format;
    use alloc::vec;
    use alloc::vec::Vec;

    use fgf::binary::{AES, Polynomial};
    use fgf::{Elem, FiniteField};

    use super::{InputStore, MergeScratch, NOT_FROZEN, Row, SmallCols, SmallWords};

    type Gf8 = FiniteField<2, 8, Polynomial<AES>>;

    #[test]
    fn small_cols_inline_spill_shrink_and_capacity_retention() {
        let mut cols = SmallCols::new();
        assert!(cols.is_empty());
        assert!(format!("{cols:?}").contains("SmallCols"));

        // Push up to inline threshold (<= 8): no heap spill.
        for c in 0..8 {
            cols.push(c * 2);
        }
        assert_eq!(&*cols, &[0, 2, 4, 6, 8, 10, 12, 14]);
        assert_eq!(cols.spill, [] as [u32; 0]);
        assert_eq!(cols.spill.capacity(), 0);

        // Spill past 8, then grow further.
        cols.push(16);
        assert_eq!(cols.len(), 9);
        assert_eq!(&*cols, &[0, 2, 4, 6, 8, 10, 12, 14, 16]);
        for c in 9..18 {
            cols.push(c * 2);
        }
        assert_eq!(cols.len(), 18);
        let cap_before = cols.spill.capacity();
        let ptr_before = cols.spill.as_ptr();
        assert!(cap_before >= 18);

        // Linear scan (<= 16) and binary search (> 16) lookups.
        assert_eq!(cols.find_index(12), Some(6));
        assert_eq!(cols.find_index(13), None);
        assert_eq!(cols.find_index(34), Some(17));
        assert_eq!(cols.find_index(99), None);

        // Remove entries down across the 9 -> 8 boundary: returns inline
        // while keeping the spill buffer capacity intact.
        for _ in 0..9 {
            cols.remove_at(0);
        }
        assert_eq!(cols.len(), 9);
        cols.remove_at(0);
        assert_eq!(cols.len(), 8);
        assert_eq!(cols.spill, [] as [u32; 0]);
        assert_eq!(cols.spill.capacity(), cap_before);
        assert_eq!(cols.spill.as_ptr(), ptr_before);
        assert_eq!(&*cols, &[20, 22, 24, 26, 28, 30, 32, 34]);

        // Inline remove_at and sort_unstable via mutable iteration.
        cols.remove_at(2);
        assert_eq!(&*cols, &[20, 22, 26, 28, 30, 32, 34]);
        for slot in &mut cols {
            *slot = 100 - *slot;
        }
        cols.sort_unstable();
        assert_eq!(&*cols, &[66, 68, 70, 72, 74, 78, 80]);

        // Re-spill and truncate back inline: must reuse the retained buffer.
        for v in 81..90 {
            cols.push(v);
        }
        assert_eq!(cols.len(), 16);
        assert_eq!(cols.spill.capacity(), cap_before);
        assert_eq!(cols.spill.as_ptr(), ptr_before);
        assert_eq!(cols.find_index(72), Some(3));
        assert_eq!(cols.find_index(73), None);
        assert_eq!(cols.find_index(999), None);

        cols.truncate(20); // no-op when new_len >= len
        assert_eq!(cols.len(), 16);
        cols.truncate(12); // stays spilled
        assert_eq!(cols.len(), 12);
        cols.truncate(5); // moves back inline, retains capacity
        assert_eq!(cols.len(), 5);
        assert_eq!(cols.spill, [] as [u32; 0]);
        assert_eq!(cols.spill.capacity(), cap_before);
        assert_eq!(cols.spill.as_ptr(), ptr_before);

        // reset_from_slice (both inline and spilled) and clear preserve capacity.
        let wide: Vec<u32> = (0..15).collect();
        cols.reset_from_slice(&wide);
        assert_eq!(&*cols, &wide[..]);
        assert_eq!(cols.spill.capacity(), cap_before);
        assert_eq!(cols.spill.as_ptr(), ptr_before);

        cols.reset_from_slice(&[3, 9]);
        assert_eq!(&*cols, &[3, 9]);
        assert_eq!(cols.spill, [] as [u32; 0]);
        assert_eq!(cols.spill.capacity(), cap_before);
        assert_eq!(cols.spill.as_ptr(), ptr_before);

        cols.clear();
        assert!(cols.is_empty());
        assert_eq!(cols.spill.capacity(), cap_before);
        assert_eq!(cols.spill.as_ptr(), ptr_before);

        // reserve_exact_extra grows beyond current capacity when > 8.
        cols.reserve_exact_extra(4);
        assert_eq!(cols.spill.capacity(), cap_before);
        cols.reserve_exact_extra(64);
        assert!(cols.spill.capacity() >= 64);

        // Inline truncate when already inline.
        cols.reset_from_slice(&[1, 2, 3, 4]);
        cols.truncate(2);
        assert_eq!(&*cols, &[1, 2]);
        let mut iterated = Vec::new();
        for &c in &cols {
            iterated.push(c);
        }
        assert_eq!(iterated, vec![1, 2]);
    }

    #[test]
    fn small_cols_swap_from_scratch_and_from_vec() {
        let mut cols = SmallCols::from_vec(vec![10, 20, 30]);
        assert_eq!(&*cols, &[10, 20, 30]);
        assert_eq!(cols.spill, [] as [u32; 0]);

        let mut scratch = Vec::with_capacity(32);
        scratch.extend_from_slice(&[1, 2, 3, 4, 5]);
        let scratch_ptr = scratch.as_ptr();
        let scratch_cap = scratch.capacity();

        // Inline swap copies into `inline` without taking `scratch`'s buffer.
        cols.swap_from_scratch(&mut scratch);
        assert_eq!(&*cols, &[1, 2, 3, 4, 5]);
        assert_eq!(scratch.as_ptr(), scratch_ptr);
        assert_eq!(scratch.capacity(), scratch_cap);

        // Wide swap transfers `scratch`'s spill buffer to `cols`.
        scratch.clear();
        scratch.extend(0..12);
        cols.swap_from_scratch(&mut scratch);
        assert_eq!(cols.len(), 12);
        assert_eq!(cols.spill.as_ptr(), scratch_ptr);

        // Subsequent inline swap keeps `cols.spill` capacity without touching `scratch`.
        scratch.clear();
        scratch.extend_from_slice(&[7, 8]);
        let cols_cap = cols.spill.capacity();
        cols.swap_from_scratch(&mut scratch);
        assert_eq!(&*cols, &[7, 8]);
        assert_eq!(cols.spill, [] as [u32; 0]);
        assert_eq!(cols.spill.capacity(), cols_cap);
    }

    #[test]
    fn small_words_inline_spill_and_xor_trimming() {
        let mut words = SmallWords::new();
        assert!(words.is_empty());
        assert!(format!("{words:?}").contains("SmallWords"));

        // Inline words (<= 2 words: ordinals 0..128).
        words.set_bit(0);
        words.set_bit(65);
        assert_eq!(words.len(), 2);
        assert_eq!(words.spill, [] as [u64; 0]);
        assert!(words.get_bit(0));
        assert!(words.get_bit(65));
        assert!(!words.get_bit(1));
        assert!(!words.get_bit(200));

        // Spill to 4 words.
        words.set_bit(200);
        assert_eq!(words.len(), 4);
        assert!(words.get_bit(200));
        let cap = words.spill.capacity();
        let ptr = words.spill.as_ptr();

        // No-op empty xor_assign.
        words.xor_assign(&[]);
        assert_eq!(words.len(), 4);

        // XOR cancels word 3 and leaves word 0 non-zero -> returns inline (<= 2)
        // while keeping spill capacity intact.
        let mut rhs = vec![0u64; 4];
        rhs[1] = 1u64 << (65 % 64);
        rhs[3] = 1u64 << (200 % 64);
        words.xor_assign(&rhs);
        assert_eq!(words.len(), 1);
        assert_eq!(&*words, &[1]);
        assert_eq!(words.spill, [] as [u64; 0]);
        assert_eq!(words.spill.capacity(), cap);
        assert_eq!(words.spill.as_ptr(), ptr);

        // Full cancellation from inline drops len to 0.
        words.xor_assign(&[1]);
        assert!(words.is_empty());

        // Grow back into the retained spill buffer without reallocating, then
        // full-cancel from spilled state.
        words.set_bit(200);
        assert_eq!(words.len(), 4);
        assert_eq!(words.spill.capacity(), cap);
        assert_eq!(words.spill.as_ptr(), ptr);

        let full = words.to_vec();
        words.xor_assign(&full);
        assert!(words.is_empty());
        assert_eq!(words.spill, [] as [u64; 0]);
        assert_eq!(words.spill.capacity(), cap);
        assert_eq!(words.spill.as_ptr(), ptr);

        // Grow an already-spilled SmallWords and clear retaining capacity.
        words.set_bit(130);
        words.set_bit(300);
        assert_eq!(words.len(), 5);
        let wide_cap = words.spill.capacity();
        words.clear();
        assert!(words.is_empty());
        assert!(!words.get_bit(300));
        assert_eq!(words.spill.capacity(), wide_cap);

        // Widen via xor_assign from inline to spill.
        words.set_bit(0);
        words.xor_assign(&[1, 0, 4]);
        assert_eq!(&*words, &[0, 0, 4]);
    }

    #[test]
    fn input_store_push_get_checkpoint_and_truncate() {
        let mut store = InputStore::<Gf8>::new();
        assert!(store.is_empty());
        assert_eq!(store.len(), 0);
        assert_eq!(store.max_weight(), 0);
        assert!(format!("{store:?}").contains("InputStore"));

        store.reserve(4);
        let short_support: Vec<u32> = (0..10).map(|i| i * 3).collect();
        store.push_binary(&short_support);
        assert!(!store.is_empty());
        assert_eq!(store.len(), 1);
        assert_eq!(store.max_weight(), 10);

        let r0 = store.row(0);
        let r0_copy = r0;
        assert!(format!("{r0_copy:?}").contains("InputRowRef"));
        assert!(r0.binary);
        assert_eq!(r0.get(9), Elem::<Gf8>::ONE);
        assert_eq!(r0.get(10), Elem::<Gf8>::ZERO);
        assert_eq!(r0.get(99), Elem::<Gf8>::ZERO);

        // Wide field row without zeros (fast path) and > 16 binary search path.
        let wide_support: Vec<u32> = (0..20).map(|i| i * 2).collect();
        let wide_coeffs: Vec<_> = (1u8..=20).map(Elem::<Gf8>::from_raw).collect();
        store.push_field(&wide_support, &wide_coeffs);
        assert_eq!(store.max_weight(), 20);

        let cp = store.checkpoint();

        // Field row with zeros (filtered slow path).
        let mixed_coeffs = [
            Elem::<Gf8>::ZERO,
            Elem::<Gf8>::from_raw(0x11),
            Elem::<Gf8>::ZERO,
            Elem::<Gf8>::from_raw(0x22),
        ];
        store.push_field(&[1, 3, 5, 7], &mixed_coeffs);
        assert_eq!(store.len(), 3);
        let r2 = store.row(2);
        assert!(!r2.binary);
        assert_eq!(r2.cols, &[3, 7]);
        assert_eq!(r2.get(1), Elem::<Gf8>::ZERO);
        assert_eq!(r2.get(3), Elem::<Gf8>::from_raw(0x11));
        assert_eq!(r2.get(5), Elem::<Gf8>::ZERO);
        assert_eq!(r2.get(7), Elem::<Gf8>::from_raw(0x22));

        // Rollback drops row 2 while preserving rows 0 and 1.
        store.truncate(cp);
        assert_eq!(store.len(), 2);
        let r1 = store.row(1);
        assert_eq!(r1.get(0), Elem::<Gf8>::from_raw(1));
        assert_eq!(r1.get(38), Elem::<Gf8>::from_raw(20));
        assert_eq!(r1.get(39), Elem::<Gf8>::ZERO);
    }

    #[test]
    fn row_freeze_from_list_and_eliminate_singleton() {
        let mut row = Row::<Gf8>::binary((0..12).collect());
        assert_eq!(row.weight(), 12);
        assert!(format!("{row:?}").contains("Row"));

        let mut ordinals = vec![NOT_FROZEN; 12];
        ordinals[2] = 0;
        ordinals[5] = 1;
        ordinals[9] = 130; // spills SmallWords past 2 words
        ordinals[11] = 131;

        let moved = row.freeze_from_list(&ordinals);
        assert_eq!(moved, 4);
        // Active weight dropped to 8 -> cols compacted back inline.
        assert_eq!(&*row.cols, &[0, 1, 3, 4, 6, 7, 8, 10]);
        assert_eq!(row.get(9, 130), Elem::<Gf8>::ONE);
        assert_eq!(row.get(10, NOT_FROZEN), Elem::<Gf8>::ONE);
        assert_eq!(row.get(2, NOT_FROZEN), Elem::<Gf8>::ZERO);
        assert!(row.contains_in_list(6));
        assert!(!row.contains_in_list(9));

        let mut seen_ordinals = Vec::new();
        row.for_each_frozen_ordinal(|ord| seen_ordinals.push(ord));
        assert_eq!(seen_ordinals, vec![0, 1, 130, 131]);

        // eliminate_singleton on short row (<= 16): miss then hit.
        let src_frozen = [1u64, 0, 1u64 << (130 % 64)];
        assert!(!row.eliminate_singleton(99, &src_frozen));
        assert!(row.eliminate_singleton(4, &src_frozen));
        assert_eq!(&*row.cols, &[0, 1, 3, 6, 7, 8, 10]);
        // Ordinal 0 and 130 cancelled, leaving 1 and 131.
        assert_eq!(row.get(2, 0), Elem::<Gf8>::ZERO);
        assert_eq!(row.get(5, 1), Elem::<Gf8>::ONE);
        assert_eq!(row.get(9, 130), Elem::<Gf8>::ZERO);
        assert_eq!(row.get(11, 131), Elem::<Gf8>::ONE);

        // eliminate_singleton on long row (> 16).
        let mut long_row = Row::<Gf8>::binary((0..20).collect());
        assert!(!long_row.eliminate_singleton(25, &[0b1]));
        assert!(long_row.eliminate_singleton(18, &[0b101]));
        assert_eq!(long_row.weight(), 19);
        assert!(!long_row.contains_in_list(18));
        assert_eq!(long_row.get(0, 0), Elem::<Gf8>::ONE);
    }

    #[test]
    fn row_reset_materialize_and_axpy_steady_state() {
        let mut store = InputStore::<Gf8>::new();
        store.push_binary(&[0, 2, 4, 6, 8, 10, 12, 14, 16, 18]);
        let c5 = Elem::<Gf8>::from_raw(0x05);
        let c9 = Elem::<Gf8>::from_raw(0x09);
        store.push_field(&[1, 3], &[c5, c9]);

        let mut work = Row::<Gf8>::empty();
        work.reserve_like_input(store.row(0));
        work.reserve_like_input(store.row(1));
        assert!(work.cols.spill.capacity() >= 10);
        assert!(work.coeffs.capacity() >= 2);
        work.reset_from_input(store.row(0));
        assert_eq!(work.weight(), 10);
        assert!(work.binary);

        work.reset_from_input(store.row(1));
        assert_eq!(work.weight(), 2);
        assert!(!work.binary);
        assert_eq!(work.get(3, NOT_FROZEN), Elem::<Gf8>::from_raw(0x09));
        assert_eq!(work.get(4, NOT_FROZEN), Elem::<Gf8>::ZERO);

        // Binary axpy_xor_parts through MergeScratch, exercising > 8 and <= 8.
        let mut scratch = MergeScratch::<Gf8>::new();
        let mut added = Vec::new();
        work.reset_from_input(store.row(0));
        let mut ordinals = vec![NOT_FROZEN; 20];
        ordinals[16] = 0;
        ordinals[18] = 1;
        work.freeze_from_list(&ordinals);
        let active = work.axpy_xor_parts(
            &[1, 2, 3, 5, 7, 9, 11],
            &[0b10],
            &mut scratch,
            |c| added.push(c),
            |c| c < 15,
        );
        // Active cols: [0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14] -> 13 cols.
        assert_eq!(active, 13);
        assert_eq!(added, vec![1, 3, 5, 7, 9, 11]);
        assert!(work.cols.len() > SmallCols::INLINE_COLS);

        // Merge back down to <= 8 without losing scratch capacity.
        let scratch_cap = scratch.cols.capacity();
        let active_small = work.axpy_xor_parts(
            &[3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
            &[],
            &mut scratch,
            |_| {},
            |_| true,
        );
        assert_eq!(active_small, 3);
        assert_eq!(&*work.cols, &[0, 1, 14]);
        assert_eq!(scratch.cols.capacity(), scratch_cap);

        // Materialize packed row into widened field row.
        let mut frozen_cols = vec![0u32; 2];
        frozen_cols[0] = 16;
        frozen_cols[1] = 18;
        assert!(work.materialize(&frozen_cols));
        assert!(!work.materialize(&frozen_cols));
        assert_eq!(&*work.cols, &[0, 1, 14, 16]);
        let mut entries = Vec::new();
        work.for_each_entry(&frozen_cols, |c, v| entries.push((c, v)));
        assert_eq!(
            entries,
            vec![
                (0, Elem::<Gf8>::ONE),
                (1, Elem::<Gf8>::ONE),
                (14, Elem::<Gf8>::ONE),
                (16, Elem::<Gf8>::ONE),
            ]
        );

        // Binary row for_each_entry check.
        let mut bin = Row::<Gf8>::binary(vec![0, 1]);
        bin.frozen.set_bit(0);
        let mut bin_entries = Vec::new();
        bin.for_each_entry(&frozen_cols, |c, v| bin_entries.push((c, v)));
        assert_eq!(
            bin_entries,
            vec![
                (0, Elem::<Gf8>::ONE),
                (1, Elem::<Gf8>::ONE),
                (16, Elem::<Gf8>::ONE),
            ]
        );
    }

    #[test]
    fn row_axpy_coeffs_slices_steady_state() {
        let mut scratch = MergeScratch::<Gf8>::new();
        // axpy_coeffs_slices: out-of-place merge (both binary and field src),
        // then in-place contains_all compaction dropping back <= 8.
        let mut widened = Row::<Gf8>::field(
            vec![0, 2, 4, 6, 8, 10, 12, 14, 16],
            vec![Elem::<Gf8>::ONE; 9],
        );
        let mut added_field = Vec::new();
        let (_, w) = widened.axpy_coeffs_slices(
            Elem::<Gf8>::from_raw(0x03),
            &[0, 1, 18],
            &[],
            true,
            &mut scratch,
            |c| added_field.push(c),
            |_| true,
        );
        assert_eq!(w, 11);
        assert_eq!(added_field, vec![1, 18]);

        // In-place contains_all canceling 4 entries (11 -> 7, returns inline).
        let factor = Elem::<Gf8>::ONE;
        let (_, w2) = widened.axpy_coeffs_slices(
            factor,
            &[2, 4, 6, 8],
            &[Elem::<Gf8>::ONE; 4],
            false,
            &mut scratch,
            |_| {},
            |_| true,
        );
        assert_eq!(w2, 7);
        assert_eq!(&*widened.cols, &[0, 1, 10, 12, 14, 16, 18]);

        // Out-of-place merge with field source where one overlapping entry cancels.
        let (_, w3) = widened.axpy_coeffs_slices(
            Elem::<Gf8>::ONE,
            &[1, 3],
            &[Elem::<Gf8>::from_raw(0x03), Elem::<Gf8>::from_raw(0x07)],
            false,
            &mut scratch,
            |_| {},
            |_| true,
        );
        assert_eq!(w3, 7);
        assert_eq!(widened.get(1, NOT_FROZEN), Elem::<Gf8>::ZERO);
        assert_eq!(widened.get(3, NOT_FROZEN), Elem::<Gf8>::from_raw(0x07));

        // In-place contains_all with binary source cancels col 0.
        let (_, w4) = widened.axpy_coeffs_slices(
            Elem::<Gf8>::from_raw(0x02),
            &[0],
            &[],
            true,
            &mut scratch,
            |_| {},
            |_| true,
        );
        assert_eq!(w4, 6);
        assert_eq!(widened.get(0, NOT_FROZEN), Elem::<Gf8>::ZERO);
    }
}
