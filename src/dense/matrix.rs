//! The owning dense container [`Matrix<F>`] and its borrow views.
//!
//! Rows are stored contiguously in one buffer, `pitch` bytes apart, with the
//! base [`ALIGN`]-aligned and every padding byte zero (the layout invariants
//! in [`crate::dense`]). A logical-to-physical row map rides beside
//! the buffer: exchanging rows is an index operation on the map, and the data
//! does not move unless contiguous physical rows are required — then it moves
//! once, through [`Matrix::compact_rows`].
//!
//! [`ViewMut`] is a cheap mutable re-borrow of the same state. It is supplied
//! only as the callback argument of [`Ple::redecompose`](crate::dense::Ple::redecompose)
//! or [`Ple::redecompose_rect_with`](crate::dense::Ple::redecompose_rect_with);
//! callers cannot construct one directly.

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::fmt;
use core::marker::PhantomData;

use fgf::{Elem, FieldBuffer};

use crate::CapacityError;
use crate::dense::layout::{aligned_zeroed, pitch_for};
use crate::dense::{Perm, invert_in_place};

/// Byte alignment of a matrix base and row pitch: one AVX2/GFNI lane.
pub const ALIGN: usize = 32;

/// A dense, row-major matrix over an `fgf` field, owning its storage.
///
/// Element `(r, c)` lives at `map[r] * pitch + c * F::BYTES` of the buffer,
/// little-endian. The invariants of [`crate::dense`] hold from
/// construction through every mutating operation.
///
/// Stored lanes are not required to be canonical: byte ingress accepts every
/// lane `F`'s decoder accepts, and `fgf`'s zero and unit shortcuts can carry
/// such bytes into results. Every algebraic decision, and `==`, compares
/// decoded values. Callers that need canonical bytes normalize them at their
/// own format boundary.
pub struct Matrix<F: FieldBuffer> {
    buf: Box<[u8]>,
    /// Offset of the first aligned byte within `buf`.
    off: usize,
    rows: usize,
    cols: usize,
    /// Bytes per row: a multiple of [`ALIGN`] and at least `cols * F::BYTES`.
    pitch: usize,
    /// Logical-to-physical row indirection; the data never moves for a row
    /// exchange, this map does.
    map: Vec<usize>,
    /// Conservative hint: when `true`, `map[r] == r` for every `0 <= r < rows`.
    identity_map: bool,
    field: PhantomData<F>,
}

impl<F: FieldBuffer> Matrix<F> {
    /// Validates the geometry and returns `(cols_bytes, pitch)`.
    ///
    /// Rejects every shape whose backing region, indirect row map, or
    /// alignment slack could not be addressed as a single slice.
    pub(crate) fn geometry(rows: usize, cols: usize) -> Result<(usize, usize), CapacityError> {
        let capacity = || CapacityError { rows, cols };
        let map_bytes = rows
            .checked_mul(core::mem::size_of::<usize>())
            .ok_or_else(capacity)?;
        if map_bytes > isize::MAX as usize {
            return Err(capacity());
        }
        let cols_bytes = cols.checked_mul(F::BYTES).ok_or_else(capacity)?;
        let pitch = pitch_for(cols_bytes).ok_or_else(capacity)?;
        if pitch > isize::MAX as usize {
            return Err(capacity());
        }
        let region_bytes = rows
            .checked_mul(pitch)
            .and_then(|n| n.checked_add(ALIGN - 1))
            .is_some_and(|n| isize::try_from(n).is_ok());
        if !region_bytes {
            return Err(capacity());
        }
        Ok((cols_bytes, pitch))
    }

    /// Creates a `rows` by `cols` matrix of zeros.
    ///
    /// # Errors
    ///
    /// [`CapacityError`] if the geometry cannot be represented.
    pub fn zeros(rows: usize, cols: usize) -> Result<Self, CapacityError> {
        let (_, pitch) = Self::geometry(rows, cols)?;
        let (buf, off) = aligned_zeroed(rows * pitch);
        Ok(Self {
            buf,
            off,
            rows,
            cols,
            pitch,
            map: (0..rows).collect(),
            identity_map: true,
            field: PhantomData,
        })
    }

    /// Creates the `n` by `n` identity matrix.
    ///
    /// # Errors
    ///
    /// [`CapacityError`] if the geometry cannot be represented.
    pub fn identity(n: usize) -> Result<Self, CapacityError> {
        let mut m = Self::zeros(n, n)?;
        for i in 0..n {
            m.set(i, i, Elem::<F>::ONE);
        }
        Ok(m)
    }

    /// Creates a matrix from packed row-major data: `rows * cols` elements,
    /// little-endian, `rows * cols * F::BYTES` bytes in total. Lanes are
    /// copied as given; noncanonical aliases are accepted and keep their
    /// bytes.
    ///
    /// # Errors
    ///
    /// [`CapacityError`] if the geometry cannot be represented.
    ///
    /// # Panics
    ///
    /// Panics unless `data.len()` is exactly `rows * cols * F::BYTES`.
    #[track_caller]
    pub fn from_rows(rows: usize, cols: usize, data: &[u8]) -> Result<Self, CapacityError> {
        let expected = rows.checked_mul(cols).and_then(|n| n.checked_mul(F::BYTES));
        assert!(
            expected == Some(data.len()),
            "Matrix::from_rows: data length {} does not match shape ({}, {}) with {}-byte elements",
            data.len(),
            rows,
            cols,
            F::BYTES
        );
        let mut m = Self::zeros(rows, cols)?;
        let cols_bytes = m.live_bytes();
        for r in 0..rows {
            m.row_mut(r)
                .copy_from_slice(&data[r * cols_bytes..(r + 1) * cols_bytes]);
        }
        Ok(m)
    }

    /// Number of rows.
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// Number of columns.
    #[must_use]
    pub const fn cols(&self) -> usize {
        self.cols
    }

    /// Bytes per row: a multiple of [`ALIGN`] and at least `cols * F::BYTES`.
    #[must_use]
    pub const fn pitch(&self) -> usize {
        self.pitch
    }

    /// Returns `true` if the matrix is square.
    #[must_use]
    pub const fn is_square(&self) -> bool {
        self.rows == self.cols
    }

    /// The aligned, pitched physical backing region, `rows * pitch` bytes.
    pub(crate) fn region(&self) -> &[u8] {
        &self.buf[self.off..self.off + self.rows * self.pitch]
    }

    /// The mutable aligned, pitched physical backing region.
    pub(crate) fn region_mut(&mut self) -> &mut [u8] {
        &mut self.buf[self.off..self.off + self.rows * self.pitch]
    }

    /// Live bytes of a physical row: padding excluded.
    pub(crate) fn live_bytes(&self) -> usize {
        self.cols * F::BYTES
    }

    /// Whether the logical-to-physical row map is known to be the identity.
    #[inline]
    pub(crate) const fn is_identity_map(&self) -> bool {
        self.identity_map
    }

    /// Whether every logical row's byte offset in [`Self::region`] (and
    /// [`Self::pitch`]) fits in `u32`.
    #[inline]
    pub(crate) fn row_offsets_fit_u32(&self) -> bool {
        self.rows == 0
            || (u32::try_from(self.pitch).is_ok()
                && u32::try_from((self.rows - 1) * self.pitch).is_ok())
    }

    /// Physical row index of logical row `r`.
    #[inline]
    fn phys_row(&self, r: usize) -> usize {
        if self.identity_map { r } else { self.map[r] }
    }

    /// Byte offset of logical row `r` inside [`Self::region`].
    ///
    /// For callers that resolve many rows through an index table of their
    /// own: one table build replaces a row-map lookup and a multiply per
    /// access.
    ///
    /// # Panics
    ///
    /// Panics if `r` is out of bounds.
    #[track_caller]
    pub(crate) fn row_offset(&self, r: usize) -> usize {
        assert!(
            r < self.rows,
            "Matrix::row_offset: row {r} out of bounds for {} rows",
            self.rows
        );
        self.phys_row(r) * self.pitch
    }

    /// The element at `(row, col)`, decoded from its little-endian bytes.
    ///
    /// # Panics
    ///
    /// Panics if either index is out of bounds.
    #[must_use]
    #[track_caller]
    pub fn get(&self, row: usize, col: usize) -> Elem<F> {
        assert!(
            row < self.rows && col < self.cols,
            "Matrix::get: index ({row}, {col}) out of bounds for {}x{}",
            self.rows,
            self.cols
        );
        let start = self.phys_row(row) * self.pitch + col * F::BYTES;
        F::decode(&self.region()[start..start + F::BYTES])
    }

    /// Sets the element at `(row, col)`.
    ///
    /// # Panics
    ///
    /// Panics if either index is out of bounds.
    #[track_caller]
    pub fn set(&mut self, row: usize, col: usize, value: Elem<F>) {
        assert!(
            row < self.rows && col < self.cols,
            "Matrix::set: index ({row}, {col}) out of bounds for {}x{}",
            self.rows,
            self.cols
        );
        let start = self.phys_row(row) * self.pitch + col * F::BYTES;
        F::encode(&mut self.region_mut()[start..start + F::BYTES], value);
    }

    /// Borrows logical row `r`: the `cols * F::BYTES` live bytes. Padding is
    /// unreachable through this slice, which is how it stays zero.
    ///
    /// # Panics
    ///
    /// Panics if `r` is out of bounds.
    #[must_use]
    #[track_caller]
    pub fn row(&self, r: usize) -> &[u8] {
        assert!(
            r < self.rows,
            "Matrix::row: row {r} out of bounds for {} rows",
            self.rows
        );
        let start = self.phys_row(r) * self.pitch;
        &self.region()[start..start + self.live_bytes()]
    }

    /// Mutably borrows logical row `r`'s live bytes. Any lane `F`'s decoder
    /// accepts may be written.
    ///
    /// # Panics
    ///
    /// Panics if `r` is out of bounds.
    #[must_use]
    #[track_caller]
    pub fn row_mut(&mut self, r: usize) -> &mut [u8] {
        assert!(
            r < self.rows,
            "Matrix::row_mut: row {r} out of bounds for {} rows",
            self.rows
        );
        let start = self.phys_row(r) * self.pitch;
        let live = self.live_bytes();
        &mut self.region_mut()[start..start + live]
    }

    /// Exchanges logical rows `a` and `b`. A no-op when they are the same
    /// row. This is an index operation on the row map: the data does not
    /// move.
    ///
    /// # Panics
    ///
    /// Panics if either index is out of bounds.
    #[track_caller]
    pub fn swap_rows(&mut self, a: usize, b: usize) {
        assert!(
            a < self.rows && b < self.rows,
            "Matrix::swap_rows: rows ({a}, {b}) out of bounds for {} rows",
            self.rows
        );
        if a != b {
            self.map.swap(a, b);
            self.identity_map = false;
        }
    }

    /// Applies `p` to the row order: afterwards, logical row `r` is what was
    /// logical row `p`'s image of `r` before. An index operation on the row
    /// map; the data does not move.
    ///
    /// # Panics
    ///
    /// Panics unless `p` acts on exactly `rows()` positions. The matrix is
    /// left unchanged in that case.
    #[track_caller]
    pub fn apply_row_perm(&mut self, p: &Perm) {
        assert!(
            p.len() == self.rows,
            "Matrix::apply_row_perm: permutation length {} does not match {} rows",
            p.len(),
            self.rows
        );
        p.apply(&mut self.map);
        self.identity_map = false;
    }

    /// Applies the inverse of `p` to the row order, without moving row data.
    ///
    /// # Panics
    ///
    /// Panics unless `p` acts on exactly `rows()` positions. The matrix is
    /// left unchanged in that case.
    #[track_caller]
    pub fn apply_row_perm_inv(&mut self, p: &Perm) {
        assert!(
            p.len() == self.rows,
            "Matrix::apply_row_perm_inv: permutation length {} does not match {} rows",
            p.len(),
            self.rows
        );
        p.apply_inv(&mut self.map);
        self.identity_map = false;
    }

    /// Physically reorders the rows to match the logical order and resets
    /// the row map to the identity. This is the one place row data moves;
    /// every permuting operation before it was an index edit.
    ///
    /// Allocation-free: the map is inverted in place (high-bit tagging —
    /// row counts are far below `usize::MAX / 2` by geometry), then the
    /// inverse drives the standard in-place scatter, whose side effect is to
    /// leave the map as the identity.
    pub fn compact_rows(&mut self) {
        if self.identity_map {
            return;
        }
        let n = self.rows;
        invert_in_place(&mut self.map);
        for i in 0..n {
            while self.map[i] != i {
                let j = self.map[i];
                self.swap_pitched_rows(i, j);
                self.map.swap(i, j);
            }
        }
        self.identity_map = true;
    }

    /// Overwrites `dst` with the field sum of the logical rows indexed by
    /// `rows`: `dst = sum_{r in rows} self.row(r)`.
    ///
    /// `dst` must hold one live row (`self.cols() * F::BYTES` bytes). When
    /// `rows` is empty, `dst` is filled with zero bytes. Repeated indices in
    /// `rows` are valid and contribute once per occurrence.
    ///
    /// # Panics
    ///
    /// Panics if `dst.len()` is not `self.cols() * F::BYTES` or if any index
    /// in `rows` is out of bounds (`>= self.rows()`). All checks run before
    /// any byte of `dst` is written.
    #[track_caller]
    pub fn gather_rows_into(&self, rows: &[u32], dst: &mut [u8]) {
        self.check_gather_args("Matrix::gather_rows_into", rows, dst);
        if rows.is_empty() {
            dst.fill(0);
            return;
        }
        dst.copy_from_slice(self.row(rows[0] as usize));
        self.gather_rows_add_unchecked(&rows[1..], dst);
    }

    /// Accumulates the field sum of the logical rows indexed by `rows` into
    /// `dst`: `dst += sum_{r in rows} self.row(r)`.
    ///
    /// `dst` must hold one live row (`self.cols() * F::BYTES` bytes). When
    /// `rows` is empty, `dst` is left unchanged. Repeated indices in `rows`
    /// are valid and contribute once per occurrence.
    ///
    /// # Panics
    ///
    /// Panics if `dst.len()` is not `self.cols() * F::BYTES` or if any index
    /// in `rows` is out of bounds (`>= self.rows()`). All checks run before
    /// any byte of `dst` is written.
    #[track_caller]
    pub fn gather_rows_add(&self, rows: &[u32], dst: &mut [u8]) {
        self.check_gather_args("Matrix::gather_rows_add", rows, dst);
        self.gather_rows_add_unchecked(rows, dst);
    }

    #[track_caller]
    fn check_gather_args(&self, op: &str, rows: &[u32], dst: &[u8]) {
        assert_eq!(
            dst.len(),
            self.live_bytes(),
            "{op}: destination has {} bytes, expected {}",
            dst.len(),
            self.live_bytes()
        );
        for &r in rows {
            assert!(
                (r as usize) < self.rows,
                "{op}: row {r} out of bounds for {} rows",
                self.rows
            );
        }
    }

    fn gather_rows_add_unchecked(&self, rows: &[u32], dst: &mut [u8]) {
        if rows.is_empty() || self.live_bytes() == 0 {
            return;
        }
        for chunk in rows.chunks(32) {
            if let &[r] = chunk {
                fgf::ops::add_assign::<F>(dst, self.row(r as usize));
                continue;
            }
            let mut offsets = [0u32; 32];
            let mut all_fit = true;
            for (slot, &r) in offsets.iter_mut().zip(chunk) {
                if let Ok(offset) = u32::try_from(self.row_offset(r as usize)) {
                    *slot = offset;
                } else {
                    all_fit = false;
                    break;
                }
            }
            if all_fit {
                fgf::ops::add_gather_offsets::<F>(dst, &offsets[..chunk.len()], self.region());
            } else {
                for &r in chunk {
                    fgf::ops::add_assign::<F>(dst, self.row(r as usize));
                }
            }
        }
    }

    /// Disjoint mutable borrows of the live regions of logical rows `a` and
    /// `b`, returned in argument order.
    ///
    /// # Panics
    ///
    /// Panics if `a == b` or either is out of bounds.
    #[track_caller]
    pub(crate) fn two_live_rows(&mut self, a: usize, b: usize) -> (&mut [u8], &mut [u8]) {
        assert!(a != b, "two_live_rows: rows ({a}, {b}) must differ");
        assert!(
            a < self.rows && b < self.rows,
            "two_live_rows: rows ({a}, {b}) out of bounds for {} rows",
            self.rows
        );
        let (pa, pb) = (self.phys_row(a), self.phys_row(b));
        let (lo, hi) = if pa < pb { (pa, pb) } else { (pb, pa) };
        let pitch = self.pitch;
        let live = self.live_bytes();
        let region = self.region_mut();
        let (head, tail) = region.split_at_mut(hi * pitch);
        let row_lo = &mut head[lo * pitch..lo * pitch + live];
        let row_hi = &mut tail[..live];
        if pa < pb {
            (row_lo, row_hi)
        } else {
            (row_hi, row_lo)
        }
    }

    /// Exchanges columns `c0` and `c1` in place. Unlike rows, columns have no
    /// indirection: the data moves, one element swap per row.
    ///
    /// # Panics
    ///
    /// Panics if either column is out of bounds.
    #[track_caller]
    pub(crate) fn swap_cols(&mut self, c0: usize, c1: usize) {
        assert!(
            c0 < self.cols && c1 < self.cols,
            "swap_cols: columns ({c0}, {c1}) out of bounds for {} columns",
            self.cols
        );
        if c0 == c1 {
            return;
        }
        let (b0, b1) = (c0 * F::BYTES, c1 * F::BYTES);
        let pitch = self.pitch;
        let region = self.region_mut();
        for row in region.chunks_exact_mut(pitch) {
            for w in 0..F::BYTES {
                row.swap(b0 + w, b1 + w);
            }
        }
    }

    /// Undoes a column permutation recorded as a swap list: applies the
    /// swaps in reverse order. The inverse of applying `q` to the columns.
    pub(crate) fn apply_col_perm_inv(&mut self, q: &Perm) {
        for (i, &j) in q.swaps().iter().enumerate().rev() {
            if i != j {
                self.swap_cols(i, j);
            }
        }
    }

    /// Exchanges the full pitched storage of physical rows `a` and `b`,
    /// padding included (both are zero there, and stay zero).
    fn swap_pitched_rows(&mut self, a: usize, b: usize) {
        if a == b {
            return;
        }
        let (lo, hi) = if a < b { (a, b) } else { (b, a) };
        let pitch = self.pitch;
        let region = self.region_mut();
        let (head, tail) = region.split_at_mut(hi * pitch);
        head[lo * pitch..(lo + 1) * pitch].swap_with_slice(&mut tail[..pitch]);
    }

    /// Borrows the whole matrix as a mutable view for the decomposition
    /// that owns it.
    #[must_use]
    pub(crate) fn as_view_mut(&mut self) -> ViewMut<'_, F> {
        let (rows, cols) = (self.rows, self.cols);
        self.as_rect_view_mut(rows, cols)
    }

    /// Borrows the top-left `rows × cols` logical submatrix as a mutable view
    /// for the decomposition that owns it.
    #[must_use]
    pub(crate) fn as_rect_view_mut(&mut self, rows: usize, cols: usize) -> ViewMut<'_, F> {
        debug_assert!(rows <= self.rows && cols <= self.cols);
        // Destructure for disjoint field borrows: expose the full physical
        // backing region because `map[..rows]` can reference any physical row
        // in `0..self.rows` after prior row swaps.
        let Self {
            buf,
            off,
            rows: backing_rows,
            pitch,
            map,
            ..
        } = self;
        ViewMut {
            data: &mut buf[*off..*off + *backing_rows * *pitch],
            map: &mut map[..rows],
            rows,
            cols,
            pitch: *pitch,
            field: PhantomData,
        }
    }
}

impl<F: FieldBuffer> Clone for Matrix<F> {
    fn clone(&self) -> Self {
        // The clone gets its own allocation, whose base alignment differs in
        // general; re-align rather than copy the offset.
        let total = self.rows * self.pitch;
        let (mut buf, off) = aligned_zeroed(total);
        buf[off..off + total].copy_from_slice(self.region());
        Self {
            buf,
            off,
            rows: self.rows,
            cols: self.cols,
            pitch: self.pitch,
            map: self.map.clone(),
            identity_map: self.identity_map,
            field: PhantomData,
        }
    }
}

impl<F: FieldBuffer> PartialEq for Matrix<F> {
    /// Logical content equality: shape and element values in logical row
    /// order. Lanes compare by decoded value, so a noncanonical alias equals
    /// the canonical element it names. Physical arrangement (row map,
    /// padding, allocation offset) is incidental and not compared.
    fn eq(&self, other: &Self) -> bool {
        self.rows == other.rows
            && self.cols == other.cols
            && (0..self.rows).all(|r| fgf::ops::is_equal::<F>(self.row(r), other.row(r)))
    }
}

impl<F: FieldBuffer> Eq for Matrix<F> {}

impl<F: FieldBuffer> fmt::Debug for Matrix<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Matrix")
            .field("field", &F::NAME)
            .field("rows", &self.rows)
            .field("cols", &self.cols)
            .field("pitch", &self.pitch)
            .finish_non_exhaustive()
    }
}

/// Physical-layout inspection, reached through the `internals` facade.
#[allow(dead_code)]
impl<F: FieldBuffer> Matrix<F> {
    /// Address of the first byte of the physical backing region. A multiple
    /// of [`ALIGN`] by construction.
    pub(crate) fn base_addr(&self) -> usize {
        self.region().as_ptr() as usize
    }

    /// The physical row logical row `r` currently maps to.
    ///
    /// # Panics
    ///
    /// Panics if `r` is out of bounds.
    #[track_caller]
    pub(crate) fn physical_row_index(&self, r: usize) -> usize {
        assert!(
            r < self.rows,
            "Matrix::physical_row_index: row {r} out of bounds for {} rows",
            self.rows
        );
        self.map[r]
    }

    /// The whole physical backing region, padding included: `rows * pitch`
    /// bytes, laid out as physical rows of `pitch` bytes.
    pub(crate) fn pitched_buffer(&self) -> &[u8] {
        self.region()
    }
}

/// A mutable borrow of a [`Matrix`]'s rows.
///
/// A `ViewMut` is obtained solely as the callback argument of
/// [`Ple::redecompose`](crate::dense::Ple::redecompose) or
/// [`Ple::redecompose_rect_with`](crate::dense::Ple::redecompose_rect_with);
/// the crate exposes no constructor, so a caller never holds one outside that
/// closure.
pub struct ViewMut<'a, F: FieldBuffer> {
    data: &'a mut [u8],
    map: &'a mut [usize],
    rows: usize,
    cols: usize,
    pitch: usize,
    field: PhantomData<F>,
}

impl<F: FieldBuffer> ViewMut<'_, F> {
    /// Number of rows.
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// Number of columns.
    #[must_use]
    pub const fn cols(&self) -> usize {
        self.cols
    }

    /// The element at `(row, col)`.
    ///
    /// # Panics
    ///
    /// Panics if either index is out of bounds.
    #[must_use]
    #[track_caller]
    pub fn get(&self, row: usize, col: usize) -> Elem<F> {
        assert!(
            row < self.rows && col < self.cols,
            "ViewMut::get: index ({row}, {col}) out of bounds for {}x{}",
            self.rows,
            self.cols
        );
        let start = self.map[row] * self.pitch + col * F::BYTES;
        F::decode(&self.data[start..start + F::BYTES])
    }

    /// Sets the element at `(row, col)`.
    ///
    /// # Panics
    ///
    /// Panics if either index is out of bounds.
    #[track_caller]
    pub fn set(&mut self, row: usize, col: usize, value: Elem<F>) {
        assert!(
            row < self.rows && col < self.cols,
            "ViewMut::set: index ({row}, {col}) out of bounds for {}x{}",
            self.rows,
            self.cols
        );
        let start = self.map[row] * self.pitch + col * F::BYTES;
        F::encode(&mut self.data[start..start + F::BYTES], value);
    }

    /// Borrows logical row `r`'s live bytes.
    ///
    /// # Panics
    ///
    /// Panics if `r` is out of bounds.
    #[must_use]
    #[track_caller]
    pub fn row(&self, r: usize) -> &[u8] {
        assert!(
            r < self.rows,
            "ViewMut::row: row {r} out of bounds for {} rows",
            self.rows
        );
        let start = self.map[r] * self.pitch;
        &self.data[start..start + self.cols * F::BYTES]
    }

    /// Mutably borrows logical row `r`'s live bytes.
    ///
    /// # Panics
    ///
    /// Panics if `r` is out of bounds.
    #[must_use]
    #[track_caller]
    pub fn row_mut(&mut self, r: usize) -> &mut [u8] {
        assert!(
            r < self.rows,
            "ViewMut::row_mut: row {r} out of bounds for {} rows",
            self.rows
        );
        let start = self.map[r] * self.pitch;
        let live = self.cols * F::BYTES;
        &mut self.data[start..start + live]
    }
}

impl<F: FieldBuffer> fmt::Debug for ViewMut<'_, F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ViewMut")
            .field("field", &F::NAME)
            .field("rows", &self.rows)
            .field("cols", &self.cols)
            .field("pitch", &self.pitch)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;
    use alloc::vec::Vec;

    use fgf::binary::{Polynomial, RS};
    use fgf::prime::{Mersenne31, Residue};
    use fgf::{Elem, FieldBuffer, FieldElem, FiniteField};

    use super::Matrix;

    type Gf8Rs = FiniteField<2, 8, Polynomial<RS>>;
    type Residue8 = FiniteField<251, 1, Residue>;

    fn next_u64(state: &mut u64) -> u64 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        *state >> 33
    }

    fn build_gf8(rows: usize, cols: usize, seed: u64) -> Matrix<Gf8Rs> {
        let mut m = Matrix::<Gf8Rs>::zeros(rows, cols).unwrap();
        let mut state = seed | 1;
        for r in 0..rows {
            for c in 0..cols {
                let byte = next_u64(&mut state) as u8;
                m.set(r, c, Elem::<Gf8Rs>::from_raw(byte));
            }
        }
        m
    }

    fn build_m31(rows: usize, cols: usize, seed: u64) -> Matrix<Mersenne31> {
        let mut m = Matrix::<Mersenne31>::zeros(rows, cols).unwrap();
        let mut state = seed | 1;
        for r in 0..rows {
            for c in 0..cols {
                let val = if (r + c).is_multiple_of(17) {
                    0x7FFF_FFFE - ((r + c) as u32 % 7)
                } else {
                    next_u64(&mut state) as u32
                };
                m.set(r, c, Elem::<Mersenne31>::from_raw(val));
            }
        }
        m
    }

    fn build_residue8(rows: usize, cols: usize, seed: u64) -> Matrix<Residue8> {
        let mut m = Matrix::<Residue8>::zeros(rows, cols).unwrap();
        let mut state = seed | 1;
        for r in 0..rows {
            for c in 0..cols {
                let val = next_u64(&mut state);
                m.set(r, c, Elem::<Residue8>::from_raw(val));
            }
        }
        m
    }

    fn scalar_gather_ref<F: FieldBuffer>(
        m: &Matrix<F>,
        rows: &[u32],
        init: Option<&[u8]>,
    ) -> Vec<u8> {
        let mut expected = vec![0u8; m.live_bytes()];
        for c in 0..m.cols() {
            let start = c * F::BYTES;
            let end = start + F::BYTES;
            let mut acc = match init {
                Some(bytes) => F::decode(&bytes[start..end]),
                None => Elem::<F>::ZERO,
            };
            for &r in rows {
                acc = acc.add(m.get(r as usize, c));
            }
            F::encode(&mut expected[start..end], acc);
        }
        expected
    }

    fn verify_gather_cases<F: FieldBuffer>(m: &Matrix<F>, init_row: &[u8]) {
        assert_eq!(init_row.len(), m.live_bytes());
        assert!(m.rows() > 0);

        let n = m.rows();
        let row_32: Vec<u32> = (0_usize..32).map(|i| (i % n) as u32).collect();
        let row_33: Vec<u32> = (0_usize..33).map(|i| (i % n) as u32).collect();
        let row_34: Vec<u32> = (0_usize..34).map(|i| (i % n) as u32).collect();
        let row_35: Vec<u32> = (0_usize..35).map(|i| (i % n) as u32).collect();
        let row_70: Vec<u32> = (0_usize..70).map(|i| ((i * 13 + 5) % n) as u32).collect();

        let single_last = [(n - 1) as u32];
        let pair = [0, (1 % n) as u32];
        let repeated = [(1 % n) as u32, (1 % n) as u32, (2 % n) as u32];
        let quad_repeat = [0, 0, 0, 0];

        let cases: [&[u32]; 11] = [
            &[],
            &[0],
            &single_last,
            &pair,
            &repeated,
            &quad_repeat,
            &row_32,
            &row_33,
            &row_34,
            &row_35,
            &row_70,
        ];

        for rows in cases {
            let expected_into = scalar_gather_ref(m, rows, None);
            let mut dst_into = vec![0xA5u8; m.live_bytes()];
            m.gather_rows_into(rows, &mut dst_into);
            if rows.is_empty() {
                assert!(dst_into.iter().all(|&b| b == 0));
            }
            assert!(
                fgf::ops::is_equal::<F>(&dst_into, &expected_into),
                "gather_rows_into mismatch for len={} cols={}",
                rows.len(),
                m.cols()
            );

            let expected_add = scalar_gather_ref(m, rows, Some(init_row));
            let mut dst_add = init_row.to_vec();
            m.gather_rows_add(rows, &mut dst_add);
            if rows.is_empty() {
                assert_eq!(dst_add, init_row);
            }
            assert!(
                fgf::ops::is_equal::<F>(&dst_add, &expected_add),
                "gather_rows_add mismatch for len={} cols={}",
                rows.len(),
                m.cols()
            );
        }
    }

    #[test]
    fn gather_rows_gf8_narrow_aligned_and_wide() {
        for cols in [5, 32, 97] {
            let m = build_gf8(40, cols, 0x100 + cols as u64);
            let init = build_gf8(1, cols, 0x200 + cols as u64);
            verify_gather_cases(&m, init.row(0));
        }
    }

    #[test]
    fn gather_rows_prime_fields() {
        for cols in [5, 8, 35] {
            let m = build_m31(40, cols, 0x300 + cols as u64);
            let init = build_m31(1, cols, 0x400 + cols as u64);
            verify_gather_cases(&m, init.row(0));

            let r = build_residue8(40, cols, 0x500 + cols as u64);
            let r_init = build_residue8(1, cols, 0x600 + cols as u64);
            verify_gather_cases(&r, r_init.row(0));
        }
    }

    #[test]
    fn gather_rows_noncanonical_m31_zero_alias() {
        // 0x7FFF_FFFF is an alias of 0 in Mersenne31.
        let mut raw = [0u8; 16];
        raw[0..4].copy_from_slice(&0x7FFF_FFFF_u32.to_le_bytes());
        raw[4..8].copy_from_slice(&5_u32.to_le_bytes());
        raw[8..12].copy_from_slice(&1_u32.to_le_bytes());
        raw[12..16].copy_from_slice(&0x7FFF_FFFE_u32.to_le_bytes());
        let m = Matrix::<Mersenne31>::from_rows(2, 2, &raw).unwrap();
        let init = build_m31(1, 2, 0x700);
        verify_gather_cases(&m, init.row(0));
    }

    #[test]
    fn gather_rows_empty_and_zero_column_matrices() {
        let zero_rows = Matrix::<Gf8Rs>::zeros(0, 5).unwrap();
        let mut dst = vec![0xA5u8; 5];
        zero_rows.gather_rows_into(&[], &mut dst);
        assert_eq!(dst, [0; 5]);

        let sentinel = [0x11, 0x22, 0x33, 0x44, 0x55];
        dst.copy_from_slice(&sentinel);
        zero_rows.gather_rows_add(&[], &mut dst);
        assert_eq!(dst, sentinel);

        let zero_cols = Matrix::<Gf8Rs>::zeros(40, 0).unwrap();
        let mut empty_dst = [];
        zero_cols.gather_rows_into(&[], &mut empty_dst);
        zero_cols.gather_rows_into(&[0], &mut empty_dst);
        zero_cols.gather_rows_into(&[0, 1, 2], &mut empty_dst);
        zero_cols.gather_rows_add(&[], &mut empty_dst);
        zero_cols.gather_rows_add(&[0, 1, 2], &mut empty_dst);

        let empty_both = Matrix::<Mersenne31>::zeros(0, 0).unwrap();
        empty_both.gather_rows_into(&[], &mut empty_dst);
        empty_both.gather_rows_add(&[], &mut empty_dst);
    }

    #[test]
    fn gather_rows_after_swap_rows_and_compact_rows() {
        let mut gf8 = build_gf8(40, 97, 0x801);
        let gf8_orig = gf8.clone();
        let gf8_init = build_gf8(1, 97, 0x802);

        let mut m31 = build_m31(40, 35, 0x901);
        let m31_orig = m31.clone();
        let m31_init = build_m31(1, 35, 0x902);

        for (a, b) in [(0, 39), (1, 17), (5, 34), (1, 33)] {
            gf8.swap_rows(a, b);
            m31.swap_rows(a, b);
        }

        verify_gather_cases(&gf8, gf8_init.row(0));
        verify_gather_cases(&m31, m31_init.row(0));

        // Logical rows [0, 1, 34] correspond to original rows [39, 33, 5] after the swaps above.
        let mut expected_gf8 = vec![0u8; gf8.live_bytes()];
        gf8_orig.gather_rows_into(&[39, 33, 5], &mut expected_gf8);
        let mut actual_gf8 = vec![0u8; gf8.live_bytes()];
        gf8.gather_rows_into(&[0, 1, 34], &mut actual_gf8);
        assert_eq!(actual_gf8, expected_gf8);

        let mut expected_m31 = vec![0u8; m31.live_bytes()];
        m31_orig.gather_rows_into(&[39, 33, 5], &mut expected_m31);
        let mut actual_m31 = vec![0u8; m31.live_bytes()];
        m31.gather_rows_into(&[0, 1, 34], &mut actual_m31);
        assert!(fgf::ops::is_equal::<Mersenne31>(&actual_m31, &expected_m31));

        gf8.compact_rows();
        m31.compact_rows();

        verify_gather_cases(&gf8, gf8_init.row(0));
        verify_gather_cases(&m31, m31_init.row(0));

        gf8.gather_rows_into(&[0, 1, 34], &mut actual_gf8);
        assert_eq!(actual_gf8, expected_gf8);
        m31.gather_rows_into(&[0, 1, 34], &mut actual_m31);
        assert!(fgf::ops::is_equal::<Mersenne31>(&actual_m31, &expected_m31));
    }

    #[test]
    #[should_panic(expected = "Matrix::gather_rows_into: destination has 2 bytes, expected 3")]
    fn gather_rows_into_panics_on_bad_dst_len() {
        let m = build_gf8(3, 3, 0xA01);
        let mut dst = [0u8; 2];
        m.gather_rows_into(&[], &mut dst);
    }

    #[test]
    #[should_panic(expected = "Matrix::gather_rows_into: row 3 out of bounds for 3 rows")]
    fn gather_rows_into_panics_on_oob_row() {
        let m = build_gf8(3, 3, 0xA02);
        let mut dst = [0u8; 3];
        m.gather_rows_into(&[0, 3], &mut dst);
    }

    #[test]
    #[should_panic(expected = "Matrix::gather_rows_into: row 3 out of bounds for 3 rows")]
    fn gather_rows_into_panics_on_oob_row_zero_cols() {
        let m = Matrix::<Gf8Rs>::zeros(3, 0).unwrap();
        let mut dst = [];
        m.gather_rows_into(&[3], &mut dst);
    }

    #[test]
    #[should_panic(expected = "Matrix::gather_rows_add: destination has 4 bytes, expected 3")]
    fn gather_rows_add_panics_on_bad_dst_len() {
        let m = build_gf8(3, 3, 0xB01);
        let mut dst = [0u8; 4];
        m.gather_rows_add(&[0], &mut dst);
    }

    #[test]
    #[should_panic(expected = "Matrix::gather_rows_add: row 3 out of bounds for 3 rows")]
    fn gather_rows_add_panics_on_oob_row() {
        let m = build_gf8(3, 3, 0xB02);
        let mut dst = [0u8; 3];
        m.gather_rows_add(&[0, 3], &mut dst);
    }

    #[test]
    #[should_panic(expected = "Matrix::gather_rows_add: row 0 out of bounds for 0 rows")]
    fn gather_rows_add_panics_on_empty_matrix_oob() {
        let m = Matrix::<Mersenne31>::zeros(0, 2).unwrap();
        let mut dst = [0u8; 8];
        m.gather_rows_add(&[0], &mut dst);
    }

    #[cfg(feature = "std")]
    #[test]
    fn gather_rows_panics_before_writing_dst() {
        use alloc::string::String;
        use std::panic::{AssertUnwindSafe, catch_unwind};

        fn assert_panic_untouched(
            expected_msg: &str,
            dst: &mut [u8],
            sentinel: &[u8],
            f: impl FnOnce(&mut [u8]),
        ) {
            let err = catch_unwind(AssertUnwindSafe(|| f(dst))).expect_err("expected panic");
            let msg = err
                .downcast_ref::<&str>()
                .copied()
                .or_else(|| err.downcast_ref::<String>().map(String::as_str))
                .unwrap_or("");
            assert!(
                msg.contains(expected_msg),
                "expected panic containing {expected_msg:?}, got {msg:?}"
            );
            assert_eq!(dst, sentinel, "destination mutated before panic");
        }

        let gf8 = build_gf8(4, 5, 0xC01);
        let sentinel_5 = [0xA5, 0x5A, 0x3C, 0xC3, 0x7E];
        let mut dst_5 = sentinel_5;
        assert_panic_untouched("Matrix::gather_rows_into", &mut dst_5, &sentinel_5, |buf| {
            gf8.gather_rows_into(&[0, 1, 4], buf);
        });
        assert_panic_untouched("Matrix::gather_rows_add", &mut dst_5, &sentinel_5, |buf| {
            gf8.gather_rows_add(&[0, 1, 4], buf);
        });

        let sentinel_4 = [0x12, 0x34, 0x56, 0x78];
        let mut dst_4 = sentinel_4;
        assert_panic_untouched("Matrix::gather_rows_into", &mut dst_4, &sentinel_4, |buf| {
            gf8.gather_rows_into(&[0], buf);
        });
        assert_panic_untouched("Matrix::gather_rows_add", &mut dst_4, &sentinel_4, |buf| {
            gf8.gather_rows_add(&[0], buf);
        });

        let m31 = build_m31(3, 2, 0xC02);
        let sentinel_8 = [0xDE, 0xAD, 0xBE, 0xEF, 0xCA, 0xFE, 0xBA, 0xBE];
        let mut dst_8 = sentinel_8;
        assert_panic_untouched("Matrix::gather_rows_into", &mut dst_8, &sentinel_8, |buf| {
            m31.gather_rows_into(&[0, 2, 3], buf);
        });
        assert_panic_untouched("Matrix::gather_rows_add", &mut dst_8, &sentinel_8, |buf| {
            m31.gather_rows_add(&[0, 2, 3], buf);
        });
    }
}
