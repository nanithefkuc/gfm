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
//! only as the callback argument of [`Ple::redecompose`](crate::dense::Ple::redecompose);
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
        self.map[r] * self.pitch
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
        let start = self.map[row] * self.pitch + col * F::BYTES;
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
        let start = self.map[row] * self.pitch + col * F::BYTES;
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
        let start = self.map[r] * self.pitch;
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
        let start = self.map[r] * self.pitch;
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
        self.map.swap(a, b);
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
        let n = self.rows;
        invert_in_place(&mut self.map);
        for i in 0..n {
            while self.map[i] != i {
                let j = self.map[i];
                self.swap_pitched_rows(i, j);
                self.map.swap(i, j);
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
        let (pa, pb) = (self.map[a], self.map[b]);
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
        // Destructure for disjoint field borrows: the data slice and the row
        // map come from different fields of the same `&mut self`.
        let Self {
            buf,
            off,
            rows,
            cols,
            pitch,
            map,
            ..
        } = self;
        ViewMut {
            data: &mut buf[*off..*off + *rows * *pitch],
            map,
            rows: *rows,
            cols: *cols,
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
/// [`Ple::redecompose`](crate::dense::Ple::redecompose); the crate exposes no
/// constructor, so a caller never holds one outside that closure.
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
