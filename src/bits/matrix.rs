//! The owning GF(2) container [`BitMatrix`].
//!
//! Rows are bit-packed GF(2) strings in [`fgf::ops::bits`] layout — element `c`
//! is bit `c % 8` (LSB-first) of byte `c / 8` — stored contiguously `pitch`
//! bytes apart with the base 64-byte aligned and every padding bit zero.
//! Bit `c` of logical row `r` is that bit of byte `map[r] * pitch + c / 8`.
//! As in the dense domain, row exchange is an index operation on the row
//! map; data moves only through [`BitMatrix::compact_rows`]. Every vector
//! operation on a row — XOR, masked ranges, weight — goes through
//! `fgf::ops::bits`; this module owns only geometry and indexing.
//!
//! Bits between `cols` and the next alignment boundary are padding too and
//! are always zero. That is why there is no `row_mut`: mutable byte access
//! could set them, and the elimination's pivot search reads whole words.
//! Mutation goes through [`BitMatrix::set`], which cannot address them.

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use crate::CapacityError;
use crate::dense::{Perm, invert_in_place};

/// Byte alignment of a bit-matrix base and row pitch: one 64-byte line.
pub const ALIGN: usize = 64;

/// A dense, row-major bit matrix, owning its storage.
pub struct BitMatrix {
    buf: Box<[u8]>,
    /// Offset of the first 64-byte-aligned byte within `buf`.
    off: usize,
    rows: usize,
    /// Columns, in bits.
    cols: usize,
    /// Bytes per row: a multiple of [`ALIGN`].
    pitch: usize,
    /// Logical-to-physical row indirection.
    map: Vec<usize>,
}

impl BitMatrix {
    /// Validates the geometry and returns `(row_bytes, pitch_bytes)`.
    ///
    /// Rejects every shape whose backing region or indirect row map could
    /// not be addressed as a single slice.
    pub(crate) fn geometry(rows: usize, cols: usize) -> Result<(usize, usize), CapacityError> {
        let capacity = || CapacityError { rows, cols };
        let map_bytes = rows
            .checked_mul(core::mem::size_of::<usize>())
            .ok_or_else(capacity)?;
        if map_bytes > isize::MAX as usize {
            return Err(capacity());
        }
        let row_bytes = cols.div_ceil(8);
        let pitch_bytes = row_bytes.div_ceil(ALIGN) * ALIGN;
        if pitch_bytes > isize::MAX as usize {
            return Err(capacity());
        }
        let region_bytes = rows
            .checked_mul(pitch_bytes)
            .and_then(|n| n.checked_add(ALIGN - 1))
            .is_some_and(|n| isize::try_from(n).is_ok());
        if !region_bytes {
            return Err(capacity());
        }
        Ok((row_bytes, pitch_bytes))
    }

    /// Creates a `rows` by `cols` matrix of zero bits.
    ///
    /// # Errors
    ///
    /// [`CapacityError`] if the geometry cannot be represented.
    pub fn zeros(rows: usize, cols: usize) -> Result<Self, CapacityError> {
        let (_, pitch_bytes) = Self::geometry(rows, cols)?;
        let (buf, off) = aligned_zeroed(rows * pitch_bytes);
        Ok(Self {
            buf,
            off,
            rows,
            cols,
            pitch: pitch_bytes,
            map: (0..rows).collect(),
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
            m.set(i, i, true);
        }
        Ok(m)
    }

    /// Creates a matrix from packed rows: `rows * ceil(cols / 8)` bytes,
    /// row-major, element `c` of a row in bit `c % 8` (LSB-first) of its
    /// byte `c / 8` — the [`fgf::ops::bits`] layout. Bits beyond `cols` in the
    /// last byte of each row are cleared on entry, keeping the padding zero.
    ///
    /// # Errors
    ///
    /// [`CapacityError`] if the geometry cannot be represented.
    ///
    /// # Panics
    ///
    /// Panics unless `data.len()` is exactly `rows * ceil(cols / 8)`.
    #[track_caller]
    pub fn from_rows(rows: usize, cols: usize, data: &[u8]) -> Result<Self, CapacityError> {
        let expected = rows.checked_mul(cols.div_ceil(8));
        assert!(
            expected == Some(data.len()),
            "BitMatrix::from_rows: data length {} does not match shape ({}, {})",
            data.len(),
            rows,
            cols
        );
        let tail_bits = cols % 8;
        let mut m = Self::zeros(rows, cols)?;
        let row_bytes = m.row_bytes();
        for r in 0..rows {
            let dst = m.live_row_mut(r);
            dst.copy_from_slice(&data[r * row_bytes..(r + 1) * row_bytes]);
            if tail_bits != 0 {
                dst[row_bytes - 1] &= (1 << tail_bits) - 1;
            }
        }
        Ok(m)
    }

    /// Number of rows.
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// Number of columns, in bits.
    #[must_use]
    pub const fn cols(&self) -> usize {
        self.cols
    }

    /// Bytes per row: a multiple of [`ALIGN`] and at least `ceil(cols / 8)`.
    #[must_use]
    pub const fn pitch(&self) -> usize {
        self.pitch
    }

    /// Live bytes per row: `ceil(cols / 8)`.
    #[must_use]
    pub const fn row_bytes(&self) -> usize {
        self.cols.div_ceil(8)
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

    /// The bit at `(row, col)`.
    ///
    /// # Panics
    ///
    /// Panics if either index is out of bounds.
    #[must_use]
    #[track_caller]
    pub fn get(&self, row: usize, col: usize) -> bool {
        assert!(
            row < self.rows && col < self.cols,
            "BitMatrix::get: index ({row}, {col}) out of bounds for {}x{}",
            self.rows,
            self.cols
        );
        let byte = self.region()[self.map[row] * self.pitch + col / 8];
        byte & (1 << (col % 8)) != 0
    }

    /// The `count` bits at columns `[col, col + count)` of logical row `r`,
    /// packed LSB-first into the low bits of a `u32`.
    ///
    /// `count` is at most 8 and the whole field lies within `cols`, so it
    /// spans at most two live bytes and is read in one masked byte-window
    /// load. The elimination reads a panel's L-factor selector this way —
    /// one load per trailing row rather than a bounds-checked [`get`](Self::get)
    /// per pivot column.
    pub(crate) fn row_selector(&self, r: usize, col: usize, count: usize) -> u32 {
        debug_assert!(
            count <= 8 && col + count <= self.cols,
            "selector out of range"
        );
        let row = self.row(r);
        let b0 = col / 8;
        let shift = col % 8;
        let lo = u16::from(row[b0]);
        let hi = if b0 + 1 < row.len() {
            u16::from(row[b0 + 1])
        } else {
            0
        };
        let window = (lo | (hi << 8)) >> shift;
        u32::from(window) & ((1u32 << count) - 1)
    }

    /// Reads the first 64 column bits of logical row `r` as a little-endian
    /// `u64`, with bytes beyond [`row_bytes`](Self::row_bytes) zero-padded.
    ///
    /// Valid whenever `cols() >= 1` because `pitch() >= ALIGN >= 8` and
    /// padding bytes stay zero.
    #[inline]
    pub(crate) fn row_u64(&self, r: usize) -> u64 {
        debug_assert!(r < self.rows && self.cols >= 1);
        let start = self.map[r] * self.pitch;
        let mut bytes = [0u8; 8];
        bytes.copy_from_slice(&self.region()[start..start + 8]);
        u64::from_le_bytes(bytes)
    }

    /// XORs `word` into the first 64 column bits of logical row `r`.
    ///
    /// Valid whenever `cols() >= 1`. Callers must keep padding bits beyond
    /// `cols()` clear in `word`.
    #[inline]
    pub(crate) fn xor_row_u64(&mut self, r: usize, word: u64) {
        debug_assert!(r < self.rows && self.cols >= 1);
        let start = self.map[r] * self.pitch;
        let dst = &mut self.region_mut()[start..start + 8];
        let mut bytes = [0u8; 8];
        bytes.copy_from_slice(dst);
        dst.copy_from_slice(&(u64::from_le_bytes(bytes) ^ word).to_le_bytes());
    }

    /// Sets the bit at `(row, col)`.
    ///
    /// # Panics
    ///
    /// Panics if either index is out of bounds.
    #[track_caller]
    pub fn set(&mut self, row: usize, col: usize, value: bool) {
        assert!(
            row < self.rows && col < self.cols,
            "BitMatrix::set: index ({row}, {col}) out of bounds for {}x{}",
            self.rows,
            self.cols
        );
        let start = self.map[row] * self.pitch + col / 8;
        let byte = &mut self.region_mut()[start];
        if value {
            *byte |= 1 << (col % 8);
        } else {
            *byte &= !(1 << (col % 8));
        }
    }

    /// Borrows logical row `r`'s live bytes: `ceil(cols / 8)` of them, with
    /// the bits beyond `cols` in the last byte always zero.
    ///
    /// # Panics
    ///
    /// Panics if `r` is out of bounds.
    #[must_use]
    #[track_caller]
    pub fn row(&self, r: usize) -> &[u8] {
        assert!(
            r < self.rows,
            "BitMatrix::row: row {r} out of bounds for {} rows",
            self.rows
        );
        let start = self.map[r] * self.pitch;
        &self.region()[start..start + self.row_bytes()]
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
            "BitMatrix::swap_rows: rows ({a}, {b}) out of bounds for {} rows",
            self.rows
        );
        self.map.swap(a, b);
    }

    /// Applies `p` to the row order, as an index operation on the row map.
    ///
    /// # Panics
    ///
    /// Panics unless `p` acts on exactly `rows()` positions. The matrix is
    /// left unchanged in that case.
    #[track_caller]
    pub fn apply_row_perm(&mut self, p: &Perm) {
        assert!(
            p.len() == self.rows,
            "BitMatrix::apply_row_perm: permutation length {} does not match {} rows",
            p.len(),
            self.rows
        );
        p.apply(&mut self.map);
    }

    /// Applies the inverse of `p` to the row order, as an index operation.
    ///
    /// # Panics
    ///
    /// Panics unless `p` acts on exactly `rows()` positions. The matrix is
    /// left unchanged in that case.
    #[track_caller]
    pub fn apply_row_perm_inv(&mut self, p: &Perm) {
        assert!(
            p.len() == self.rows,
            "BitMatrix::apply_row_perm_inv: permutation length {} does not match {} rows",
            p.len(),
            self.rows
        );
        p.apply_inv(&mut self.map);
    }

    /// Physically reorders the rows to match the logical order and resets
    /// the row map to the identity. This is the one place row data moves.
    ///
    /// Allocation-free, like the dense domain's: the map is inverted in
    /// place, then the inverse drives the standard in-place scatter.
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

    /// Exchanges the full pitched storage of physical rows `a` and `b`.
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

    /// Disjoint mutable borrows of the live bytes of logical rows `a` and
    /// `b`, returned in argument order. The bit analogue of the dense
    /// domain's `two_live_rows`.
    ///
    /// # Panics
    ///
    /// Panics if `a == b` or either index is out of bounds.
    #[track_caller]
    pub(crate) fn two_live_rows(&mut self, a: usize, b: usize) -> (&mut [u8], &mut [u8]) {
        assert!(
            a != b,
            "BitMatrix::two_live_rows: rows ({a}, {b}) must differ"
        );
        assert!(
            a < self.rows && b < self.rows,
            "BitMatrix::two_live_rows: rows ({a}, {b}) out of bounds for {} rows",
            self.rows
        );
        let (pa, pb) = (self.map[a], self.map[b]);
        let (lo, hi) = if pa < pb { (pa, pb) } else { (pb, pa) };
        let pitch = self.pitch;
        let live = self.row_bytes();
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

    /// Mutably borrows logical row `r`'s live bytes. In-crate callers must
    /// leave the padding bits of the last byte zero; the elimination's range
    /// helpers do, and never write beyond `cols`.
    #[track_caller]
    pub(crate) fn live_row_mut(&mut self, r: usize) -> &mut [u8] {
        assert!(
            r < self.rows,
            "BitMatrix::live_row_mut: row {r} out of bounds for {} rows",
            self.rows
        );
        let start = self.map[r] * self.pitch;
        let live = self.row_bytes();
        &mut self.region_mut()[start..start + live]
    }

    /// Zeros the live bytes of logical row `r`.
    pub(crate) fn zero_row(&mut self, r: usize) {
        self.live_row_mut(r).fill(0);
    }

    /// Whether logical row `r` is entirely zero.
    pub(crate) fn row_is_zero(&self, r: usize) -> bool {
        fgf::ops::bits::is_zero(self.row(r), self.cols())
    }

    /// Copies the live bytes of `src`'s logical row `src_row` into `self`'s
    /// logical row `dst_row`. The two matrices must have equal row width.
    pub(crate) fn copy_row_from(&mut self, dst_row: usize, src: &BitMatrix, src_row: usize) {
        let bytes = src.row(src_row);
        self.live_row_mut(dst_row).copy_from_slice(bytes);
    }

    /// Exchanges bit columns `c0` and `c1` across every physical row. Unlike
    /// rows, columns have no indirection: the data moves, one bit swap per
    /// row. Both columns are live, so no padding bit is ever touched.
    ///
    /// # Panics
    ///
    /// Panics if either column is out of bounds.
    #[track_caller]
    pub(crate) fn swap_cols(&mut self, c0: usize, c1: usize) {
        assert!(
            c0 < self.cols && c1 < self.cols,
            "BitMatrix::swap_cols: columns ({c0}, {c1}) out of bounds for {} columns",
            self.cols
        );
        if c0 == c1 {
            return;
        }
        let (b0, i0) = (c0 / 8, c0 % 8);
        let (b1, i1) = (c1 / 8, c1 % 8);
        let pitch = self.pitch;
        let rows = self.rows;
        let region = self.region_mut();
        for r in 0..rows {
            let base = r * pitch;
            let bit0 = (region[base + b0] >> i0) & 1;
            let bit1 = (region[base + b1] >> i1) & 1;
            if bit0 != bit1 {
                region[base + b0] ^= 1 << i0;
                region[base + b1] ^= 1 << i1;
            }
        }
    }

    /// Undoes a column permutation recorded as a swap list on logical rows
    /// `0..row_count`: applies the swaps in reverse order.
    pub(crate) fn apply_col_perm_inv_rows(&mut self, q: &Perm, row_count: usize) {
        debug_assert!(row_count <= self.rows);
        let pitch = self.pitch;
        let region = &mut self.buf[self.off..self.off + self.rows * pitch];
        for (i, &j) in q.swaps().iter().enumerate().rev() {
            if i != j {
                let (b0, i0) = (i / 8, i % 8);
                let (b1, i1) = (j / 8, j % 8);
                for &phys in &self.map[..row_count] {
                    let base = phys * pitch;
                    let bit0 = (region[base + b0] >> i0) & 1;
                    let bit1 = (region[base + b1] >> i1) & 1;
                    if bit0 != bit1 {
                        region[base + b0] ^= 1 << i0;
                        region[base + b1] ^= 1 << i1;
                    }
                }
            }
        }
    }
}

/// A zeroed heap buffer of at least `bytes` bytes plus the offset, in bytes,
/// of its first 64-byte-aligned byte.
fn aligned_zeroed(bytes: usize) -> (Box<[u8]>, usize) {
    let buf = vec![0u8; bytes + (ALIGN - 1)].into_boxed_slice();
    let addr = buf.as_ptr() as usize;
    let offset = (ALIGN - addr % ALIGN) % ALIGN;
    (buf, offset)
}

impl Clone for BitMatrix {
    fn clone(&self) -> Self {
        // Re-align the fresh allocation rather than copy the offset.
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
        }
    }
}

impl PartialEq for BitMatrix {
    /// Logical content equality: shape and live bytes in logical row order.
    fn eq(&self, other: &Self) -> bool {
        self.rows == other.rows
            && self.cols == other.cols
            && (0..self.rows).all(|r| self.row(r) == other.row(r))
    }
}

impl Eq for BitMatrix {}

impl fmt::Debug for BitMatrix {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BitMatrix")
            .field("rows", &self.rows)
            .field("cols", &self.cols)
            .field("pitch", &self.pitch())
            .finish_non_exhaustive()
    }
}

/// Physical-layout inspection, reached through the `internals` facade.
#[allow(dead_code)]
impl BitMatrix {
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
            "BitMatrix::physical_row_index: row {r} out of bounds for {} rows",
            self.rows
        );
        self.map[r]
    }

    /// The whole physical backing region, padding included: `rows * pitch`
    /// bytes, laid out as physical rows.
    pub(crate) fn pitched_buffer(&self) -> &[u8] {
        self.region()
    }
}
