//! Matrix multiply and shared Level-3 tiled trailing-update helpers, built
//! on `fgf::ops` matrix and row kernels.
//!
//! Zero coefficients/sources are skipped before kernel dispatch so sparse
//! panels scale with nonzero weight. All field arithmetic goes through `fgf`;
//! nothing here re-hosts field arithmetic.

use alloc::vec::Vec;
use core::ops::Range;

use fgf::{Elem, FieldBuffer, FieldElem, ops};

use crate::blocking::{MatrixKernel, matrix_kernel};
use crate::dense::Matrix;

/// Tunable Level-3 tile geometry matching `fgf`'s matrix register blocks.
pub(crate) const K_TILE: usize = 32;
pub(crate) const M_TILE: usize = 8;
pub(crate) const COL_TILE_BYTES: usize = 2048;

/// Stack-only tile geometry for zero-allocation callers without a workspace
/// (`Ple::inverse_into` and `--no-default-features` builds).
const STACK_K_TILE: usize = 8;
const STACK_M_TILE: usize = 8;
const STACK_COL_TILE_BYTES: usize = 512;

/// Minimum batch height/depth before Level-3 packing pays off over direct
/// row-outer `row_ops` updates.
pub(crate) const MATRIX_MIN_DIM: usize = 4;

/// Reusable scratch for tiled Level-3 updates. Once preallocated for a field,
/// repeated updates of arbitrary shape allocate nothing.
pub(crate) struct MatrixWork<F: FieldBuffer> {
    #[cfg(feature = "alloc")]
    coeffs: Option<ops::CoeffMatrix<F>>,
    coeffs_raw: Vec<Elem<F>>,
    src_buf: Vec<u8>,
    dst_buf: Vec<u8>,
}

impl<F: FieldBuffer> MatrixWork<F> {
    #[must_use]
    pub(crate) const fn new() -> Self {
        Self {
            #[cfg(feature = "alloc")]
            coeffs: None,
            coeffs_raw: Vec::new(),
            src_buf: Vec::new(),
            dst_buf: Vec::new(),
        }
    }

    /// Pre-sizes buffers to cover one `K_TILE × M_TILE × COL_TILE_BYTES` tile
    /// so subsequent steady-state updates perform zero heap allocations.
    pub(crate) fn prealloc(&mut self) {
        let kind = matrix_kernel::<F>();
        if kind == MatrixKernel::Rank1 {
            return;
        }
        let coeff_cap = K_TILE * M_TILE;
        if self.coeffs_raw.len() < coeff_cap {
            self.coeffs_raw.resize(coeff_cap, Elem::<F>::ZERO);
        }
        #[cfg(feature = "alloc")]
        if self.coeffs.is_none() {
            self.coeffs = Some(ops::CoeffMatrix::<F>::from_source_major(
                K_TILE,
                M_TILE,
                &self.coeffs_raw[..coeff_cap],
            ));
        }
        let col_tile = col_tile_bytes::<F>();
        let src_need = K_TILE * col_tile;
        if self.src_buf.capacity() < src_need {
            self.src_buf.reserve(src_need - self.src_buf.len());
        }
        if kind == MatrixKernel::Contiguous {
            let dst_need = M_TILE * col_tile;
            if self.dst_buf.capacity() < dst_need {
                self.dst_buf.reserve(dst_need - self.dst_buf.len());
            }
        }
    }
}

impl<F: FieldBuffer> Default for MatrixWork<F> {
    fn default() -> Self {
        Self::new()
    }
}

#[inline]
fn col_tile_bytes<F: FieldBuffer>() -> usize {
    let elem = F::BYTES;
    (COL_TILE_BYTES / elem).max(1) * elem
}

#[inline]
fn stack_col_tile_bytes<F: FieldBuffer>() -> usize {
    let elem = F::BYTES;
    (STACK_COL_TILE_BYTES / elem).max(1) * elem
}

/// Insertion-sorts `offsets` ascending by `.0` (row byte offset) so disjoint
/// mutable slices can be peeled from `region_mut` in one forward sweep.
#[cfg(feature = "alloc")]
#[inline]
fn sort_offsets(offsets: &mut [(usize, usize)]) {
    for i in 1..offsets.len() {
        let key = offsets[i];
        let mut j = i;
        while j > 0 && offsets[j - 1].0 > key.0 {
            offsets[j] = offsets[j - 1];
            j -= 1;
        }
        offsets[j] = key;
    }
}

/// Peels pairwise-disjoint mutable row slices for `(row_offset, orig_idx)`
/// pairs sorted strictly ascending by `row_offset`.
#[cfg(feature = "alloc")]
#[inline]
fn split_disjoint_rows<'a>(
    region: &'a mut [u8],
    sorted_offsets: &[(usize, usize)],
    col_start: usize,
    chunk: usize,
    out: &mut [&'a mut [u8]],
) {
    let mut rem = region;
    let mut base = 0usize;
    for &(row_off, orig_j) in sorted_offsets {
        let start = row_off + col_start;
        let skip = start - base;
        let (_, after) = rem.split_at_mut(skip);
        let (slice, rest) = after.split_at_mut(chunk);
        out[orig_j] = slice;
        rem = rest;
        base = start + chunk;
    }
}

/// `out = A · B`.
///
/// Writes every cell of `out`; its previous contents do not matter.
///
/// # Panics
///
/// Panics unless `out` is `a.rows × b.cols` and `a.cols == b.rows`.
#[track_caller]
pub fn mul_into<F: FieldBuffer>(out: &mut Matrix<F>, a: &Matrix<F>, b: &Matrix<F>) {
    check_shapes("mul_into", out, a, b);
    for r in 0..out.rows() {
        out.row_mut(r).fill(0);
    }
    mul_add(out, a, b);
}

/// `C += A · B`, accumulating into `C`.
///
/// # Panics
///
/// Panics unless `c` is `a.rows × b.cols` and `a.cols == b.rows`.
#[track_caller]
pub fn mul_add<F: FieldBuffer>(c: &mut Matrix<F>, a: &Matrix<F>, b: &Matrix<F>) {
    check_shapes("mul_add", c, a, b);
    let (rows, inner, cols) = (c.rows(), a.cols(), c.cols());
    if rows == 0 || inner == 0 || cols == 0 {
        return;
    }
    let col_bytes = cols * F::BYTES;
    if rows < MATRIX_MIN_DIM
        || inner < MATRIX_MIN_DIM
        || matrix_kernel::<F>() == MatrixKernel::Rank1
    {
        update_matrix_pair_rank1::<F, false>(c, 0..rows, a, b, 0..inner, 0..col_bytes);
        return;
    }
    let mut work = MatrixWork::<F>::new();
    work.prealloc();
    update_matrix_pair_with::<F, false>(c, 0..rows, a, b, 0..inner, 0..col_bytes, &mut work);
}

#[track_caller]
fn check_shapes<F: FieldBuffer>(op: &str, c: &Matrix<F>, a: &Matrix<F>, b: &Matrix<F>) {
    assert_eq!(
        (c.rows(), c.cols()),
        (a.rows(), b.cols()),
        "{op}: output is {}x{}, expected {}x{}",
        c.rows(),
        c.cols(),
        a.rows(),
        b.cols()
    );
    assert_eq!(
        a.cols(),
        b.rows(),
        "{op}: left operand has {} columns, right operand has {} rows",
        a.cols(),
        b.rows()
    );
}

/// Returns `true` if any nonzero entry in `a[dst_rows, src_range]` has an
/// effective coefficient (negated when `NEGATE`) different from `1`.
/// Exits on the first non-unit entry in O(1) on dense finite-field matrices.
pub(crate) fn has_non_unit<F: FieldBuffer, const NEGATE: bool>(
    a: &Matrix<F>,
    dst_rows: Range<usize>,
    src_range: Range<usize>,
) -> bool {
    let elem = F::BYTES;
    let lo = src_range.start * elem;
    let hi = src_range.end * elem;
    for r in dst_rows {
        let slice = &a.row(r)[lo..hi];
        for bytes in slice.chunks_exact(elem) {
            let raw = F::decode(bytes);
            if !raw.is_zero() {
                let eff = if NEGATE { raw.neg() } else { raw };
                if !eff.is_one() {
                    return true;
                }
            }
        }
    }
    false
}

/// Returns `true` iff `mat[0..rows, 0..cols]` is nonzero and contains only
/// `{0, 1}` entries in a characteristic-2 field (closed under elimination).
/// Exits immediately on odd-prime fields and on the first non-unit entry
/// (O(1) on dense finite-field matrices). Returns `false` for all-zero
/// matrices so warmup decompositions still preallocate `MatrixWork`.
pub(crate) fn is_nonzero_binary_char2<F: FieldBuffer>(
    mat: &Matrix<F>,
    rows: usize,
    cols: usize,
) -> bool {
    if !Elem::<F>::ONE.neg().is_one() {
        return false;
    }
    let elem = F::BYTES;
    let live_bytes = cols * elem;
    if elem == 1 {
        let mut z = [0u8; 1];
        let mut o = [0u8; 1];
        F::encode(&mut z, Elem::<F>::ZERO);
        F::encode(&mut o, Elem::<F>::ONE);
        if z[0] == 0 && o[0] == 1 {
            let mut or_all = 0u8;
            for r in 0..rows {
                let row = &mat.row(r)[..live_bytes];
                let mut row_or = 0u8;
                for &b in row {
                    row_or |= b;
                }
                if row_or > 1 {
                    return false;
                }
                or_all |= row_or;
            }
            return or_all == 1;
        }
    }
    let mut any_nonzero = false;
    for r in 0..rows {
        for bytes in mat.row(r)[..live_bytes].chunks_exact(elem) {
            let raw = F::decode(bytes);
            if !raw.is_zero() {
                if !raw.is_one() {
                    return false;
                }
                any_nonzero = true;
            }
        }
    }
    any_nonzero
}

/// Returns `true` if any strictly lower nonzero entry in `l[lo..hi, lo..hi]`
/// has an effective negated coefficient different from `1`.
pub(crate) fn has_non_unit_lower<F: FieldBuffer>(l: &Matrix<F>, lo: usize, hi: usize) -> bool {
    let elem = F::BYTES;
    let start = lo * elem;
    for r in (lo + 1)..hi {
        let slice = &l.row(r)[start..r * elem];
        for bytes in slice.chunks_exact(elem) {
            let raw = F::decode(bytes);
            if !raw.is_zero() && !raw.neg().is_one() {
                return true;
            }
        }
    }
    false
}

/// Returns `true` if any strictly upper nonzero entry in `u[lo..hi, lo..hi]`
/// has an effective negated coefficient different from `1`.
pub(crate) fn has_non_unit_upper<F: FieldBuffer>(u: &Matrix<F>, lo: usize, hi: usize) -> bool {
    let elem = F::BYTES;
    let end = hi * elem;
    for r in lo..hi {
        let slice = &u.row(r)[(r + 1) * elem..end];
        for bytes in slice.chunks_exact(elem) {
            let raw = F::decode(bytes);
            if !raw.is_zero() && !raw.neg().is_one() {
                return true;
            }
        }
    }
    false
}

/// Zero-copy row-outer unit update:
/// `c[dst_rows, col_bytes] += a[dst_rows, src_range] * b[src_range, col_bytes]`
/// assuming every nonzero entry of `a` has effective coefficient `+1`.
fn add_matrix_pair_unit<F: FieldBuffer>(
    c: &mut Matrix<F>,
    dst_rows: Range<usize>,
    a: &Matrix<F>,
    b: &Matrix<F>,
    src_range: Range<usize>,
    col_bytes: Range<usize>,
) {
    let elem = F::BYTES;
    for i in dst_rows {
        let a_row = a.row(i);
        let dst = &mut c.row_mut(i)[col_bytes.clone()];
        for t in src_range.clone() {
            if F::decode(&a_row[t * elem..(t + 1) * elem]).is_zero() {
                continue;
            }
            ops::add_assign::<F>(dst, &b.row(t)[col_bytes.clone()]);
        }
    }
}

/// Zero-copy same-matrix row-outer unit update:
/// `mat[dst_rows, col_bytes] += mat[dst_rows, src_range] * mat[src_range, col_bytes]`
/// assuming every nonzero entry of `mat[dst_rows, src_range]` has negated
/// coefficient `+1`.
fn add_same_matrix_unit<F: FieldBuffer>(
    mat: &mut Matrix<F>,
    dst_rows: Range<usize>,
    src_range: Range<usize>,
    col_bytes: Range<usize>,
) {
    for row in dst_rows {
        for src in src_range.clone() {
            if mat.get(row, src).is_zero() {
                continue;
            }
            let (row_dst, row_src) = mat.two_live_rows(row, src);
            ops::add_assign::<F>(&mut row_dst[col_bytes.clone()], &row_src[col_bytes.clone()]);
        }
    }
}

/// Zero-copy row-outer unit update (`a` separate from `b`):
/// `b[dst_rows, col_bytes] += a[dst_rows, src_range] * b[src_range, col_bytes]`
/// assuming every nonzero entry of `a[dst_rows, src_range]` has negated
/// coefficient `+1`.
pub(crate) fn add_self_unit<F: FieldBuffer>(
    b: &mut Matrix<F>,
    dst_rows: Range<usize>,
    a: &Matrix<F>,
    src_range: Range<usize>,
    col_bytes: Range<usize>,
) {
    let elem = F::BYTES;
    for row in dst_rows {
        let a_row = a.row(row);
        for src in src_range.clone() {
            if F::decode(&a_row[src * elem..(src + 1) * elem]).is_zero() {
                continue;
            }
            let (row_dst, row_src) = b.two_live_rows(row, src);
            ops::add_assign::<F>(&mut row_dst[col_bytes.clone()], &row_src[col_bytes.clone()]);
        }
    }
}

/// Updates `c[dst_rows, col_bytes] += (±1) * a[dst_rows, src_range] * b[src_range, col_bytes]`
/// using rank-1 row-outer updates.
fn update_matrix_pair_rank1<F: FieldBuffer, const NEGATE: bool>(
    c: &mut Matrix<F>,
    dst_rows: Range<usize>,
    a: &Matrix<F>,
    b: &Matrix<F>,
    src_range: Range<usize>,
    col_bytes: Range<usize>,
) {
    for i in dst_rows {
        let dst = &mut c.row_mut(i)[col_bytes.clone()];
        for t in src_range.clone() {
            let f = a.get(i, t);
            if f.is_zero() {
                continue;
            }
            let src = &b.row(t)[col_bytes.clone()];
            if NEGATE {
                crate::row_ops::sub_mul_add::<F>(dst, f, src);
            } else {
                crate::row_ops::mul_add::<F>(dst, f, src);
            }
        }
    }
}

/// Updates `mat[dst_rows, col_bytes] -= mat[dst_rows, src_range] * mat[src_range, col_bytes]`
/// using rank-1 row-outer updates.
fn sub_mul_same_matrix_rank1<F: FieldBuffer>(
    mat: &mut Matrix<F>,
    dst_rows: Range<usize>,
    src_range: Range<usize>,
    col_bytes: Range<usize>,
) {
    for row in dst_rows {
        for src in src_range.clone() {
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
}

/// Updates `b[dst_rows, col_bytes] -= a[dst_rows, src_range] * b[src_range, col_bytes]`
/// using rank-1 row-outer updates (`a` separate from `b`).
fn sub_mul_self_rank1<F: FieldBuffer>(
    b: &mut Matrix<F>,
    dst_rows: Range<usize>,
    a: &Matrix<F>,
    src_range: Range<usize>,
    col_bytes: Range<usize>,
) {
    for row in dst_rows {
        for src in src_range.clone() {
            let factor = a.get(row, src);
            if factor.is_zero() {
                continue;
            }
            let (row_dst, row_src) = b.two_live_rows(row, src);
            crate::row_ops::sub_mul_add::<F>(
                &mut row_dst[col_bytes.clone()],
                factor,
                &row_src[col_bytes.clone()],
            );
        }
    }
}

/// Updates `c[dst_rows, col_bytes] += (±1) * a[dst_rows, src_range] * b[src_range, col_bytes]`
/// using tiled Level-3 `fgf::ops::mul_add_matrix*` kernels with `work`.
pub(crate) fn update_matrix_pair_with<F: FieldBuffer, const NEGATE: bool>(
    c: &mut Matrix<F>,
    dst_rows: Range<usize>,
    a: &Matrix<F>,
    b: &Matrix<F>,
    src_range: Range<usize>,
    col_bytes: Range<usize>,
    work: &mut MatrixWork<F>,
) {
    let rows = dst_rows.len();
    let inner = src_range.len();
    let row_len = col_bytes.len();
    if rows == 0 || inner == 0 || row_len == 0 {
        return;
    }
    if rows < MATRIX_MIN_DIM || inner < MATRIX_MIN_DIM {
        update_matrix_pair_rank1::<F, NEGATE>(c, dst_rows, a, b, src_range, col_bytes);
        return;
    }
    let kind = matrix_kernel::<F>();
    if kind == MatrixKernel::Rank1 {
        update_matrix_pair_rank1::<F, NEGATE>(c, dst_rows, a, b, src_range, col_bytes);
        return;
    }
    if !has_non_unit::<F, NEGATE>(a, dst_rows.clone(), src_range.clone()) {
        add_matrix_pair_unit(c, dst_rows, a, b, src_range, col_bytes);
        return;
    }
    work.prealloc();
    let col_tile = col_tile_bytes::<F>().min(row_len);
    let mut k0 = src_range.start;
    while k0 < src_range.end {
        let k_len = (src_range.end - k0).min(K_TILE);
        let mut col_off = col_bytes.start;
        while col_off < col_bytes.end {
            let chunk = (col_bytes.end - col_off).min(col_tile);
            work.src_buf.resize(k_len * chunk, 0);
            for t in 0..k_len {
                let src = &b.row(k0 + t)[col_off..col_off + chunk];
                work.src_buf[t * chunk..(t + 1) * chunk].copy_from_slice(src);
            }
            let mut r0 = dst_rows.start;
            while r0 < dst_rows.end {
                let m_len = (dst_rows.end - r0).min(M_TILE);
                apply_tile_with::<F, NEGATE>(
                    c, r0, m_len, a, k0, k_len, col_off, chunk, kind, work,
                );
                r0 += m_len;
            }
            col_off += chunk;
        }
        k0 += k_len;
    }
}

/// Updates `mat[dst_rows, col_bytes] -= mat[dst_rows, src_range] * mat[src_range, col_bytes]`
/// where `dst_rows` and `src_range` are disjoint row sets in the same matrix.
pub(crate) fn sub_mul_same_matrix_with<F: FieldBuffer>(
    mat: &mut Matrix<F>,
    dst_rows: Range<usize>,
    src_range: Range<usize>,
    col_bytes: Range<usize>,
    work: &mut MatrixWork<F>,
) {
    let m = dst_rows.len();
    let k = src_range.len();
    let row_len = col_bytes.len();
    if m == 0 || k == 0 || row_len == 0 {
        return;
    }
    if m < MATRIX_MIN_DIM || k < MATRIX_MIN_DIM {
        sub_mul_same_matrix_rank1(mat, dst_rows, src_range, col_bytes);
        return;
    }
    let kind = matrix_kernel::<F>();
    if kind == MatrixKernel::Rank1 {
        sub_mul_same_matrix_rank1(mat, dst_rows, src_range, col_bytes);
        return;
    }
    if !has_non_unit::<F, true>(mat, dst_rows.clone(), src_range.clone()) {
        add_same_matrix_unit(mat, dst_rows, src_range, col_bytes);
        return;
    }
    work.prealloc();
    let col_tile = col_tile_bytes::<F>().min(row_len);
    let mut k0 = src_range.start;
    while k0 < src_range.end {
        let k_len = (src_range.end - k0).min(K_TILE);
        let mut col_off = col_bytes.start;
        while col_off < col_bytes.end {
            let chunk = (col_bytes.end - col_off).min(col_tile);
            work.src_buf.resize(k_len * chunk, 0);
            for t in 0..k_len {
                let src = &mat.row(k0 + t)[col_off..col_off + chunk];
                work.src_buf[t * chunk..(t + 1) * chunk].copy_from_slice(src);
            }
            let mut r0 = dst_rows.start;
            while r0 < dst_rows.end {
                let m_len = (dst_rows.end - r0).min(M_TILE);
                apply_same_tile_with::<F>(mat, r0, m_len, k0, k_len, col_off, chunk, kind, work);
                r0 += m_len;
            }
            col_off += chunk;
        }
        k0 += k_len;
    }
}

/// Applies one sparse-aware `m_len × k_len × chunk` tile from `work.src_buf`
/// into `c`, reading coefficients from `a`.
#[allow(clippy::too_many_arguments)]
fn apply_tile_with<F: FieldBuffer, const NEGATE: bool>(
    c: &mut Matrix<F>,
    r0: usize,
    m_len: usize,
    a: &Matrix<F>,
    k0: usize,
    k_len: usize,
    col_off: usize,
    chunk: usize,
    kind: MatrixKernel,
    work: &mut MatrixWork<F>,
) {
    let mut row_mask = 0u8;
    let mut src_mask = 0u32;
    let mut tile_nz = 0usize;
    for j in 0..m_len {
        let row = r0 + j;
        for t in 0..k_len {
            if !a.get(row, k0 + t).is_zero() {
                row_mask |= 1u8 << j;
                src_mask |= 1u32 << t;
                tile_nz += 1;
            }
        }
    }
    if tile_nz == 0 {
        return;
    }
    let m_act = row_mask.count_ones() as usize;
    let k_act = src_mask.count_ones() as usize;
    if m_act < 2 || k_act < 2 || tile_nz * 3 < m_act * k_act {
        for j in 0..m_len {
            if (row_mask >> j) & 1 == 0 {
                continue;
            }
            let row = r0 + j;
            let dst = &mut c.row_mut(row)[col_off..col_off + chunk];
            for t in 0..k_len {
                if (src_mask >> t) & 1 == 0 {
                    continue;
                }
                let raw = a.get(row, k0 + t);
                if raw.is_zero() {
                    continue;
                }
                let src = &work.src_buf[t * chunk..(t + 1) * chunk];
                if NEGATE {
                    crate::row_ops::sub_mul_add::<F>(dst, raw, src);
                } else {
                    crate::row_ops::mul_add::<F>(dst, raw, src);
                }
            }
        }
        return;
    }
    let mut active_rows = [0usize; M_TILE];
    let mut ri = 0usize;
    let mut rm = row_mask;
    while rm != 0 {
        let j = rm.trailing_zeros() as usize;
        rm &= rm - 1;
        active_rows[ri] = r0 + j;
        ri += 1;
    }
    let mut active_srcs = [0usize; K_TILE];
    let mut ki = 0usize;
    let mut sm = src_mask;
    while sm != 0 {
        let t = sm.trailing_zeros() as usize;
        sm &= sm - 1;
        let col = k0 + t;
        let base = ki * m_act;
        for (mj, &row) in active_rows[..m_act].iter().enumerate() {
            let raw = a.get(row, col);
            work.coeffs_raw[base + mj] = if NEGATE { raw.neg() } else { raw };
        }
        active_srcs[ki] = t;
        ki += 1;
    }
    dispatch_tile::<F>(
        c,
        &active_rows[..m_act],
        col_off,
        chunk,
        &active_srcs[..k_act],
        kind,
        work,
    );
}

/// Same-matrix counterpart of [`apply_tile_with`] (`NEGATE = true`), keeping
/// `mat` borrowed separately from `work.src_buf`.
#[allow(clippy::too_many_arguments)]
fn apply_same_tile_with<F: FieldBuffer>(
    mat: &mut Matrix<F>,
    r0: usize,
    m_len: usize,
    k0: usize,
    k_len: usize,
    col_off: usize,
    chunk: usize,
    kind: MatrixKernel,
    work: &mut MatrixWork<F>,
) {
    let mut row_mask = 0u8;
    let mut src_mask = 0u32;
    let mut tile_nz = 0usize;
    for j in 0..m_len {
        let row = r0 + j;
        for t in 0..k_len {
            if !mat.get(row, k0 + t).is_zero() {
                row_mask |= 1u8 << j;
                src_mask |= 1u32 << t;
                tile_nz += 1;
            }
        }
    }
    if tile_nz == 0 {
        return;
    }
    let m_act = row_mask.count_ones() as usize;
    let k_act = src_mask.count_ones() as usize;
    if m_act < 2 || k_act < 2 || tile_nz * 3 < m_act * k_act {
        for j in 0..m_len {
            if (row_mask >> j) & 1 == 0 {
                continue;
            }
            let row = r0 + j;
            for t in 0..k_len {
                if (src_mask >> t) & 1 == 0 {
                    continue;
                }
                let factor = mat.get(row, k0 + t);
                if factor.is_zero() {
                    continue;
                }
                let src = &work.src_buf[t * chunk..(t + 1) * chunk];
                crate::row_ops::sub_mul_add::<F>(
                    &mut mat.row_mut(row)[col_off..col_off + chunk],
                    factor,
                    src,
                );
            }
        }
        return;
    }
    let mut active_rows = [0usize; M_TILE];
    let mut ri = 0usize;
    let mut rm = row_mask;
    while rm != 0 {
        let j = rm.trailing_zeros() as usize;
        rm &= rm - 1;
        active_rows[ri] = r0 + j;
        ri += 1;
    }
    let mut active_srcs = [0usize; K_TILE];
    let mut ki = 0usize;
    let mut sm = src_mask;
    while sm != 0 {
        let t = sm.trailing_zeros() as usize;
        sm &= sm - 1;
        let col = k0 + t;
        let base = ki * m_act;
        for (mj, &row) in active_rows[..m_act].iter().enumerate() {
            work.coeffs_raw[base + mj] = mat.get(row, col).neg();
        }
        active_srcs[ki] = t;
        ki += 1;
    }
    dispatch_tile::<F>(
        mat,
        &active_rows[..m_act],
        col_off,
        chunk,
        &active_srcs[..k_act],
        kind,
        work,
    );
}

/// Dispatches one prepared tile (`src_idx.len()` active sources ×
/// `dst_row_indices.len()` active rows × `chunk` bytes) into `dst`.
#[allow(clippy::too_many_arguments)]
fn dispatch_tile<F: FieldBuffer>(
    dst: &mut Matrix<F>,
    dst_row_indices: &[usize],
    col_off: usize,
    chunk: usize,
    src_idx: &[usize],
    kind: MatrixKernel,
    work: &mut MatrixWork<F>,
) {
    let m_act = dst_row_indices.len();
    let k_act = src_idx.len();
    #[cfg(feature = "alloc")]
    {
        let MatrixWork {
            coeffs,
            coeffs_raw,
            src_buf,
            dst_buf,
        } = work;
        let coeff_len = k_act * m_act;
        let coeffs = coeffs
            .as_mut()
            .expect("MatrixWork::prealloc initializes coeff matrix");
        coeffs.refill(k_act, m_act, &coeffs_raw[..coeff_len]);
        let mut srcs: [&[u8]; K_TILE] = [&[]; K_TILE];
        for (i, &t) in src_idx.iter().enumerate() {
            srcs[i] = &src_buf[t * chunk..(t + 1) * chunk];
        }
        if kind == MatrixKernel::Rows {
            let mut offsets = [(0usize, 0usize); M_TILE];
            for (j, (&row, slot)) in dst_row_indices
                .iter()
                .zip(offsets[..m_act].iter_mut())
                .enumerate()
            {
                *slot = (dst.row_offset(row), j);
            }
            sort_offsets(&mut offsets[..m_act]);
            let mut dsts: [&mut [u8]; M_TILE] = core::array::from_fn(|_| &mut [][..]);
            split_disjoint_rows(
                dst.region_mut(),
                &offsets[..m_act],
                col_off,
                chunk,
                &mut dsts[..m_act],
            );
            ops::mul_add_matrix_rows_with::<F>(&mut dsts[..m_act], coeffs, &srcs[..k_act]);
        } else {
            dst_buf.resize(m_act * chunk, 0);
            for (j, &row) in dst_row_indices.iter().enumerate() {
                dst_buf[j * chunk..(j + 1) * chunk]
                    .copy_from_slice(&dst.row(row)[col_off..col_off + chunk]);
            }
            ops::mul_add_matrix_with::<F>(
                &mut dst_buf[..m_act * chunk],
                chunk,
                coeffs,
                &srcs[..k_act],
            );
            for (j, &row) in dst_row_indices.iter().enumerate() {
                dst.row_mut(row)[col_off..col_off + chunk]
                    .copy_from_slice(&dst_buf[j * chunk..(j + 1) * chunk]);
            }
        }
    }
    #[cfg(not(feature = "alloc"))]
    {
        let _ = kind;
        let MatrixWork {
            coeffs_raw,
            src_buf,
            dst_buf,
        } = work;
        let mut terms: [(&[Elem<F>], &[u8]); K_TILE] = [(&[], &[]); K_TILE];
        for (i, &t) in src_idx.iter().enumerate() {
            terms[i] = (
                &coeffs_raw[i * m_act..(i + 1) * m_act],
                &src_buf[t * chunk..(t + 1) * chunk],
            );
        }
        dst_buf.resize(m_act * chunk, 0);
        for (j, &row) in dst_row_indices.iter().enumerate() {
            dst_buf[j * chunk..(j + 1) * chunk]
                .copy_from_slice(&dst.row(row)[col_off..col_off + chunk]);
        }
        ops::mul_add_matrix::<F>(&mut dst_buf[..m_act * chunk], chunk, m_act, &terms[..k_act]);
        for (j, &row) in dst_row_indices.iter().enumerate() {
            dst.row_mut(row)[col_off..col_off + chunk]
                .copy_from_slice(&dst_buf[j * chunk..(j + 1) * chunk]);
        }
    }
}

/// Updates `b[dst_rows, col_bytes] -= a[dst_rows, src_range] * b[src_range, col_bytes]`
/// where `a` is separate from `b` and `dst_rows` is disjoint from `src_range`.
pub(crate) fn sub_mul_self_with<F: FieldBuffer>(
    b: &mut Matrix<F>,
    dst_rows: Range<usize>,
    a: &Matrix<F>,
    src_range: Range<usize>,
    col_bytes: Range<usize>,
    work: &mut MatrixWork<F>,
) {
    let m = dst_rows.len();
    let k = src_range.len();
    let row_len = col_bytes.len();
    if m == 0 || k == 0 || row_len == 0 {
        return;
    }
    if m < MATRIX_MIN_DIM || k < MATRIX_MIN_DIM {
        sub_mul_self_rank1(b, dst_rows, a, src_range, col_bytes);
        return;
    }
    let kind = matrix_kernel::<F>();
    if kind == MatrixKernel::Rank1 {
        sub_mul_self_rank1(b, dst_rows, a, src_range, col_bytes);
        return;
    }
    if !has_non_unit::<F, true>(a, dst_rows.clone(), src_range.clone()) {
        add_self_unit(b, dst_rows, a, src_range, col_bytes);
        return;
    }
    work.prealloc();
    let col_tile = col_tile_bytes::<F>().min(row_len);
    let mut k0 = src_range.start;
    while k0 < src_range.end {
        let k_len = (src_range.end - k0).min(K_TILE);
        let mut col_off = col_bytes.start;
        while col_off < col_bytes.end {
            let chunk = (col_bytes.end - col_off).min(col_tile);
            work.src_buf.resize(k_len * chunk, 0);
            for t in 0..k_len {
                let src = &b.row(k0 + t)[col_off..col_off + chunk];
                work.src_buf[t * chunk..(t + 1) * chunk].copy_from_slice(src);
            }
            let mut r0 = dst_rows.start;
            while r0 < dst_rows.end {
                let m_len = (dst_rows.end - r0).min(M_TILE);
                apply_tile_with::<F, true>(b, r0, m_len, a, k0, k_len, col_off, chunk, kind, work);
                r0 += m_len;
            }
            col_off += chunk;
        }
        k0 += k_len;
    }
}

/// Zero-heap-allocation counterpart of [`sub_mul_self_with`] used by
/// `Ple::inverse_into`:
/// `b[dst_rows, col_bytes] -= a[dst_rows, src_range] * b[src_range, col_bytes]`.
pub(crate) fn sub_mul_self_stack<F: FieldBuffer>(
    b: &mut Matrix<F>,
    dst_rows: Range<usize>,
    a: &Matrix<F>,
    src_range: Range<usize>,
    col_bytes: Range<usize>,
) {
    let rows = dst_rows.len();
    let inner = src_range.len();
    let row_len = col_bytes.len();
    if rows == 0 || inner == 0 || row_len == 0 {
        return;
    }
    if rows < MATRIX_MIN_DIM || inner < MATRIX_MIN_DIM {
        sub_mul_self_rank1(b, dst_rows, a, src_range, col_bytes);
        return;
    }
    let kind = matrix_kernel::<F>();
    let col_tile = stack_col_tile_bytes::<F>().min(row_len);
    if kind == MatrixKernel::Rank1 || col_tile > STACK_COL_TILE_BYTES {
        sub_mul_self_rank1(b, dst_rows, a, src_range, col_bytes);
        return;
    }
    if !has_non_unit::<F, true>(a, dst_rows.clone(), src_range.clone()) {
        add_self_unit(b, dst_rows, a, src_range, col_bytes);
        return;
    }
    let mut src_buf = [0u8; STACK_K_TILE * STACK_COL_TILE_BYTES];
    let mut dst_buf = [0u8; STACK_M_TILE * STACK_COL_TILE_BYTES];
    let mut coeffs = [[Elem::<F>::ZERO; STACK_M_TILE]; STACK_K_TILE];
    let mut k0 = src_range.start;
    while k0 < src_range.end {
        let k_len = (src_range.end - k0).min(STACK_K_TILE);
        let mut col_off = col_bytes.start;
        while col_off < col_bytes.end {
            let chunk = (col_bytes.end - col_off).min(col_tile);
            for t in 0..k_len {
                let src = &b.row(k0 + t)[col_off..col_off + chunk];
                src_buf[t * chunk..(t + 1) * chunk].copy_from_slice(src);
            }
            let mut r0 = dst_rows.start;
            while r0 < dst_rows.end {
                let m_len = (dst_rows.end - r0).min(STACK_M_TILE);
                apply_stack_tile(
                    b,
                    r0,
                    m_len,
                    a,
                    k0,
                    k_len,
                    col_off,
                    chunk,
                    &src_buf,
                    &mut dst_buf,
                    &mut coeffs,
                );
                r0 += m_len;
            }
            col_off += chunk;
        }
        k0 += k_len;
    }
}

/// Applies one sparse-aware stack-allocated `m_len × k_len × chunk` tile from
/// `src_buf` into `b`, reading coefficients from `a`.
#[allow(clippy::too_many_arguments)]
fn apply_stack_tile<F: FieldBuffer>(
    b: &mut Matrix<F>,
    r0: usize,
    m_len: usize,
    a: &Matrix<F>,
    k0: usize,
    k_len: usize,
    col_off: usize,
    chunk: usize,
    src_buf: &[u8; STACK_K_TILE * STACK_COL_TILE_BYTES],
    dst_buf: &mut [u8; STACK_M_TILE * STACK_COL_TILE_BYTES],
    coeffs: &mut [[Elem<F>; STACK_M_TILE]; STACK_K_TILE],
) {
    let mut row_mask = 0u8;
    let mut src_mask = 0u8;
    let mut tile_nz = 0usize;
    for j in 0..m_len {
        let row = r0 + j;
        for t in 0..k_len {
            if !a.get(row, k0 + t).is_zero() {
                row_mask |= 1u8 << j;
                src_mask |= 1u8 << t;
                tile_nz += 1;
            }
        }
    }
    if tile_nz == 0 {
        return;
    }
    let m_act = row_mask.count_ones() as usize;
    let k_act = src_mask.count_ones() as usize;
    if m_act < 2 || k_act < 2 || tile_nz * 3 < m_act * k_act {
        for j in 0..m_len {
            if (row_mask >> j) & 1 == 0 {
                continue;
            }
            let row = r0 + j;
            for t in 0..k_len {
                if (src_mask >> t) & 1 == 0 {
                    continue;
                }
                let factor = a.get(row, k0 + t);
                if factor.is_zero() {
                    continue;
                }
                let src = &src_buf[t * chunk..(t + 1) * chunk];
                crate::row_ops::sub_mul_add::<F>(
                    &mut b.row_mut(row)[col_off..col_off + chunk],
                    factor,
                    src,
                );
            }
        }
        return;
    }
    let mut active_rows = [0usize; STACK_M_TILE];
    let mut ri = 0usize;
    let mut rm = row_mask;
    while rm != 0 {
        let j = rm.trailing_zeros() as usize;
        rm &= rm - 1;
        active_rows[ri] = r0 + j;
        ri += 1;
    }
    let mut src_slots = [0usize; STACK_K_TILE];
    let mut ki = 0usize;
    let mut sm = src_mask;
    while sm != 0 {
        let t = sm.trailing_zeros() as usize;
        sm &= sm - 1;
        let col = k0 + t;
        for (&row, slot) in active_rows[..m_act]
            .iter()
            .zip(coeffs[ki].iter_mut().take(m_act))
        {
            *slot = a.get(row, col).neg();
        }
        src_slots[ki] = t;
        ki += 1;
    }
    let mut terms: [(&[Elem<F>], &[u8]); STACK_K_TILE] = [(&[], &[]); STACK_K_TILE];
    for (slot, (&t, coeff_row)) in terms
        .iter_mut()
        .zip(src_slots[..k_act].iter().zip(coeffs[..k_act].iter()))
    {
        *slot = (&coeff_row[..m_act], &src_buf[t * chunk..(t + 1) * chunk]);
    }
    for (j, &row) in active_rows[..m_act].iter().enumerate() {
        dst_buf[j * chunk..(j + 1) * chunk].copy_from_slice(&b.row(row)[col_off..col_off + chunk]);
    }
    ops::mul_add_matrix::<F>(&mut dst_buf[..m_act * chunk], chunk, m_act, &terms[..k_act]);
    for (j, &row) in active_rows[..m_act].iter().enumerate() {
        b.row_mut(row)[col_off..col_off + chunk]
            .copy_from_slice(&dst_buf[j * chunk..(j + 1) * chunk]);
    }
}
