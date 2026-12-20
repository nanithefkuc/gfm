//! Dense-elimination blocking policy.
//!
//! Blocking is applied only where a measurement selected it; every other
//! backend and shape uses the unblocked sweep. The retained thresholds and
//! their reproduction command are recorded under "Retained algorithm
//! selections" in `BENCHMARKS.md`. Backend selection itself is `fgf`'s: this
//! module reads the resolved backend and adds no detector, override, or cache.

use core::any::TypeId;

use fgf::binary::{AES, Polynomial, RS, Rijndael16, Rijndael32, Rijndael64};
use fgf::extension::Extension;
use fgf::prime::{Goldilocks, Mersenne31};
use fgf::{Backend, FieldBuffer, FiniteField};

type Gf8B = FiniteField<2, 8, Polynomial<AES>>;
type Gf8D = FiniteField<2, 8, Polynomial<RS>>;
type Gf16 = FiniteField<2, 16, Extension<Rijndael16, 2>>;
type Gf32 = FiniteField<2, 32, Extension<Rijndael32, 2>>;
type Gf64 = FiniteField<2, 64, Extension<Rijndael64, 2>>;

/// Tunable panel widths for dense elimination, grouped by kernel family.
pub(crate) const PANEL_WIDTH_GF8: usize = 64;
pub(crate) const PANEL_WIDTH_GF8_CONTIG: usize = 32;
pub(crate) const PANEL_WIDTH_GF16: usize = 32;
pub(crate) const PANEL_WIDTH_GF16_CONTIG: usize = 16;
pub(crate) const PANEL_WIDTH_PRIME: usize = 32;
pub(crate) const PANEL_WIDTH_WIDE: usize = 32;
pub(crate) const BINARY_BLOCK_MIN_ORDER: usize = 257;
pub(crate) const WIDE_BLOCK_MIN_ORDER: usize = 32;

/// Which Level-3 matrix-multiply path `fgf` accelerates for `F` on the active
/// backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MatrixKernel {
    /// `fgf::ops::mul_add_matrix_rows_with` runs a specialized SIMD kernel
    /// directly on disjoint mutable row slices without copying destinations.
    Rows,
    /// `fgf::ops::mul_add_matrix_with` / `mul_add_matrix` runs a specialized
    /// SIMD kernel on contiguous destination tiles.
    Contiguous,
    /// No specialized Level-3 matrix kernel is available on the active
    /// backend; avoid packing/unpacking destination tiles and use row-outer
    /// `row_ops` updates.
    Rank1,
}

/// Whether `F` is one of the measured binary-octet polynomial presentations
/// (`Gf8B`, AES `0x11B`, or `Gf8D`, RS `0x11D`).
///
/// Presentation-dependent dispatch keys on these exact types rather than on
/// `F::BYTES == 1`: other one-byte presentations — one-byte prime residues,
/// Normal/Cantor GF(2^8), sub-octet binary fields, any other `FieldBuffer` —
/// take the value-correct general path.
#[inline]
pub(crate) fn is_measured_octet<F: FieldBuffer>() -> bool {
    let id = TypeId::of::<F>();
    id == TypeId::of::<Gf8B>() || id == TypeId::of::<Gf8D>()
}

/// Selects the Level-3 matrix-multiply dispatch path for `F`.
#[inline]
pub(crate) fn matrix_kernel<F: FieldBuffer>() -> MatrixKernel {
    let backend = fgf::backend_for::<F>();
    let id = TypeId::of::<F>();
    if is_measured_octet::<F>() || id == TypeId::of::<Gf16>() {
        return match backend {
            Backend::V4x | Backend::V3GfniCrypto => MatrixKernel::Rows,
            Backend::V3 | Backend::V2 => MatrixKernel::Contiguous,
            _ => MatrixKernel::Rank1,
        };
    }
    if id == TypeId::of::<Mersenne31>() || id == TypeId::of::<Goldilocks>() {
        return match backend {
            Backend::V4x | Backend::V3GfniCrypto | Backend::V3 => MatrixKernel::Rows,
            _ => MatrixKernel::Rank1,
        };
    }
    // Four-byte prime residues (e.g., `FiniteField<P, 1, Residue>`) have
    // contiguous AVX2/AVX-512 delayed-reduction matrix kernels in `fgf`.
    // Exclude `Gf32` and `Gf64`, which do not yet specialize matrix kernels.
    if F::BYTES == 4
        && id != TypeId::of::<Gf32>()
        && id != TypeId::of::<Gf64>()
        && matches!(backend, Backend::V4x | Backend::V3GfniCrypto | Backend::V3)
    {
        return MatrixKernel::Contiguous;
    }
    MatrixKernel::Rank1
}

/// Dense-elimination panel width for the active shape and backend.
///
/// Blocking is enabled across order bounds whenever Level-3 matrix kernels
/// or wide-element cache tiling apply on SIMD backends; scalar and unblocked
/// shapes return `1`.
pub(crate) fn panel_width<F: FieldBuffer>(rows: usize, cols: usize) -> usize {
    let backend = fgf::backend_for::<F>();
    if matches!(backend, Backend::Scalar) {
        return 1;
    }
    let id = TypeId::of::<F>();
    let order = rows.min(cols);
    if is_measured_octet::<F>() {
        if order < BINARY_BLOCK_MIN_ORDER {
            return 1;
        }
        return match backend {
            Backend::V4x | Backend::V3GfniCrypto => PANEL_WIDTH_GF8,
            Backend::V3 | Backend::V2 => PANEL_WIDTH_GF8_CONTIG,
            _ => 1,
        };
    }
    if id == TypeId::of::<Gf16>() {
        if order < BINARY_BLOCK_MIN_ORDER {
            return 1;
        }
        return match backend {
            Backend::V4x | Backend::V3GfniCrypto => PANEL_WIDTH_GF16,
            Backend::V3 | Backend::V2 => PANEL_WIDTH_GF16_CONTIG,
            _ => 1,
        };
    }
    if id == TypeId::of::<Mersenne31>() || id == TypeId::of::<Goldilocks>() {
        return match backend {
            Backend::V4x | Backend::V3GfniCrypto | Backend::V3 => PANEL_WIDTH_PRIME,
            _ => 1,
        };
    }
    if F::BYTES >= 4
        && order >= WIDE_BLOCK_MIN_ORDER
        && matches!(backend, Backend::V4x | Backend::V3GfniCrypto | Backend::V3)
    {
        return PANEL_WIDTH_WIDE;
    }
    1
}
