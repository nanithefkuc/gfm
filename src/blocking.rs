//! Dense-elimination blocking policy.
//!
//! Blocking is applied only where a measurement selected it; every other
//! backend and shape uses the unblocked sweep. The retained thresholds and
//! their reproduction command are recorded under "Retained algorithm
//! selections" in `BENCHMARKS.md`. Backend selection itself is `fgf`'s: this
//! module reads the resolved backend and adds no detector, override, or cache.

use core::any::TypeId;

use fgf::binary::{AES, Polynomial, RS, Rijndael16};
use fgf::extension::Extension;
use fgf::{Backend, FieldBuffer, FiniteField};

type Gf8B = FiniteField<2, 8, Polynomial<AES>>;
type Gf8D = FiniteField<2, 8, Polynomial<RS>>;
type Gf16 = FiniteField<2, 16, Extension<Rijndael16, 2>>;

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

/// Dense-elimination panel width for the active shape and backend.
///
/// The widths and their order bounds are tuned geometry on the measured
/// presentations, recorded under "Retained algorithm selections" in
/// `BENCHMARKS.md`: `blocked_64` beats unblocked AXPY through order 128 on
/// `V3GfniCrypto` and `V4x` for `Gf8B`, `Gf8D`, and `Gf16`. Every other
/// backend and presentation uses the unblocked sweep.
pub(crate) fn panel_width<F: FieldBuffer>(rows: usize, cols: usize) -> usize {
    if !matches!(
        fgf::backend_for::<F>(),
        Backend::V3GfniCrypto | Backend::V4x
    ) {
        return 1;
    }
    let order = rows.min(cols);
    if order <= 128 && (is_measured_octet::<F>() || TypeId::of::<F>() == TypeId::of::<Gf16>()) {
        return 64;
    }
    1
}
