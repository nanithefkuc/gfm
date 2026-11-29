//! Internal contiguous field row updates, split across Rayon workers when
//! the `parallel` feature is on.

use fgf::{Elem, FieldBuffer, ops};

/// Minimum contiguous update assigned to Rayon. The serial and parallel
/// boundary measurements are recorded in `BENCHMARKS.md`.
#[cfg(feature = "parallel")]
pub(crate) const PAR_MIN_BYTES: usize = 2 * 1024 * 1024;

#[cfg(feature = "parallel")]
#[track_caller]
pub(crate) fn mul_add<F: FieldBuffer>(dst: &mut [u8], factor: Elem<F>, src: &[u8]) {
    use rayon::prelude::{
        IndexedParallelIterator, ParallelIterator, ParallelSlice, ParallelSliceMut,
    };

    if dst.len() < PAR_MIN_BYTES {
        ops::mul_add::<F>(dst, factor, src);
        return;
    }
    let threads = rayon::current_num_threads();
    if threads == 1 {
        ops::mul_add::<F>(dst, factor, src);
        return;
    }
    assert_eq!(
        dst.len(),
        src.len(),
        "row_ops::mul_add: destination has {} bytes, source has {}",
        dst.len(),
        src.len()
    );
    assert!(
        dst.len().is_multiple_of(F::BYTES),
        "row_ops::mul_add: row length {} is not a whole number of {}-byte lanes",
        dst.len(),
        F::BYTES
    );
    let elements = dst.len() / F::BYTES;
    let chunk_elements = elements.div_ceil(threads);
    let chunk_bytes = chunk_elements * F::BYTES;
    dst.par_chunks_mut(chunk_bytes)
        .zip(src.par_chunks(chunk_bytes))
        .for_each(|(dst_chunk, src_chunk)| ops::mul_add::<F>(dst_chunk, factor, src_chunk));
}
#[cfg(not(feature = "parallel"))]
#[inline]
pub(crate) fn mul_add<F: FieldBuffer>(dst: &mut [u8], factor: Elem<F>, src: &[u8]) {
    ops::mul_add::<F>(dst, factor, src);
}
