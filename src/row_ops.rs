//! Internal contiguous field row updates, split across Rayon workers when
//! the `parallel` feature is on.

use fgf::{Elem, FieldBuffer, FieldElem, ops};

/// Minimum contiguous update assigned to Rayon.
///
/// This is an algorithm crossover: the point where the parallel chunk
/// schedule beats `fgf`'s serial kernel. The retained threshold and its
/// reproduction command are recorded under "Retained algorithm selections"
/// in `BENCHMARKS.md`.
#[cfg(feature = "parallel")]
pub(crate) const PAR_MIN_BYTES: usize = 2 * 1024 * 1024;

#[cfg(feature = "parallel")]
#[track_caller]
pub(crate) fn mul_add<F: FieldBuffer>(dst: &mut [u8], factor: Elem<F>, src: &[u8]) {
    if dst.len() < PAR_MIN_BYTES {
        ops::mul_add::<F>(dst, factor, src);
        return;
    }
    mul_add_parallel_named::<F>("row_ops::mul_add", dst, factor, src);
}

/// The parallel chunked body of [`mul_add`], without the serial crossover
/// check.
///
/// Splits `dst` and `src` across the current Rayon pool — falling back to
/// the serial kernel when the pool has one worker — so the crossover itself
/// stays measurable. Callers that want the crossover applied use
/// [`mul_add`].
///
/// # Panics
///
/// Panics if `dst` and `src` differ in length, or if the length is not a
/// whole number of `F` lanes.
#[cfg(feature = "parallel")]
#[track_caller]
pub(crate) fn mul_add_parallel<F: FieldBuffer>(dst: &mut [u8], factor: Elem<F>, src: &[u8]) {
    mul_add_parallel_named::<F>("row_ops::mul_add_parallel", dst, factor, src);
}

#[cfg(feature = "parallel")]
#[track_caller]
fn mul_add_parallel_named<F: FieldBuffer>(
    op: &'static str,
    dst: &mut [u8],
    factor: Elem<F>,
    src: &[u8],
) {
    use rayon::prelude::{
        IndexedParallelIterator, ParallelIterator, ParallelSlice, ParallelSliceMut,
    };

    let threads = rayon::current_num_threads();
    if threads == 1 {
        ops::mul_add::<F>(dst, factor, src);
        return;
    }
    assert_eq!(
        dst.len(),
        src.len(),
        "{op}: destination has {} bytes, source has {}",
        dst.len(),
        src.len()
    );
    assert!(
        dst.len().is_multiple_of(F::BYTES),
        "{op}: row length {} is not a whole number of {}-byte lanes",
        dst.len(),
        F::BYTES
    );
    if dst.is_empty() {
        return;
    }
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

/// Accumulates `-factor * src` into `dst`, routing unit negated factors on
/// serial-sized slices directly through [`ops::add_assign`].
#[inline]
pub(crate) fn sub_mul_add<F: FieldBuffer>(dst: &mut [u8], factor: Elem<F>, src: &[u8]) {
    let neg = factor.neg();
    #[cfg(feature = "parallel")]
    let use_add = neg.is_one() && dst.len() < PAR_MIN_BYTES;
    #[cfg(not(feature = "parallel"))]
    let use_add = neg.is_one();
    if use_add {
        ops::add_assign::<F>(dst, src);
    } else {
        mul_add::<F>(dst, neg, src);
    }
}
