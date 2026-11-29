//! Public-surface test for the backend seam.
//!
//! gfm resolves no backend of its own: its blocking policy reads
//! `fgf::backend_for`'s per-field answer, so the property worth pinning is
//! that the field kernels' backend and the stack-wide `SIMD_BACKEND` override
//! are what gfm sees. There is no second resolver to drift.

use common::{Gf8B, Gf16, Gf32, Gf64};
use fgf::binary::{Polynomial, RS};
use fgf::{Backend, FieldBuffer, FiniteField, backend_for};
mod common;
use gfm::dense::{Matrix, Ple};
use gfm::internals::PleInternals;

type Gf8D = FiniteField<2, 8, Polynomial<RS>>;

#[test]
fn reports_the_backend_the_kernels_run_on() {
    assert_eq!(backend_for::<Gf8B>(), fgf::backend_for::<Gf8B>());
    assert_eq!(backend_for::<Gf8D>(), fgf::backend_for::<Gf8D>());
    assert_eq!(backend_for::<Gf16>(), fgf::backend_for::<Gf16>());
    assert_eq!(backend_for::<Gf32>(), fgf::backend_for::<Gf32>());
    assert_eq!(backend_for::<Gf64>(), fgf::backend_for::<Gf64>());
}

#[test]
fn scalar_override_forces_scalar() {
    // The override is read once per process, so this arm only fires when the
    // suite itself is run under `SIMD_BACKEND=scalar` (as CI's backend sweep
    // does). Without the variable there is nothing to assert beyond the
    // pass-through above.
    if std::env::var("SIMD_BACKEND")
        .ok()
        .is_some_and(|v| v == "scalar")
    {
        assert_eq!(backend_for::<Gf8B>(), Backend::Scalar);
        assert_eq!(backend_for::<Gf64>(), Backend::Scalar);
    }
}

#[test]
fn backend_fingerprint_is_stable() {
    use std::io::Write;

    writeln!(
        std::io::stderr().lock(),
        "backend_selection requested={:?} gf8b={:?} gf8d={:?} gf16={:?} gf32={:?} gf64={:?}",
        std::env::var("SIMD_BACKEND").ok(),
        backend_for::<Gf8B>(),
        backend_for::<Gf8D>(),
        backend_for::<Gf16>(),
        backend_for::<Gf32>(),
        backend_for::<Gf64>(),
    )
    .expect("write backend report");

    fn hash_bytes(hash: &mut u64, bytes: &[u8]) {
        for &byte in bytes {
            *hash ^= u64::from(byte);
            *hash = hash.wrapping_mul(0x100_0000_01B3);
        }
    }

    let mut state = 0xBACC_E11D_5EED_u64;
    let mut matrix = Matrix::<Gf8B>::zeros(160, 160).unwrap();
    for row in 0..160 {
        for col in 0..160 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            matrix.set(row, col, Gf8B::decode(&[(state >> 56) as u8]));
        }
    }
    let ple = Ple::decompose(matrix);
    let mut hash = 0xCBF2_9CE4_8422_2325_u64;
    hash_bytes(&mut hash, &(ple.rank() as u64).to_le_bytes());
    for row in 0..ple.rows() {
        hash_bytes(&mut hash, ple.lu().row(row));
    }
    for perm in [ple.p(), ple.q()] {
        let mut image: Vec<usize> = (0..perm.len()).collect();
        perm.apply(&mut image);
        for index in image {
            hash_bytes(&mut hash, &(index as u64).to_le_bytes());
        }
    }
    for profile in [ple.pivot_rows(), ple.col_rank_profile()] {
        for &index in profile {
            hash_bytes(&mut hash, &(index as u64).to_le_bytes());
        }
    }
    assert_eq!(hash, 0xD3F8_C323_33AA_D204);
}

#[cfg(feature = "parallel")]
#[test]
fn parallel_row_dispatch_matches_field_kernel() {
    use gfm::internals::row_ops::mul_add as row_mul_add;

    for bytes in [2 * 1024 * 1024 - 1, 2 * 1024 * 1024, 4 * 1024 * 1024] {
        let src = vec![0xA7; bytes];
        let mut expected = vec![0x39; bytes];
        let mut actual = expected.clone();
        let factor = Gf8B::decode(&[0x53]);
        fgf::ops::mul_add::<Gf8B>(&mut expected, factor, &src);
        row_mul_add::<Gf8B>(&mut actual, factor, &src);
        assert_eq!(actual, expected, "row bytes {bytes}");
    }
}

/// A deterministic noise matrix with shape deliberately awkward for panel
/// arithmetic.
fn noise_matrix(rows: usize, cols: usize, seed: u64) -> Matrix<Gf8B> {
    use common::noise;
    Matrix::from_rows(rows, cols, &noise(rows * cols, seed)).unwrap()
}

#[test]
fn panel_width_does_not_change_the_decomposition() {
    let a = noise_matrix(37, 41, 0x11);
    let reference = Ple::decompose(a.clone());
    for width in [1, 2, 7, 16, 64] {
        let ple = Ple::decompose_with_panel_width(a.clone(), width);
        assert_eq!(ple.rank(), reference.rank(), "rank at width {width}");
        assert_eq!(ple.lu(), reference.lu(), "LU at width {width}");
        assert_eq!(ple.p(), reference.p(), "row perm at width {width}");
        assert_eq!(ple.q(), reference.q(), "col perm at width {width}");
    }
}

#[test]
fn bit_ple_plain_and_m4ri_agree() {
    use gfm::bits::{BitMatrix, Ple as BitPle, PleScratch as BitPleScratch};
    use gfm::internals::{BitMatrixInternals, BitPleInternals};

    // 61 x 67 straddles word and table boundaries.
    let (rows, cols) = (61usize, 67usize);
    let bits = common::noise(rows * cols, 0x44);
    let mut a = BitMatrix::zeros(rows, cols).unwrap();
    for (i, bit) in bits.iter().enumerate() {
        if bit & 1 == 1 {
            a.set(i / cols, i % cols, true);
        }
    }
    // Touch the physical-layout inspection so the facade stays exercised.
    assert_eq!(a.physical_row_index(0), 0);
    let reference = BitPle::decompose(a.clone(), &mut BitPleScratch::new());
    let plain = BitPle::decompose_plain(a.clone(), &mut BitPleScratch::new());
    let m4ri = BitPle::decompose_m4ri(a, &mut BitPleScratch::new());
    for (label, ple) in [("plain", &plain), ("m4ri", &m4ri)] {
        assert_eq!(ple.rank(), reference.rank(), "{label} rank");
        assert_eq!(ple.lu(), reference.lu(), "{label} LU");
        assert_eq!(ple.p(), reference.p(), "{label} row perm");
        assert_eq!(ple.q(), reference.q(), "{label} col perm");
    }
}

/// The backend the sharded coverage gate requires, from the `GFM_REQUIRE_TIER`
/// tier name (`crate.just`'s `TIERS` spelling).
fn required_backend(name: &str) -> Backend {
    match name {
        "v4x" => Backend::V4x,
        "v3_gfni_crypto" => Backend::V3GfniCrypto,
        "v3" => Backend::V3,
        "v2" => Backend::V2,
        "scalar" => Backend::Scalar,
        other => panic!("unknown tier name in GFM_REQUIRE_TIER: {other}"),
    }
}

#[test]
fn required_tier_executes() {
    // An unsupported SIMD_BACKEND request can fall back. Check the
    // per-field backend rather than assuming the requested tier ran.
    let tier = match std::env::var("GFM_REQUIRE_TIER") {
        Ok(tier) => tier,
        Err(std::env::VarError::NotPresent) => return,
        Err(err) => panic!("invalid GFM_REQUIRE_TIER: {err}"),
    };
    let expected = required_backend(&tier);
    // fgf 4.1.0's GF(2^32) and GF(2^64) towers have no v2 or v3 row kernels.
    let expected_wide = match expected {
        Backend::V2 | Backend::V3 => Backend::Scalar,
        _ => expected,
    };
    let check = |field: &'static str, resolved: Backend, expected: Backend| {
        assert_eq!(
            resolved, expected,
            "tier capability missing: required={tier} field={field} resolved={resolved:?}"
        );
    };
    check("Gf8B", backend_for::<Gf8B>(), expected);
    check("Gf8D", backend_for::<Gf8D>(), expected);
    check("Gf16", backend_for::<Gf16>(), expected);
    check("Gf32", backend_for::<Gf32>(), expected_wide);
    check("Gf64", backend_for::<Gf64>(), expected_wide);
}

#[cfg(feature = "parallel")]
#[test]
fn forced_parallel_row_dispatch_matches_field_kernel() {
    let src = common::noise(4096, 0x91);
    let mut parallel = common::noise(4096, 0x92);
    let mut serial = parallel.clone();
    let factor = Gf8D::decode(&[0x53]);
    fgf::ops::mul_add::<Gf8D>(&mut serial, factor, &src);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    pool.install(|| gfm::internals::row_ops::mul_add_parallel::<Gf8D>(&mut parallel, factor, &src));
    assert_eq!(parallel, serial);

    // An empty row has no chunks to schedule; the multiworker path must
    // return without asking the pool for zero-byte chunks.
    pool.install(|| {
        let mut empty: [u8; 0] = [];
        gfm::internals::row_ops::mul_add_parallel::<Gf8D>(&mut empty, factor, &[]);
        assert!(empty.is_empty());
    });
}
