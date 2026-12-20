//! Reporting surfaces: error `Display` output carries the offending values
//! each error stores, and `Debug` summaries carry the shape facts a caller
//! needs to identify a value. Wording is not part of the contract.

use fgf::FiniteField;
use fgf::binary::{AES, Polynomial};
use gfm::bits::{BitMatrix, Ple as BitPle, PleScratch as BitPleScratch, SolveScratch as BitSolve};
use gfm::dense::{Matrix, Ple, SmallMatrix, SolveScratch};
use gfm::hybrid::{Hybrid, HybridPlanScratch};
use gfm::incremental::{Echelon, EchelonMode};
use gfm::{CapacityError, InconsistentError, SingularError};

type Gf8 = FiniteField<2, 8, Polynomial<AES>>;

/// Asserts `rendered` mentions every value in `values` as a decimal number.
fn mentions(rendered: &str, values: &[usize]) {
    for value in values {
        assert!(
            rendered.contains(&value.to_string()),
            "`{value}` missing from `{rendered}`"
        );
    }
}

#[test]
fn capacity_errors_report_their_operands() {
    let overflow = Matrix::<Gf8>::zeros(usize::MAX, 0).unwrap_err();
    let CapacityError { rows, cols, .. } = overflow;
    assert_eq!((rows, cols), (usize::MAX, 0));
    mentions(&overflow.to_string(), &[rows, cols]);

    let bits = BitMatrix::zeros(usize::MAX, 0).unwrap_err();
    let CapacityError { rows, cols, .. } = bits;
    assert_eq!((rows, cols), (usize::MAX, 0));
    mentions(&bits.to_string(), &[rows, cols]);

    let surfaced: &dyn core::error::Error = &overflow;
    assert!(surfaced.source().is_none());
}

#[test]
fn inconsistent_errors_report_their_operands() {
    let mut hybrid = Hybrid::<Gf8>::new(2, 1);
    hybrid.push_binary_row(&[], &[1]);
    let inconsistent = hybrid.solve().unwrap_err();
    let InconsistentError { row, .. } = inconsistent;
    assert_eq!(row, 0);
    mentions(&inconsistent.to_string(), &[row]);

    let surfaced: &dyn core::error::Error = &inconsistent;
    assert!(surfaced.source().is_none());
}

#[test]
fn singular_errors_report_their_operands() {
    let m = Matrix::<Gf8>::from_rows(3, 3, &[1, 0, 0, 0, 1, 0, 0, 0, 0]).unwrap();
    let singular = Ple::decompose(m)
        .inverse_into(&mut Matrix::<Gf8>::zeros(3, 3).unwrap())
        .unwrap_err();
    let SingularError { rank, order, .. } = singular;
    assert_eq!((rank, order), (2, 3));
    mentions(&singular.to_string(), &[rank, order]);

    let surfaced: &dyn core::error::Error = &singular;
    assert!(surfaced.source().is_none());
}

#[test]
fn dense_debug_summaries_carry_shapes() {
    let m = Matrix::<Gf8>::zeros(5, 7).unwrap();
    mentions(&format!("{m:?}"), &[5, 7]);
    Ple::decompose(m).redecompose(|view| {
        mentions(&format!("{view:?}"), &[5, 7]);
    });
    let ple = Ple::decompose(Matrix::<Gf8>::identity(6).unwrap());
    mentions(&format!("{ple:?}"), &[6]);
    let small = SmallMatrix::<Gf8, 9>::zeros();
    mentions(&format!("{small:?}"), &[9]);
    assert!(!format!("{:?}", SolveScratch::<Gf8>::new()).is_empty());
}

#[test]
fn bit_debug_summaries_carry_shapes() {
    let bits = BitMatrix::zeros(5, 7).unwrap();
    mentions(&format!("{bits:?}"), &[5, 7]);
    let ple = BitPle::decompose(BitMatrix::identity(6).unwrap(), &mut BitPleScratch::new());
    mentions(&format!("{ple:?}"), &[6]);
    assert!(!format!("{:?}", BitPleScratch::new()).is_empty());
    assert!(!format!("{:?}", BitSolve::new()).is_empty());
}

#[test]
fn streaming_and_hybrid_debug_summaries_carry_shapes() {
    let mut echelon = Echelon::<Gf8>::new(5, 1, EchelonMode::PropagateUnits).unwrap();
    echelon.absorb_unit(3, &[7]);
    mentions(&format!("{echelon:?}"), &[5]);
    let retained = echelon.retained_rows().next().unwrap();
    mentions(&format!("{retained:?}"), &[3]);

    let mut hybrid = Hybrid::<Gf8>::new(4, 1);
    for column in 0..4u32 {
        hybrid.push_binary_row(&[column], &[1]);
    }
    mentions(&format!("{hybrid:?}"), &[4]);
    let solution = hybrid.solve().unwrap();
    mentions(&format!("{solution:?}"), &[4]);
    let plan = hybrid.compile_plan();
    mentions(&format!("{plan:?}"), &[4]);
    assert!(!format!("{:?}", HybridPlanScratch::<Gf8>::new()).is_empty());
}
