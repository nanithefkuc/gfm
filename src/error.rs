//! Error types, one small struct per failure condition.
//!
//! Hand-rolled, matching the rest of the stack. Each type carries the values
//! that describe its condition, so a caller can report or recover without
//! re-running the check.
//!
//! Note what is *not* an error: rank deficiency, a zero determinant, an
//! empty kernel, and division by zero (`inv(0) == 0` is inherited from
//! `fgf` and is total). Only unrepresentable geometry, an inconsistent
//! system, and a singular square solve or inverse request are errors.

use core::fmt;

/// The requested matrix geometry cannot be represented.
///
/// Every dimension product is checked before a matrix of that geometry is
/// built, so receiving this error means no such matrix exists.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct CapacityError {
    /// Requested row count.
    pub rows: usize,
    /// Requested column count.
    pub cols: usize,
}

impl fmt::Display for CapacityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "matrix geometry ({}, {}) exceeds the representable capacity",
            self.rows, self.cols
        )
    }
}

impl core::error::Error for CapacityError {}

/// The system has no solution.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct InconsistentError {
    /// Original input equation index (row of `A`, or push order in
    /// [`crate::hybrid::Hybrid`]) that contradicts the equations the solver
    /// kept as its basis.
    pub row: usize,
}

impl fmt::Display for InconsistentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "system is inconsistent at row {}", self.row)
    }
}

impl core::error::Error for InconsistentError {}

/// A square solve or inverse was requested of a matrix that is not full rank.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct SingularError {
    /// Rank found by the factorization.
    pub rank: usize,
    /// Order (side length) of the square matrix.
    pub order: usize,
}

impl fmt::Display for SingularError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "matrix is singular: rank {} of order {}",
            self.rank, self.order
        )
    }
}

impl core::error::Error for SingularError {}
