//! gfm — Galois Field Math: matrices and linear systems over the finite
//! fields of `fgf`. Dense matrices hold over every field `fgf` packs into
//! byte lanes (`fgf::FieldBuffer`); bit-packed matrices cover GF(2).
//!
//! > `gfm` is a solver, not a codec. Field arithmetic and byte-buffer vector
//! > primitives come from `fgf`, not this crate. Sparse graph topology,
//! > Tanner-graph generation, and peeling over a graph as symbols arrive
//! > belong to `fgraph`; `hybrid`'s weight-one pivot rule is an elimination
//! > order inside this crate's solve. Wire formats, shard ownership, rate
//! > adaptation, degree distributions, and codec shells belong to consumers.
//! > This crate receives a matrix and returns facts about it.
//!
//! ## Example
//!
//! ```rust
//! use fgf::FiniteField;
//! use fgf::binary::{AES, Polynomial};
//! use gfm::dense::{Matrix, Ple, SolveScratch};
//!
//! type Gf8 = FiniteField<2, 8, Polynomial<AES>>;
//!
//! // x + y = 3 and y = 2, so x = 1.
//! let a = Matrix::<Gf8>::from_rows(2, 2, &[1, 1, 0, 1]).unwrap();
//! let rhs = Matrix::<Gf8>::from_rows(2, 1, &[3, 2]).unwrap();
//! let factor = Ple::decompose(a);
//! assert_eq!(factor.rank(), 2);
//!
//! let mut solution = Matrix::<Gf8>::zeros(2, 1).unwrap();
//! let mut solve_scratch = SolveScratch::new();
//! factor
//!     .solve_into(&rhs, &mut solution, &mut solve_scratch)
//!     .unwrap();
//! assert_eq!(solution.row(0), &[1]);
//! assert_eq!(solution.row(1), &[2]);
//! ```

#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]
#![warn(missing_docs, missing_debug_implementations)]
#![warn(clippy::pedantic)]
// Row and column counts arrive as `usize` and are routinely narrowed to
// `u32`/`u16` index types after geometry validation has bounded them; the
// truncation is checked at the validation boundary, not at every cast.
#![allow(clippy::cast_possible_truncation)]
#![allow(clippy::module_name_repetitions)]

extern crate alloc;

pub mod bits;
mod blocking;
pub mod dense;
mod error;
pub mod hybrid;
pub mod incremental;
// Compiled in every feature set; public reachability comes from `internals`.
mod inspection;
#[cfg(feature = "internals")]
pub mod internals;
mod row_ops;

pub use error::{CapacityError, InconsistentError, SingularError};
