//! The hybrid sparse→dense inactivation solver.
//!
//! A caller pushes sparse equations (binary or field-valued) with packed
//! symbol payloads; [`Hybrid::solve`] peels the sparse structure, inactivates
//! the columns that would otherwise cause fill, solves the small dense block
//! with [`crate::dense::Ple`], and back-substitutes. Inactivation is an
//! ordering, not a different computation: rank, the consistency verdict,
//! which columns are determined, and their values agree with a full dense
//! solve of the same system. Undetermined columns take a schedule-dependent
//! particular solution; they need not be zero or match any other solve.
//!
//! Payloads accept every lane the field decoder accepts; verification
//! compares decoded values, and solution values may keep noncanonical input
//! bytes.
//!
//! For repeated payload solves over a fixed coefficient system (including across
//! varying symbol lengths), [`Hybrid::compile_plan`] builds a reusable,
//! immutable [`HybridPlan`] executed with [`HybridPlanScratch`].

mod colindex;
mod deferred;
mod plan;
mod schedule;
pub(crate) mod solve;
mod source;
mod sparse;

pub use plan::{HybridPlan, HybridPlanScratch};
pub(crate) use solve::SolveStats;
pub use solve::{Hybrid, Solution};
pub use source::{SparseEquation, SparseEquationSource};
