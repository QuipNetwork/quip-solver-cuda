//! Dipolar admission and device errors.

use std::fmt;

use super::wire::MAX_TESTED_SIDE;

/// What the result may claim.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Evidence {
    /// Code tests and analytic fixtures. The table may be an oracle.
    #[default]
    Analytic,
    /// A measured physical claim. It needs a calibrated table.
    Physical,
}

/// Why a request, a state, or a run is refused.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum DipolarError {
    /// The parameter bytes do not parse or are out of bounds.
    Params,
    /// The instance metadata is not valid.
    Metadata(&'static str),
    /// The side is outside the tested sides.
    UntestedSide(u16),
    /// The request is malformed or has no feasible state.
    Request(String),
    /// A physical claim was requested, and the table has no calibration.
    Uncalibrated,
    /// The table commitment of the instance is not the rebuilt oracle table.
    CalibrationMismatch,
    /// The instance coefficients differ from the coefficients of the request.
    Coefficients,
    /// A state is not one `+1` or `-1` spin per node.
    Spins,
    /// A checked operation overflowed.
    Overflow,
    /// A move fails the direct check.
    Move(MoveFault),
    /// A state violates a requested constraint.
    Infeasible(Violations),
    /// The incremental score differs from the full recomputation.
    ScoreMismatch {
        /// The incremental score.
        incremental: i64,
        /// The recomputed score.
        full: i64,
    },
    /// A declared buffer budget is too small.
    Capacity {
        /// Memory domain that failed admission.
        domain: &'static str,
        /// Required bytes.
        needed: usize,
        /// Available bytes.
        available: usize,
    },
    /// A CUDA context, compiler, driver operation, or output check failed.
    Device(String),
}

impl fmt::Display for DipolarError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Params => f.write_str("the defects-static parameters do not parse"),
            Self::Metadata(why) => write!(f, "the defects-static metadata is invalid: {why}"),
            Self::UntestedSide(side) => write!(
                f,
                "side {side} is outside the tested sides 2 to {MAX_TESTED_SIDE}"
            ),
            Self::Request(why) => write!(f, "the defects-static request is refused: {why}"),
            Self::Uncalibrated => f.write_str(
                "insufficient physical evidence: the dipolar table has the oracle calibration, \
                 and a physical job needs a calibrated record",
            ),
            Self::CalibrationMismatch => {
                f.write_str("the table commitment is not the oracle table of the geometry")
            }
            Self::Coefficients => {
                f.write_str("the instance coefficients differ from the coefficients of the request")
            }
            Self::Spins => f.write_str("a state is not one +1 or -1 spin per node"),
            Self::Overflow => f.write_str("an energy overflows"),
            Self::Move(fault) => write!(f, "a move fails the direct check: {fault:?}"),
            Self::Infeasible(v) => write!(
                f,
                "a state violates {} labels and {} pins",
                v.labels, v.pins
            ),
            Self::ScoreMismatch { incremental, full } => write!(
                f,
                "the incremental score {incremental} differs from the full score {full}"
            ),
            Self::Capacity {
                domain,
                needed,
                available,
            } => write!(f, "{domain} capacity needs {needed} bytes, has {available}"),
            Self::Device(why) => write!(f, "CUDA dipolar failure: {why}"),
        }
    }
}

impl std::error::Error for DipolarError {}

/// Why a move fails the direct check.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoveFault {
    /// The move has no link.
    Empty,
    /// The move has more links than the lattice.
    TooLong,
    /// A link id is not a link of the lattice.
    UnknownLink(u32),
    /// A link appears twice.
    RepeatedLink(u32),
    /// A link is pinned.
    Pinned(u32),
    /// Two consecutive links share no vertex.
    NotAdjacent(u32),
    /// A link points against the walk in the current orientation.
    NotDirected(u32),
    /// The walk visits a vertex twice before it closes.
    RepeatedVertex(u32),
    /// The walk ends on a labeled vertex, so it changes that charge.
    ChargeChanged(u32),
}

/// The kind of a valid move.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoveKind {
    /// A directed cycle.
    Loop,
    /// A directed path between two free vertices.
    String,
}

/// The violated constraints of a state.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Violations {
    /// Labeled vertices whose charge differs from the label.
    pub labels: u32,
    /// Pinned links whose spin is not `+1`.
    pub pins: u32,
}

impl Violations {
    /// Whether the state meets every constraint.
    #[must_use]
    pub const fn feasible(self) -> bool {
        self.labels == 0 && self.pins == 0
    }
}
