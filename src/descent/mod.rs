//! Host descent after the MSA kernel, the `msa-nat-loop/1` policy of
//! `quip-cuda-msa-descent`.
//!
//! The policy matches the archived research pipeline
//! (new-pow/gpu/scripts/campaign_greedy.py:243-273):
//!
//! 1. Natural-move greedy descent on every raw read ([`greedy`]).
//! 2. The alternating natural-move and worm schedule ([`loop_descent`]) on
//!    the read with the lowest raw energy, the first on ties, seeded from the
//!    job seed.
//! 3. The loop state replaces the greedy state of that read when it is
//!    strictly lower, so the best returned energy is the greedy best unless
//!    the loop result is strictly lower.
//!
//! Every returned state is rescored exactly on the job graph. The tiles come
//! from `quip/charged-ice@1` metadata or are recovered from the couplings
//! ([`tiles`]).

pub mod greedy;
pub mod loop_descent;
mod milli;
mod policy;
mod sampler;
pub mod tiles;

pub use milli::milli;
pub use policy::{
    descend, job_ising, Descended, Plan, PlanError, Report, TileSource, MAX_DESCENT_EDGES,
    MAX_DESCENT_NODES, POLICY_ID,
};
pub use sampler::{family_tiles, MsaDescentSampler, MSA_DESCENT_SOLVER_ID};
