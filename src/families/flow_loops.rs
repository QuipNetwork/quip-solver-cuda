//! Independent constrained CUDA chains for F-static and adapted P.
//!
//! CPU-12 ec84be8a, src/families/flow_loops.rs:1-55 defines the conserved
//! moves and score. This policy uses fixed work and strict improvements.
//! Every returned replica receives an independent direct check and exact
//! original-model rescore. Replica positions always retain start order.
//! The deterministic policy ignores the session seed and sweep count.
//! Cold reads are identical copies of the exact baseline orientation.

mod device;
mod model;
mod sampler;
pub mod task;

pub use model::{score, FlowProblem, FlowRun, LoopError, LoopLayout, Score};
pub use sampler::{FlowLoopsSampler, CUDA_FLOW_LOOPS_IDENTITY};
pub use task::{
    orient, parse_charges, parse_incidence, parse_link_costs, FlowError, LinkCosts, LinkTask, Mode,
    Outcome, TaskError,
};

impl FlowProblem {
    /// Run independent fixed-work chains. Every replica is returned in start order.
    ///
    /// # Errors
    /// Rejects admission, driver, compilation, or direct-check failures.
    pub fn run(
        &self,
        device: usize,
        starts: &[Vec<i8>],
        passes: u32,
    ) -> Result<model::FlowRun, model::LoopError> {
        self.admit(starts, passes, usize::MAX)?;
        device::run(self, device, starts, passes)
    }
}
