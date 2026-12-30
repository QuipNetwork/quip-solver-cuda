//! Host schedule shared by the sampler and the device driver.
//!
//! Construction and launch iteration stay with the sampler. This module owns
//! only the schedule value so neither side imports the other to name it.

/// Host schedule shared by real and fake launch drivers.
#[doc(hidden)]
#[derive(Debug)]
pub struct ClusterWork {
    /// Independent reads, in request order.
    pub reads: usize,
    pub(crate) seed: u64,
    pub(crate) betas: Vec<f32>,
    pub(crate) sweeps_per_beta: usize,
}
