//! Host preparation and bounded admission for the Otsuka cluster device layout.
//!
//! Validation and the strong/weak split follow the CPU Otsuka graph contract.
//! Family contexts come from the session after canonical metadata validation.
//! Preparation performs no CUDA calls.

/// On-demand device upload and bounded cluster anneals.
pub mod device;
mod graph;
mod prepare;
/// Family routing and production streaming for `quip-cuda-otsuka`.
pub mod sampler;
/// Lease-local salt screening for `quip-cuda-otsuka` (opt-in).
pub mod screen_lease;
mod work;

pub use graph::{GraphError, Model, Motifs, OtsukaGraph, Weights, PAIR_MILLI, STRONG_MILLI};
pub use prepare::{
    DeviceLayout, PrepareError, PreparedGraph, SpinError, MAX_ELL_ENTRIES, MAX_PACKED_NODES,
};
