//! Backend identities and the adapt envelopes the CUDA miners advertise.

use crate::capacity;
use crate::coefficients;
use crate::kernel::KernelKind;
use quip_solver_core::quip_proto::v1::Backend;
use quip_solver_core::{
    BackendIdentity, ModelLimits, EXACT_COEFFICIENTS_FEATURE, LINEAR_SCHEDULE_FEATURE,
};

/// Features every kernel advertises: a real `sample_stream` override, the NVML
/// governor, exact coefficient uploads, and a host-built ladder that honours
/// `SampleParams::schedule`.
const FEATURES: &[&str] = &[
    "streaming",
    "governor",
    EXACT_COEFFICIENTS_FEATURE,
    LINEAR_SCHEDULE_FEATURE,
];

/// CUDA adapt envelope (from `GPU/cuda_miner.py`).
const CUDA_ADAPT: quip_solver_core::adapt::AdaptBounds = quip_solver_core::adapt::AdaptBounds {
    min_sweeps: 256,
    max_sweeps: 2048,
    min_reads: 64,
    max_reads: 256,
    reads_solution_min_factor: 0,
    reads_solution_max_factor: 0,
    reads_solution_floor_factor: 0,
};

/// Narrow a resolved node or coupler limit to the wire type.
///
/// Saturating is safe: every value reaching here comes from the capacity
/// model ([`capacity::resolve`], [`capacity::advertised_couplers`]), which
/// bounds it by kernel index widths or the device memory budget, below
/// `u32::MAX`.
fn identity_limit(limit: usize) -> u32 {
    u32::try_from(limit).unwrap_or(u32::MAX)
}

/// Backend identity for `quip-cuda-sa` at its device-memory node limit,
/// optionally reduced by `--max-nodes`, and its device-memory coupler limit
/// ([`capacity::advertised_couplers`]). Each model also passes admission
/// with its own topology, coefficient width, and beta schedule.
#[must_use]
pub fn cuda_sa_identity(max_nodes: usize, max_edges: usize) -> BackendIdentity {
    BackendIdentity {
        backend: Backend::Cuda,
        algorithm: KernelKind::Sa.algorithm(),
        max_nodes: identity_limit(max_nodes),
        max_edges: identity_limit(max_edges),
        features: FEATURES,
        adapt: CUDA_ADAPT,
        // SA has no degree bound (`Some(0)` is unbounded).
        limits: ModelLimits {
            max_degree: Some(0),
            // The wide path holds a local field up to WIDE_MAX_FIELD milli. Advertise
            // one milli less because quip-solver-core 0.0.3's --solve conversion
            // (encoding::float_milli) does not round: 536870.91 units does not multiply
            // to a whole milli in f64, while 536870.909 does.
            max_local_field_milli: Some(
                u32::try_from(coefficients::WIDE_MAX_FIELD - 1).unwrap_or(u32::MAX),
            ),
            exact_resolution_milli: Some(1),
        },
    }
}

/// Adapt envelope for `quip-cuda-msa` at `max_reads` reads per nonce.
///
/// Reads are pinned: `min_reads` equals `max_reads`, so the controller in
/// `quip_solver_core::adapt` hands out exactly this count rather than scaling
/// it with difficulty. The kernel packs 64 replicas into each 64-bit word, so
/// the count is 64 per replica word the device's opt-in shared memory holds —
/// 128 on a 99 KB card at Zephyr scale, 64 on a 64 KB Turing card.
/// `tests/headless_api.rs` pins the numbers together.
///
/// Sweeps are far cheaper than in `sa.cu` (one bitwise update serves 64
/// replicas), so the envelope runs deeper: measured on an RTX 5090 Laptop
/// against 24 `advantage2-system1` problems (MR !26), the deep-solution rate
/// keeps improving through 29568 sweeps.
#[must_use]
pub const fn cuda_msa_adapt(max_reads: u32) -> quip_solver_core::adapt::AdaptBounds {
    quip_solver_core::adapt::AdaptBounds {
        min_sweeps: 7392,
        max_sweeps: 29568,
        min_reads: max_reads,
        max_reads,
        reads_solution_min_factor: 0,
        reads_solution_max_factor: 0,
        reads_solution_floor_factor: 0,
    }
}

/// Backend identity for `quip-cuda-msa` at a resolved capacity.
///
/// Node and edge limits come from the device's Binary footprint. Spins past
/// shared memory spill to global memory. Each axis is an independent bound,
/// and the session checks the full model footprint before allocating.
#[must_use]
pub fn cuda_msa_identity(max_nodes: usize, max_edges: usize) -> BackendIdentity {
    BackendIdentity {
        backend: Backend::Cuda,
        algorithm: KernelKind::Msa.algorithm(),
        max_nodes: identity_limit(max_nodes),
        max_edges: u32::try_from(max_edges).unwrap_or(u32::MAX),
        features: FEATURES,
        adapt: cuda_msa_adapt(u32::try_from(capacity::MSA_MAX_READS).unwrap_or(u32::MAX)),
        // Unit models run the unit-weight kernel (by sign, 64 lanes per word).
        // Other models run the weighted kernel at the model's own scale, up to a
        // local field of 2^24 - 1 milli at scale 1, the worst case.
        limits: ModelLimits {
            max_degree: None,
            max_local_field_milli: Some(
                u32::try_from(coefficients::MSA_WEIGHTED_MAX_FIELD).unwrap_or(u32::MAX),
            ),
            exact_resolution_milli: Some(1),
        },
    }
}

/// Backend identity for `quip-cuda-msa` and `quip-cuda-msa-descent` on a
/// device with `limits`, the node limit optionally reduced by `--max-nodes`
/// but never below [`capacity::MSA_DEFAULT_NODES`]. Reads per nonce follow
/// the device's opt-in shared memory ([`cuda_msa_adapt`]).
#[must_use]
pub fn cuda_msa_identity_at(
    limits: &capacity::DeviceLimits,
    max_nodes: Option<usize>,
) -> BackendIdentity {
    let reads = capacity::max_reads(KernelKind::Msa, limits);
    let nodes = capacity::advertised_nodes(
        KernelKind::Msa,
        max_nodes.unwrap_or(usize::MAX),
        Some(limits),
    );
    let mut identity = cuda_msa_identity(
        nodes,
        capacity::advertised_couplers(KernelKind::Msa, limits),
    );
    identity.adapt = cuda_msa_adapt(u32::try_from(reads).unwrap_or(128));
    identity
}

/// Backend identity for `quip-cuda-gibbs` at its device-memory node and
/// coupler limits ([`capacity::advertised_nodes`],
/// [`capacity::advertised_couplers`]), the node limit optionally reduced by
/// `--max-nodes`. Each model also passes admission on its own footprint.
#[must_use]
pub fn cuda_gibbs_identity(max_nodes: usize, max_edges: usize) -> BackendIdentity {
    BackendIdentity {
        backend: Backend::Cuda,
        algorithm: KernelKind::Gibbs.algorithm(),
        max_nodes: identity_limit(max_nodes),
        max_edges: identity_limit(max_edges),
        features: FEATURES,
        adapt: CUDA_ADAPT,
        // The int8 bound is per coefficient at the model's own scale, which no
        // binary-wide field limit expresses: the binary refuses per job.
        limits: ModelLimits {
            max_degree: Some(0),
            max_local_field_milli: None,
            exact_resolution_milli: Some(1),
        },
    }
}
