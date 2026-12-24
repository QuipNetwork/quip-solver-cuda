//! Host planning for a self-feeding session.
//!
//! Shape, storage, and capacity run before any device allocation.

use super::{check_real_session_fields, to_kernel_i32, SessionArithmetic};
use crate::capacity;
use crate::coefficients::CoefficientPath;
use crate::cuda_device::{CudaDevice, MsaLane};
use crate::kernel::KernelKind;
use crate::sample_error::SampleError;
use crate::topology::SelfFeedingTopology;
use quip_solver_core::IsingGraph;

/// Repeated inputs for one host planning decision.
#[derive(Clone, Copy)]
pub(super) struct PlanRequest<'a> {
    /// Open device whose limits and shared-memory caps bound the model.
    pub(super) device: &'a CudaDevice,
    /// Kernel the session will launch.
    pub(super) kernel: KernelKind,
    /// Reads reserved for each nonce.
    pub(super) reads: usize,
    /// Beta rungs reserved for each slot.
    pub(super) betas: usize,
    /// Coefficient path and optional forced MSA lane.
    pub(super) arithmetic: SessionArithmetic,
}

impl<'a> PlanRequest<'a> {
    pub(super) const fn new(
        device: &'a CudaDevice,
        kernel: KernelKind,
        reads: usize,
        betas: usize,
        arithmetic: SessionArithmetic,
    ) -> Self {
        Self {
            device,
            kernel,
            reads,
            betas,
            arithmetic,
        }
    }
}

#[cfg(test)]
thread_local! {
    pub(super) static PAIR_SCAN_COUNT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn has_repeated_pairs(graph: &IsingGraph) -> Result<bool, SampleError> {
    #[cfg(test)]
    PAIR_SCAN_COUNT.set(PAIR_SCAN_COUNT.get() + 1);
    let n = graph.num_nodes();
    let nnz = n
        .checked_mul(n)
        .ok_or_else(|| SampleError::Unsupported("dense matrix size overflow".into()))?;
    to_kernel_i32("dense matrix elements", nnz)?;
    let mut seen = vec![0u8; nnz.div_ceil(8)];
    for &(u, v) in graph.edges.iter() {
        if u >= n || v >= n {
            return Err(SampleError::Unsupported(
                "dense edge endpoint is outside the graph".into(),
            ));
        }
        let pair = u.min(v) * n + u.max(v);
        if seen[pair / 8] & (1 << (pair % 8)) != 0 {
            return Ok(true);
        }
        seen[pair / 8] |= 1 << (pair % 8);
    }
    Ok(false)
}

pub(super) fn session_shape_and_storage(
    limits: &capacity::DeviceLimits,
    kernel: KernelKind,
    graph: &IsingGraph,
    forced: Option<capacity::Storage>,
    reads: usize,
    betas: usize,
    precision: capacity::Precision,
) -> Result<(capacity::ModelShape, capacity::Storage), SampleError> {
    let n = graph.num_nodes();
    let mut degrees = vec![0usize; n];
    for &(u, v) in graph.edges.iter() {
        if let Some(degree) = degrees.get_mut(u) {
            *degree += 1;
        }
        if v != u {
            if let Some(degree) = degrees.get_mut(v) {
                *degree += 1;
            }
        }
    }
    let max_degree = degrees.into_iter().max().unwrap_or(0);
    let shape = capacity::ModelShape {
        nodes: n,
        couplers: graph.edges.len(),
        max_degree,
    };
    let mut storage = forced
        .unwrap_or_else(|| capacity::route_storage(kernel, shape, precision, reads, betas, limits));
    // Automatic dense candidates fall back to sparse on repeated coupler pairs.
    if forced.is_none() && storage == capacity::Storage::Dense && has_repeated_pairs(graph)? {
        storage = capacity::Storage::Sparse;
    }
    Ok((shape, storage))
}

/// Dense matrices use row-major positions. Gibbs uses one node per colour.
pub(super) fn session_topology(
    request: &PlanRequest<'_>,
    graph: &IsingGraph,
    forced: Option<capacity::Storage>,
) -> Result<SelfFeedingTopology, SampleError> {
    let PlanRequest {
        device,
        kernel,
        reads,
        betas,
        arithmetic,
    } = *request;
    let n = graph.num_nodes();
    let (shape, storage) = session_shape_and_storage(
        &device.limits,
        kernel,
        graph,
        forced,
        reads,
        betas,
        capacity::Precision::from_plan(arithmetic.coefficients, true),
    )?;
    check_model_capacity(request, shape, storage)?;
    if storage == capacity::Storage::Sparse {
        let topology = SelfFeedingTopology::build(graph);
        check_real_session_fields(kernel, arithmetic.coefficients.path, &topology, graph)?;
        return Ok(topology);
    }
    let nnz = n
        .checked_mul(n)
        .ok_or_else(|| SampleError::Unsupported("dense matrix size overflow".into()))?;
    to_kernel_i32("dense matrix elements", nnz)?;
    // Automatic dense routes already passed the pair scan.
    let mut seen = forced.is_some().then(|| vec![0u8; nnz.div_ceil(8)]);
    let mut edge_pos = Vec::with_capacity(graph.edges.len());
    for &(u, v) in graph.edges.iter() {
        if u >= n || v >= n {
            return Err(SampleError::Unsupported(
                "dense edge endpoint is outside the graph".into(),
            ));
        }
        let ij = u * n + v;
        let ji = v * n + u;
        if let Some(seen) = &mut seen {
            if seen[ij / 8] & (1 << (ij % 8)) != 0 {
                return Err(SampleError::Unsupported(
                    "dense storage requires unique couplers".into(),
                ));
            }
            seen[ij / 8] |= 1 << (ij % 8);
            seen[ji / 8] |= 1 << (ji % 8);
        }
        edge_pos.push((u32::try_from(ij).unwrap(), u32::try_from(ji).unwrap()));
    }
    let topology = SelfFeedingTopology {
        n,
        nnz,
        row_ptr: vec![],
        col_ind: vec![],
        edge_pos,
        colors: if kernel == KernelKind::Gibbs {
            crate::topology::ColorBlocks::serial(n)
        } else {
            crate::topology::ColorBlocks {
                starts: vec![],
                counts: vec![],
                nodes: vec![],
                num_colors: 0,
            }
        },
    };
    check_real_session_fields(kernel, arithmetic.coefficients.path, &topology, graph)?;
    Ok(topology)
}

/// Check session capacity before taking streams or allocating device buffers.
pub(super) fn check_model_capacity(
    request: &PlanRequest<'_>,
    shape: capacity::ModelShape,
    storage: capacity::Storage,
) -> Result<(), SampleError> {
    let PlanRequest {
        device,
        kernel,
        reads,
        betas,
        arithmetic,
    } = PlanRequest {
        arithmetic: request.arithmetic.normalized(),
        ..*request
    };
    let n = shape.nodes;
    let plan = arithmetic.coefficients;
    // The legacy f32 lane still holds i32 coefficients but omits integer tables.
    let precision = if kernel == KernelKind::Msa
        && plan.path == CoefficientPath::Wide
        && arithmetic.msa_lane == Some(MsaLane::F32)
    {
        capacity::Precision::Float32
    } else {
        capacity::Precision::from_plan(plan, true)
    };
    let footprint = if kernel == KernelKind::Sa {
        capacity::sa_footprint(shape, precision, storage, reads, betas, &device.limits)
    } else if kernel == KernelKind::Gibbs {
        capacity::gibbs_footprint_with_shared_cap(
            shape,
            precision,
            storage,
            reads,
            betas,
            &device.limits,
            device.gibbs_shared_spins_cap,
        )
    } else {
        capacity::msa_footprint_with_shared_cap(
            shape,
            precision,
            storage,
            reads,
            betas,
            &device.limits,
            device.msa_shared_spins_cap,
        )
    };
    let required_bytes = footprint.total();
    let available_bytes = device.limits.usable_bytes();
    if required_bytes > available_bytes {
        return Err(SampleError::ModelExceedsDeviceMemory {
            nodes: shape.nodes,
            couplers: shape.couplers,
            required_bytes,
            available_bytes,
            instances: footprint.instances,
        });
    }
    // Defense in depth: the backend identity's `max_nodes` already rejects
    // an oversized job in `job.rs` before it reaches the sampler. This
    // catches any future drift between what the identity advertises and
    // the capacity the kernel was actually compiled for, before it becomes
    // a kernel-side buffer overrun instead of a clean error.
    if n > device.max_nodes {
        return Err(SampleError::GraphTooLarge {
            n,
            limit: device.max_nodes,
        });
    }
    Ok(())
}

pub(super) fn check_session_capacity(
    request: &PlanRequest<'_>,
    topology: &SelfFeedingTopology,
) -> Result<(), SampleError> {
    check_model_capacity(
        request,
        capacity::ModelShape {
            nodes: topology.n,
            couplers: topology.edge_pos.len(),
            max_degree: topology.max_degree(),
        },
        if topology.row_ptr.is_empty() {
            capacity::Storage::Dense
        } else {
            capacity::Storage::Sparse
        },
    )
}
