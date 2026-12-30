//! Single-job sampling entry point.
//!
//! `sample_ising` drives the self-feeding kernel (see [`crate::streaming`])
//! through a dedicated one-nonce session: same kernels, same host-side
//! coefficient uploads/coloring as the streaming path, just without the 3-slot
//! rotation across multiple concurrent models. Energies are always scored
//! host-side with [`quip_protocol::scoring::energy_milli`] for consensus;
//! coefficients upload exactly at the coefficient plan's scale. The kernel's
//! energy tracking drives its internal accept/reject decisions during annealing.
//! A job that no path holds exactly is refused as [`SampleError::Unsupported`].

use crate::cuda_device::CudaDevice;
use crate::kernel::KernelKind;
use crate::streaming;
use quip_solver_core::{IsingGraph, SampleParams, SamplerResult};

pub use crate::sample_error::SampleError;

/// Run `num_reads` independent anneals on the GPU for one explicit problem.
///
/// # Errors
///
/// - [`SampleError::GraphTooLarge`] if `graph` has more nodes than the chosen
///   kernel's fixed-size state supports. Permanent — retrying cannot help.
/// - [`SampleError::ModelExceedsDeviceMemory`] if an msa session exceeds the
///   usable device memory read at open. Refused before device allocation.
/// - [`SampleError::Unsupported`] if no path holds the coefficients exactly.
///   MSA routes by calibrated density and VRAM footprint.
/// - [`SampleError::Cuda`] if opening the device or compiling its kernels failed.
/// - [`SampleError::OutOfMemory`] if the driver could not allocate device
///   memory — transient VRAM pressure, rejected per-job.
/// - [`SampleError::Driver`] if any other CUDA driver call failed while
///   allocating the session buffers, uploading the problem, launching, or
///   downloading results.
pub fn sample_ising(
    device: &CudaDevice,
    graph: &IsingGraph,
    params: &SampleParams,
    kernel: KernelKind,
) -> Result<Vec<SamplerResult>, SampleError> {
    streaming::sample_one(device, graph, params, kernel)
}
