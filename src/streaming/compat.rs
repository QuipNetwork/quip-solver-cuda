//! Which jobs can share one running self-feeding session.

use super::planning::{session_topology, PlanRequest};
use super::{build_planned_beta_schedule, SelfFeedingSession, SessionArithmetic};
use crate::coefficients;
use crate::cuda_device::{CudaDevice, MsaLane};
use crate::kernel::KernelKind;
use crate::sample_error::SampleError;
use quip_solver_core::{IsingGraph, StreamJob};
use std::sync::Arc;

/// Structural + sampling-config identity a self-feeding session is built
/// for. A job can reuse the running session iff it matches: same graph
/// (topology, so the CSR/coloring/edge positions stay valid) and same rung
/// count (so its ladder fits its slot). The beta range and the schedule kind
/// are the job's own: every slot carries its ladder. `num_reads` only needs
/// to fit under the session's established per-slot capacity.
#[derive(Clone)]
pub(super) struct SessionKey {
    n: usize,
    edges: Arc<[(usize, usize)]>,
    reads_per_nonce: usize,
    num_sweeps: usize,
    sweeps_per_beta: usize,
    /// Path and scale every job in the session runs at. A job on another
    /// path needs another kernel.
    pub(super) plan: SessionArithmetic,
    kernel: KernelKind,
}

/// Arithmetic validated for one admitted job.
#[derive(Clone, Copy)]
pub(super) struct JobPlan {
    pub(super) arithmetic: SessionArithmetic,
}

impl SessionKey {
    pub(super) fn seed(
        job: &StreamJob,
        reads_per_nonce: usize,
        kernel: KernelKind,
        msa_lane: Option<MsaLane>,
    ) -> Result<Self, String> {
        let plan = coefficients::plan(kernel, &job.graph)?;
        Ok(Self {
            n: job.graph.h.len(),
            edges: job.graph.edges.clone(),
            reads_per_nonce,
            num_sweeps: job.params.num_sweeps,
            sweeps_per_beta: job.params.sweeps_per_beta.max(1),
            plan: SessionArithmetic {
                coefficients: plan,
                msa_lane,
            },
            kernel,
        })
    }

    pub(super) fn build_session<'a>(
        &self,
        device: &'a CudaDevice,
        graph: &IsingGraph,
        nonces: usize,
        betas: usize,
    ) -> Result<SelfFeedingSession<'a>, SampleError> {
        let topology = session_topology(
            &PlanRequest {
                device,
                kernel: self.kernel,
                reads: self.reads_per_nonce,
                betas,
                arithmetic: self.plan,
            },
            graph,
            None,
        )?;
        SelfFeedingSession::build(
            device,
            self.kernel,
            topology,
            nonces,
            self.reads_per_nonce,
            betas,
            self.plan,
        )
    }

    pub(super) fn plan_for(&self, job: &StreamJob) -> Result<JobPlan, String> {
        coefficients::plan(self.kernel, &job.graph).map(|coefficients| JobPlan {
            arithmetic: SessionArithmetic {
                coefficients,
                msa_lane: self.plan.msa_lane,
            },
        })
    }

    pub(super) fn matches(&self, job: &StreamJob, plan: JobPlan) -> bool {
        self.n == job.graph.h.len()
            && self.edges == job.graph.edges
            && self.num_sweeps == job.params.num_sweeps
            && self.sweeps_per_beta == job.params.sweeps_per_beta.max(1)
            && self.plan == plan.arithmetic
            && job.params.num_reads.max(1) <= self.reads_per_nonce
    }

    /// The ladder `job` runs in its slot. `job` matches this key, so the
    /// rung count is the session's.
    pub(super) fn ladder(&self, job: &StreamJob) -> Result<Vec<f32>, SampleError> {
        build_planned_beta_schedule(&job.graph, &job.params, self.plan.coefficients)
            .map(|(ladder, _)| ladder)
    }
}
