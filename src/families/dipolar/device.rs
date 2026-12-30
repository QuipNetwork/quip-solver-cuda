//! On-demand dipolar kernel execution.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::{Arc, RwLock};
use std::time::Instant;

use crate::cuda_device::{compile_for_arch, device_arch, driver_version};
use cudarc::driver::{CudaContext, CudaFunction, CudaStream, LaunchConfig, PushKernelArg};
use quip_solver_core::families::{Declaration, FamilyClaim, FamilyContext};
use quip_solver_core::ising_generators::defects::DEFECTS_V1;
use quip_solver_core::{
    BackendIdentity, IsingGraph, SampleError, SampleParams, Sampler, SamplerResult, WarmStart,
};

use super::admission::Problem;
use super::capture::{validate_capture, DeviceCapture, Run};
use super::error::{DipolarError, Evidence};
use super::limits::{Schedule, KERNEL_THREADS, MAX_LINKS, MAX_VERTICES};

const SOURCE: &str = include_str!("../../../kernels/dipolar.cu");

/// Prepared oracle and on-demand kernel. No model buffers exist before admission.
pub struct DipolarDevice {
    problem: Problem,
    stream: Arc<CudaStream>,
    function: CudaFunction,
    setup_seconds: f64,
}

impl DipolarDevice {
    /// Open only the selected CUDA device and compile through the JIT cache.
    ///
    /// # Errors
    /// Returns a typed device error when context creation or compilation fails.
    pub fn open(device: usize, problem: Problem) -> Result<Self, DipolarError> {
        let started = Instant::now();
        let ctx = CudaContext::new(device).map_err(device_error)?;
        let arch = device_arch(&ctx);
        let module = crate::jit_cache::load_or_compile(
            &ctx,
            "dipolar",
            SOURCE,
            &[],
            &format!("sm_{arch}"),
            driver_version().map_err(device_error)?,
            0,
            || compile_for_arch(SOURCE, 0, arch, &[]),
        )
        .map_err(device_error)?;
        let function = module.load_function("quip_dipolar").map_err(device_error)?;
        Ok(Self {
            problem,
            stream: ctx.default_stream(),
            function,
            setup_seconds: started.elapsed().as_secs_f64(),
        })
    }

    /// The admitted host oracle.
    #[must_use]
    pub const fn problem(&self) -> &Problem {
        &self.problem
    }

    /// Search one independent replica per start and retain the entire batch.
    /// CPU-13 repair runs before upload. Unrepairable starts stay unchanged as
    /// infeasible reads. Every raw proposal is replayed through
    /// its direct move check, and every best and terminal state is rescored.
    ///
    /// # Errors
    /// Returns admission or device failures. Replica failures stay in the capture.
    pub fn run(
        &mut self,
        starts: &[Vec<i8>],
        schedule: &Schedule,
        seed: u64,
    ) -> Result<Run, DipolarError> {
        self.problem.admit(schedule, starts.len(), usize::MAX)?;
        let setup = Instant::now();
        let begin = self.problem.prepare_starts(starts)?;
        self.setup_seconds += setup.elapsed().as_secs_f64();
        self.run_prepared(starts, &begin, schedule, seed)
    }

    // Keep buffer allocation, the flat CUDA ABI, and downloads together.
    #[allow(clippy::too_many_lines)]
    fn run_prepared(
        &mut self,
        starts: &[Vec<i8>],
        begin: &[Vec<i8>],
        schedule: &Schedule,
        seed: u64,
    ) -> Result<Run, DipolarError> {
        let setup = Instant::now();
        let p = &self.problem;
        let n = p.nodes();
        let replicas = starts.len();
        let steps = schedule.proposals;
        p.admit(
            schedule,
            replicas,
            self.stream
                .context()
                .mem_get_info()
                .map_err(device_error)?
                .0,
        )?;
        let slots = replicas.checked_mul(steps).ok_or(DipolarError::Overflow)?;
        let enabled: Vec<i32> = begin
            .iter()
            .map(|start| p.violations(start).map(|v| i32::from(v.feasible())))
            .collect::<Result<_, _>>()?;
        let flat: Vec<i8> = begin.iter().flatten().copied().collect();
        let mut topology = Vec::with_capacity(n * 4 + MAX_VERTICES);
        for head in [false, true] {
            for e in 0..p.lattice.link_count() {
                let link = p.lattice.link(e).ok_or(DipolarError::Overflow)?;
                topology.push(
                    i32::try_from(if head { link.head } else { link.tail })
                        .map_err(|_| DipolarError::Overflow)?,
                );
            }
        }
        for &v in &p.request.positions {
            topology.push(i32::try_from(v).map_err(|_| DipolarError::Overflow)?);
        }
        topology.extend(p.pinned.iter().map(|&b| i32::from(b)));
        topology.extend(p.request.labels.iter().map(|l| i32::from(l.is_none())));
        topology.resize(n * 4 + MAX_VERTICES, 0);
        let h = self.stream.clone_htod(&p.h).map_err(device_error)?;
        let matrix = self
            .stream
            .clone_htod(&p.dense_matrix())
            .map_err(device_error)?;
        let topology = self.stream.clone_htod(&topology).map_err(device_error)?;
        let inputs = self.stream.clone_htod(&flat).map_err(device_error)?;
        let enabled = self.stream.clone_htod(&enabled).map_err(device_error)?;
        let mut finals = self
            .stream
            .alloc_zeros::<i8>(replicas * n)
            .map_err(device_error)?;
        let mut final_scores = self
            .stream
            .alloc_zeros::<i64>(replicas)
            .map_err(device_error)?;
        let mut terminal = self
            .stream
            .alloc_zeros::<i8>(replicas * n)
            .map_err(device_error)?;
        let mut terminal_scores = self
            .stream
            .alloc_zeros::<i64>(replicas)
            .map_err(device_error)?;
        let mut raw = self
            .stream
            .alloc_zeros::<i8>((slots * n).max(1))
            .map_err(device_error)?;
        let mut raw_scores = self
            .stream
            .alloc_zeros::<i64>(slots.max(1))
            .map_err(device_error)?;
        let mut moves = self
            .stream
            .alloc_zeros::<i32>((slots * MAX_LINKS).max(1))
            .map_err(device_error)?;
        let mut lengths = self
            .stream
            .alloc_zeros::<i32>(slots.max(1))
            .map_err(device_error)?;
        let mut accepted = self
            .stream
            .alloc_zeros::<i32>(slots.max(1))
            .map_err(device_error)?;
        let int = |v| i32::try_from(v).map_err(|_| DipolarError::Overflow);
        let (kn, kv, kp, km) = (
            int(n)?,
            int(p.request.labels.len())?,
            int(steps)?,
            int(schedule.max_move)?,
        );
        let mut launch = self.stream.launch_builder(&self.function);
        launch
            .arg(&kn)
            .arg(&kv)
            .arg(&kp)
            .arg(&km)
            .arg(&h)
            .arg(&matrix)
            .arg(&topology)
            .arg(&inputs)
            .arg(&enabled)
            .arg(&seed)
            .arg(&p.beta.0)
            .arg(&p.beta.1)
            .arg(&mut finals)
            .arg(&mut final_scores)
            .arg(&mut terminal)
            .arg(&mut terminal_scores)
            .arg(&mut raw)
            .arg(&mut raw_scores)
            .arg(&mut moves)
            .arg(&mut lengths)
            .arg(&mut accepted);
        let config = LaunchConfig {
            grid_dim: (
                u32::try_from(replicas).map_err(|_| DipolarError::Overflow)?,
                1,
                1,
            ),
            block_dim: (KERNEL_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let setup_seconds = setup.elapsed().as_secs_f64() + self.setup_seconds;
        self.setup_seconds = 0.0;
        let execution = Instant::now();
        // SAFETY: admission bounds replicas, nodes, vertices, and trace products.
        // Topology indices are validated by Problem::new. The ABI matches dipolar.cu.
        unsafe { launch.launch(config) }.map_err(device_error)?;
        let finals = self.stream.clone_dtoh(&finals).map_err(device_error)?;
        let scores = self
            .stream
            .clone_dtoh(&final_scores)
            .map_err(device_error)?;
        let terminal = self.stream.clone_dtoh(&terminal).map_err(device_error)?;
        let terminal_scores = self
            .stream
            .clone_dtoh(&terminal_scores)
            .map_err(device_error)?;
        let raw = self.stream.clone_dtoh(&raw).map_err(device_error)?;
        let raw_scores = self.stream.clone_dtoh(&raw_scores).map_err(device_error)?;
        let moves = self.stream.clone_dtoh(&moves).map_err(device_error)?;
        let lengths = self.stream.clone_dtoh(&lengths).map_err(device_error)?;
        let accepted = self.stream.clone_dtoh(&accepted).map_err(device_error)?;
        self.stream.synchronize().map_err(device_error)?;
        let device_seconds = execution.elapsed().as_secs_f64();
        let capture = DeviceCapture {
            finals,
            scores,
            terminal,
            terminal_scores,
            raw,
            raw_scores,
            moves,
            lengths,
            accepted,
        };
        let (reads, validation_seconds) =
            validate_capture(p, starts, begin, schedule, seed, &capture)?;
        Ok(Run {
            seed,
            reads,
            setup_seconds,
            device_seconds,
            validation_seconds,
        })
    }
}

fn device_error(error: impl fmt::Display) -> DipolarError {
    DipolarError::Device(error.to_string())
}

/// Capability identity, available without opening CUDA.
pub const CUDA_DIPOLAR_IDENTITY: BackendIdentity = BackendIdentity {
    backend: quip_proto::v1::Backend::Cuda,
    algorithm: quip_proto::v1::Algorithm::Dipolar,
    max_nodes: 24,
    max_edges: 276,
    features: &["streaming"],
    adapt: quip_solver_core::adapt::AdaptBounds {
        min_sweeps: 16,
        max_sweeps: 256,
        min_reads: 4,
        max_reads: 16,
        reads_solution_min_factor: 0,
        reads_solution_max_factor: 0,
        reads_solution_floor_factor: 0,
    },
    limits: quip_solver_core::ModelLimits {
        max_degree: Some(23),
        max_local_field_milli: None,
        exact_resolution_milli: Some(1),
    },
};

const CLAIMS: &[FamilyClaim] = &[FamilyClaim {
    revisions: &[DEFECTS_V1],
    only_params: &[],
}];

pub(super) fn run_batch(
    problem: Problem,
    device: usize,
    starts: &[Vec<i8>],
    schedule: &Schedule,
    seed: u64,
) -> Result<Run, DipolarError> {
    let setup = Instant::now();
    problem.admit(schedule, starts.len(), usize::MAX)?;
    let begin = problem.prepare_starts(starts)?;
    if begin
        .iter()
        .all(|s| problem.violations(s).is_ok_and(|v| !v.feasible()))
    {
        let setup_seconds = setup.elapsed().as_secs_f64();
        let (reads, validation_seconds) = validate_capture(
            &problem,
            starts,
            &begin,
            schedule,
            seed,
            &DeviceCapture::default(),
        )?;
        return Ok(Run {
            seed,
            reads,
            setup_seconds,
            device_seconds: 0.0,
            validation_seconds,
        });
    }
    let repair_seconds = setup.elapsed().as_secs_f64();
    let mut device = DipolarDevice::open(device, problem)?;
    device.setup_seconds += repair_seconds;
    device.run_prepared(starts, &begin, schedule, seed)
}

/// Session sampler. Construction and capability discovery do not open a device.
/// Only validated defects-static revision 1 jobs can reach CUDA.
pub struct DipolarSampler {
    device: usize,
    pub(super) evidence: RwLock<Result<Evidence, String>>,
}

impl DipolarSampler {
    /// Bind future family jobs to a visible CUDA device index.
    #[must_use]
    pub fn new(device: usize) -> Self {
        Self {
            device,
            evidence: RwLock::new(Ok(Evidence::Analytic)),
        }
    }
}

impl Sampler for DipolarSampler {
    fn sample(
        &self,
        _graph: &IsingGraph,
        _params: &SampleParams,
    ) -> Result<Vec<SamplerResult>, SampleError> {
        Err(SampleError::Declined(
            "quip-cuda-dipolar accepts only validated quip/defects-static@1 jobs".into(),
        ))
    }

    fn accepts_warm_start() -> bool {
        true
    }
    fn accepts_family_metadata() -> bool {
        true
    }

    // An exact coefficient comparison is the admission contract.
    #[allow(clippy::float_cmp)]
    fn sample_family(
        &self,
        graph: &IsingGraph,
        params: &SampleParams,
        warm: Option<&WarmStart>,
        family: &FamilyContext,
    ) -> Result<Vec<SamplerResult>, SampleError> {
        let decline = |e: DipolarError| SampleError::Declined(e.to_string());
        if family.family_id() != DEFECTS_V1.family_id || family.revision() != DEFECTS_V1.revision {
            return self.sample(graph, params);
        }
        let evidence = self
            .evidence
            .read()
            .map_err(|_| SampleError::Declined("settings lock poisoned".into()))?
            .clone()
            .map_err(SampleError::Declined)?;
        let setup = Instant::now();
        let problem =
            Problem::for_instance(family.params(), family.instance(), evidence).map_err(decline)?;
        // Compare every coefficient and edge, not only the dimensions.
        if graph.h.len() != problem.nodes()
            || graph.edges.len() != problem.edges.len()
            || !graph
                .h
                .iter()
                .zip(&problem.h)
                .all(|(&a, &b)| a == milli_units(b))
            || !graph
                .j
                .iter()
                .zip(&problem.j)
                .all(|(&a, &b)| a == milli_units(b))
            || graph.j.len() != problem.j.len()
            || !graph
                .edges
                .iter()
                .zip(&problem.edges)
                .all(|(&(a, b), &(c, d))| a == c as usize && b == d as usize)
        {
            return Err(SampleError::Declined(
                "the family instance differs from the job graph or precision".into(),
            ));
        }
        let schedule = Schedule {
            proposals: params.num_sweeps.max(1).saturating_mul(problem.nodes()),
            ..Schedule::default()
        };
        let count = warm.map_or(params.num_reads, |w| w.spins.len());
        problem
            .admit(&schedule, count, usize::MAX)
            .map_err(decline)?;
        let starts = match warm {
            Some(w) => w.spins.clone(),
            None => vec![problem.start_state().map_err(decline)?; count],
        };
        let mut capture =
            run_batch(problem, self.device, &starts, &schedule, params.seed).map_err(decline)?;
        capture.setup_seconds =
            setup.elapsed().as_secs_f64() - capture.device_seconds - capture.validation_seconds;
        capture.log();
        let mut results = Vec::with_capacity(capture.reads.len());
        for read in capture.reads {
            if let Some(error) = read.error {
                return Err(SampleError::Declined(format!(
                    "replica {} proposal {:?}: {}",
                    error.replica, error.proposal, error.error
                )));
            }
            let canonical =
                quip_protocol::scoring::energy_milli(&read.spins, &graph.h, &graph.j, &graph.edges);
            if Ok(canonical) != read.energy {
                return Err(SampleError::Declined(format!(
                    "replica {} canonical score differs",
                    read.replica
                )));
            }
            results.push(SamplerResult {
                spins: read.spins,
                energy_milli: read.energy.map_err(decline)?,
            });
        }
        Ok(results)
    }

    fn declaration() -> Declaration {
        Declaration {
            solver_id: "quip-cuda-dipolar/1",
            generated: CLAIMS,
            accepted: CLAIMS,
        }
    }

    fn apply_config(&self, backend_toml: &str) {
        #[derive(serde::Deserialize, Default)]
        struct Config {
            evidence: Option<String>,
            #[serde(flatten)]
            common: BTreeMap<String, toml::Value>,
        }
        let parsed = toml::from_str::<Config>(backend_toml)
            .map_err(|e| e.to_string())
            .and_then(|c| {
                quip_solver_core::config::warn_unknown_fields(
                    "cuda-dipolar",
                    c.common.keys().filter(|k| k.as_str() != "num_sweeps"),
                );
                match c.evidence.as_deref() {
                    None | Some("analytic") => Ok(Evidence::Analytic),
                    Some("physical") => Ok(Evidence::Physical),
                    Some(_) => Err("evidence must be analytic or physical".into()),
                }
            });
        if let Ok(mut current) = self.evidence.write() {
            *current = parsed;
        }
    }
}

// All admitted values are below 2^53 by the coefficient admission bound.
#[allow(clippy::cast_precision_loss)]
fn milli_units(value: i64) -> f64 {
    value as f64 / 1000.0
}
