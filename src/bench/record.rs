use crate::schema::{BenchRecord, Part, Scope, Source};
use crate::streaming::DeviceTimings;

/// One point in the bench config grid.
pub struct CellConfig {
    /// Reads per model.
    pub reads: u64,
    /// `num_sweeps` requested.
    pub num_sweeps: u64,
    /// Sweeps per beta rung, as actually used (post `.max(1)` clamp).
    pub sweeps_per_beta: u64,
    /// `num_betas` the beta schedule was built with; `S_total = num_betas *
    /// sweeps_per_beta`.
    pub num_betas: u64,
    /// Node count `N`.
    pub nodes: u64,
    /// Edge count `E`.
    pub edges: u64,
}

/// Host-seam durations captured for one cell (ns). `jit_ns` is `Some` only on
/// the first run of a process (one-time NVRTC compile), else `None`.
pub struct HostSpans {
    /// `problem_setup` span aggregate.
    pub problem_setup_ns: u64,
    /// `beta_build` span aggregate.
    pub beta_build_ns: u64,
    /// `energy_score` span aggregate (summed over every read).
    pub energy_score_ns: u64,
    /// `jit` span, only on the process's first cell.
    pub jit_ns: Option<u64>,
}

/// Fold one cell's device + host timings into a [`BenchRecord`].
///
/// `dev.kernel_ns` seeds both the device `launch` part (a single call) and
/// the device `sweep` part (`count = num_betas * sweeps_per_beta`, i.e.
/// `S_total`) as a counter-derived estimate; `bench fold` (Task 6,
/// [`crate::nsight::fold_into`]) later overwrites `launch` with the measured
/// `nsys` kernel-sum and `sweep` with the two-point derivation.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn assemble_record(
    backend: &str,
    device: &str,
    nonce: &str,
    topology_hash: &str,
    cfg: &CellConfig,
    dev: &DeviceTimings,
    host: &HostSpans,
    model_total_ns: u64,
) -> BenchRecord {
    RecordInputs {
        backend,
        device,
        nonce,
        topology_hash,
        cfg,
        dev,
        host,
        model_total_ns,
    }
    .build()
}

struct RecordInputs<'a> {
    backend: &'a str,
    device: &'a str,
    nonce: &'a str,
    topology_hash: &'a str,
    cfg: &'a CellConfig,
    dev: &'a DeviceTimings,
    host: &'a HostSpans,
    model_total_ns: u64,
}

impl RecordInputs<'_> {
    fn build(self) -> BenchRecord {
        let Self {
            backend,
            device,
            nonce,
            topology_hash,
            cfg,
            dev,
            host,
            model_total_ns,
        } = self;
        let s_total = (cfg.num_betas * cfg.sweeps_per_beta).max(1);
        let mut parts = vec![
            Part::new(
                "problem_setup",
                Scope::Host,
                host.problem_setup_ns,
                1,
                Source::Tracing,
            ),
            Part::new(
                "beta_build",
                Scope::Host,
                host.beta_build_ns,
                1,
                Source::Tracing,
            ),
            Part::new("upload", Scope::Host, dev.upload_ns, 1, Source::CudaEvent),
            Part::new(
                "poll_wait",
                Scope::Host,
                dev.poll_wait_ns,
                1,
                Source::Tracing,
            ),
            Part::new(
                "download",
                Scope::Host,
                dev.download_ns,
                1,
                Source::CudaEvent,
            ),
            Part::new(
                "energy_score",
                Scope::Host,
                host.energy_score_ns,
                cfg.reads,
                Source::Tracing,
            ),
            Part::new("launch", Scope::Device, dev.kernel_ns, 1, Source::CudaEvent),
            Part::new(
                "sweep",
                Scope::Device,
                dev.kernel_ns,
                s_total,
                Source::CounterDerived,
            ),
        ];
        if let Some(jit_ns) = host.jit_ns {
            parts.push(Part::new("jit", Scope::Host, jit_ns, 1, Source::Tracing));
        }
        let mut rec = BenchRecord {
            backend: backend.to_owned(),
            device: device.to_owned(),
            nonce: nonce.to_owned(),
            topology_hash: topology_hash.to_owned(),
            reads: cfg.reads,
            sweeps: cfg.num_sweeps,
            sweeps_per_beta: cfg.sweeps_per_beta,
            nodes: cfg.nodes,
            edges: cfg.edges,
            model_total_ns,
            parts,
            metrics: vec![],
            residual_ns: 0,
        };
        rec.finalize();
        rec
    }
}
