//! Self-feeding streaming session: persistent kernel + 3-slot rotation.
//!
//! Rust port of `GPU/base_cuda_sampler.py`'s `prepare_self_feeding` /
//! `upload_slot` / `download_slot` / `launch_self_feeding` /
//! `_run_streaming_loop`, adapted to the `Sampler::sample_stream` contract
//! (`blocking_recv`/`blocking_send` over bounded tokio mpsc channels) and to
//! `GPU/slot_rotation.py`'s `SlotState` bookkeeping.
//!
//! Deviation from the reference driver: the Python cold start blocks for
//! `num_k` models unconditionally, which assumes an effectively-infinite
//! feeder. Jobs here arrive credit-gated from a coordinator that may send
//! fewer than `stream_width()` jobs in total (e.g. a short drive run), so an
//! unconditional blocking cold start could hang forever. This driver instead
//! blocks for the first job, then drains whatever else is already queued
//! (bounded wait), and launches with however many nonces that filled — still
//! correct, just not guaranteed to hit full width on a very short run.

use crate::accept_table::{neglog_table, wide_rungs};
use crate::capacity;
use crate::coefficients::{self, CoefficientPath, CoefficientPlan};
use crate::cuda_device::{CudaDevice, MsaLane, DEFAULT_MSA_LANE};
use crate::driver_budget::{Bucket, DriverBudget};
use crate::kernel::KernelKind;
use crate::nvml_gov::UtilGovernor;
use crate::sampler::SampleError;
use crate::stream_pool::SessionStreams;
use crate::topology::{fill_coefficients, SelfFeedingTopology};
use cudarc::driver::sys::CUevent_flags;
use cudarc::driver::{CudaEvent, CudaSlice, CudaStream, DeviceRepr, LaunchConfig, PushKernelArg};
use quip_protocol::scoring::energy_milli;
use quip_solver_core::beta::default_ising_beta_range;
use quip_solver_core::SampleError as WireSampleError;
use quip_solver_core::{BetaLadder, BetaSchedule};
use quip_solver_core::{
    CancelToken, IsingGraph, SampleParams, SamplerResult, StreamJob, StreamOutcome, StreamResult,
};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::mpsc::error::TryRecvError;
use tokio::sync::mpsc::{Receiver, Sender};
use tracing::trace_span;

const CTRL_STRIDE: usize = 8;
const CTRL_EXIT_NOW: usize = 6;
/// Values the host writes to a nonce's `CTRL_EXIT_NOW` word. The kernels end
/// their slot waits on any nonzero value; only [`EXIT_ABORT`] makes the SA
/// and msa kernels leave mid-model without publishing the slot. Gibbs
/// finishes its model on either value.
const EXIT_AFTER_MODEL: i32 = 1;
/// See [`EXIT_AFTER_MODEL`].
const EXIT_ABORT: i32 = 2;
/// How long the driver stands down for, per check, while yielding.
///
/// Only ever slept with no session running, so this is real time the GPU is
/// free rather than time our own resident kernel spends spinning.
const YIELD_SLICE: Duration = Duration::from_millis(250);

/// How long the pipeline may sit completely empty before the session ends.
///
/// The persistent kernel holds every SM it launched with until the host writes
/// `CTRL_EXIT_NOW`, and only teardown writes it — so a driver that waits inside
/// a session for jobs that are not coming pins the whole GPU while doing
/// nothing. Ending the session hands the device back.
///
/// Long enough that an ordinary gap between dispatches does not cost a session
/// rebuild (buffer allocation, launch, and the cold start's own gather), short
/// enough that a starved miner is not sitting on a device someone else could
/// use.
const IDLE_TEARDOWN: Duration = Duration::from_secs(2);

/// Shared CLI options for the streaming no-completion watchdog.
#[derive(Clone, Copy, Debug, clap::Args)]
pub struct StallConfig {
    /// Seconds allowed per sweep. Floor = max(600 seconds, total sweeps times
    /// this value), unless --stall-floor-secs is set. Must be positive and finite.
    #[arg(long, default_value_t = 0.0004, value_name = "SECONDS", value_parser = positive_finite_seconds)]
    pub stall_secs_per_sweep: f64,
    /// Fixed floor in seconds (at least 1), replacing max(600 seconds, total
    /// sweeps times --stall-secs-per-sweep). Cutoff = max(floor, 4 times the
    /// longest observed completion gap).
    #[arg(long, value_name = "SECONDS", value_parser = clap::value_parser!(u64).range(1..))]
    pub stall_floor_secs: Option<u64>,
}

impl Default for StallConfig {
    fn default() -> Self {
        Self {
            stall_secs_per_sweep: 0.0004,
            stall_floor_secs: None,
        }
    }
}

impl StallConfig {
    /// Floor for the largest total sweep count held by a session.
    /// The total is the built schedule length times its sweeps per beta.
    #[must_use]
    #[allow(clippy::cast_precision_loss)] // Sweep counts only need wall-clock precision here.
    pub fn floor(self, total_sweeps: usize) -> Duration {
        if let Some(seconds) = self.stall_floor_secs {
            return Duration::from_secs(seconds);
        }
        let seconds = (total_sweeps as f64 * self.stall_secs_per_sweep).max(600.0);
        Duration::try_from_secs_f64(seconds).unwrap_or(Duration::MAX)
    }
}

fn positive_finite_seconds(value: &str) -> Result<f64, String> {
    let seconds: f64 = value.parse().map_err(|e| format!("invalid seconds: {e}"))?;
    if seconds.is_finite() && seconds > 0.0 {
        Ok(seconds)
    } else {
        Err("seconds must be positive and finite".to_owned())
    }
}

/// Multiple of the longest observed completion gap that still counts as
/// healthy. Four leaves generous room for a job that runs long without letting
/// a genuinely wedged session wait indefinitely.
const STALL_FACTOR: u32 = 4;

/// How long a session may hold jobs with no slot completing before it is
/// treated as wedged.
///
/// A fixed constant cannot serve both ends of the range this driver runs: small
/// graphs complete in well under a second while a hard round takes minutes per
/// job, and a cutoff short enough to be useful for the former would tear a
/// healthy session apart mid-flight for the latter. So the cutoff tracks what
/// this session has actually demonstrated — `STALL_FACTOR` times the longest
/// wait between completions so far — and never drops below the configured
/// sweep-scaled or fixed floor, which covers the stretch before any completion.
///
/// # Examples
///
/// ```
/// use quip_solver_cuda::streaming::stall_cutoff;
/// use std::time::Duration;
///
/// let floor = Duration::from_secs(600);
/// // Nothing observed yet, or a fast session: the floor governs.
/// assert_eq!(stall_cutoff(floor, Duration::ZERO), floor);
/// assert_eq!(stall_cutoff(floor, Duration::from_secs(30)), floor);
/// // A session whose jobs genuinely take five minutes gets proportionate room.
/// assert_eq!(stall_cutoff(floor, Duration::from_secs(300)), Duration::from_secs(1200));
/// ```
#[must_use]
pub fn stall_cutoff(floor: Duration, longest_gap: Duration) -> Duration {
    floor.max(longest_gap.saturating_mul(STALL_FACTOR))
}

/// Device slots each nonce rotates through. Typed `u8` because it is first a
/// slot *index* (`SlotState`, `ActiveSlot::slot`); the buffer-offset uses
/// widen it with `usize::from` rather than the reverse.
const SLOTS_PER_NONCE: u8 = 3;
const SLOT_READY: i32 = 1;
const SLOT_ACTIVE: i32 = 2;
const SLOT_COMPLETE: i32 = 3;

/// Narrow a host-side size to the kernel's `int` ABI.
///
/// Every scalar the kernel uses to bound a device buffer goes through here, so
/// a job too large for that ABI fails loudly at the host/device boundary
/// instead of wrapping into an in-range index at launch.
fn to_kernel_i32(name: &str, value: usize) -> Result<i32, SampleError> {
    i32::try_from(value).map_err(|_| {
        SampleError::Driver(format!(
            "kernel argument {name}={value} does not fit the device's 32-bit int ABI"
        ))
    })
}

/// The kernel's `unsigned int` seed argument, mixed from all 64 bits of a
/// host seed.
///
/// The device RNG state is 32-bit, so the seed must be narrowed. Taking the
/// low half made seeds that differ only in their high 32 bits run identical
/// trajectories. The `SplitMix64` finalizer spreads every input bit over the
/// high word it returns, so any change to the seed changes the kernel seed,
/// short of a 2^-32 collision.
// `z >> 32` always fits in a u32, so the cast keeps every bit of the high word.
#[allow(clippy::cast_possible_truncation)]
fn kernel_seed(seed: u64) -> u32 {
    let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 32) as u32
}

/// Per-algorithm constants dictated by the verbatim kernel's fixed-size
/// arrays / thread-block shape. Not tunable without editing the kernel.
struct AlgoLimits {
    /// CUDA blocks (SMs) launched per nonce.
    sms_per_nonce: usize,
    /// Largest reads-per-nonce this driver allocates for.
    max_reads: usize,
    /// Threads per launched block.
    threads_per_block: u32,
}

fn algo_limits(kernel: KernelKind) -> AlgoLimits {
    match kernel {
        // SA's 256-thread block caps reads/nonce. Gibbs chunks reads across
        // four blocks but keeps the same cap to bound device memory. Their
        // state-array node limits are resolved on `CudaDevice::max_nodes`.
        KernelKind::Sa | KernelKind::Gibbs => AlgoLimits {
            sms_per_nonce: kernel.sms_per_instance(),
            max_reads: 256,
            threads_per_block: 256,
        },
        // 1 block (1 SM) per nonce, like SA. Reads are lanes of 64-bit
        // replica words, and a job runs the words that hold its reads, up to
        // `MSA_SESSION_MAX_WORDS`.
        KernelKind::Msa => AlgoLimits {
            sms_per_nonce: kernel.sms_per_instance(),
            max_reads: capacity::MSA_JOB_MAX_READS,
            threads_per_block: capacity::MSA_THREADS_PER_NONCE,
        },
    }
}

/// Backend-facing read cap for `Sampler::max_reads`. `max_nodes` is not here:
/// it is resolved per process from `--max-nodes` and the device, then carried
/// on [`crate::cuda_device::CudaDevice::max_nodes`] and reported through
/// [`crate::cuda_sa_identity`] / [`crate::cuda_gibbs_identity`].
///
/// # Examples
///
/// ```
/// use quip_solver_cuda::streaming::max_reads;
/// use quip_solver_cuda::KernelKind;
///
/// // SA and Gibbs are held to one 256-thread block's worth of reads; an msa
/// // job gets up to 16 replica words of 64 reads.
/// assert_eq!(max_reads(KernelKind::Sa), 256);
/// assert_eq!(max_reads(KernelKind::Gibbs), 256);
/// assert_eq!(max_reads(KernelKind::Msa), 1024);
/// ```
#[must_use]
// Bounded by 256 for SA/Gibbs and 1,024 for msa, far inside u32, so this is a
// width change and not a narrowing.
#[allow(clippy::cast_possible_truncation)]
pub fn max_reads(kernel: KernelKind) -> u32 {
    algo_limits(kernel).max_reads as u32
}

fn tile_i32(src: &[i32], times: usize) -> Vec<i32> {
    let mut out = Vec::with_capacity(src.len() * times);
    for _ in 0..times {
        out.extend_from_slice(src);
    }
    out
}

/// Beta schedule of the kind `schedule` names, cast to f32 for kernel upload,
/// plus sweeps-per-beta.
// The kernel's beta buffer is `float`, so the schedule is deliberately narrowed
// on upload. Real coefficient sessions check the converted schedule before
// allocation because small fields can produce betas beyond f32's range.
#[allow(clippy::cast_possible_truncation)]
pub(crate) fn build_beta_schedule(
    graph: &IsingGraph,
    num_sweeps: usize,
    sweeps_per_beta: usize,
    beta_range: Option<(f64, f64)>,
    schedule: BetaSchedule,
    beta_factor: f64,
) -> (Vec<f32>, usize) {
    let _span = trace_span!("beta_build", num_sweeps).entered();
    let sweeps_per = sweeps_per_beta.max(1);
    // `beta_factor` turns a beta for the model in units into one for the
    // kernel's integer delta (see `coefficients::CoefficientPlan`). It is
    // exactly 1.0 for a mining job, so the uploaded schedule is unchanged.
    let sched: Vec<f32> = model_betas(graph, num_sweeps, sweeps_per, beta_range, schedule)
        .iter()
        .map(|&b| (b * beta_factor) as f32)
        .collect();
    (sched, sweeps_per)
}

/// The ladder in model units, hot to cold, before the kernel's unit factor.
fn model_betas(
    graph: &IsingGraph,
    num_sweeps: usize,
    sweeps_per_beta: usize,
    beta_range: Option<(f64, f64)>,
    schedule: BetaSchedule,
) -> Vec<f64> {
    let num_betas = (num_sweeps / sweeps_per_beta.max(1)).max(1);
    let (hot, cold) = beta_range.unwrap_or_else(|| default_ising_beta_range(graph));
    schedule.build(hot, cold, num_betas)
}

/// The ladder the SA, Gibbs and MSA kernels run for `params`, in model units.
///
/// [`build_beta_schedule`] uploads these rungs, each times the coefficient
/// plan's unit factor, so `--solve` reports the ladder that ran.
#[must_use]
pub fn beta_ladder(graph: &IsingGraph, params: &SampleParams) -> BetaLadder {
    BetaLadder {
        kind: params.schedule,
        betas: model_betas(
            graph,
            params.num_sweeps,
            params.sweeps_per_beta,
            params.beta_range,
            params.schedule,
        ),
    }
}

fn build_planned_beta_schedule(
    graph: &IsingGraph,
    params: &SampleParams,
    plan: CoefficientPlan,
) -> Result<(Vec<f32>, usize), SampleError> {
    let (beta, sweeps_per_beta) = build_beta_schedule(
        graph,
        params.num_sweeps,
        params.sweeps_per_beta,
        params.beta_range,
        params.schedule,
        plan.beta_factor(),
    );
    if plan.path == CoefficientPath::Float32 {
        if let Some(index) = beta.iter().position(|value| !value.is_finite()) {
            return Err(SampleError::Unsupported(format!(
                "real beta schedule value at index {index} is outside the finite f32 range"
            )));
        }
    }
    Ok((beta, sweeps_per_beta))
}

pub(crate) fn score_spins(spins: &[i8], graph: &IsingGraph) -> SamplerResult {
    let _span = trace_span!("energy_score", n = graph.h.len()).entered();
    let energy = energy_milli(spins, &graph.h, &graph.j, &graph.edges);
    SamplerResult {
        spins: spins.to_vec(),
        energy_milli: energy,
    }
}

/// Host scoring threads per completed job, from `QUIP_SCORE_THREADS`.
///
/// The single sampler thread scored every read serially and capped a fast
/// kernel at about 20 jobs per second with the GPU idle between batches
/// (MR !26, 2026-09-15). Four is the default rather than
/// `available_parallelism` because a CPU miner often shares the host.
fn score_threads_from(value: Option<&str>) -> usize {
    value
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&n| n >= 1)
        .unwrap_or(4)
}

/// [`score_threads_from`] over the real environment, read once.
pub(crate) fn score_threads() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| score_threads_from(std::env::var("QUIP_SCORE_THREADS").ok().as_deref()))
}

/// Score one job's reads on up to [`score_threads`] scoped host threads,
/// preserving read order. One thread, or one read, takes the serial path.
fn score_reads_parallel(reads: &[Vec<i8>], graph: &IsingGraph) -> Vec<SamplerResult> {
    let n = score_threads().min(reads.len().max(1));
    if n <= 1 {
        return reads.iter().map(|s| score_spins(s, graph)).collect();
    }
    let chunk = reads.len().div_ceil(n);
    std::thread::scope(|sc| {
        let handles: Vec<_> = reads
            .chunks(chunk)
            .map(|c| sc.spawn(move || c.iter().map(|s| score_spins(s, graph)).collect::<Vec<_>>()))
            .collect();
        let mut out = Vec::with_capacity(reads.len());
        for handle in handles {
            match handle.join() {
                Ok(scored) => out.extend(scored),
                // `energy_milli` over a well-formed graph does not panic. If
                // it ever does, that is a bug to surface on the driver
                // thread, not a short result set to hand the coordinator.
                Err(payload) => std::panic::resume_unwind(payload),
            }
        }
        out
    })
}

/// Unpack one read's bit-packed spins (LSB-first per byte, bit=1 -> -1,
/// bit=0 -> +1; matches the kernel's `set_spin_packed`).
fn unpack_spins(packed: &[i8], n: usize) -> Vec<i8> {
    let mut spins = vec![1i8; n];
    for (i, s) in spins.iter_mut().enumerate() {
        let byte = packed[i >> 3].cast_unsigned();
        let bit = (byte >> (i & 7)) & 1;
        *s = if bit == 1 { -1 } else { 1 };
    }
    spins
}

/// A running self-feeding kernel + its 3-slot rotating buffers.
///
/// Buffers are allocated with the device's event tracking disabled (see
/// `CudaDevice::open`): the persistent kernel on `stream_compute` and the
/// slot upload/download traffic on `stream_transfer` intentionally race at
/// the byte-range level, arbitrated by the kernel's own volatile ctrl
/// protocol, not by stream ordering. `Drop` signals exit and synchronizes
/// `stream_compute` before any buffer is freed, so this is safe as long as
/// no other code independently frees these slices first.
struct SelfFeedingSession<'a> {
    device: &'a CudaDevice,
    kernel: KernelKind,
    topology: SelfFeedingTopology,
    plan: CoefficientPlan,
    active_nonces: usize,
    reads_per_nonce: usize,
    max_packed_size: usize,
    dims: KernelDims,

    stream_compute: Arc<CudaStream>,
    stream_transfer: Arc<CudaStream>,

    d_row_ptr: CudaSlice<i32>,
    d_col_ind: CudaSlice<i32>,
    coefs: SlotCoefficients,
    d_samples: CudaSlice<i8>,
    d_energies: CudaSlice<i32>,
    d_ctrl: CudaSlice<i32>,
    ladders: SlotLadders,

    algo_state: AlgoState,

    launched: bool,
    // Last: return the pair only after buffer drops and their queued frees.
    _streams: SessionStreams<'a>,
}

/// Slot buffers and reusable host staging, selected by coefficient width.
enum SlotCoefficients {
    Int8 {
        d_j: CudaSlice<i8>,
        d_h: CudaSlice<i8>,
        stage_j: Vec<i8>,
        stage_h: Vec<i8>,
    },
    Float32 {
        d_j: CudaSlice<f32>,
        d_h: CudaSlice<f32>,
        stage_j: Vec<f32>,
        stage_h: Vec<f32>,
    },
    Wide {
        d_j: CudaSlice<i32>,
        d_h: CudaSlice<i32>,
        stage_j: Vec<i32>,
        stage_h: Vec<i32>,
    },
}

/// Stage and upload one slot's coefficients at the selected element width.
fn upload_slot_coefficients<T: DeviceRepr + Copy + Default>(
    coefficients: Result<(Vec<T>, Vec<T>), String>,
    stream: &Arc<CudaStream>,
    slot_idx: usize,
    (d_j, d_h): (&mut CudaSlice<T>, &mut CudaSlice<T>),
    (stage_j, stage_h): (&mut [T], &mut [T]),
) -> Result<(), SampleError> {
    let (j, h) = coefficients.map_err(SampleError::Unsupported)?;
    let nnz_alloc = stage_j.len();
    let n_alloc = stage_h.len();
    let j_start = slot_idx * nnz_alloc;
    let h_start = slot_idx * n_alloc;
    stage_j.fill(T::default());
    stage_h.fill(T::default());
    stage_j[..j.len()].copy_from_slice(&j);
    stage_h[..h.len()].copy_from_slice(&h);
    stream.memcpy_htod(stage_j, &mut d_j.slice_mut(j_start..j_start + nnz_alloc))?;
    stream.memcpy_htod(stage_h, &mut d_h.slice_mut(h_start..h_start + n_alloc))?;
    Ok(())
}

/// The session's sizes in the kernel's `int` ABI, converted once in `build`
/// (see [`to_kernel_i32`]) rather than at each launch site. Every one of them
/// bounds a device buffer the kernel indexes, so a size that does not fit the
/// ABI has to fail the session, not wrap into a plausible-looking index.
struct KernelDims {
    n: i32,
    nnz: i32,
    max_packed: i32,
    num_nonces: i32,
    reads_per_nonce: i32,
}

/// Shared colouring buffers and spin layout for both MSA paths.
struct MsaState {
    d_color_starts: CudaSlice<i32>,
    d_color_counts: CudaSlice<i32>,
    d_color_nodes: CudaSlice<i32>,
    num_colors: i32,
    words: i32,
    shared_bytes: u32,
    /// Spill buffer: `(n - shared_spins) * words` u64 per nonce, nonce-major.
    /// One element when nothing spills, so the kernel always has an address.
    d_spill: CudaSlice<u64>,
    /// Spins held in shared memory (`k_shared` in the kernel).
    shared_spins: i32,
    /// True when the topology has any spin with degree > `MSA_MAX_DEGREE` (62),
    /// selecting `cuda_msa_wide_self_feeding` on the unit path.
    use_wide: bool,
}

/// Spin layout of an msa session: replica words per spin, and how many spins
/// stay in shared memory. The rest spill to a per-nonce global buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MsaLayout {
    /// 64-lane replica words per spin: 1 for up to 64 reads, else 2.
    pub words: usize,
    /// Spins held in dynamic shared memory; spins past this index spill.
    pub shared_spins: usize,
}

/// The layout an msa session on `device` uses for `n` spins at
/// `reads_per_nonce` reads: as many spins in shared memory as the opt-in
/// budget holds, less if [`CudaDevice::msa_shared_spins_cap`] says so.
#[must_use]
pub fn msa_layout(device: &CudaDevice, n: usize, reads_per_nonce: usize) -> MsaLayout {
    let (words, shared_spins) = capacity::msa_spin_layout(
        n,
        reads_per_nonce,
        device.msa_dynamic_shared_bytes,
        device.msa_shared_spins_cap,
    );
    MsaLayout {
        words,
        shared_spins,
    }
}

impl SlotCoefficients {
    fn allocate(
        stream: &Arc<CudaStream>,
        path: CoefficientPath,
        total_slots: usize,
        nnz_alloc: usize,
        n: usize,
    ) -> Result<Self, SampleError> {
        Ok(match path {
            CoefficientPath::Int8 | CoefficientPath::WeightedInt8 => SlotCoefficients::Int8 {
                d_j: stream.alloc_zeros::<i8>(total_slots * nnz_alloc)?,
                d_h: stream.alloc_zeros::<i8>(total_slots * n.max(1))?,
                stage_j: vec![0i8; nnz_alloc],
                stage_h: vec![0i8; n.max(1)],
            },
            CoefficientPath::Float32 => SlotCoefficients::Float32 {
                d_j: stream.alloc_zeros::<f32>(total_slots * nnz_alloc)?,
                d_h: stream.alloc_zeros::<f32>(total_slots * n.max(1))?,
                stage_j: vec![0.0; nnz_alloc],
                stage_h: vec![0.0; n.max(1)],
            },
            CoefficientPath::Wide => SlotCoefficients::Wide {
                d_j: stream.alloc_zeros::<i32>(total_slots * nnz_alloc)?,
                d_h: stream.alloc_zeros::<i32>(total_slots * n.max(1))?,
                stage_j: vec![0i32; nnz_alloc],
                stage_h: vec![0i32; n.max(1)],
            },
        })
    }
}

/// The beta ladders of a session: every slot has its own, so a job runs its
/// own beta range and schedule kind.
struct SlotLadders {
    /// One ladder for each slot, `num_betas` rungs apart.
    d_beta: CudaSlice<f32>,
    num_betas: usize,
    /// Host copy of each slot's uploaded ladder, so a job whose ladder is
    /// already in its slot skips the copy.
    uploaded: Vec<Vec<f32>>,
}

impl SlotLadders {
    fn allocate(
        stream: &Arc<CudaStream>,
        total_slots: usize,
        max_num_betas: usize,
    ) -> Result<Self, SampleError> {
        let num_betas = max_num_betas.max(1);
        Ok(Self {
            d_beta: stream.alloc_zeros::<f32>(total_slots * num_betas)?,
            num_betas,
            uploaded: vec![Vec::new(); total_slots],
        })
    }

    /// Rungs over every slot: the length of each per-rung device buffer.
    fn rungs(&self) -> usize {
        self.uploaded.len() * self.num_betas
    }
}

/// Arithmetic choices fixed for the lifetime of a session.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SessionArithmetic {
    coefficients: CoefficientPlan,
    /// Weighted msa lane a bench run forces. `None` takes
    /// [`capacity::msa_weighted_lane`] on sparse storage, which the topology
    /// and the read count fix, so every job of a session gets the same lane.
    msa_lane: Option<MsaLane>,
}

impl SessionArithmetic {
    fn normalized(mut self) -> Self {
        self.msa_lane = match self.coefficients.path {
            CoefficientPath::WeightedInt8 => Some(MsaLane::I32),
            CoefficientPath::Float32 => Some(MsaLane::F32),
            CoefficientPath::Int8 | CoefficientPath::Wide => self.msa_lane,
        };
        self
    }
}

/// Kernel-specific buffers, kept out of `Option`s: which variant is
/// populated always matches `SelfFeedingSession::kernel` by construction,
/// so `launch()` destructures it directly instead of unwrapping an `Option`
/// known-Some-by-invariant.
enum AlgoState {
    Msa(MsaState),
    MsaDense {
        words: i32,
        d_spins: CudaSlice<u64>,
        d_replica_spins: CudaSlice<u32>,
        shared_bytes: u32,
        lane: MsaLane,
        d_beta_fixed: Option<CudaSlice<i64>>,
        d_delta_cut: Option<CudaSlice<i32>>,
        d_neglog: Option<CudaSlice<i64>>,
    },
    MsaWeighted {
        lane: MsaLane,
        msa: MsaState,
        d_beta_fixed: Option<CudaSlice<i64>>,
        d_delta_cut: Option<CudaSlice<i32>>,
        d_neglog: Option<CudaSlice<i64>>,
    },
    Sa {
        d_state: Option<CudaSlice<i8>>,
        d_delta_energy: CudaSlice<i8>,
    },
    SaReal {
        d_state: Option<CudaSlice<i8>>,
        d_delta_energy: CudaSlice<f32>,
    },
    SaWide {
        d_state: Option<CudaSlice<i8>>,
        d_delta_energy: CudaSlice<i32>,
        d_beta_fixed: CudaSlice<i64>,
        d_delta_cut: CudaSlice<i32>,
        d_neglog: CudaSlice<i64>,
    },
    Gibbs {
        d_spill: Option<CudaSlice<i8>>,
        shared_spins: i32,
        d_block_starts: CudaSlice<i32>,
        d_block_counts: CudaSlice<i32>,
        d_color_nodes: CudaSlice<i32>,
        num_colors: i32,
        chunks_per_model: i32,
        reads_per_chunk: i32,
    },
}

impl AlgoState {
    fn shared_mem_bytes(&self) -> u32 {
        match self {
            Self::Msa(msa) | Self::MsaWeighted { msa, .. } => msa.shared_bytes,
            Self::MsaDense { shared_bytes, .. } => *shared_bytes,
            Self::Gibbs { shared_spins, .. } => {
                u32::try_from(*shared_spins).expect("validated shared spins")
            }
            Self::Sa { .. } | Self::SaWide { .. } | Self::SaReal { .. } => 0,
        }
    }
}

#[cfg(test)]
thread_local! {
    static PAIR_SCAN_COUNT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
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

fn session_shape_and_storage(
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
fn session_topology(
    device: &CudaDevice,
    kernel: KernelKind,
    graph: &IsingGraph,
    forced: Option<capacity::Storage>,
    reads: usize,
    betas: usize,
    arithmetic: SessionArithmetic,
) -> Result<SelfFeedingTopology, SampleError> {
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
    check_model_capacity(
        device,
        kernel,
        shape,
        storage,
        reads,
        betas,
        arithmetic.normalized(),
    )?;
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

fn build_msa_dense_state(
    stream: &Arc<CudaStream>,
    n: usize,
    reads: usize,
    nonces: usize,
    betas: usize,
    arithmetic: SessionArithmetic,
) -> Result<AlgoState, SampleError> {
    let words = capacity::msa_words(reads);
    let path = arithmetic.coefficients.path;
    let lane = arithmetic.msa_lane.unwrap_or(DEFAULT_MSA_LANE);
    let integer_tables = path != CoefficientPath::Int8 && lane == MsaLane::I32;
    let shared_bytes = if path == CoefficientPath::Int8 {
        (n.div_ceil(32) * 2 + 256 + 32) * 4
    } else {
        (256 + 256 + 32) * 4
            + if integer_tables {
                capacity::MSA_FIXED_SHARED_BYTES
            } else {
                0
            }
    };
    Ok(AlgoState::MsaDense {
        words: to_kernel_i32("dense replica words", words)?,
        d_spins: stream.alloc_zeros::<u64>((nonces * n * words).max(1))?,
        d_replica_spins: stream
            .alloc_zeros::<u32>((nonces * n.div_ceil(32) * words * capacity::MSA_LANES).max(1))?,
        shared_bytes: u32::try_from(shared_bytes).map_err(|_| {
            SampleError::Unsupported("dense shared memory exceeds the launch ABI".into())
        })?,
        lane,
        d_beta_fixed: integer_tables
            .then(|| stream.alloc_zeros::<i64>(betas.max(1)))
            .transpose()?,
        d_delta_cut: integer_tables
            .then(|| stream.alloc_zeros::<i32>(betas.max(1)))
            .transpose()?,
        d_neglog: integer_tables
            .then(|| stream.clone_htod(&neglog_table()))
            .transpose()?,
    })
}

/// Device buffers for the multi-spin kernel: the colour classes plus the
/// dynamic shared-memory footprint the launch asks for.
///
/// The kernel counts a fixed neighbour budget (`MSA_MAX_DEG` in
/// `kernels/msa.cu`). A denser topology cannot run on it and is refused per
/// job as `Unsupported`. This maps to `Capacity` on the wire: permanent
/// for this graph, harmless to the session.
fn build_msa_state(
    device: &CudaDevice,
    stream: &Arc<CudaStream>,
    topology: &SelfFeedingTopology,
    reads_per_nonce: usize,
    num_nonces: usize,
) -> Result<MsaState, SampleError> {
    let max_deg = topology.max_degree();
    if max_deg > capacity::MSA_UNIT_MAX_DEGREE {
        return Err(SampleError::Unsupported(format!(
            "msa: topology max degree {max_deg} exceeds the kernel's {}-neighbour budget",
            capacity::MSA_UNIT_MAX_DEGREE
        )));
    }
    let layout = msa_layout(device, topology.n, reads_per_nonce);
    let words = layout.words;
    let shared = capacity::msa_shared_bytes(layout.shared_spins, words);
    let spill_words = capacity::msa_spill_words(topology.n, layout.shared_spins, words, num_nonces);
    tracing::info!(
        num_colors = topology.colors.num_colors,
        words,
        max_deg,
        shared_spins = layout.shared_spins,
        spill_words,
        shared_bytes = shared,
        "msa session: colour classes, shared spins and spill footprint"
    );
    // Every array gets a one-element stand-in where it would be empty: a
    // zero-length allocation has no device address for the kernel to index.
    let starts = if topology.colors.starts.is_empty() {
        vec![0i32]
    } else {
        topology.colors.starts.clone()
    };
    let counts = if topology.colors.counts.is_empty() {
        vec![0i32]
    } else {
        topology.colors.counts.clone()
    };
    let nodes = if topology.colors.nodes.is_empty() {
        vec![0i32]
    } else {
        topology.colors.nodes.clone()
    };
    let shared_bytes = u32::try_from(shared).map_err(|_| {
        SampleError::Driver(format!(
            "msa shared memory {shared} bytes does not fit the launch ABI"
        ))
    })?;
    Ok(MsaState {
        d_color_starts: stream.clone_htod(&starts)?,
        d_color_counts: stream.clone_htod(&counts)?,
        d_color_nodes: stream.clone_htod(&nodes)?,
        num_colors: topology.colors.num_colors,
        words: to_kernel_i32("words", words)?,
        shared_bytes,
        d_spill: stream.alloc_zeros::<u64>(spill_words.max(1))?,
        shared_spins: to_kernel_i32("shared_spins", layout.shared_spins)?,
        use_wide: max_deg > capacity::MSA_MAX_DEGREE,
    })
}

/// Reuse the MSA layout and allocate acceptance tables only for the integer lane.
fn build_msa_weighted_state(
    device: &CudaDevice,
    stream: &Arc<CudaStream>,
    topology: &SelfFeedingTopology,
    reads_per_nonce: usize,
    num_nonces: usize,
    max_num_betas: usize,
    lane: Option<MsaLane>,
) -> Result<AlgoState, SampleError> {
    let largest_class = topology.colors.counts.iter().copied().max().unwrap_or(0);
    let lane = lane.unwrap_or_else(|| {
        capacity::msa_weighted_lane(usize::try_from(largest_class).unwrap_or(0), reads_per_nonce)
    });
    if device.msa_weighted.is_none() {
        return Err(SampleError::Unsupported(
            "weighted MSA requires an MSA device open".into(),
        ));
    }
    let msa = build_msa_state(device, stream, topology, reads_per_nonce, num_nonces)?;
    let (d_beta_fixed, d_delta_cut, d_neglog) = match lane {
        MsaLane::I32 => (
            Some(stream.alloc_zeros::<i64>(max_num_betas.max(1))?),
            Some(stream.alloc_zeros::<i32>(max_num_betas.max(1))?),
            Some(stream.clone_htod(&neglog_table())?),
        ),
        MsaLane::F32 => (None, None, None),
    };
    Ok(AlgoState::MsaWeighted {
        lane,
        msa,
        d_beta_fixed,
        d_delta_cut,
        d_neglog,
    })
}

/// Global state is allocated only for the global instantiation.
fn sa_global_state(
    device: &CudaDevice,
    stream: &Arc<CudaStream>,
    nodes: usize,
    nonces: usize,
    dense: bool,
) -> Result<Option<CudaSlice<i8>>, SampleError> {
    if nodes <= capacity::SA_DEFAULT_NODES && !device.sa_force_global && !dense {
        return Ok(None);
    }
    if device.sa_variants.is_none() {
        return Err(SampleError::Unsupported(
            "global SA requires an SA device open".into(),
        ));
    }
    Ok(Some(stream.alloc_zeros::<i8>(
        nodes.max(1) * nonces * capacity::SA_THREADS_PER_NONCE,
    )?))
}

/// Allocate wide SA deltas and, for integer paths, fixed-point acceptance buffers.
fn build_sa_state(
    device: &CudaDevice,
    stream: &Arc<CudaStream>,
    topology: &SelfFeedingTopology,
    num_nonces: usize,
    max_num_betas: usize,
    path: CoefficientPath,
) -> Result<AlgoState, SampleError> {
    let n = topology.n;
    let total_threads = num_nonces * 256;
    if path == CoefficientPath::Float32 {
        return Ok(AlgoState::SaReal {
            d_state: sa_global_state(device, stream, n, num_nonces, topology.row_ptr.is_empty())?,
            d_delta_energy: stream.alloc_zeros::<f32>(total_threads * n.max(1))?,
        });
    }
    Ok(AlgoState::SaWide {
        d_state: sa_global_state(device, stream, n, num_nonces, topology.row_ptr.is_empty())?,
        d_delta_energy: stream.alloc_zeros::<i32>(total_threads * n.max(1))?,
        d_beta_fixed: stream.alloc_zeros::<i64>(max_num_betas.max(1))?,
        d_delta_cut: stream.alloc_zeros::<i32>(max_num_betas.max(1))?,
        d_neglog: stream.clone_htod(&neglog_table())?,
    })
}

/// Allocate the algorithm-specific device buffers for `num_nonces` nonces.
///
/// The Gibbs arm tiles the host-side coloring once per nonce. Every array
/// gets a one-element stand-in where it would otherwise be empty: a
/// zero-length allocation has no device address for the kernel to index.
fn build_algo_state(
    // `&Arc<_>`, not `&CudaStream`: cudarc's allocation methods take the
    // stream by `&Arc<Self>` so the returned slices can keep it alive.
    device: &CudaDevice,
    stream: &Arc<CudaStream>,
    kernel: KernelKind,
    topology: &SelfFeedingTopology,
    num_nonces: usize,
    reads_per_nonce: usize,
) -> Result<AlgoState, SampleError> {
    let limits = algo_limits(kernel);
    match kernel {
        KernelKind::Msa => build_msa_state(device, stream, topology, reads_per_nonce, num_nonces)
            .map(AlgoState::Msa),
        KernelKind::Sa => {
            let total_threads = num_nonces * 256;
            Ok(AlgoState::Sa {
                d_state: sa_global_state(
                    device,
                    stream,
                    topology.n,
                    num_nonces,
                    topology.row_ptr.is_empty(),
                )?,
                d_delta_energy: stream.alloc_zeros::<i8>(total_threads * topology.n.max(1))?,
            })
        }
        KernelKind::Gibbs => {
            let starts = tile_i32(&topology.colors.starts, num_nonces);
            let counts = tile_i32(&topology.colors.counts, num_nonces);
            let starts = if starts.is_empty() {
                vec![0i32]
            } else {
                starts
            };
            let counts = if counts.is_empty() {
                vec![0i32]
            } else {
                counts
            };
            let nodes = if topology.colors.nodes.is_empty() {
                vec![0i32]
            } else {
                topology.colors.nodes.clone()
            };
            let dense = topology.row_ptr.is_empty();
            let use_spill = dense
                || topology.n > capacity::GIBBS_DEFAULT_NODES
                || device.gibbs_force_spill
                || device.gibbs_shared_spins_cap.is_some();
            let shared_spins = if use_spill {
                capacity::gibbs_shared_spins(
                    topology.n,
                    device
                        .limits
                        .shared_bytes_per_block_optin
                        .saturating_sub(if dense {
                            capacity::GIBBS_DENSE_REDUCTION_BYTES
                        } else {
                            0
                        }),
                    device.gibbs_shared_spins_cap,
                )
            } else {
                0
            };
            let d_spill = if use_spill {
                Some(
                    stream.alloc_zeros::<i8>(
                        (topology.n - shared_spins)
                            .saturating_mul(num_nonces)
                            .saturating_mul(limits.sms_per_nonce)
                            .max(1),
                    )?,
                )
            } else {
                None
            };
            Ok(AlgoState::Gibbs {
                d_spill,
                shared_spins: to_kernel_i32("Gibbs shared spins", shared_spins)?,
                d_block_starts: stream.clone_htod(&starts)?,
                d_block_counts: stream.clone_htod(&counts)?,
                d_color_nodes: stream.clone_htod(&nodes)?,
                num_colors: topology.colors.num_colors,
                chunks_per_model: to_kernel_i32("chunks_per_model", limits.sms_per_nonce)?,
                reads_per_chunk: to_kernel_i32(
                    "reads_per_chunk",
                    reads_per_nonce.div_ceil(limits.sms_per_nonce),
                )?,
            })
        }
    }
}

/// Check session capacity before taking streams or allocating device buffers.
fn check_model_capacity(
    device: &CudaDevice,
    kernel: KernelKind,
    shape: capacity::ModelShape,
    storage: capacity::Storage,
    reads: usize,
    betas: usize,
    arithmetic: SessionArithmetic,
) -> Result<(), SampleError> {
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

fn check_session_capacity(
    device: &CudaDevice,
    kernel: KernelKind,
    topology: &SelfFeedingTopology,
    reads: usize,
    betas: usize,
    arithmetic: SessionArithmetic,
) -> Result<(), SampleError> {
    check_model_capacity(
        device,
        kernel,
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
        reads,
        betas,
        arithmetic,
    )
}

impl<'a> SelfFeedingSession<'a> {
    fn build(
        device: &'a CudaDevice,
        kernel: KernelKind,
        topology: SelfFeedingTopology,
        num_nonces: usize,
        reads_per_nonce: usize,
        max_num_betas: usize,
        arithmetic: SessionArithmetic,
    ) -> Result<Self, SampleError> {
        let _span = trace_span!("problem_setup", n = topology.n, nnz = topology.nnz).entered();
        let arithmetic = arithmetic.normalized();
        let plan = arithmetic.coefficients;
        let n = topology.n;
        check_session_capacity(
            device,
            kernel,
            &topology,
            reads_per_nonce,
            max_num_betas,
            arithmetic,
        )?;
        let nnz_alloc = topology.nnz.max(1);
        let max_packed_size = n.div_ceil(8).max(1);
        let total_slots = num_nonces * usize::from(SLOTS_PER_NONCE);
        let dims = KernelDims {
            n: to_kernel_i32("N", n)?,
            nnz: to_kernel_i32("nnz", topology.nnz)?,
            max_packed: to_kernel_i32("max_packed_size", max_packed_size)?,
            num_nonces: to_kernel_i32("num_nonces", num_nonces)?,
            reads_per_nonce: to_kernel_i32("reads_per_nonce", reads_per_nonce)?,
        };

        let streams = device.stream_pool.take();
        let stream_compute = Arc::clone(&streams.compute);
        let stream_transfer = Arc::clone(&streams.transfer);

        let (row, col) = (&topology.row_ptr[..], &topology.col_ind[..]);
        let row = if row.is_empty() { &[0][..] } else { row };
        let col = if col.is_empty() { &[0][..] } else { col };
        let d_row_ptr = stream_compute.clone_htod(row)?;
        let d_col_ind = stream_compute.clone_htod(col)?;

        let coefs =
            SlotCoefficients::allocate(&stream_compute, plan.path, total_slots, nnz_alloc, n)?;
        let d_samples =
            stream_compute.alloc_zeros::<i8>(total_slots * reads_per_nonce * max_packed_size)?;
        let d_energies =
            stream_compute.alloc_zeros::<i32>((total_slots * reads_per_nonce).max(1))?;
        let d_ctrl = stream_compute.alloc_zeros::<i32>(num_nonces * CTRL_STRIDE)?;
        let ladders = SlotLadders::allocate(&stream_compute, total_slots, max_num_betas)?;

        let algo_state = if kernel == KernelKind::Msa && topology.row_ptr.is_empty() {
            build_msa_dense_state(
                &stream_compute,
                n,
                reads_per_nonce,
                num_nonces,
                ladders.rungs(),
                arithmetic,
            )?
        } else if kernel == KernelKind::Sa && plan.path != CoefficientPath::Int8 {
            build_sa_state(
                device,
                &stream_compute,
                &topology,
                num_nonces,
                ladders.rungs(),
                plan.path,
            )?
        } else if kernel == KernelKind::Msa && plan.path != CoefficientPath::Int8 {
            build_msa_weighted_state(
                device,
                &stream_compute,
                &topology,
                reads_per_nonce,
                num_nonces,
                ladders.rungs(),
                arithmetic.msa_lane,
            )?
        } else {
            build_algo_state(
                device,
                &stream_compute,
                kernel,
                &topology,
                num_nonces,
                reads_per_nonce,
            )?
        };

        // Every device buffer above is zero-initialized by an `alloc_zeros`
        // memset enqueued on `stream_compute`. Per-slot `h`/`J`/ctrl uploads
        // (`upload_slot`) and the ladder upload (`upload_ladder`)
        // run on `stream_transfer`, and this device has event tracking disabled
        // (see `CudaDevice::open`), so the two streams are unordered. A memset
        // that lands *after* its buffer's upload silently re-zeros it — most
        // visibly the tiny, fast beta upload, whose memset sits behind the large
        // `d_samples`/`d_delta_energy` memsets and so lands late, leaving the
        // kernel to anneal against an all-zero beta schedule (no annealing at
        // all -> garbage energies that scale with how long the memset queue runs
        // vs. the upload). Draining `stream_compute` here guarantees all
        // zero-init completes before any upload can race with it. From this
        // point on the intended byte-range racing between the persistent kernel
        // and slot traffic is arbitrated by the volatile ctrl protocol as
        // documented; only this one-time initialization needed ordering.
        stream_compute.synchronize()?;

        record_storage(device, &topology);
        Ok(Self {
            device,
            kernel,
            topology,
            plan,
            active_nonces: 0,
            reads_per_nonce,
            max_packed_size,
            dims,
            stream_compute,
            stream_transfer,
            d_row_ptr,
            d_col_ind,
            coefs,
            d_samples,
            d_energies,
            d_ctrl,
            ladders,
            algo_state,
            launched: false,
            _streams: streams,
        })
    }

    /// Upload the ladder of the job in `slot_idx`.
    fn upload_ladder(&mut self, slot_idx: usize, sched: &[f32]) -> Result<(), SampleError> {
        let _span = trace_span!("upload", kind = "beta").entered();
        if sched.len() != self.ladders.num_betas {
            return Err(SampleError::Driver(format!(
                "upload_ladder: {} rungs do not match the session's {}",
                sched.len(),
                self.ladders.num_betas
            )));
        }
        if self.ladders.uploaded[slot_idx] == sched {
            return Ok(());
        }
        let rungs = slot_idx * self.ladders.num_betas..(slot_idx + 1) * self.ladders.num_betas;
        self.stream_transfer
            .memcpy_htod(sched, &mut self.ladders.d_beta.slice_mut(rungs.clone()))?;
        if let AlgoState::SaWide {
            d_beta_fixed,
            d_delta_cut,
            ..
        }
        | AlgoState::MsaWeighted {
            lane: MsaLane::I32,
            d_beta_fixed: Some(d_beta_fixed),
            d_delta_cut: Some(d_delta_cut),
            ..
        }
        | AlgoState::MsaDense {
            d_beta_fixed: Some(d_beta_fixed),
            d_delta_cut: Some(d_delta_cut),
            ..
        } = &mut self.algo_state
        {
            let (beta_fixed, delta_cut) = wide_rungs(sched);
            self.stream_transfer
                .memcpy_htod(&beta_fixed, &mut d_beta_fixed.slice_mut(rungs.clone()))?;
            self.stream_transfer
                .memcpy_htod(&delta_cut, &mut d_delta_cut.slice_mut(rungs))?;
        }
        self.ladders.uploaded[slot_idx].clear();
        self.ladders.uploaded[slot_idx].extend_from_slice(sched);
        Ok(())
    }

    /// Upload one job's `h`/`J` and its `ladder` into `(nonce_id, slot_id)`
    /// and mark it READY.
    /// The job's graph must already be known compatible with `self.topology`
    /// (same `N`/edges) — checked by the caller via [`SessionKey`].
    fn upload_slot(
        &mut self,
        nonce_id: usize,
        slot_id: usize,
        graph: &IsingGraph,
        ladder: &[f32],
    ) -> Result<(), SampleError> {
        let _span = trace_span!("upload", kind = "slot", nonce_id, slot_id).entered();
        let slot_idx = nonce_id * usize::from(SLOTS_PER_NONCE) + slot_id;
        self.upload_ladder(slot_idx, ladder)?;
        let n = self.topology.n;

        // `stage_h` is sized from `self.topology.n`, but the `h` produced
        // below is sized from `graph.h`. `SessionKey::matches` guarantees
        // they agree for every job that reaches here, and `sample_one`
        // builds the topology from this very graph — but that guarantee
        // lives in other functions, so restate it here rather than let a
        // future caller turn it into an out-of-bounds `copy_from_slice`.
        if graph.h.len() != n {
            return Err(SampleError::Driver(format!(
                "upload_slot: job graph N={} does not match session topology N={n}",
                graph.h.len()
            )));
        }

        match &mut self.coefs {
            SlotCoefficients::Int8 {
                d_j,
                d_h,
                stage_j,
                stage_h,
            } => upload_slot_coefficients(
                fill_coefficients(&self.topology, graph, self.plan.scale_milli),
                &self.stream_transfer,
                slot_idx,
                (d_j, d_h),
                (stage_j, stage_h),
            )?,
            SlotCoefficients::Wide {
                d_j,
                d_h,
                stage_j,
                stage_h,
            } => upload_slot_coefficients(
                fill_coefficients(&self.topology, graph, self.plan.scale_milli),
                &self.stream_transfer,
                slot_idx,
                (d_j, d_h),
                (stage_j, stage_h),
            )?,
            SlotCoefficients::Float32 {
                d_j,
                d_h,
                stage_j,
                stage_h,
            } => upload_slot_coefficients(
                crate::topology::fill_real_coefficients(&self.topology, graph),
                &self.stream_transfer,
                slot_idx,
                (d_j, d_h),
                (stage_j, stage_h),
            )?,
        }

        // Zero this slot's output region so a stale prior model's samples
        // can't leak through if the kernel writes fewer bytes than expected.
        let sample_start = slot_idx * self.reads_per_nonce * self.max_packed_size;
        let sample_len = self.reads_per_nonce * self.max_packed_size;
        let zeros = vec![0i8; sample_len];
        self.stream_transfer.memcpy_htod(
            &zeros,
            &mut self
                .d_samples
                .slice_mut(sample_start..sample_start + sample_len),
        )?;

        let ctrl_offset = nonce_id * CTRL_STRIDE + slot_id;
        self.stream_transfer.memcpy_htod(
            &[SLOT_READY],
            &mut self.d_ctrl.slice_mut(ctrl_offset..=ctrl_offset),
        )?;
        Ok(())
    }

    /// Download and unpack one COMPLETE slot's samples into per-read spins.
    fn download_slot(&self, nonce_id: usize, slot_id: usize) -> Result<Vec<Vec<i8>>, SampleError> {
        let _span = trace_span!("download", nonce_id, slot_id).entered();
        let slot_idx = nonce_id * usize::from(SLOTS_PER_NONCE) + slot_id;
        let sample_start = slot_idx * self.reads_per_nonce * self.max_packed_size;
        let sample_len = self.reads_per_nonce * self.max_packed_size;
        let packed: Vec<i8> = self.stream_transfer.clone_dtoh(
            &self
                .d_samples
                .slice(sample_start..sample_start + sample_len),
        )?;
        let n = self.topology.n;
        Ok((0..self.reads_per_nonce)
            .map(|r| {
                let start = r * self.max_packed_size;
                unpack_spins(&packed[start..start + self.max_packed_size], n)
            })
            .collect())
    }

    fn poll_ctrl(&self) -> Result<Vec<i32>, SampleError> {
        Ok(self.stream_transfer.clone_dtoh(&self.d_ctrl)?)
    }

    /// Launch arm for the dense multi-spin kernel.
    fn launch_msa_dense(
        &self,
        cfg: LaunchConfig,
        num_betas: i32,
        sweeps_per_beta: i32,
        seed: u32,
    ) -> Result<(), SampleError> {
        let AlgoState::MsaDense {
            words,
            d_spins,
            d_replica_spins,
            lane,
            d_beta_fixed,
            d_delta_cut,
            d_neglog,
            ..
        } = &self.algo_state
        else {
            return Err(SampleError::Driver(
                "dense launch without dense state".into(),
            ));
        };
        let function = if self.plan.path == CoefficientPath::Int8 {
            &self.device.msa_dense
        } else {
            let kernels = self.device.msa_weighted.as_ref().ok_or_else(|| {
                SampleError::Unsupported("weighted MSA requires an MSA device open".into())
            })?;
            match self.plan.path {
                CoefficientPath::WeightedInt8 => &kernels.dense_int8,
                CoefficientPath::Wide if *lane == MsaLane::I32 => &kernels.dense_i32,
                CoefficientPath::Wide => &kernels.dense_f32,
                CoefficientPath::Float32 => &kernels.dense_real,
                CoefficientPath::Int8 => unreachable!(),
            }
        };
        let mut b = self.stream_compute.launch_builder(function);
        match &self.coefs {
            SlotCoefficients::Int8 { d_j, d_h, .. } => {
                b.arg(d_j);
                b.arg(d_h);
            }
            SlotCoefficients::Wide { d_j, d_h, .. } => {
                b.arg(d_j);
                b.arg(d_h);
            }
            SlotCoefficients::Float32 { d_j, d_h, .. } => {
                b.arg(d_j);
                b.arg(d_h);
            }
        }
        b.arg(&self.d_samples);
        b.arg(&self.d_energies);
        b.arg(&self.ladders.d_beta);
        b.arg(&num_betas);
        b.arg(&sweeps_per_beta);
        b.arg(&self.d_ctrl);
        b.arg(&self.dims.num_nonces);
        b.arg(&self.dims.reads_per_nonce);
        b.arg(&self.dims.n);
        b.arg(&self.dims.max_packed);
        b.arg(&seed);
        b.arg(words);
        b.arg(d_spins);
        b.arg(d_replica_spins);
        if self.plan.path != CoefficientPath::Int8 && *lane == MsaLane::I32 {
            let (Some(beta), Some(cut), Some(neglog)) = (d_beta_fixed, d_delta_cut, d_neglog)
            else {
                return Err(SampleError::Driver(
                    "dense integer acceptance buffers are missing".into(),
                ));
            };
            b.arg(beta);
            b.arg(cut);
            b.arg(neglog);
        }
        // SAFETY: the 16 arguments (19 for integer weighted lanes) match
        // cuda_msa_dense_self_feeding in order and type. Acceptance tables hold
        // num_betas, num_betas and NEGLOG_LEN entries. Coefficients match the
        // selected module. The builder allocates three matrix/output slots,
        // N * words spin words and ceil(N/32) * words * 64 transposed words
        // per nonce, with power-of-two words up to 16 (1,024 reads). Each block
        // uses 256 threads and dynamic shared memory for packed rows or a
        // coefficient tile, 256 reduction partials, 32 ballots, and an optional
        // per-rung threshold table on integer weighted lanes. Drop joins the
        // kernel before any buffer is released.
        unsafe {
            b.launch(cfg)?;
        }
        Ok(())
    }

    /// Launch arm for the sparse multi-spin kernel.
    fn launch_msa(
        &self,
        cfg: LaunchConfig,
        num_betas: i32,
        sweeps_per_beta: i32,
        seed: u32,
    ) -> Result<(), SampleError> {
        let AlgoState::Msa(msa) = &self.algo_state else {
            return Err(SampleError::Driver("launch_msa without msa state".into()));
        };
        let MsaState {
            d_color_starts,
            d_color_counts,
            d_color_nodes,
            num_colors,
            words,
            d_spill,
            shared_spins,
            use_wide,
            ..
        } = msa;
        let SlotCoefficients::Int8 { d_j, d_h, .. } = &self.coefs else {
            return Err(SampleError::Driver(
                "launch_msa without int8 coefficients".into(),
            ));
        };
        let dims = &self.dims;
        let function = if *use_wide {
            &self.device.msa_wide
        } else {
            &self.device.msa
        };
        let mut b = self.stream_compute.launch_builder(function);
        b.arg(&self.d_row_ptr);
        b.arg(&self.d_col_ind);
        b.arg(d_color_starts);
        b.arg(d_color_counts);
        b.arg(d_color_nodes);
        b.arg(num_colors);
        b.arg(d_j);
        b.arg(d_h);
        b.arg(&self.d_samples);
        b.arg(&self.d_energies);
        b.arg(&self.ladders.d_beta);
        b.arg(&num_betas);
        b.arg(&sweeps_per_beta);
        b.arg(&self.d_ctrl);
        b.arg(&dims.num_nonces);
        b.arg(&dims.reads_per_nonce);
        b.arg(&dims.n);
        b.arg(&dims.nnz);
        b.arg(&dims.max_packed);
        b.arg(&seed);
        b.arg(words);
        b.arg(d_spill);
        b.arg(shared_spins);
        // SAFETY: the 23 `b.arg` calls above mirror `cuda_msa_self_feeding` in
        // `kernels/msa.cu` in order, type and count; every buffer is sized by
        // `build` from the same `dims` the kernel receives, and the colour
        // buffers are bounded by `num_colors` / `dims.n`. `msa_layout` keeps
        // `shared_spins` within the shared budget by construction, and
        // `d_spill` holds `msa_spill_words` u64 for every nonce of this
        // launch.
        unsafe { b.launch(cfg) }?;
        Ok(())
    }

    fn launch_msa_weighted(
        &self,
        cfg: LaunchConfig,
        num_betas: i32,
        sweeps_per_beta: i32,
        seed: u32,
    ) -> Result<(), SampleError> {
        let AlgoState::MsaWeighted {
            lane,
            msa,
            d_beta_fixed,
            d_delta_cut,
            d_neglog,
        } = &self.algo_state
        else {
            return Err(SampleError::Driver(
                "launch_msa_weighted without weighted MSA state".into(),
            ));
        };
        let kernels = self.device.msa_weighted.as_ref().ok_or_else(|| {
            SampleError::Unsupported("weighted MSA requires an MSA device open".into())
        })?;
        let function = match (&self.coefs, lane) {
            (SlotCoefficients::Int8 { .. }, MsaLane::I32) => &kernels.int8,
            (SlotCoefficients::Int8 { .. }, MsaLane::F32) => {
                return Err(SampleError::Driver(
                    "int8 weighted coefficients require the i32 lane".into(),
                ))
            }
            (SlotCoefficients::Wide { .. }, MsaLane::I32) => &kernels.i32,
            (SlotCoefficients::Wide { .. }, MsaLane::F32) => &kernels.f32,
            (SlotCoefficients::Float32 { .. }, MsaLane::F32) => &kernels.real,
            (SlotCoefficients::Float32 { .. }, MsaLane::I32) => {
                return Err(SampleError::Driver(
                    "f32 coefficients require the f32 lane".into(),
                ))
            }
        };
        let MsaState {
            d_color_starts,
            d_color_counts,
            d_color_nodes,
            num_colors,
            words,
            d_spill,
            shared_spins,
            ..
        } = msa;
        let dims = &self.dims;
        let mut b = self.stream_compute.launch_builder(function);
        b.arg(&self.d_row_ptr);
        b.arg(&self.d_col_ind);
        b.arg(d_color_starts);
        b.arg(d_color_counts);
        b.arg(d_color_nodes);
        b.arg(num_colors);
        match &self.coefs {
            SlotCoefficients::Int8 { d_j, d_h, .. } => {
                b.arg(d_j);
                b.arg(d_h);
            }
            SlotCoefficients::Wide { d_j, d_h, .. } => {
                b.arg(d_j);
                b.arg(d_h);
            }
            SlotCoefficients::Float32 { d_j, d_h, .. } => {
                b.arg(d_j);
                b.arg(d_h);
            }
        }
        b.arg(&self.d_samples);
        b.arg(&self.d_energies);
        b.arg(&self.ladders.d_beta);
        b.arg(&num_betas);
        b.arg(&sweeps_per_beta);
        b.arg(&self.d_ctrl);
        b.arg(&dims.num_nonces);
        b.arg(&dims.reads_per_nonce);
        b.arg(&dims.n);
        b.arg(&dims.nnz);
        b.arg(&dims.max_packed);
        b.arg(&seed);
        b.arg(words);
        b.arg(d_spill);
        b.arg(shared_spins);
        if *lane == MsaLane::I32 {
            let (Some(beta_fixed), Some(delta_cut), Some(neglog)) =
                (d_beta_fixed, d_delta_cut, d_neglog)
            else {
                return Err(SampleError::Driver(
                    "integer MSA acceptance buffers are missing".into(),
                ));
            };
            b.arg(beta_fixed);
            b.arg(delta_cut);
            b.arg(neglog);
        }
        // SAFETY: the 26 arguments for I32, or 23 for F32, mirror
        // `cuda_msa_self_feeding` compiled with QUIP_MSA_WEIGHTED and its lane
        // define, in order, type and count. J and h match the selected storage.
        // `build` sizes every slot and colouring buffer from these same dimensions, and
        // checks the degree. `msa_layout` keeps `shared_spins` within the
        // shared budget by construction. The three I32 buffers hold
        // num_betas, num_betas and NEGLOG_LEN entries. `d_spill` holds
        // `msa_spill_words` u64 for every nonce of this launch. `Drop`
        // signals exit and synchronizes the compute stream before freeing them.
        unsafe { b.launch(cfg) }?;
        Ok(())
    }

    fn launch_sa(
        &self,
        cfg: LaunchConfig,
        num_betas: i32,
        sweeps_per_beta: i32,
        seed: u32,
    ) -> Result<(), SampleError> {
        let (AlgoState::Sa { d_state, .. }
        | AlgoState::SaWide { d_state, .. }
        | AlgoState::SaReal { d_state, .. }) = &self.algo_state
        else {
            return Err(SampleError::Driver("launch_sa without SA state".into()));
        };
        let global = d_state.is_some();
        let dense = self.topology.row_ptr.is_empty();
        let function = match (self.plan.path, global, dense) {
            (CoefficientPath::Int8, false, false) => &self.device.sa,
            (CoefficientPath::Wide, false, false) => &self.device.sa_wide,
            (path, global, dense) => {
                let kernels = self.device.sa_variants.as_ref().ok_or_else(|| {
                    SampleError::Unsupported("SA variants require an SA device open".into())
                })?;
                match (path, global, dense) {
                    (CoefficientPath::Int8, _, true) => &kernels.dense,
                    (CoefficientPath::WeightedInt8, _, true) => &kernels.int8_dense,
                    (CoefficientPath::Wide, _, true) => &kernels.wide_dense,
                    (CoefficientPath::Float32, _, true) => &kernels.real_dense,
                    (CoefficientPath::Int8, _, false) => &kernels.global,
                    (CoefficientPath::Wide, _, false) => &kernels.wide_global,
                    (CoefficientPath::WeightedInt8, false, false) => &kernels.int8,
                    (CoefficientPath::WeightedInt8, true, false) => &kernels.int8_global,
                    (CoefficientPath::Float32, false, false) => &kernels.real,
                    (CoefficientPath::Float32, true, false) => &kernels.real_global,
                }
            }
        };
        let dims = &self.dims;
        let mut b = self.stream_compute.launch_builder(function);
        b.arg(&self.d_row_ptr);
        b.arg(&self.d_col_ind);
        match &self.coefs {
            SlotCoefficients::Int8 { d_j, d_h, .. } => {
                b.arg(d_j);
                b.arg(d_h);
            }
            SlotCoefficients::Wide { d_j, d_h, .. } => {
                b.arg(d_j);
                b.arg(d_h);
            }
            SlotCoefficients::Float32 { d_j, d_h, .. } => {
                b.arg(d_j);
                b.arg(d_h);
            }
        }
        b.arg(&self.d_samples);
        b.arg(&self.d_energies);
        b.arg(&self.ladders.d_beta);
        b.arg(&num_betas);
        b.arg(&sweeps_per_beta);
        b.arg(&self.d_ctrl);
        b.arg(&dims.num_nonces);
        b.arg(&dims.reads_per_nonce);
        b.arg(&dims.n);
        b.arg(&dims.nnz);
        b.arg(&dims.max_packed);
        b.arg(&seed);
        match &self.algo_state {
            AlgoState::Sa { d_delta_energy, .. } => {
                b.arg(d_delta_energy);
            }
            AlgoState::SaWide { d_delta_energy, .. } => {
                b.arg(d_delta_energy);
            }
            AlgoState::SaReal { d_delta_energy, .. } => {
                b.arg(d_delta_energy);
            }
            _ => unreachable!("SA state checked above"),
        }
        b.arg(&dims.n);
        if let Some(state) = d_state {
            b.arg(state);
        }
        if let AlgoState::SaWide {
            d_beta_fixed,
            d_delta_cut,
            d_neglog,
            ..
        } = &self.algo_state
        {
            b.arg(d_beta_fixed);
            b.arg(d_delta_cut);
            b.arg(d_neglog);
        }
        // SAFETY: the coefficient plan selects matching buffers and kernel types.
        // Global state adds one pointer before the integer acceptance tables.
        // Local variants receive N <= SA_DEFAULT_NODES. All buffers remain alive
        // until Drop synchronizes the compute stream.
        unsafe { b.launch(cfg) }?;
        Ok(())
    }

    fn launch_gibbs(
        &self,
        cfg: LaunchConfig,
        num_betas: i32,
        sweeps_per_beta: i32,
        seed: u32,
    ) -> Result<(), SampleError> {
        let AlgoState::Gibbs {
            d_spill,
            shared_spins,
            d_block_starts,
            d_block_counts,
            d_color_nodes,
            num_colors,
            chunks_per_model,
            reads_per_chunk,
        } = &self.algo_state
        else {
            return Err(SampleError::Driver(
                "launch_gibbs without Gibbs state".into(),
            ));
        };
        let dims = &self.dims;
        let dense = self.topology.row_ptr.is_empty();
        let (function, variant) = match (self.plan.path, d_spill.is_some(), dense) {
            (CoefficientPath::Int8 | CoefficientPath::WeightedInt8, false, false) => {
                (&self.device.gibbs, "gibbs")
            }
            (path, spill, dense) => {
                let kernels = self.device.gibbs_variants.as_ref().ok_or_else(|| {
                    SampleError::Unsupported("Gibbs variants require a Gibbs device".into())
                })?;
                match (path, spill, dense) {
                    (CoefficientPath::Int8 | CoefficientPath::WeightedInt8, _, true) => {
                        (&kernels.dense, "gibbs-dense")
                    }
                    (CoefficientPath::Wide, _, true) => (&kernels.i32_dense, "gibbs-i32-dense"),
                    (CoefficientPath::Float32, _, true) => (&kernels.f32_dense, "gibbs-f32-dense"),
                    (CoefficientPath::Int8 | CoefficientPath::WeightedInt8, _, false) => {
                        (&kernels.spill, "gibbs-spill")
                    }
                    (CoefficientPath::Wide, false, false) => (&kernels.i32, "gibbs-i32"),
                    (CoefficientPath::Wide, true, false) => (&kernels.i32_spill, "gibbs-i32-spill"),
                    (CoefficientPath::Float32, false, false) => (&kernels.f32, "gibbs-f32"),
                    (CoefficientPath::Float32, true, false) => {
                        (&kernels.f32_spill, "gibbs-f32-spill")
                    }
                }
            }
        };
        let mut b = self.stream_compute.launch_builder(function);
        b.arg(&self.d_row_ptr);
        b.arg(&self.d_col_ind);
        b.arg(d_block_starts);
        b.arg(d_block_counts);
        b.arg(d_color_nodes);
        b.arg(num_colors);
        b.arg(&self.ladders.d_beta);
        b.arg(&num_betas);
        b.arg(&sweeps_per_beta);
        match &self.coefs {
            SlotCoefficients::Int8 { d_j, d_h, .. } => {
                b.arg(d_j);
                b.arg(d_h);
            }
            SlotCoefficients::Wide { d_j, d_h, .. } => {
                b.arg(d_j);
                b.arg(d_h);
            }
            SlotCoefficients::Float32 { d_j, d_h, .. } => {
                b.arg(d_j);
                b.arg(d_h);
            }
        }
        b.arg(&self.d_samples);
        b.arg(&self.d_energies);
        b.arg(&self.d_ctrl);
        b.arg(&dims.num_nonces);
        // The kernel's `blocks_per_nonce` and `chunks_per_model` are
        // the same quantity in this driver — a nonce is spread across
        // `sms_per_nonce` blocks and each block handles exactly one
        // chunk — so the value `build` already validated serves both.
        b.arg(chunks_per_model);
        b.arg(&dims.reads_per_nonce);
        b.arg(&dims.n);
        b.arg(&dims.nnz);
        b.arg(&dims.max_packed);
        b.arg(chunks_per_model);
        b.arg(reads_per_chunk);
        b.arg(&seed);
        let update_mode = i32::from(self.device.gibbs_metropolis);
        b.arg(&update_mode);
        if let Some(spill) = d_spill {
            b.arg(spill);
            b.arg(shared_spins);
        }
        // SAFETY: the coefficient plan selects matching h/J buffers and types.
        // The 24 `b.arg`
        // calls mirror `cuda_gibbs_self_feeding` in `kernels/gibbs.cu`
        // in order, type and count. The spill variant appends its
        // buffer and prefix length. `n`, `nnz`, `max_packed`, `num_nonces` and
        // `reads_per_nonce` are the values `build` sized the slot
        // buffers from; `num_colors`, `chunks_per_model` and
        // `reads_per_chunk` likewise bound the color-block arrays
        // `build` tiled per nonce. Above 4800 nodes the spill
        // instantiation uses a launch-sized prefix and a tail per block.
        // The buffers outlive the
        // launch: `Drop` signals exit and synchronizes
        // `stream_compute` before any `CudaSlice` field is freed.
        unsafe { b.launch(cfg) }?;
        *self
            .device
            .last_gibbs_variant
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(variant);
        Ok(())
    }

    fn launch(
        &mut self,
        active_nonces: usize,
        sweeps_per_beta: usize,
        seed: u32,
    ) -> Result<(), SampleError> {
        let _span = trace_span!("launch", active_nonces).entered();
        self.active_nonces = active_nonces;
        let limits = algo_limits(self.kernel);
        let blocks = active_nonces * limits.sms_per_nonce;
        let num_blocks = u32::try_from(blocks).map_err(|_| {
            SampleError::Driver(format!(
                "grid size {blocks} blocks does not fit the CUDA launch ABI"
            ))
        })?;
        let mut shared_mem_bytes = self.algo_state.shared_mem_bytes();
        if active_nonces > 1
            && matches!(
                self.algo_state,
                AlgoState::Msa(_) | AlgoState::MsaWeighted { .. }
            )
        {
            shared_mem_bytes = shared_mem_bytes.max(self.device.msa_one_block_shared_floor);
        }
        let cfg = LaunchConfig {
            grid_dim: (num_blocks, 1, 1),
            block_dim: (limits.threads_per_block, 1, 1),
            shared_mem_bytes,
        };
        // The kernels step from one slot's ladder to the next by this count.
        let num_betas = to_kernel_i32("num_betas", self.ladders.num_betas)?;
        let sweeps_per_beta = to_kernel_i32("sweeps_per_beta", sweeps_per_beta)?;

        // Establish the one ordering the ctrl protocol cannot arbitrate: every
        // cold-start slot must be uploaded and marked READY *before* the kernel
        // can run. Slot traffic and the beta schedule go out on
        // `stream_transfer`; this launch goes on `stream_compute`; and event
        // tracking is disabled for this device (see `CudaDevice::open`), so the
        // two streams are unordered. Without this drain a block can begin,
        // find no READY slot and — before the kernels grew their entry waits —
        // retire its nonce for the whole session, stranding every job the host
        // later admitted to it. The entry wait now survives that race, but the
        // ordering is still the host's to establish: the same window also lets
        // a block read a half-written `h`/`J` payload, which no amount of
        // kernel-side waiting can detect.
        //
        // Once per launch, not per slot: mid-session `upload_slot` traffic is
        // genuinely concurrent with the running kernel and is arbitrated by the
        // ctrl protocol, exactly as documented on `SelfFeedingSession`.
        self.stream_transfer.synchronize()?;

        // Buffer args are pushed as shared refs regardless of which side
        // (host driver vs. persistent kernel) mutates them: event tracking
        // is disabled for this device (see `CudaDevice::open`), so
        // cudarc's read/write distinction is inert here — the kernel's own
        // volatile ctrl protocol is the actual synchronization.
        match &self.algo_state {
            AlgoState::MsaDense { .. } => {
                self.launch_msa_dense(cfg, num_betas, sweeps_per_beta, seed)?;
            }
            AlgoState::Msa(_) => self.launch_msa(cfg, num_betas, sweeps_per_beta, seed)?,
            AlgoState::MsaWeighted { .. } => {
                self.launch_msa_weighted(cfg, num_betas, sweeps_per_beta, seed)?;
            }
            AlgoState::Sa { .. } | AlgoState::SaWide { .. } | AlgoState::SaReal { .. } => {
                self.launch_sa(cfg, num_betas, sweeps_per_beta, seed)?;
            }
            AlgoState::Gibbs { .. } => {
                self.launch_gibbs(cfg, num_betas, sweeps_per_beta, seed)?;
            }
        }
        self.launched = true;
        Ok(())
    }

    /// Pre-arm one nonce's `CTRL_EXIT_NOW` with `EXIT_AFTER_MODEL` before
    /// launch. The kernel then anneals exactly one model, publishes it and
    /// returns instead of spinning for the next slot. Used only by the
    /// isolated bench path ([`bench_one`]); the streaming path arms exit at
    /// teardown via [`Self::signal_exit`].
    fn set_exit_now(&mut self, nonce_id: usize) -> Result<(), SampleError> {
        let off = nonce_id * CTRL_STRIDE + CTRL_EXIT_NOW;
        self.stream_transfer
            .memcpy_htod(&[EXIT_AFTER_MODEL], &mut self.d_ctrl.slice_mut(off..=off))?;
        Ok(())
    }

    /// Raise `EXIT_ABORT` on every active nonce. Nothing this session holds
    /// is read after teardown, so the blocks leave mid-model rather than
    /// finish work nobody will score. The device comes back sooner.
    fn signal_exit(&mut self) -> Result<(), SampleError> {
        if !self.launched {
            return Ok(());
        }
        let exit = vec![EXIT_ABORT; 1];
        for nonce_id in 0..self.active_nonces {
            let off = nonce_id * CTRL_STRIDE + CTRL_EXIT_NOW;
            self.stream_transfer
                .memcpy_htod(&exit, &mut self.d_ctrl.slice_mut(off..=off))?;
        }
        Ok(())
    }

    /// Stop the persistent kernel right now. Raise `EXIT_ABORT` on every nonce
    /// (the SA and msa kernels peek it inside the sweep loop) and wait for the
    /// blocks to leave. After this the session is unlaunched; `Drop` then
    /// has nothing left to wait for.
    fn abort_now(&mut self) -> Result<(), SampleError> {
        self.signal_exit()?;
        self.wait_exit()
    }

    /// Wait until no queued work can still touch this session's buffers.
    ///
    /// Drains `stream_transfer` as well as `stream_compute`. Slot uploads and
    /// the `EXIT_NOW` writes from [`Self::signal_exit`] are queued there, and
    /// the two streams are unordered (event tracking is off), so a finished
    /// kernel says nothing about them. A kernel that has already returned
    /// makes the compute sync immediate, and `Drop` would then free `d_ctrl`
    /// while the `EXIT_NOW` copy is still in flight: a device write to freed
    /// memory, which surfaces as `CUDA_ERROR_LAUNCH_FAILED` on the next call.
    fn wait_exit(&mut self) -> Result<(), SampleError> {
        self.stream_transfer.synchronize()?;
        self.stream_compute.synchronize()?;
        self.launched = false;
        Ok(())
    }
}

impl Drop for SelfFeedingSession<'_> {
    fn drop(&mut self) {
        // Kernel must genuinely exit before any CudaSlice field is freed:
        // event tracking is disabled for this device (see CudaDevice::open),
        // so there is no automatic wait built into the Drop of those fields.
        //
        // That makes a failed synchronize unrecoverable rather than
        // ignorable. If we return without establishing that the kernel has
        // stopped, the `CudaSlice` fields are freed immediately afterwards
        // and a still-running persistent kernel keeps writing into
        // `d_samples`/`d_ctrl`/`d_energies`/the int8 or wide delta workspace
        // — a use-after-free on the device,
        // the exact scenario `CudaDevice::open`'s safety note rules out.
        // Leaking device memory is sound and aborting is sound; freeing
        // memory that is still in use is not. So escalate instead of giving
        // up: drain the compute stream, then the whole context, then abort.
        drop(self.signal_exit());
        let Err(e) = self.wait_exit() else {
            return;
        };
        eprintln!("cuda self-feeding teardown: stream sync failed: {e}");
        // A whole-context synchronize also covers work the per-stream sync
        // could not observe, so it is a genuine second chance rather than a
        // retry of the same call.
        if let Err(e) = self.device.ctx.synchronize() {
            eprintln!(
                "cuda self-feeding teardown: context sync also failed: {e}; aborting rather than \
                 freeing device buffers the persistent kernel may still be writing"
            );
            std::process::abort();
        }
    }
}

/// Structural + sampling-config identity a self-feeding session is built
/// for. A job can reuse the running session iff it matches: same graph
/// (topology, so the CSR/coloring/edge positions stay valid) and same rung
/// count (so its ladder fits its slot). The beta range and the schedule kind
/// are the job's own: every slot carries its ladder. `num_reads` only needs
/// to fit under the session's established per-slot capacity.
#[derive(Clone)]
struct SessionKey {
    n: usize,
    edges: Arc<[(usize, usize)]>,
    reads_per_nonce: usize,
    num_sweeps: usize,
    sweeps_per_beta: usize,
    /// Path and scale every job in the session runs at. A job on another
    /// path needs another kernel.
    plan: SessionArithmetic,
    kernel: KernelKind,
}

/// Arithmetic validated for one admitted job.
#[derive(Clone, Copy)]
struct JobPlan {
    arithmetic: SessionArithmetic,
}

impl SessionKey {
    fn seed(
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

    fn build_session<'a>(
        &self,
        device: &'a CudaDevice,
        graph: &IsingGraph,
        nonces: usize,
        betas: usize,
    ) -> Result<SelfFeedingSession<'a>, SampleError> {
        let topology = session_topology(
            device,
            self.kernel,
            graph,
            None,
            self.reads_per_nonce,
            betas,
            self.plan,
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

    fn plan_for(&self, job: &StreamJob) -> Result<JobPlan, String> {
        coefficients::plan(self.kernel, &job.graph).map(|coefficients| JobPlan {
            arithmetic: SessionArithmetic {
                coefficients,
                msa_lane: self.plan.msa_lane,
            },
        })
    }

    fn matches(&self, job: &StreamJob, plan: JobPlan) -> bool {
        self.n == job.graph.h.len()
            && self.edges == job.graph.edges
            && self.num_sweeps == job.params.num_sweeps
            && self.sweeps_per_beta == job.params.sweeps_per_beta.max(1)
            && self.plan == plan.arithmetic
            && job.params.num_reads.max(1) <= self.reads_per_nonce
    }

    /// The ladder `job` runs in its slot. `job` matches this key, so the
    /// rung count is the session's.
    fn ladder(&self, job: &StreamJob) -> Result<Vec<f32>, SampleError> {
        build_planned_beta_schedule(&job.graph, &job.params, self.plan.coefficients)
            .map(|(ladder, _)| ladder)
    }
}

/// Plan a bench job, forcing weighted MSA at its GCD scale when a lane is given.
pub(crate) fn bench_plan(
    graph: &IsingGraph,
    kernel: KernelKind,
    msa_lane: Option<MsaLane>,
) -> Result<CoefficientPlan, SampleError> {
    if msa_lane.is_some() && kernel != KernelKind::Msa {
        return Err(SampleError::Unsupported(
            "--msa-path requires the MSA kernel".into(),
        ));
    }
    let mut plan = coefficients::plan(kernel, graph).map_err(SampleError::Unsupported)?;
    if msa_lane.is_some() {
        // A unit model's nonzero coefficients are +/-1000 milli, so its GCD
        // is already 1000, as is the all-zero fallback. Other models' plans
        // already carry their own GCD scale.
        plan.path = CoefficientPath::Wide;
    }
    Ok(plan)
}

/// Run one job through a dedicated single-nonce self-feeding session:
/// upload to slot 0, launch, poll to completion, download, tear down.
/// Used by [`crate::sampler::sample_ising`] (the `Sampler::sample` path)
/// and as the streaming loop's oversized/incompatible-job fallback.
///
/// A graph with no nodes is answered directly with empty reads and never
/// touches the device.
///
/// # Errors
///
/// - [`SampleError::GraphTooLarge`] if `graph` has more nodes than the
///   ceiling this device opened with for the chosen kernel. This is
///   permanent for this session — the ceiling is fixed at open, so the
///   caller should reject the job rather than retry it.
/// - [`SampleError::Unsupported`] if no exact coefficient path can run this graph.
///   MSA routes by calibrated density and VRAM footprint. SA and Gibbs route by memory footprint.
/// - [`SampleError::Cuda`] or [`SampleError::Driver`] for a CUDA driver
///   fault at any stage: creating the session's streams and device buffers,
///   uploading the beta schedule or the job's `h`/`J`, launching the kernel,
///   polling the ctrl mailbox, or downloading the packed samples.
///
/// # Examples
///
/// ```no_run
/// use quip_solver_cuda::cuda_device::CudaDevice;
/// use quip_solver_cuda::streaming::sample_one;
/// use quip_solver_cuda::{IsingGraph, KernelKind, SampleParams};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let device = CudaDevice::open(0)?;
/// let graph = IsingGraph::new(vec![1.0, -1.0], vec![1.0], vec![(0, 1)]);
/// let params = SampleParams {
///     num_reads: 8,
///     ..SampleParams::default()
/// };
/// let reads = sample_one(&device, &graph, &params, KernelKind::Sa)?;
/// let best = reads.iter().map(|r| r.energy_milli).min();
/// # let _ = best;
/// # Ok(())
/// # }
/// ```
pub fn sample_one(
    device: &CudaDevice,
    graph: &IsingGraph,
    params: &SampleParams,
    kernel: KernelKind,
) -> Result<Vec<SamplerResult>, SampleError> {
    let mut plan = coefficients::plan(kernel, graph).map_err(SampleError::Unsupported)?;
    if kernel == KernelKind::Sa {
        if let Some(forced) = device.sa_force_path {
            if forced == plan.path
                || forced == CoefficientPath::Wide
                || (forced == CoefficientPath::WeightedInt8 && plan.path == CoefficientPath::Int8)
            {
                plan.path = forced;
            } else {
                return Err(SampleError::Unsupported(
                    "forced SA path cannot hold exact coefficients".into(),
                ));
            }
        }
    }
    Ok(
        sample_one_planned(device, graph, params, kernel, plan, None)?
            .into_iter()
            .map(|spins| score_spins(&spins, graph))
            .collect(),
    )
}

fn sample_one_planned(
    device: &CudaDevice,
    graph: &IsingGraph,
    params: &SampleParams,
    kernel: KernelKind,
    plan: CoefficientPlan,
    forced: Option<capacity::Storage>,
) -> Result<Vec<Vec<i8>>, SampleError> {
    let n = graph.num_nodes();
    if n == 0 {
        return Ok(vec![Vec::new(); params.num_reads.max(1)]);
    }

    let limits = algo_limits(kernel);
    let reads_per_nonce = params.num_reads.max(1).min(limits.max_reads);
    let (beta, sweeps_per_beta) = build_planned_beta_schedule(graph, params, plan)?;
    let topology = session_topology(
        device,
        kernel,
        graph,
        forced,
        reads_per_nonce,
        beta.len(),
        SessionArithmetic {
            coefficients: plan,
            msa_lane: None,
        },
    )?;

    let mut sess = SelfFeedingSession::build(
        device,
        kernel,
        topology,
        1,
        reads_per_nonce,
        beta.len(),
        SessionArithmetic {
            coefficients: plan,
            msa_lane: None,
        },
    )?;
    sess.upload_slot(0, 0, graph, &beta)?;
    let seed = kernel_seed(params.seed);
    sess.launch(1, sweeps_per_beta, seed)?;

    // No deadline: a model at the probed limit can anneal for days, and only
    // the caller decides when to stop waiting.
    while sess.poll_ctrl()?[0] != SLOT_COMPLETE {
        std::thread::sleep(Duration::from_millis(1));
    }
    let reads = sess.download_slot(0, 0)?;
    sess.signal_exit()?;
    sess.wait_exit()?;

    Ok(reads.into_iter().take(params.num_reads.max(1)).collect())
}

/// A real-valued read scored on the host with the original f64 coefficients.
#[derive(Clone, Debug)]
pub struct RealSample {
    /// Spin configuration, one entry per variable in {-1, +1}.
    pub spins: Vec<i8>,
    /// Ising energy without a model file's constant offset.
    pub energy: f64,
}

/// Real-valued reads returned by [`sample_one_real`].
pub type SampleSet = Vec<RealSample>;

/// Sample a graph on the device kernel, trying exact coefficients before real f32 storage.
///
/// # Errors
/// Returns the same device and capacity errors as [`sample_one`].
/// Non-finite or unrepresentable f32 coefficients are refused. Real f32
/// sessions also refuse beta schedules outside the finite f32 range.
pub fn sample_one_real(
    device: &CudaDevice,
    graph: &IsingGraph,
    params: &SampleParams,
) -> Result<SampleSet, SampleError> {
    let plan = real_plan(device, graph)?;
    let reads = sample_one_planned(device, graph, params, device.kernel, plan, None)?;
    Ok(reads
        .into_iter()
        .map(|read| RealSample {
            energy: real_energy(&read, graph),
            spins: read,
        })
        .collect())
}

/// Sample with an explicit sparse or dense storage tier.
/// Exact graphs retain their coefficients and constant diagonal terms.
///
/// # Errors
/// Returns the same coefficient, device, and capacity errors as [`sample_one_real`].
#[doc(hidden)]
pub fn sample_one_real_forced(
    device: &CudaDevice,
    graph: &IsingGraph,
    params: &SampleParams,
    storage: capacity::Storage,
) -> Result<SampleSet, SampleError> {
    let plan = if device.kernel == KernelKind::Msa && graph.edges.iter().any(|&(u, v)| u == v) {
        // Preserve the exact dense diagonal fixture, whose terms are constant.
        coefficients::plan(KernelKind::Msa, graph).map_err(SampleError::Unsupported)?
    } else {
        real_plan(device, graph)?
    };
    let reads = sample_one_planned(device, graph, params, device.kernel, plan, Some(storage))?;
    Ok(reads
        .into_iter()
        .map(|spins| RealSample {
            energy: real_energy(&spins, graph),
            spins,
        })
        .collect())
}

fn record_storage(device: &CudaDevice, topology: &SelfFeedingTopology) {
    *device
        .last_storage
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) =
        Some(if topology.row_ptr.is_empty() {
            capacity::Storage::Dense
        } else {
            capacity::Storage::Sparse
        });
}

/// Storage tier of the most recently built session on this device.
#[doc(hidden)]
#[must_use]
pub fn last_storage(device: &CudaDevice) -> Option<capacity::Storage> {
    *device
        .last_storage
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Kernel variant used by the most recent Gibbs launch on this device.
#[doc(hidden)]
#[must_use]
pub fn last_gibbs_variant(device: &CudaDevice) -> Option<&'static str> {
    *device
        .last_gibbs_variant
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn real_plan(device: &CudaDevice, graph: &IsingGraph) -> Result<CoefficientPlan, SampleError> {
    validate_real_graph(graph)?;
    match coefficients::plan(device.kernel, graph) {
        Ok(plan) => Ok(plan),
        Err(_)
            if graph
                .h
                .iter()
                .chain(&graph.j)
                .any(|&v| coefficients::to_milli(v).is_none()) =>
        {
            float_plan(graph)
        }
        Err(error) => Err(SampleError::Unsupported(error)),
    }
}

fn validate_real_graph(graph: &IsingGraph) -> Result<(), SampleError> {
    if graph.j.len() != graph.edges.len()
        || graph
            .edges
            .iter()
            .any(|&(u, v)| u >= graph.h.len() || v >= graph.h.len() || u == v)
    {
        return Err(SampleError::Unsupported(
            "real graph requires matching couplers and distinct in-range endpoints".into(),
        ));
    }
    for &value in graph.h.iter().chain(&graph.j) {
        crate::topology::real_coefficient(value).map_err(SampleError::Unsupported)?;
    }
    Ok(())
}

pub(crate) fn float_plan(graph: &IsingGraph) -> Result<CoefficientPlan, SampleError> {
    validate_real_graph(graph)?;
    let mut fields: Vec<f64> = graph.h.iter().map(|v| v.abs()).collect();
    for (&coupling, &(u, v)) in graph.j.iter().zip(graph.edges.iter()) {
        fields[u] += coupling.abs();
        fields[v] += coupling.abs();
    }
    // The kernel forms delta = +/-2 * field in f32.
    if fields
        .iter()
        .any(|&field| field > f64::from(f32::MAX) / 2.0)
    {
        return Err(SampleError::Unsupported(
            "real local field exceeds the finite f32 delta range".into(),
        ));
    }
    Ok(CoefficientPlan {
        path: CoefficientPath::Float32,
        scale_milli: 1000,
    })
}

/// Refuse a real-coefficient SA or Gibbs model whose rounded f32 local field
/// leaves the finite range, before device allocation. Both kernels add `h`
/// and then the row's couplings in this topology's order. Gibbs doubles a
/// freshly summed field, so half of `f32::MAX` suffices. SA doubles the field
/// into a cached delta and then adds `4 * J` per accepted neighbour flip, so
/// it gets a quarter: the doubled delta keeps 2x headroom for that rounding.
fn check_real_session_fields(
    kernel: KernelKind,
    path: CoefficientPath,
    topology: &SelfFeedingTopology,
    graph: &IsingGraph,
) -> Result<(), SampleError> {
    let limit = match kernel {
        KernelKind::Sa => f32::MAX / 4.0,
        KernelKind::Gibbs => f32::MAX / 2.0,
        KernelKind::Msa => return Ok(()),
    };
    if path == CoefficientPath::Float32 {
        check_real_fields(topology, graph, limit)
    } else {
        Ok(())
    }
}

/// Whether every rounded absolute local field stays at most `limit`.
fn check_real_fields(
    topology: &SelfFeedingTopology,
    graph: &IsingGraph,
    limit: f32,
) -> Result<(), SampleError> {
    let (j, h) = crate::topology::fill_real_coefficients(topology, graph)
        .map_err(SampleError::Unsupported)?;
    if topology.row_ptr.is_empty() {
        // A row has at most N + 1 additions on any reduction path. The
        // standard gamma bound covers f32 rounding regardless of grouping.
        let operations = f64::from(to_kernel_i32("dense row", topology.n)?) + 1.0;
        let error = operations * f64::from(f32::EPSILON);
        for (row, field) in j.chunks(topology.n).zip(h) {
            let bound = row.iter().map(|value| f64::from(value.abs())).sum::<f64>()
                + f64::from(field.abs());
            if bound / (1.0 - error) > f64::from(limit) {
                return Err(SampleError::Unsupported(
                    "real local field exceeds the finite f32 delta range after rounding".into(),
                ));
            }
        }
        return Ok(());
    }
    // Sum absolute f32 coefficients in the kernel's CSR order. This bounds
    // every signed partial sum, including rounding, before device allocation.
    for (row, field) in topology.row_ptr.windows(2).zip(h) {
        let start = usize::try_from(row[0]).expect("validated CSR row");
        let end = usize::try_from(row[1]).expect("validated CSR row");
        let bound = j[start..end]
            .iter()
            .fold(field.abs(), |sum, value| sum + value.abs());
        if bound > limit {
            return Err(SampleError::Unsupported(
                "real local field exceeds the finite f32 delta range after rounding".into(),
            ));
        }
    }
    Ok(())
}

pub(crate) fn real_energy(spins: &[i8], graph: &IsingGraph) -> f64 {
    let _span = trace_span!("energy_score", n = graph.h.len()).entered();
    let fields: f64 = graph
        .h
        .iter()
        .zip(spins)
        .map(|(&h, &s)| h * f64::from(s))
        .sum();
    fields
        + graph
            .j
            .iter()
            .zip(graph.edges.iter())
            .map(|(&j, &(u, v))| j * f64::from(spins[u]) * f64::from(spins[v]))
            .sum::<f64>()
}

/// Device-facing durations measured for one isolated single-shot bench run.
///
/// `kernel_ns` is the pure single-model launch time from a `CudaEvent` pair on
/// the compute stream (no persistent-kernel spin — the exit flag is pre-set).
/// `upload_ns`/`download_ns` are event-bracketed transfers on the transfer
/// stream (true transfer time, not host enqueue — async device work needs an
/// event pair rather than a bare `Instant`, since a `memcpy_htod`/`clone_dtoh`
/// call only enqueues work and returns immediately). `poll_wait_ns` is host
/// wall spent polling the ctrl mailbox for completion.
#[derive(Clone, Copy, Debug, Default)]
pub struct DeviceTimings {
    /// Single-model kernel execution time (ns), CUDA-event measured.
    pub kernel_ns: u64,
    /// `h`/`J`/ctrl upload time (ns), event-bracketed on the transfer stream.
    pub upload_ns: u64,
    /// Sample download time (ns), event-bracketed on the transfer stream.
    pub download_ns: u64,
    /// Host wall (ns) spent polling ctrl for `SLOT_COMPLETE`.
    pub poll_wait_ns: u64,
}

/// Milliseconds (cudarc's `elapsed_ms`) → nanoseconds, saturating.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn ms_to_ns(ms: f32) -> u64 {
    (f64::from(ms.max(0.0)) * 1.0e6) as u64
}

/// Create a timing-enabled CUDA event on `device`'s context.
///
/// `CU_EVENT_DEFAULT` (value 0) keeps timing enabled; `new_event(None)`
/// defaults to `CU_EVENT_DISABLE_TIMING`, which cannot feed `elapsed_ms`.
fn timing_event(device: &CudaDevice) -> Result<CudaEvent, SampleError> {
    Ok(device
        .ctx
        .new_event(Some(CUevent_flags::CU_EVENT_DEFAULT))?)
}

/// Poll `sess`'s first `num_nonces` ctrl mailboxes until all are
/// `SLOT_COMPLETE`, returning the host wall time spent waiting. Extracted from
/// [`bench_many`] to keep it under the crate's complexity cap. It has no
/// deadline; the driver of a benchmark sets any time cap.
fn poll_until_complete(
    sess: &SelfFeedingSession<'_>,
    num_nonces: usize,
) -> Result<u64, SampleError> {
    let poll_start = Instant::now();
    loop {
        let ctrl = sess.poll_ctrl()?;
        if (0..num_nonces).all(|n| ctrl[n * CTRL_STRIDE] == SLOT_COMPLETE) {
            return Ok(u64::try_from(poll_start.elapsed().as_nanos()).unwrap_or(u64::MAX));
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// Run ONE model through an isolated, non-persistent single-shot launch and
/// return its scored reads plus CUDA-event device timings.
///
/// Unlike [`sample_one`], this pre-arms `CTRL_EXIT_NOW` before launch so the
/// kernel anneals exactly one model and returns with no persistent spin,
/// making the launch a discrete instance `nsys`/`ncu` attribute cleanly.
/// Reuses the `.cu` kernels unchanged — no device code is added.
///
/// `msa_lane == None` plans normally and uses the default weighted lane.
/// `Some(lane)` forces weighted MSA, even for unit models, at the GCD scale.
///
/// # Errors
///
/// Same set as [`sample_one`]: [`SampleError::GraphTooLarge`] for an oversized
/// graph, [`SampleError::Unsupported`] for a graph the kernel cannot run,
/// and [`SampleError::Cuda`]/[`SampleError::Driver`] for any
/// driver fault while building the session, creating events, uploading,
/// launching, polling, or downloading.
pub fn bench_one(
    device: &CudaDevice,
    graph: &IsingGraph,
    params: &SampleParams,
    kernel: KernelKind,
    msa_lane: Option<MsaLane>,
) -> Result<(Vec<SamplerResult>, DeviceTimings), SampleError> {
    bench_many(device, graph, params, kernel, msa_lane, 1)
}

/// [`bench_one`] with `num_nonces` blocks annealing the same model at once,
/// one model per nonce, up to the device's stream width (its SMs divided by
/// the SMs each nonce uses), the way a mining session fills the device. Only nonce 0's
/// reads are downloaded and scored, so host time does not grow with
/// `num_nonces`.
///
/// # Errors
///
/// Those of [`bench_one`], plus [`SampleError::Unsupported`] when
/// `num_nonces` exceeds the device's stream width.
pub fn bench_many(
    device: &CudaDevice,
    graph: &IsingGraph,
    params: &SampleParams,
    kernel: KernelKind,
    msa_lane: Option<MsaLane>,
    num_nonces: usize,
) -> Result<(Vec<SamplerResult>, DeviceTimings), SampleError> {
    let plan = bench_plan(graph, kernel, msa_lane)?;
    let (reads, timing) =
        bench_many_planned(device, graph, params, kernel, msa_lane, num_nonces, plan)?;
    Ok((
        reads
            .into_iter()
            .map(|spins| score_spins(&spins, graph))
            .collect(),
        timing,
    ))
}

/// Time real f32 coefficients with `num_nonces` concurrent models.
/// Returned energies use the original f64 graph and exclude any file offset.
///
/// # Errors
/// Returns device and capacity errors as [`bench_many`], and refuses invalid f32
/// coefficients or beta schedules outside the finite f32 range.
pub fn bench_many_real(
    device: &CudaDevice,
    graph: &IsingGraph,
    params: &SampleParams,
    num_nonces: usize,
) -> Result<(SampleSet, DeviceTimings), SampleError> {
    let plan = float_plan(graph)?;
    let (reads, timing) =
        bench_many_planned(device, graph, params, device.kernel, None, num_nonces, plan)?;
    Ok((
        reads
            .into_iter()
            .map(|spins| RealSample {
                energy: real_energy(&spins, graph),
                spins,
            })
            .collect(),
        timing,
    ))
}

fn bench_many_planned(
    device: &CudaDevice,
    graph: &IsingGraph,
    params: &SampleParams,
    kernel: KernelKind,
    msa_lane: Option<MsaLane>,
    num_nonces: usize,
    plan: CoefficientPlan,
) -> Result<(Vec<Vec<i8>>, DeviceTimings), SampleError> {
    let num_nonces = num_nonces.max(1);
    let width = stream_width(device, kernel);
    if num_nonces > width {
        return Err(SampleError::Unsupported(format!(
            "{num_nonces} concurrent models exceed the device's stream width of {width}"
        )));
    }
    let n = graph.num_nodes();
    if n == 0 {
        return Ok((
            vec![Vec::new(); params.num_reads.max(1)],
            DeviceTimings::default(),
        ));
    }
    let limits = algo_limits(kernel);
    let reads_per_nonce = params.num_reads.max(1).min(limits.max_reads);
    let (beta, sweeps_per_beta) = build_planned_beta_schedule(graph, params, plan)?;
    let topology = session_topology(
        device,
        kernel,
        graph,
        None,
        reads_per_nonce,
        beta.len(),
        SessionArithmetic {
            coefficients: plan,
            msa_lane,
        },
    )?;
    let mut sess = SelfFeedingSession::build(
        device,
        kernel,
        topology,
        num_nonces,
        reads_per_nonce,
        beta.len(),
        SessionArithmetic {
            coefficients: plan,
            msa_lane,
        },
    )?;

    // --- Timed upload (beta + slot 0 + exit flag) on the transfer stream. ---
    let up0 = timing_event(device)?;
    let up1 = timing_event(device)?;
    up0.record(&sess.stream_transfer)?;
    for nonce in 0..num_nonces {
        sess.upload_slot(nonce, 0, graph, &beta)?;
        sess.set_exit_now(nonce)?;
    }
    up1.record(&sess.stream_transfer)?;
    sess.stream_transfer.synchronize()?; // commit setup before timing the launch
    let upload_ns = ms_to_ns(up0.elapsed_ms(&up1)?);

    // --- Timed launch on the compute stream (every nonce one model, then the kernel returns). ---
    let k0 = timing_event(device)?;
    let k1 = timing_event(device)?;
    let seed = kernel_seed(params.seed);
    k0.record(&sess.stream_compute)?;
    sess.launch(num_nonces, sweeps_per_beta, seed)?;
    k1.record(&sess.stream_compute)?;

    // --- Poll to completion (host wall), then timed download. ---
    let poll_wait_ns = poll_until_complete(&sess, num_nonces)?;
    let kernel_ns = ms_to_ns(k0.elapsed_ms(&k1)?);

    let dl0 = timing_event(device)?;
    let dl1 = timing_event(device)?;
    dl0.record(&sess.stream_transfer)?;
    let reads = sess.download_slot(0, 0)?;
    dl1.record(&sess.stream_transfer)?;
    sess.stream_transfer.synchronize()?;
    let download_ns = ms_to_ns(dl0.elapsed_ms(&dl1)?);

    sess.signal_exit()?;
    sess.wait_exit()?;

    let scored = reads.into_iter().take(params.num_reads.max(1)).collect();
    Ok((
        scored,
        DeviceTimings {
            kernel_ns,
            upload_ns,
            download_ns,
            poll_wait_ns,
        },
    ))
}

/// The job a nonce is currently annealing, the device slot holding it, when
/// the host admitted it, and when the kernel was first seen to hold it.
///
/// `device_access_time_us` counts from `kernel_started`, so it leaves out the
/// time a job waits for the launch or for the model ahead of it (QUI-2554).
struct ActiveSlot {
    slot: u8,
    job: StreamJob,
    admitted: Instant,
    /// The first ctrl poll that showed this slot `SLOT_ACTIVE`. For a slot
    /// first seen `SLOT_COMPLETE`, the poll before that one.
    kernel_started: Option<Instant>,
}

impl ActiveSlot {
    fn new(slot: u8, job: StreamJob) -> Self {
        Self {
            slot,
            job,
            admitted: Instant::now(),
            kernel_started: None,
        }
    }

    /// Record the ctrl `state` this slot showed at `polled`. `previous_poll`
    /// is the poll before it, the latest moment the kernel is known not to
    /// have started a slot that is first seen complete.
    fn observe(&mut self, state: i32, polled: Instant, previous_poll: Instant) {
        if self.kernel_started.is_some() {
            return;
        }
        self.kernel_started = match state {
            SLOT_ACTIVE => Some(polled),
            SLOT_COMPLETE => Some(previous_poll.max(self.admitted)),
            _ => None,
        };
    }

    /// Time on the device and time queued before it, for a slot seen complete
    /// at `completed`. The resolution of both is the poll interval.
    fn device_and_queue(&self, completed: Instant) -> (Duration, Duration) {
        let started = self.kernel_started.unwrap_or(self.admitted);
        (
            completed.saturating_duration_since(started),
            started.saturating_duration_since(self.admitted),
        )
    }
}

/// Per-nonce ACTIVE/NEXT slot bookkeeping. Port of `GPU/slot_rotation.py`.
///
/// Occupancy is encoded exactly once, by the `Option`s: an idle nonce has a
/// single representation (`None`), and a slot index only exists where a job
/// exists. There is no `-1` sentinel to cast into a buffer index, so
/// "occupied" and "which slot" cannot disagree.
#[derive(Default)]
struct SlotState {
    active: Option<ActiveSlot>,
    next: Option<(u8, StreamJob)>,
}

impl SlotState {
    fn is_idle(&self) -> bool {
        self.active.is_none()
    }

    /// True when this nonce holds no job at all — neither ACTIVE nor NEXT.
    fn is_vacant(&self) -> bool {
        self.active.is_none() && self.next.is_none()
    }

    /// A slot index this nonce is not already using, or `None` if ACTIVE and
    /// NEXT between them account for every slot.
    fn free_slot(&self) -> Option<u8> {
        let active = self.active.as_ref().map(|a| a.slot);
        let next = self.next.as_ref().map(|(slot, _)| *slot);
        (0..SLOTS_PER_NONCE).find(|i| Some(*i) != active && Some(*i) != next)
    }

    /// Where this nonce's next job goes: a free slot while it still has room
    /// (idle, or running with nothing queued behind), else `None`. This is the
    /// whole refill decision — "wants a job" and "has somewhere to put it"
    /// cannot disagree because they are answered together.
    fn open_slot(&self) -> Option<u8> {
        if self.active.is_some() && self.next.is_some() {
            return None;
        }
        self.free_slot()
    }

    /// Take a pulled job: as ACTIVE if this nonce is idle, otherwise as the
    /// NEXT job queued behind the one already running.
    fn admit(&mut self, slot: u8, job: StreamJob) {
        if self.is_idle() {
            self.assign_active(slot, job);
        } else {
            self.assign_next(slot, job);
        }
    }

    fn assign_active(&mut self, slot: u8, job: StreamJob) {
        self.active = Some(ActiveSlot::new(slot, job));
    }

    fn assign_next(&mut self, slot: u8, job: StreamJob) {
        self.next = Some((slot, job));
    }

    /// Retire the ACTIVE job and promote NEXT (if any) into its place.
    /// Returns the retired job, or `None` if this nonce was already idle.
    ///
    /// `nonce_ctrl` is this nonce's ctrl words from the poll at `seen` that
    /// showed the completion. The kernel claims NEXT as soon as it publishes
    /// the completion, so that poll usually shows the promoted slot active
    /// already, and its device clock starts there.
    fn rotate_on_completion(&mut self, nonce_ctrl: &[i32], seen: Instant) -> Option<ActiveSlot> {
        let done = self.active.take()?;
        self.active = self.next.take().map(|(slot, job)| {
            let mut promoted = ActiveSlot::new(slot, job);
            promoted.observe(nonce_ctrl[usize::from(slot)], seen, seen);
            promoted
        });
        Some(done)
    }

    /// Take every job this nonce still holds (ACTIVE then NEXT), leaving it
    /// idle. Used to reject in-flight work when a session aborts, so no job
    /// is dropped without a `StreamResult`.
    fn drain_jobs(&mut self) -> Vec<StreamJob> {
        let mut jobs = Vec::new();
        if let Some(active) = self.active.take() {
            jobs.push(active.job);
        }
        if let Some((_, job)) = self.next.take() {
            jobs.push(job);
        }
        jobs
    }
}

/// `Sampler::stream_width()` for the CUDA backend: `max_sms / sms_per_nonce`.
///
/// # Examples
///
/// ```no_run
/// use quip_solver_cuda::cuda_device::CudaDevice;
/// use quip_solver_cuda::streaming::stream_width;
/// use quip_solver_cuda::KernelKind;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let device = CudaDevice::open(0)?;
/// // Gibbs spends 4 SMs per nonce, so it runs a quarter of SA's width.
/// assert!(stream_width(&device, KernelKind::Sa) >= stream_width(&device, KernelKind::Gibbs));
/// # Ok(())
/// # }
/// ```
#[must_use]
pub fn stream_width(device: &CudaDevice, kernel: KernelKind) -> usize {
    capacity::instances(kernel, device.max_sms)
}

enum Pull {
    Job(StreamJob),
    Mismatch(StreamJob),
    /// No path holds this job exactly. The caller rejects it as Capacity and
    /// keeps the session: one refused job must not cost the jobs in flight.
    Refused(StreamJob, String),
    Empty,
    Closed,
}

fn try_pull(jobs: &mut Receiver<StreamJob>, key: &SessionKey) -> Pull {
    match jobs.try_recv() {
        Ok(j) => match key.plan_for(&j) {
            Err(why) => Pull::Refused(j, why),
            Ok(plan) if key.matches(&j, plan) => Pull::Job(j),
            Ok(_) => Pull::Mismatch(j),
        },
        Err(TryRecvError::Empty) => Pull::Empty,
        Err(TryRecvError::Disconnected) => Pull::Closed,
    }
}

fn send_reject(out: &Sender<StreamResult>, job: StreamJob, err: WireSampleError) {
    // Discarded deliberately: `blocking_send` only fails once the result
    // channel is closed, i.e. the consumer is gone and no result of any kind
    // can still be delivered. Every caller either follows this with a send of
    // its own (see `emit_completion`, which does set `exhausted` on that same
    // condition) or is already on an abort path, so there is nothing a
    // rejection could recover here.
    drop(out.blocking_send(StreamResult {
        job_id: job.job_id,
        outcome: StreamOutcome::Completed(Err(err)),
        device_access_time_us: 0,
    }));
}

/// Score one completed job's downloaded reads and emit its `StreamResult`.
///
/// A failed download is reported as a `DeviceFault` rather than banked as an
/// empty success: telling the coordinator a job succeeded with zero reads
/// loses the work permanently, and a slot that downloads COMPLETE samples
/// wrong is the same device condition a ctrl-mailbox read failure already
/// ends the session over (see `scan_completions`).
///
/// Returns `false` once the result channel has closed.
fn emit_completion(
    out: &Sender<StreamResult>,
    done: ActiveSlot,
    completed: Instant,
    reads: Result<Vec<Vec<i8>>, SampleError>,
    budget: &mut DriverBudget,
) -> bool {
    let (device, queue) = done.device_and_queue(completed);
    // Saturating rather than wrapping: a residency that overflows `u64`
    // microseconds (~584,000 years) should report "immeasurably long", not a
    // small number.
    let device_access_time_us = u64::try_from(device.as_micros()).unwrap_or(u64::MAX);
    // Queue time is for debugging, not a production metric, so it goes to the
    // log and not to the result.
    tracing::debug!(
        queue_us = u64::try_from(queue.as_micros()).unwrap_or(u64::MAX),
        device_us = device_access_time_us,
        "stream job timing"
    );
    let reads = match reads {
        Ok(reads) => reads,
        Err(e) => {
            eprintln!("cuda streaming slot download failed: {e}");
            send_reject(out, done.job, e.into());
            return true;
        }
    };
    let scored = budget.mark();
    let reads: Vec<Vec<i8>> = reads
        .into_iter()
        .take(done.job.params.num_reads.max(1))
        .collect();
    let results: Vec<SamplerResult> = score_reads_parallel(&reads, &done.job.graph);
    budget.charge(Bucket::Score, scored);

    // Charged separately from scoring: this send is where consumer-side
    // backpressure shows up, and QUI-870 needs a slow consumer to be
    // distinguishable from slow host scoring.
    let sent = budget.mark();
    let delivered = out
        .blocking_send(StreamResult {
            job_id: done.job.job_id,
            outcome: StreamOutcome::Completed(Ok(results)),
            device_access_time_us,
        })
        .is_ok();
    budget.charge(Bucket::Consumer, sent);
    delivered
}

/// Driver state that outlives any single session.
///
/// These fields span the whole `run_stream` call: the budget because uptime is
/// the variable QUI-870 measures, and the governor because a yield decision
/// applies to the device rather than to one session.
struct DriverContext<'a> {
    budget: &'a mut DriverBudget,
    gov: &'a UtilGovernor,
    stall: StallConfig,
}

/// Why a session stopped drawing jobs from the channel.
enum Halt {
    /// Nothing available right now; the channel is still open.
    Idle,
    /// The job channel closed. Nothing further will ever arrive.
    Closed,
    /// A job arrived that this session cannot run. It is carried out here so
    /// it seeds the next session instead of being dropped.
    Mismatch(StreamJob),
}

impl Halt {
    /// True once this session will pull no further job.
    fn is_exhausted(&self) -> bool {
        !matches!(self, Halt::Idle)
    }
}

/// The channel ends one session pulls jobs from and pushes results to, plus
/// the identity a pulled job must match to run on it. Bundled so the session
/// helpers thread one parameter instead of three.
struct Feed<'a> {
    jobs: &'a mut Receiver<StreamJob>,
    key: &'a SessionKey,
    out: &'a Sender<StreamResult>,
    /// Watermark for generations the coordinator abandoned on reseed. Jobs at or
    /// below it are emitted as `Cancelled` at dequeue rather than sampled.
    cancel: &'a CancelToken,
}

/// Emit a `Cancelled` result for a job from an abandoned generation so the
/// coordinator refunds its credit and the pipeline keeps depth. Returns `false`
/// once the result channel has closed.
fn emit_cancelled(out: &Sender<StreamResult>, job: StreamJob) -> bool {
    out.blocking_send(StreamResult {
        job_id: job.job_id,
        outcome: StreamOutcome::Cancelled,
        device_access_time_us: 0,
    })
    .is_ok()
}

/// The seed job for the next session: one carried over from this session, or
/// a fresh blocking receive — unless the job channel has already closed,
/// which ends the stream.
fn next_seed(feed: &mut Feed<'_>, halt: Halt) -> Option<StreamJob> {
    match halt {
        Halt::Mismatch(job) => Some(job),
        Halt::Closed => None,
        Halt::Idle => feed.jobs.blocking_recv(),
    }
}

/// Answer a job whose graph has no nodes without touching the device.
///
/// Returns `false` once the result channel has closed: nothing produced from
/// here on can reach anyone. That is the same condition the completion path
/// treats as exhaustion, and here there is no in-flight work to drain.
fn answer_empty_graph(out: &Sender<StreamResult>, job: StreamJob) -> bool {
    let reads = job.params.num_reads.max(1);
    out.blocking_send(StreamResult {
        job_id: job.job_id,
        outcome: StreamOutcome::Completed(Ok((0..reads)
            .map(|_| SamplerResult {
                spins: vec![],
                energy_milli: 0,
            })
            .collect())),
        device_access_time_us: 0,
    })
    .is_ok()
}

/// True when at least one model is ACTIVE on the device and every ACTIVE
/// model belongs to a generation the coordinator has abandoned. NEXT slots
/// are ignored: by the time the pump notices a cancel, `refill_slots` may
/// already have admitted the new round's first jobs behind the stale ones,
/// and those must not block the abort.
fn abort_due(slots: &[SlotState], cancel: &CancelToken) -> bool {
    let mut active = 0usize;
    for slot in slots {
        if let Some(a) = slot.active.as_ref() {
            active += 1;
            if !cancel.is_cancelled(a.job.watermark) {
                return false;
            }
        }
    }
    active > 0
}

/// Empty every slot after an abort: stale jobs are refunded as `Cancelled`,
/// live ones (a new-round NEXT job already uploaded) as `Reject(DeviceBusy)`
/// so the coordinator re-stages fresh work. Either way the credit comes
/// back. Returns how many jobs were released.
fn cancel_held(slots: &mut [SlotState], out: &Sender<StreamResult>, cancel: &CancelToken) -> usize {
    let mut n = 0;
    for slot in slots {
        for job in slot.drain_jobs() {
            n += 1;
            if cancel.is_cancelled(job.watermark) {
                let _ = emit_cancelled(out, job);
            } else {
                send_reject(out, job, WireSampleError::DeviceBusy);
            }
        }
    }
    n
}

/// Reject every job these nonces still hold with `reason`, so none is dropped
/// without a `StreamResult` — the coordinator is blocked on one per job.
fn reject_held(slots: &mut [SlotState], out: &Sender<StreamResult>, reason: &WireSampleError) {
    for slot in slots {
        for job in slot.drain_jobs() {
            send_reject(out, job, reason.clone());
        }
    }
}

/// Per-session RNG seed for the kernel.
///
/// The seed must actually differ per session, or every session anneals the
/// same trajectories. Wall-clock nanoseconds are the entropy
/// (`Instant::now().elapsed()` is not — it measures the few nanoseconds
/// between its own two calls), mixed with the seed job's own `params.seed` so
/// two sessions starting in the same clock tick still diverge.
/// [`kernel_seed`] spreads both inputs across the whole `u32` rather than
/// exposing raw low bits.
fn session_seed(job_seed: u64) -> u32 {
    let wall_nanos = u64::try_from(
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or(Duration::ZERO)
            .as_nanos(),
    )
    .unwrap_or(u64::MAX);
    kernel_seed(wall_nanos ^ job_seed)
}

/// Collect the batch a session launches with: the already-received `seed`
/// plus whatever else is queued behind it.
///
/// `launch_self_feeding`'s grid size is fixed for the kernel's whole lifetime
/// (no adding nonces after launch), so it is worth waiting past the first
/// quiet moment. This keeps pulling until either `width` is reached, a hard
/// cap elapses, or a full idle timeout passes with nothing new arriving: a
/// burst source such as a coordinator dispatching its whole staged queue
/// arrives in well under the idle timeout, while a genuinely slow or empty
/// source gives up after it.
fn drain_cold_start(feed: &mut Feed<'_>, seed: StreamJob, width: usize) -> (Vec<StreamJob>, Halt) {
    let mut cold = vec![seed];
    let hard_cap = Instant::now() + Duration::from_secs(3);
    let idle_timeout = Duration::from_millis(150);
    let mut last_arrival = Instant::now();
    while cold.len() < width && Instant::now() < hard_cap {
        match try_pull(feed.jobs, feed.key) {
            Pull::Job(j) => {
                if feed.cancel.is_cancelled(j.watermark) {
                    let _ = emit_cancelled(feed.out, j);
                } else {
                    cold.push(j);
                    last_arrival = Instant::now();
                }
            }
            Pull::Refused(job, why) => {
                eprintln!("quip-solver-cuda: refusing job: {why}");
                send_reject(feed.out, job, WireSampleError::Capacity);
            }
            Pull::Mismatch(j) => return (cold, Halt::Mismatch(j)),
            Pull::Empty => {
                if last_arrival.elapsed() > idle_timeout {
                    break;
                }
                std::thread::sleep(Duration::from_millis(1));
            }
            Pull::Closed => return (cold, Halt::Closed),
        }
    }
    (cold, Halt::Idle)
}

/// Fill NEXT slots and revive idle nonces from the job channel, without
/// blocking. `Halt::Idle` means the channel is merely empty for now.
fn refill_slots(
    sess: &mut SelfFeedingSession<'_>,
    slots: &mut [SlotState],
    feed: &mut Feed<'_>,
    budget: &mut DriverBudget,
) -> Halt {
    for (nonce_id, slot) in slots.iter_mut().enumerate() {
        while let Some(free) = slot.open_slot() {
            match try_pull(feed.jobs, feed.key) {
                Pull::Job(j) => {
                    if feed.cancel.is_cancelled(j.watermark) {
                        if !emit_cancelled(feed.out, j) {
                            return Halt::Closed;
                        }
                        continue;
                    }
                    let uploaded = budget.mark();
                    let upload = feed.key.ladder(&j).and_then(|ladder| {
                        sess.upload_slot(nonce_id, usize::from(free), &j.graph, &ladder)
                    });
                    budget.charge(Bucket::Upload, uploaded);
                    if let Err(e) = upload {
                        send_reject(feed.out, j, e.into());
                        continue;
                    }
                    slot.admit(free, j);
                }
                Pull::Refused(job, why) => {
                    eprintln!("quip-solver-cuda: refusing job: {why}");
                    send_reject(feed.out, job, WireSampleError::Capacity);
                }
                Pull::Mismatch(j) => return Halt::Mismatch(j),
                Pull::Empty => break,
                Pull::Closed => return Halt::Closed,
            }
        }
    }
    Halt::Idle
}

/// What one completion-scan pass observed.
struct Scan {
    /// At least one slot was COMPLETE and was emitted, so the caller should
    /// look again rather than back off.
    progressed: bool,
    /// The result channel closed: nothing more can be delivered.
    output_closed: bool,
}

/// Poll the ctrl mailbox once and emit every slot the kernel has finished,
/// promoting each nonce's NEXT job into the ACTIVE position it vacates.
fn scan_completions(
    sess: &SelfFeedingSession<'_>,
    slots: &mut [SlotState],
    out: &Sender<StreamResult>,
    budget: &mut DriverBudget,
    previous_poll: &mut Instant,
) -> Result<Scan, SampleError> {
    let polled = budget.mark();
    let ctrl = sess.poll_ctrl();
    budget.charge(Bucket::Poll, polled);
    let ctrl = ctrl?;
    let seen = Instant::now();
    let before = std::mem::replace(previous_poll, seen);
    let mut scan = Scan {
        progressed: false,
        output_closed: false,
    };
    for (nonce_id, slot) in slots.iter_mut().enumerate() {
        // `active` carries the slot index only when a job occupies it, so
        // there is no idle sentinel to cast and `idx` cannot wrap into
        // another nonce's ctrl word.
        let Some(active) = slot.active.as_mut() else {
            continue;
        };
        let active_slot = usize::from(active.slot);
        let idx = nonce_id * CTRL_STRIDE + active_slot;
        active.observe(ctrl[idx], seen, before);
        if ctrl[idx] != SLOT_COMPLETE {
            continue;
        }
        scan.progressed = true;
        let downloaded = budget.mark();
        let reads = sess.download_slot(nonce_id, active_slot);
        budget.charge(Bucket::Download, downloaded);
        // Always `Some`: `active` was matched immediately above.
        let nonce_ctrl = &ctrl[nonce_id * CTRL_STRIDE..][..CTRL_STRIDE];
        let Some(done) = slot.rotate_on_completion(nonce_ctrl, seen) else {
            continue;
        };
        budget.record_completions(1);
        if !emit_completion(out, done, seen, reads, budget) {
            scan.output_closed = true;
        }
    }
    Ok(scan)
}

/// Pump a launched session until every job it holds has produced a
/// `StreamResult`: keep the nonces fed, then emit whatever the kernel has
/// finished. `halt` carries the cold start's outcome in and the session's
/// final outcome back out.
fn pump_session(
    sess: &mut SelfFeedingSession<'_>,
    slots: &mut [SlotState],
    feed: &mut Feed<'_>,
    mut halt: Halt,
    ctx: &mut DriverContext<'_>,
    stall_floor: Duration,
) -> Halt {
    let mut exhausted = halt.is_exhausted();
    // When the pipeline last went completely empty; `None` while it holds a job.
    let mut empty_since: Option<Instant> = None;
    // When a slot last completed, and the longest wait between completions seen
    // so far. The stall cutoff is derived from the latter (see [`stall_cutoff`])
    // so a session whose jobs legitimately take minutes is not torn down
    // mid-flight.
    let mut last_completion = Instant::now();
    let mut longest_gap = Duration::ZERO;
    // The ctrl poll before the current one, for the device clock of a slot
    // that completes between two polls.
    let mut previous_poll = Instant::now();
    loop {
        ctx.budget.maybe_report();
        // Yielding ends the session rather than pausing inside it. The
        // persistent kernel holds its SMs until its `CTRL_EXIT_NOW` flag is
        // raised (`kernels/sa.cu`, the indefinite READY wait), so a driver that
        // merely slept would leave the kernel resident and spinning — starving
        // ourselves without freeing anything for the process we meant to yield
        // to. Stopping the refill drains what is in flight; the teardown in
        // `run_session` is what actually releases the device, and `run_stream`
        // does the waiting from there.
        if !exhausted && ctx.gov.should_throttle() {
            exhausted = true;
        }
        // Abort-on-cancel, checked before the refill so a job from the new
        // round is not admitted and then bounced. Once the coordinator has
        // abandoned the generation of every model this session holds, the
        // kernel is annealing models nobody will score. Raise EXIT_ABORT so
        // the blocks leave mid-model (kernels/sa.cu and kernels/msa.cu peek
        // the flag inside the sweep loop), wait for them, refund every held
        // job, and end the session; `run_session` then seeds a fresh one from
        // the new round's first job. Letting the models finish and dropping
        // their results cost roughly half a batch of GPU time per round
        // change.
        if abort_due(slots, feed.cancel) {
            // Charged to Poll for lack of a bucket of its own: the wait is
            // for the device, which is what Poll otherwise measures.
            let aborted = ctx.budget.mark();
            match sess.abort_now() {
                Ok(()) => {
                    let n = cancel_held(slots, feed.out, feed.cancel);
                    eprintln!(
                        "quip-solver-cuda: round cancelled; aborted {n} in-flight models and \
                         rebuilding the self-feeding session"
                    );
                }
                Err(e) => {
                    // Some nonces may already hold EXIT_ABORT and will leave
                    // without publishing, so nothing held here can complete.
                    // Same recovery as an unreadable ctrl mailbox: refund the
                    // held jobs as DeviceBusy and rebuild.
                    eprintln!(
                        "quip-solver-cuda: abort-on-cancel failed ({e}); rebuilding the \
                         self-feeding session"
                    );
                    reject_held(slots, feed.out, &WireSampleError::DeviceBusy);
                }
            }
            ctx.budget.charge(Bucket::Poll, aborted);
            break;
        }
        if !exhausted {
            halt = refill_slots(sess, slots, feed, ctx.budget);
            exhausted = halt.is_exhausted();
        }
        let empty = slots.iter().all(SlotState::is_vacant);
        if exhausted && empty {
            break;
        }
        if empty {
            // Nothing in flight and nothing queued, so there is no completion
            // left for this session to observe. Staying here only holds the
            // persistent kernel resident on every SM it launched with: it spins
            // for a READY slot until an explicit EXIT_NOW, which only teardown
            // writes. Ending the session is what releases the device, and
            // `next_seed` then parks in a blocking receive rather than a poll
            // loop. `halt` is `Halt::Idle` on this path by construction --
            // `exhausted` is false, so `refill_slots` ran and returned it.
            if empty_since.get_or_insert_with(Instant::now).elapsed() >= IDLE_TEARDOWN {
                break;
            }
        } else {
            empty_since = None;
            // Stall watchdog. The host waits for SLOT_COMPLETE while the kernel
            // waits for SLOT_READY, so any divergence between the two parks both
            // sides permanently, with each behaving exactly as written -- there
            // is nothing lower down that can notice. Observed in the field as a
            // miner pinned at 100% GPU utilization for a day with
            // `jobs_completed` frozen and the coordinator's whole credit pool
            // stranded in slots that never complete. Rebuild instead of waiting:
            // rejecting the held jobs refunds their credits, so the coordinator
            // refills the pipeline, and the next seed launches a fresh kernel.
            //
            // `DeviceBusy`, not `DeviceFault`: the
            // in-process rebuild below IS the recovery, and a fault would end
            // the whole session before it runs. If the device is genuinely
            // gone, the rebuild itself fails and that error is the
            // session-fatal signal.
            let stalled = last_completion.elapsed();
            if stalled >= stall_cutoff(stall_floor, longest_gap) {
                eprintln!(
                    "quip-solver-cuda: no slot completed in {stalled:?}; rebuilding the \
                     self-feeding session"
                );
                reject_held(slots, feed.out, &WireSampleError::DeviceBusy);
                break;
            }
        }
        let scan = match scan_completions(sess, slots, feed.out, ctx.budget, &mut previous_poll) {
            Ok(scan) => scan,
            Err(e) => {
                // The ctrl mailbox is what tells us a slot finished, so once
                // it is unreadable no in-flight job can ever be observed as
                // COMPLETE. Reject everything still held instead of breaking
                // out and dropping it silently. `DeviceBusy` for the same
                // reason as the stall watchdog above: the break leads to a
                // rebuild, and a rebuild against a dead device surfaces its
                // own fault.
                eprintln!("cuda streaming ctrl poll failed: {e}");
                reject_held(slots, feed.out, &WireSampleError::DeviceBusy);
                break;
            }
        };
        if scan.progressed {
            longest_gap = longest_gap.max(last_completion.elapsed());
            last_completion = Instant::now();
        }
        if scan.output_closed {
            exhausted = true;
        }
        if !scan.progressed {
            let spun = ctx.budget.mark();
            std::thread::sleep(Duration::from_millis(1));
            ctx.budget.charge(Bucket::Spin, spun);
        }
    }
    halt
}

/// Run one persistent-kernel session end to end and return the job that
/// seeds the next one, or `None` once the job channel has closed.
///
/// A session is pinned to one graph topology and beta-schedule shape (see
/// [`SessionKey`]); the first job that does not match ends it and seeds its
/// successor.
fn run_session(
    device: &CudaDevice,
    kernel: KernelKind,
    seed: StreamJob,
    jobs: &mut Receiver<StreamJob>,
    out: &Sender<StreamResult>,
    cancel: &CancelToken,
    ctx: &mut DriverContext<'_>,
) -> Option<StreamJob> {
    let watermark = seed.watermark;
    let limits = algo_limits(kernel);
    let reads_per_nonce = seed.params.num_reads.max(1).min(limits.max_reads);
    let key = match SessionKey::seed(&seed, reads_per_nonce, kernel, None) {
        Ok(key) => key,
        Err(why) => {
            eprintln!("quip-solver-cuda: refusing job: {why}");
            send_reject(out, seed, WireSampleError::Capacity);
            return jobs.blocking_recv();
        }
    };
    if seed.graph.num_nodes() == 0 {
        // Degenerate empty-graph job: no kernel needed, answer directly.
        if !answer_empty_graph(out, seed) {
            return None;
        }
        return jobs.blocking_recv();
    }

    // Seed from a generation the coordinator abandoned on reseed: emit Cancelled
    // (refunds the credit) and advance to the next seed rather than spinning up a
    // kernel for stale work.
    if cancel.is_cancelled(seed.watermark) {
        if !emit_cancelled(out, seed) {
            return None;
        }
        return jobs.blocking_recv();
    }

    let width = stream_width(device, kernel);
    let job_seed = seed.params.seed;
    let (beta, sweeps_per_beta) =
        match build_planned_beta_schedule(&seed.graph, &seed.params, key.plan.coefficients) {
            Ok(built) => built,
            Err(why) => {
                eprintln!("quip-solver-cuda: refusing job: {why}");
                send_reject(out, seed, WireSampleError::Capacity);
                return jobs.blocking_recv();
            }
        };
    let mut feed = Feed {
        jobs,
        key: &key,
        out,
        cancel,
    };

    let mut sess = match key.build_session(device, &seed.graph, width, beta.len()) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("cuda streaming session build failed: {e}");
            send_reject(out, seed, e.into());
            return feed.jobs.blocking_recv();
        }
    };
    let (cold, halt) = drain_cold_start(&mut feed, seed, width);
    let active_nonces = cold.len();
    eprintln!(
        "quip-solver-cuda: self-feeding session launching with {active_nonces}/{width} nonces active"
    );
    let mut slots: Vec<SlotState> = (0..width).map(|_| SlotState::default()).collect();
    for (nonce_id, job) in cold.into_iter().enumerate() {
        let upload = key
            .ladder(&job)
            .and_then(|ladder| sess.upload_slot(nonce_id, 0, &job.graph, &ladder));
        if let Err(e) = upload {
            send_reject(out, job, e.into());
            continue;
        }
        slots[nonce_id].assign_active(0, job);
    }

    if let Err(e) = sess.launch(active_nonces, sweeps_per_beta, session_seed(job_seed)) {
        // The cold-start jobs are held in `slots`, not handed off: with no
        // kernel running none of them can ever complete, so reject them here
        // rather than drop them and leave the coordinator waiting on results
        // that will never come. A cold-start mismatch is a real job too, and
        // `next_seed` carries it to the next session instead of dropping it
        // with the failed launch.
        reject_held(&mut slots[..active_nonces], out, &e.into());
        return next_seed(&mut feed, halt);
    }

    // SessionKey requires identical sweep settings for every admitted job, so
    // this is also the largest sweep count in flight. Use the built schedule
    // rather than num_sweeps, which may round down or up in build_beta_schedule.
    let stall_floor = ctx.stall.floor(beta.len().saturating_mul(sweeps_per_beta));
    let halt = pump_session(
        &mut sess,
        &mut slots[..active_nonces],
        &mut feed,
        halt,
        ctx,
        stall_floor,
    );
    drop(sess); // signals exit + synchronizes stream_compute (Drop impl)

    // Yield here, after teardown and before claiming the next seed. After
    // teardown, because only then are the SMs actually free — the kernel is
    // persistent, so a pause taken while it was resident would idle us without
    // releasing anything. Before the seed, because `next_seed` blocks to claim
    // a job, and a contended GPU can hold this loop for an unbounded time:
    // sleeping with a job already in hand would leave the coordinator waiting
    // on a result we have not started.
    yield_after_session(feed.jobs, &halt, cancel, watermark, ctx.budget, || {
        ctx.gov.should_throttle()
    });
    next_seed(&mut feed, halt)
}

fn yield_after_session(
    jobs: &Receiver<StreamJob>,
    halt: &Halt,
    cancel: &CancelToken,
    watermark: Option<u64>,
    budget: &mut DriverBudget,
    mut should_throttle: impl FnMut() -> bool,
) {
    while should_throttle() {
        // All held jobs have been reported before teardown. A carried mismatch
        // still needs another session, even if the input channel is drained.
        let finished = matches!(halt, Halt::Closed)
            || (!matches!(halt, Halt::Mismatch(_)) && jobs.is_closed() && jobs.is_empty());
        if finished || cancel.is_cancelled(watermark) {
            break;
        }
        let yielded = budget.mark();
        std::thread::sleep(YIELD_SLICE);
        budget.charge(Bucket::Throttle, yielded);
    }
}

/// Drive the self-feeding streaming loop for the lifetime of `jobs`: keep up
/// to [`stream_width`] models in flight across one (or, on a topology/param
/// change, successive) persistent kernel launches, emitting results in
/// completion order.
///
/// Returns once `jobs` is closed and every job it delivered has produced a
/// [`StreamResult`] — success, or a `SampleError` if the device failed.
///
/// # Yielding
///
/// While `gov` reports foreign GPU contention, this ends the current session
/// and waits between sessions rather than pausing inside one. The kernel is
/// persistent and holds its SMs until torn down, so pausing mid-session would
/// yield nothing — see the comment in `pump_session`.
///
/// # Examples
///
/// ```no_run
/// use quip_solver_core::{CancelToken, StreamJob, StreamResult};
/// use quip_solver_cuda::cuda_device::CudaDevice;
/// use quip_solver_cuda::nvml_gov::UtilGovernor;
/// use quip_solver_cuda::streaming::{run_stream, StallConfig};
/// use quip_solver_cuda::KernelKind;
/// use tokio::sync::mpsc::channel;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let device = CudaDevice::open(0)?;
/// let gov = UtilGovernor::start(&device.pci_bus_id, 90, false);
/// let (job_tx, job_rx) = channel::<StreamJob>(16);
/// let (res_tx, _res_rx) = channel::<StreamResult>(16);
///
/// // A real caller feeds `job_tx` from another task; closing it is what
/// // eventually lets `run_stream` return.
/// drop(job_tx);
/// run_stream(&device, KernelKind::Sa, job_rx, res_tx, CancelToken::default(), &gov, StallConfig::default());
/// # Ok(())
/// # }
/// ```
// OWN-4: `out` is taken by value deliberately. Dropping the `Sender` when this function
// returns is what closes the results channel and signals stream termination to the coordinator;
// taking `&Sender` would move that drop point to the caller and weaken the contract. The
// signature also mirrors the `Sampler::sample_stream` trait method it implements.
#[allow(clippy::needless_pass_by_value)]
pub fn run_stream(
    device: &CudaDevice,
    kernel: KernelKind,
    mut jobs: Receiver<StreamJob>,
    out: Sender<StreamResult>,
    cancel: CancelToken,
    gov: &UtilGovernor,
    stall: StallConfig,
) {
    // One budget for the whole process, not per session: uptime is the
    // variable QUI-870 and QUI-922 are asking about, and a per-session budget
    // would reset every time a topology change ended a session.
    let mut budget = DriverBudget::from_env();
    let mut ctx = DriverContext {
        budget: &mut budget,
        gov,
        stall,
    };
    let mut pending = jobs.blocking_recv();
    while let Some(seed) = pending.take() {
        // `run_session` does the yielding itself, between teardown and the
        // claim of the next seed.
        //
        // No anti-flap guard: the governor resamples only every 2s, and a
        // neighbour oscillating across the ceiling costs one session rebuild
        // per swing (buffer allocation plus a launch, with the kernel PTX
        // already cached). If that ever shows up as a real cost, measure it
        // before adding hysteresis.
        pending = run_session(device, kernel, seed, &mut jobs, &out, &cancel, &mut ctx);
    }
}

#[cfg(test)]
mod tests {
    // Fixtures here are literal constants whose values are visible at the call
    // site, so the host->device width checks the driver enforces on real jobs
    // add nothing: a `256 as u32` in an assertion cannot be out of range.
    #![allow(clippy::cast_possible_truncation)]

    use super::*;
    use tokio::sync::mpsc::channel;

    fn routing_limits() -> capacity::DeviceLimits {
        capacity::DeviceLimits {
            shared_bytes_per_block: 49_152,
            shared_bytes_per_block_optin: 101_376,
            free_bytes: 15 << 30,
            sm_count: 48,
            threads_per_sm: 1536,
        }
    }

    #[test]
    fn gibbs_accepts_forced_dense_storage() {
        let graph = IsingGraph::new(vec![0.1; 2], vec![-0.5], vec![(0, 1)]);
        let result = session_shape_and_storage(
            &routing_limits(),
            KernelKind::Gibbs,
            &graph,
            Some(capacity::Storage::Dense),
            128,
            64,
            capacity::Precision::Float32,
        );
        assert_eq!(result.unwrap().1, capacity::Storage::Dense);
    }

    #[test]
    fn pair_scan_skips_large_sparse_models() {
        let n = 200_000;
        let mut edges = Vec::with_capacity(n * 10);
        for u in 0..n {
            for offset in 1..=10 {
                edges.push((u, (u + offset) % n));
            }
        }
        let graph = IsingGraph::new(vec![0.0; n], vec![1.0; edges.len()], edges);
        for kernel in [KernelKind::Sa, KernelKind::Gibbs, KernelKind::Msa] {
            PAIR_SCAN_COUNT.set(0);
            let (shape, storage) = session_shape_and_storage(
                &routing_limits(),
                kernel,
                &graph,
                None,
                128,
                64,
                capacity::Precision::Binary,
            )
            .unwrap();
            assert_eq!(shape, capacity::Connectivity::Degree(20).shape(n));
            assert_eq!(storage, capacity::Storage::Sparse);
            assert_eq!(PAIR_SCAN_COUNT.get(), 0, "kernel={kernel:?}");
        }
    }

    #[test]
    fn pair_scan_falls_back_to_sparse_for_msa_dense_duplicates() {
        let n = 64;
        let mut edges = Vec::new();
        for u in 0..n {
            for v in (u + 1)..n {
                edges.push((u, v));
            }
        }
        // Automatic dense MSA falls back to sparse on repeated pairs; forced dense keeps Dense.
        edges.push((1, 0));
        let graph = IsingGraph::new(vec![0.0; n], vec![1.0; edges.len()], edges);
        for (forced, expected, scans) in [
            (None, capacity::Storage::Sparse, 1),
            (Some(capacity::Storage::Dense), capacity::Storage::Dense, 0),
        ] {
            PAIR_SCAN_COUNT.set(0);
            let (_, storage) = session_shape_and_storage(
                &routing_limits(),
                KernelKind::Msa,
                &graph,
                forced,
                128,
                64,
                capacity::Precision::Binary,
            )
            .unwrap();
            assert_eq!(storage, expected);
            assert_eq!(PAIR_SCAN_COUNT.get(), scans);
        }
    }

    #[test]
    fn pair_scan_only_refines_automatic_dense_candidates() {
        for (kernel, n, reads) in [
            (KernelKind::Sa, 20usize, 256usize),
            (KernelKind::Gibbs, 20, 256),
            (KernelKind::Msa, 32, 128),
        ] {
            for edges in [vec![(0, 1)], vec![(0, 1), (0, 1)], vec![(0, 1), (1, 0)]] {
                let repeated = edges.len() == 2;
                let mut complete: Vec<_> = (0..n)
                    .flat_map(|u| (u + 1..n).map(move |v| (u, v)))
                    .collect();
                complete.extend(edges.into_iter().skip(1));
                let graph = IsingGraph::new(vec![0.0; n], vec![1.0; complete.len()], complete);
                for forced in [
                    None,
                    Some(capacity::Storage::Sparse),
                    Some(capacity::Storage::Dense),
                ] {
                    PAIR_SCAN_COUNT.set(0);
                    let (shape, storage) = session_shape_and_storage(
                        &routing_limits(),
                        kernel,
                        &graph,
                        forced,
                        reads,
                        64,
                        capacity::Precision::Binary,
                    )
                    .unwrap();
                    assert_eq!(
                        capacity::route_storage(
                            kernel,
                            shape,
                            capacity::Precision::Binary,
                            reads,
                            64,
                            &routing_limits(),
                        ),
                        capacity::Storage::Dense,
                    );
                    let expected = forced.unwrap_or(if repeated {
                        capacity::Storage::Sparse
                    } else {
                        capacity::Storage::Dense
                    });
                    assert_eq!(storage, expected);
                    assert_eq!(PAIR_SCAN_COUNT.get(), usize::from(forced.is_none()));
                }
            }
        }
    }

    #[test]
    fn float_plan_refuses_overflowing_local_fields() {
        let graph = crate::IsingGraph::new(vec![2.0e38, 0.0], vec![2.0e38], vec![(0, 1)]);
        assert!(super::float_plan(&graph).is_err());
    }

    #[test]
    fn float_plan_admits_large_bond_but_refuses_overfull_chain() {
        let bond = IsingGraph::new(vec![0.0; 2], vec![1e38], vec![(0, 1)]);
        assert_eq!(float_plan(&bond).unwrap().path, CoefficientPath::Float32);
        // Two such bonds at an interior node exceed the existing field bound.
        let chain = IsingGraph::new(vec![0.0; 3], vec![1e38; 2], vec![(0, 1), (1, 2)]);
        assert!(float_plan(&chain).is_err());
    }

    #[test]
    fn real_fields_include_f32_accumulation_rounding() {
        let half_max = f32::MAX / 2.0;
        let h = f32::from_bits(half_max.to_bits() - 2);
        let coupling = (half_max - h) * 0.3;
        let graph = IsingGraph::new(
            vec![f64::from(h), 0.0, 0.0, 0.0],
            vec![f64::from(coupling); 3],
            vec![(0, 1), (0, 2), (0, 3)],
        );
        // The f64 bound fits, but three rounded additions exceed half_max.
        assert!(float_plan(&graph).is_ok());
        let field = ((h + coupling) + coupling) + coupling;
        assert!((2.0 * field).is_infinite());
        let bond = IsingGraph::new(vec![0.0; 2], vec![5e37], vec![(0, 1)]);
        // SA local and global states read the CSR rows; dense reads full rows.
        for kernel in [KernelKind::Sa, KernelKind::Gibbs] {
            for topology in [SelfFeedingTopology::build, dense_topology] {
                assert!(
                    check_real_session_fields(
                        kernel,
                        CoefficientPath::Float32,
                        &topology(&graph),
                        &graph
                    )
                    .is_err(),
                    "{kernel:?}"
                );
                assert!(check_real_session_fields(
                    kernel,
                    CoefficientPath::Float32,
                    &topology(&bond),
                    &bond
                )
                .is_ok());
            }
        }
    }

    /// The re-review's star: hub bias and three equal couplings whose rounded
    /// absolute field sits just below half-max.
    fn sa_cached_delta_star() -> (f32, f32, IsingGraph) {
        let h = f32::from_bits(0x7eff_fffd);
        let j = f32::from_bits(0x7219_999a);
        let graph = IsingGraph::new(
            vec![f64::from(h), 0.0, 0.0, 0.0],
            vec![f64::from(j); 3],
            vec![(0, 1), (0, 2), (0, 3)],
        );
        (h, j, graph)
    }

    #[test]
    fn sa_real_fields_leave_headroom_for_cached_delta_updates() {
        let (h, j, graph) = sa_cached_delta_star();
        // Half-max admission: the rounded absolute field fits.
        let bound = (0..3).fold(h, |sum, _| sum + j);
        assert!(bound <= f32::MAX / 2.0);
        // kernels/sa.cu with every spin at -1: the hub's field adds h, then
        // s * J per leaf; its cached delta doubles that field. At beta 1e-36
        // each leaf flip is accepted and updates the hub with fmaf(4, J, delta).
        let field = (0..3).fold(h, |sum, _| sum - j);
        let mut delta = 2.0 * field;
        assert!(delta.is_finite());
        for _ in 0..3 {
            delta = 4.0_f32.mul_add(j, delta);
        }
        assert!(delta.is_infinite(), "{delta}");
        // SA admits a field only up to a quarter of f32::MAX on every route
        // (local and global read the CSR rows, dense reads full rows).
        for topology in [SelfFeedingTopology::build, dense_topology] {
            assert!(check_real_session_fields(
                KernelKind::Sa,
                CoefficientPath::Float32,
                &topology(&graph),
                &graph
            )
            .is_err());
        }
        // Gibbs recomputes its field at every update and keeps half-max.
        assert!(check_real_session_fields(
            KernelKind::Gibbs,
            CoefficientPath::Float32,
            &SelfFeedingTopology::build(&graph),
            &graph
        )
        .is_ok());
    }

    /// The dense session layout: no CSR, both matrix positions per coupler.
    fn dense_topology(graph: &IsingGraph) -> SelfFeedingTopology {
        let n = graph.num_nodes();
        SelfFeedingTopology {
            n,
            nnz: n * n,
            row_ptr: vec![],
            col_ind: vec![],
            edge_pos: graph
                .edges
                .iter()
                .map(|&(u, v)| {
                    (
                        u32::try_from(u * n + v).unwrap(),
                        u32::try_from(v * n + u).unwrap(),
                    )
                })
                .collect(),
            colors: crate::topology::ColorBlocks::serial(n),
        }
    }

    #[test]
    #[ignore = "requires a CUDA GPU"]
    fn sa_float32_large_coupling_deltas_stay_finite() {
        let mut device = CudaDevice::open_with_nodes(0, KernelKind::Sa, 5000).unwrap();
        // End bonds just below SA's admission limit, a quarter of f32::MAX, with
        // the dense gamma margin; a weak power-of-two link keeps the oracle exact.
        let edge = 8e37;
        let bond = IsingGraph::new(vec![0.0; 2], vec![edge], vec![(0, 1)]);
        let chain = IsingGraph::new(
            vec![0.0; 4],
            vec![edge, 2.0_f64.powi(105), edge],
            vec![(0, 1), (1, 2), (2, 3)],
        );
        for graph in [bond, chain] {
            let stored = IsingGraph::new(
                graph.h.clone(),
                graph.j.iter().map(|&j| f64::from(j as f32)).collect(),
                graph.edges.to_vec(),
            );
            let n = graph.num_nodes();
            for (global, storage) in [
                (false, capacity::Storage::Sparse),
                (true, capacity::Storage::Sparse),
                (true, capacity::Storage::Dense),
            ] {
                device.sa_force_global = global;
                for sweeps in [1, 2, 4] {
                    let arithmetic = SessionArithmetic {
                        coefficients: real_plan(&device, &graph).unwrap(),
                        msa_lane: None,
                    };
                    let topology = session_topology(
                        &device,
                        KernelKind::Sa,
                        &graph,
                        Some(storage),
                        256,
                        1,
                        arithmetic,
                    )
                    .unwrap();
                    let mut session = SelfFeedingSession::build(
                        &device,
                        KernelKind::Sa,
                        topology,
                        1,
                        256,
                        1,
                        arithmetic,
                    )
                    .unwrap();
                    // At beta zero every finite delta must accept a flip.
                    session.upload_slot(0, 0, &graph, &[0.0]).unwrap();
                    session.set_exit_now(0).unwrap();
                    session.launch(1, sweeps, kernel_seed(42)).unwrap();
                    session.wait_exit().unwrap();
                    let reads = session.download_slot(0, 0).unwrap();
                    let AlgoState::SaReal { d_delta_energy, .. } = &session.algo_state else {
                        panic!("expected Float32 SA state");
                    };
                    let deltas = session.stream_transfer.clone_dtoh(d_delta_energy).unwrap();
                    assert_eq!(reads.len(), 256);
                    for (read, spins) in reads.iter().enumerate() {
                        let mut delta_sum = 0.0;
                        for node in 0..n {
                            let index = if global {
                                node * 256 + read
                            } else {
                                read * n + node
                            };
                            let delta = f64::from(deltas[index]);
                            assert!(delta.is_finite(), "n={n} global={global} sweeps={sweeps} read={read} node={node}: {delta}");
                            let mut field = 0.0;
                            for (&j, &(u, v)) in stored.j.iter().zip(stored.edges.iter()) {
                                if u == node {
                                    field += j * f64::from(spins[v]);
                                }
                                if v == node {
                                    field += j * f64::from(spins[u]);
                                }
                            }
                            assert_eq!(
                                delta.to_bits(),
                                (-2.0 * f64::from(spins[node]) * field).to_bits()
                            );
                            delta_sum += delta;
                        }
                        // The public real API scores on the host. Independently
                        // recover device energy from its deltas: E = -sum(delta)/4
                        // for zero fields, with each undirected edge counted twice.
                        let device_energy = -delta_sum / 4.0;
                        let host_energy = real_energy(spins, &stored);
                        assert!(device_energy.is_finite());
                        assert!(host_energy.is_finite());
                        assert_eq!(device_energy.to_bits(), host_energy.to_bits());
                        let original_energy = real_energy(spins, &graph);
                        assert!(original_energy.is_finite());
                        let rounding_bound = f64::from(f32::EPSILON) * graph.j.iter().sum::<f64>();
                        assert!((original_energy - device_energy).abs() <= rounding_bound);
                    }
                }
            }
        }
    }

    #[test]
    #[ignore = "requires a CUDA GPU"]
    fn sa_float32_refuses_rounded_field_overflow_on_every_route() {
        let mut device = CudaDevice::open_with_nodes(0, KernelKind::Sa, 5000).unwrap();
        // A field whose f32 rounding doubles past half-max, and the cached-delta
        // star past SA's quarter-max limit, are refused on every SA route before
        // allocation (see sa_real_fields_leave_headroom_for_cached_delta_updates).
        let half_max = f32::MAX / 2.0;
        let h = f32::from_bits(half_max.to_bits() - 2);
        let coupling = f64::from((half_max - h) * 0.3);
        let star = IsingGraph::new(
            vec![f64::from(h), 0.0, 0.0, 0.0],
            vec![coupling; 3],
            vec![(0, 1), (0, 2), (0, 3)],
        );
        let (_, _, cached) = sa_cached_delta_star();
        for graph in [&star, &cached] {
            for (global, storage) in [
                (false, capacity::Storage::Sparse),
                (true, capacity::Storage::Sparse),
                (true, capacity::Storage::Dense),
            ] {
                device.sa_force_global = global;
                let arithmetic = SessionArithmetic {
                    coefficients: real_plan(&device, graph).unwrap(),
                    msa_lane: None,
                };
                let refused = session_topology(
                    &device,
                    KernelKind::Sa,
                    graph,
                    Some(storage),
                    256,
                    1,
                    arithmetic,
                );
                assert!(
                    matches!(refused, Err(SampleError::Unsupported(_))),
                    "global={global} {storage:?}"
                );
            }
        }
    }

    #[test]
    fn real_beta_schedule_refuses_f32_overflow() {
        let graph = IsingGraph::new(vec![1.2e-38; 64], vec![], vec![]);
        let plan = float_plan(&graph).unwrap();
        for (schedule, beta_range) in [
            (BetaSchedule::Geometric, None),
            (BetaSchedule::Linear, None),
            (BetaSchedule::Linear, Some((1.0, 3.6e38))),
            (BetaSchedule::Linear, Some((3.6e38, 1.0))),
            (BetaSchedule::Linear, Some((f64::NAN, 1.0))),
        ] {
            let params = SampleParams {
                schedule,
                beta_range,
                ..SampleParams::default()
            };
            let error = build_planned_beta_schedule(&graph, &params, plan).unwrap_err();
            let SampleError::Unsupported(message) = &error else {
                panic!("expected unsupported beta range, got {error:?}");
            };
            assert!(message.contains("beta"), "{message}");
            assert!(message.contains("f32"), "{message}");
            assert_eq!(WireSampleError::from(error), WireSampleError::Capacity);
        }
    }

    #[test]
    fn real_beta_schedule_accepts_finite_override() {
        let graph = IsingGraph::new(vec![1.2e-38; 64], vec![], vec![]);
        let plan = float_plan(&graph).unwrap();
        let params = SampleParams {
            num_sweeps: 8,
            sweeps_per_beta: 2,
            beta_range: Some((1.0e37, 3.0e38)),
            ..SampleParams::default()
        };
        let (beta, sweeps_per_beta) = build_planned_beta_schedule(&graph, &params, plan).unwrap();
        assert_eq!(beta.len(), 4);
        assert_eq!(sweeps_per_beta, 2);
        assert!(beta.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn governor_wait_ends_when_the_session_watermark_is_cancelled() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let (job_tx, job_rx) = channel(1);
        let throttle = Arc::new(AtomicBool::new(true));
        let cancel = CancelToken::default();
        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let worker = {
            let throttle = Arc::clone(&throttle);
            let cancel = cancel.clone();
            std::thread::spawn(move || {
                yield_after_session(
                    &job_rx,
                    &Halt::Idle,
                    &cancel,
                    Some(7),
                    &mut DriverBudget::disabled(),
                    || {
                        entered_tx.send(()).expect("yield observer stays open");
                        throttle.load(Ordering::Acquire)
                    },
                );
                done_tx.send(()).unwrap();
            })
        };
        entered_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        cancel.cancel_through(6);
        assert!(done_rx.recv_timeout(YIELD_SLICE * 2).is_err());
        cancel.cancel_through(7);
        let returned = done_rx.recv_timeout(Duration::from_secs(1));
        throttle.store(false, Ordering::Release);
        worker.join().unwrap();
        assert!(
            returned.is_ok(),
            "cancellation must end a held throttle wait"
        );
        drop(job_tx);
    }

    #[test]
    fn governor_wait_skips_a_closed_and_drained_finite_batch() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let (job_tx, job_rx) = channel(1);
        drop(job_tx);
        let throttle = Arc::new(AtomicBool::new(true));
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let worker = {
            let throttle = Arc::clone(&throttle);
            std::thread::spawn(move || {
                // The governor can end intake before refill observes closure,
                // so the channel state must work even with Halt::Idle.
                yield_after_session(
                    &job_rx,
                    &Halt::Idle,
                    &CancelToken::default(),
                    Some(1),
                    &mut DriverBudget::disabled(),
                    || throttle.load(Ordering::Acquire),
                );
                done_tx.send(()).unwrap();
            })
        };
        let returned = done_rx.recv_timeout(Duration::from_secs(1));
        throttle.store(false, Ordering::Release);
        worker.join().unwrap();
        assert!(
            returned.is_ok(),
            "a completed finite batch has no reason to yield"
        );
    }

    /// 4-node ring, unit couplings — small enough to reason about by hand.
    fn graph() -> IsingGraph {
        IsingGraph::new(
            vec![1.0, -1.0, 0.0, 1.0],
            vec![1.0, -1.0, 1.0, -1.0],
            vec![(0, 1), (1, 2), (2, 3), (3, 0)],
        )
    }

    fn job(id: u8) -> StreamJob {
        StreamJob {
            job_id: vec![id],
            graph: graph(),
            params: SampleParams::default(),
            watermark: None,
        }
    }

    fn job_at(id: u8, watermark: u64) -> StreamJob {
        let mut j = job(id);
        j.watermark = Some(watermark);
        j
    }

    #[test]
    fn abort_is_due_only_when_every_active_model_is_abandoned() {
        let cancel = CancelToken::default();
        let mut slots = vec![SlotState::default(), SlotState::default()];
        assert!(
            !abort_due(&slots, &cancel),
            "nothing active, nothing to abort"
        );

        slots[0].assign_active(0, job_at(1, 3));
        slots[1].assign_active(0, job_at(2, 7));
        assert!(!abort_due(&slots, &cancel), "no generation abandoned yet");

        cancel.cancel_through(3);
        assert!(
            !abort_due(&slots, &cancel),
            "a live model keeps the session"
        );

        cancel.cancel_through(7);
        assert!(abort_due(&slots, &cancel));
    }

    #[test]
    fn abort_ignores_a_live_next_job() {
        let cancel = CancelToken::default();
        let mut slots = vec![SlotState::default()];
        slots[0].assign_active(0, job_at(1, 3));
        slots[0].assign_next(1, job_at(2, 7));
        cancel.cancel_through(3);
        assert!(
            abort_due(&slots, &cancel),
            "a NEXT job from the new round must not block the abort"
        );
    }

    #[test]
    fn cancel_held_refunds_stale_jobs_and_bounces_live_ones() {
        let (res_tx, mut res_rx) = channel::<StreamResult>(8);
        let cancel = CancelToken::default();
        let mut slots = vec![SlotState::default()];
        slots[0].assign_active(0, job_at(1, 3));
        slots[0].assign_next(1, job_at(2, 7));
        cancel.cancel_through(3);

        assert_eq!(cancel_held(&mut slots, &res_tx, &cancel), 2);
        assert!(slots[0].is_vacant());

        let stale = res_rx.try_recv().expect("the stale job was answered");
        assert_eq!(stale.job_id, vec![1]);
        let StreamOutcome::Cancelled = stale.outcome else {
            panic!("a stale job is refunded as Cancelled");
        };

        let live = res_rx.try_recv().expect("the live job was answered");
        assert_eq!(live.job_id, vec![2]);
        let StreamOutcome::Completed(Err(reason)) = live.outcome else {
            panic!("a live job is rejected so the coordinator re-stages it");
        };
        assert_eq!(reason, WireSampleError::DeviceBusy);
    }

    /// Behavior test: the `energy_score` span added around `score_spins` is
    /// an implementation detail (folded by `tracing-flame` in the `bench`
    /// path), so this only checks it does not alter the observable result.
    #[test]
    fn score_spins_span_does_not_change_result() {
        let graph = IsingGraph::new(vec![1.0, -1.0], vec![1.0], vec![(0, 1)]);
        let r = score_spins(&[1i8, -1], &graph);
        assert_eq!(r.spins, vec![1i8, -1]);
        assert_eq!(
            r.energy_milli,
            energy_milli(&[1i8, -1], &graph.h, &graph.j, &graph.edges)
        );
    }

    #[test]
    fn unpack_spins_reads_bits_lsb_first() {
        // 0b0000_0101: bits 0 and 2 set -> those spins are -1, rest +1.
        let spins = unpack_spins(&[0b0000_0101], 8);
        assert_eq!(spins, vec![-1, 1, -1, 1, 1, 1, 1, 1]);
    }

    #[test]
    fn unpack_spins_reads_the_sign_bit_as_a_bit() {
        // 0x80 is -128 as i8; the cast back to u8 must not lose bit 7.
        let spins = unpack_spins(&[-128i8], 8);
        assert_eq!(spins, vec![1, 1, 1, 1, 1, 1, 1, -1]);
    }

    #[test]
    fn unpack_spins_spans_bytes_and_stops_at_n() {
        // n=9 reaches into the second byte for exactly one bit.
        let spins = unpack_spins(&[0b0000_0000, 0b0000_0001], 9);
        assert_eq!(spins, vec![1, 1, 1, 1, 1, 1, 1, 1, -1]);
    }

    fn admitted_at(admitted: Instant) -> ActiveSlot {
        ActiveSlot {
            slot: 0,
            job: job(1),
            admitted,
            kernel_started: None,
        }
    }

    #[test]
    fn the_device_clock_starts_at_the_first_active_poll() {
        let t0 = Instant::now();
        let at = |ms| t0 + Duration::from_millis(ms);
        let mut s = admitted_at(at(0));
        s.observe(SLOT_READY, at(10), at(5));
        assert_eq!(s.kernel_started, None);
        s.observe(SLOT_ACTIVE, at(20), at(10));
        s.observe(SLOT_ACTIVE, at(30), at(20));
        assert_eq!(s.kernel_started, Some(at(20)));
        assert_eq!(
            s.device_and_queue(at(50)),
            (Duration::from_millis(30), Duration::from_millis(20))
        );
    }

    #[test]
    fn a_slot_never_seen_active_starts_at_the_previous_poll() {
        let t0 = Instant::now();
        let at = |ms| t0 + Duration::from_millis(ms);
        let mut s = admitted_at(at(0));
        s.observe(SLOT_COMPLETE, at(40), at(25));
        assert_eq!(
            s.device_and_queue(at(40)),
            (Duration::from_millis(15), Duration::from_millis(25))
        );
    }

    #[test]
    fn the_previous_poll_never_precedes_admission() {
        let t0 = Instant::now();
        let at = |ms| t0 + Duration::from_millis(ms);
        let mut s = admitted_at(at(30));
        s.observe(SLOT_COMPLETE, at(40), at(25));
        assert_eq!(
            s.device_and_queue(at(40)),
            (Duration::from_millis(10), Duration::ZERO)
        );
    }

    #[test]
    fn slot_state_starts_idle() {
        let slot = SlotState::default();
        assert!(slot.is_idle());
        assert!(slot.is_vacant());
        assert_eq!(slot.free_slot(), Some(0));
        assert_eq!(slot.open_slot(), Some(0), "an idle nonce wants a job");
    }

    #[test]
    fn slot_state_rotates_without_active_and_next_colliding() {
        let mut slot = SlotState::default();

        slot.assign_active(0, job(1));
        assert!(!slot.is_idle());
        assert!(!slot.is_vacant());
        assert_eq!(
            slot.open_slot(),
            Some(1),
            "an occupied nonce with no NEXT wants one"
        );
        assert_eq!(slot.free_slot(), Some(1));

        slot.assign_next(1, job(2));
        assert_eq!(slot.open_slot(), None, "ACTIVE and NEXT leave no room");
        // ACTIVE and NEXT hold two of three slots, so the free one is the third.
        assert_eq!(slot.free_slot(), Some(2));
        let active = slot.active.as_ref().expect("active");
        let (next_slot, _) = slot.next.as_ref().expect("next");
        assert_ne!(active.slot, *next_slot, "ACTIVE and NEXT must not collide");

        // Completing ACTIVE hands back job 1 and promotes job 2 in place.
        let idle = [0; CTRL_STRIDE];
        let now = Instant::now();
        let done = slot
            .rotate_on_completion(&idle, now)
            .expect("a job was active");
        assert_eq!(done.slot, 0);
        assert_eq!(done.job.job_id, vec![1]);
        assert!(!slot.is_idle());
        assert_eq!(slot.active.as_ref().map(|a| a.slot), Some(1));
        assert!(slot.next.is_none());
        assert_eq!(slot.free_slot(), Some(0));

        // Completing again with no NEXT queued leaves the nonce idle.
        let done = slot
            .rotate_on_completion(&idle, now)
            .expect("job 2 was promoted");
        assert_eq!(done.job.job_id, vec![2]);
        assert!(slot.is_idle());
        assert!(slot.rotate_on_completion(&idle, now).is_none());
    }

    #[test]
    fn slot_state_free_slot_avoids_both_held_slots() {
        // ACTIVE and NEXT hold at most two slots, so with three per nonce the
        // remaining one is always offered — whichever two are in use.
        for (active, next, free) in [(0u8, 1u8, 2u8), (2, 0, 1), (1, 2, 0)] {
            let mut slot = SlotState::default();
            slot.assign_active(active, job(1));
            slot.assign_next(next, job(2));
            assert_eq!(slot.free_slot(), Some(free));
        }
    }

    #[test]
    fn slot_state_drain_jobs_yields_active_then_next() {
        let mut slot = SlotState::default();
        slot.assign_active(0, job(1));
        slot.assign_next(1, job(2));

        let drained = slot.drain_jobs();
        assert_eq!(
            drained.iter().map(|j| j.job_id.clone()).collect::<Vec<_>>(),
            vec![vec![1], vec![2]]
        );
        assert!(slot.is_idle());
        assert!(slot.next.is_none());
        assert!(slot.drain_jobs().is_empty());
    }

    #[test]
    fn session_key_matches_an_identical_job() {
        let seed = job(1);
        let key = SessionKey::seed(&seed, 8, KernelKind::Sa, None).unwrap();
        assert!(key.matches(&seed, key.plan_for(&seed).unwrap()));
    }

    #[test]
    fn session_key_rejects_a_different_node_count() {
        let key = SessionKey::seed(&job(1), 8, KernelKind::Sa, None).unwrap();
        let mut other = job(2);
        other.graph.h.push(0.5);
        assert!(!key.matches(&other, key.plan_for(&other).unwrap()));
    }

    #[test]
    fn session_key_rejects_different_edges() {
        let key = SessionKey::seed(&job(1), 8, KernelKind::Sa, None).unwrap();
        let mut other = job(2);
        other.graph.edges = vec![(0, 1), (1, 2), (2, 3), (0, 2)].into();
        assert!(!key.matches(&other, key.plan_for(&other).unwrap()));
    }

    #[test]
    fn session_key_rejects_a_different_sweep_count() {
        let key = SessionKey::seed(&job(1), 8, KernelKind::Sa, None).unwrap();
        let mut other = job(2);
        other.params.num_sweeps += 1;
        assert!(!key.matches(&other, key.plan_for(&other).unwrap()));
    }

    #[test]
    fn session_key_rejects_a_different_sweeps_per_beta() {
        let key = SessionKey::seed(&job(1), 8, KernelKind::Sa, None).unwrap();
        let mut other = job(2);
        other.params.sweeps_per_beta = 4;
        assert!(!key.matches(&other, key.plan_for(&other).unwrap()));
    }

    /// Every slot carries its own ladder, so jobs whose beta range or
    /// schedule kind differ share a session and run different ladders.
    #[test]
    fn session_key_admits_another_beta_range_and_schedule_kind() {
        let seed = job(1);
        let key = SessionKey::seed(&seed, 8, KernelKind::Sa, None).unwrap();
        let mut ranged = job(2);
        ranged.params.beta_range = Some((0.1, 10.0));
        let mut linear = job(3);
        linear.params.schedule = BetaSchedule::Linear;
        let own = key.ladder(&seed).unwrap();
        for other in [ranged, linear] {
            assert!(key.matches(&other, key.plan_for(&other).unwrap()));
            let ladder = key.ladder(&other).unwrap();
            assert_eq!(ladder.len(), own.len());
            assert_ne!(ladder, own);
        }
    }

    #[test]
    fn a_linear_schedule_is_evenly_spaced() {
        let (sched, _) =
            build_beta_schedule(&graph(), 5, 1, Some((1.0, 5.0)), BetaSchedule::Linear, 1.0);
        assert_eq!(sched, vec![1.0, 2.0, 3.0, 4.0, 5.0]);
    }

    /// `--solve` reports this ladder, so it must be the uploaded one.
    #[test]
    fn the_reported_ladder_is_the_uploaded_ladder() {
        for schedule in [BetaSchedule::Linear, BetaSchedule::Geometric] {
            let params = SampleParams {
                num_sweeps: 24,
                sweeps_per_beta: 4,
                beta_range: Some((0.25, 3.0)),
                schedule,
                ..SampleParams::default()
            };
            let ladder = beta_ladder(&graph(), &params);
            let (uploaded, _) =
                build_beta_schedule(&graph(), 24, 4, Some((0.25, 3.0)), schedule, 1.0);
            assert_eq!(ladder.kind, schedule);
            let reported: Vec<f32> = ladder.betas.iter().map(|&b| b as f32).collect();
            assert_eq!(reported, uploaded);
            assert_eq!(ladder.betas.len(), 6);
        }
    }

    /// `--solve` seeds that differ only in their high 32 bits used to give the
    /// same kernel seed, and so the same samples.
    #[test]
    fn the_kernel_seed_depends_on_every_bit_of_the_host_seed() {
        let base = 0x0000_0000_dead_beef_u64;
        assert_eq!(kernel_seed(base), kernel_seed(base), "deterministic");
        for bit in 0..64 {
            assert_ne!(
                kernel_seed(base),
                kernel_seed(base ^ (1 << bit)),
                "flipping bit {bit} must change the kernel seed"
            );
        }
    }

    #[test]
    fn session_key_rejects_more_reads_than_the_session_allocated() {
        let key = SessionKey::seed(&job(1), 8, KernelKind::Sa, None).unwrap();
        let mut other = job(2);
        other.params.num_reads = 8;
        assert!(
            key.matches(&other, key.plan_for(&other).unwrap()),
            "exactly the capacity still fits"
        );
        other.params.num_reads = 9;
        assert!(!key.matches(&other, key.plan_for(&other).unwrap()));
    }

    #[test]
    fn session_key_treats_zero_and_one_sweeps_per_beta_alike() {
        // Both sides apply `.max(1)`, so 0 and 1 are the same session.
        let mut seed = job(1);
        seed.params.sweeps_per_beta = 0;
        let key = SessionKey::seed(&seed, 8, KernelKind::Sa, None).unwrap();
        let mut other = job(2);
        other.params.sweeps_per_beta = 1;
        assert!(key.matches(&other, key.plan_for(&other).unwrap()));
    }

    #[test]
    fn mining_session_plans_coefficients_before_node_admission() {
        for h in [0.25, 0.001] {
            let mut seed = job(1);
            seed.graph.h[0] = h;
            let key = SessionKey::seed(&seed, 8, KernelKind::Msa, None).unwrap();
            assert!(key.matches(&seed, key.plan_for(&seed).unwrap()));
        }
        let mut seed = job(1);
        seed.graph.h[0] = 0.125_000_01;
        assert!(SessionKey::seed(&seed, 8, KernelKind::Msa, None).is_err());
    }

    #[test]
    fn session_key_separates_weighted_msa_lanes() {
        let mut seed = job(1);
        seed.graph.h[0] = 0.25;
        let key = SessionKey::seed(&seed, 8, KernelKind::Msa, Some(MsaLane::I32)).unwrap();
        let integer = key.plan_for(&seed).unwrap();
        assert_eq!(
            integer.arithmetic.coefficients.path,
            CoefficientPath::WeightedInt8
        );
        assert!(key.matches(&seed, integer));
        let float = JobPlan {
            arithmetic: SessionArithmetic {
                msa_lane: Some(MsaLane::F32),
                ..integer.arithmetic
            },
        };
        assert!(!key.matches(&seed, float));
    }

    #[test]
    fn session_key_separates_scales_on_one_topology() {
        let one_x = job(1);
        let mut thousand_x = job(2);
        thousand_x.graph.h.iter_mut().for_each(|v| *v *= 1000.0);
        thousand_x.graph.j.iter_mut().for_each(|v| *v *= 1000.0);
        let key = SessionKey::seed(&one_x, 8, KernelKind::Sa, None).unwrap();
        let plan = key.plan_for(&thousand_x).unwrap();
        assert_eq!(plan.arithmetic.coefficients.scale_milli, 1_000_000);
        assert!(
            !key.matches(&thousand_x, plan),
            "a 1000x job must not reuse the 1x schedule"
        );
    }

    #[test]
    fn jobs_with_different_default_beta_ranges_share_a_session() {
        // Same scale (1000) and topology, different field: the default range differs.
        let seed = job(1);
        let mut other = job(2);
        other.graph.h = vec![3.0, -3.0, 0.0, 3.0];
        let key = SessionKey::seed(&seed, 8, KernelKind::Sa, None).unwrap();
        let plan = key.plan_for(&other).unwrap();
        assert_eq!(plan.arithmetic.coefficients.scale_milli, 1000);
        assert!(key.matches(&other, plan));
        assert_ne!(key.ladder(&other).unwrap(), key.ladder(&seed).unwrap());
    }

    #[test]
    fn try_pull_refuses_without_ending_the_session() {
        let (tx, mut rx) = channel::<StreamJob>(4);
        let key = SessionKey::seed(&job(1), 8, KernelKind::Sa, None).unwrap();
        let mut bad = job(2);
        bad.graph.h[0] = 0.0005; // sub-milli
        tx.try_send(bad).unwrap();
        tx.try_send(job(3)).unwrap();
        assert!(matches!(try_pull(&mut rx, &key), Pull::Refused(j, _) if j.job_id == vec![2]));
        assert!(matches!(try_pull(&mut rx, &key), Pull::Job(j) if j.job_id == vec![3]));
    }

    #[test]
    fn mining_schedule_is_bit_identical_after_scaling() {
        let g = graph();
        let (base, _) = build_beta_schedule(&g, 1024, 4, None, BetaSchedule::Geometric, 1.0);
        let plan = coefficients::plan(KernelKind::Sa, &g).unwrap();
        let (scaled, _) = build_beta_schedule(
            &g,
            1024,
            4,
            None,
            BetaSchedule::Geometric,
            plan.beta_factor(),
        );
        let bits = |v: &[f32]| v.iter().map(|b| b.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&base), bits(&scaled));
    }

    #[test]
    fn explicit_beta_schedule_applies_non_unit_plan_factor() {
        let mut g = graph();
        g.h.iter_mut().for_each(|v| *v *= 0.25);
        g.j.iter_mut().for_each(|v| *v *= 0.25);
        let plan = coefficients::plan(KernelKind::Sa, &g).unwrap();
        assert_eq!(plan.scale_milli, 250);
        let (hot, cold) = (0.13_f64, 9.7_f64);
        let (schedule, sweeps_per) = build_beta_schedule(
            &g,
            68,
            4,
            Some((hot, cold)),
            BetaSchedule::Geometric,
            plan.beta_factor(),
        );
        assert_eq!(sweeps_per, 4);
        assert_eq!(schedule.len(), 17);
        for (i, actual) in (0_u32..17).zip(schedule) {
            let fraction = f64::from(i) / 16.0;
            let f64_beta = (hot.ln() + fraction * (cold.ln() - hot.ln())).exp();
            let expected = (f64_beta * 0.25) as f32;
            assert_eq!(actual.to_bits(), expected.to_bits(), "beta entry {i}");
        }
    }

    #[test]
    fn beta_schedule_length_is_sweeps_over_sweeps_per_beta() {
        let (sched, sweeps_per) = build_beta_schedule(
            &graph(),
            100,
            10,
            Some((0.1, 10.0)),
            BetaSchedule::Geometric,
            1.0,
        );
        assert_eq!(sweeps_per, 10);
        assert_eq!(sched.len(), 10);
    }

    #[test]
    fn beta_schedule_floors_sweeps_per_beta_at_one() {
        // A zero would divide by zero; the floor turns it into one beta per sweep.
        let (sched, sweeps_per) = build_beta_schedule(
            &graph(),
            64,
            0,
            Some((0.1, 10.0)),
            BetaSchedule::Geometric,
            1.0,
        );
        assert_eq!(sweeps_per, 1);
        assert_eq!(sched.len(), 64);
    }

    #[test]
    fn beta_schedule_always_has_at_least_one_beta() {
        // Zero sweeps, or fewer sweeps than sweeps_per_beta, must not yield an
        // empty schedule — the kernel would have nothing to anneal against.
        let (sched, _) = build_beta_schedule(
            &graph(),
            0,
            1,
            Some((0.1, 10.0)),
            BetaSchedule::Geometric,
            1.0,
        );
        assert_eq!(sched.len(), 1);
        let (sched, _) = build_beta_schedule(
            &graph(),
            4,
            64,
            Some((0.1, 10.0)),
            BetaSchedule::Geometric,
            1.0,
        );
        assert_eq!(sched.len(), 1);
    }

    #[test]
    fn beta_schedule_runs_hot_to_cold() {
        let (sched, _) = build_beta_schedule(
            &graph(),
            40,
            10,
            Some((0.1, 10.0)),
            BetaSchedule::Geometric,
            1.0,
        );
        assert_eq!(sched.len(), 4);
        // Beta rises as temperature falls, so the schedule is increasing.
        for pair in sched.windows(2) {
            assert!(pair[1] > pair[0], "beta schedule must cool monotonically");
        }
    }

    #[test]
    fn tile_i32_repeats_the_whole_slice() {
        assert_eq!(tile_i32(&[1, 2, 3], 2), vec![1, 2, 3, 1, 2, 3]);
        assert_eq!(tile_i32(&[1, 2, 3], 1), vec![1, 2, 3]);
        assert!(tile_i32(&[1, 2, 3], 0).is_empty());
        assert!(tile_i32(&[], 4).is_empty());
    }

    #[test]
    fn algo_limits_match_the_kernels_fixed_size_arrays() {
        // SA: one block per nonce. N is bounded by the resolved capacity on
        // the device, not by this table.
        let sa = algo_limits(KernelKind::Sa);
        assert_eq!(sa.sms_per_nonce, 1);
        assert_eq!(sa.max_reads, 256);
        assert_eq!(sa.threads_per_block, 256);

        // msa: one block per nonce, up to 1,024 reads in 16 replica words.
        let msa = algo_limits(KernelKind::Msa);
        assert_eq!(msa.sms_per_nonce, 1);
        assert_eq!(msa.max_reads, 1024);
        assert_eq!(
            msa.threads_per_block,
            crate::capacity::MSA_THREADS_PER_NONCE
        );

        // Gibbs: four blocks per nonce.
        let gibbs = algo_limits(KernelKind::Gibbs);
        assert_eq!(gibbs.sms_per_nonce, 4);
        assert_eq!(gibbs.max_reads, 256);
        assert_eq!(gibbs.threads_per_block, 256);
    }

    #[test]
    fn max_reads_mirrors_algo_limits_for_each_kernel() {
        for kernel in [KernelKind::Sa, KernelKind::Msa, KernelKind::Gibbs] {
            assert_eq!(
                max_reads(kernel),
                algo_limits(kernel).max_reads as u32,
                "{kernel:?}"
            );
        }
    }

    #[test]
    fn score_spins_uses_consensus_energy() {
        let g = graph();
        let spins = vec![1i8, 1, 1, 1];
        let scored = score_spins(&spins, &g);
        assert_eq!(scored.spins, spins);
        assert_eq!(
            scored.energy_milli,
            energy_milli(&spins, &g.h, &g.j, &g.edges)
        );
    }

    #[test]
    fn slot_state_admit_fills_active_before_next() {
        let mut slot = SlotState::default();

        let free = slot.open_slot().expect("an idle nonce has room");
        slot.admit(free, job(1));
        assert_eq!(slot.active.as_ref().map(|a| a.slot), Some(0));
        assert!(slot.next.is_none(), "the first job runs, it does not queue");

        let free = slot.open_slot().expect("a running nonce queues one more");
        slot.admit(free, job(2));
        assert_eq!(slot.next.as_ref().map(|(s, _)| *s), Some(1));
        assert_eq!(slot.open_slot(), None, "two jobs fill a nonce");
    }

    #[test]
    fn cold_start_stops_when_the_job_channel_closes() {
        let (job_tx, mut job_rx) = channel::<StreamJob>(4);
        let (res_tx, _res_rx) = channel::<StreamResult>(4);
        let seed = job(1);
        let key = SessionKey::seed(&seed, 8, KernelKind::Sa, None).unwrap();
        job_tx.try_send(job(2)).expect("queue a second job");
        drop(job_tx);

        let cancel = CancelToken::default();
        let mut feed = Feed {
            jobs: &mut job_rx,
            key: &key,
            out: &res_tx,
            cancel: &cancel,
        };
        let (cold, halt) = drain_cold_start(&mut feed, seed, 8);

        assert_eq!(cold.len(), 2, "the queued job joins the launch batch");
        assert!(matches!(halt, Halt::Closed));
        assert!(halt.is_exhausted());
    }

    #[test]
    fn cold_start_hands_back_a_job_for_another_session() {
        let (job_tx, mut job_rx) = channel::<StreamJob>(4);
        let (res_tx, _res_rx) = channel::<StreamResult>(4);
        let seed = job(1);
        let key = SessionKey::seed(&seed, 8, KernelKind::Sa, None).unwrap();
        let mut other = job(2);
        other.params.num_sweeps += 1;
        job_tx.try_send(other).expect("queue a mismatched job");

        let cancel = CancelToken::default();
        let mut feed = Feed {
            jobs: &mut job_rx,
            key: &key,
            out: &res_tx,
            cancel: &cancel,
        };
        let (cold, halt) = drain_cold_start(&mut feed, seed, 8);

        assert_eq!(cold.len(), 1, "the mismatch never joins this session");
        match halt {
            Halt::Mismatch(j) => assert_eq!(j.job_id, vec![2]),
            _ => panic!("a mismatched job must be handed back, not dropped"),
        }
    }

    #[test]
    fn cold_start_stops_at_width_and_leaves_the_rest_queued() {
        let (job_tx, mut job_rx) = channel::<StreamJob>(4);
        let (res_tx, _res_rx) = channel::<StreamResult>(4);
        let seed = job(1);
        let key = SessionKey::seed(&seed, 8, KernelKind::Sa, None).unwrap();
        job_tx.try_send(job(2)).expect("queue a second job");
        job_tx.try_send(job(3)).expect("queue a third job");

        let cancel = CancelToken::default();
        let mut feed = Feed {
            jobs: &mut job_rx,
            key: &key,
            out: &res_tx,
            cancel: &cancel,
        };
        let (cold, halt) = drain_cold_start(&mut feed, seed, 2);

        assert_eq!(cold.len(), 2, "the drain stops at `width`");
        assert!(!halt.is_exhausted(), "a full batch leaves the channel live");
        // The surplus job stays queued for the running session to pick up.
        assert!(job_rx.try_recv().is_ok());
    }

    #[test]
    fn next_seed_carries_a_job_over_and_ends_on_a_closed_channel() {
        let (job_tx, mut job_rx) = channel::<StreamJob>(4);
        let (res_tx, _res_rx) = channel::<StreamResult>(4);
        let key = SessionKey::seed(&job(1), 8, KernelKind::Sa, None).unwrap();
        drop(job_tx);
        let cancel = CancelToken::default();
        let mut feed = Feed {
            jobs: &mut job_rx,
            key: &key,
            out: &res_tx,
            cancel: &cancel,
        };

        let carried = next_seed(&mut feed, Halt::Mismatch(job(9)));
        assert_eq!(carried.map(|j| j.job_id), Some(vec![9]));
        assert!(next_seed(&mut feed, Halt::Closed).is_none());
        assert!(
            next_seed(&mut feed, Halt::Idle).is_none(),
            "a disconnected channel yields nothing"
        );
    }

    #[test]
    fn answer_empty_graph_emits_one_empty_read_per_requested_read() {
        let (res_tx, mut res_rx) = channel::<StreamResult>(4);
        let mut empty = job(7);
        empty.graph = IsingGraph::new(vec![], vec![], vec![]);
        empty.params.num_reads = 3;

        assert!(answer_empty_graph(&res_tx, empty));

        let sent = res_rx.try_recv().expect("a result was emitted");
        assert_eq!(sent.job_id, vec![7]);
        assert_eq!(sent.device_access_time_us, 0);
        let StreamOutcome::Completed(result) = sent.outcome else {
            panic!("an empty graph completes, is never cancelled");
        };
        let reads = result.expect("an empty graph still succeeds");
        assert_eq!(reads.len(), 3);
        assert!(reads
            .iter()
            .all(|r| r.spins.is_empty() && r.energy_milli == 0));
    }

    #[test]
    fn answer_empty_graph_reports_a_closed_result_channel() {
        let (res_tx, res_rx) = channel::<StreamResult>(4);
        drop(res_rx);
        assert!(!answer_empty_graph(&res_tx, job(7)));
    }

    #[test]
    fn kernel_i32_conversion_rejects_a_size_past_the_device_abi() {
        assert_eq!(to_kernel_i32("N", 5000).expect("5000 fits an i32"), 5000);
        let err = to_kernel_i32("N", usize::MAX).expect_err("usize::MAX does not");
        assert!(matches!(err, SampleError::Driver(_)), "got {err:?}");
    }

    #[test]
    fn score_threads_default_and_parse() {
        assert_eq!(score_threads_from(None), 4);
        assert_eq!(score_threads_from(Some("2")), 2);
        assert_eq!(
            score_threads_from(Some("0")),
            4,
            "zero threads is not a thing"
        );
        assert_eq!(score_threads_from(Some("many")), 4);
        assert_eq!(score_threads_from(Some("")), 4);
    }

    /// Chunks are scored on separate threads and stitched back in read
    /// order, so result `i` must be read `i` for every read count.
    #[test]
    fn score_reads_parallel_preserves_read_order() {
        let g = graph();
        for count in [0usize, 1, 3, 4, 9, 17] {
            let reads: Vec<Vec<i8>> = (0..count)
                .map(|i| {
                    (0..4)
                        .map(|k| if (i >> k) & 1 == 1 { -1 } else { 1 })
                        .collect()
                })
                .collect();
            let serial: Vec<SamplerResult> = reads.iter().map(|s| score_spins(s, &g)).collect();
            let parallel = score_reads_parallel(&reads, &g);
            assert_eq!(parallel.len(), serial.len(), "{count} reads");
            for (p, s) in parallel.iter().zip(&serial) {
                assert_eq!(p.spins, s.spins);
                assert_eq!(p.energy_milli, s.energy_milli);
            }
        }
    }
}
