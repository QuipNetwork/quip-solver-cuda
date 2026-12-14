// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2025 QUIP Protocol Contributors

//! CUDA Torus solver (Collective Switched Motion; Zick, Shukla, Marakov,
//! arXiv:2605.30355): the sampler behind `quip-cuda-torus`.
//!
//! Each spin relaxes to a continuous angle in `[0, 360)` degrees. A sweep
//! applies fixed-size sign steps one proper edge-colour class at a time so
//! every edge in a class updates in parallel without races. Local fields
//! couple each node to a per-trial moving ghost angle that steps against the
//! net field torque. Every [`DWT_PERIOD`] sweeps a dual-window twist rotates
//! angles near a random axis. After annealing, [`BISECTORS`] circle bisectors
//! are scored on the GPU and the host scores the winning spin vector with
//! [`quip_protocol::scoring::energy_milli`].
//!
//! When one trial's angle row (`n * 4` bytes) fits in the GPU's opt-in dynamic
//! shared memory (up to ~24,576 nodes on `sm_86`), `torus_anneal_smem` keeps
//! the angles on chip across every sweep in a launch chunk. Larger graphs fall
//! back to `torus_anneal_global`. `beta_range`, `sweeps_per_beta`, and
//! `schedule` are ignored because this dynamics has no inverse temperature.

use crate::capacity::DeviceLimits;
use crate::cuda_device::{compile_for_arch, device_arch, driver_version, CudaError};
use crate::jit_cache;
use cudarc::driver::sys::{CUdevice_attribute, CUfunction_attribute_enum};
use cudarc::driver::{
    CudaContext, CudaFunction, CudaModule, CudaStream, LaunchConfig, PushKernelArg,
};
use quip_protocol::scoring::energy_milli;
use quip_solver_core::quip_proto::v1::{Algorithm, Backend};
use quip_solver_core::{
    BackendIdentity, IsingGraph, ModelLimits, OpenError, SampleError, SampleParams, Sampler,
    SamplerResult, EXACT_COEFFICIENTS_FEATURE,
};
use std::sync::{Arc, Mutex, PoisonError};

const SOURCE: &str = include_str!("../kernels/torus.cu");

/// Circle bisectors evaluated per trial (angles `k * 180 / BISECTORS`).
pub const BISECTORS: u32 = 100;
/// Edge and node updates per kernel launch chunk to stay well below driver
/// watchdog limits while keeping kernel launch overhead negligible.
pub const WORK_PER_LAUNCH: usize = 10_000_000_000;
/// Dual-window twist period in sweeps.
pub const DWT_PERIOD: u32 = 3;
/// Sweeps at or below which [`schedule`] holds the short-trial parameters.
pub const SCHEDULE_SHORT_SWEEPS: usize = 100_000;
/// Sweeps at or above which [`schedule`] reaches the long-trial parameters.
pub const SCHEDULE_LONG_SWEEPS: usize = 2_000_000;
/// Maximum threads per block for global-memory launches.
const GLOBAL_MAX_THREADS: usize = 1024;
/// Maximum trials packed into one global-memory block (matches `partial[32]`
/// and `refs[32]` in `kernels/torus.cu`).
const MAX_TRIALS_PER_GROUP: usize = 32;
/// Static shared memory reserved by `torus_anneal_smem` (`partial[32]` +
/// `ref_angle`, padded to 256 bytes for alignment headroom).
const SMEM_STATIC_RESERVE: usize = 256;

/// Adapt envelope for `quip-cuda-torus`: continuous-angle sweeps are cheaper
/// per sweep than discrete Metropolis and target thousands of sweeps per trial.
pub const TORUS_ADAPT: quip_solver_core::adapt::AdaptBounds =
    quip_solver_core::adapt::AdaptBounds {
        min_sweeps: 1_000,
        max_sweeps: 100_000,
        min_reads: 64,
        max_reads: 256,
        reads_solution_min_factor: 0,
        reads_solution_max_factor: 0,
        reads_solution_floor_factor: 0,
    };

/// Model limits for `quip-cuda-torus`: arbitrary degree and normalized `f32`
/// dynamics with exact host scoring.
pub const TORUS_LIMITS: ModelLimits = ModelLimits {
    max_degree: Some(0),
    max_local_field_milli: None,
    exact_resolution_milli: Some(1),
};

/// Backend identity for `quip-cuda-torus` on a device with `limits`,
/// optionally capped by `--max-nodes`.
///
/// The angle buffer holds `max_reads * n * 4` bytes; `max_nodes` and
/// `max_edges` are bounded by usable device memory so `--capabilities` and
/// session admission agree.
#[must_use]
pub fn cuda_torus_identity(limits: &DeviceLimits, max_nodes: Option<usize>) -> BackendIdentity {
    let usable = limits.usable_bytes();
    let per_node = (TORUS_ADAPT.max_reads as usize)
        .saturating_mul(4)
        .saturating_add(4);
    let fit_nodes = (usable / per_node.max(1)).max(1);
    let nodes = max_nodes.map_or(fit_nodes, |cap| fit_nodes.min(cap));
    // Edge buffers hold eu (4 B), ev (4 B), ej (4 B) = 12 bytes per edge.
    let fit_edges = (usable / 12).max(1);
    BackendIdentity {
        backend: Backend::Cuda,
        algorithm: Algorithm::External,
        max_nodes: u32::try_from(nodes).unwrap_or(u32::MAX),
        max_edges: u32::try_from(fit_edges).unwrap_or(u32::MAX),
        features: &[EXACT_COEFFICIENTS_FEATURE],
        adapt: TORUS_ADAPT,
        limits: TORUS_LIMITS,
    }
}

/// Sweeps per kernel launch for `reads` trials on a graph with `n` nodes and
/// `m` edges: at least 1 and at most 10,000.
#[must_use]
pub fn chunk_sweeps(reads: usize, n: usize, m: usize) -> usize {
    let per_sweep = reads.max(1).saturating_mul(n.saturating_add(m)).max(1);
    (WORK_PER_LAUNCH / per_sweep).clamp(1, 10_000)
}

/// Initial step (degrees) and dual-window twist ratio for a trial of `sweeps`
/// sweeps.
///
/// Holds `(25.0, 1.0)` through [`SCHEDULE_SHORT_SWEEPS`] and interpolates
/// log-linearly down to `(14.0, 0.5)` at [`SCHEDULE_LONG_SWEEPS`], staying
/// continuous and monotone non-increasing in `sweeps`.
#[must_use]
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "sweeps fits f64 cleanly; interpolated values stay within [0.5, 25.0]"
)]
pub fn schedule(sweeps: usize) -> (f32, f32) {
    let clamped = sweeps.max(1);
    let f = ((clamped as f64 / SCHEDULE_SHORT_SWEEPS as f64).ln()
        / (SCHEDULE_LONG_SWEEPS as f64 / SCHEDULE_SHORT_SWEEPS as f64).ln())
    .clamp(0.0, 1.0);
    let lerp = |short: f64, long: f64| (short + f * (long - short)) as f32;
    (lerp(25.0, 14.0), lerp(1.0, 0.5))
}

/// Threads per trial for a model of `n` nodes whose largest edge-colour class
/// has `max_class` edges, capped at `max_threads` (a power-of-two multiple of
/// 32).
///
/// `QUIP_TORUS_WIDTH` (a multiple of 32 in `[32, max_threads]`) overrides the
/// automatic choice when valid.
#[must_use]
pub fn trial_width(n: usize, max_class: usize, max_threads: usize) -> usize {
    let cap = max_threads.max(32);
    if let Some(w) = std::env::var("QUIP_TORUS_WIDTH")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
    {
        if w.is_multiple_of(32) && (32..=cap).contains(&w) && cap.is_multiple_of(w) {
            return w;
        }
    }
    let want = max_class.max(n.div_ceil(8)).max(1);
    want.div_ceil(32)
        .next_power_of_two()
        .saturating_mul(32)
        .min(cap)
}

/// Greedy proper edge colouring for arbitrary node degree.
///
/// Returns `(order, starts)` where `order[starts[c]..starts[c + 1]]` lists the
/// original edge indices belonging to colour class `c` (a matching: no two
/// edges in a class share an endpoint). Returns `None` if any edge endpoint is
/// out of range `0..n` or is a self-loop.
#[must_use]
pub fn edge_colouring(n: usize, edges: &[(usize, usize)]) -> Option<(Vec<usize>, Vec<usize>)> {
    let mut deg = vec![0usize; n];
    for &(a, b) in edges {
        if a >= n || b >= n || a == b {
            return None;
        }
        deg[a] += 1;
        deg[b] += 1;
    }
    let max_deg = deg.iter().copied().max().unwrap_or(0);
    // Greedy edge colouring uses at most 2 * max_deg - 1 colours.
    let words = (2 * max_deg).max(1).div_ceil(64);
    let mut used = vec![0u64; n.checked_mul(words)?];
    let mut colour = Vec::with_capacity(edges.len());
    for &(a, b) in edges {
        let mut chosen = None;
        for w in 0..words {
            let mask = used[a * words + w] | used[b * words + w];
            if mask != u64::MAX {
                let bit = mask.trailing_ones() as usize;
                used[a * words + w] |= 1u64 << bit;
                used[b * words + w] |= 1u64 << bit;
                chosen = Some(w * 64 + bit);
                break;
            }
        }
        colour.push(chosen?);
    }
    let classes = colour.iter().max().map_or(0, |c| c + 1);
    let mut order: Vec<usize> = (0..edges.len()).collect();
    order.sort_by_key(|&k| colour[k]);
    let mut starts = vec![0usize; classes + 1];
    for &c in &colour {
        starts[c + 1] += 1;
    }
    for c in 0..classes {
        starts[c + 1] += starts[c];
    }
    Some((order, starts))
}

/// Annealing storage path selected for a job.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TorusStorage {
    /// Angles `x[0..n]` live in on-chip dynamic shared memory (1 trial/block).
    Shared,
    /// Angles live in global device memory (for graphs exceeding opt-in smem).
    Global,
}

/// CUDA Torus sampler bound to one GPU ordinal.
pub struct TorusSampler {
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    _module: Arc<CudaModule>,
    anneal_global: CudaFunction,
    anneal_smem: CudaFunction,
    bisect_global: CudaFunction,
    max_dyn_smem: usize,
    /// Optional forced storage mode for parity tests. `None` picks shared
    /// memory whenever `n * 4 <= max_dyn_smem`.
    pub force_storage: Option<TorusStorage>,
    /// Optional block-thread override for tests.
    pub force_width: Option<usize>,
    /// Serializes device launches on the owned default stream.
    launch_lock: Mutex<()>,
    /// Device limits queried at open.
    pub limits: DeviceLimits,
}

impl std::fmt::Debug for TorusSampler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TorusSampler")
            .field("max_dyn_smem", &self.max_dyn_smem)
            .field("limits", &self.limits)
            .finish_non_exhaustive()
    }
}

fn to_u32(value: usize) -> Result<u32, SampleError> {
    u32::try_from(value).map_err(|_| SampleError::Capacity)
}

fn cuda_err_to_open(err: impl std::fmt::Display) -> OpenError {
    OpenError(err.to_string())
}

fn cuda_err_to_sample(err: impl std::fmt::Display) -> SampleError {
    SampleError::DeviceFault(err.to_string())
}

impl TorusSampler {
    /// Open CUDA device `device_index` and compile (or load cached) Torus
    /// kernels.
    ///
    /// # Errors
    ///
    /// Returns [`OpenError`] if CUDA libraries are missing, the device ordinal
    /// is invalid, or NVRTC compilation / module loading fails.
    pub fn open(device_index: usize) -> Result<Self, OpenError> {
        crate::cuda_device::require_libraries().map_err(cuda_err_to_open)?;
        let ctx = CudaContext::new(device_index).map_err(cuda_err_to_open)?;
        let stream = ctx.default_stream();
        let arch = device_arch(&ctx);
        let driver = driver_version().map_err(cuda_err_to_open)?;
        let module = jit_cache::load_or_compile(
            &ctx,
            "torus",
            SOURCE,
            &[],
            &format!("sm_{arch}"),
            driver,
            0,
            || compile_for_arch(SOURCE, 0, arch, &[]),
        )
        .map_err(cuda_err_to_open)?;

        let anneal_global = module
            .load_function("torus_anneal_global")
            .map_err(cuda_err_to_open)?;
        let anneal_smem = module
            .load_function("torus_anneal_smem")
            .map_err(cuda_err_to_open)?;
        let bisect_global = module
            .load_function("torus_bisect_global")
            .map_err(cuda_err_to_open)?;

        let shared_bytes_per_block = usize::try_from(
            ctx.attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK)
                .map_err(cuda_err_to_open)?,
        )
        .map_err(|_| OpenError("CUDA reported negative shared memory".into()))?;
        let shared_bytes_per_block_optin = usize::try_from(
            ctx.attribute(
                CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
            )
            .map_err(cuda_err_to_open)?,
        )
        .map_err(|_| OpenError("CUDA reported negative opt-in shared memory".into()))?;
        let sm_count = usize::try_from(
            ctx.attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
                .map_err(cuda_err_to_open)?,
        )
        .map_err(|_| OpenError("CUDA reported negative SM count".into()))?
        .max(1);
        let threads_per_sm = usize::try_from(
            ctx.attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR)
                .map_err(cuda_err_to_open)?,
        )
        .map_err(|_| OpenError("CUDA reported negative threads per SM".into()))?;
        let (free_bytes, _total) = ctx.mem_get_info().map_err(cuda_err_to_open)?;

        let static_smem =
            usize::try_from(anneal_smem.shared_size_bytes().map_err(cuda_err_to_open)?)
                .map_err(|_| OpenError("CUDA reported negative static shared memory".into()))?;
        let max_dyn_smem =
            shared_bytes_per_block_optin.saturating_sub(static_smem.max(SMEM_STATIC_RESERVE));
        let max_dyn_i32 = i32::try_from(max_dyn_smem)
            .map_err(|_| OpenError("Torus dynamic shared memory exceeds i32".into()))?;
        anneal_smem
            .set_attribute(
                CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                max_dyn_i32,
            )
            .map_err(cuda_err_to_open)?;

        let limits = DeviceLimits {
            shared_bytes_per_block,
            shared_bytes_per_block_optin,
            free_bytes,
            sm_count,
            threads_per_sm,
        };

        Ok(Self {
            ctx,
            stream,
            _module: module,
            anneal_global,
            anneal_smem,
            bisect_global,
            max_dyn_smem,
            force_storage: None,
            force_width: None,
            launch_lock: Mutex::new(()),
            limits,
        })
    }

    /// Query device limits for `device_index` without compiling kernels.
    ///
    /// # Errors
    ///
    /// Returns [`CudaError`] when CUDA libraries or the ordinal are unavailable.
    pub fn probe_limits(device_index: usize) -> Result<DeviceLimits, CudaError> {
        crate::cuda_device::require_libraries()?;
        let ctx = CudaContext::new(device_index)?;
        let shared_bytes_per_block = usize::try_from(
            ctx.attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK)?,
        )
        .map_err(|_| CudaError::Driver("CUDA reported negative shared memory".into()))?;
        let shared_bytes_per_block_optin = usize::try_from(ctx.attribute(
            CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
        )?)
        .map_err(|_| CudaError::Driver("CUDA reported negative opt-in shared memory".into()))?;
        let sm_count = usize::try_from(
            ctx.attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?,
        )
        .map_err(|_| CudaError::Driver("CUDA reported negative SM count".into()))?
        .max(1);
        let threads_per_sm = usize::try_from(
            ctx.attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR)?,
        )
        .map_err(|_| CudaError::Driver("CUDA reported negative threads per SM".into()))?;
        let (free_bytes, _total) = ctx.mem_get_info()?;
        Ok(DeviceLimits {
            shared_bytes_per_block,
            shared_bytes_per_block_optin,
            free_bytes,
            sm_count,
            threads_per_sm,
        })
    }

    /// Maximum dynamic shared memory (bytes) available for on-chip angle rows.
    #[must_use]
    pub fn max_dyn_smem(&self) -> usize {
        self.max_dyn_smem
    }

    /// Storage path that will be chosen for a graph with `n` nodes.
    #[must_use]
    pub fn storage_for(&self, n: usize) -> TorusStorage {
        match self.force_storage {
            Some(TorusStorage::Global) => TorusStorage::Global,
            Some(TorusStorage::Shared) | None => {
                if n.saturating_mul(4) <= self.max_dyn_smem {
                    TorusStorage::Shared
                } else {
                    TorusStorage::Global
                }
            }
        }
    }

    /// Run a job with an explicit per-launch sweep chunk override (used in
    /// tests to verify multi-chunk equivalence).
    ///
    /// # Errors
    ///
    /// Returns [`SampleError::Capacity`] when the graph or buffers do not fit
    /// device memory or kernel limits, or [`SampleError::DeviceFault`] on a
    /// CUDA driver error.
    #[allow(
        clippy::too_many_lines,
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        reason = "flat CUDA upload/launch/readout mirrors kernels/torus.cu ABI; normalized coefficients and bisector indices fit f32"
    )]
    pub fn sample_with_chunk(
        &self,
        graph: &IsingGraph,
        params: &SampleParams,
        chunk_override: Option<usize>,
    ) -> Result<Vec<SamplerResult>, SampleError> {
        let n = graph.num_nodes();
        let reads = params.num_reads;
        if reads == 0 {
            return Ok(Vec::new());
        }
        if n == 0 {
            return Ok(vec![
                SamplerResult {
                    spins: Vec::new(),
                    energy_milli: 0,
                };
                reads
            ]);
        }
        let sweeps = params.num_sweeps.max(1);
        let (order, starts) = edge_colouring(n, &graph.edges).ok_or(SampleError::Capacity)?;

        let scale = graph
            .h
            .iter()
            .chain(graph.j.iter())
            .fold(0.0f64, |m, c| m.max(c.abs()));
        let scale = if scale > 0.0 && scale.is_finite() {
            scale
        } else {
            1.0
        };

        let mut eu = Vec::with_capacity(order.len());
        let mut ev = Vec::with_capacity(order.len());
        let mut ej = Vec::with_capacity(order.len());
        for &k in &order {
            let (a, b) = graph.edges[k];
            eu.push(to_u32(a)?);
            ev.push(to_u32(b)?);
            ej.push((graph.j[k] / scale) as f32);
        }
        let h: Vec<f32> = graph.h.iter().map(|&v| (v / scale) as f32).collect();
        let cstart: Vec<u32> = starts
            .iter()
            .map(|&s| to_u32(s))
            .collect::<Result<_, _>>()?;
        let colours = starts.len() - 1;
        let max_class = (0..colours)
            .map(|c| starts[c + 1] - starts[c])
            .max()
            .unwrap_or(0);
        let has_fields = u32::from(h.iter().any(|&v| v != 0.0));
        let (a0, dwt_ratio) = schedule(sweeps);

        let storage = self.storage_for(n);
        let smem_bytes = n.checked_mul(4).ok_or(SampleError::Capacity)?;
        let use_smem = storage == TorusStorage::Shared;

        let (grid_blocks, block_threads, width_param, padded_trials) = if use_smem {
            let w = self
                .force_width
                .unwrap_or_else(|| trial_width(n, max_class, 512).clamp(128, 512));
            (to_u32(reads)?, to_u32(w)?, to_u32(w)?, reads)
        } else {
            let w = self
                .force_width
                .unwrap_or_else(|| trial_width(n, max_class, GLOBAL_MAX_THREADS));
            let tpt = (GLOBAL_MAX_THREADS / w).clamp(1, MAX_TRIALS_PER_GROUP);
            let groups = reads.div_ceil(tpt);
            let padded = groups.checked_mul(tpt).ok_or(SampleError::Capacity)?;
            (to_u32(groups)?, to_u32(w * tpt)?, to_u32(w)?, padded)
        };

        let angles = padded_trials.checked_mul(n).ok_or(SampleError::Capacity)?;
        let pairs = reads
            .checked_mul(BISECTORS as usize)
            .ok_or(SampleError::Capacity)?;
        let required_bytes = angles
            .checked_mul(4)
            .and_then(|b| b.checked_add(padded_trials.checked_mul(4)?))
            .and_then(|b| b.checked_add(pairs.checked_mul(4)?))
            .and_then(|b| b.checked_add(eu.len().checked_mul(12)?))
            .and_then(|b| b.checked_add(h.len().checked_mul(4)?))
            .and_then(|b| b.checked_add(cstart.len().checked_mul(4)?))
            .ok_or(SampleError::Capacity)?;

        let guard = self
            .launch_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let (free_bytes, _) = self.ctx.mem_get_info().map_err(cuda_err_to_sample)?;
        let budget = DeviceLimits {
            free_bytes,
            ..self.limits
        }
        .usable_bytes();
        if required_bytes > budget {
            return Err(SampleError::Capacity);
        }

        // cudarc disallows zero-length uploads; empty edge arrays get a 1-element
        // dummy buffer (never indexed because `colours == 0`).
        let d_src = if eu.is_empty() {
            self.stream.alloc_zeros::<u32>(1)
        } else {
            self.stream.clone_htod(&eu)
        }
        .map_err(cuda_err_to_sample)?;
        let d_dst = if ev.is_empty() {
            self.stream.alloc_zeros::<u32>(1)
        } else {
            self.stream.clone_htod(&ev)
        }
        .map_err(cuda_err_to_sample)?;
        let d_weight = if ej.is_empty() {
            self.stream.alloc_zeros::<f32>(1)
        } else {
            self.stream.clone_htod(&ej)
        }
        .map_err(cuda_err_to_sample)?;
        let d_cstart = self
            .stream
            .clone_htod(&cstart)
            .map_err(cuda_err_to_sample)?;
        let d_h = self.stream.clone_htod(&h).map_err(cuda_err_to_sample)?;
        let mut d_x = self
            .stream
            .alloc_zeros::<f32>(angles)
            .map_err(cuda_err_to_sample)?;
        let mut d_ghost = self
            .stream
            .alloc_zeros::<f32>(padded_trials)
            .map_err(cuda_err_to_sample)?;
        let mut d_e = self
            .stream
            .alloc_zeros::<f32>(pairs)
            .map_err(cuda_err_to_sample)?;

        let n_u32 = to_u32(n)?;
        let colours_u32 = to_u32(colours)?;
        let sweeps_u32 = to_u32(sweeps)?;
        let dwt_period = DWT_PERIOD;
        let seed_lo = params.seed as u32;
        let seed_hi = (params.seed >> 32) as u32;
        let bisectors = BISECTORS;
        let trials_u32 = to_u32(reads)?;

        let chunk = chunk_override
            .unwrap_or_else(|| chunk_sweeps(padded_trials, n, graph.edges.len()))
            .max(1);
        let mut begin = 0usize;
        while begin < sweeps {
            let end = (begin + chunk).min(sweeps);
            let sweep_begin = to_u32(begin)?;
            let sweep_end = to_u32(end)?;
            if use_smem {
                let cfg = LaunchConfig {
                    grid_dim: (grid_blocks, 1, 1),
                    block_dim: (block_threads, 1, 1),
                    shared_mem_bytes: to_u32(smem_bytes)?,
                };
                let mut builder = self.stream.launch_builder(&self.anneal_smem);
                builder
                    .arg(&mut d_x)
                    .arg(&d_src)
                    .arg(&d_dst)
                    .arg(&d_weight)
                    .arg(&d_cstart)
                    .arg(&d_h)
                    .arg(&mut d_ghost)
                    .arg(&n_u32)
                    .arg(&colours_u32)
                    .arg(&sweeps_u32)
                    .arg(&sweep_begin)
                    .arg(&sweep_end)
                    .arg(&dwt_period)
                    .arg(&a0)
                    .arg(&dwt_ratio)
                    .arg(&seed_lo)
                    .arg(&seed_hi)
                    .arg(&has_fields);
                // SAFETY: all device buffers live past stream synchronize below,
                // argument types/order match `torus_anneal_smem` in
                // `kernels/torus.cu`, and `smem_bytes <= max_dyn_smem`.
                unsafe { builder.launch(cfg) }.map_err(cuda_err_to_sample)?;
            } else {
                let cfg = LaunchConfig {
                    grid_dim: (grid_blocks, 1, 1),
                    block_dim: (block_threads, 1, 1),
                    shared_mem_bytes: 0,
                };
                let mut builder = self.stream.launch_builder(&self.anneal_global);
                builder
                    .arg(&mut d_x)
                    .arg(&d_src)
                    .arg(&d_dst)
                    .arg(&d_weight)
                    .arg(&d_cstart)
                    .arg(&d_h)
                    .arg(&mut d_ghost)
                    .arg(&n_u32)
                    .arg(&colours_u32)
                    .arg(&sweeps_u32)
                    .arg(&sweep_begin)
                    .arg(&sweep_end)
                    .arg(&dwt_period)
                    .arg(&a0)
                    .arg(&dwt_ratio)
                    .arg(&seed_lo)
                    .arg(&seed_hi)
                    .arg(&has_fields)
                    .arg(&width_param);
                // SAFETY: all device buffers live past stream synchronize below
                // and argument types/order match `torus_anneal_global` in
                // `kernels/torus.cu`.
                unsafe { builder.launch(cfg) }.map_err(cuda_err_to_sample)?;
            }
            begin = end;
        }

        let pairs_u32 = to_u32(pairs)?;
        let bisect_cfg = LaunchConfig {
            grid_dim: (pairs_u32.div_ceil(256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut bisect_builder = self.stream.launch_builder(&self.bisect_global);
        bisect_builder
            .arg(&d_x)
            .arg(&d_src)
            .arg(&d_dst)
            .arg(&d_weight)
            .arg(&d_cstart)
            .arg(&d_h)
            .arg(&mut d_e)
            .arg(&d_ghost)
            .arg(&n_u32)
            .arg(&colours_u32)
            .arg(&has_fields)
            .arg(&bisectors)
            .arg(&trials_u32);
        // SAFETY: all device buffers live past dtoh transfers below and
        // argument types/order match `torus_bisect_global` in `kernels/torus.cu`.
        unsafe { bisect_builder.launch(bisect_cfg) }.map_err(cuda_err_to_sample)?;

        let xs = self.stream.clone_dtoh(&d_x).map_err(cuda_err_to_sample)?;
        let es = self.stream.clone_dtoh(&d_e).map_err(cuda_err_to_sample)?;
        let gs = self
            .stream
            .clone_dtoh(&d_ghost)
            .map_err(cuda_err_to_sample)?;
        drop(guard);

        let b_cnt = BISECTORS as usize;
        let side = |angle: f32, phi: f32| (angle - phi).rem_euclid(360.0) < 180.0;
        Ok((0..reads)
            .map(|t| {
                let row = &es[t * b_cnt..(t + 1) * b_cnt];
                let k = (0..b_cnt)
                    .min_by(|&i, &j| row[i].total_cmp(&row[j]))
                    .unwrap_or(0);
                let phi = k as f32 * (180.0 / BISECTORS as f32);
                let reference = side(gs[t], phi);
                let spins: Vec<i8> = xs[t * n..(t + 1) * n]
                    .iter()
                    .map(|&a| if side(a, phi) == reference { 1 } else { -1 })
                    .collect();
                let energy = energy_milli(&spins, &graph.h, &graph.j, &graph.edges);
                if has_fields != 0 {
                    let flipped: Vec<i8> = spins.iter().map(|&v| -v).collect();
                    let flipped_energy = energy_milli(&flipped, &graph.h, &graph.j, &graph.edges);
                    if flipped_energy < energy {
                        return SamplerResult {
                            spins: flipped,
                            energy_milli: flipped_energy,
                        };
                    }
                }
                SamplerResult {
                    spins,
                    energy_milli: energy,
                }
            })
            .collect())
    }
}

impl Sampler for TorusSampler {
    fn sample(
        &self,
        graph: &IsingGraph,
        params: &SampleParams,
    ) -> Result<Vec<SamplerResult>, SampleError> {
        self.sample_with_chunk(graph, params, None)
    }

    fn max_reads(&self) -> u32 {
        TORUS_ADAPT.max_reads
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::headless::HEADLESS_LIMITS;

    #[test]
    fn colouring_is_proper_and_complete() {
        let l = 6;
        let idx = |i: usize, j: usize| (i % l) * l + (j % l);
        let mut edges = Vec::new();
        for i in 0..l {
            for j in 0..l {
                edges.push((idx(i, j), idx(i, j + 1)));
                edges.push((idx(i, j), idx(i + 1, j)));
            }
        }
        let (order, starts) = edge_colouring(l * l, &edges).unwrap();
        assert_eq!(order.len(), edges.len());
        for c in 0..starts.len() - 1 {
            let mut seen = std::collections::HashSet::new();
            for &k in &order[starts[c]..starts[c + 1]] {
                assert!(
                    seen.insert(edges[k].0) && seen.insert(edges[k].1),
                    "class {c} is not a matching"
                );
            }
        }
        assert!(
            starts.len() <= 2 * 4,
            "a degree-4 graph needs at most 7 colours"
        );
    }

    #[test]
    fn colouring_handles_degree_above_64() {
        let n = 80;
        let mut edges = Vec::new();
        for i in 0..n {
            for j in (i + 1)..n {
                edges.push((i, j));
            }
        }
        let (order, starts) = edge_colouring(n, &edges).unwrap();
        assert_eq!(order.len(), edges.len());
        for c in 0..starts.len() - 1 {
            let mut seen = std::collections::HashSet::new();
            for &k in &order[starts[c]..starts[c + 1]] {
                assert!(seen.insert(edges[k].0) && seen.insert(edges[k].1));
            }
        }
    }

    #[test]
    fn colouring_rejects_self_loops_and_out_of_range() {
        assert!(edge_colouring(4, &[(1, 1)]).is_none());
        assert!(edge_colouring(4, &[(0, 4)]).is_none());
    }

    #[test]
    fn schedule_is_continuous_and_monotone_in_sweeps() {
        assert_eq!(schedule(1_000), (25.0, 1.0));
        assert_eq!(schedule(SCHEDULE_SHORT_SWEEPS), (25.0, 1.0));
        assert_eq!(schedule(SCHEDULE_LONG_SWEEPS), (14.0, 0.5));
        assert_eq!(schedule(10 * SCHEDULE_LONG_SWEEPS), (14.0, 0.5));
        let (mut a_prev, mut r_prev) = (f32::INFINITY, f32::INFINITY);
        let mut s = 1_000usize;
        while s <= 4 * SCHEDULE_LONG_SWEEPS {
            let (a, r) = schedule(s);
            assert!(a <= a_prev && r <= r_prev, "not monotone at {s} sweeps");
            assert!((14.0..=25.0).contains(&a) && (0.5..=1.0).contains(&r));
            (a_prev, r_prev) = (a, r);
            s = s * 21 / 20 + 1;
        }
        let (a_lo, _) = schedule(SCHEDULE_SHORT_SWEEPS - 1);
        let (a_hi, _) = schedule(SCHEDULE_SHORT_SWEEPS + 1);
        assert!((a_lo - a_hi).abs() < 0.1);
    }

    #[test]
    fn trial_width_covers_largest_class() {
        for (n, max_class, want) in [
            (500, 229, 256),
            (500, 1, 64),
            (6, 2, 32),
            (20_000, 10_000, 1024),
            (1, 0, 32),
        ] {
            let w = trial_width(n, max_class, GLOBAL_MAX_THREADS);
            assert_eq!(w % 32, 0);
            assert_eq!(GLOBAL_MAX_THREADS % w, 0);
            assert!(w >= max_class.min(GLOBAL_MAX_THREADS));
            assert_eq!(w, want);
        }
    }

    #[test]
    fn chunk_sweeps_clamps_into_range() {
        assert_eq!(chunk_sweeps(1, 1, 0), 10_000);
        assert_eq!(chunk_sweeps(1_000_000, 1_000_000, 1_000_000), 1);
    }

    #[test]
    fn cuda_torus_identity_caps_nodes_by_memory() {
        let id = cuda_torus_identity(&HEADLESS_LIMITS, None);
        assert_eq!(id.backend, Backend::Cuda);
        assert_eq!(id.algorithm, Algorithm::External);
        assert!(
            id.max_nodes >= 10_000,
            "unexpectedly small headless cap: {}",
            id.max_nodes
        );
        assert!(
            id.max_edges >= 100_000,
            "unexpectedly small headless edges: {}",
            id.max_edges
        );

        let capped = cuda_torus_identity(&HEADLESS_LIMITS, Some(1024));
        assert_eq!(capped.max_nodes, 1024);
    }
}
