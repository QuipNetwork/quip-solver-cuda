//! Kernel-specific device footprints and storage routing.

use super::resources::{
    instances, DeviceLimits, Footprint, ModelShape, Precision, Storage, POOL_ALLOWANCE_BYTES,
    SA_DEFAULT_NODES, SA_THREADS_PER_NONCE,
};
use crate::kernel::{KernelKind, MsaLane};

/// Device bytes for independent constrained loop chains.
/// Includes signed incidence, endpoints, labels, costs, targets, short cycles,
/// spins, running charges, three BFS arrays, scores, and validation flags.
/// Products saturate so an oversized launch cannot wrap into admission.
#[must_use]
pub fn flow_loop_footprint(
    links: usize,
    vertices: usize,
    cycles: usize,
    replicas: usize,
) -> Footprint {
    Footprint {
        shared_bytes: POOL_ALLOWANCE_BYTES
            .saturating_add(links.saturating_mul(17))
            .saturating_add(vertices.saturating_mul(20))
            .saturating_add(cycles.saturating_mul(20).max(4)),
        per_instance_bytes: links
            .saturating_add(vertices.saturating_mul(16))
            .saturating_add(20),
        instances: replicas,
    }
}

/// D-static dense matrix, topology, starts, search flags, final states, and trace.
/// Each trace slot stores a node state, score, 24 link ids, length, and decision.
/// The kernel keeps local fields and walk scratch in static block shared memory.
#[must_use]
pub fn dipolar_footprint(nodes: usize, replicas: usize, proposals: usize) -> Footprint {
    let n = nodes;
    let model = n
        .saturating_mul(n)
        .saturating_add(n)
        .saturating_mul(8)
        .saturating_add(n.saturating_mul(4).saturating_add(16).saturating_mul(4));
    Footprint {
        shared_bytes: POOL_ALLOWANCE_BYTES.saturating_add(model),
        per_instance_bytes: n
            .saturating_mul(3)
            .saturating_add(20)
            .saturating_add(proposals.max(1).saturating_mul(n.saturating_add(112))),
        instances: replicas,
    }
}

/// Threads per cluster anneal, matching `gpucluster.cu:272`.
pub const CLUSTER_THREADS: usize = 512;

/// Shared bytes per node: two int arrays and one byte spin (`gpucluster.cu:139-143`).
pub const CLUSTER_SHARED_BYTES_PER_NODE: usize = 9;

/// Dynamic shared padding requested by `gpucluster.cu:322`.
pub const CLUSTER_DYNAMIC_PADDING: usize = 16;

/// The static `changed` int in `gpucluster.cu:144`.
pub const CLUSTER_STATIC_SHARED_BYTES: usize = 4;

/// Sizes of the prepared cluster arrays. ELL widths count padded slots per node.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClusterShape {
    /// Number of nodes.
    pub nodes: usize,
    /// Number of four-node tiles.
    pub tiles: usize,
    /// Number of pair links.
    pub links: usize,
    /// Maximum nonzero residual degree.
    pub weak_width: usize,
    /// Maximum nonzero original degree.
    pub all_width: usize,
    /// Number of contiguous color ranges.
    pub colors: usize,
}

/// Cluster global memory, including explicit fields and both weight arrays.
///
/// Counts `gpucluster.cu:298-307` uploads and `309-321` spin and RNG state.
/// Each empty upload reserves one element, as in `gpucluster.cu:259-262`.
/// Permutations and the original graph stay on the host. Parent and component
/// accumulators occupy block shared memory, not global memory.
#[must_use]
pub fn cluster_footprint(shape: ClusterShape, anneals: usize) -> Footprint {
    let n = shape.nodes;
    let t = shape.tiles;
    let p = shape.links;
    let int_bytes = |count: usize| count.max(1).saturating_mul(4);
    let mut shared = POOL_ALLOWANCE_BYTES;
    for count in [
        t.saturating_mul(4),
        p.saturating_mul(2),
        n,
        n.saturating_mul(shape.weak_width),
        n,
        n.saturating_mul(shape.all_width),
        shape.colors.saturating_add(1),
        n,
        t,
        p,
    ] {
        shared = shared.saturating_add(int_bytes(count));
    }
    shared = shared.saturating_add(t.saturating_mul(4).max(1));
    Footprint {
        shared_bytes: shared,
        per_instance_bytes: n.saturating_add(CLUSTER_THREADS.saturating_mul(8)),
        instances: anneals,
    }
}

/// Device allocation estimate for the selected kernel at full width.
#[must_use]
pub fn footprint(
    kernel: KernelKind,
    shape: ModelShape,
    precision: Precision,
    storage: Storage,
    reads: usize,
    betas: usize,
    limits: &DeviceLimits,
) -> Footprint {
    match kernel {
        KernelKind::Msa => msa_footprint(shape, precision, storage, reads, betas, limits),
        KernelKind::Sa => sa_footprint(shape, precision, storage, reads, betas, limits),
        KernelKind::Gibbs => gibbs_footprint(shape, precision, storage, reads, betas, limits),
    }
}

/// Minimum node count for MSA dense speed-crossover routing. Measured on an
/// idle RTX A4000 at 64 and 128 reads: at `N = 32`, dense beats sparse across
/// all four precisions (`1.18x`–`9.05x`), while at `N <= 20` weighted sparse
/// beats dense.
pub const MSA_DENSE_MIN_NODES: usize = 32;

/// Largest node count whose dense `N * N` matrix index fits `i32::MAX`.
pub(super) const MSA_DENSE_MAX_NODES: usize = 46_340;

/// Minimum graph density before MSA switches to dense storage on a VRAM
/// footprint comparison alone.
const MIN_DENSE_FOOTPRINT_DENSITY: f64 = 0.05;

/// Graph density (`2 * couplers / (N * (N - 1))`) above which dense MSA beats
/// sparse MSA at full load on an RTX A4000 (`N = 4,000`, 128 reads, 48 SMs).
#[must_use]
pub const fn msa_dense_speed_crossover(precision: Precision) -> f64 {
    match precision {
        Precision::Binary => 0.19,
        Precision::Float32 => 0.22,
        Precision::Int32 => 0.25,
        Precision::Int8 => 0.28,
    }
}

/// Storage selected for a model. MSA routes by graph density and VRAM
/// footprint (`2 <= nodes <= 46_340`). SA and Gibbs choose the smaller
/// footprint.
#[must_use]
pub fn route_storage(
    kernel: KernelKind,
    shape: ModelShape,
    precision: Precision,
    reads: usize,
    betas: usize,
    limits: &DeviceLimits,
) -> Storage {
    match kernel {
        KernelKind::Msa => {
            if shape.nodes < 2 || shape.nodes > MSA_DENSE_MAX_NODES {
                return Storage::Sparse;
            }
            // Dense routing only sees 2..=46_340 nodes. Pair and coupler counts
            // in that band are below 2^53, so both casts are exact.
            #[allow(clippy::cast_precision_loss)]
            let max_pairs = (shape.nodes as f64) * ((shape.nodes - 1) as f64) * 0.5;
            // Same bound: `couplers` on a graph this small cannot exceed 2^53.
            #[allow(clippy::cast_precision_loss)]
            let density = (shape.couplers as f64) / max_pairs;
            if shape.nodes >= MSA_DENSE_MIN_NODES && density >= msa_dense_speed_crossover(precision)
            {
                return Storage::Dense;
            }
            if density >= MIN_DENSE_FOOTPRINT_DENSITY {
                let dense = msa_footprint(shape, precision, Storage::Dense, reads, betas, limits);
                let sparse = msa_footprint(shape, precision, Storage::Sparse, reads, betas, limits);
                if dense.total() <= sparse.total() {
                    return Storage::Dense;
                }
            }
            Storage::Sparse
        }
        KernelKind::Sa | KernelKind::Gibbs => {
            let dense = footprint(
                kernel,
                shape,
                precision,
                Storage::Dense,
                reads,
                betas,
                limits,
            );
            let sparse = footprint(
                kernel,
                shape,
                precision,
                Storage::Sparse,
                reads,
                betas,
                limits,
            );
            if dense.total() <= sparse.total() {
                Storage::Dense
            } else {
                Storage::Sparse
            }
        }
    }
}

/// Device allocation estimate for MSA sessions at full width.
///
/// CSR and colour tables and the integer acceptance table are session-wide.
/// Each instance owns three coefficient/sample/energy slots, each with its
/// own beta ladder, eight control words and its spin spill. Empty buffers get stand-ins like
/// `SelfFeedingSession::build`. Colour counts use the greedy degree-plus-one
/// bound. A 32 MiB allowance covers CUDA pool growth and allocation overhead
/// measured by the A4000 allocation test.
///
/// Schedule tables use `betas.max(1)` entries, matching the session builders.
/// This assumes the default shared-spin layout, without a bench shared-spin
/// cap. Dense storage counts exact buffer bytes, with three coefficient matrix
/// slots, both packed spin layouts, and integer acceptance tables when used.
#[must_use]
pub fn msa_footprint(
    shape: ModelShape,
    precision: Precision,
    storage: Storage,
    reads: usize,
    betas: usize,
    limits: &DeviceLimits,
) -> Footprint {
    msa_footprint_with_shared_cap(shape, precision, storage, reads, betas, limits, None)
}

/// Footprint with the benchmark's optional shared-spin cap.
pub(crate) fn msa_footprint_with_shared_cap(
    shape: ModelShape,
    precision: Precision,
    storage: Storage,
    reads: usize,
    betas: usize,
    limits: &DeviceLimits,
    shared_cap: Option<usize>,
) -> Footprint {
    let count = instances(KernelKind::Msa, limits.sm_count);
    if storage == Storage::Dense {
        let coefficient_bytes = match precision {
            Precision::Binary | Precision::Int8 => 1,
            Precision::Int32 | Precision::Float32 => 4,
        };
        let mut shared_bytes = 8usize.saturating_add(POOL_ALLOWANCE_BYTES);
        // Each slot has its own ladder: d_beta, and beta_fixed and delta_cut
        // on the integer paths.
        let mut rung_bytes = 4;
        if precision == Precision::Int8 || precision == Precision::Int32 {
            shared_bytes = shared_bytes.saturating_add(crate::accept_table::NEGLOG_LEN * 8);
            rung_bytes += 12;
        }
        let n = shape.nodes;
        let reads = reads.max(1);
        let words = msa_words(reads);
        let per_instance = n
            .saturating_mul(n)
            .max(1)
            .saturating_add(n.max(1))
            .saturating_mul(coefficient_bytes)
            .saturating_mul(3)
            .saturating_add(reads.saturating_mul(n.div_ceil(8).max(1)).saturating_mul(3))
            .saturating_add(reads.saturating_mul(12))
            .saturating_add(32)
            .saturating_add(betas.max(1).saturating_mul(rung_bytes).saturating_mul(3))
            .saturating_add(n.saturating_mul(words).max(1).saturating_mul(8))
            .saturating_add(
                n.div_ceil(32)
                    .saturating_mul(words)
                    .saturating_mul(64)
                    .max(1)
                    .saturating_mul(4),
            );
        return Footprint {
            shared_bytes,
            per_instance_bytes: per_instance,
            instances: count,
        };
    }
    let betas = betas.max(1);
    let n = shape.nodes;
    let nnz = shape.couplers.saturating_mul(2).max(1);
    let colours = n.min(shape.max_degree.saturating_add(1)).max(1);
    let mut shared = n
        .saturating_add(1) // d_row_ptr
        .saturating_add(nnz) // d_col_ind
        .saturating_add(colours.saturating_mul(2)) // starts and counts
        .saturating_add(n.max(1)) // colour nodes
        .saturating_mul(4)
        .saturating_add(POOL_ALLOWANCE_BYTES);
    // Each slot has its own ladder: d_beta, and beta_fixed and delta_cut on
    // the integer paths.
    let mut rung_bytes = 4;
    let coefficient_bytes = match precision {
        Precision::Binary | Precision::Int8 => 1,
        Precision::Int32 | Precision::Float32 => 4,
    };
    match precision {
        Precision::Int8 | Precision::Int32 => {
            shared = shared.saturating_add(crate::accept_table::NEGLOG_LEN * 8);
            rung_bytes += 8 + 4;
        }
        Precision::Binary | Precision::Float32 => {}
    }
    let reads = reads.max(1);
    let (words, shared_spins) = msa_spin_layout(
        n,
        reads,
        msa_dynamic_shared_bytes(limits.shared_bytes_per_block_optin),
        shared_cap,
    );
    let spill = msa_spill_words(n, shared_spins, words, 1)
        .max(1)
        .saturating_mul(8);
    let per_instance = n
        .max(1)
        .saturating_add(nnz)
        .saturating_mul(coefficient_bytes)
        .saturating_mul(3) // d_h and d_j, three slots
        .saturating_add(reads.saturating_mul(n.div_ceil(8).max(1)).saturating_mul(3))
        .saturating_add(reads.saturating_mul(4).saturating_mul(3)) // energies
        .saturating_add(8 * 4) // d_ctrl
        .saturating_add(betas.saturating_mul(rung_bytes).saturating_mul(3))
        .saturating_add(spill);
    Footprint {
        shared_bytes: shared,
        per_instance_bytes: per_instance,
        instances: count,
    }
}

/// SA session allocation bound at full launch width.
/// Output slots are bounded at 256 reads regardless of the requested count.
/// Global spins and deltas use one element per launched thread and node.
/// Sparse mining frames are reserved at resident-thread occupancy.
/// Dense sessions always use global state.
#[must_use]
pub fn sa_footprint(
    shape: ModelShape,
    precision: Precision,
    storage: Storage,
    _reads: usize,
    betas: usize,
    limits: &DeviceLimits,
) -> Footprint {
    let n = shape.nodes;
    let nnz = match storage {
        Storage::Sparse => shape.couplers.saturating_mul(2).max(1),
        Storage::Dense => n.saturating_mul(n).max(1),
    };
    let coef_bytes = match precision {
        Precision::Binary | Precision::Int8 => 1,
        Precision::Int32 | Precision::Float32 => 4,
    };
    let topology_bytes = match storage {
        Storage::Sparse => n.saturating_add(1).saturating_add(nnz).saturating_mul(4),
        Storage::Dense => 8, // Empty CSR arrays each retain one i32 stand-in.
    };
    let mut shared = topology_bytes.saturating_add(POOL_ALLOWANCE_BYTES);
    // Each slot has its own ladder: d_beta, and beta_fixed and delta_cut on
    // the integer paths.
    let mut rung_bytes = 4;
    // Unit fields can add one to the degree. Above 62, reserve the i32
    // delta path even when every coupling is binary.
    let wide_binary = precision == Precision::Binary && shape.max_degree > 62;
    let delta_bytes = if precision == Precision::Binary && !wide_binary {
        1
    } else {
        4
    };
    if precision == Precision::Int8 || precision == Precision::Int32 || wide_binary {
        shared = shared.saturating_add(crate::accept_table::NEGLOG_LEN * 8);
        rung_bytes += 12;
    }
    if storage == Storage::Sparse && n <= SA_DEFAULT_NODES {
        shared = shared.saturating_add(
            (SA_DEFAULT_NODES + SA_DEFAULT_NODES.div_ceil(8))
                .saturating_mul(limits.threads_per_sm)
                .saturating_mul(limits.sm_count),
        );
    }
    let per_instance_bytes = n
        .max(1)
        .saturating_add(nnz)
        .saturating_mul(coef_bytes)
        .saturating_mul(3)
        .saturating_add(
            n.div_ceil(8)
                .max(1)
                .saturating_mul(SA_THREADS_PER_NONCE)
                .saturating_mul(3),
        )
        .saturating_add(SA_THREADS_PER_NONCE * 12 + 32)
        .saturating_add(betas.max(1).saturating_mul(rung_bytes).saturating_mul(3))
        .saturating_add(
            n.max(1)
                .saturating_mul(SA_THREADS_PER_NONCE)
                .saturating_mul(delta_bytes + 1),
        );
    Footprint {
        shared_bytes: shared,
        per_instance_bytes,
        instances: instances(KernelKind::Sa, limits.sm_count),
    }
}

/// Usable device memory per MSA instance, before session-wide allocations.
#[must_use]
pub fn msa_per_instance_budget(limits: &DeviceLimits) -> usize {
    limits.usable_bytes() / instances(KernelKind::Msa, limits.sm_count)
}

/// Shipped static shared-state size in `kernels/gibbs.cu`.
pub const GIBBS_DEFAULT_NODES: usize = 4800;

/// Two shared ints, rounded to the driver's 16-byte static allocation boundary.
pub const GIBBS_STATIC_SHARED_BYTES: usize = 16;

/// Eight warp partials for the 256-thread dense row reduction.
pub(crate) const GIBBS_DENSE_REDUCTION_BYTES: usize = 32;

/// Spins held in the dynamic shared prefix of a Gibbs block.
#[must_use]
pub fn gibbs_shared_spins(nodes: usize, optin_bytes: usize, cap: Option<usize>) -> usize {
    nodes
        .min(optin_bytes.saturating_sub(GIBBS_STATIC_SHARED_BYTES))
        .min(cap.unwrap_or(usize::MAX))
}

/// Gibbs session allocation bound at full launch width.
/// Colour starts and counts are tiled per instance; nodes and CSR are shared.
/// Each instance owns three coefficient/output slots and four block spills.
#[must_use]
pub fn gibbs_footprint(
    shape: ModelShape,
    precision: Precision,
    storage: Storage,
    reads: usize,
    betas: usize,
    limits: &DeviceLimits,
) -> Footprint {
    gibbs_footprint_with_shared_cap(shape, precision, storage, reads, betas, limits, None)
}

pub(crate) fn gibbs_footprint_with_shared_cap(
    shape: ModelShape,
    precision: Precision,
    storage: Storage,
    reads: usize,
    betas: usize,
    limits: &DeviceLimits,
    cap: Option<usize>,
) -> Footprint {
    let n = shape.nodes;
    let (nnz, colours, csr_bytes, reduction_bytes) = match storage {
        Storage::Sparse => {
            let nnz = shape.couplers.saturating_mul(2).max(1);
            (
                nnz,
                n.min(shape.max_degree.saturating_add(1)).max(1),
                n.saturating_add(1).saturating_add(nnz).saturating_mul(4),
                0,
            )
        }
        Storage::Dense => (
            n.saturating_mul(n).max(1),
            n.max(1),
            8,
            GIBBS_DENSE_REDUCTION_BYTES,
        ),
    };
    let coefficient_bytes = match precision {
        Precision::Binary | Precision::Int8 => 1,
        Precision::Int32 | Precision::Float32 => 4,
    };
    let shared_bytes = csr_bytes
        .saturating_add(n.max(1).saturating_mul(4))
        .saturating_add(POOL_ALLOWANCE_BYTES);
    let reads = reads.max(1);
    let prefix = gibbs_shared_spins(
        n,
        limits
            .shared_bytes_per_block_optin
            .saturating_sub(reduction_bytes),
        cap,
    );
    let spill = n
        .saturating_sub(prefix)
        .saturating_mul(KernelKind::Gibbs.sms_per_instance());
    let per_instance_bytes = n
        .max(1)
        .saturating_add(nnz)
        .saturating_mul(coefficient_bytes)
        .saturating_mul(3)
        .saturating_add(reads.saturating_mul(n.div_ceil(8).max(1)).saturating_mul(3))
        .saturating_add(reads.saturating_mul(12))
        .saturating_add(32)
        .saturating_add(betas.max(1).saturating_mul(4 * 3)) // one ladder for each slot
        .saturating_add(colours.saturating_mul(8))
        .saturating_add(spill.max(1));
    Footprint {
        shared_bytes,
        per_instance_bytes,
        instances: instances(KernelKind::Gibbs, limits.sm_count),
    }
}

/// Minimum requested MSA capacity, also used when opening to read limits.
/// The msa kernel has no compiled node array: its spin state uses dynamic
/// shared memory and a global spill buffer. The miner derives its default
/// maximum from device memory after opening.
pub const MSA_DEFAULT_NODES: usize = 5000;

/// Default mining schedule length: quip-solver-core 0.0.3 `job.rs` uses
/// `DEFAULT_NUM_SWEEPS = 64` and `sweeps_per_beta.unwrap_or(1)`.
/// `streaming::build_beta_schedule` divides sweeps by sweeps per beta.
pub const MSA_DEFAULT_BETAS: usize = 64;

/// Reads packed into one 64-bit word by the msa kernel (`kernels/msa.cu`).
pub const MSA_LANES: usize = 64;

/// Default reads from the shared-memory probe at the mining baseline size.
#[must_use]
pub fn msa_device_reads(limits: &DeviceLimits) -> usize {
    let (_, shared) = msa_spin_layout(
        MSA_DEFAULT_NODES,
        MSA_MAX_READS,
        msa_dynamic_shared_bytes(limits.shared_bytes_per_block_optin),
        None,
    );
    if shared == MSA_DEFAULT_NODES {
        MSA_MAX_READS
    } else {
        MSA_LANES
    }
}

/// Replica words per spin an msa session allocates at 128 reads. Shared memory
/// no longer bounds this: spins that do not fit spill to global memory.
pub const MSA_REPLICA_WORDS: usize = 2;

/// Read cap for the msa kernel at [`MSA_REPLICA_WORDS`].
pub const MSA_MAX_READS: usize = MSA_LANES * MSA_REPLICA_WORDS;

/// Most replica words per spin one msa job runs on sparse storage. The kernel
/// maps threads to a power of two of words, and 16 words are 1,024 reads.
pub const MSA_SESSION_MAX_WORDS: usize = 16;

/// Most reads one msa job gets: [`MSA_SESSION_MAX_WORDS`] words. A job runs
/// the count it asks for in whole power-of-two words on both sparse and dense
/// storage, where the session footprint fits the device.
pub const MSA_JOB_MAX_READS: usize = MSA_LANES * MSA_SESSION_MAX_WORDS;

/// 64-lane replica words per spin that hold `reads` reads: a power of two,
/// which the kernel's thread-to-word mask requires.
#[must_use]
pub fn msa_words(reads: usize) -> usize {
    reads
        .max(1)
        .div_ceil(MSA_LANES)
        .checked_next_power_of_two()
        .unwrap_or(usize::MAX)
}

/// Lane arithmetic of a weighted msa session on sparse storage whose largest
/// colour class has `largest_class` spins. F32 while every class fits the
/// kernel's lane mode, one thread for each lane (`word_items * 64 <=
/// blockDim.x` in `kernels/msa.cu`), and I32 once a thread tests several
/// lanes: I32 takes four lanes from a draw word where F32 takes two. Measured
/// on an RTX A4000, `docs/benchmarks/2026-11-msa-weighted-dense.md`.
#[must_use]
pub fn msa_weighted_lane(largest_class: usize, reads: usize) -> MsaLane {
    let lanes = largest_class
        .saturating_mul(msa_words(reads))
        .saturating_mul(MSA_LANES);
    if lanes <= MSA_THREADS_PER_NONCE as usize {
        MsaLane::F32
    } else {
        MsaLane::I32
    }
}

/// Threads per block the msa kernel launches. Measured faster than 512 and
/// 1024 on an RTX 5090 (MR !26). `streaming::algo_limits` carries it to the
/// launch as the block size.
pub const MSA_THREADS_PER_NONCE: u32 = 256;

/// Neighbours per spin the msa fast 6-plane path counts (`MSA_MAX_DEG` in
/// `kernels/msa.cu`), 20 per pass. Spins above this use the wide 25-plane path
/// up to [`MSA_UNIT_MAX_DEGREE`].
pub const MSA_MAX_DEGREE: usize = 62;

/// Most neighbours per spin the sparse Binary MSA wide counter handles
/// (`2^24 - 2`, matching the weighted kernel's `2^24 - 1` local-field ceiling).
pub const MSA_UNIT_MAX_DEGREE: usize = (1 << 24) - 2;

/// Static `__shared__` members of the msa kernel: `s_active_slot` and
/// `s_abort`, one `int` each (8 bytes of variables). The compiled function
/// reports 16: measured opening `kernels/msa.cu` on an A4000 (`sm_86`,
/// driver 610.57), where the driver rounds the static shared allocation
/// up to a 16-byte boundary. They count against the opt-in cap, so the dynamic
/// budget is the opt-in less this. `CudaDevice::open_with_nodes` refuses a
/// loaded function that reports more, so the budget never over-advertises.
/// A function that reports less leaves the budget conservative by under
/// one spin.
pub const MSA_STATIC_SHARED_BYTES: usize = 16;

/// Dynamic shared memory the msa kernel uses outside the spin state: 8192
/// bytes plus 64 `u64` of scratch (`MSA_ROW` and `MSA_MAX_FIELD + 1` in
/// `kernels/msa.cu`), where the packed path keeps its threshold table.
pub const MSA_FIXED_SHARED_BYTES: usize = 8192 + 64 * 8;

/// Dynamic shared memory one msa block may ask for on a device with this
/// opt-in ceiling: the ceiling less the kernel's static members.
#[must_use]
pub fn msa_dynamic_shared_bytes(shared_bytes_per_block_optin: usize) -> usize {
    shared_bytes_per_block_optin.saturating_sub(MSA_STATIC_SHARED_BYTES)
}

/// Minimum dynamic shared memory bytes that prevents two persistent MSA blocks
/// from co-residing on one SM.
///
/// The unified weighted sparse MSA kernel uses ~118 registers per thread
/// (`30,208` per 256-thread block), below the 32,768 half-SM register boundary
/// on `sm_86`+. When a small or 64-read model also uses at most half the SM's
/// shared memory, CUDA's block scheduler can place two persistent blocks on
/// one SM while leaving another SM idle, cutting full-load 48-nonce throughput
/// by ~22-24%. Requesting just over half the SM's shared memory (capped at the
/// block opt-in dynamic ceiling) pins every multi-nonce persistent MSA launch
/// to at most one block per SM.
#[must_use]
pub const fn msa_one_block_shared_floor(
    shared_bytes_per_sm: usize,
    dynamic_shared_bytes: usize,
) -> usize {
    let floor = (shared_bytes_per_sm / 2).saturating_add(256);
    if floor < dynamic_shared_bytes {
        floor
    } else {
        dynamic_shared_bytes
    }
}

/// Bytes of dynamic shared memory an msa session needs for `nodes` spins at
/// `words` replica words each.
#[must_use]
pub fn msa_shared_bytes(nodes: usize, words: usize) -> usize {
    nodes
        .saturating_mul(words)
        .saturating_mul(8)
        .saturating_add(MSA_FIXED_SHARED_BYTES)
}

/// Most spins whose msa state fits `dynamic_shared_bytes` at `words` replica
/// words per spin. Spins past this spill to global memory.
#[must_use]
pub fn msa_shared_spins(dynamic_shared_bytes: usize, words: usize) -> usize {
    let per_node = words.saturating_mul(8).max(1);
    dynamic_shared_bytes.saturating_sub(MSA_FIXED_SHARED_BYTES) / per_node
}

/// `u64` words of global spill buffer an msa session allocates: the spins
/// past `shared_spins`, at `words` replica words each, for every nonce.
#[must_use]
pub fn msa_spill_words(nodes: usize, shared_spins: usize, words: usize, nonces: usize) -> usize {
    nodes
        .saturating_sub(shared_spins)
        .saturating_mul(words)
        .saturating_mul(nonces)
}

/// Replica words and shared spins used by both allocation and capacity checks.
pub(crate) fn msa_spin_layout(
    nodes: usize,
    reads: usize,
    dynamic_shared_bytes: usize,
    cap: Option<usize>,
) -> (usize, usize) {
    let words = msa_words(reads);
    let shared = nodes
        .min(msa_shared_spins(dynamic_shared_bytes, words))
        .min(cap.unwrap_or(usize::MAX));
    (words, shared)
}
