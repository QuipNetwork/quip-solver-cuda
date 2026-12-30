//! Shared device resources and the errors a capacity request returns.

use crate::coefficients::{CoefficientPath, CoefficientPlan};
use crate::kernel::KernelKind;
use thiserror::Error;

/// Shipped `unpacked_state` size in `kernels/sa.cu`. Also the floor: a
/// smaller array saves nothing measurable and only narrows what runs.
pub const SA_DEFAULT_NODES: usize = 5000;

/// Threads per block the SA kernel launches, and so the multiplier on its
/// per-thread `delta_energy` workspace. Mirrors `total_threads` in
/// `streaming::build_algo_state`.
pub const SA_THREADS_PER_NONCE: usize = 256;

/// Fraction of free device memory the capacity derivation will spend, as
/// numerator over denominator.
///
/// Headroom leaves room for driver allocations and other device users beyond
/// the session buffers and the explicit pool allowance.
pub const MEMORY_HEADROOM_NUM: usize = 4;
/// See [`MEMORY_HEADROOM_NUM`].
pub const MEMORY_HEADROOM_DEN: usize = 5;

/// Session allowance for CUDA pool growth and allocation overhead.
pub(super) const POOL_ALLOWANCE_BYTES: usize = 32 << 20;

/// Device facts the capacity derivation needs, read once at open.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceLimits {
    /// `CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK`.
    pub shared_bytes_per_block: usize,
    /// `CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN`. Bounds the prefix,
    /// whose block opts in to more than the default per-block limit.
    pub shared_bytes_per_block_optin: usize,
    /// Free device memory at open, from `cuMemGetInfo`. Bounds session buffers.
    pub free_bytes: usize,
    /// `CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT`.
    pub sm_count: usize,
    /// `CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR`. The driver
    /// reserves local memory for full occupancy, so this multiplies the SA
    /// frame whether or not that many threads ever run.
    pub threads_per_sm: usize,
}

impl DeviceLimits {
    /// Free memory less the headroom the model does not account for.
    #[must_use]
    pub fn usable_bytes(&self) -> usize {
        self.free_bytes / MEMORY_HEADROOM_DEN * MEMORY_HEADROOM_NUM
    }
}

/// Concurrent nonce groups at the kernel's fixed SM width.
#[must_use]
pub fn instances(kernel: KernelKind, sm_count: usize) -> usize {
    (sm_count / kernel.sms_per_instance()).max(1)
}

/// Coefficient storage and arithmetic for both fields and couplings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Precision {
    /// Unit couplings and fields in {-1, 0, 1}, stored as i8.
    Binary,
    /// Scaled i8 coefficients with i32 arithmetic.
    Int8,
    /// Exact coefficients wider than i8, stored as i32.
    Int32,
    /// Real coefficients stored and evaluated as f32.
    Float32,
}

impl Precision {
    /// Map the selected coefficient path and unit-model property to precision.
    #[must_use]
    pub fn from_plan(plan: CoefficientPlan, unit: bool) -> Self {
        match plan.path {
            CoefficientPath::Int8 if unit => Self::Binary,
            CoefficientPath::Int8 | CoefficientPath::WeightedInt8 => Self::Int8,
            CoefficientPath::Wide => Self::Int32,
            CoefficientPath::Float32 => Self::Float32,
        }
    }
}

/// Device representation of the coupling matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Storage {
    /// Two directed CSR entries per undirected coupling.
    Sparse,
    /// Row-major dense matrix storage.
    Dense,
}

/// Topology sizes needed to bound session allocations without building CSR.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelShape {
    /// Number of spins and fields.
    pub nodes: usize,
    /// Number of undirected couplings.
    pub couplers: usize,
    /// Largest node degree, bounding the greedy colouring by degree plus one.
    pub max_degree: usize,
}

/// Device memory shared by the session and repeated for each nonce group.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Footprint {
    /// Session-wide device allocations, including topology and lane tables.
    /// This is global memory, distinct from CUDA block shared memory.
    pub shared_bytes: usize,
    /// Device memory per concurrent nonce group.
    pub per_instance_bytes: usize,
    /// Concurrent nonce groups, derived from the device's SM count.
    pub instances: usize,
}

impl Footprint {
    /// Total device memory, saturating so oversized shapes cannot wrap to fit.
    #[must_use]
    pub fn total(&self) -> usize {
        self.shared_bytes
            .saturating_add(self.per_instance_bytes.saturating_mul(self.instances))
    }
}

/// Which device limit bounds a kernel's capacity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BudgetResource {
    /// Session buffers are bounded by device memory.
    DeviceMemory,
}

impl std::fmt::Display for BudgetResource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::DeviceMemory => write!(f, "memory"),
        }
    }
}

/// Why a capacity request was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum CapacityError {
    /// Above what this device can hold. `resource` names which limit bound
    /// it. Session buffers must fit the usable device memory.
    #[error("requested {requested} nodes exceeds the device {resource} budget of {budget}")]
    AboveDeviceBudget {
        /// Nodes asked for.
        requested: usize,
        /// Budget derived from the device.
        budget: usize,
        /// Which device limit bound this request.
        resource: BudgetResource,
    },
}
