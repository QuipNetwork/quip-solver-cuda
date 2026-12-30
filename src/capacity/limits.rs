//! Node and coupler limits derived from the footprint model.

use super::footprints::{
    footprint, msa_dense_speed_crossover, msa_device_reads, msa_footprint, msa_words,
    route_storage, GIBBS_DEFAULT_NODES, MSA_DEFAULT_BETAS, MSA_DEFAULT_NODES, MSA_DENSE_MAX_NODES,
    MSA_LANES, MSA_MAX_DEGREE, MSA_THREADS_PER_NONCE,
};
use super::resources::{
    BudgetResource, CapacityError, DeviceLimits, ModelShape, Precision, Storage, SA_DEFAULT_NODES,
};
use crate::kernel::KernelKind;

/// Read cap for the selected kernel on this device.
#[must_use]
pub fn max_reads(kernel: KernelKind, limits: &DeviceLimits) -> usize {
    match kernel {
        KernelKind::Msa => msa_device_reads(limits),
        KernelKind::Sa | KernelKind::Gibbs => 256,
    }
}

/// Connectivity used to derive a maximum MSA model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Connectivity {
    /// Fixed maximum degree, with `nodes * degree / 2` couplers.
    Degree(usize),
    /// Every distinct pair of nodes is coupled.
    Complete,
}

impl Connectivity {
    /// Shape at a given node count, saturating for oversized requests.
    #[must_use]
    pub fn shape(self, nodes: usize) -> ModelShape {
        let degree = match self {
            Self::Degree(d) => d,
            Self::Complete => nodes.saturating_sub(1),
        };
        ModelShape {
            nodes,
            couplers: nodes.saturating_mul(degree) / 2,
            max_degree: degree,
        }
    }
}

/// Largest `n` in `low..=high` for which `fits` stays true.
///
/// The search assumes `fits` is true on a prefix of the interval and false
/// after that. Each step tests the upper midpoint.
fn largest_fitting(mut low: usize, mut high: usize, mut fits: impl FnMut(usize) -> bool) -> usize {
    while low < high {
        let mid = low + (high - low).div_ceil(2);
        if fits(mid) {
            low = mid;
        } else {
            high = mid - 1;
        }
    }
    low
}

/// Largest model for the selected kernel at the default beta count.
#[must_use]
pub fn max_model(
    kernel: KernelKind,
    conn: Connectivity,
    precision: Precision,
    reads: usize,
    limits: &DeviceLimits,
) -> ModelShape {
    match kernel {
        KernelKind::Msa => msa_max_model(conn, precision, reads, limits),
        KernelKind::Sa | KernelKind::Gibbs => {
            let mut high = i32::MAX as usize - 256;
            if let Connectivity::Degree(d) = conn {
                high = high.min((i32::MAX as usize - 1) / d.max(1));
            } else {
                high = high.min(46_340);
            }
            let at = |n| {
                let shape = conn.shape(n);
                let storage =
                    route_storage(kernel, shape, precision, reads, MSA_DEFAULT_BETAS, limits);
                footprint(
                    kernel,
                    shape,
                    precision,
                    storage,
                    reads,
                    MSA_DEFAULT_BETAS,
                    limits,
                )
                .total()
            };
            // The local frame disappears above the mining threshold. Search
            // the global interval first, then the local interval if none fits.
            let first_global = SA_DEFAULT_NODES + 1;
            let global_fits = kernel == KernelKind::Sa
                && first_global <= high
                && at(first_global) <= limits.usable_bytes();
            let mut low = if global_fits { first_global } else { 0 };
            if kernel == KernelKind::Sa && !global_fits {
                high = high.min(SA_DEFAULT_NODES);
            }
            low = largest_fitting(low, high, |mid| at(mid) <= limits.usable_bytes());
            if let Connectivity::Degree(d) = conn {
                if low <= d {
                    low = 0;
                }
            }
            conn.shape(low)
        }
    }
}

/// Largest model that fits the default beta schedule and kernel index widths.
#[must_use]
pub fn msa_max_model(
    conn: Connectivity,
    precision: Precision,
    reads: usize,
    limits: &DeviceLimits,
) -> ModelShape {
    let words = msa_words(reads);
    let sparse_ceiling = ((i32::MAX as usize - MSA_THREADS_PER_NONCE as usize) / words)
        .min(i32::MAX as usize - 8191);
    let mut high = match conn {
        // Dense row-major matrix indices are signed 32-bit integers.
        Connectivity::Complete => MSA_DENSE_MAX_NODES,
        Connectivity::Degree(0) => sparse_ceiling,
        Connectivity::Degree(d) => sparse_ceiling.min((i32::MAX as usize - 20) / d),
    };
    let at = |n| {
        let shape = conn.shape(n);
        let storage = route_storage(
            KernelKind::Msa,
            shape,
            precision,
            reads,
            MSA_DEFAULT_BETAS,
            limits,
        );
        msa_footprint(shape, precision, storage, reads, MSA_DEFAULT_BETAS, limits).total()
    };
    // For fixed degree d > 0, footprint drops when N crosses out of the dense
    // density band into sparse storage. Search the sparse suffix first, matching
    // SA's search past its local frame drop.
    let mut low = 0;
    if let Connectivity::Degree(d) = conn {
        if d >= high {
            return conn.shape(0);
        }
        if d > 0 {
            #[allow(
                clippy::cast_precision_loss,
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss
            )]
            let first_sparse = ((d as f64 / msa_dense_speed_crossover(precision)).ceil() as usize)
                .saturating_add(2)
                .max(d.saturating_add(1));
            if first_sparse <= high && at(first_sparse) <= limits.usable_bytes() {
                low = first_sparse;
            } else {
                high = high.min(first_sparse.saturating_sub(1));
            }
        }
    }
    low = largest_fitting(low, high, |mid| at(mid) <= limits.usable_bytes());
    if let Connectivity::Degree(d) = conn {
        if low <= d {
            low = 0;
        }
    }
    conn.shape(low)
}

/// Largest uncoupled Binary model that fits the device at `reads`.
/// The default mining beta count bounds the schedule allocation. Longer
/// schedules still pass through the per-model footprint check.
#[must_use]
pub fn msa_max_nodes(limits: &DeviceLimits, reads: usize) -> usize {
    // `msa.cu` uses int for N * words and the final block-sized loop
    // increment. 8191 nodes of headroom cover N + 7, sample packing and the
    // colour-loop increment.
    let words = reads.max(1).div_ceil(MSA_LANES).checked_next_power_of_two();
    let Some(words) = words else { return 0 };
    let ceiling = (i32::MAX as usize - MSA_THREADS_PER_NONCE as usize)
        .checked_div(words)
        .unwrap_or(0)
        .min(i32::MAX as usize - 8191);
    msa_max_fitting(limits, reads, ceiling, |nodes| ModelShape {
        nodes,
        couplers: 0,
        max_degree: 0,
    })
}

/// Largest Binary coupler count across sparse degree 62 and complete dense models.
/// Nodes use the smallest degree-bounded shape. Node and coupler maxima are
/// independent bounds, so a model near both can still exceed device memory.
#[must_use]
pub fn msa_max_couplers(limits: &DeviceLimits, reads: usize) -> usize {
    // Each coupling has two CSR entries. Leave room for the sparse kernel's
    // MSA_CHUNK (20) increment at the end of a row.
    let ceiling = (i32::MAX as usize - 20) / 2;
    let max_nodes = msa_max_nodes(limits, reads);
    let sparse = msa_max_fitting(
        limits,
        reads,
        ceiling.min(max_nodes.saturating_mul(MSA_MAX_DEGREE) / 2),
        |couplers| ModelShape {
            nodes: (couplers * 2)
                .div_ceil(MSA_MAX_DEGREE)
                .max(MSA_MAX_DEGREE + 1),
            couplers,
            max_degree: MSA_MAX_DEGREE,
        },
    );
    sparse.max(msa_max_model(Connectivity::Complete, Precision::Binary, reads, limits).couplers)
}

fn msa_max_fitting(
    limits: &DeviceLimits,
    reads: usize,
    ceiling: usize,
    shape: impl Fn(usize) -> ModelShape,
) -> usize {
    largest_fitting(0, ceiling, |mid| {
        msa_footprint(
            shape(mid),
            Precision::Binary,
            Storage::Sparse,
            reads,
            MSA_DEFAULT_BETAS,
            limits,
        )
        .total()
            <= limits.usable_bytes()
    })
}

/// Capacity used when `--max-nodes` is absent.
#[must_use]
pub fn default_nodes(kernel: KernelKind) -> usize {
    match kernel {
        KernelKind::Sa => SA_DEFAULT_NODES,
        KernelKind::Msa => MSA_DEFAULT_NODES,
        KernelKind::Gibbs => GIBBS_DEFAULT_NODES,
    }
}

/// Capacity to advertise in `--capabilities`.
///
/// Kernels derive maxima from device memory and advertise zero without
/// device limits. A requested capacity is an optional lower cap.
#[must_use]
pub fn advertised_nodes(
    kernel: KernelKind,
    requested: usize,
    limits: Option<&DeviceLimits>,
) -> usize {
    let want = requested.max(default_nodes(kernel));
    match kernel {
        KernelKind::Sa | KernelKind::Gibbs => limits.map_or(0, |limits| {
            requested.min(
                max_model(
                    kernel,
                    Connectivity::Degree(0),
                    Precision::Binary,
                    256,
                    limits,
                )
                .nodes,
            )
        }),
        KernelKind::Msa => limits.map_or(0, |limits| {
            want.min(msa_max_nodes(limits, msa_device_reads(limits)))
        }),
    }
}

/// Binary coupler limit that an SA or Gibbs identity advertises: the complete
/// model, the fewest nodes for its coupler count, at the full read count.
/// Node and coupler limits are independent bounds, and each model still
/// passes admission at its own precision, reads, and schedule length.
#[must_use]
pub fn advertised_couplers(kernel: KernelKind, limits: &DeviceLimits) -> usize {
    match kernel {
        KernelKind::Sa | KernelKind::Gibbs => {
            max_model(
                kernel,
                Connectivity::Complete,
                Precision::Binary,
                256,
                limits,
            )
            .couplers
        }
        KernelKind::Msa => msa_max_couplers(limits, msa_device_reads(limits)),
    }
}

/// Resolve a requested capacity against the kernel and the device.
///
/// MSA raises requests below its default and rejects requests above its
/// device bound. SA and Gibbs preserve the requested cap and check memory
/// per model.
///
/// # Errors
///
/// [`CapacityError::AboveDeviceBudget`] when the request exceeds
/// [`msa_max_nodes`] for this device.
pub fn resolve(
    kernel: KernelKind,
    requested: usize,
    limits: &DeviceLimits,
) -> Result<usize, CapacityError> {
    let floor = default_nodes(kernel);
    let want = requested.max(floor);
    let (budget, resource) = match kernel {
        KernelKind::Sa | KernelKind::Gibbs => return Ok(requested),
        KernelKind::Msa => (
            msa_max_nodes(limits, msa_device_reads(limits)),
            BudgetResource::DeviceMemory,
        ),
    };
    if want > budget {
        return Err(CapacityError::AboveDeviceBudget {
            requested: want,
            budget,
            resource,
        });
    }
    Ok(want)
}
