//! CUDA sampler state.
//!
//! Lease execution imports these definitions directly. This module does not
//! call into lease execution.

use crate::cuda_device::CudaDevice;
use crate::kernel::KernelKind;
use crate::lease_turn;
use crate::nvml_gov::UtilGovernor;
use crate::screen_policy;
use crate::streaming;
use std::sync::Mutex;

/// MSA sampler with backend-owned salt leases and ordinary CUDA job handling.
pub struct MsaSampler {
    pub(crate) inner: CudaSampler,
    pub(crate) turns: lease_turn::LeaseTurns,
    pub(crate) logged_modes: Mutex<std::collections::HashSet<screen_policy::SelectorKey>>,
}

impl MsaSampler {
    /// Bind an MSA device and governor. Lease turns share this device.
    #[must_use]
    pub fn new(device: CudaDevice, gov: UtilGovernor, stall: streaming::StallConfig) -> Self {
        Self {
            inner: CudaSampler::new(device, gov, KernelKind::Msa, stall),
            turns: lease_turn::LeaseTurns::default(),
            logged_modes: Mutex::default(),
        }
    }
}

/// CUDA sampler backend: one GPU device plus an NVML utilization governor.
#[derive(Debug)]
pub struct CudaSampler {
    pub(crate) device: CudaDevice,
    pub(crate) gov: UtilGovernor,
    pub(crate) kernel: KernelKind,
    pub(crate) stall: streaming::StallConfig,
    pub(crate) screen: Mutex<screen_policy::Selector>,
}

impl CudaSampler {
    /// Bind an open device and its NVML governor into a sampler for `kernel`.
    #[must_use]
    pub fn new(
        device: CudaDevice,
        gov: UtilGovernor,
        kernel: KernelKind,
        stall: streaming::StallConfig,
    ) -> Self {
        Self {
            device,
            gov,
            kernel,
            stall,
            screen: Mutex::new(screen_policy::Selector::default()),
        }
    }
}
