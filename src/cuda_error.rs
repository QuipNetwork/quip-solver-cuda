//! Failures from opening a device or compiling its kernels.
//!
//! This module depends on capacity and not on the device or the JIT cache,
//! so those two can both name [`CudaError`] without a cycle.

use thiserror::Error;

/// Failures from opening a device or compiling its kernels.
#[derive(Debug, Error)]
pub enum CudaError {
    /// A CUDA driver call failed; the payload is the driver's own message.
    #[error("CUDA driver: {0}")]
    Driver(String),
    /// A requested node capacity was refused before any compile.
    #[error("node capacity: {0}")]
    Capacity(#[from] crate::capacity::CapacityError),
    /// NVRTC rejected the kernel source for the selected architecture.
    #[error("NVRTC compile: {0}")]
    Compile(String),
    /// `device_index` is past the number of devices visible to this process.
    #[error("no CUDA device at index {0}")]
    NoDevice(usize),
}

impl From<cudarc::driver::DriverError> for CudaError {
    fn from(e: cudarc::driver::DriverError) -> Self {
        CudaError::Driver(e.to_string())
    }
}
