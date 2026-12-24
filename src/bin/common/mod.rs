//! Shared startup for the SA, Gibbs, and MSA miner binaries.
//!
//! Each binary still parses its own flags, dispatches `bench` before logging,
//! and builds its own sampler. These helpers cover only the steps that match.

use std::process::ExitCode;

use quip_solver_core::CommonArgs;

use quip_solver_cuda::cuda_device::device_label_mismatch;
use quip_solver_cuda::kernel::KernelKind;
use quip_solver_cuda::probe::open_and_print;

/// Install the process log sink from `RUST_LOG`, or from `log_level`.
///
/// Session errors are reported with `tracing::error!`. Without a subscriber
/// those records are dropped and the process can exit without printing them.
/// An already installed subscriber is left in place. The bench path installs
/// its own subscriber, so callers run this only after bench dispatch.
pub fn install_logging(log_level: &str) {
    let filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new(log_level));
    drop(
        tracing_subscriber::fmt()
            .with_env_filter(filter)
            .with_writer(std::io::stderr)
            .try_init(),
    );
}

/// Set `miner_id` to `cuda-{device}` when the caller left it empty.
pub fn default_miner_id(common: &mut CommonArgs, device: usize) {
    if common.miner_id.is_none() {
        common.miner_id = Some(format!("cuda-{device}"));
    }
}

/// Warn when the miner id names a CUDA device other than `device`.
///
/// The miner id is a wire label. The coordinator selects the device with
/// `--device` and is the only reader of the label.
pub fn warn_device_label(miner_id: Option<&str>, device: usize) {
    if let Some(labelled) = device_label_mismatch(miner_id, device) {
        tracing::warn!(
            device,
            miner_id = %miner_id.unwrap_or_default(),
            "miner id names CUDA device {labelled} but --device selects {}; the label is \
             advisory and does not select the device. If the caller is quip-coordinator, it \
             predates the --device flag and needs upgrading",
            device
        );
    }
}

/// Print the capacity grid when `probe` is set.
///
/// `cap` is the kernel's probe limit: `usize::MAX` stands in for an absent
/// `--max-nodes` on SA and Gibbs, and the MSA floor is the MSA default.
#[must_use]
pub fn probe_capacity(
    device: usize,
    kind: KernelKind,
    cap: usize,
    probe: bool,
    json: bool,
) -> Option<ExitCode> {
    probe.then(|| open_and_print(device, kind, cap, json))
}
