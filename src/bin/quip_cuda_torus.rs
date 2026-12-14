// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2025 QUIP Protocol Contributors

//! CUDA Torus miner (`quip-cuda-torus`).
//!
//! Runs continuous-angle Collective Switched Motion (arXiv:2605.30355) on one
//! NVIDIA GPU, keeping angle rows in dynamic shared memory when they fit and
//! falling back to global device memory for larger models.

use clap::Parser;
use quip_solver_core::{run, CommonArgs};
use quip_solver_cuda::headless::{run_unopened, HEADLESS_LIMITS};
use quip_solver_cuda::torus::{cuda_torus_identity, TorusSampler};
use std::process::ExitCode;

#[derive(Parser)]
#[command(version = concat!(env!("CARGO_PKG_VERSION"), " protocol 3"))]
struct Cli {
    #[command(flatten)]
    common: CommonArgs,
    /// Visible CUDA device index. Default 0 -> miner id `cuda-0`.
    #[arg(long, default_value_t = 0)]
    device: usize,
    /// Optional lower node ceiling.
    #[arg(long)]
    max_nodes: Option<usize>,
}

fn main() -> ExitCode {
    let mut cli = Cli::parse();
    if cli.common.miner_id.is_none() {
        cli.common.miner_id = Some(format!("cuda-{}", cli.device));
    }
    let headless = cuda_torus_identity(&HEADLESS_LIMITS, cli.max_nodes);
    if cli.common.capabilities {
        return run_unopened::<TorusSampler>(
            headless,
            &cli.common,
            "--capabilities answers without opening the device".into(),
        );
    }
    let limits = match TorusSampler::probe_limits(cli.device) {
        Ok(limits) => limits,
        Err(err) => {
            return run_unopened::<TorusSampler>(
                headless,
                &cli.common,
                format!("device {}: {err}", cli.device),
            );
        }
    };
    let identity = cuda_torus_identity(&limits, cli.max_nodes);
    run(identity, &cli.common, || TorusSampler::open(cli.device))
}
