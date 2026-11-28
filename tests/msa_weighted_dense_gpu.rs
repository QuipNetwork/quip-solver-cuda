//! QUI-2554: weighted msa on small, dense models. `#[ignore]`: run with
//! `make test-gpu`.

use quip_solver_cuda::cuda_device::{CudaDevice, MsaLane};
use quip_solver_cuda::streaming::{bench_one, max_reads};
use quip_solver_cuda::{IsingGraph, KernelKind, SampleParams, SamplerResult};
use serial_test::serial;
use std::collections::HashSet;
use std::sync::OnceLock;

fn device(kind: KernelKind) -> &'static CudaDevice {
    static SA: OnceLock<CudaDevice> = OnceLock::new();
    static GIBBS: OnceLock<CudaDevice> = OnceLock::new();
    static MSA: OnceLock<CudaDevice> = OnceLock::new();
    let cell = match kind {
        KernelKind::Sa => &SA,
        KernelKind::Gibbs => &GIBBS,
        KernelKind::Msa => &MSA,
    };
    cell.get_or_init(|| {
        CudaDevice::open_with_nodes(0, kind, 5000).unwrap_or_else(|e| panic!("CUDA device 0: {e}"))
    })
}

/// `K_n` with quarter-unit couplings and fields up to ±2, the model of
/// `dense_quarter_unit_qubo_on_the_wide_path` at any `n`.
fn dense_weighted(n: usize) -> IsingGraph {
    const VALS: [f64; 6] = [-2.0, -1.25, -0.5, 0.25, 1.0, 1.75];
    let mut edges = Vec::new();
    for u in 0..n {
        for v in (u + 1)..n {
            edges.push((u, v));
        }
    }
    let j = (0..edges.len()).map(|k| VALS[(k * 7 + 2) % 6]).collect();
    let h = (0..n).map(|i| VALS[(i * 5 + 1) % 6]).collect();
    IsingGraph::new(h, j, edges)
}

/// Different spin vectors among `reads`.
fn distinct(reads: &[SamplerResult]) -> usize {
    reads.iter().map(|r| &r.spins).collect::<HashSet<_>>().len()
}

/// 64 reads, and 128 where the device holds two replica words.
fn read_counts() -> Vec<usize> {
    let dev = device(KernelKind::Msa);
    if max_reads(KernelKind::Msa, dev.msa_replica_words) >= 128 {
        vec![64, 128]
    } else {
        vec![64]
    }
}

/// QUI-2554 finding 4: every replica shared each Metropolis draw, so the
/// reads of a job merged onto one trajectory.
#[test]
#[serial]
#[ignore = "requires CUDA GPU; run with make test-gpu"]
fn weighted_reads_stay_distinct_at_a_fixed_temperature() {
    let g = dense_weighted(20);
    for lane in [MsaLane::I32, MsaLane::F32] {
        for num_reads in read_counts() {
            let params = SampleParams {
                num_reads,
                num_sweeps: 512,
                sweeps_per_beta: 4,
                beta_range: Some((0.05, 0.05)),
                seed: 7,
                ..SampleParams::default()
            };
            let (reads, _) = bench_one(
                device(KernelKind::Msa),
                &g,
                &params,
                KernelKind::Msa,
                Some(lane),
            )
            .expect("weighted dense model");
            assert_eq!(reads.len(), num_reads);
            assert!(
                distinct(&reads) >= num_reads / 2,
                "{lane:?} at {num_reads} reads: {} distinct states",
                distinct(&reads)
            );
        }
    }
}
