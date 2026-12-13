//! Precision storage and real-valued MSA sampling on a CUDA device.

use quip_solver_cuda::capacity::{msa_device_reads, Storage};
use quip_solver_cuda::coefficients::{plan, CoefficientPath};
use quip_solver_cuda::cuda_device::{CudaDevice, MsaLane};
use quip_solver_cuda::sampler::SampleError;
use quip_solver_cuda::streaming::{bench_many_real, bench_one, sample_one, sample_one_real};
use quip_solver_cuda::{IsingGraph, KernelKind, SampleParams};

#[test]
#[ignore = "requires a CUDA GPU"]
fn gibbs_bench_model_serves_real_coefficients() {
    use quip_solver_cuda::model_file::{write_model, RealModel};

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("real.qmodel");
    let graph = IsingGraph::new(vec![0.100_000_01, -0.200_000_01], vec![-0.5], vec![(0, 1)]);
    let ground = energy(&[1, 1], &graph) + 12.5;
    write_model(
        &path,
        &RealModel {
            graph,
            offset: 12.5,
        },
    )
    .unwrap();
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_quip-cuda-gibbs"))
        .args(["bench", "run", "--model"])
        .arg(path)
        .args(["--out"])
        .arg(dir.path())
        .args([
            "--reads",
            "128",
            "--sweeps",
            "1024",
            "--warmup",
            "0",
            "--repeats",
            "1",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let records = std::fs::read_to_string(dir.path().join("cuda-gibbs_n2_s1024.jsonl")).unwrap();
    let record: serde_json::Value = serde_json::from_str(records.trim()).unwrap();
    assert_eq!(record["backend"], "cuda-gibbs");
    let best = record["metrics"]
        .as_array()
        .unwrap()
        .iter()
        .find(|metric| metric["name"] == "best_energy")
        .unwrap()["value"]
        .as_f64()
        .unwrap();
    assert!((best - ground).abs() < 1e-10, "{best} != {ground}");
}

#[cfg(feature = "long-tests")]
#[test]
#[ignore = "requires a CUDA GPU"]
fn gibbs_real_route_reaches_planted_ground_state() {
    gibbs_real_route_reaches_planted_ground_state_case(&params());
}

#[test]
#[ignore = "requires a CUDA GPU"]
fn gibbs_real_route_reaches_planted_ground_state_ci() {
    gibbs_real_route_reaches_planted_ground_state_case(&SampleParams {
        num_sweeps: 64,
        num_reads: 32,
        ..params()
    });
}

fn gibbs_real_route_reaches_planted_ground_state_case(params: &SampleParams) {
    let mut device = CudaDevice::open_with_nodes(0, KernelKind::Gibbs, 4800).unwrap();
    let edges: Vec<_> = (0..64)
        .flat_map(|u| (1..=10).map(move |d| (u, (u + d) % 64)))
        .collect();
    let graph = IsingGraph::new(
        vec![0.125_000_01; 64],
        vec![-1.000_000_1; edges.len()],
        edges,
    );
    // The fractional bond overcomes opposing fields. Truncating J to zero
    // would instead favor [-1, +1].
    let fractional = IsingGraph::new(vec![0.100_000_01, -0.200_000_01], vec![-0.5], vec![(0, 1)]);
    for (graph, planted) in [(graph, vec![-1; 64]), (fractional, vec![1; 2])] {
        let ground = energy(&planted, &graph);
        assert!(sample_one(&device, &graph, params, KernelKind::Gibbs).is_err());
        for metropolis in [false, true] {
            device.gibbs_metropolis = metropolis;
            let mut baseline = None;
            for cap in [None, Some(0), Some(1), Some(64)] {
                device.gibbs_shared_spins_cap = cap;
                let reads = sample_one_real(&device, &graph, params).unwrap();
                assert_eq!(reads.len(), params.num_reads);
                assert!(reads.iter().any(|read| read.spins == planted));
                assert!(reads
                    .iter()
                    .any(|read| (read.energy - ground).abs() < 1e-10));
                let spins: Vec<_> = reads.iter().map(|read| read.spins.clone()).collect();
                if let Some(expected) = &baseline {
                    assert_eq!(&spins, expected);
                } else {
                    baseline = Some(spins);
                }
                for read in reads {
                    assert!((read.energy - energy(&read.spins, &graph)).abs() < 1e-10);
                }
            }
        }
        bench_many_real(&device, &graph, params, 1).unwrap();
    }
}

#[test]
#[ignore = "requires a CUDA GPU"]
fn gibbs_real_large_coefficients_keep_finite_fields() {
    let mut device = CudaDevice::open_with_nodes(0, KernelKind::Gibbs, 4800).unwrap();
    let graph = IsingGraph::new(vec![1.0e37; 3], vec![-6.0e37; 2], vec![(0, 1), (1, 2)]);
    let params = SampleParams {
        beta_range: Some((1.0e-38, 1.0e-36)),
        ..params()
    };
    for metropolis in [false, true] {
        device.gibbs_metropolis = metropolis;
        for cap in [None, Some(0)] {
            device.gibbs_shared_spins_cap = cap;
            let reads = sample_one_real(&device, &graph, &params).unwrap();
            assert!(reads.iter().any(|read| read.spins == vec![-1; 3]));
            assert!(reads.iter().all(|read| read.energy.is_finite()));
        }
    }
    let overflow = IsingGraph::new(vec![0.0; 3], vec![1.0e38; 2], vec![(0, 1), (1, 2)]);
    let error = sample_one_real(&device, &overflow, &params).unwrap_err();
    assert!(
        matches!(error, SampleError::Unsupported(message) if message.contains("finite f32 delta"))
    );
}

#[test]
#[ignore = "requires a CUDA GPU"]
fn sa_real_route_reaches_planted_ground_state() {
    let mut device = CudaDevice::open_with_nodes(0, KernelKind::Sa, 5000).unwrap();
    let edges: Vec<_> = (0..64)
        .flat_map(|u| (1..=10).map(move |d| (u, (u + d) % 64)))
        .collect();
    let graph = IsingGraph::new(
        vec![0.125_000_01; 64],
        vec![-1.000_000_1; edges.len()],
        edges,
    );
    let ground = energy(&[-1; 64], &graph);
    assert!(sample_one(&device, &graph, &params(), KernelKind::Sa).is_err());
    for global in [false, true] {
        device.sa_force_global = global;
        let reads = sample_one_real(&device, &graph, &params()).unwrap();
        assert_eq!(reads.len(), params().num_reads);
        assert!(reads.iter().any(|read| read.spins == vec![-1; 64]));
        assert!(reads
            .iter()
            .any(|read| (read.energy - ground).abs() < 1e-10));
    }
}

fn device() -> CudaDevice {
    CudaDevice::open_with_nodes(0, KernelKind::Msa, 50_000).unwrap()
}

fn params() -> SampleParams {
    SampleParams {
        num_reads: 128,
        num_sweeps: 4096,
        sweeps_per_beta: 4,
        seed: 17,
        ..SampleParams::default()
    }
}

fn weighted_graph(n: usize) -> IsingGraph {
    IsingGraph::new(
        (0..n)
            .map(|i| if i % 2 == 0 { 0.016 } else { -0.992 })
            .collect(),
        (0..n)
            .map(|i| if i % 2 == 0 { -0.976 } else { 0.032 })
            .collect(),
        (0..n).map(|i| (i, (i + 1) % n)).collect(),
    )
}

fn energy(spins: &[i8], graph: &IsingGraph) -> f64 {
    let mut result = 0.0;
    for (&h, &spin) in graph.h.iter().zip(spins) {
        result += h * f64::from(spin);
    }
    for (&j, &(u, v)) in graph.j.iter().zip(graph.edges.iter()) {
        result += j * f64::from(spins[u]) * f64::from(spins[v]);
    }
    result
}

#[test]
#[ignore = "requires a CUDA GPU"]
fn exact_milli_graph_ignores_float_path() {
    let device = device();
    let params = SampleParams {
        num_sweeps: 16,
        beta_range: Some((0.01, 0.1)),
        ..params()
    };
    for graph in [
        weighted_graph(12),
        IsingGraph::new(
            vec![0.0; 12],
            vec![-1.0; 12],
            (0..12).map(|i| (i, (i + 1) % 12)).collect(),
        ),
    ] {
        let exact = sample_one(&device, &graph, &params, KernelKind::Msa).unwrap();
        let real = sample_one_real(&device, &graph, &params).unwrap();
        assert_eq!(exact.len(), msa_device_reads(&device.limits));
        assert_eq!(real.len(), msa_device_reads(&device.limits));
        for (a, b) in exact.iter().zip(&real) {
            assert_eq!(a.spins, b.spins);
            assert!((b.energy - energy(&b.spins, &graph)).abs() < 1e-12);
        }
    }
}

#[test]
#[ignore = "requires a CUDA GPU"]
fn real_sampling_refuses_f32_beta_overflow() {
    let device = device();
    let graph = IsingGraph::new(vec![1.2e-38; 64], vec![], vec![]);
    let error = sample_one_real(&device, &graph, &params()).unwrap_err();
    let SampleError::Unsupported(message) = error else {
        panic!("expected unsupported beta range, got {error:?}");
    };
    assert!(message.contains("beta"), "{message}");
    assert!(message.contains("f32"), "{message}");
}

#[test]
#[ignore = "requires a CUDA GPU"]
fn real_bench_refuses_f32_beta_overflow() {
    let device = device();
    let graph = IsingGraph::new(vec![1.2e-38; 64], vec![], vec![]);
    let error = bench_many_real(&device, &graph, &params(), 1).unwrap_err();
    let SampleError::Unsupported(message) = error else {
        panic!("expected unsupported beta range, got {error:?}");
    };
    assert!(message.contains("beta"), "{message}");
    assert!(message.contains("f32"), "{message}");
}

#[cfg(feature = "long-tests")]
#[test]
#[ignore = "requires a CUDA GPU"]
fn weighted_int8_matches_int32() {
    weighted_int8_matches_int32_case(&params());
}

#[test]
#[ignore = "requires a CUDA GPU"]
fn weighted_int8_matches_int32_ci() {
    weighted_int8_matches_int32_case(&SampleParams {
        num_sweeps: 16,
        ..params()
    });
}

fn weighted_int8_matches_int32_case(params: &SampleParams) {
    let mut device = device();
    device.msa_shared_spins_cap = Some(4);
    // Cover both the single-pass and chunked weighted hot loops, with spill.
    for degree in [2, 22, 62] {
        let n = 64;
        let mut graph = weighted_graph(n);
        graph.edges = (0..n)
            .flat_map(|i| (1..=degree / 2).map(move |d| (i, (i + d) % n)))
            .collect::<Vec<_>>()
            .into();
        graph.j = (0..graph.edges.len())
            .map(|i| if i % 2 == 0 { 0.032 } else { -0.976 })
            .collect();
        assert_eq!(
            plan(KernelKind::Msa, &graph).unwrap().path,
            CoefficientPath::WeightedInt8
        );
        let (narrow, _) = bench_one(&device, &graph, params, KernelKind::Msa, None).unwrap();
        let (wide, _) =
            bench_one(&device, &graph, params, KernelKind::Msa, Some(MsaLane::I32)).unwrap();
        assert_eq!(
            narrow.iter().map(|r| &r.spins).collect::<Vec<_>>(),
            wide.iter().map(|r| &r.spins).collect::<Vec<_>>(),
            "degree {degree}"
        );
    }
}

#[test]
#[ignore = "requires a CUDA GPU"]
fn off_grid_graph_runs_on_f32() {
    let device = device();
    let graph = IsingGraph::new(
        vec![std::f64::consts::SQRT_2 / 10.0; 12],
        (0..12)
            .map(|i| {
                if i % 2 == 0 {
                    -std::f64::consts::PI
                } else {
                    std::f64::consts::SQRT_2
                }
            })
            .collect(),
        (0..12).map(|i| (i, (i + 1) % 12)).collect(),
    );
    assert!(sample_one(&device, &graph, &params(), KernelKind::Msa).is_err());
    let ground = (0_u32..1 << 12)
        .map(|bits| {
            let spins: Vec<i8> = (0..12)
                .map(|i| if bits & (1 << i) == 0 { 1 } else { -1 })
                .collect();
            energy(&spins, &graph)
        })
        .fold(f64::INFINITY, f64::min);
    let reads = sample_one_real(&device, &graph, &params()).unwrap();
    assert_eq!(reads.len(), msa_device_reads(&device.limits));
    assert!(reads
        .iter()
        .any(|r| (r.energy - ground).abs() <= 1e-4 * ground.abs().max(1.0)));
    for read in reads {
        let recomputed = energy(&read.spins, &graph);
        assert!((read.energy - recomputed).abs() <= 1e-4 * recomputed.abs().max(1.0));
    }
}

#[test]
#[ignore = "requires a CUDA GPU"]
fn real_chunked_fields_keep_fractional_couplings_with_spill() {
    real_chunked_fields_keep_fractional_couplings_with_spill_case(256);
}

#[cfg(feature = "long-tests")]
#[test]
#[ignore = "requires a CUDA GPU"]
fn real_chunked_fields_keep_fractional_couplings_with_spill_long() {
    real_chunked_fields_keep_fractional_couplings_with_spill_case(4096);
}

fn real_chunked_fields_keep_fractional_couplings_with_spill_case(sweeps: usize) {
    let mut device = device();
    device.msa_shared_spins_cap = Some(4);
    let nodes = 24;
    let edges: Vec<_> = (0..nodes)
        .flat_map(|u| (u + 1..nodes).map(move |v| (u, v)))
        .collect();
    let graph = IsingGraph::new(
        vec![std::f64::consts::PI / 100.0; nodes],
        vec![-std::f64::consts::SQRT_2 / 10.0; edges.len()],
        edges,
    );
    let ground = energy(&vec![-1; nodes], &graph);
    for num_reads in [64, 128]
        .into_iter()
        .filter(|&reads| reads <= msa_device_reads(&device.limits))
    {
        let params = SampleParams {
            num_reads,
            num_sweeps: sweeps,
            ..params()
        };
        let reads = sample_one_real(&device, &graph, &params).unwrap();
        assert_eq!(reads.len(), num_reads);
        assert!(reads
            .iter()
            .any(|r| (r.energy - ground).abs() < 1e-4 * ground.abs()));
    }
}

/// Pin repeatability, spill parity, same-word prefix parity, and independent
/// Boltzmann acceptance across lanes, replica words, and degrees on the
/// unified real-coefficient (`QUIP_MSA_COEF_F32`) sparse path.
#[test]
#[ignore = "requires a CUDA GPU"]
fn real_sparse_acceptance_matches_replica_oracle() {
    use quip_solver_core::BetaSchedule;
    use quip_solver_cuda::streaming::last_storage;
    use std::collections::HashSet;

    let mut device = device();
    let max_reads = msa_device_reads(&device.limits);
    if max_reads == 64 {
        eprintln!(
            "63/64 replica word crossing requires a 128-read device; running 63 and 64 reads"
        );
    }
    let p_exact = (-2.0 * (2.0 * f64::from(0.125_000_01_f32))).exp();
    for degree in [20, 22] {
        let edges: Vec<_> = (0..64)
            .flat_map(|node| (1..=degree / 2).map(move |d| (node, (node + d) % 64)))
            .collect();
        let graph = IsingGraph::new(vec![0.125_000_01_f64; 64], vec![0.0; edges.len()], edges);
        assert!(plan(KernelKind::Msa, &graph).is_err());
        for num_reads in [63, 64, 65, 128].into_iter().filter(|&r| r <= max_reads) {
            let mut shared_samples: Option<Vec<Vec<i8>>> = None;
            for cap in [None, Some(0)] {
                device.msa_shared_spins_cap = cap;
                let params = SampleParams {
                    num_reads,
                    num_sweeps: 3,
                    sweeps_per_beta: 1,
                    seed: 42,
                    schedule: BetaSchedule::Linear,
                    beta_range: Some((1_000_000.0, 2.0)),
                    ..SampleParams::default()
                };
                let mut repeated = Vec::new();
                for _ in 0..2 {
                    let reads = sample_one_real(&device, &graph, &params).unwrap();
                    assert_eq!(last_storage(&device), Some(Storage::Sparse));
                    assert_eq!(reads.len(), num_reads);
                    repeated.push(reads.into_iter().map(|read| read.spins).collect::<Vec<_>>());
                }
                let samples = &repeated[0];
                assert_eq!(
                    repeated[0], repeated[1],
                    "repeatability: degree={degree} cap={cap:?} reads={num_reads}"
                );
                if let Some(prev) = &shared_samples {
                    assert_eq!(
                        samples, prev,
                        "spill parity: degree={degree} cap={cap:?} reads={num_reads}"
                    );
                } else {
                    shared_samples = Some(samples.clone());
                }
                let uniq = samples.iter().collect::<HashSet<_>>().len();
                assert_eq!(
                    uniq, num_reads,
                    "distinct reads: degree={degree} cap={cap:?} reads={num_reads}"
                );
                let total_spins = (num_reads * 64) as f64;
                let pos_spins: usize = samples
                    .iter()
                    .map(|s| s.iter().filter(|&&v| v == 1).count())
                    .sum();
                let rate = pos_spins as f64 / total_spins;
                let tol = 5.0 * (p_exact * (1.0 - p_exact) / total_spins).sqrt();
                assert!(
                    (rate - p_exact).abs() < tol,
                    "acceptance rate: degree={degree} cap={cap:?} reads={num_reads} got {rate:.4} expected {p_exact:.4} (tol {tol:.4})"
                );
            }
        }
        // Within the same word count (63 vs 64, 65 vs 128), reads share an exact prefix.
        device.msa_shared_spins_cap = None;
        for (lo, hi) in [(63, 64), (65, 128)] {
            if hi > max_reads {
                continue;
            }
            let run = |r| {
                sample_one_real(
                    &device,
                    &graph,
                    &SampleParams {
                        num_reads: r,
                        num_sweeps: 3,
                        sweeps_per_beta: 1,
                        seed: 42,
                        schedule: BetaSchedule::Linear,
                        beta_range: Some((1_000_000.0, 2.0)),
                        ..SampleParams::default()
                    },
                )
                .unwrap()
                .into_iter()
                .map(|s| s.spins)
                .collect::<Vec<_>>()
            };
            let a = run(lo);
            let b = run(hi);
            assert_eq!(a[..lo], b[..lo], "prefix parity: degree={degree} {lo} vs {hi}");
        }
    }
    device.msa_shared_spins_cap = None;
}
