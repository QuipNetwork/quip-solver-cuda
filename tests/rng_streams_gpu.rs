//! MANDATORY TESTS. DO NOT DELETE, IGNORE, OR WEAKEN THEM.
//!
//! Every replica of the SA and MSA kernels and of the lease probe screen must
//! draw its own random numbers.
//! When replicas share a draw, two replicas in the same state make the same
//! move from then on and never separate: the reads of a job merge into a few
//! states. This defect has come back many times, in a new kernel path each
//! time (the CPU MSA, the weighted MSA lanes, QUI-2554, and the unit MSA
//! kernel and the screen, QUI-2590), because the other tests check ground states after a
//! cold anneal, and merged replicas still reach the ground state.
//!
//! These tests catch it. They run every kernel, storage, and coefficient path
//! at a fixed beta and compare the reads with the exact Boltzmann
//! distribution, seed by seed. If you remove or loosen them, the bug will be
//! reintroduced. A new kernel path gets a case here before it merges.
//! `tests/mandatory_tests.rs` fails when one of these tests is missing.
//!
//! `#[ignore]` only because they need a GPU: CI and `make test-gpu` run them.

#![allow(
    clippy::cast_precision_loss,
    reason = "read counts, seeds, and milli energies here stay far below 2^52"
)]

use quip_protocol::scoring::energy_milli;
use quip_solver_cuda::capacity::{msa_device_reads, Storage};
use quip_solver_cuda::coefficients::{plan, CoefficientPath};
use quip_solver_cuda::cuda_device::CudaDevice;
use quip_solver_cuda::streaming::sample_one_real_forced;
use quip_solver_cuda::{IsingGraph, KernelKind, SampleParams};
use serial_test::serial;
use std::collections::HashSet;
use std::f64::consts::{FRAC_1_SQRT_2, SQRT_2};
use std::sync::OnceLock;

fn device(kind: KernelKind) -> &'static CudaDevice {
    static SA: OnceLock<CudaDevice> = OnceLock::new();
    static MSA: OnceLock<CudaDevice> = OnceLock::new();
    let cell = match kind {
        KernelKind::Sa => &SA,
        KernelKind::Msa => &MSA,
        KernelKind::Gibbs => unreachable!("Gibbs is out of scope"),
    };
    cell.get_or_init(|| {
        CudaDevice::open_with_nodes(0, kind, 5000).unwrap_or_else(|e| panic!("CUDA device 0: {e}"))
    })
}

/// Ring of `n` spins: field `scale` on spin 0, coupling `scale` on each edge.
fn ring(n: usize, scale: f64) -> IsingGraph {
    let mut h = vec![0.0; n];
    h[0] = scale;
    let edges = (0..n).map(|i| (i, (i + 1) % n)).collect();
    IsingGraph::new(h, vec![scale; n], edges)
}

/// Unit couplings, whole-step weights, and real coefficients. Each selects
/// another coefficient path of the kernel.
const SCALES: [f64; 3] = [1.0, 3.0, 0.25];

/// Storage and the read counts to test on it: one word, a partial word, and
/// the most reads the storage takes.
fn cases(kind: KernelKind) -> Vec<(Storage, Vec<usize>)> {
    match kind {
        KernelKind::Sa => vec![
            (Storage::Sparse, vec![64, 255, 256]),
            (Storage::Dense, vec![64, 255, 256]),
        ],
        KernelKind::Msa => {
            let dense = msa_device_reads(&device(kind).limits);
            vec![
                (Storage::Sparse, vec![64, 65, 1024]),
                (Storage::Dense, vec![64, 65, dense]),
            ]
        }
        KernelKind::Gibbs => unreachable!("Gibbs is out of scope"),
    }
}

fn spins(
    kind: KernelKind,
    graph: &IsingGraph,
    params: &SampleParams,
    storage: Storage,
) -> Vec<Vec<i8>> {
    sample_one_real_forced(device(kind), graph, params, storage)
        .unwrap_or_else(|e| panic!("{kind:?} {storage:?}: {e}"))
        .into_iter()
        .map(|r| r.spins)
        .collect()
}

/// A short, hot anneal: reads stay close to their random initial state.
fn hot(num_reads: usize, seed: u64) -> SampleParams {
    SampleParams {
        num_reads,
        num_sweeps: 8,
        beta_range: Some((0.01, 0.02)),
        seed,
        ..SampleParams::default()
    }
}

fn assert_reads_of_one_job_are_distinct_when_hot(kind: KernelKind) {
    for (storage, counts) in cases(kind) {
        for scale in SCALES {
            let graph = ring(64, scale);
            for num_reads in &counts {
                let reads = spins(kind, &graph, &hot(*num_reads, 11), storage);
                assert_eq!(reads.len(), *num_reads);
                let distinct = reads.iter().collect::<HashSet<_>>().len();
                assert_eq!(
                    distinct, *num_reads,
                    "{kind:?} {storage:?} scale {scale} at {num_reads} reads"
                );
            }
        }
    }
}

/// Two threads with one stream give two equal reads. On a 64-spin ring after
/// eight hot sweeps, two independent reads agree with probability near 2^-64.
/// MANDATORY: see the module comment.
#[test]
#[serial]
#[ignore = "requires CUDA GPU; run with make test-gpu"]
fn sa_reads_of_one_job_are_distinct_when_hot() {
    assert_reads_of_one_job_are_distinct_when_hot(KernelKind::Sa);
}

/// MANDATORY: see the module comment.
#[test]
#[serial]
#[ignore = "requires CUDA GPU; run with make test-gpu"]
fn msa_reads_of_one_job_are_distinct_when_hot() {
    assert_reads_of_one_job_are_distinct_when_hot(KernelKind::Msa);
}

/// Jobs of one stream with the same model and the same seed run in other
/// slots. No read of one job may equal a read of another.
fn assert_slots_of_one_seed_get_distinct_reads(kind: KernelKind) {
    use quip_solver_core::{CancelToken, StreamJob, StreamOutcome, StreamResult};
    use quip_solver_cuda::nvml_gov::UtilGovernor;
    use quip_solver_cuda::streaming::{run_stream, StallConfig};
    use tokio::sync::mpsc::channel;

    const JOBS: usize = 12;
    for scale in [1.0, 3.0] {
        let graph = ring(64, scale);
        let (job_tx, job_rx) = channel::<StreamJob>(JOBS);
        let (res_tx, mut res_rx) = channel::<StreamResult>(JOBS);
        for id in 0..JOBS {
            job_tx
                .try_send(StreamJob {
                    job_id: vec![u8::try_from(id).unwrap()],
                    graph: graph.clone(),
                    params: hot(64, 5),
                    watermark: None,
                })
                .unwrap();
        }
        drop(job_tx);
        let driver = std::thread::spawn(move || {
            let device = device(kind);
            let gov = UtilGovernor::start(&device.pci_bus_id, 90, false);
            run_stream(
                device,
                kind,
                job_rx,
                res_tx,
                CancelToken::default(),
                &gov,
                StallConfig::default(),
            );
        });
        let mut owner = std::collections::HashMap::new();
        let mut jobs = 0;
        while let Some(result) = res_rx.blocking_recv() {
            let id = result.job_id[0];
            let StreamOutcome::Completed(reads) = result.outcome else {
                panic!("{kind:?} job {id} was cancelled");
            };
            jobs += 1;
            for read in reads.expect("stream solves") {
                if let Some(other) = owner.insert(read.spins, id) {
                    assert_eq!(
                        other, id,
                        "{kind:?} scale {scale}: jobs {other} and {id} share a read"
                    );
                }
            }
        }
        driver.join().expect("stream driver exits");
        assert_eq!(jobs, JOBS, "{kind:?}: every job must report");
    }
}

/// MANDATORY: see the module comment.
#[test]
#[serial]
#[ignore = "requires CUDA GPU; run with make test-gpu"]
fn sa_slots_of_one_seed_get_distinct_reads() {
    assert_slots_of_one_seed_get_distinct_reads(KernelKind::Sa);
}

/// MANDATORY: see the module comment.
#[test]
#[serial]
#[ignore = "requires CUDA GPU; run with make test-gpu"]
fn msa_slots_of_one_seed_get_distinct_reads() {
    assert_slots_of_one_seed_get_distinct_reads(KernelKind::Msa);
}

/// Exact probability of the ground states of `graph` at inverse temperature
/// `beta`, by enumeration of every state, and the ground energy in milli.
fn ground_probability(graph: &IsingGraph, beta: f64) -> (f64, i64) {
    let n = graph.h.len();
    let energies: Vec<i64> = (0u32..(1 << n))
        .map(|bits| {
            let s: Vec<i8> = (0..n)
                .map(|i| if bits >> i & 1 == 1 { 1 } else { -1 })
                .collect();
            energy_milli(&s, &graph.h, &graph.j, &graph.edges)
        })
        .collect();
    let ground = *energies.iter().min().unwrap();
    let weight = |e: i64| (-beta * (e - ground) as f64 / 1000.0).exp();
    let z: f64 = energies.iter().map(|&e| weight(e)).sum();
    let at_ground = energies.iter().filter(|&&e| e == ground).count() as f64;
    (at_ground / z, ground)
}

/// One ring of four spins for each coefficient path, with a beta that keeps
/// the ground share well inside (0, 1). `path` is the plan of exact models;
/// `None` marks the real-coefficient model, which `plan` refuses and the
/// session runs at f32.
struct PathCase {
    name: &'static str,
    graph: IsingGraph,
    beta: f64,
    path: Option<CoefficientPath>,
}

fn ring4(h0: f64, j: [f64; 4]) -> IsingGraph {
    IsingGraph::new(
        vec![h0, 0.0, 0.0, 0.0],
        j.to_vec(),
        vec![(0, 1), (1, 2), (2, 3), (3, 0)],
    )
}

fn path_cases(kind: KernelKind) -> Vec<PathCase> {
    let msa = kind == KernelKind::Msa;
    vec![
        PathCase {
            name: "unit",
            graph: ring4(1.0, [1.0; 4]),
            beta: 0.5,
            path: Some(CoefficientPath::Int8),
        },
        PathCase {
            name: "int8 weights",
            graph: ring4(1.0, [1.0, 2.0, 1.0, 2.0]),
            beta: 0.3,
            path: Some(if msa {
                CoefficientPath::WeightedInt8
            } else {
                CoefficientPath::Int8
            }),
        },
        PathCase {
            name: "wide weights",
            graph: ring4(1.0, [130.0, 200.0, 130.0, 200.0]),
            beta: 0.004,
            path: Some(CoefficientPath::Wide),
        },
        PathCase {
            name: "real",
            graph: ring4(FRAC_1_SQRT_2, [0.618_034_1, SQRT_2, 0.618_034_1, SQRT_2]),
            beta: 0.5,
            path: None,
        },
    ]
}

/// A ring of four spins at one fixed beta for 256 sweeps reaches its
/// Boltzmann distribution. Two checks, on every path and storage:
///
/// - The share of all reads at the ground state matches the exact share
///   within four standard deviations. A biased draw moves it.
/// - The share of each seed's reads matches within six standard deviations
///   of that seed's read count. Merged replicas move as one, so a seed's
///   share goes to 0 or 1: this is the collapse check.
///
/// The skipped node of a sweep and the 15/16 rule for flips that keep the
/// energy both keep the distribution, so they do not move the share.
fn assert_ring_matches_boltzmann_at_fixed_beta(kind: KernelKind) {
    const SEEDS: u64 = 8;
    let mut misses = Vec::new();
    for case in path_cases(kind) {
        match case.path {
            Some(path) => assert_eq!(
                plan(kind, &case.graph).expect("exact model plans").path,
                path,
                "{kind:?} {}: the case no longer reaches its path",
                case.name
            ),
            None => assert!(plan(kind, &case.graph).is_err(), "{}", case.name),
        }
        let (p, ground) = ground_probability(&case.graph, case.beta);
        assert!((0.05..0.95).contains(&p), "{}: ground share {p}", case.name);
        for (storage, counts) in cases(kind) {
            let num_reads = *counts.last().unwrap();
            let mut hits = 0usize;
            let mut distinct = 0usize;
            let mut worst_seed = 0.0f64;
            for seed in 0..SEEDS {
                let params = SampleParams {
                    num_reads,
                    num_sweeps: 256,
                    sweeps_per_beta: 4,
                    beta_range: Some((case.beta, case.beta)),
                    seed,
                    ..SampleParams::default()
                };
                let reads = spins(kind, &case.graph, &params, storage);
                distinct += reads.iter().collect::<HashSet<_>>().len();
                let seed_hits = reads
                    .iter()
                    .filter(|s| {
                        energy_milli(s, &case.graph.h, &case.graph.j, &case.graph.edges) == ground
                    })
                    .count();
                hits += seed_hits;
                worst_seed = worst_seed.max((seed_hits as f64 / num_reads as f64 - p).abs());
            }
            let total = num_reads as f64 * SEEDS as f64;
            let share = hits as f64 / total;
            let tolerance = 4.0 * (p * (1.0 - p) / total).sqrt();
            let seed_tolerance = 6.0 * (p * (1.0 - p) / num_reads as f64).sqrt();
            let line = format!(
                "{kind:?} {storage:?} {}: share {share:.4} (tolerance {tolerance:.4}), worst seed off by {worst_seed:.4} (tolerance {seed_tolerance:.4}), Boltzmann {p:.4}, distinct states per seed {:.1}",
                case.name,
                distinct as f64 / SEEDS as f64
            );
            eprintln!("{line}");
            if (share - p).abs() >= tolerance || worst_seed >= seed_tolerance {
                misses.push(line);
            }
        }
    }
    assert!(
        misses.is_empty(),
        "replicas do not sample independently:\n{}",
        misses.join("\n")
    );
}

/// MANDATORY: see the module comment.
#[test]
#[serial]
#[ignore = "requires CUDA GPU; run with make test-gpu"]
fn sa_ring_matches_boltzmann_at_fixed_beta() {
    assert_ring_matches_boltzmann_at_fixed_beta(KernelKind::Sa);
}

/// MANDATORY: see the module comment.
#[test]
#[serial]
#[ignore = "requires CUDA GPU; run with make test-gpu"]
fn msa_ring_matches_boltzmann_at_fixed_beta() {
    assert_ring_matches_boltzmann_at_fixed_beta(KernelKind::Msa);
}

/// The lease probe screen on a ring of four spins at one fixed beta. Every
/// group anneals 32 reads of one nonce. Two checks:
///
/// - The share of all reads at the ground state matches the exact share
///   within four standard deviations.
/// - The ground counts of the groups spread as a binomial does. Merged reads
///   move in clusters, so the spread grows by about the cluster size: the
///   dispersion statistic is near 1 for independent reads and far above it
///   for merged ones (QUI-2590: 32 with the shared threshold row, every group
///   in one state).
///
/// MANDATORY: see the module comment.
#[test]
#[serial]
#[ignore = "requires CUDA GPU; run with make test-gpu"]
fn screen_ring_matches_boltzmann_at_fixed_beta() {
    use quip_solver_core::TopologyView;
    use quip_solver_cuda::screen::{Screen, ScreenDomain, ScreenParams};

    const BETA: f32 = 0.3;
    const SEEDS: u32 = 8;
    let wire = quip_proto::v1::Topology {
        nodes: vec![0, 1, 2, 3],
        edges: Some(quip_proto::v1::EdgeList {
            u: vec![0, 1, 2, 3],
            v: vec![1, 2, 3, 0],
        }),
        allowed_h_milli: vec![0],
        allowed_j_milli: vec![-1000, 1000],
        ..Default::default()
    };
    let topo = TopologyView::from_proto(&wire).unwrap();
    let edges = topo.edges.clone();
    let params = ScreenParams {
        reads_log2: 5,
        sweeps: 256,
        ..ScreenParams::default()
    };
    let device = device(KernelKind::Msa);
    let shape = ScreenDomain::check(device, &topo, params).unwrap();
    let screen = Screen::open_at_beta(device, shape, BETA).unwrap();
    let groups = device.max_sms;
    let nonces = vec![[0x5a; 32]; groups];
    let mut counts = Vec::new();
    let mut p = None;
    let mut first_signs = None;
    for seed in 0..SEEDS {
        let debug = screen.run_debug(&nonces, seed).unwrap();
        // One nonce: every group draws the same couplings, so lane 0 of
        // group 0 gives the signs. A set bit marks a bond that two equal
        // spins satisfy, and the energy is nnz - 2 * (satisfied bonds).
        let signs: Vec<u32> = debug.masks[..edges.len()].iter().map(|m| m & 1).collect();
        assert_eq!(
            *first_signs.get_or_insert_with(|| signs.clone()),
            signs,
            "the couplings changed"
        );
        let energies: Vec<i32> = (0u32..16)
            .map(|b| {
                let satisfied: u32 = edges
                    .iter()
                    .zip(&signs)
                    .map(|(&(u, v), c)| c ^ (b >> u & 1) ^ (b >> v & 1))
                    .sum();
                4 - 2 * i32::try_from(satisfied).unwrap()
            })
            .collect();
        let ground = *energies.iter().min().unwrap();
        let weight = |e: i32| (-f64::from(BETA) * f64::from(e - ground)).exp();
        let z: f64 = energies.iter().map(|&e| weight(e)).sum();
        let exact = energies.iter().filter(|&&e| e == ground).count() as f64 / z;
        p = Some(exact);
        for lanes in debug.lanes.chunks_exact(32) {
            counts.push(lanes.iter().filter(|&&e| e == ground).count());
        }
    }
    let p = p.unwrap();
    assert!((0.05..0.95).contains(&p), "ground share {p}");
    let total = (counts.len() * 32) as f64;
    let share = counts.iter().sum::<usize>() as f64 / total;
    let tolerance = 4.0 * (p * (1.0 - p) / total).sqrt();
    let variance = 32.0 * p * (1.0 - p);
    let dispersion = counts
        .iter()
        .map(|&k| (k as f64 - 32.0 * p).powi(2) / variance)
        .sum::<f64>()
        / counts.len() as f64;
    eprintln!(
        "screen: share {share:.4} (tolerance {tolerance:.4}), Boltzmann {p:.4}, dispersion {dispersion:.3} over {} groups",
        counts.len()
    );
    assert!(
        (share - p).abs() < tolerance,
        "screen ground share {share:.4}, Boltzmann {p:.4}"
    );
    // The statistic has mean 1 and standard deviation sqrt(2 / groups),
    // about 0.07 at 384 groups: 1.5 is seven standard deviations.
    assert!(
        dispersion < 1.5,
        "screen reads of a nonce merge: dispersion {dispersion:.3}"
    );
}
