//! Dense MSA correctness and cancellation on a real GPU.

use quip_solver_core::{CancelToken, StreamJob, StreamOutcome, StreamResult};
use quip_solver_cuda::capacity::{msa_device_reads, Precision, Storage};
use quip_solver_cuda::coefficients::{self, CoefficientPath};
use quip_solver_cuda::cuda_device::CudaDevice;
use quip_solver_cuda::nvml_gov::UtilGovernor;
use quip_solver_cuda::streaming::{last_storage, run_stream, sample_one_real_forced};
use quip_solver_cuda::{IsingGraph, KernelKind, SampleParams};
use serial_test::serial;
use std::time::{Duration, Instant};
use tokio::sync::mpsc::channel;

fn sk(n: usize, mut seed: u64) -> IsingGraph {
    let mut edges = Vec::with_capacity(n * (n - 1) / 2);
    let mut j = Vec::with_capacity(edges.capacity());
    for u in 0..n {
        for v in u + 1..n {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            edges.push((u, v));
            j.push(if seed & 1 == 0 { -1.0 } else { 1.0 });
        }
    }
    IsingGraph::new(vec![0.0; n], j, edges)
}

fn open() -> CudaDevice {
    CudaDevice::open_with_nodes(0, KernelKind::Msa, 8_000).unwrap()
}

fn sample_one_real(
    device: &CudaDevice,
    graph: &IsingGraph,
    params: &SampleParams,
) -> Result<quip_solver_cuda::SampleSet, quip_solver_cuda::sampler::SampleError> {
    sample_one_real_forced(device, graph, params, Storage::Dense)
}

fn sample_one(
    device: &CudaDevice,
    graph: &IsingGraph,
    params: &SampleParams,
    kernel: KernelKind,
) -> Result<Vec<quip_solver_cuda::SamplerResult>, quip_solver_cuda::sampler::SampleError> {
    assert_eq!(kernel, KernelKind::Msa);
    Ok(sample_one_real(device, graph, params)?
        .into_iter()
        .map(|read| quip_solver_cuda::SamplerResult {
            energy_milli: quip_protocol::scoring::energy_milli(
                &read.spins,
                &graph.h,
                &graph.j,
                &graph.edges,
            ),
            spins: read.spins,
        })
        .collect())
}

fn params(device: &CudaDevice, sweeps: usize) -> SampleParams {
    SampleParams {
        num_reads: msa_device_reads(&device.limits),
        num_sweeps: sweeps,
        sweeps_per_beta: (sweeps / 64).max(1),
        seed: 42,
        ..SampleParams::default()
    }
}

// Gray-code enumeration updates the host energy after exactly one spin flip.
// The independent host scorer checks both the starting point and the minimum.
fn ground_energy(graph: &IsingGraph) -> i64 {
    let n = graph.num_nodes();
    let mut spins = vec![1i8; n];
    let mut energy = quip_protocol::scoring::energy_milli(&spins, &graph.h, &graph.j, &graph.edges);
    let mut best = energy;
    let mut best_spins = spins.clone();
    for step in 1usize..1 << n {
        let node = step.trailing_zeros() as usize;
        let mut field = coefficients::to_milli(graph.h[node]).unwrap();
        for (&(u, v), &j) in graph.edges.iter().zip(&graph.j) {
            let coef = coefficients::to_milli(j).unwrap();
            if u == node {
                field += coef * i64::from(spins[v]);
            }
            if v == node {
                field += coef * i64::from(spins[u]);
            }
        }
        energy -= 2 * i64::from(spins[node]) * field;
        spins[node] = -spins[node];
        if energy < best {
            best = energy;
            best_spins.clone_from(&spins);
        }
    }
    assert_eq!(
        best,
        quip_protocol::scoring::energy_milli(&best_spins, &graph.h, &graph.j, &graph.edges)
    );
    best
}

#[cfg(feature = "long-tests")]
#[test]
#[serial]
#[ignore = "requires a CUDA GPU"]
fn dense_unit_finds_brute_force_ground_state() {
    unit_ground_states(20, 10);
}

#[test]
#[serial]
#[ignore = "requires a CUDA GPU"]
fn dense_unit_finds_brute_force_ground_state_ci() {
    unit_ground_states(16, 2);
}

fn unit_ground_states(nodes: usize, seeds: u64) {
    let device = open();
    for seed in 1..=seeds {
        let graph = sk(nodes, seed);
        let ground = ground_energy(&graph);
        let reads = sample_one(&device, &graph, &params(&device, 4_096), KernelKind::Msa).unwrap();
        assert_eq!(reads.len(), msa_device_reads(&device.limits));
        assert_eq!(
            reads.iter().map(|r| r.energy_milli).min(),
            Some(ground),
            "SK seed {seed}"
        );
    }
}

#[test]
#[serial]
#[ignore = "requires a CUDA GPU"]
fn dense_energies_match_host() {
    let device = open();
    let mut graph = sk(500, 99);
    // Exercise both nonzero field signs as well as zero fields.
    for (i, h) in graph.h.iter_mut().enumerate() {
        *h = match i % 3 {
            0 => -1.0,
            1 => 0.0,
            _ => 1.0,
        };
    }
    let reads = sample_one(&device, &graph, &params(&device, 64), KernelKind::Msa).unwrap();
    assert_eq!(reads.len(), msa_device_reads(&device.limits));
    for read in reads {
        assert_eq!(read.spins.len(), 500);
        assert!(read.spins.iter().all(|s| *s == -1 || *s == 1));
        assert_eq!(
            read.energy_milli,
            quip_protocol::scoring::energy_milli(&read.spins, &graph.h, &graph.j, &graph.edges)
        );
    }
}

#[test]
#[serial]
#[ignore = "requires a CUDA GPU"]
fn dense_seed_is_deterministic() {
    let device = open();
    let graph = sk(100, 9);
    let num_reads = msa_device_reads(&device.limits);
    for count in [1, num_reads / 2, num_reads / 2 + 1, num_reads] {
        let mut p = params(&device, 64);
        p.num_reads = count;
        let a = sample_one(&device, &graph, &p, KernelKind::Msa).unwrap();
        let b = sample_one(&device, &graph, &p, KernelKind::Msa).unwrap();
        assert_eq!(a.len(), count);
        assert_eq!(
            a.iter().map(|r| &r.spins).collect::<Vec<_>>(),
            b.iter().map(|r| &r.spins).collect::<Vec<_>>()
        );
    }
}

#[test]
#[serial]
#[ignore = "requires a CUDA GPU"]
fn dense_cancel_aborts() {
    let device = open();
    let graph = sk(4_000, 17);
    let gov = UtilGovernor::start(&device.pci_bus_id, 100, false);
    let cancel = CancelToken::default();
    let (job_tx, job_rx) = channel::<StreamJob>(4);
    let (res_tx, mut res_rx) = channel::<StreamResult>(4);
    std::thread::scope(|s| {
        let driver_cancel = cancel.clone();
        let device_ref = &device;
        let gov_ref = &gov;
        s.spawn(move || {
            run_stream(
                device_ref,
                KernelKind::Msa,
                job_rx,
                res_tx,
                driver_cancel,
                gov_ref,
                quip_solver_cuda::streaming::StallConfig::default(),
            );
        });
        job_tx
            .blocking_send(StreamJob {
                job_id: vec![1],
                graph: graph.clone(),
                params: params(&device, 20_000_000),
                watermark: Some(1),
            })
            .unwrap();
        // A timed channel wait lets the driver upload and start the long model.
        let (_settle_tx, settle_rx) = std::sync::mpsc::channel::<()>();
        assert!(settle_rx.recv_timeout(Duration::from_secs(2)).is_err());
        let at = Instant::now();
        cancel.cancel_through(1);
        job_tx
            .blocking_send(StreamJob {
                job_id: vec![2],
                graph,
                params: params(&device, 1),
                watermark: Some(2),
            })
            .unwrap();
        drop(job_tx);
        let mut cancelled = false;
        let mut completed = false;
        while let Some(result) = res_rx.blocking_recv() {
            match result.job_id[0] {
                1 => {
                    assert!(matches!(result.outcome, StreamOutcome::Cancelled));
                    assert!(at.elapsed() < Duration::from_secs(30));
                    cancelled = true;
                }
                2 => {
                    let StreamOutcome::Completed(Ok(reads)) = result.outcome else {
                        panic!("next session did not complete");
                    };
                    assert_eq!(reads.len(), msa_device_reads(&device.limits));
                    completed = true;
                }
                _ => panic!("unexpected job"),
            }
        }
        assert!(cancelled && completed);
    });
}

#[test]
#[serial]
#[ignore = "requires a CUDA GPU"]
fn dense_stream_rotates_slots_with_distinct_matrices() {
    let device = open();
    let n = 65usize;
    let total = device.max_sms * 3 + 1;
    let graph = sk(n, 31);
    let gov = UtilGovernor::start(&device.pci_bus_id, 100, false);
    let (job_tx, job_rx) = channel::<StreamJob>(total);
    let (res_tx, mut res_rx) = channel::<StreamResult>(total);
    for id in 0..total {
        let mut model = graph.clone();
        model.j.fill(if id % 2 == 0 { -1.0 } else { 1.0 });
        job_tx
            .blocking_send(StreamJob {
                job_id: id.to_le_bytes().to_vec(),
                graph: model,
                params: params(&device, 64),
                watermark: Some(1),
            })
            .unwrap();
    }
    drop(job_tx);
    run_stream(
        &device,
        KernelKind::Msa,
        job_rx,
        res_tx,
        CancelToken::default(),
        &gov,
        quip_solver_cuda::streaming::StallConfig::default(),
    );
    let mut seen = vec![false; total];
    while let Some(result) = res_rx.blocking_recv() {
        let id = usize::from_le_bytes(result.job_id.try_into().unwrap());
        assert!(!seen[id]);
        seen[id] = true;
        let StreamOutcome::Completed(Ok(reads)) = result.outcome else {
            panic!("slot job failed");
        };
        let ground = if id % 2 == 0 { -2_080_000 } else { -32_000 };
        assert_eq!(reads.len(), msa_device_reads(&device.limits));
        assert_eq!(
            reads.iter().map(|r| r.energy_milli).min(),
            Some(ground),
            "slot job {id}"
        );
    }
    assert!(seen.into_iter().all(|v| v));
}

#[test]
#[serial]
#[ignore = "requires a CUDA GPU"]
fn dense_masks_absent_edges_and_constant_diagonal() {
    let device = open();
    let mut h: Vec<f64> = (0..65)
        .map(|i| match i % 3 {
            0 => -1.0,
            1 => 0.0,
            _ => 1.0,
        })
        .collect();
    h[0] = 1.0;
    let graph = IsingGraph::new(h, vec![1.0], vec![(0, 0)]);
    let mut p = params(&device, 1);
    p.beta_range = Some((20.0, 20.0));
    let reads = sample_one(&device, &graph, &p, KernelKind::Msa).unwrap();
    assert_eq!(reads.len(), p.num_reads);
    // 43 nonzero fields contribute -43. The diagonal adds the constant +1.
    for read in reads {
        assert_eq!(read.energy_milli, -42_000);
        assert_eq!(read.spins[0], -1);
    }
}

fn random(seed: &mut u64) -> u64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    *seed
}

fn weighted_graph(n: usize, mut seed: u64, path: CoefficientPath) -> IsingGraph {
    let mut coefficient = || match path {
        CoefficientPath::WeightedInt8 => {
            f64::from(i32::try_from(random(&mut seed) % 255).unwrap() - 127)
        }
        CoefficientPath::Wide => {
            f64::from(i32::try_from(random(&mut seed) % 2001).unwrap() - 1000) / 1000.0
        }
        CoefficientPath::Float32 => {
            // Box-Muller with open-interval uniforms, without a new dependency.
            let u = (f64::from(u32::try_from(random(&mut seed) >> 32).unwrap()) + 0.5)
                / 4_294_967_296.0;
            let v = (f64::from(u32::try_from(random(&mut seed) >> 32).unwrap()) + 0.5)
                / 4_294_967_296.0;
            (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
        }
        CoefficientPath::Int8 => unreachable!(),
    };
    let h = (0..n).map(|_| coefficient()).collect();
    let mut edges = Vec::new();
    let mut j = Vec::new();
    for u in 0..n {
        for v in u + 1..n {
            edges.push((u, v));
            j.push(coefficient());
        }
    }
    let graph = IsingGraph::new(h, j, edges);
    if path != CoefficientPath::Float32 {
        assert_eq!(
            coefficients::plan(KernelKind::Msa, &graph).unwrap().path,
            path
        );
    }
    graph
}

fn host_real_energy(spins: &[i8], graph: &IsingGraph) -> f64 {
    let fields: f64 = graph
        .h
        .iter()
        .zip(spins)
        .map(|(h, s)| h * f64::from(*s))
        .sum();
    fields
        + graph
            .edges
            .iter()
            .zip(&graph.j)
            .map(|(&(u, v), j)| j * f64::from(spins[u]) * f64::from(spins[v]))
            .sum::<f64>()
}

fn ground_real_energy(graph: &IsingGraph) -> f64 {
    let n = graph.num_nodes();
    let mut spins = vec![1i8; n];
    let mut energy = host_real_energy(&spins, graph);
    let mut best = energy;
    let mut best_spins = spins.clone();
    for step in 1usize..1 << n {
        let node = step.trailing_zeros() as usize;
        let mut field = graph.h[node];
        for (&(u, v), &j) in graph.edges.iter().zip(&graph.j) {
            if u == node {
                field += j * f64::from(spins[v]);
            }
            if v == node {
                field += j * f64::from(spins[u]);
            }
        }
        energy -= 2.0 * f64::from(spins[node]) * field;
        spins[node] = -spins[node];
        if energy < best {
            best = energy;
            best_spins.clone_from(&spins);
        }
    }
    let scored = host_real_energy(&best_spins, graph);
    assert!((scored - best).abs() < 1e-6);
    scored
}

fn weighted_ground_states(path: CoefficientPath, nodes: usize, seeds: u64) {
    let device = open();
    for seed in 1..=seeds {
        let graph = weighted_graph(nodes, seed, path);
        if path == CoefficientPath::Float32 {
            let ground = ground_real_energy(&graph);
            let reads = sample_one_real(&device, &graph, &params(&device, 4_096)).unwrap();
            assert_eq!(reads.len(), msa_device_reads(&device.limits));
            let best = reads.iter().map(|r| r.energy).fold(f64::INFINITY, f64::min);
            assert!(
                (best - ground).abs() <= 1e-4 * ground.abs(),
                "seed {seed}: {best} != {ground}"
            );
        } else {
            let ground = ground_energy(&graph);
            let reads =
                sample_one(&device, &graph, &params(&device, 4_096), KernelKind::Msa).unwrap();
            assert_eq!(reads.len(), msa_device_reads(&device.limits));
            assert_eq!(
                reads.iter().map(|r| r.energy_milli).min(),
                Some(ground),
                "seed {seed}"
            );
        }
    }
}

#[cfg(feature = "long-tests")]
#[test]
#[serial]
#[ignore = "requires a CUDA GPU"]
fn dense_int8_finds_brute_force_ground_state() {
    weighted_ground_states(CoefficientPath::WeightedInt8, 20, 10);
}

#[cfg(feature = "long-tests")]
#[test]
#[serial]
#[ignore = "requires a CUDA GPU"]
fn dense_i32_finds_brute_force_ground_state() {
    weighted_ground_states(CoefficientPath::Wide, 20, 10);
}

#[test]
#[serial]
#[ignore = "requires a CUDA GPU"]
fn dense_f32_real_finds_brute_force_ground_state() {
    weighted_ground_states(CoefficientPath::Float32, 20, 10);
}

fn check_weighted_energies(device: &CudaDevice, graph: &IsingGraph, storage: Storage) {
    let reads = sample_one_real_forced(device, graph, &params(device, 64), storage).unwrap();
    assert_eq!(reads.len(), msa_device_reads(&device.limits));
    for read in reads {
        assert_eq!(read.spins.len(), graph.num_nodes());
        assert!(read.spins.iter().all(|&s| s == -1 || s == 1));
        assert!((read.energy - host_real_energy(&read.spins, graph)).abs() < 1e-8);
    }
}

#[test]
#[serial]
#[ignore = "requires a CUDA GPU"]
fn dense_weighted_energies_match_host() {
    let device = open();
    for path in [
        CoefficientPath::WeightedInt8,
        CoefficientPath::Wide,
        CoefficientPath::Float32,
    ] {
        check_weighted_energies(&device, &weighted_graph(500, 99, path), Storage::Dense);
    }
}

#[test]
#[serial]
#[ignore = "requires a CUDA GPU"]
fn dense_and_sparse_weighted_energies_match_host() {
    let sparse = CudaDevice::open_with_nodes(0, KernelKind::Msa, 500).unwrap();
    let dense = open();
    for path in [
        CoefficientPath::WeightedInt8,
        CoefficientPath::Wide,
        CoefficientPath::Float32,
    ] {
        let graph = weighted_graph(20, 99, path);
        check_weighted_energies(&sparse, &graph, Storage::Sparse);
        check_weighted_energies(&dense, &graph, Storage::Dense);
    }
}

#[test]
#[serial]
#[ignore = "requires a CUDA GPU"]
fn dense_weighted_planted_mattis_multi_tile() {
    dense_weighted_planted_mattis_multi_tile_case(64);
}

#[cfg(feature = "long-tests")]
#[test]
#[serial]
#[ignore = "requires a CUDA GPU"]
fn dense_weighted_planted_mattis_multi_tile_long() {
    dense_weighted_planted_mattis_multi_tile_case(1024);
}

fn dense_weighted_planted_mattis_multi_tile_case(sweeps: usize) {
    let device = open();
    let n = 600;
    for precision in [Precision::Int8, Precision::Int32, Precision::Float32] {
        let mut seed = 0x1234_5678_9abc_def0;
        let xi: Vec<i8> = (0..n)
            .map(|_| if random(&mut seed) & 1 == 0 { -1 } else { 1 })
            .collect();
        let mut edges = Vec::with_capacity(n * (n - 1) / 2);
        let mut j = Vec::with_capacity(edges.capacity());
        for u in 0..n {
            for v in u + 1..n {
                let draw = random(&mut seed);
                let magnitude = match precision {
                    Precision::Int8 => f64::from(u32::try_from(draw % 127 + 1).unwrap()),
                    Precision::Int32 => f64::from(u32::try_from(draw % 1000 + 1).unwrap()) / 1000.0,
                    Precision::Float32 => {
                        0.5 + f64::from(u32::try_from(draw >> 32).unwrap()) / 4_294_967_296.0
                    }
                    Precision::Binary => unreachable!(),
                };
                edges.push((u, v));
                // E = sum J_ij s_i s_j, so every planted bond contributes -w.
                j.push(-magnitude * f64::from(xi[u]) * f64::from(xi[v]));
            }
        }
        let graph = IsingGraph::new(vec![0.0; n], j, edges);
        if precision != Precision::Float32 {
            let plan = coefficients::plan(KernelKind::Msa, &graph).unwrap();
            assert_eq!(Precision::from_plan(plan, false), precision);
        }
        let reads =
            sample_one_real_forced(&device, &graph, &params(&device, sweeps), Storage::Dense)
                .unwrap();
        assert_eq!(last_storage(&device), Some(Storage::Dense));
        if precision == Precision::Float32 {
            let ground = -graph.j.iter().map(|v| v.abs()).sum::<f64>();
            assert!(
                reads
                    .iter()
                    .any(|r| (r.energy - ground).abs() <= ground.abs() * 1e-6),
                "{precision:?}: planted ground {ground}"
            );
        } else {
            let ground = -graph
                .j
                .iter()
                .map(|&v| coefficients::to_milli(v).unwrap().abs())
                .sum::<i64>();
            assert!(
                reads.iter().any(|r| quip_protocol::scoring::energy_milli(
                    &r.spins,
                    &graph.h,
                    &graph.j,
                    &graph.edges
                ) == ground),
                "{precision:?}: planted ground {ground}"
            );
        }
    }
}

#[test]
#[serial]
#[ignore = "requires a CUDA GPU"]
fn dense_int8_finds_brute_force_ground_state_ci() {
    weighted_ground_states(CoefficientPath::WeightedInt8, 16, 2);
}

#[test]
#[serial]
#[ignore = "requires a CUDA GPU"]
fn dense_i32_finds_brute_force_ground_state_ci() {
    weighted_ground_states(CoefficientPath::Wide, 16, 2);
}

// QUI-1596: CPU MSA shares one acceptance draw across lanes, and on a dense
// model every read then merges into one configuration. The dense CUDA kernel
// gives each replica its own RNG stream, so its reads stay distinct.
fn distinct_rows(spins: impl Iterator<Item = Vec<i8>>) -> usize {
    spins.collect::<std::collections::HashSet<_>>().len()
}

#[test]
#[serial]
#[ignore = "requires a CUDA GPU"]
fn dense_reads_do_not_collapse_to_one_configuration() {
    let device = open();
    let reads = msa_device_reads(&device.limits);
    // A long anneal can end every read in the ground state, so only the
    // 16-sweep anneal must keep an eighth of reads apart.
    for sweeps in [16, 64, 4_096] {
        let p = params(&device, sweeps);
        let binary = sample_one(&device, &sk(28, 7), &p, KernelKind::Msa).unwrap();
        let mut counts = vec![("binary", distinct_rows(binary.into_iter().map(|r| r.spins)))];
        for path in [
            CoefficientPath::WeightedInt8,
            CoefficientPath::Wide,
            CoefficientPath::Float32,
        ] {
            let graph = weighted_graph(28, 7, path);
            let set = sample_one_real(&device, &graph, &p).unwrap();
            counts.push((
                match path {
                    CoefficientPath::WeightedInt8 => "int8",
                    CoefficientPath::Wide => "i32",
                    _ => "f32",
                },
                distinct_rows(set.into_iter().map(|r| r.spins)),
            ));
        }
        eprintln!("{sweeps} sweeps, {reads} reads: {counts:?}");
        // A weighted model has a field on every spin, so its ground state is
        // unique: after 4,096 sweeps every read can sit in it, and one row
        // is convergence, not collapse. The short anneals test collapse, and
        // tests/rng_streams_gpu.rs tests it at a fixed beta on every path.
        if sweeps == 4_096 {
            continue;
        }
        for (name, distinct) in counts {
            let floor = if sweeps == 16 { reads / 8 } else { 1 };
            assert!(
                distinct > floor,
                "{name} at {sweeps} sweeps: {distinct} distinct rows of {reads}"
            );
        }
    }
}

/// Non-power-of-two and 1,024-read dense MSA across Binary, Int8, Wide, and
/// Real paths: verifies power-of-two word rounding, exact host energies,
/// distinct hot reads, and brute-force ground state recovery.
#[test]
#[serial]
#[ignore = "requires a CUDA GPU"]
fn dense_non_power_of_two_and_1024_reads_stay_distinct_and_find_ground() {
    use quip_protocol::scoring::energy_milli;
    let device = open();
    let counts = [1usize, 63, 64, 65, 129, 192, 256, 300, 1023, 1024];

    let binary = sk(16, 11);
    let binary_ground = ground_energy(&binary);
    let int8 = weighted_graph(16, 12, CoefficientPath::WeightedInt8);
    let int8_ground = ground_real_energy(&int8);
    let wide = weighted_graph(16, 13, CoefficientPath::Wide);
    let wide_ground = ground_real_energy(&wide);
    let real = weighted_graph(16, 14, CoefficientPath::Float32);
    let real_ground = ground_real_energy(&real);

    for &num_reads in &counts {
        let hot_for = |graph: &IsingGraph| {
            let max_w = graph
                .j
                .iter()
                .chain(&graph.h)
                .map(|v| v.abs())
                .fold(1.0_f64, f64::max);
            let b = 0.01 / max_w;
            SampleParams {
                num_reads,
                num_sweeps: 8,
                sweeps_per_beta: 4,
                beta_range: Some((b, b)),
                seed: 21,
                ..Default::default()
            }
        };
        let hot = hot_for(&binary);
        let cold = SampleParams {
            num_reads,
            num_sweeps: 512,
            sweeps_per_beta: 4,
            seed: 22,
            ..Default::default()
        };

        let bin_hot = sample_one_real(&device, &binary, &hot)
            .unwrap_or_else(|e| panic!("binary dense hot {num_reads} reads: {e}"));
        assert_eq!(bin_hot.len(), num_reads);
        if num_reads >= 64 {
            assert!(
                distinct_rows(bin_hot.into_iter().map(|r| r.spins)) > num_reads / 2,
                "binary dense hot {num_reads} reads collapsed"
            );
        }

        let bin_cold = sample_one_real(&device, &binary, &cold)
            .unwrap_or_else(|e| panic!("binary dense cold {num_reads} reads: {e}"));
        assert_eq!(bin_cold.len(), num_reads);
        for r in &bin_cold {
            let e = energy_milli(&r.spins, &binary.h, &binary.j, &binary.edges);
            assert!((r.energy - f64::from(i32::try_from(e).unwrap()) / 1000.0).abs() < 1e-6);
        }
        if num_reads >= 64 {
            let best = bin_cold
                .iter()
                .map(|r| energy_milli(&r.spins, &binary.h, &binary.j, &binary.edges))
                .min()
                .unwrap();
            assert_eq!(best, binary_ground, "binary dense {num_reads} ground");
        }

        for (name, graph, ground) in [
            ("int8", &int8, int8_ground),
            ("wide", &wide, wide_ground),
            ("real", &real, real_ground),
        ] {
            let hot_reads = sample_one_real(&device, graph, &hot_for(graph))
                .unwrap_or_else(|e| panic!("{name} dense hot {num_reads} reads: {e}"));
            assert_eq!(hot_reads.len(), num_reads);
            if num_reads >= 64 {
                assert!(
                    distinct_rows(hot_reads.into_iter().map(|r| r.spins)) > num_reads / 2,
                    "{name} dense hot {num_reads} reads collapsed"
                );
            }
            let cold_reads = sample_one_real(&device, graph, &cold)
                .unwrap_or_else(|e| panic!("{name} dense cold {num_reads} reads: {e}"));
            assert_eq!(cold_reads.len(), num_reads);
            for r in &cold_reads {
                let host = host_real_energy(&r.spins, graph);
                assert!((r.energy - host).abs() < 1e-4, "{name} energy mismatch");
            }
            if num_reads >= 64 {
                let best = cold_reads
                    .iter()
                    .map(|r| host_real_energy(&r.spins, graph))
                    .fold(f64::INFINITY, f64::min);
                assert!(
                    (best - ground).abs() < 1e-3,
                    "{name} dense {num_reads} ground: got {best}, expected {ground}"
                );
            }
        }
    }
}
