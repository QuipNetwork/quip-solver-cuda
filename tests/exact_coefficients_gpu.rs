//! QUI-78 arbitrary-model cases on a real GPU. `#[ignore]`: run with
//! `make test-gpu`.

#![allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)] // small literal fixtures

use quip_protocol::scoring::energy_milli;
use quip_solver_cuda::cuda_device::{CudaDevice, MsaLane};
use quip_solver_cuda::sampler::{sample_ising, SampleError};
use quip_solver_cuda::streaming::bench_one;
use quip_solver_cuda::{IsingGraph, KernelKind, SampleParams};
use serial_test::serial;
use std::sync::OnceLock;

#[test]
#[serial]
#[ignore = "requires a CUDA GPU"]
fn sa_weighted_int8_matches_wide_samples() {
    use quip_solver_cuda::coefficients::CoefficientPath;
    use quip_solver_cuda::streaming::sample_one;

    let mut device = CudaDevice::open_with_nodes(0, KernelKind::Sa, 5000).unwrap();
    let edges: Vec<_> = (0..70)
        .flat_map(|u| (u + 1..70).map(move |v| (u, v)))
        .collect();
    let graph = IsingGraph::new(vec![0.0; 70], vec![1.0; edges.len()], edges);
    for global in [false, true] {
        device.sa_force_global = global;
        device.sa_force_path = Some(CoefficientPath::Wide);
        let wide = sample_one(&device, &graph, &params(), KernelKind::Sa).unwrap();
        device.sa_force_path = Some(CoefficientPath::WeightedInt8);
        let narrow = sample_one(&device, &graph, &params(), KernelKind::Sa).unwrap();
        assert_eq!(wide.len(), narrow.len());
        for (a, b) in wide.iter().zip(narrow) {
            assert_eq!(a.spins, b.spins, "global={global}");
            assert_eq!(a.energy_milli, b.energy_milli);
        }
    }
}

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

/// Lowest energy over all 2^n states, in milli. n <= 16.
fn brute_force_min(g: &IsingGraph) -> i64 {
    let n = g.h.len();
    (0u32..(1 << n))
        .map(|bits| {
            let spins: Vec<i8> = (0..n)
                .map(|i| if bits >> i & 1 == 1 { 1 } else { -1 })
                .collect();
            energy_milli(&spins, &g.h, &g.j, &g.edges)
        })
        .min()
        .unwrap()
}

/// Deterministic quarter-unit ring: h, J in {-0.75, -0.5, -0.25, 0.25, 0.5, 0.75}.
fn quarter_ring(n: usize) -> IsingGraph {
    let vals = [-0.75, -0.5, -0.25, 0.25, 0.5, 0.75];
    let h = (0..n).map(|i| vals[(i * 7 + 3) % 6]).collect();
    let edges: Vec<_> = (0..n).map(|i| (i, (i + 1) % n)).collect();
    let j = (0..n).map(|i| vals[(i * 5 + 1) % 6]).collect();
    IsingGraph::new(h, j, edges)
}

fn params() -> SampleParams {
    SampleParams {
        num_reads: 64,
        num_sweeps: 1024,
        sweeps_per_beta: 4,
        ..SampleParams::default()
    }
}

#[test]
#[serial]
#[ignore = "requires a CUDA GPU"]
fn gibbs_wide_reaches_exact_ground_states() {
    use quip_solver_cuda::coefficients::{plan, CoefficientPath};
    use quip_solver_cuda::streaming::sample_one;

    let mut device = CudaDevice::open_with_nodes(0, KernelKind::Gibbs, 4800).unwrap();
    let graphs = [
        IsingGraph::new(vec![0.0; 3], vec![1.0, 0.001], vec![(0, 1), (1, 2)]),
        IsingGraph::new(vec![128.0, -0.001], vec![1.0], vec![(0, 1)]),
        IsingGraph::new(
            vec![0.001; 12],
            vec![-1.0; 12],
            (0..12).map(|i| (i, (i + 1) % 12)).collect(),
        ),
    ];
    for graph in graphs {
        assert_eq!(
            plan(KernelKind::Gibbs, &graph).unwrap().path,
            CoefficientPath::Wide
        );
        for metropolis in [false, true] {
            device.gibbs_metropolis = metropolis;
            device.gibbs_shared_spins_cap = None;
            let baseline = sample_one(&device, &graph, &params(), KernelKind::Gibbs).unwrap();
            assert_ground_state(KernelKind::Gibbs, &graph, &baseline);
            for cap in [0, 1, graph.num_nodes()] {
                device.gibbs_shared_spins_cap = Some(cap);
                let reads = sample_one(&device, &graph, &params(), KernelKind::Gibbs).unwrap();
                assert_ground_state(KernelKind::Gibbs, &graph, &reads);
                for (a, b) in baseline.iter().zip(reads) {
                    assert_eq!(a.spins, b.spins, "cap={cap} metropolis={metropolis}");
                }
            }
        }
    }
}

fn assert_finds_ground_state(kind: KernelKind, g: &IsingGraph) {
    let reads = sample_ising(device(kind), g, &params(), kind).expect("solves");
    assert_ground_state(kind, g, &reads);
}

fn assert_ground_state(
    kind: KernelKind,
    g: &IsingGraph,
    reads: &[quip_solver_cuda::SamplerResult],
) {
    for r in reads {
        assert_eq!(
            r.energy_milli,
            energy_milli(&r.spins, &g.h, &g.j, &g.edges),
            "reported != recomputed"
        );
    }
    let best = reads.iter().map(|r| r.energy_milli).min().unwrap();
    assert_eq!(best, brute_force_min(g), "{kind:?} missed the ground state");
}

#[test]
#[serial]
#[ignore = "requires CUDA GPU; run with make test-gpu"]
fn quarter_unit_qubo_reaches_brute_force_minimum() {
    let g = quarter_ring(12);
    assert_finds_ground_state(KernelKind::Sa, &g);
    assert_finds_ground_state(KernelKind::Gibbs, &g);
    assert_finds_ground_state(KernelKind::Msa, &g);
}

#[test]
#[serial]
#[ignore = "requires CUDA GPU; run with make test-gpu"]
fn one_x_and_thousand_x_reach_the_same_ground_state() {
    let one = quarter_ring(12);
    let thousand = IsingGraph::new(
        one.h.iter().map(|v| v * 1000.0).collect(),
        one.j.iter().map(|v| v * 1000.0).collect(),
        one.edges.to_vec(),
    );
    assert_finds_ground_state(KernelKind::Sa, &one);
    assert_finds_ground_state(KernelKind::Sa, &thousand);
    assert_finds_ground_state(KernelKind::Msa, &one);
    assert_finds_ground_state(KernelKind::Msa, &thousand);
}

fn assert_msa_weighted_ground_states(lane: MsaLane) {
    let one = quarter_ring(12);
    let thousand = IsingGraph::new(
        one.h.iter().map(|v| v * 1000.0).collect(),
        one.j.iter().map(|v| v * 1000.0).collect(),
        one.edges.to_vec(),
    );
    for graph in [&one, &thousand] {
        let (reads, _) = bench_one(
            device(KernelKind::Msa),
            graph,
            &params(),
            KernelKind::Msa,
            Some(lane),
        )
        .unwrap_or_else(|e| panic!("{lane:?}: {e}"));
        assert_ground_state(KernelKind::Msa, graph, &reads);
    }
}

#[test]
#[serial]
#[ignore = "requires CUDA GPU; run with make test-gpu"]
fn msa_weighted_i32_reaches_quarter_and_scaled_ground_states() {
    assert_msa_weighted_ground_states(MsaLane::I32);
}

#[test]
#[serial]
#[ignore = "requires CUDA GPU; run with make test-gpu"]
fn msa_weighted_f32_reaches_quarter_and_scaled_ground_states() {
    assert_msa_weighted_ground_states(MsaLane::F32);
}

#[test]
#[serial]
#[ignore = "requires CUDA GPU; run with make test-gpu"]
fn msa_forced_weighted_lanes_solve_unit_models_at_supported_read_counts() {
    let dev = device(KernelKind::Msa);
    let graph = IsingGraph::new(
        vec![0.0; 12],
        vec![1.0; 12],
        (0..12).map(|i| (i, (i + 1) % 12)).collect(),
    );
    for lane in [MsaLane::I32, MsaLane::F32] {
        for num_reads in [64, 128] {
            let params = SampleParams {
                num_reads,
                ..params()
            };
            let (reads, _) = bench_one(dev, &graph, &params, KernelKind::Msa, Some(lane))
                .expect("forced weighted unit model");
            assert_eq!(reads.len(), num_reads);
            assert_ground_state(KernelKind::Msa, &graph, &reads);
        }
    }
}

#[test]
#[serial]
#[ignore = "requires CUDA GPU; run with make test-gpu"]
fn weighted_msa_requires_an_msa_device_open() {
    let err = sample_ising(
        device(KernelKind::Sa),
        &quarter_ring(12),
        &params(),
        KernelKind::Msa,
    )
    .unwrap_err();
    assert!(matches!(err, SampleError::Unsupported(_)), "{err}");
    assert!(
        err.to_string().contains("requires an MSA device open"),
        "{err}"
    );
}

/// Ferromagnetic `K_n` with every field -1: all spins +1 is the unique ground
/// state, at -(n(n-1)/2) * `scale_j` - n * `scale_h`.
fn ferro_complete(n: usize, scale_j: f64, scale_h: f64) -> IsingGraph {
    let mut edges = Vec::new();
    for a in 0..n {
        for b in a + 1..n {
            edges.push((a, b));
        }
    }
    let j = vec![-scale_j; edges.len()];
    IsingGraph::new(vec![-scale_h; n], j, edges)
}

fn ferro_ground_milli(n: usize, scale_j: i64, scale_h: i64) -> i64 {
    let n = i64::try_from(n).unwrap();
    -1000 * (n * (n - 1) / 2 * scale_j + n * scale_h)
}

/// Every read (one per lane) must sit at the ground energy, so a wrong
/// field in any lane group of the dense path shows.
fn assert_all_ground(reads: &[quip_solver_cuda::SamplerResult], ground: i64, what: &str) {
    for (i, r) in reads.iter().enumerate() {
        assert_eq!(r.energy_milli, ground, "{what}: read {i}");
    }
}

/// Every read must sit in one of the ferromagnet's two minima, and at least
/// three in four in the ground state. A wrong field in a lane leaves a read
/// at another energy.
fn assert_ferro_minima(
    reads: &[quip_solver_cuda::SamplerResult],
    ground: i64,
    against_field: i64,
    what: &str,
) {
    for (i, r) in reads.iter().enumerate() {
        assert!(
            r.energy_milli == ground || r.energy_milli == against_field,
            "{what}: read {i} at {}",
            r.energy_milli
        );
    }
    let at_ground = reads.iter().filter(|r| r.energy_milli == ground).count();
    assert!(
        at_ground * 4 >= reads.len() * 3,
        "{what}: {at_ground} of {} reads at the ground state",
        reads.len()
    );
}

/// Degree 21 is the first two-pass spin and degree 62 the sparse ceiling. Every
/// lane must reach the ground state, which a wrong carry in the chunked
/// counter or the chunked weighted field would miss.
#[cfg(feature = "long-tests")]
#[test]
#[serial]
#[ignore = "requires CUDA GPU; run with make test-gpu"]
fn msa_reaches_ground_states_at_degree_21_and_62_on_every_lane() {
    for nodes in [22, 63] {
        for lane in [None, Some(MsaLane::I32), Some(MsaLane::F32)] {
            assert_chunked_ground(nodes, lane, 4096);
        }
    }
}

/// Seed for the chunked ground-state cases.
///
/// The ferromagnet has a second minimum with every spin against the field.
/// The lanes of a unit word share their threshold draws, so a unit run either
/// puts all 64 reads in the ground state or cools the whole word into that
/// other minimum. Over 200 seeds the second happened in about one run in ten.
/// This seed puts every read of the unit cases in the ground state. A
/// weighted lane has its own draws, so some of its reads take the other
/// minimum on any seed.
const CHUNKED_GROUND_SEED: u64 = 5;

fn assert_chunked_ground(nodes: usize, lane: Option<MsaLane>, sweeps: usize) {
    let params = SampleParams {
        num_reads: 64,
        num_sweeps: sweeps,
        seed: CHUNKED_GROUND_SEED,
        ..SampleParams::default()
    };
    let (coupling, field) = if lane.is_some() { (2, 3) } else { (1, 1) };
    let graph = ferro_complete(nodes, f64::from(coupling), f64::from(field));
    let (reads, _) = bench_one(
        device(KernelKind::Msa),
        &graph,
        &params,
        KernelKind::Msa,
        lane,
    )
    .unwrap();
    assert_eq!(reads.len(), params.num_reads);
    let ground = ferro_ground_milli(nodes, i64::from(coupling), i64::from(field));
    let what = format!("{lane:?} K_{nodes}");
    if lane.is_some() {
        // Every field flips sign with the spins: the bond energy stays.
        let against_field = ferro_ground_milli(nodes, i64::from(coupling), -i64::from(field));
        assert_ferro_minima(&reads, ground, against_field, &what);
    } else {
        assert_all_ground(&reads, ground, &what);
    }
}

macro_rules! chunked_ground_tests {
    ($($name:ident => ($nodes:literal, $lane:expr, $sweeps:literal)),+ $(,)?) => {
        $(#[test]
        #[serial]
        #[ignore = "requires CUDA GPU; run with make test-gpu"]
        fn $name() { assert_chunked_ground($nodes, $lane, $sweeps); })+
    };
}

chunked_ground_tests! {
    msa_degree_21_unit_ci => (22, None, 4096),
    msa_degree_21_i32_ci => (22, Some(MsaLane::I32), 4096),
    msa_degree_21_f32_ci => (22, Some(MsaLane::F32), 4096),
    msa_degree_62_unit_ci => (63, None, 4096),
    msa_degree_62_i32_ci => (63, Some(MsaLane::I32), 512),
    msa_degree_62_f32_ci => (63, Some(MsaLane::F32), 1024),
}

#[test]
#[serial]
#[ignore = "requires CUDA GPU; run with make test-gpu"]
fn msa_routes_k64_on_unit_and_weighted_paths() {
    for weighted in [false, true] {
        let graph = if weighted {
            ferro_complete(64, 2.0, 3.0)
        } else {
            ferro_complete(64, 1.0, 1.0)
        };
        let ground = if weighted {
            ferro_ground_milli(64, 2, 3)
        } else {
            ferro_ground_milli(64, 1, 1)
        };
        for lane in [None, Some(MsaLane::I32), Some(MsaLane::F32)] {
            let dev = device(KernelKind::Msa);
            let (reads, _) = bench_one(dev, &graph, &params(), KernelKind::Msa, lane).unwrap();
            assert_eq!(
                reads.iter().map(|r| r.energy_milli).min(),
                Some(ground),
                "dense K64 {lane:?}, weighted={weighted}"
            );
            assert_eq!(
                quip_solver_cuda::streaming::last_storage(dev),
                Some(quip_solver_cuda::capacity::Storage::Dense)
            );
        }
    }
}

#[test]
#[serial]
#[ignore = "requires CUDA GPU; run with make test-gpu"]
fn non_representable_models_are_refused() {
    let sub_milli = IsingGraph::new(vec![0.0005, 0.0], vec![1.0], vec![(0, 1)]);
    let wide_gibbs = IsingGraph::new(vec![536_870.911, 0.0], vec![0.001], vec![(0, 1)]);
    for (kind, g) in [
        (KernelKind::Sa, &sub_milli),
        (KernelKind::Gibbs, &sub_milli),
        (KernelKind::Msa, &sub_milli),
        (KernelKind::Gibbs, &wide_gibbs),
    ] {
        let err = sample_ising(device(kind), g, &params(), kind).unwrap_err();
        assert!(
            matches!(err, SampleError::Unsupported(_)),
            "{kind:?}: {err}"
        );
    }
}

#[test]
#[serial]
#[ignore = "requires CUDA GPU; run with make test-gpu"]
fn stream_separates_one_x_and_thousand_x_schedules() {
    for kind in [KernelKind::Sa, KernelKind::Msa] {
        assert_stream_separates_scales(kind);
    }
}

/// Two replica words and the sweep count of the other MSA ground-state tests.
/// The check asks for the exact ground state from an anneal. It failed once on
/// `main` at `85efa5f5`, when the weighted MSA kernel shared one Metropolis
/// draw across the 64 replicas of a word and a job was one correlated sample.
/// The weighted kernel now gives each replica its own draw.
fn stream_params() -> SampleParams {
    SampleParams {
        num_reads: 128,
        num_sweeps: 4096,
        ..params()
    }
}

fn assert_stream_separates_scales(kind: KernelKind) {
    use quip_solver_core::{CancelToken, StreamJob, StreamOutcome, StreamResult};
    use quip_solver_cuda::nvml_gov::UtilGovernor;
    use quip_solver_cuda::streaming::run_stream;
    use tokio::sync::mpsc::channel;

    let one = quarter_ring(12);
    let thousand = IsingGraph::new(
        one.h.iter().map(|v| v * 1000.0).collect(),
        one.j.iter().map(|v| v * 1000.0).collect(),
        one.edges.to_vec(),
    );
    let graphs = [one, thousand];
    let (job_tx, job_rx) = channel::<StreamJob>(16);
    let (res_tx, mut res_rx) = channel::<StreamResult>(16);
    for (id, graph) in graphs.iter().enumerate() {
        job_tx
            .try_send(StreamJob {
                job_id: vec![u8::try_from(id).unwrap()],
                graph: graph.clone(),
                params: stream_params(),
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
            quip_solver_cuda::streaming::StallConfig::default(),
        );
    });
    let mut seen = [false; 2];
    while let Some(result) = res_rx.blocking_recv() {
        let id = usize::from(result.job_id[0]);
        assert!(!seen[id], "duplicate result for job {id}");
        seen[id] = true;
        let StreamOutcome::Completed(reads) = result.outcome else {
            panic!("job {id} was cancelled");
        };
        let reads = reads.expect("stream solves");
        for read in &reads {
            let graph = &graphs[id];
            assert_eq!(
                read.energy_milli,
                energy_milli(&read.spins, &graph.h, &graph.j, &graph.edges),
                "reported != recomputed"
            );
        }
        let best = reads.iter().map(|read| read.energy_milli).min().unwrap();
        assert_eq!(
            best,
            brute_force_min(&graphs[id]),
            "{kind:?} job {id} ({}x) missed the ground state",
            [1, 1000][id]
        );
    }
    driver.join().expect("stream driver exits");
    assert_eq!(seen, [true, true], "both scales must produce a result");
}

#[test]
#[serial]
#[ignore = "requires CUDA GPU; run with make test-gpu"]
fn sa_stream_mixes_unit_weighted_wide_refused_and_unit_jobs() {
    assert_stream_mixes_paths_and_refusal(KernelKind::Sa);
}

#[test]
#[serial]
#[ignore = "requires CUDA GPU; run with make test-gpu"]
fn msa_stream_mixes_unit_weighted_refused_and_unit_jobs() {
    assert_stream_mixes_paths_and_refusal(KernelKind::Msa);
}

fn assert_stream_mixes_paths_and_refusal(kind: KernelKind) {
    use quip_solver_core::{CancelToken, SampleError as WireSampleError, StreamJob, StreamOutcome};
    use quip_solver_cuda::coefficients::{plan, CoefficientPath};
    use quip_solver_cuda::nvml_gov::UtilGovernor;
    use quip_solver_cuda::streaming::{run_stream, stream_width};
    use tokio::sync::mpsc::channel;

    let unit = IsingGraph::new(vec![0.0, 0.0], vec![1.0], vec![(0, 1)]);
    // Field 66 exceeds SA's int8 delta bound and MSA's unit coefficients.
    let mut fields = vec![0.0; 12];
    fields[0] = 64.0;
    let weighted = IsingGraph::new(
        fields,
        vec![1.0; 12],
        (0..12).map(|i| (i, (i + 1) % 12)).collect(),
    );
    let refused = IsingGraph::new(vec![1e-19, 0.0], vec![1.0], vec![(0, 1)]);
    let dev = device(kind);
    assert_eq!(plan(kind, &unit).unwrap().path, CoefficientPath::Int8);
    assert_eq!(
        plan(kind, &weighted).unwrap().path,
        CoefficientPath::WeightedInt8
    );

    let mut wide = weighted.clone();
    wide.h[0] = 64.001;
    assert_eq!(plan(kind, &wide).unwrap().path, CoefficientPath::Wide);
    let mut graphs = vec![unit.clone(), wide];
    // Fill cold-start admission so the refusal reaches the running session's pump.
    graphs.extend((0..stream_width(dev, kind)).map(|_| weighted.clone()));
    let refused_id = graphs.len();
    graphs.extend([refused, unit]);
    let (job_tx, job_rx) = channel::<StreamJob>(graphs.len());
    let (res_tx, mut res_rx) = channel(16);
    for (id, graph) in graphs.iter().enumerate() {
        // MSA lanes share one acceptance threshold per node (kernels/msa.cu),
        // so one uphill draw in the last sweep moves every read of the unit
        // bond at once: about 0.5% per job at the default cold beta,
        // ln(200) / 2. A cold beta of 20 puts that flip, an energy rise of 2,
        // at e^-40.
        let beta_range = (kind == KernelKind::Msa && graph.j == [1.0] && graph.h == [0.0, 0.0])
            .then(|| {
                (
                    quip_solver_core::beta::default_ising_beta_range(graph).0,
                    20.0,
                )
            });
        job_tx
            .try_send(StreamJob {
                job_id: vec![u8::try_from(id).unwrap()],
                graph: graph.clone(),
                params: SampleParams {
                    num_sweeps: 8192,
                    beta_range,
                    ..params()
                },
                watermark: None,
            })
            .unwrap();
    }
    drop(job_tx);
    let driver = std::thread::spawn(move || {
        let gov = UtilGovernor::start(&dev.pci_bus_id, 100, false);
        run_stream(
            dev,
            kind,
            job_rx,
            res_tx,
            CancelToken::default(),
            &gov,
            quip_solver_cuda::streaming::StallConfig::default(),
        );
    });
    let mut seen = vec![false; graphs.len()];
    while let Some(result) = res_rx.blocking_recv() {
        let id = usize::from(result.job_id[0]);
        assert!(!seen[id], "duplicate result for job {id}");
        seen[id] = true;
        let StreamOutcome::Completed(reads) = result.outcome else {
            panic!("job {id} was cancelled");
        };
        if id == refused_id {
            assert_eq!(reads.unwrap_err(), WireSampleError::Capacity);
        } else {
            let reads = reads.expect("accepted jobs in flight must complete");
            assert_eq!(reads.len(), params().num_reads);
            assert_ground_state(kind, &graphs[id], &reads);
        }
    }
    driver.join().expect("stream driver exits after draining");
    assert_eq!(seen, vec![true; graphs.len()], "one outcome for every job");
}

/// `K_n` with J in {-1, +1} from a fixed pattern and h = 0.
fn complete_pm1(n: usize) -> IsingGraph {
    let mut edges = Vec::new();
    for u in 0..n {
        for v in (u + 1)..n {
            edges.push((u, v));
        }
    }
    let j = (0..edges.len())
        .map(|k| {
            if (k * 2_654_435_761) >> 7 & 1 == 0 {
                1.0
            } else {
                -1.0
            }
        })
        .collect();
    IsingGraph::new(vec![0.0; n], j, edges)
}

/// Best energy from single-spin descent out of 32 deterministic starts, in milli.
fn descent_reference(g: &IsingGraph) -> i64 {
    let n = g.h.len();
    (0..32_u64)
        .map(|s| {
            let mut spins: Vec<i8> = (0..n)
                .map(|i| {
                    let mut hash = (s << 32) | u64::try_from(i).expect("node index fits u64");
                    hash = hash.wrapping_add(0x9e37_79b9_7f4a_7c15);
                    hash = (hash ^ (hash >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                    hash = (hash ^ (hash >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                    if (hash ^ (hash >> 31)) & 1 == 0 {
                        1
                    } else {
                        -1
                    }
                })
                .collect();
            let mut energy = energy_milli(&spins, &g.h, &g.j, &g.edges);
            loop {
                let mut improved = false;
                for i in 0..n {
                    spins[i] = -spins[i];
                    let flipped = energy_milli(&spins, &g.h, &g.j, &g.edges);
                    if flipped < energy {
                        energy = flipped;
                        improved = true;
                    } else {
                        spins[i] = -spins[i];
                    }
                }
                if !improved {
                    return energy;
                }
            }
        })
        .min()
        .unwrap()
}

#[test]
#[serial]
#[ignore = "requires CUDA GPU; run with make test-gpu"]
fn complete_graphs_solve_on_both_paths() {
    // 16 and 64 run int8, 65 and 200 run wide (see coefficients::tests).
    for n in [16, 64, 65, 200] {
        let g = complete_pm1(n);
        let reads =
            sample_ising(device(KernelKind::Sa), &g, &params(), KernelKind::Sa).expect("solves");
        for r in &reads {
            assert_eq!(r.energy_milli, energy_milli(&r.spins, &g.h, &g.j, &g.edges));
        }
        let best = reads.iter().map(|r| r.energy_milli).min().unwrap();
        assert!(
            best <= descent_reference(&g),
            "K_{n}: {best} worse than descent"
        );
        if n <= 16 {
            assert_eq!(best, brute_force_min(&g));
        }
    }
}

#[test]
#[serial]
#[ignore = "requires CUDA GPU; run with make test-gpu"]
fn large_and_wide_range_coefficients_solve_or_refuse() {
    // Wide range on the milli step: 0.001 next to 100000 units.
    let g = IsingGraph::new(
        vec![0.001, -100_000.0, 0.0, 3.5],
        vec![1.25, -0.5, 7.0, 0.001],
        vec![(0, 1), (1, 2), (2, 3), (3, 0)],
    );
    assert_finds_ground_state(KernelKind::Sa, &g);
    // Above the wide bound at scale 1: refused.
    let over = IsingGraph::new(vec![536_870.912, 0.0], vec![0.001], vec![(0, 1)]);
    let err = sample_ising(device(KernelKind::Sa), &over, &params(), KernelKind::Sa).unwrap_err();
    assert!(matches!(err, SampleError::Unsupported(_)));
}

#[test]
#[serial]
#[ignore = "requires CUDA GPU; run with make test-gpu"]
fn dense_quarter_unit_qubo_on_the_wide_path() {
    // K_12, quarter units up to ±2: field above 63 scale units, so wide.
    let n = 12;
    let vals = [-2.0, -1.25, -0.5, 0.25, 1.0, 1.75];
    let mut edges = Vec::new();
    for u in 0..n {
        for v in (u + 1)..n {
            edges.push((u, v));
        }
    }
    let j = (0..edges.len()).map(|k| vals[(k * 7 + 2) % 6]).collect();
    let h = (0..n).map(|i| vals[(i * 5 + 1) % 6]).collect();
    let g = IsingGraph::new(h, j, edges);
    assert_finds_ground_state(KernelKind::Sa, &g);
    for lane in [MsaLane::I32, MsaLane::F32] {
        let (reads, _) = bench_one(
            device(KernelKind::Msa),
            &g,
            &params(),
            KernelKind::Msa,
            Some(lane),
        )
        .expect("weighted dense QUBO");
        assert_ground_state(KernelKind::Msa, &g, &reads);
    }
}

/// One session, jobs with different beta ranges: each slot runs its own
/// ladder. The jobs on the default range end far colder than the jobs on a
/// hot range. One ladder for the whole session would make the two alike.
#[test]
#[serial]
#[ignore = "requires CUDA GPU; run with make test-gpu"]
fn stream_runs_each_job_on_its_own_ladder() {
    use quip_solver_core::{CancelToken, StreamJob, StreamOutcome, StreamResult};
    use quip_solver_cuda::nvml_gov::UtilGovernor;
    use quip_solver_cuda::streaming::run_stream;
    use tokio::sync::mpsc::channel;

    const JOBS: usize = 12;
    let unit = IsingGraph::new(
        vec![0.0; 12],
        vec![-1.0; 12],
        (0..12).map(|i| (i, (i + 1) % 12)).collect::<Vec<_>>(),
    );
    for (kind, graph) in [
        (KernelKind::Sa, unit.clone()),
        (KernelKind::Msa, unit.clone()),
        (KernelKind::Gibbs, unit),
        (KernelKind::Sa, quarter_ring(12)),
        (KernelKind::Msa, quarter_ring(12)),
    ] {
        let ground = brute_force_min(&graph);
        let (job_tx, job_rx) = channel::<StreamJob>(JOBS);
        let (res_tx, mut res_rx) = channel::<StreamResult>(JOBS);
        for id in 0..JOBS {
            let mut params = params();
            if id % 2 == 1 {
                params.beta_range = Some((1e-4, 2e-4));
            }
            job_tx
                .try_send(StreamJob {
                    job_id: vec![u8::try_from(id).unwrap()],
                    graph: graph.clone(),
                    params,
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
                quip_solver_cuda::streaming::StallConfig::default(),
            );
        });
        // Energy sum and read count: [default range, hot range].
        let mut sum = [0i64; 2];
        let mut count = [0i64; 2];
        while let Some(result) = res_rx.blocking_recv() {
            let id = usize::from(result.job_id[0]);
            let StreamOutcome::Completed(reads) = result.outcome else {
                panic!("{kind:?} job {id} was cancelled");
            };
            for read in reads.expect("stream solves") {
                sum[id % 2] += read.energy_milli;
                count[id % 2] += 1;
            }
        }
        driver.join().expect("stream driver exits");
        assert_eq!(count, [6 * 64, 6 * 64], "{kind:?}: every job must report");
        let cold = sum[0] / count[0];
        let hot = sum[1] / count[1];
        assert!(
            hot - cold > -ground / 12,
            "{kind:?}: default-range mean {cold}, hot-range mean {hot}, ground {ground}"
        );
    }
}

/// A stream job runs the reads it asks for in whole 64-read words, up to
/// 1,024. A model too large for shared memory at that count keeps part of its
/// state in device memory.
#[test]
#[serial]
#[ignore = "requires CUDA GPU; run with make test-gpu"]
fn msa_stream_serves_the_reads_each_job_asks_for() {
    use quip_solver_core::{CancelToken, StreamJob, StreamOutcome};
    use quip_solver_cuda::nvml_gov::UtilGovernor;
    use quip_solver_cuda::streaming::run_stream;
    use tokio::sync::mpsc::channel;

    let unit_ring = |n: usize| {
        IsingGraph::new(
            vec![0.0; n],
            vec![-1.0; n],
            (0..n).map(|i| (i, (i + 1) % n)).collect::<Vec<_>>(),
        )
    };
    // 5,000 spins at 16 words need 640 KB, past the shared memory of a block.
    let jobs = [
        (unit_ring(12), 256, true),
        (quarter_ring(12), 1024, true),
        (unit_ring(5000), 1024, false),
        (unit_ring(12), 64, true),
    ];
    let (job_tx, job_rx) = channel::<StreamJob>(jobs.len());
    let (res_tx, mut res_rx) = channel(jobs.len());
    for (id, (graph, num_reads, _)) in jobs.iter().enumerate() {
        job_tx
            .try_send(StreamJob {
                job_id: vec![u8::try_from(id).unwrap()],
                graph: graph.clone(),
                params: SampleParams {
                    num_reads: *num_reads,
                    ..params()
                },
                watermark: None,
            })
            .unwrap();
    }
    drop(job_tx);
    let driver = std::thread::spawn(move || {
        let dev = device(KernelKind::Msa);
        let gov = UtilGovernor::start(&dev.pci_bus_id, 100, false);
        run_stream(
            dev,
            KernelKind::Msa,
            job_rx,
            res_tx,
            CancelToken::default(),
            &gov,
            quip_solver_cuda::streaming::StallConfig::default(),
        );
    });
    let mut seen = 0;
    while let Some(result) = res_rx.blocking_recv() {
        let id = usize::from(result.job_id[0]);
        let (graph, num_reads, check_ground) = &jobs[id];
        let StreamOutcome::Completed(outcome) = result.outcome else {
            panic!("job {id} was cancelled");
        };
        let reads = outcome.unwrap_or_else(|e| panic!("job {id}: {e}"));
        assert_eq!(reads.len(), *num_reads, "job {id}");
        // The 5,000-spin ring is too long to anneal to its ground state here.
        if *check_ground {
            assert_ground_state(KernelKind::Msa, graph, &reads);
        }
        seen += 1;
    }
    driver.join().expect("stream driver exits");
    assert_eq!(seen, jobs.len(), "every job must report");
}

/// The msa kernels update one colour class at a time. A class that always
/// takes a zero-energy flip moves the walls of a zero-field ring in step, so
/// the walls do not meet and less than half of the reads reach the ground
/// state. The unit kernel leaves a node out of each sweep, and the weighted
/// lanes take such a flip 15 times in 16.
#[test]
#[serial]
#[ignore = "requires CUDA GPU; run with make test-gpu"]
fn msa_anneals_a_zero_field_ring_to_its_ground_state() {
    let graph = IsingGraph::new(
        vec![0.0; 12],
        vec![-1.0; 12],
        (0..12).map(|i| (i, (i + 1) % 12)).collect::<Vec<_>>(),
    );
    let ground = brute_force_min(&graph);
    let dev = device(KernelKind::Msa);
    let runs = [
        (
            "unit",
            sample_ising(dev, &graph, &params(), KernelKind::Msa),
        ),
        (
            "I32",
            bench_one(dev, &graph, &params(), KernelKind::Msa, Some(MsaLane::I32)).map(|r| r.0),
        ),
        (
            "F32",
            bench_one(dev, &graph, &params(), KernelKind::Msa, Some(MsaLane::F32)).map(|r| r.0),
        ),
    ];
    for (name, reads) in runs {
        let reads = reads.expect("solves");
        let at_ground = reads.iter().filter(|r| r.energy_milli == ground).count();
        assert!(
            at_ground * 4 >= reads.len() * 3,
            "{name}: {at_ground} of {} reads reached the ground state {ground}",
            reads.len()
        );
    }
}
