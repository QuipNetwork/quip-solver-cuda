//! GPU allocation measurements for the MSA capacity estimate.

#[path = "support/cuda_pool.rs"]
mod cuda_pool;

use cudarc::driver::{sys::CUdevice_attribute, CudaContext};
use quip_solver_cuda::capacity::{
    msa_device_reads, msa_footprint, DeviceLimits, ModelShape, Precision, Storage,
};
use quip_solver_cuda::coefficients;
use quip_solver_cuda::cuda_device::CudaDevice;
use quip_solver_cuda::sampler::{sample_ising, SampleError};
use quip_solver_cuda::streaming::{bench_many, bench_many_real, stream_width};
use quip_solver_cuda::{IsingGraph, KernelKind, SampleParams};
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};
use tracing_subscriber::prelude::*;

#[cfg(feature = "long-tests")]
const ALL_PRECISIONS: &[Precision] = &[
    Precision::Binary,
    Precision::Int8,
    Precision::Int32,
    Precision::Float32,
];

fn circulant(nodes: usize, degree: usize, precision: Precision) -> IsingGraph {
    let mut edges = Vec::with_capacity(nodes * degree / 2);
    for node in 0..nodes {
        for offset in 1..=degree / 2 {
            edges.push((node, (node + offset) % nodes));
        }
    }
    let j = (0..edges.len())
        .map(|edge| match precision {
            Precision::Int32 if edge % 2 == 0 => 1.001,
            Precision::Int8 if edge % 2 == 0 => 0.016,
            Precision::Int8 => -0.992,
            Precision::Float32 => -std::f64::consts::SQRT_2,
            Precision::Binary | Precision::Int32 => -1.0,
        })
        .collect();
    IsingGraph::new(vec![0.0; nodes], j, edges)
}

#[test]
#[ignore = "requires a CUDA GPU"]
fn oversized_model_refused_before_allocation() {
    let nodes = 50_000;
    let device = CudaDevice::open_with_nodes(0, KernelKind::Msa, nodes).expect("MSA device");
    let limits = DeviceLimits {
        free_bytes: 64 << 20,
        ..device.limits
    };
    let device = device.with_limits_for_test(limits);
    let ctx = CudaContext::new(device.device_index).expect("session device context");
    let graph = circulant(nodes, 60, Precision::Binary);
    let params = SampleParams {
        num_reads: msa_device_reads(&device.limits),
        num_sweeps: 1,
        ..SampleParams::default()
    };
    let reserved_before = cuda_pool::trim_and_reserved_bytes(&ctx);
    let result = sample_ising(&device, &graph, &params, KernelKind::Msa);
    ctx.synchronize().unwrap();
    let reserved_after = cuda_pool::reserved_bytes(&ctx);
    match result {
        Err(SampleError::ModelExceedsDeviceMemory {
            nodes: rejected_nodes,
            couplers,
            required_bytes,
            available_bytes,
            instances,
        }) => {
            assert_eq!(rejected_nodes, nodes);
            assert_eq!(couplers, 1_500_000);
            assert!(required_bytes > available_bytes);
            assert_eq!(available_bytes, limits.usable_bytes());
            assert_eq!(instances, device.max_sms);
        }
        Err(other) => panic!("expected ModelExceedsDeviceMemory, got {other:?}"),
        Ok(samples) => panic!(
            "expected ModelExceedsDeviceMemory, got {} successful reads",
            samples.len()
        ),
    }
    eprintln!("refused model: reserved_before={reserved_before} reserved_after={reserved_after}");
    assert!(
        reserved_after.saturating_sub(reserved_before) <= 2 << 20,
        "refused session allocated device memory: before={reserved_before}, after={reserved_after}"
    );
}

// Observe live allocations at the existing launch span, before the kernel runs.
// This keeps real models out of the mining stream, which must refuse off-grid data.
struct AllocationAtLaunch {
    ctx: Arc<CudaContext>,
    reserved: Arc<AtomicUsize>,
}

impl<S> tracing_subscriber::Layer<S> for AllocationAtLaunch
where
    S: tracing::Subscriber + for<'a> tracing_subscriber::registry::LookupSpan<'a>,
{
    fn on_enter(&self, id: &tracing::span::Id, context: tracing_subscriber::layer::Context<'_, S>) {
        if context.span(id).unwrap().metadata().name() == "launch" {
            let reserved = cuda_pool::reserved_bytes(&self.ctx);
            self.reserved.store(reserved, Ordering::SeqCst);
        }
    }
}

#[cfg(feature = "long-tests")]
#[test]
#[ignore = "requires a CUDA GPU"]
fn footprint_matches_measured_allocation() {
    let (device, ctx) = msa_sparse_allocation_cases(50_000, &[20, 60], ALL_PRECISIONS);
    dense_allocation_cases(device, &ctx);
    sa_allocation_cases(
        &[(20_000, Storage::Sparse), (2_000, Storage::Dense)],
        256,
        ALL_PRECISIONS,
    );
    gibbs_allocation_cases(
        &[
            (4_000, Storage::Sparse),
            (4_801, Storage::Sparse),
            (150_000, Storage::Sparse),
            (600, Storage::Dense),
        ],
        256,
        ALL_PRECISIONS,
    );
}

fn msa_sparse_allocation_cases(
    nodes: usize,
    degrees: &[usize],
    precisions: &[Precision],
) -> (CudaDevice, Arc<CudaContext>) {
    let device = CudaDevice::open_with_nodes(0, KernelKind::Msa, nodes).expect("MSA device");
    let ctx = CudaContext::new(device.device_index).expect("session device context");
    let attribute = |key| usize::try_from(ctx.attribute(key).expect("device attribute")).unwrap();
    for &degree in degrees {
        for &precision in precisions {
            let graph = circulant(nodes, degree, precision);
            if precision == Precision::Float32 {
                assert!(coefficients::plan(KernelKind::Msa, &graph).is_err());
            } else {
                let plan = coefficients::plan(KernelKind::Msa, &graph).unwrap();
                assert_eq!(
                    Precision::from_plan(plan, precision == Precision::Binary),
                    precision
                );
            }
            let reserved_before = cuda_pool::trim_and_reserved_bytes(&ctx);
            let (free_before, _) = ctx.mem_get_info().expect("free before session");
            let limits = DeviceLimits {
                shared_bytes_per_block: attribute(
                    CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK,
                ),
                shared_bytes_per_block_optin: attribute(
                    CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
                ),
                free_bytes: free_before,
                sm_count: device.max_sms,
                threads_per_sm: attribute(
                    CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR,
                ),
            };
            let params = SampleParams {
                num_reads: msa_device_reads(&device.limits),
                num_sweeps: 1,
                ..SampleParams::default()
            };
            let betas = (params.num_sweeps / params.sweeps_per_beta.max(1)).max(1);
            let footprint = msa_footprint(
                ModelShape {
                    nodes,
                    couplers: graph.edges.len(),
                    max_degree: degree,
                },
                precision,
                Storage::Sparse,
                params.num_reads,
                betas,
                &limits,
            );
            let width = stream_width(&device, KernelKind::Msa);
            assert_eq!(footprint.instances, width);
            let reserved = Arc::new(AtomicUsize::new(0));
            let observer = AllocationAtLaunch {
                ctx: Arc::clone(&ctx),
                reserved: Arc::clone(&reserved),
            };
            tracing::subscriber::with_default(
                tracing_subscriber::registry().with(observer),
                || {
                    if precision == Precision::Float32 {
                        bench_many_real(&device, &graph, &params, width).expect("real session");
                    } else {
                        bench_many(&device, &graph, &params, KernelKind::Msa, None, width)
                            .expect("exact session");
                    }
                },
            );
            let reserved_after = reserved.load(Ordering::SeqCst);
            assert_ne!(reserved_after, 0, "launch observer must run");
            let measured = reserved_after
                .checked_sub(reserved_before)
                .expect("session consumes memory");
            ctx.synchronize().unwrap();
            eprintln!("degree={degree} precision={precision:?} betas={betas} instances={} measured={measured} footprint={}", footprint.instances, footprint.total());
            assert!(measured > 0);
            assert!(measured <= footprint.total(), "underestimate at degree {degree}, {precision:?}: measured={measured}, footprint={}", footprint.total());
            assert!(
                footprint.total() <= measured + measured / 10 + (64 << 20),
                "overestimate at degree {degree}, {precision:?}: measured={measured}, footprint={}",
                footprint.total()
            );
        }
    }
    (device, ctx)
}

fn gibbs_allocation_cases(cases: &[(usize, Storage)], reads: usize, precisions: &[Precision]) {
    let capacity = cases.iter().map(|&(nodes, _)| nodes).max().unwrap();
    let device = CudaDevice::open_with_nodes(0, KernelKind::Gibbs, capacity).unwrap();
    let ctx = CudaContext::new(0).unwrap();
    for &(nodes, storage) in cases {
        for &precision in precisions {
            let graph = if storage == Storage::Dense {
                dense_graph(nodes, precision)
            } else {
                circulant(nodes, 20, precision)
            };
            let params = SampleParams {
                num_reads: reads,
                num_sweeps: 1,
                ..SampleParams::default()
            };
            let footprint = quip_solver_cuda::capacity::gibbs_footprint(
                ModelShape {
                    nodes,
                    couplers: graph.edges.len(),
                    max_degree: if storage == Storage::Dense {
                        nodes - 1
                    } else {
                        20
                    },
                },
                precision,
                storage,
                reads,
                1,
                &device.limits,
            );
            assert_eq!(
                footprint.instances,
                stream_width(&device, KernelKind::Gibbs)
            );
            let before = cuda_pool::trim_and_reserved_bytes(&ctx);
            let reserved = Arc::new(AtomicUsize::new(0));
            let observer = AllocationAtLaunch {
                ctx: Arc::clone(&ctx),
                reserved: Arc::clone(&reserved),
            };
            tracing::subscriber::with_default(
                tracing_subscriber::registry().with(observer),
                || {
                    if precision == Precision::Float32 {
                        bench_many_real(&device, &graph, &params, footprint.instances).unwrap();
                    } else {
                        bench_many(
                            &device,
                            &graph,
                            &params,
                            KernelKind::Gibbs,
                            None,
                            footprint.instances,
                        )
                        .unwrap();
                    }
                },
            );
            assert_eq!(
                quip_solver_cuda::streaming::last_storage(&device),
                Some(storage)
            );
            let after = reserved.load(Ordering::SeqCst);
            assert_ne!(after, 0);
            let measured = after.checked_sub(before).unwrap();
            eprintln!("gibbs N={nodes} precision={precision:?} instances={} measured={measured} footprint={}", footprint.instances, footprint.total());
            assert!(measured > 0);
            assert!(measured <= footprint.total());
            assert!(footprint.total() - measured <= measured / 10 + (64 << 20));
        }
    }
}

fn sa_allocation_cases(cases: &[(usize, Storage)], reads: usize, precisions: &[Precision]) {
    let capacity = cases.iter().map(|&(nodes, _)| nodes).max().unwrap();
    let device = CudaDevice::open_with_nodes(0, KernelKind::Sa, capacity).unwrap();
    let ctx = CudaContext::new(0).unwrap();
    for &(nodes, storage) in cases {
        for &precision in precisions {
            let graph = if storage == Storage::Dense {
                dense_graph(nodes, precision)
            } else {
                circulant(nodes, 20, precision)
            };
            let params = SampleParams {
                num_reads: reads,
                num_sweeps: 1,
                ..SampleParams::default()
            };
            let footprint = quip_solver_cuda::capacity::sa_footprint(
                ModelShape {
                    nodes,
                    couplers: graph.edges.len(),
                    max_degree: if storage == Storage::Dense {
                        nodes - 1
                    } else {
                        20
                    },
                },
                precision,
                storage,
                reads,
                1,
                &device.limits,
            );
            let before = cuda_pool::trim_and_reserved_bytes(&ctx);
            let reserved = Arc::new(AtomicUsize::new(0));
            let observer = AllocationAtLaunch {
                ctx: Arc::clone(&ctx),
                reserved: Arc::clone(&reserved),
            };
            tracing::subscriber::with_default(
                tracing_subscriber::registry().with(observer),
                || {
                    if precision == Precision::Float32 {
                        bench_many_real(&device, &graph, &params, footprint.instances).unwrap();
                    } else {
                        bench_many(
                            &device,
                            &graph,
                            &params,
                            KernelKind::Sa,
                            None,
                            footprint.instances,
                        )
                        .unwrap();
                    }
                },
            );
            assert_eq!(
                quip_solver_cuda::streaming::last_storage(&device),
                Some(storage)
            );
            let after = reserved.load(Ordering::SeqCst);
            assert_ne!(after, 0);
            let measured = after.checked_sub(before).unwrap();
            eprintln!(
                "sa storage={storage:?} precision={precision:?} measured={measured} footprint={}",
                footprint.total()
            );
            assert!(measured > 0);
            assert!(measured <= footprint.total());
            assert!(footprint.total() - measured <= measured / 10 + (64 << 20));
        }
    }
}

#[cfg(feature = "long-tests")]
fn dense_allocation_cases(device: CudaDevice, ctx: &Arc<CudaContext>) {
    let mut device = device;
    for nodes in [2_000usize, 8_000] {
        for precision in [
            Precision::Binary,
            Precision::Int8,
            Precision::Int32,
            Precision::Float32,
        ] {
            let graph = dense_graph(nodes, precision);
            if nodes == 2_000 || precision == Precision::Binary {
                measure_dense_allocation(&device, ctx, &graph, precision);
            }
            // N=8,000 wide matrices exceed the 48-instance admission budget.
            // This test-only snapshot admits exactly the one instance timed.
            let sms = device.limits.sm_count;
            device.limits.sm_count = 1;
            measure_dense_sweeps(&device, &graph, precision);
            device.limits.sm_count = sms;
        }
    }
}

fn dense_graph(nodes: usize, precision: Precision) -> IsingGraph {
    let mut edges = Vec::with_capacity(nodes * (nodes - 1) / 2);
    let mut j = Vec::with_capacity(edges.capacity());
    let mut rng = 19u64;
    for u in 0..nodes {
        for v in u + 1..nodes {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            edges.push((u, v));
            let sign = if rng & 1 == 0 { -1.0 } else { 1.0 };
            let magnitude = match precision {
                Precision::Binary => 1.0,
                Precision::Int8 => f64::from(u32::try_from(rng % 127 + 1).unwrap()),
                Precision::Int32 => f64::from(u32::try_from(rng % 873 + 128).unwrap()) / 1000.0,
                Precision::Float32 => std::f64::consts::SQRT_2,
            };
            j.push(sign * magnitude);
        }
    }
    let graph = IsingGraph::new(vec![0.0; nodes], j, edges);
    if precision != Precision::Float32 {
        let plan = coefficients::plan(KernelKind::Msa, &graph).unwrap();
        assert_eq!(Precision::from_plan(plan, true), precision);
    }
    graph
}

fn measure_dense_allocation(
    device: &CudaDevice,
    ctx: &Arc<CudaContext>,
    graph: &IsingGraph,
    precision: Precision,
) {
    let nodes = graph.num_nodes();
    let num_reads = msa_device_reads(&device.limits);
    let reserved_before = cuda_pool::trim_and_reserved_bytes(ctx);
    let footprint = msa_footprint(
        ModelShape {
            nodes,
            couplers: graph.edges.len(),
            max_degree: nodes - 1,
        },
        precision,
        Storage::Dense,
        num_reads,
        1,
        &device.limits,
    );
    let reserved = Arc::new(AtomicUsize::new(0));
    let observer = AllocationAtLaunch {
        ctx: Arc::clone(ctx),
        reserved: Arc::clone(&reserved),
    };
    let p = SampleParams {
        num_reads,
        num_sweeps: 1,
        sweeps_per_beta: 1,
        seed: 19,
        ..SampleParams::default()
    };
    tracing::subscriber::with_default(tracing_subscriber::registry().with(observer), || {
        dense_timing(device, graph, &p, precision, footprint.instances);
    });
    let reserved_after = reserved.load(Ordering::SeqCst);
    assert_ne!(reserved_after, 0);
    let measured = reserved_after.checked_sub(reserved_before).unwrap();
    let exact = footprint.total();
    eprintln!(
        "dense {precision:?} N={nodes} instances={} measured={measured} footprint={exact}",
        footprint.instances
    );
    assert!(
        measured <= exact,
        "dense allocation underestimated: {measured} > {exact}"
    );
    assert!(exact <= measured + measured / 10 + (64 << 20));
    ctx.synchronize().unwrap();
}

fn dense_timing(
    device: &CudaDevice,
    graph: &IsingGraph,
    params: &SampleParams,
    precision: Precision,
    instances: usize,
) -> quip_solver_cuda::streaming::DeviceTimings {
    if precision == Precision::Float32 {
        bench_many_real(device, graph, params, instances).unwrap().1
    } else {
        bench_many(device, graph, params, KernelKind::Msa, None, instances)
            .unwrap()
            .1
    }
}

// Subtract one-sweep from five-sweep CUDA event times to remove initialization
// and packing. Use three pairs at one instance and the device-selected reads.
#[cfg(feature = "long-tests")]
fn measure_dense_sweeps(device: &CudaDevice, graph: &IsingGraph, precision: Precision) {
    let num_reads = msa_device_reads(&device.limits);
    let mut differences = Vec::new();
    for _ in 0..3 {
        let mut p = SampleParams {
            num_reads,
            num_sweeps: 1,
            sweeps_per_beta: 1,
            beta_range: Some((0.1, 0.1)),
            seed: 19,
            ..SampleParams::default()
        };
        let one = dense_timing(device, graph, &p, precision, 1);
        p.num_sweeps = 5;
        p.sweeps_per_beta = 5;
        let five = dense_timing(device, graph, &p, precision, 1);
        let per_sweep = five.kernel_ns.checked_sub(one.kernel_ns).unwrap() / 4;
        differences.push(per_sweep);
        eprintln!(
            "dense {precision:?} timing N={} one_sweep_ns={} five_sweeps_ns={} per_sweep_ns={per_sweep}",
            graph.num_nodes(),
            one.kernel_ns,
            five.kernel_ns
        );
    }
    differences.sort_unstable();
    eprintln!(
        "dense {precision:?} timing N={} replicas={num_reads} instances=1 median_per_sweep_ns={}",
        graph.num_nodes(),
        differences[1]
    );
}

#[test]
#[ignore = "requires a CUDA GPU"]
fn dense_oversized_model_refused_before_allocation() {
    let device = CudaDevice::open_with_nodes(0, KernelKind::Msa, 2_000).unwrap();
    let limits = DeviceLimits {
        free_bytes: 64 << 20,
        ..device.limits
    };
    let device = device.with_limits_for_test(limits);
    let graph = circulant(2_000, 60, Precision::Binary);
    let p = SampleParams {
        num_reads: msa_device_reads(&device.limits),
        num_sweeps: 1,
        ..SampleParams::default()
    };
    let ctx = CudaContext::new(0).unwrap();
    let before = cuda_pool::trim_and_reserved_bytes(&ctx);
    let error =
        quip_solver_cuda::streaming::sample_one_real_forced(&device, &graph, &p, Storage::Dense)
            .unwrap_err();
    let SampleError::ModelExceedsDeviceMemory {
        nodes,
        couplers,
        required_bytes,
        available_bytes,
        instances,
    } = error
    else {
        panic!("unexpected refusal: {error}");
    };
    assert_eq!(
        (nodes, couplers, instances),
        (2_000, 60_000, device.max_sms)
    );
    assert!(required_bytes > available_bytes);
    assert_eq!(available_bytes, limits.usable_bytes());
    ctx.synchronize().unwrap();
    let after = cuda_pool::reserved_bytes(&ctx);
    assert!(after.saturating_sub(before) <= 2 << 20);
}

#[test]
#[ignore = "requires a CUDA GPU"]
fn degree_62_sparse_63_dense() {
    let device = CudaDevice::open_with_nodes(0, KernelKind::Msa, 1_000).unwrap();
    let p = SampleParams {
        num_reads: msa_device_reads(&device.limits),
        num_sweeps: 64,
        ..SampleParams::default()
    };
    // Low-density graph above degree 62 (N=1,000, deg=64, density 6.4%) stays Sparse.
    let sparse_graph = circulant(1_000, 64, Precision::Binary);
    sample_ising(&device, &sparse_graph, &p, KernelKind::Msa).unwrap();
    assert_eq!(
        quip_solver_cuda::streaming::last_storage(&device),
        Some(Storage::Sparse)
    );
    // High-density graph above the calibrated crossover (N=128, deg=64, density 50.4%) routes Dense.
    let dense_graph = circulant(128, 64, Precision::Binary);
    sample_ising(&device, &dense_graph, &p, KernelKind::Msa).unwrap();
    assert_eq!(
        quip_solver_cuda::streaming::last_storage(&device),
        Some(Storage::Dense)
    );
}

#[test]
#[ignore = "requires a CUDA GPU"]
fn probe_capacity_json_parses() {
    for (kernel, binary) in [
        (KernelKind::Sa, env!("CARGO_BIN_EXE_quip-cuda-sa")),
        (KernelKind::Gibbs, env!("CARGO_BIN_EXE_quip-cuda-gibbs")),
        (KernelKind::Msa, env!("CARGO_BIN_EXE_quip-cuda-msa")),
    ] {
        let output = std::process::Command::new(binary)
            .args(["--probe-capacity", "--json", "--device", "0"])
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{kernel:?}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let value: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(value["kernel"], kernel.name());
        let cells = value["cells"].as_array().unwrap();
        assert_eq!(cells.len(), 12);
        for precision in ["Binary", "Int8", "Int32", "Float32"] {
            assert_eq!(
                cells
                    .iter()
                    .filter(|cell| cell["precision"] == precision)
                    .count(),
                3
            );
        }
        assert_eq!(value["betas"], 64);
        let sms = value["sm_count"].as_u64().unwrap();
        assert_eq!(
            value["instances"],
            (sms / u64::try_from(kernel.sms_per_instance()).unwrap()).max(1)
        );
        if kernel == KernelKind::Msa {
            assert!(value["reads"] == 128 || value["reads"] == 64);
        } else {
            assert_eq!(value["reads"], 256);
        }
        for cell in cells {
            let slowdown = &cell["expected_slowdown"];
            assert!(slowdown.is_null() || slowdown.as_f64().is_some_and(|s| s > 0.0));
            assert!(cell["projected"].is_boolean());
        }
        let tiers = if kernel == KernelKind::Sa {
            ["local", "global", "dense"]
        } else {
            ["shared", "spill", "dense"]
        };
        for cell in cells {
            assert!(tiers.contains(&cell["tier"].as_str().unwrap()));
        }
    }
}

#[test]
#[ignore = "requires a CUDA GPU"]
fn probe_limit_runs_and_one_above_refuses() {
    use quip_solver_cuda::capacity::{msa_max_model, Connectivity};
    use quip_solver_cuda::streaming::sample_one_real;
    let device = CudaDevice::open_with_nodes(0, KernelKind::Msa, 5000).unwrap();
    let limits = DeviceLimits {
        free_bytes: 64 << 20,
        ..device.limits
    };
    let device = device.with_limits_for_test(limits);
    let p = SampleParams {
        num_reads: msa_device_reads(&device.limits),
        num_sweeps: 64,
        sweeps_per_beta: 1,
        seed: 19,
        ..SampleParams::default()
    };
    for conn in [Connectivity::Degree(20), Connectivity::Complete] {
        for precision in [Precision::Binary, Precision::Float32] {
            let shape = msa_max_model(conn, precision, p.num_reads, &limits);
            assert!(shape.nodes > 63);
            let graph = |n| match conn {
                Connectivity::Degree(d) => circulant(n, d, precision),
                Connectivity::Complete => dense_graph(n, precision),
            };
            let reads = sample_one_real(&device, &graph(shape.nodes), &p).unwrap();
            assert_eq!(reads.len(), p.num_reads);
            assert!(
                matches!(
                    sample_one_real(&device, &graph(shape.nodes + 1), &p),
                    Err(SampleError::ModelExceedsDeviceMemory { .. })
                ),
                "{conn:?} {precision:?}"
            );
        }
    }
}

#[test]
#[ignore = "requires a CUDA GPU"]
fn shared_spin_cap_is_counted_before_allocation() {
    use quip_solver_cuda::capacity::{msa_max_model, Connectivity};
    let device = CudaDevice::open_with_nodes(0, KernelKind::Msa, 5000).unwrap();
    let limits = DeviceLimits {
        free_bytes: 64 << 20,
        ..device.limits
    };
    let num_reads = msa_device_reads(&device.limits);
    let shape = msa_max_model(
        Connectivity::Degree(20),
        Precision::Binary,
        num_reads,
        &limits,
    );
    let mut device = device.with_limits_for_test(limits);
    device.msa_shared_spins_cap = Some(0);
    let p = SampleParams {
        num_reads,
        num_sweeps: 64,
        ..SampleParams::default()
    };
    assert!(matches!(
        sample_ising(
            &device,
            &circulant(shape.nodes, 20, Precision::Binary),
            &p,
            KernelKind::Msa
        ),
        Err(SampleError::ModelExceedsDeviceMemory { .. })
    ));
}

fn boundary_graph(
    conn: quip_solver_cuda::capacity::Connectivity,
    n: usize,
    precision: Precision,
) -> IsingGraph {
    use quip_solver_cuda::capacity::Connectivity;
    let mut g = match conn {
        Connectivity::Degree(d) => circulant(n, d, precision),
        Connectivity::Complete => dense_graph(n, precision),
    };
    for (i, h) in g.h.iter_mut().enumerate() {
        *h = match precision {
            Precision::Binary => 1.0,
            Precision::Int8 if conn == Connectivity::Complete => 1.0,
            Precision::Int8 if i % 2 == 0 => 0.016,
            // Force i32 deltas even for uncoupled SA (scaled field = 127).
            Precision::Int8 => -2.032,
            Precision::Int32 if i % 2 == 0 => 0.001,
            Precision::Int32 => 1.001,
            Precision::Float32 => std::f64::consts::SQRT_2,
        };
    }
    if precision != Precision::Float32 {
        assert_eq!(
            Precision::from_plan(coefficients::plan(KernelKind::Msa, &g).unwrap(), true),
            precision
        );
    }
    g
}

/// Use the real derived node cap, rather than lowering only the memory budget.
#[cfg(feature = "long-tests")]
#[test]
#[ignore = "requires a CUDA GPU"]
fn derived_node_boundaries_report_memory_before_node_caps() {
    for kernel in [KernelKind::Sa, KernelKind::Gibbs, KernelKind::Msa] {
        let mut device = CudaDevice::open_with_nodes(0, kernel, 5000).unwrap();
        let limits = DeviceLimits {
            free_bytes: if kernel == KernelKind::Sa {
                1 << 30
            } else {
                64 << 20
            },
            ..device.limits
        };
        device = device.with_limits_for_test(limits);
        let p = SampleParams {
            num_reads: if kernel == KernelKind::Msa {
                msa_device_reads(&limits)
            } else {
                2
            },
            num_sweeps: 64,
            sweeps_per_beta: 1,
            beta_range: Some((0.01, 0.1)),
            ..SampleParams::default()
        };
        check_derived_boundaries(device, kernel, &p, ALL_PRECISIONS);
    }
}

fn check_derived_boundaries(
    mut device: CudaDevice,
    kernel: KernelKind,
    p: &SampleParams,
    precisions: &[Precision],
) {
    use quip_solver_cuda::capacity::{max_model, Connectivity};
    use quip_solver_cuda::streaming::{sample_one, sample_one_real};
    let limits = device.limits;
    let ctx = CudaContext::new(device.device_index).unwrap();
    for conn in [Connectivity::Degree(0), Connectivity::Complete] {
        for &precision in precisions {
            let shape = max_model(kernel, conn, precision, p.num_reads, &limits);
            assert!(shape.nodes > 1, "{kernel:?} {conn:?} {precision:?}");
            eprintln!("boundary kernel={kernel:?} connectivity={conn:?} precision={precision:?} nodes={} reads={}", shape.nodes, p.num_reads);
            device.max_nodes = shape.nodes;
            let graph = |n| boundary_graph(conn, n, precision);
            let over = graph(shape.nodes + 1);
            let before = cuda_pool::trim_and_reserved_bytes(&ctx);
            let error = sample_one_real(&device, &over, p).unwrap_err();
            assert!(
                matches!(error, SampleError::ModelExceedsDeviceMemory { .. }),
                "{conn:?} {precision:?}: {error:?}"
            );
            if precision == Precision::Float32 {
                let error = bench_many_real(&device, &over, p, 1).unwrap_err();
                assert!(
                    matches!(error, SampleError::ModelExceedsDeviceMemory { .. }),
                    "{conn:?} {precision:?}: {error:?}"
                );
            }
            if precision != Precision::Float32 {
                assert!(matches!(
                    sample_one(&device, &over, p, kernel),
                    Err(SampleError::ModelExceedsDeviceMemory { .. })
                ));
                assert!(matches!(
                    bench_many(&device, &over, p, kernel, None, 1),
                    Err(SampleError::ModelExceedsDeviceMemory { .. })
                ));
            }
            ctx.synchronize().unwrap();
            let after = cuda_pool::reserved_bytes(&ctx);
            assert!(after.saturating_sub(before) <= 2 << 20);
            let fits = graph(shape.nodes);
            assert_eq!(
                sample_one_real(&device, &fits, p).unwrap().len(),
                p.num_reads
            );
            if precision == Precision::Float32 {
                assert_eq!(
                    bench_many_real(&device, &fits, p, 1).unwrap().0.len(),
                    p.num_reads
                );
            }
            if precision != Precision::Float32 {
                assert_eq!(
                    sample_one(&device, &fits, p, kernel).unwrap().len(),
                    p.num_reads
                );
                assert_eq!(
                    bench_many(&device, &fits, p, kernel, None, 1)
                        .unwrap()
                        .0
                        .len(),
                    p.num_reads
                );
            }
            device.max_nodes = shape.nodes - 1;
            assert!(matches!(
                sample_one_real(&device, &fits, p),
                Err(SampleError::GraphTooLarge { .. })
            ));
            if precision == Precision::Float32 {
                assert!(matches!(
                    bench_many_real(&device, &fits, p, 1),
                    Err(SampleError::GraphTooLarge { .. })
                ));
            } else {
                assert!(matches!(
                    bench_many(&device, &fits, p, kernel, None, 1),
                    Err(SampleError::GraphTooLarge { .. })
                ));
            }
        }
    }
}

fn check_small_derived_boundaries(kernel: KernelKind, precision: Precision, free_bytes: usize) {
    let device = CudaDevice::open_with_nodes(0, kernel, 8192).unwrap();
    let limits = DeviceLimits {
        free_bytes,
        ..device.limits
    };
    let params = SampleParams {
        num_reads: if kernel == KernelKind::Msa {
            msa_device_reads(&limits)
        } else {
            256
        },
        num_sweeps: 64,
        sweeps_per_beta: 1,
        beta_range: Some((0.01, 0.1)),
        ..SampleParams::default()
    };
    check_derived_boundaries(
        device.with_limits_for_test(limits),
        kernel,
        &params,
        &[precision],
    );
}

#[cfg(feature = "long-tests")]
#[test]
#[ignore = "requires a CUDA GPU"]
fn gibbs_binary_derived_boundary_long() {
    check_small_derived_boundaries(KernelKind::Gibbs, Precision::Binary, 48 << 20);
}

#[cfg(feature = "long-tests")]
#[test]
#[ignore = "requires a CUDA GPU"]
fn gibbs_int8_derived_boundary_long() {
    check_small_derived_boundaries(KernelKind::Gibbs, Precision::Int8, 48 << 20);
}

macro_rules! precision_tests {
    ($($module:ident => $precision:ident),+ $(,)?) => {
        $(mod $module {
            use super::*;

            #[test]
            #[ignore = "requires a CUDA GPU"]
            fn msa_allocation_ci() {
                let (device, ctx) = msa_sparse_allocation_cases(8192, &[20], &[Precision::$precision]);
                measure_dense_allocation(&device, &ctx, &dense_graph(96, Precision::$precision), Precision::$precision);
            }

            #[test]
            #[ignore = "requires a CUDA GPU"]
            fn sa_allocation_ci() {
                sa_allocation_cases(&[(5001, Storage::Sparse), (256, Storage::Dense)], 8, &[Precision::$precision]);
            }

            #[test]
            #[ignore = "requires a CUDA GPU"]
            fn gibbs_allocation_ci() {
                gibbs_allocation_cases(&[(4000, Storage::Sparse), (4801, Storage::Sparse), (256, Storage::Dense)], 8, &[Precision::$precision]);
            }

            #[test]
            #[ignore = "requires a CUDA GPU"]
            fn sa_derived_boundary_ci() { check_small_derived_boundaries(KernelKind::Sa, Precision::$precision, 64 << 20); }

            #[test]
            #[ignore = "requires a CUDA GPU"]
            fn gibbs_derived_boundary_ci() {
                let mib = if matches!(Precision::$precision, Precision::Binary | Precision::Int8) { 41 } else { 48 };
                check_small_derived_boundaries(KernelKind::Gibbs, Precision::$precision, mib << 20);
            }

            #[test]
            #[ignore = "requires a CUDA GPU"]
            fn msa_derived_boundary_ci() { check_small_derived_boundaries(KernelKind::Msa, Precision::$precision, 64 << 20); }
        })+
    };
}

precision_tests! { binary => Binary, int8 => Int8, int32 => Int32, float32 => Float32 }
