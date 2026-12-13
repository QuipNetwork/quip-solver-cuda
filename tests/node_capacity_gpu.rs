//! GPU-gated checks that a resolved node capacity reaches the kernel.
//!
//! Ignored by default: these need a real CUDA device. Run with
//! `cargo test --release --test node_capacity_gpu -- --ignored`.
//!
//! Every bound asserted here was measured on an NVIDIA RTX A4000. See
//! `docs/superpowers/specs/2026-08-06-configurable-node-capacity-design.md`
//! for the sweep those numbers come from.

use quip_solver_cuda::capacity::GIBBS_DEFAULT_NODES;
use quip_solver_cuda::capacity::{msa_max_nodes, MSA_DEFAULT_NODES, MSA_MAX_READS};
use quip_solver_cuda::cuda_device::CudaDevice;
use quip_solver_cuda::sampler::sample_ising;
use quip_solver_cuda::{IsingGraph, KernelKind, SampleParams};

/// Pegasus P16 has 5640 nodes, above both shipped defaults (5000 / 4800).
/// Both kernels must compile and open there, which is the whole point of the
/// change.
#[test]
#[ignore = "requires a CUDA GPU"]
fn sa_and_gibbs_open_at_pegasus_scale() {
    if CudaDevice::device_count().unwrap_or(0) == 0 {
        eprintln!("no CUDA device visible; skipping");
        return;
    }

    let sa = CudaDevice::open_with_nodes(0, KernelKind::Sa, 5640).expect("SA at 5640");
    assert_eq!(sa.max_nodes, 5640);

    let gibbs = CudaDevice::open_with_nodes(0, KernelKind::Gibbs, 5640).expect("Gibbs at 5640");
    assert_eq!(gibbs.max_nodes, 5640);
}

/// msa keeps the first spins in dynamic shared memory and spills the rest.
/// An A4000 opts in to 101376 bytes, which `capacity::msa_shared_spins` puts
/// at 5791 spins for two replica words, so Pegasus P16 spills a few hundred
/// spins. The open also refuses a loaded kernel whose static shared size
/// exceeds `MSA_STATIC_SHARED_BYTES`.
#[test]
#[ignore = "requires a CUDA GPU"]
fn msa_opens_at_pegasus_scale() {
    if CudaDevice::device_count().unwrap_or(0) == 0 {
        eprintln!("no CUDA device visible; skipping");
        return;
    }

    let dev = CudaDevice::open_with_nodes(0, KernelKind::Msa, 5640).expect("msa at 5640");
    assert_eq!(dev.max_nodes, 5640);
}

/// Spins past the shared-memory budget spill to global memory, so msa
/// opens far above it; the device memory budget is named in the error.
#[test]
#[ignore = "requires a CUDA GPU"]
fn msa_opens_beyond_shared_memory_and_refuses_above_the_device_budget() {
    if CudaDevice::device_count().unwrap_or(0) == 0 {
        eprintln!("no CUDA device visible; skipping");
        return;
    }

    let dev = CudaDevice::open_with_nodes(0, KernelKind::Msa, 65536).expect("msa at 65536");
    assert_eq!(dev.max_nodes, 65536);
    let requested = msa_max_nodes(&dev.limits, MSA_MAX_READS) + 1;
    let err = CudaDevice::open_with_nodes(0, KernelKind::Msa, requested)
        .expect_err("msa above the device budget must fail at open");
    let msg = err.to_string();
    assert!(
        msg.contains(&requested.to_string()),
        "message must name the request: {msg}"
    );
    assert!(
        msg.contains("memory budget"),
        "message must name the bound: {msg}"
    );
}

/// A sparse star graph whose hub exceeds `capacity::MSA_MAX_DEGREE` (62)
/// stays on sparse storage via the wide 25-plane counter instead of spilling
/// to an `O(N^2)` dense matrix.
#[test]
#[ignore = "requires a CUDA GPU"]
fn msa_routes_a_spin_with_more_than_sixty_two_neighbours() {
    if CudaDevice::device_count().unwrap_or(0) == 0 {
        eprintln!("no CUDA device visible; skipping");
        return;
    }

    let device = CudaDevice::open_with_nodes(0, KernelKind::Msa, MSA_DEFAULT_NODES)
        .expect("msa opens at its default");
    // A star: node 0 has 63 neighbours, low density (63 / 2016 = 3.1%).
    let edges: Vec<(usize, usize)> = (1..=63).map(|i| (0, i)).collect();
    let graph = IsingGraph::new(vec![0.0; 64], vec![1.0; 63], edges);
    let params = SampleParams {
        num_reads: 8,
        num_sweeps: 16,
        seed: 1,
        ..Default::default()
    };
    let reads = sample_ising(&device, &graph, &params, KernelKind::Msa).unwrap();
    assert_eq!(reads.len(), 8);
    assert_eq!(
        quip_solver_cuda::streaming::last_storage(&device),
        Some(quip_solver_cuda::capacity::Storage::Sparse)
    );
}

/// A 20,000-node hub graph (degree-200 hub + ring) stays on sparse storage
/// with DRAM spin spillover without OOM, while a 128-node complete graph
/// routes automatically to dense storage.
#[test]
#[ignore = "requires a CUDA GPU"]
fn msa_hub_graph_stays_sparse_and_dense_graph_spills_to_dense() {
    if CudaDevice::device_count().unwrap_or(0) == 0 {
        eprintln!("no CUDA device visible; skipping");
        return;
    }

    let device =
        CudaDevice::open_with_nodes(0, KernelKind::Msa, 20_000).expect("msa opens at 20,000 nodes");
    let mut edges: Vec<(usize, usize)> = (1..=200).map(|i| (0, i)).collect();
    for i in 1..20_000 {
        let next = if i + 1 == 20_000 { 1 } else { i + 1 };
        edges.push((i, next));
    }
    let hub_graph = IsingGraph::new(vec![0.0; 20_000], vec![1.0; edges.len()], edges);
    let params = SampleParams {
        num_reads: 64,
        num_sweeps: 8,
        sweeps_per_beta: 4,
        seed: 3,
        ..Default::default()
    };
    let hub_reads = sample_ising(&device, &hub_graph, &params, KernelKind::Msa).unwrap();
    assert_eq!(hub_reads.len(), 64);
    assert_eq!(
        quip_solver_cuda::streaming::last_storage(&device),
        Some(quip_solver_cuda::capacity::Storage::Sparse)
    );

    let k128_edges: Vec<(usize, usize)> = (0..128)
        .flat_map(|u| ((u + 1)..128).map(move |v| (u, v)))
        .collect();
    let k128 = IsingGraph::new(vec![0.0; 128], vec![1.0; k128_edges.len()], k128_edges);
    let dense_reads = sample_ising(&device, &k128, &params, KernelKind::Msa).unwrap();
    assert_eq!(dense_reads.len(), 64);
    assert_eq!(
        quip_solver_cuda::streaming::last_storage(&device),
        Some(quip_solver_cuda::capacity::Storage::Dense)
    );
}

/// Gibbs uses its shared prefix above the static mining threshold.
#[test]
#[ignore = "requires a CUDA GPU"]
fn gibbs_opens_well_above_the_shared_default() {
    if CudaDevice::device_count().unwrap_or(0) == 0 {
        eprintln!("no CUDA device visible; skipping");
        return;
    }

    let dev = CudaDevice::open_with_nodes(0, KernelKind::Gibbs, 32768).expect("Gibbs at 32768");
    assert_eq!(dev.max_nodes, 32768);
}

/// Opening sets an optional cap. Per-model admission checks memory later.
#[test]
#[ignore = "requires a CUDA GPU"]
fn sa_large_node_cap_does_not_compile_a_large_local_frame() {
    let device = CudaDevice::open_with_nodes(0, KernelKind::Sa, 10_000_000).unwrap();
    assert_eq!(device.max_nodes, 10_000_000);
}

/// SA now reaches far past its old 8192 cap. 16384 was the original
/// `CUDA_ERROR_ILLEGAL_ADDRESS` repro and must open cleanly.
#[test]
#[ignore = "requires a CUDA GPU"]
fn sa_opens_at_the_original_illegal_address_repro() {
    if CudaDevice::device_count().unwrap_or(0) == 0 {
        eprintln!("no CUDA device visible; skipping");
        return;
    }

    let dev = CudaDevice::open_with_nodes(0, KernelKind::Sa, 16384).expect("SA at 16384");
    assert_eq!(dev.max_nodes, 16384);
}

/// Gibbs opens beyond the old shared ceiling; admission checks each model.
#[test]
#[ignore = "requires a CUDA GPU"]
fn gibbs_opens_beyond_the_shared_budget() {
    let device = CudaDevice::open_with_nodes(0, KernelKind::Gibbs, 65536).unwrap();
    assert_eq!(device.max_nodes, 65536);
}

/// Two capacities in one process must both load the kernel they asked for. A
/// cache key that ignored capacity would serve the first PTX to the second
/// open, and the kernel would write past a state array sized for the smaller
/// run with no error.
#[test]
#[ignore = "requires a CUDA GPU"]
fn two_capacities_in_one_process_do_not_cross_serve() {
    if CudaDevice::device_count().unwrap_or(0) == 0 {
        eprintln!("no CUDA device visible; skipping");
        return;
    }

    let small = CudaDevice::open_with_nodes(0, KernelKind::Gibbs, GIBBS_DEFAULT_NODES)
        .expect("Gibbs at the default");
    assert_eq!(small.max_nodes, GIBBS_DEFAULT_NODES);

    let large = CudaDevice::open_with_nodes(0, KernelKind::Gibbs, 16384).expect("Gibbs at 16384");
    assert_eq!(large.max_nodes, 16384);
}
