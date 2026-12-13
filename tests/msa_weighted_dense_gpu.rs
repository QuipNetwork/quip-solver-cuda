//! QUI-2554: weighted msa on small, dense models. `#[ignore]`: run with
//! `make test-gpu`.

use quip_protocol::scoring::energy_milli;
use quip_solver_cuda::cuda_device::{CudaDevice, MsaLane};
use quip_solver_cuda::sampler::sample_ising;
use quip_solver_cuda::streaming::bench_one;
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

/// One and two replica words.
fn read_counts() -> Vec<usize> {
    vec![64, 128]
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

fn anneal(num_reads: usize, num_sweeps: usize) -> SampleParams {
    SampleParams {
        num_reads,
        num_sweeps,
        sweeps_per_beta: 4,
        ..SampleParams::default()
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
            eprintln!(
                "{lane:?} at {num_reads} reads: {} distinct states",
                distinct(&reads)
            );
            // Above three quarters: two replicas that share a draw, such as
            // the same lane of two words, leave half at most.
            assert!(
                distinct(&reads) * 4 >= num_reads * 3,
                "{lane:?} at {num_reads} reads: {} distinct states",
                distinct(&reads)
            );
        }
    }
}

/// A seed gives the same reads again on the weighted kernels, and another
/// seed gives different ones. The anneal is hot and short, so two seeds
/// agree by chance on no read.
#[test]
#[serial]
#[ignore = "requires CUDA GPU; run with make test-gpu"]
fn weighted_reads_repeat_for_a_seed() {
    let g = dense_weighted(20);
    for lane in [MsaLane::I32, MsaLane::F32] {
        for num_reads in read_counts() {
            let spins = |seed: u64| -> Vec<Vec<i8>> {
                let params = SampleParams {
                    num_reads,
                    num_sweeps: 8,
                    beta_range: Some((0.01, 0.02)),
                    seed,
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
                reads.into_iter().map(|r| r.spins).collect()
            };
            let first = spins(11);
            assert_eq!(first, spins(11), "{lane:?} at {num_reads} reads");
            assert_ne!(first, spins(12), "{lane:?} at {num_reads} reads");
        }
    }
}

/// `K_20` weighted, 64 reads, 2,000 sweeps: the QUI-2554 workload. With one
/// thread for each replica word, msa took many times the kernel time of sa.
/// On an RTX A4000 msa now takes about 1.3 times the time of sa.
#[test]
#[serial]
#[ignore = "requires CUDA GPU; run with make test-gpu"]
fn weighted_dense_kernel_time_stays_near_sa() {
    let g = dense_weighted(20);
    let params = anneal(64, 2000);
    let time = |kind, lane| {
        let _warm = bench_one(device(kind), &g, &params, kind, lane).expect("warm-up");
        (0..5)
            .map(|_| {
                bench_one(device(kind), &g, &params, kind, lane)
                    .expect("run")
                    .1
                    .kernel_ns
            })
            .min()
            .unwrap()
    };
    let msa = time(KernelKind::Msa, Some(MsaLane::I32));
    let sa = time(KernelKind::Sa, None);
    eprintln!("K_20 weighted, 64 reads, 2000 sweeps: msa {msa} ns, sa {sa} ns");
    // The defect was a factor of 14. Twice sa leaves room for the two
    // kernels to move against each other.
    assert!(msa <= 2 * sa, "msa {msa} ns is more than twice sa {sa} ns");
}

/// Each run of 8 reads is one byte of a replica word, the smallest unit a
/// thread owns. Every such byte must hold a read at `expected`, so a broken
/// chunk, half word or word cannot hide behind one good lane.
fn assert_every_chunk_reaches(reads: &[SamplerResult], expected: i64, context: &str) {
    for (chunk, eight) in reads.chunks(8).enumerate() {
        assert!(
            eight.iter().any(|r| r.energy_milli == expected),
            "{context}: no read of byte {chunk} is at {expected}"
        );
    }
}

/// A ring of `ring` spins has two colour classes of `ring / 2`. The last spin
/// joins spins 0 and 1, so it is alone in a third class. At 64 reads the
/// classes of 20, 64 and 100 take the byte mode at 1, 2 and 4 bytes, the
/// class of 200 takes whole words, and the single spin takes the lane mode.
#[test]
#[serial]
#[ignore = "requires CUDA GPU; run with make test-gpu"]
fn weighted_class_sizes_of_every_layout_reach_the_aligned_ground_state() {
    for ring in [40, 128, 200, 400] {
        let mut edges: Vec<(usize, usize)> = (0..ring).map(|i| (i, (i + 1) % ring)).collect();
        edges.extend([(ring, 0), (ring, 1)]);
        let w = [0.25, 0.5, 0.75, 1.0, 1.25, 1.75];
        let j: Vec<f64> = (0..edges.len()).map(|k| -w[(k * 5 + 1) % 6]).collect();
        let g = IsingGraph::new(vec![0.5; ring + 1], j, edges);
        let expected = energy_milli(&vec![-1i8; ring + 1], &g.h, &g.j, &g.edges);
        for lane in [MsaLane::I32, MsaLane::F32] {
            for num_reads in read_counts() {
                let (reads, _) = bench_one(
                    device(KernelKind::Msa),
                    &g,
                    &anneal(num_reads, 1024),
                    KernelKind::Msa,
                    Some(lane),
                )
                .expect("mixed classes");
                assert_every_chunk_reaches(
                    &reads,
                    expected,
                    &format!("ring {ring}, {lane:?}, {num_reads} reads"),
                );
            }
        }
    }
}

/// The kernel packs the field sums of a word into lanes of 8, 16 or 32 bits,
/// by the largest `|h| + sum |J|` of a spin in integer units. The scales 12 and
/// 1200 put that above 255 and above 65,535. The third decimal keeps the
/// coefficients from sharing a factor that would shrink them again.
#[test]
#[serial]
#[ignore = "requires CUDA GPU; run with make test-gpu"]
fn weighted_wide_fields_reach_the_aligned_ground_state() {
    let ring = 400;
    for scale in [12.0, 1200.0] {
        let mut edges: Vec<(usize, usize)> = (0..ring).map(|i| (i, (i + 1) % ring)).collect();
        edges.extend([(ring, 0), (ring, 1)]);
        let w = [0.25, 0.5, 0.75, 1.0, 1.25, 1.75];
        let jitter = [0.0, 0.001, 0.002, 0.003, 0.004, 0.005, 0.006];
        let j: Vec<f64> = (0..edges.len())
            .map(|k| -(w[(k * 5 + 1) % 6] * scale + jitter[k % 7]))
            .collect();
        let g = IsingGraph::new(vec![0.5 * scale; ring + 1], j, edges);
        let expected = energy_milli(&vec![-1i8; ring + 1], &g.h, &g.j, &g.edges);
        for lane in [MsaLane::I32, MsaLane::F32] {
            for num_reads in read_counts() {
                let (reads, _) = bench_one(
                    device(KernelKind::Msa),
                    &g,
                    &anneal(num_reads, 1024),
                    KernelKind::Msa,
                    Some(lane),
                )
                .expect("wide fields");
                assert_every_chunk_reaches(
                    &reads,
                    expected,
                    &format!("scale {scale}, {lane:?}, {num_reads} reads"),
                );
            }
        }
    }
}

/// Spin 12 has a field and no edge. Five reads is not a multiple of 8.
#[test]
#[serial]
#[ignore = "requires CUDA GPU; run with make test-gpu"]
fn weighted_isolated_spin_and_odd_read_count() {
    let base = dense_weighted(12);
    let mut h = base.h.clone();
    h.push(1.5);
    let g = IsingGraph::new(h, base.j.clone(), base.edges.to_vec());
    for lane in [MsaLane::I32, MsaLane::F32] {
        let (reads, _) = bench_one(
            device(KernelKind::Msa),
            &g,
            &anneal(5, 1024),
            KernelKind::Msa,
            Some(lane),
        )
        .expect("isolated spin");
        assert_eq!(reads.len(), 5);
        assert!(
            reads.iter().all(|r| r.spins[12] == -1),
            "the isolated spin opposes its field"
        );
        assert_eq!(
            reads.iter().map(|r| r.energy_milli).min().unwrap(),
            brute_force_min(&g)
        );
    }
}

/// QUI-2554 finding 7: at a raised cap, 128 of 128 reads were one state above
/// the optimum that sa finds. `K_40` has degree 39 and `K_61` has degree 60.
#[test]
#[serial]
#[ignore = "requires CUDA GPU; run with make test-gpu"]
fn weighted_dense_models_up_to_degree_60_match_sa() {
    let params = anneal(64, 2000);
    for n in [40, 61] {
        let g = dense_weighted(n);
        let best = |kind| {
            sample_ising(device(kind), &g, &params, kind)
                .expect("solves")
                .iter()
                .map(|r| r.energy_milli)
                .min()
                .unwrap()
        };
        let (msa, sa) = (best(KernelKind::Msa), best(KernelKind::Sa));
        eprintln!("K_{n}: best energy msa {msa}, sa {sa}");
        assert!(msa <= sa, "K_{n}: msa {msa} is above sa {sa}");
    }
}

/// One job uses the block for itself: 1,024 replicas of `K_20` run as 16
/// replica words. Sixteen times the reads must cost less than four times the
/// time.
#[test]
#[serial]
#[ignore = "requires CUDA GPU; run with make test-gpu"]
fn a_small_model_serves_1024_reads_from_one_block() {
    let g = dense_weighted(20);
    let run = |num_reads: usize, beta_range| {
        let params = SampleParams {
            num_reads,
            num_sweeps: 2000,
            sweeps_per_beta: 4,
            beta_range,
            ..SampleParams::default()
        };
        bench_one(
            device(KernelKind::Msa),
            &g,
            &params,
            KernelKind::Msa,
            Some(MsaLane::I32),
        )
        .expect("runs")
    };
    for num_reads in [256, 1024] {
        let (reads, _) = run(num_reads, Some((0.05, 0.05)));
        assert_eq!(reads.len(), num_reads);
        assert!(
            distinct(&reads) >= num_reads / 2,
            "{num_reads} reads: {} distinct",
            distinct(&reads)
        );
    }
    let _warm = run(64, None);
    let narrow = run(64, None).1.kernel_ns;
    let wide = run(1024, None).1.kernel_ns;
    eprintln!("K_20: 64 reads {narrow} ns, 1024 reads {wide} ns");
    assert!(
        wide <= 4 * narrow,
        "1024 reads take {wide} ns against {narrow} ns for 64"
    );
}

/// A model too large for shared memory at 16 words keeps part of its state
/// in device memory and still serves 1,024 reads.
#[test]
#[serial]
#[ignore = "requires CUDA GPU; run with make test-gpu"]
fn a_large_model_serves_1024_reads_with_spilled_state() {
    let n = 4000;
    let edges: Vec<(usize, usize)> = (0..n).map(|i| (i, (i + 1) % n)).collect();
    let g = IsingGraph::new(vec![0.5; n], vec![-0.75; n], edges);
    let params = SampleParams {
        num_reads: 1024,
        num_sweeps: 64,
        ..SampleParams::default()
    };
    // 4,000 spins at 16 words need 520 KB, past any device's shared memory.
    let reads = sample_ising(device(KernelKind::Msa), &g, &params, KernelKind::Msa)
        .expect("1,024 reads run");
    assert_eq!(reads.len(), 1024);
    // The fields favour -1 and the bonds align the ring: -1.25 for each spin.
    let ground = -1000 * i64::try_from(n).unwrap() * 5 / 4;
    let best = reads.iter().map(|r| r.energy_milli).min().unwrap();
    assert!(
        best <= ground * 9 / 10,
        "best {best} against ground {ground}"
    );
}

/// Every replica word of a job above 128 reads anneals. A ring of 40 spins
/// with the fields against it has the aligned ground state, and 200 reads
/// leave the last word part used.
#[test]
#[serial]
#[ignore = "requires CUDA GPU; run with make test-gpu"]
fn every_word_of_a_many_read_job_reaches_the_ground_state() {
    let ring = 40;
    let edges: Vec<(usize, usize)> = (0..ring).map(|i| (i, (i + 1) % ring)).collect();
    let w = [0.25, 0.5, 0.75, 1.0, 1.25, 1.75];
    let j: Vec<f64> = (0..ring).map(|k| -w[(k * 5 + 1) % 6]).collect();
    let g = IsingGraph::new(vec![0.5; ring], j, edges);
    let expected = energy_milli(&vec![-1i8; ring], &g.h, &g.j, &g.edges);
    for lane in [MsaLane::I32, MsaLane::F32] {
        for num_reads in [200, 512, 1024] {
            let (reads, _) = bench_one(
                device(KernelKind::Msa),
                &g,
                &anneal(num_reads, 1024),
                KernelKind::Msa,
                Some(lane),
            )
            .expect("many reads");
            assert_eq!(reads.len(), num_reads);
            assert_every_chunk_reaches(&reads, expected, &format!("{lane:?}, {num_reads} reads"));
        }
    }
}

/// Byte mode on spins of more than 20 neighbours. Each side of `K_30,30` is
/// one colour class of 30 spins, and every spin has 30 neighbours. The scale
/// of 1 takes the 16-bit lanes and the scale of 200 the 32-bit lanes. The unit model takes the weighted kernel
/// because its degree is above 20.
#[test]
#[serial]
#[ignore = "requires CUDA GPU; run with make test-gpu"]
fn dense_bipartite_models_reach_the_aligned_ground_state() {
    let side = 30;
    let edges: Vec<(usize, usize)> = (0..side)
        .flat_map(|u| (side..2 * side).map(move |v| (u, v)))
        .collect();
    let w = [0.25, 0.5, 0.75, 1.0, 1.25, 1.75];
    let jitter = [0.0, 0.001, 0.002, 0.003, 0.004, 0.005, 0.006];
    for scale in [1.0, 200.0] {
        let j: Vec<f64> = (0..edges.len())
            .map(|k| -(w[(k * 5 + 1) % 6] * scale + jitter[k % 7]))
            .collect();
        let g = IsingGraph::new(vec![0.5 * scale; 2 * side], j, edges.clone());
        let expected = energy_milli(&vec![-1i8; 2 * side], &g.h, &g.j, &g.edges);
        for lane in [MsaLane::I32, MsaLane::F32] {
            for num_reads in read_counts() {
                let (reads, _) = bench_one(
                    device(KernelKind::Msa),
                    &g,
                    &anneal(num_reads, 1024),
                    KernelKind::Msa,
                    Some(lane),
                )
                .expect("dense bipartite");
                assert_every_chunk_reaches(
                    &reads,
                    expected,
                    &format!("scale {scale}, {lane:?}, {num_reads} reads"),
                );
            }
        }
    }
    let unit = IsingGraph::new(vec![1.0; 2 * side], vec![-1.0; edges.len()], edges);
    let expected = energy_milli(&vec![-1i8; 2 * side], &unit.h, &unit.j, &unit.edges);
    let reads = sample_ising(
        device(KernelKind::Msa),
        &unit,
        &anneal(64, 1024),
        KernelKind::Msa,
    )
    .expect("a unit model of degree 30");
    assert_every_chunk_reaches(&reads, expected, "unit K_30,30");
}

/// Weighted sparse MSA past degree 62 (`K_71`, degree 70) across Int8, Wide, and
/// Float32 forced onto `Storage::Sparse` matches SA ground quality and keeps all
/// reads distinct at fixed hot beta.
#[test]
#[serial]
#[ignore = "requires CUDA GPU; run with make test-gpu"]
fn weighted_sparse_above_degree_62_matches_sa() {
    use quip_solver_cuda::capacity::Storage;
    use quip_solver_cuda::streaming::sample_one_real_forced;

    let n = 71;
    let wide = dense_weighted(n);
    let mut edges = Vec::with_capacity(n * (n - 1) / 2);
    for u in 0..n {
        for v in (u + 1)..n {
            edges.push((u, v));
        }
    }
    let int8_graph = IsingGraph::new(vec![2.0; n], vec![-3.0; edges.len()], edges.clone());
    let real_graph = IsingGraph::new(
        vec![std::f64::consts::FRAC_1_SQRT_2; n],
        vec![-std::f64::consts::SQRT_2; edges.len()],
        edges,
    );

    let sa_best = sample_ising(
        device(KernelKind::Sa),
        &wide,
        &anneal(64, 2000),
        KernelKind::Sa,
    )
    .unwrap()
    .iter()
    .map(|r| r.energy_milli)
    .min()
    .unwrap();
    let msa_wide = sample_one_real_forced(
        device(KernelKind::Msa),
        &wide,
        &anneal(64, 2000),
        Storage::Sparse,
    )
    .expect("wide K_71 sparse");
    let msa_best = msa_wide
        .iter()
        .map(|r| energy_milli(&r.spins, &wide.h, &wide.j, &wide.edges))
        .min()
        .unwrap();
    assert!(
        msa_best <= sa_best + 5_000,
        "wide K_71 sparse best {msa_best} trailed SA {sa_best}"
    );

    let int8_expected = energy_milli(
        &vec![-1i8; n],
        &int8_graph.h,
        &int8_graph.j,
        &int8_graph.edges,
    );
    let int8_reads = sample_one_real_forced(
        device(KernelKind::Msa),
        &int8_graph,
        &anneal(64, 512),
        Storage::Sparse,
    )
    .expect("int8 K_71 sparse");
    assert_eq!(
        int8_reads
            .iter()
            .map(|r| energy_milli(&r.spins, &int8_graph.h, &int8_graph.j, &int8_graph.edges))
            .min()
            .unwrap(),
        int8_expected,
        "int8 K_71 sparse ground state"
    );

    let real_expected = energy_milli(
        &vec![-1i8; n],
        &real_graph.h,
        &real_graph.j,
        &real_graph.edges,
    );
    let real_reads = sample_one_real_forced(
        device(KernelKind::Msa),
        &real_graph,
        &anneal(64, 512),
        Storage::Sparse,
    )
    .expect("real K_71 sparse");
    assert_eq!(
        real_reads
            .iter()
            .map(|r| energy_milli(&r.spins, &real_graph.h, &real_graph.j, &real_graph.edges))
            .min()
            .unwrap(),
        real_expected,
        "real K_71 sparse ground state"
    );

    let hot = SampleParams {
        num_reads: 64,
        num_sweeps: 32,
        sweeps_per_beta: 4,
        beta_range: Some((0.005, 0.005)),
        seed: 17,
        ..Default::default()
    };
    for (name, g) in [
        ("wide", &wide),
        ("int8", &int8_graph),
        ("real", &real_graph),
    ] {
        let reads = sample_one_real_forced(device(KernelKind::Msa), g, &hot, Storage::Sparse)
            .unwrap_or_else(|e| panic!("{name} K_71 hot: {e}"));
        let uniq = reads
            .iter()
            .map(|r| &r.spins)
            .collect::<std::collections::HashSet<_>>()
            .len();
        assert_eq!(uniq, 64, "{name} K_71 sparse reads merged");
    }
}

/// Where msa loses its advantage over sa. Prints one line for each degree and
/// asserts nothing: the benchmark page records the table.
#[cfg(feature = "long-tests")]
#[test]
#[serial]
#[ignore = "requires CUDA GPU; run with make test-long"]
fn print_kernel_time_by_degree() {
    let params = anneal(64, 2000);
    for n in [6, 11, 16, 18, 21, 31, 41, 51, 61] {
        let g = dense_weighted(n);
        let time = |kind, lane| {
            (0..3)
                .map(|_| {
                    bench_one(device(kind), &g, &params, kind, lane)
                        .expect("run")
                        .1
                        .kernel_ns
                })
                .min()
                .unwrap()
        };
        eprintln!(
            "degree {}: msa i32 {} ns, msa f32 {} ns, sa {} ns",
            n - 1,
            time(KernelKind::Msa, Some(MsaLane::I32)),
            time(KernelKind::Msa, Some(MsaLane::F32)),
            time(KernelKind::Sa, None)
        );
    }
}

/// The measurement behind `capacity::msa_weighted_lane`. `copies` disjoint
/// copies of `K_n` give colour classes of `copies` spins at degree `n - 1`.
/// Prints one line for each size and asserts nothing: the benchmark page
/// records the table.
#[cfg(feature = "long-tests")]
#[test]
#[serial]
#[ignore = "requires CUDA GPU; run with make test-long"]
fn print_lane_time_by_class_size() {
    const VALS: [f64; 6] = [-2.0, -1.25, -0.5, 0.25, 1.0, 1.75];
    for (n, reads) in [(6usize, 64usize), (20, 64), (20, 128), (20, 1024)] {
        for copies in [1usize, 2, 4, 8, 16, 32, 64, 128] {
            if reads == 1024 && copies > 8 {
                continue;
            }
            let mut edges = Vec::new();
            for c in 0..copies {
                for u in 0..n {
                    for v in (u + 1)..n {
                        edges.push((c * n + u, c * n + v));
                    }
                }
            }
            let j = (0..edges.len()).map(|k| VALS[(k * 7 + 2) % 6]).collect();
            let h = (0..n * copies).map(|i| VALS[(i * 5 + 1) % 6]).collect();
            let g = IsingGraph::new(h, j, edges);
            let params = anneal(reads, 1000);
            let time = |lane| {
                (0..5)
                    .map(|_| {
                        bench_one(device(KernelKind::Msa), &g, &params, KernelKind::Msa, lane)
                            .expect("run")
                            .1
                            .kernel_ns
                    })
                    .min()
                    .unwrap()
            };
            let i = time(Some(MsaLane::I32));
            let f = time(Some(MsaLane::F32));
            eprintln!(
                "degree {} reads {reads} class {copies} words {}: i32 {i} ns, f32 {f} ns",
                n - 1,
                reads.div_ceil(64)
            );
        }
    }
}
