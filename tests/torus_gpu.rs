// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2025 QUIP Protocol Contributors

//! GPU and CLI integration tests for `quip-cuda-torus` (`kernels/torus.cu`).

use quip_protocol::scoring::energy_milli;
use quip_solver_core::{IsingGraph, SampleParams, Sampler};
use quip_solver_cuda::torus::{TorusSampler, TorusStorage};
use serial_test::serial;
use std::collections::BTreeSet;

fn make_2d_torus(side: usize, field_mag: f64, seed: u64) -> IsingGraph {
    let n = side * side;
    let mut edges = Vec::with_capacity(2 * n);
    let mut j = Vec::with_capacity(2 * n);
    let mut state = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut next_u64 = || {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    };
    let idx = |r: usize, c: usize| (r % side) * side + (c % side);
    for r in 0..side {
        for c in 0..side {
            edges.push((idx(r, c), idx(r, c + 1)));
            j.push(if next_u64() & 1 == 0 { 1.0 } else { -1.0 });
            edges.push((idx(r, c), idx(r + 1, c)));
            j.push(if next_u64() & 1 == 0 { 1.0 } else { -1.0 });
        }
    }
    let h = if field_mag == 0.0 {
        vec![0.0; n]
    } else {
        (0..n)
            .map(|_| match next_u64() % 3 {
                0 => -field_mag,
                1 => 0.0,
                _ => field_mag,
            })
            .collect()
    };
    IsingGraph::new(h, j, edges)
}

#[test]
#[ignore = "needs a CUDA device"]
#[serial]
fn finds_ground_state_with_fields_and_is_deterministic() {
    let edges = vec![
        (0, 1),
        (1, 2),
        (2, 0),
        (2, 3),
        (3, 4),
        (4, 5),
        (5, 3),
        (0, 5),
        (1, 4),
    ];
    let j = vec![1.0, 1.0, 1.0, -0.5, 0.75, 1.0, -1.0, 0.25, 0.5];
    let h = vec![0.3, -0.2, 0.0, 0.1, -0.4, 0.25];
    let graph = IsingGraph::new(h.clone(), j.clone(), edges.clone());
    let best = (0..1u32 << 6)
        .map(|m| {
            let s: Vec<i8> = (0..6)
                .map(|i| if (m >> i) & 1 == 1 { 1 } else { -1 })
                .collect();
            energy_milli(&s, &h, &j, &edges)
        })
        .min()
        .unwrap();

    let sampler = TorusSampler::open(0).unwrap();
    let params = SampleParams {
        num_reads: 64,
        num_sweeps: 2_000,
        seed: 7,
        ..SampleParams::default()
    };
    let a = sampler.sample(&graph, &params).unwrap();
    assert_eq!(a.len(), 64);
    assert_eq!(a.iter().map(|r| r.energy_milli).min(), Some(best));

    let b = sampler.sample(&graph, &params).unwrap();
    assert_eq!(
        a.iter().map(|r| &r.spins).collect::<Vec<_>>(),
        b.iter().map(|r| &r.spins).collect::<Vec<_>>(),
        "same seed must produce identical reads"
    );
}

#[test]
#[ignore = "needs a CUDA device"]
#[serial]
fn shared_and_global_storage_match_on_2d_torus() {
    let graph = make_2d_torus(16, 0.0, 42);
    let mut sampler = TorusSampler::open(0).unwrap();
    assert_eq!(sampler.storage_for(graph.num_nodes()), TorusStorage::Shared);

    let params = SampleParams {
        num_reads: 64,
        num_sweeps: 1_000,
        seed: 19,
        ..SampleParams::default()
    };
    sampler.force_width = Some(256);
    sampler.force_storage = Some(TorusStorage::Shared);
    let smem = sampler.sample(&graph, &params).unwrap();

    sampler.force_storage = Some(TorusStorage::Global);
    let global = sampler.sample(&graph, &params).unwrap();

    assert_eq!(smem.len(), global.len());
    for (i, (a, b)) in smem.iter().zip(&global).enumerate() {
        assert_eq!(
            a.energy_milli, b.energy_milli,
            "energy mismatch on read {i}"
        );
        assert_eq!(a.spins, b.spins, "spin mismatch on read {i}");
    }
}

#[test]
#[ignore = "needs a CUDA device"]
#[serial]
fn reads_stay_distinct_and_solve_2d_torus_with_and_without_fields() {
    let sampler = TorusSampler::open(0).unwrap();
    for field_mag in [0.0, 0.25] {
        let graph = make_2d_torus(32, field_mag, 99);
        let params = SampleParams {
            num_reads: 64,
            num_sweeps: 2_000,
            seed: 11,
            ..SampleParams::default()
        };
        let res = sampler.sample(&graph, &params).unwrap();
        assert_eq!(res.len(), 64);
        let unique: BTreeSet<&[i8]> = res.iter().map(|r| r.spins.as_slice()).collect();
        assert!(
            unique.len() >= 32,
            "expected diverse reads on 32x32 torus (h={field_mag}), got {}",
            unique.len()
        );
        // Ground energy per spin on a 2D +-J torus is near -1.40; 2,000 sweeps
        // reliably reach below -1.25 per spin (-1,250 milli per spin).
        let best = res.iter().map(|r| r.energy_milli).min().unwrap();
        let threshold = -1_250 * i64::try_from(graph.num_nodes()).unwrap();
        assert!(
            best < threshold,
            "unexpectedly weak energy {best} (threshold {threshold}) for h={field_mag}"
        );
        for r in &res {
            assert_eq!(
                r.energy_milli,
                energy_milli(&r.spins, &graph.h, &graph.j, &graph.edges)
            );
        }
    }
}

#[test]
#[ignore = "needs a CUDA device"]
#[serial]
fn solves_complete_graph_past_degree_64_and_edgeless_graphs() {
    let sampler = TorusSampler::open(0).unwrap();

    // Ferromagnetic K_80 (degree 79 > 64): aligned spins achieve -3,160,000 milli.
    let n = 80usize;
    let mut edges = Vec::new();
    let mut j = Vec::new();
    for a in 0..n {
        for b in (a + 1)..n {
            edges.push((a, b));
            j.push(-1.0);
        }
    }
    let k80 = IsingGraph::new(vec![0.0; n], j, edges);
    let params = SampleParams {
        num_reads: 32,
        num_sweeps: 500,
        seed: 3,
        ..SampleParams::default()
    };
    let res = sampler.sample(&k80, &params).unwrap();
    let n_i64 = i64::try_from(n).unwrap();
    let expected = -(n_i64 * (n_i64 - 1) / 2) * 1000;
    assert_eq!(res.iter().map(|r| r.energy_milli).min(), Some(expected));

    // Edgeless field-only graph: all spins align opposite to h.
    let edgeless = IsingGraph::new(vec![1.0, -2.0, 0.5, -0.5], Vec::new(), Vec::new());
    let res_e = sampler.sample(&edgeless, &params).unwrap();
    assert_eq!(res_e.iter().map(|r| r.energy_milli).min(), Some(-4000));
}

#[test]
#[ignore = "needs a CUDA device"]
#[serial]
fn multi_chunk_launches_match_single_launch() {
    let graph = make_2d_torus(16, 0.2, 77);
    let sampler = TorusSampler::open(0).unwrap();
    let params = SampleParams {
        num_reads: 32,
        num_sweeps: 1_000,
        seed: 5,
        ..SampleParams::default()
    };
    let single = sampler
        .sample_with_chunk(&graph, &params, Some(1_000))
        .unwrap();
    let chunked = sampler
        .sample_with_chunk(&graph, &params, Some(250))
        .unwrap();
    assert_eq!(single.len(), chunked.len());
    for (i, (a, b)) in single.iter().zip(&chunked).enumerate() {
        assert_eq!(a.energy_milli, b.energy_milli, "chunk mismatch on read {i}");
        assert_eq!(a.spins, b.spins, "chunk spin mismatch on read {i}");
    }
}
