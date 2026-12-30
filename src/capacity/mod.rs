//! Node-capacity policy for the self-feeding kernels.
//!
//! SA uses its fixed local frame through 5000 nodes and global state above it.
//! Gibbs and MSA keep hot spins in shared memory and spill the rest.
//! Footprints bound session allocations before device buffers are built.

mod footprints;
mod limits;
mod resources;

pub use footprints::{
    cluster_footprint, dipolar_footprint, flow_loop_footprint, footprint, gibbs_footprint,
    gibbs_shared_spins, msa_dense_speed_crossover, msa_device_reads, msa_dynamic_shared_bytes,
    msa_footprint, msa_one_block_shared_floor, msa_per_instance_budget, msa_shared_bytes,
    msa_shared_spins, msa_spill_words, msa_weighted_lane, msa_words, route_storage, sa_footprint,
    ClusterShape, CLUSTER_DYNAMIC_PADDING, CLUSTER_SHARED_BYTES_PER_NODE,
    CLUSTER_STATIC_SHARED_BYTES, CLUSTER_THREADS, GIBBS_DEFAULT_NODES, GIBBS_STATIC_SHARED_BYTES,
    MSA_DEFAULT_BETAS, MSA_DEFAULT_NODES, MSA_DENSE_MIN_NODES, MSA_FIXED_SHARED_BYTES,
    MSA_JOB_MAX_READS, MSA_LANES, MSA_MAX_DEGREE, MSA_MAX_READS, MSA_REPLICA_WORDS,
    MSA_SESSION_MAX_WORDS, MSA_STATIC_SHARED_BYTES, MSA_THREADS_PER_NONCE, MSA_UNIT_MAX_DEGREE,
};
pub use limits::{
    advertised_couplers, advertised_nodes, default_nodes, max_model, max_reads, msa_max_couplers,
    msa_max_model, msa_max_nodes, resolve, Connectivity,
};
pub use resources::{
    instances, BudgetResource, CapacityError, DeviceLimits, Footprint, ModelShape, Precision,
    Storage, MEMORY_HEADROOM_DEN, MEMORY_HEADROOM_NUM, SA_DEFAULT_NODES, SA_THREADS_PER_NONCE,
};

pub(crate) use footprints::{
    gibbs_footprint_with_shared_cap, msa_footprint_with_shared_cap, msa_spin_layout,
    GIBBS_DENSE_REDUCTION_BYTES,
};

#[cfg(test)]
mod tests {
    use super::resources::POOL_ALLOWANCE_BYTES;
    use super::*;

    #[test]
    fn weighted_lane_is_f32_only_while_every_class_runs_one_thread_per_lane() {
        // 256 threads hold four 64-lane words.
        assert_eq!(msa_weighted_lane(1, 64), MsaLane::F32);
        assert_eq!(msa_weighted_lane(4, 64), MsaLane::F32);
        assert_eq!(msa_weighted_lane(5, 64), MsaLane::I32);
        assert_eq!(msa_weighted_lane(2, 128), MsaLane::F32);
        assert_eq!(msa_weighted_lane(3, 128), MsaLane::I32);
        assert_eq!(msa_weighted_lane(1, 256), MsaLane::F32);
        assert_eq!(msa_weighted_lane(1, 1024), MsaLane::I32);
        // A read count below one word still takes a whole word.
        assert_eq!(msa_weighted_lane(4, 8), MsaLane::F32);
        // 65 reads take two words.
        assert_eq!(msa_weighted_lane(3, 65), MsaLane::I32);
        assert_eq!(msa_weighted_lane(0, 64), MsaLane::F32);
    }
    use crate::coefficients::{CoefficientPath, CoefficientPlan};
    use crate::kernel::{KernelKind, MsaLane};

    #[test]
    fn gibbs_instances_use_four_sms() {
        assert_eq!(instances(KernelKind::Gibbs, 48), 12);
    }

    #[test]
    fn gibbs_max_model_exceeds_old_shared_ceiling() {
        let limits = a4000_limits();
        let m = max_model(
            KernelKind::Gibbs,
            Connectivity::Degree(20),
            Precision::Binary,
            256,
            &limits,
        );
        assert!(m.nodes > GIBBS_DEFAULT_NODES);
    }

    #[test]
    fn gibbs_explicit_cap_below_the_shared_array_is_preserved() {
        let limits = a4000_limits();
        assert_eq!(resolve(KernelKind::Gibbs, 1000, &limits), Ok(1000));
        assert_eq!(
            advertised_nodes(KernelKind::Gibbs, 1000, Some(&limits)),
            1000
        );
        let memory_limit = max_model(
            KernelKind::Gibbs,
            Connectivity::Degree(0),
            Precision::Binary,
            256,
            &limits,
        )
        .nodes;
        assert_eq!(
            advertised_nodes(KernelKind::Gibbs, usize::MAX, Some(&limits)),
            memory_limit
        );
        assert_eq!(advertised_nodes(KernelKind::Gibbs, usize::MAX, None), 0);
    }

    fn a4000_limits() -> DeviceLimits {
        DeviceLimits {
            shared_bytes_per_block: 49_152,
            shared_bytes_per_block_optin: 101_376,
            free_bytes: 15 << 30,
            sm_count: 48,
            threads_per_sm: 1536,
        }
    }

    #[test]
    fn advertised_couplers_follow_the_complete_binary_footprint() {
        for kernel in [KernelKind::Sa, KernelKind::Gibbs] {
            for limits in [a4000_limits(), a4000(512 << 20)] {
                let bound = max_model(
                    kernel,
                    Connectivity::Complete,
                    Precision::Binary,
                    256,
                    &limits,
                )
                .couplers;
                assert_eq!(advertised_couplers(kernel, &limits), bound, "{kernel:?}");
            }
            // complete:1415 has 1,000,405 couplers, past the old fixed 1,000,000.
            assert!(advertised_couplers(kernel, &a4000_limits()) > 1_000_405);
        }
    }

    #[test]
    fn sa_instances_follow_sm_count() {
        assert_eq!(instances(KernelKind::Sa, 48), 48);
    }

    #[test]
    fn gibbs_dense_footprint_counts_matrices_colours_and_spill() {
        let limits = a4000_limits();
        let shape = Connectivity::Complete.shape(600);
        for (precision, per_instance) in [
            // Each count ends with three ladders of 64 f32 beta values.
            (Precision::Binary, 1_147_305 + 768),
            (Precision::Int8, 1_147_305 + 768),
            (Precision::Int32, 4_392_705 + 768),
            (Precision::Float32, 4_392_705 + 768),
        ] {
            let footprint = gibbs_footprint(shape, precision, Storage::Dense, 256, 64, &limits);
            assert_eq!(footprint.instances, 12);
            assert_eq!(footprint.shared_bytes, POOL_ALLOWANCE_BYTES + 2_408);
            assert_eq!(footprint.per_instance_bytes, per_instance);
            let spilled = gibbs_footprint_with_shared_cap(
                shape,
                precision,
                Storage::Dense,
                256,
                64,
                &limits,
                Some(0),
            );
            assert_eq!(spilled.per_instance_bytes, per_instance + 2_399);
            assert_eq!(
                route_storage(KernelKind::Gibbs, shape, precision, 256, 64, &limits),
                Storage::Dense
            );
            assert_eq!(
                route_storage(
                    KernelKind::Gibbs,
                    Connectivity::Degree(20).shape(600),
                    precision,
                    256,
                    64,
                    &limits
                ),
                Storage::Sparse
            );
        }
    }

    #[test]
    fn gibbs_small_complete_model_uses_the_smaller_sparse_footprint() {
        let limits = a4000_limits();
        let shape = Connectivity::Complete.shape(32);
        let dense = gibbs_footprint(shape, Precision::Float32, Storage::Dense, 256, 64, &limits);
        let sparse = gibbs_footprint(shape, Precision::Float32, Storage::Sparse, 256, 64, &limits);
        // Three extra diagonals per instance cost 4,608 bytes. Removing
        // shared CSR saves 4,092 bytes, so dense costs 516 bytes more.
        assert_eq!(dense.total() - sparse.total(), 516);
        assert_eq!(
            route_storage(
                KernelKind::Gibbs,
                shape,
                Precision::Float32,
                256,
                64,
                &limits
            ),
            Storage::Sparse
        );
    }

    #[test]
    fn sa_routes_complete_graphs_dense() {
        let limits = a4000_limits();
        let shape = Connectivity::Complete.shape(2_000);
        assert_eq!(
            route_storage(KernelKind::Sa, shape, Precision::Int8, 256, 64, &limits),
            Storage::Dense
        );
        let sparse = Connectivity::Degree(20).shape(2_000);
        assert_eq!(
            route_storage(KernelKind::Sa, sparse, Precision::Int8, 256, 64, &limits),
            Storage::Sparse
        );
    }

    #[test]
    fn sa_dense_binary_capacity_includes_wide_deltas() {
        let limits = a4000_limits();
        let shape = Connectivity::Complete.shape(2_000);
        assert_eq!(
            sa_footprint(shape, Precision::Binary, Storage::Dense, 32, 64, &limits),
            sa_footprint(shape, Precision::Int8, Storage::Dense, 32, 64, &limits),
        );
        let model = max_model(
            KernelKind::Sa,
            Connectivity::Complete,
            Precision::Binary,
            32,
            &limits,
        );
        let at = |n| {
            sa_footprint(
                Connectivity::Complete.shape(n),
                Precision::Binary,
                Storage::Dense,
                32,
                64,
                &limits,
            )
            .total()
        };
        assert!(at(model.nodes) <= limits.usable_bytes());
        assert!(at(model.nodes + 1) > limits.usable_bytes());
    }

    #[test]
    fn sa_footprint_counts_launched_threads_not_reads() {
        let limits = a4000_limits();
        let shape = Connectivity::Degree(20).shape(20_000);
        let at = |reads| {
            footprint(
                KernelKind::Sa,
                shape,
                Precision::Binary,
                Storage::Sparse,
                reads,
                64,
                &limits,
            )
        };
        assert_eq!(
            at(64),
            at(256),
            "SA launches 256 threads per nonce at every read count"
        );
    }

    #[test]
    fn sa_max_model_searches_past_the_local_frame_drop() {
        let mut limits = a4000_limits();
        limits.free_bytes = 512 << 20;
        let conn = Connectivity::Degree(20);
        assert!(
            sa_footprint(
                conn.shape(5001),
                Precision::Int32,
                Storage::Sparse,
                256,
                64,
                &limits
            )
            .total()
                <= limits.usable_bytes()
        );
        let model = max_model(KernelKind::Sa, conn, Precision::Int32, 256, &limits);
        assert!(model.nodes >= 5001);
        assert!(
            sa_footprint(
                conn.shape(model.nodes + 1),
                Precision::Int32,
                Storage::Sparse,
                256,
                64,
                &limits
            )
            .total()
                > limits.usable_bytes()
        );
    }

    #[test]
    fn sa_max_model_exceeds_old_local_ceiling() {
        let limits = a4000_limits();
        let m = max_model(
            KernelKind::Sa,
            Connectivity::Degree(20),
            Precision::Binary,
            256,
            &limits,
        );
        assert!(m.nodes > SA_DEFAULT_NODES);
        let fp = footprint(
            KernelKind::Sa,
            m,
            Precision::Binary,
            Storage::Sparse,
            256,
            64,
            &limits,
        );
        assert!(fp.total() <= limits.usable_bytes());
        let next = Connectivity::Degree(20).shape(m.nodes + 1);
        assert!(
            footprint(
                KernelKind::Sa,
                next,
                Precision::Binary,
                Storage::Sparse,
                256,
                64,
                &limits
            )
            .total()
                > limits.usable_bytes()
        );
    }

    #[test]
    fn small_complete_msa_model_keeps_dense_accounting() {
        let shape = Connectivity::Complete.shape(32);
        let mut limits = a4000_limits();
        let expected = msa_footprint(shape, Precision::Binary, Storage::Dense, 128, 64, &limits);
        limits.free_bytes = expected.total().div_ceil(4) * 5;
        let model = max_model(
            KernelKind::Msa,
            Connectivity::Complete,
            Precision::Binary,
            128,
            &limits,
        );
        assert_eq!(model.nodes, 32);
        let storage = route_storage(KernelKind::Msa, model, Precision::Binary, 128, 64, &limits);
        assert_eq!(storage, Storage::Dense);
        let cells = crate::probe::probe(KernelKind::Msa, &limits, 128);
        let cell = cells
            .iter()
            .find(|cell| {
                cell.connectivity == Connectivity::Complete && cell.precision == Precision::Binary
            })
            .unwrap();
        assert_eq!(cell.nodes, 32);
        assert_eq!(cell.storage, Storage::Dense);
        assert_eq!(cell.per_instance_bytes, expected.per_instance_bytes);
        assert_eq!(
            footprint(
                KernelKind::Msa,
                model,
                Precision::Binary,
                storage,
                128,
                64,
                &limits
            ),
            expected
        );
    }

    #[test]
    fn msa_dispatch_matches_msa_footprint() {
        let limits = a4000_limits();
        let shape = Connectivity::Degree(20).shape(64_000);
        for precision in [
            Precision::Binary,
            Precision::Int8,
            Precision::Int32,
            Precision::Float32,
        ] {
            assert_eq!(
                footprint(
                    KernelKind::Msa,
                    shape,
                    precision,
                    Storage::Sparse,
                    128,
                    MSA_DEFAULT_BETAS,
                    &limits
                ),
                msa_footprint(
                    shape,
                    precision,
                    Storage::Sparse,
                    128,
                    MSA_DEFAULT_BETAS,
                    &limits
                ),
            );
        }
    }

    #[test]
    fn msa_max_model_unchanged_by_dispatch() {
        let limits = a4000_limits();
        for conn in [
            Connectivity::Degree(20),
            Connectivity::Degree(60),
            Connectivity::Complete,
        ] {
            for precision in [
                Precision::Binary,
                Precision::Int8,
                Precision::Int32,
                Precision::Float32,
            ] {
                assert_eq!(
                    max_model(KernelKind::Msa, conn, precision, 128, &limits),
                    msa_max_model(conn, precision, 128, &limits),
                );
            }
        }
    }

    #[test]
    fn msa_routes_by_density_and_footprint() {
        let limits = a4000_limits();
        let at =
            |shape, precision| route_storage(KernelKind::Msa, shape, precision, 128, 64, &limits);
        // Sparse low-density graphs past degree 62 stay on sparse storage.
        for d in [62, 63, 128, 256] {
            assert_eq!(
                at(Connectivity::Degree(d).shape(10_000), Precision::Binary),
                Storage::Sparse,
                "10k deg {d} should stay sparse"
            );
        }
        // Hub-heavy sparse graph (20,000 nodes, degree-200 hub, density ~0.0001) stays sparse.
        let hub = ModelShape {
            nodes: 20_000,
            couplers: 20_000,
            max_degree: 200,
        };
        for prec in [
            Precision::Binary,
            Precision::Int8,
            Precision::Int32,
            Precision::Float32,
        ] {
            assert_eq!(at(hub, prec), Storage::Sparse, "hub {prec:?}");
        }
        // High-density graph above the calibrated speed crossover routes to dense.
        for prec in [
            Precision::Binary,
            Precision::Int8,
            Precision::Int32,
            Precision::Float32,
        ] {
            assert_eq!(
                at(Connectivity::Degree(2_500).shape(5_000), prec),
                Storage::Dense,
                "5k deg 2500 {prec:?}"
            );
        }
        // Complete graphs at N >= 32 route to dense; synthetic N > 46_340 never routes dense.
        assert_eq!(
            at(Connectivity::Complete.shape(32), Precision::Binary),
            Storage::Dense
        );
        assert_eq!(
            at(Connectivity::Complete.shape(128), Precision::Float32),
            Storage::Dense
        );
        assert_eq!(
            at(Connectivity::Complete.shape(50_000), Precision::Binary),
            Storage::Sparse
        );
    }

    #[test]
    fn max_reads_per_kernel() {
        let limits = a4000_limits();
        assert_eq!(max_reads(KernelKind::Sa, &limits), 256);
        assert_eq!(max_reads(KernelKind::Gibbs, &limits), 256);
        assert_eq!(
            max_reads(KernelKind::Msa, &limits),
            msa_device_reads(&limits)
        );
    }

    #[test]
    fn msa_accepts_a_million_uncoupled_nodes_when_the_footprint_fits() {
        let limits = a4000_limits();
        let shape = ModelShape {
            nodes: 1_000_000,
            couplers: 0,
            max_degree: 0,
        };
        assert!(
            msa_footprint(shape, Precision::Binary, Storage::Sparse, 128, 64, &limits).total()
                <= limits.usable_bytes()
        );
        assert_eq!(
            resolve(KernelKind::Msa, shape.nodes, &limits),
            Ok(shape.nodes)
        );
    }

    #[test]
    fn instances_divide_sms_by_kernel_width() {
        assert_eq!(instances(KernelKind::Msa, 48), 48);
        assert_eq!(instances(KernelKind::Sa, 48), 48);
        assert_eq!(instances(KernelKind::Gibbs, 48), 12);
        assert_eq!(instances(KernelKind::Gibbs, 3), 1);
        assert_eq!(instances(KernelKind::Msa, 0), 1);
    }

    #[test]
    fn footprint_grows_with_couplers_and_lane_width() {
        let l = a4000_limits();
        let s = |c| ModelShape {
            nodes: 100_000,
            couplers: c,
            max_degree: 40,
        };
        let u = msa_footprint(s(2_000_000), Precision::Binary, Storage::Sparse, 128, 1, &l);
        let w = msa_footprint(s(2_000_000), Precision::Int32, Storage::Sparse, 128, 1, &l);
        assert!(w.total() > u.total());
        assert!(
            msa_footprint(s(4_000_000), Precision::Binary, Storage::Sparse, 128, 1, &l).total()
                > u.total()
        );
        assert_eq!(u.instances, 48);
    }

    #[test]
    fn precision_keeps_unit_models_binary_and_wide_models_int32() {
        for unit in [false, true] {
            assert_eq!(
                Precision::from_plan(
                    CoefficientPlan {
                        path: CoefficientPath::Wide,
                        scale_milli: 1
                    },
                    unit
                ),
                Precision::Int32
            );
        }
        for (path, expected) in [
            (CoefficientPath::WeightedInt8, Precision::Int8),
            (CoefficientPath::Float32, Precision::Float32),
        ] {
            for unit in [false, true] {
                assert_eq!(
                    Precision::from_plan(
                        CoefficientPlan {
                            path,
                            scale_milli: 1000
                        },
                        unit
                    ),
                    expected
                );
            }
        }
        let plan = CoefficientPlan {
            path: CoefficientPath::Int8,
            scale_milli: 1000,
        };
        assert_eq!(Precision::from_plan(plan, true), Precision::Binary);
        assert_eq!(Precision::from_plan(plan, false), Precision::Int8);
    }

    #[test]
    fn footprint_counts_three_csr_coefficient_slots_per_instance() {
        let l = a4000_limits();
        let shape = ModelShape {
            nodes: 100_000,
            couplers: 2_000_000,
            max_degree: 40,
        };
        let narrow = msa_footprint(shape, Precision::Int8, Storage::Sparse, 128, 1, &l);
        let wide = msa_footprint(shape, Precision::Int32, Storage::Sparse, 128, 1, &l);
        // Three slots, two directed halves per edge, three extra bytes per coefficient.
        assert_eq!(
            wide.per_instance_bytes - narrow.per_instance_bytes,
            36_900_000
        );
    }

    #[test]
    fn footprint_accounts_for_reads_and_spill_layout() {
        let l = a4000_limits();
        let shape = ModelShape {
            nodes: 100_000,
            couplers: 2_000_000,
            max_degree: 40,
        };
        let one = msa_footprint(shape, Precision::Binary, Storage::Sparse, 64, 1, &l);
        let two = msa_footprint(shape, Precision::Binary, Storage::Sparse, 128, 1, &l);
        // 64 more reads in three sample/energy slots, plus the larger spill.
        assert_eq!(two.per_instance_bytes - one.per_instance_bytes, 3_200_768);
        let mut no_shared = l;
        no_shared.shared_bytes_per_block_optin = 0;
        let spilled = msa_footprint(
            shape,
            Precision::Binary,
            Storage::Sparse,
            128,
            1,
            &no_shared,
        );
        assert_eq!(spilled.per_instance_bytes - two.per_instance_bytes, 92_656);
    }

    #[test]
    fn dense_binary_footprint_counts_session_allocations() {
        let footprint = msa_footprint(
            ModelShape {
                nodes: 2_000,
                couplers: 1_999_000,
                max_degree: 1_999,
            },
            Precision::Binary,
            Storage::Dense,
            128,
            64,
            &a4000_limits(),
        );
        // Pool allowance and two unused CSR stand-ins.
        assert_eq!(footprint.shared_bytes, 8 + (32 << 20));
        // Three i8 matrices and fields, three output slots, each with a
        // ladder of 64 f32 beta values, control, two spin words per node, and
        // 128 transposed u32 words per 32 nodes.
        assert_eq!(footprint.per_instance_bytes, 12_167_824 + 3 * 64 * 4);
        assert_eq!(footprint.instances, 48);
    }

    #[test]
    fn dense_capacity_boundaries_and_overflow() {
        for precision in [
            Precision::Binary,
            Precision::Int8,
            Precision::Int32,
            Precision::Float32,
        ] {
            let limits = a4000_limits();
            let size = |n| {
                msa_footprint(
                    ModelShape {
                        nodes: n,
                        couplers: 0,
                        max_degree: 0,
                    },
                    precision,
                    Storage::Dense,
                    128,
                    64,
                    &limits,
                )
                .total()
            };
            let mut low = 0usize;
            let mut high = 100_000;
            while low < high {
                let mid = low + (high - low).div_ceil(2);
                if size(mid) <= limits.usable_bytes() {
                    low = mid;
                } else {
                    high = mid - 1;
                }
            }
            eprintln!(
                "dense {precision:?} A4000 maximum N={low} bytes={} next_bytes={}",
                size(low),
                size(low + 1)
            );
            assert!(low >= 4_000);
            assert!(size(low) <= limits.usable_bytes());
            assert!(size(low + 1) > limits.usable_bytes());
            assert_eq!(size(usize::MAX), usize::MAX);
        }
    }

    #[test]
    fn dense_weighted_footprint_counts_session_allocations() {
        for (precision, shared, per_instance) in [
            // Each of the three slots has 64 rungs: 16 bytes for a rung on the
            // integer paths, 4 bytes on the real path.
            (Precision::Int8, 524_296, 12_167_824 + 3 * 64 * 16),
            (Precision::Int32, 524_296, 48_185_824 + 3 * 64 * 16),
            (Precision::Float32, 8, 48_185_824 + 3 * 64 * 4),
        ] {
            let footprint = msa_footprint(
                ModelShape {
                    nodes: 2_000,
                    couplers: 1_999_000,
                    max_degree: 1_999,
                },
                precision,
                Storage::Dense,
                128,
                64,
                &a4000_limits(),
            );
            assert_eq!(footprint.per_instance_bytes, per_instance);
            assert_eq!(footprint.shared_bytes, shared + (32 << 20));
        }
    }

    #[test]
    fn footprint_saturates_instead_of_wrapping_large_shapes() {
        let footprint = msa_footprint(
            ModelShape {
                nodes: usize::MAX,
                couplers: usize::MAX,
                max_degree: usize::MAX,
            },
            Precision::Int32,
            Storage::Sparse,
            usize::MAX,
            1,
            &a4000_limits(),
        );
        assert_eq!(footprint.total(), usize::MAX);
        assert_eq!(
            Footprint {
                shared_bytes: 1,
                per_instance_bytes: usize::MAX / 2 + 1,
                instances: 2
            }
            .total(),
            usize::MAX
        );
    }

    #[test]
    fn footprint_counts_every_beta() {
        let limits = a4000_limits();
        let shape = ModelShape {
            nodes: 1000,
            couplers: 1000,
            max_degree: 2,
        };
        // build allocates an f32 beta; the integer lane adds i64 beta_fixed
        // and i32 delta_cut. All three tables are shared across instances.
        for (precision, bytes_per_beta) in [(Precision::Binary, 4), (Precision::Int32, 16)] {
            for betas in [1, 65_536] {
                let extra = 17;
                let base = msa_footprint(shape, precision, Storage::Sparse, 128, betas, &limits);
                let longer = msa_footprint(
                    shape,
                    precision,
                    Storage::Sparse,
                    128,
                    betas + extra,
                    &limits,
                );
                // Three slots for each instance, each with its own ladder.
                assert_eq!(
                    longer.per_instance_bytes - base.per_instance_bytes,
                    extra * bytes_per_beta * 3
                );
                assert_eq!(longer.shared_bytes, base.shared_bytes);
            }
        }
    }

    #[test]
    fn footprint_beta_counts_use_standins_and_saturate() {
        let limits = a4000_limits();
        let shape = ModelShape {
            nodes: 1000,
            couplers: 1000,
            max_degree: 2,
        };
        for precision in [Precision::Binary, Precision::Int32] {
            let footprint =
                |betas| msa_footprint(shape, precision, Storage::Sparse, 128, betas, &limits);
            assert_eq!(footprint(0), footprint(1));
            assert_eq!(footprint(usize::MAX).total(), usize::MAX);
        }
    }

    #[test]
    fn msa_budget_divides_usable_memory_between_instances() {
        assert_eq!(msa_per_instance_budget(&a4000_limits()), 268_435_456);
    }

    #[test]
    fn resolve_accepts_a_request_inside_both_bounds() {
        let limits = a4000(A4000_FREE);
        assert_eq!(resolve(KernelKind::Gibbs, 5640, &limits), Ok(5640));
        assert_eq!(resolve(KernelKind::Sa, 5640, &limits), Ok(5640));
    }

    #[test]
    fn sa_explicit_cap_below_the_local_frame_is_preserved() {
        let limits = a4000_limits();
        assert_eq!(resolve(KernelKind::Sa, 1000, &limits), Ok(1000));
        assert_eq!(advertised_nodes(KernelKind::Sa, 1000, Some(&limits)), 1000);
        let memory_limit = max_model(
            KernelKind::Sa,
            Connectivity::Degree(0),
            Precision::Binary,
            256,
            &limits,
        )
        .nodes;
        assert_eq!(
            advertised_nodes(KernelKind::Sa, usize::MAX, Some(&limits)),
            memory_limit
        );
    }

    /// MSA retains its default node floor.
    #[test]
    fn resolve_msa_raises_small_requests_to_the_default() {
        let limits = a4000(A4000_FREE);
        assert_eq!(resolve(KernelKind::Msa, 64, &limits), Ok(MSA_DEFAULT_NODES));
    }

    #[test]
    fn defaults_match_the_shipped_kernel_arrays() {
        assert_eq!(default_nodes(KernelKind::Sa), 5000);
        assert_eq!(default_nodes(KernelKind::Msa), 5000);
        assert_eq!(default_nodes(KernelKind::Gibbs), 4800);
    }

    /// An A4000 as this code sees it: 48 SMs, 1536 resident threads each,
    /// 48152 bytes of shared memory per block, and a nominally free 16 GiB.
    const A4000_SMS: usize = 48;
    const A4000_THREADS_PER_SM: usize = 1536;
    const A4000_FREE: usize = 16 * 1024 * 1024 * 1024;

    fn a4000(free_bytes: usize) -> DeviceLimits {
        DeviceLimits {
            shared_bytes_per_block: 49152,
            shared_bytes_per_block_optin: 101_376,
            free_bytes,
            sm_count: A4000_SMS,
            threads_per_sm: A4000_THREADS_PER_SM,
        }
    }

    /// A card with room for the default still opens on a plain invocation.
    #[test]
    fn an_ordinary_card_affords_the_default() {
        let limits = a4000(A4000_FREE);
        assert_eq!(
            resolve(KernelKind::Sa, SA_DEFAULT_NODES, &limits),
            Ok(SA_DEFAULT_NODES)
        );
    }

    #[test]
    fn msa_spill_words_covers_every_nonce_past_the_shared_spins() {
        assert_eq!(msa_spill_words(5000, 5000, 2, 48), 0);
        assert_eq!(msa_spill_words(5000, 6000, 2, 48), 0);
        assert_eq!(
            msa_spill_words(200_000, 5791, 2, 48),
            (200_000 - 5791) * 2 * 48
        );
        assert_eq!(msa_spill_words(10, 0, 1, 1), 10);
    }

    /// An A4000 opts in to 101376 bytes (99 KB) per block. Less the two
    /// static ints and the 8704-byte threshold structures, two 8-byte
    /// words per spin fit 5791 spins.
    #[test]
    fn msa_shared_spins_on_a_99_kb_optin() {
        assert_eq!(msa_dynamic_shared_bytes(101_376), 101_360);
        assert_eq!(msa_shared_spins(101_360, MSA_REPLICA_WORDS), 5791);
        assert!(msa_shared_bytes(5791, MSA_REPLICA_WORDS) <= 101_360);
        assert!(msa_shared_bytes(5792, MSA_REPLICA_WORDS) > 101_360);
    }

    /// The other opt-in sizes in the supported-arch table. Volta (96 KB),
    /// Ampere datacenter (163 KB) and Hopper (227 KB) hold the default at two
    /// words. Turing (64 KB) does not.
    #[test]
    fn msa_shared_spins_across_the_supported_optin_sizes() {
        let two = MSA_REPLICA_WORDS;
        assert_eq!(
            msa_shared_spins(msa_dynamic_shared_bytes(98_304), two),
            5599
        );
        assert_eq!(
            msa_shared_spins(msa_dynamic_shared_bytes(166_912), two),
            9887
        );
        assert_eq!(
            msa_shared_spins(msa_dynamic_shared_bytes(232_448), two),
            13_983
        );
        assert_eq!(
            msa_shared_spins(msa_dynamic_shared_bytes(65_536), two),
            3551
        );
    }

    /// One word doubles the node budget, because the spin state is the only
    /// term that scales with the word count.
    #[test]
    fn msa_shared_spins_at_one_word_doubles_the_turing_ceiling() {
        assert_eq!(msa_shared_spins(msa_dynamic_shared_bytes(65_536), 1), 7102);
    }

    #[test]
    fn msa_one_block_shared_floor_blocks_two_blocks_per_sm() {
        for (sm_max, optin) in [
            (65_536usize, 65_536usize), // Turing sm_75
            (98_304, 98_304),           // Volta sm_70
            (102_400, 101_376),         // Ampere/Ada/Blackwell sm_86/89/120/121
            (167_936, 166_912),         // Ampere sm_80
            (233_472, 232_448),         // Hopper/Blackwell sm_90/100
        ] {
            let dyn_max = msa_dynamic_shared_bytes(optin);
            let floor = msa_one_block_shared_floor(sm_max, dyn_max);
            assert!(floor <= dyn_max);
            assert!(2 * (floor + MSA_STATIC_SHARED_BYTES) > sm_max);
        }
    }

    #[test]
    fn advertised_couplers_include_dense_complete_models() {
        assert!(msa_max_couplers(&a4000_limits(), 128) > 32_139_292);
    }

    #[test]
    fn a4000_advertised_limits_match_the_documented_example() {
        let limits = a4000_limits();
        assert_eq!(msa_max_nodes(&limits, 128), 3_987_491);
        assert_eq!(msa_max_couplers(&limits, 128), 44_486_028);
    }

    #[test]
    fn msa_max_model_handles_oversized_degree_without_overflow() {
        let limits = a4000_limits();
        for degree in [usize::MAX, usize::MAX - 1, i32::MAX as usize] {
            let shape = msa_max_model(Connectivity::Degree(degree), Precision::Int8, 128, &limits);
            assert_eq!(shape.nodes, 0);
            assert_eq!(shape.couplers, 0);
        }
    }

    #[test]
    fn msa_default_beta_count_matches_default_sample_parameters() {
        let params = crate::SampleParams::default();
        assert_eq!(
            MSA_DEFAULT_BETAS,
            params.num_sweeps / params.sweeps_per_beta
        );
    }

    #[test]
    fn advertised_limits_fit_kernel_i32() {
        for limits in [a4000_limits(), a4000(usize::MAX)] {
            for reads in [64, 128] {
                let nodes = msa_max_nodes(&limits, reads);
                let couplers = msa_max_couplers(&limits, reads);
                let words = reads.div_ceil(MSA_LANES);
                let threads = MSA_THREADS_PER_NONCE as usize;
                let var = nodes - 1;
                let packed_size = nodes.div_ceil(8);
                // Worst-case intermediates from both builds of msa.cu,
                // including the final loop increments and padded sample byte.
                for (expression, value) in [
                    ("N", nodes),
                    ("N * words", nodes * words),
                    ("N + 7", nodes + 7),
                    ("var * words + w", var * words + words - 1),
                    ("i + blockDim.x", nodes * words - 1 + threads),
                    ("k + gstride", var + threads / words),
                    ("start + k", var),
                    ("var + 1", var + 1),
                    ("var + off", var + 8191),
                    ("++b", packed_size),
                    ("b * 8 + bit", (packed_size - 1) * 8 + 7),
                    ("nnz", couplers * 2),
                    ("base + MSA_CHUNK", couplers * 2 + 20),
                    ("base + q / pstart + q", couplers * 2 + 19),
                ] {
                    assert!(
                        i32::try_from(value).is_ok(),
                        "{expression} = {value} exceeds i32 at {nodes} nodes and {reads} reads"
                    );
                }
            }
        }
    }

    #[test]
    fn max_nodes_scales_with_free_memory() {
        let small = a4000(8 << 30);
        let large = a4000(16 << 30);
        assert!(msa_max_nodes(&large, 128) >= msa_max_nodes(&small, 128) * 2 - 1);
    }

    #[test]
    fn advertised_msa_axes_fit_the_default_schedule_footprint() {
        for limits in [a4000_limits(), a4000(64 << 20)] {
            for conn in [
                Connectivity::Degree(0),
                Connectivity::Degree(62),
                Connectivity::Complete,
            ] {
                let shape = msa_max_model(conn, Precision::Binary, 128, &limits);
                let footprint = |shape| {
                    msa_footprint(
                        shape,
                        Precision::Binary,
                        route_storage(
                            KernelKind::Msa,
                            shape,
                            Precision::Binary,
                            128,
                            MSA_DEFAULT_BETAS,
                            &limits,
                        ),
                        128,
                        MSA_DEFAULT_BETAS,
                        &limits,
                    )
                    .total()
                };
                assert!(shape.nodes > 0);
                assert!(footprint(shape) <= limits.usable_bytes());
                assert!(footprint(conn.shape(shape.nodes + 1)) > limits.usable_bytes());
                assert!(msa_max_couplers(&limits, 128) >= shape.couplers);
            }
            let nodes = msa_max_nodes(&limits, 128);
            assert_eq!(resolve(KernelKind::Msa, nodes, &limits), Ok(nodes));
            assert!(resolve(KernelKind::Msa, nodes + 1, &limits).is_err());
        }
    }

    #[test]
    fn msa_device_reads_keeps_turing_at_64() {
        assert_eq!(msa_device_reads(&a4000_limits()), 128);
        let limits = DeviceLimits {
            shared_bytes_per_block_optin: 65_536,
            ..a4000_limits()
        };
        assert_eq!(msa_device_reads(&limits), 64);
    }

    #[test]
    fn max_model_checks_every_precision_and_kernel_index_ceiling() {
        for limits in [a4000_limits(), a4000(64 << 20), a4000(usize::MAX)] {
            for conn in [
                Connectivity::Degree(0),
                Connectivity::Degree(20),
                Connectivity::Degree(60),
                Connectivity::Degree(63),
                Connectivity::Complete,
            ] {
                for precision in [
                    Precision::Binary,
                    Precision::Int8,
                    Precision::Int32,
                    Precision::Float32,
                ] {
                    let shape = msa_max_model(conn, precision, 128, &limits);
                    if shape.nodes == 0 {
                        continue;
                    }
                    let storage = route_storage(
                        KernelKind::Msa,
                        shape,
                        precision,
                        128,
                        MSA_DEFAULT_BETAS,
                        &limits,
                    );
                    assert!(
                        msa_footprint(shape, precision, storage, 128, MSA_DEFAULT_BETAS, &limits)
                            .total()
                            <= limits.usable_bytes()
                    );
                    if storage == Storage::Dense {
                        assert!(i32::try_from(shape.nodes * shape.nodes).is_ok());
                    } else {
                        assert!(i32::try_from(shape.couplers * 2 + 20).is_ok());
                    }
                    let next = conn.shape(shape.nodes + 1);
                    assert!(
                        msa_footprint(next, precision, storage, 128, MSA_DEFAULT_BETAS, &limits)
                            .total()
                            > limits.usable_bytes()
                            || (storage == Storage::Dense
                                && i32::try_from(next.nodes * next.nodes).is_err())
                            || (storage == Storage::Sparse
                                && (i32::try_from(next.couplers * 2 + 20).is_err()
                                    || i32::try_from(
                                        next.nodes * 2 + MSA_THREADS_PER_NONCE as usize
                                    )
                                    .is_err()
                                    || i32::try_from(next.nodes + 8191).is_err()))
                    );
                }
            }
        }
    }

    #[test]
    fn msa_limits_are_zero_without_session_memory() {
        for free_bytes in [0, 1024] {
            let limits = a4000(free_bytes);
            assert_eq!(msa_max_nodes(&limits, 128), 0);
            assert_eq!(msa_max_couplers(&limits, 128), 0);
        }
    }

    #[test]
    fn advertised_msa_uses_the_device_budget_and_optional_cap() {
        let limits = a4000_limits();
        assert_eq!(
            advertised_nodes(KernelKind::Msa, usize::MAX, Some(&limits)),
            msa_max_nodes(&limits, 128)
        );
        assert_eq!(advertised_nodes(KernelKind::Msa, 8192, Some(&limits)), 8192);
        assert_eq!(
            advertised_nodes(KernelKind::Msa, 64, Some(&limits)),
            MSA_DEFAULT_NODES
        );
        assert_eq!(advertised_nodes(KernelKind::Msa, usize::MAX, None), 0);
    }
}
