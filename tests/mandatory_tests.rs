//! MANDATORY: guards the tests that keep replicas from merging.
//!
//! When the replicas of a job share a random draw, they merge into a few
//! states, and the job returns copies of one read. This defect has come back
//! many times (the CPU MSA, the weighted MSA lanes in QUI-2554, the unit MSA
//! kernel and the lease probe screen in QUI-2590), each time in a path no
//! test sampled at a fixed temperature. The tests listed here catch it. This
//! file fails when one of them is deleted or loses its `#[test]` attribute,
//! or when CI stops running ignored tests. Do not remove an entry to make this file pass: removing a
//! test reintroduces the bug.

use std::path::Path;

/// File and test function of each mandatory collapse test.
const MANDATORY: &[(&str, &str)] = &[
    (
        "tests/rng_streams_gpu.rs",
        "sa_ring_matches_boltzmann_at_fixed_beta",
    ),
    (
        "tests/rng_streams_gpu.rs",
        "screen_ring_matches_boltzmann_at_fixed_beta",
    ),
    (
        "tests/rng_streams_gpu.rs",
        "msa_ring_matches_boltzmann_at_fixed_beta",
    ),
    (
        "tests/rng_streams_gpu.rs",
        "sa_reads_of_one_job_are_distinct_when_hot",
    ),
    (
        "tests/rng_streams_gpu.rs",
        "msa_reads_of_one_job_are_distinct_when_hot",
    ),
    (
        "tests/rng_streams_gpu.rs",
        "sa_slots_of_one_seed_get_distinct_reads",
    ),
    (
        "tests/rng_streams_gpu.rs",
        "msa_slots_of_one_seed_get_distinct_reads",
    ),
    (
        "tests/msa_dense_gpu.rs",
        "dense_reads_do_not_collapse_to_one_configuration",
    ),
    (
        "tests/msa_weighted_dense_gpu.rs",
        "weighted_reads_stay_distinct_at_a_fixed_temperature",
    ),
    (
        "tests/rng_streams_gpu.rs",
        "msa_unit_wide_star_matches_boltzmann_at_fixed_beta",
    ),
    (
        "tests/rng_streams_gpu.rs",
        "msa_real_sparse_lane_and_byte_modes_match_boltzmann",
    ),
    (
        "tests/rng_streams_gpu.rs",
        "msa_dense_cooperative_and_tile_modes_match_boltzmann",
    ),
];

fn read(relative: &str) -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(relative);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

#[test]
fn every_collapse_test_is_still_a_test() {
    for (file, name) in MANDATORY {
        let source = read(file);
        let signature = format!("fn {name}()");
        let at = source.find(&signature).unwrap_or_else(|| {
            panic!(
                "{file}: the mandatory test `{name}` is gone. It guards against replicas \
                 that share a draw and merge into one read. Restore it."
            )
        });
        // Attributes and doc comments sit in the few lines above the function.
        let above: Vec<&str> = source[..at].lines().rev().take(8).collect();
        assert!(
            above.iter().any(|line| line.trim() == "#[test]"),
            "{file}: `{name}` is no longer marked #[test]. It guards against replica collapse."
        );
    }
}

/// The collapse tests need a GPU, so they carry `#[ignore]`. CI and
/// `make test-gpu` must keep running ignored tests, or the tests never run.
#[test]
fn ci_runs_the_ignored_gpu_tests() {
    for file in [".gitlab-ci.yml", "Makefile"] {
        assert!(
            read(file).contains("--include-ignored"),
            "{file} no longer passes --include-ignored, so the mandatory collapse tests do not run"
        );
    }
}
