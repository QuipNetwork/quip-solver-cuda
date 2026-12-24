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

fn strip_shell_comment(text: &str) -> &str {
    text.split('#').next().unwrap_or("")
}

fn join_continuations(lines: &[String]) -> String {
    let mut joined = String::new();
    for line in lines {
        let piece = strip_shell_comment(line)
            .trim()
            .trim_end_matches('\\')
            .trim();
        if piece.is_empty() {
            continue;
        }
        if !joined.is_empty() {
            joined.push(' ');
        }
        joined.push_str(piece);
    }
    joined
}

fn gitlab_job_body(text: &str, job: &str) -> Vec<String> {
    let mut body = Vec::new();
    let mut collecting = false;
    for line in text.lines() {
        let trimmed = line.trim();
        if !collecting {
            if line.starts_with('#') || trimmed.is_empty() {
                continue;
            }
            if !line.starts_with(' ') && !line.starts_with('\t') && trimmed == format!("{job}:") {
                collecting = true;
            }
            continue;
        }
        if trimmed.is_empty() || trimmed.starts_with('#') {
            body.push(line.to_owned());
            continue;
        }
        if !line.starts_with(' ') && !line.starts_with('\t') {
            break;
        }
        body.push(line.to_owned());
    }
    body
}

fn script_commands(job_body: &[String]) -> Vec<String> {
    let mut commands = Vec::new();
    let mut in_script = false;
    let mut script_indent = 0usize;
    let mut current: Option<Vec<String>> = None;
    for line in job_body {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let indent = line.chars().take_while(|c| *c == ' ').count();
        if !in_script {
            if trimmed == "script:" {
                in_script = true;
                script_indent = indent;
            }
            continue;
        }
        if indent <= script_indent {
            break;
        }
        if let Some(item) = trimmed.strip_prefix("- ") {
            if let Some(parts) = current.take() {
                commands.push(join_continuations(&parts));
            }
            current = Some(vec![item.to_owned()]);
        } else if let Some(parts) = current.as_mut() {
            parts.push(trimmed.to_owned());
        }
    }
    if let Some(parts) = current {
        commands.push(join_continuations(&parts));
    }
    commands
}

fn makefile_recipe(text: &str, target: &str) -> String {
    let mut lines = Vec::new();
    let mut collecting = false;
    for line in text.lines() {
        if !collecting {
            let header = strip_shell_comment(line);
            let name = header.split(':').next().unwrap_or("").trim();
            if !line.starts_with([' ', '\t']) && name == target {
                collecting = true;
            }
            continue;
        }
        if line.trim().is_empty() {
            break;
        }
        if line.starts_with([' ', '\t']) {
            lines.push(line.to_owned());
            continue;
        }
        break;
    }
    join_continuations(&lines)
}

fn runs_cargo_test(command: &str) -> bool {
    command
        .split_whitespace()
        .collect::<Vec<_>>()
        .windows(2)
        .any(|pair| pair == ["cargo", "test"])
}

fn include_ignored_after_dashdash(command: &str) -> bool {
    let tokens: Vec<&str> = command.split_whitespace().collect();
    let Some(start) = tokens.windows(2).position(|pair| pair == ["cargo", "test"]) else {
        return false;
    };
    tokens[start..]
        .iter()
        .position(|token| *token == "--")
        .is_some_and(|marker| tokens[start + marker + 1..].contains(&"--include-ignored"))
}

fn assert_command_runs_ignored_tests(label: &str, commands: &[String]) {
    let invocations: Vec<&String> = commands
        .iter()
        .filter(|command| runs_cargo_test(command))
        .collect();
    assert!(
        !invocations.is_empty(),
        "{label} has no executable cargo test command, so the mandatory collapse tests do not run"
    );
    for command in invocations {
        assert!(
            include_ignored_after_dashdash(command),
            "{label} cargo test command does not pass --include-ignored after --: {command}"
        );
    }
}

/// The collapse tests need a GPU, so they carry `#[ignore]`. The `test` job
/// and `make test-gpu` must pass `--include-ignored` on their `cargo test`
/// command, or the tests never run.
#[test]
fn ci_runs_the_ignored_gpu_tests() {
    let test_job = script_commands(&gitlab_job_body(&read(".gitlab-ci.yml"), "test"));
    assert_command_runs_ignored_tests(".gitlab-ci.yml test job", &test_job);
    let recipe = makefile_recipe(&read("Makefile"), "test-gpu");
    assert_command_runs_ignored_tests("Makefile test-gpu", std::slice::from_ref(&recipe));
}
