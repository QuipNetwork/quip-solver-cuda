//! The support contract: every kernel compiles for every architecture in
//! [`SUPPORTED_ARCHS`] *and* the resulting PTX assembles with `ptxas` for
//! that architecture.
//!
//! The ptxas pass is load-bearing, not belt-and-braces: NVRTC will happily
//! emit instructions the target cannot execute (an unguarded `__nanosleep`
//! compiles fine into `sm_52` PTX), and the failure then surfaces as
//! `CUDA_ERROR_INVALID_PTX` at module load in production. `ptxas -arch=sm_N`
//! runs the same validation the driver JIT does, without a GPU.
//!
//! Needs the CUDA 12.9 toolkit (libnvrtc + ptxas) but no device — hence the
//! ignore; CI and `make test-archs` run it inside the CI image with
//! `--include-ignored`. Off that toolkit the compilation tests skip, for the reasons on
//! [`skip_outside_ci`].

use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
use quip_solver_cuda::cuda_device::{SA_WIDE_DEFINE, SUPPORTED_ARCHS};
use std::io::Write;
use std::process::{Command, Stdio};

const SA_SRC: &str = include_str!("../kernels/sa.cu");
const GIBBS_SRC: &str = include_str!("../kernels/gibbs.cu");
const MSA_SRC: &str = include_str!("../kernels/msa.cu");
const CLUSTER_SRC: &str = include_str!("../kernels/cluster.cu");
const FLOW_LOOPS_SRC: &str = include_str!("../kernels/flow_loops.cu");
const DIPOLAR_SRC: &str = include_str!("../kernels/dipolar.cu");
const SCREEN_SRC: &str = include_str!("../kernels/screen.cu");
const TORUS_SRC: &str = include_str!("../kernels/torus.cu");

// Keep the compiled shapes aligned with the device-open variants.
const KERNEL_VARIANTS: &[(&str, &str, usize, &[&str])] = &[
    ("sa", SA_SRC, 512, &[]),
    ("gibbs", GIBBS_SRC, 4800, &[]),
    (
        "gibbs-dense",
        GIBBS_SRC,
        4800,
        &["-DQUIP_GIBBS_DENSE", "-DQUIP_GIBBS_SPILL"],
    ),
    (
        "gibbs-i32-dense",
        GIBBS_SRC,
        4800,
        &[
            "-DQUIP_GIBBS_DENSE",
            "-DQUIP_GIBBS_SPILL",
            "-DQUIP_GIBBS_COEF_I32",
        ],
    ),
    (
        "gibbs-f32-dense",
        GIBBS_SRC,
        4800,
        &[
            "-DQUIP_GIBBS_DENSE",
            "-DQUIP_GIBBS_SPILL",
            "-DQUIP_GIBBS_COEF_F32",
        ],
    ),
    ("gibbs-spill", GIBBS_SRC, 4800, &["-DQUIP_GIBBS_SPILL"]),
    ("gibbs-i32", GIBBS_SRC, 4800, &["-DQUIP_GIBBS_COEF_I32"]),
    (
        "gibbs-i32-spill",
        GIBBS_SRC,
        4800,
        &["-DQUIP_GIBBS_COEF_I32", "-DQUIP_GIBBS_SPILL"],
    ),
    ("gibbs-f32", GIBBS_SRC, 4800, &["-DQUIP_GIBBS_COEF_F32"]),
    (
        "gibbs-f32-spill",
        GIBBS_SRC,
        4800,
        &["-DQUIP_GIBBS_COEF_F32", "-DQUIP_GIBBS_SPILL"],
    ),
    (
        "msa",
        MSA_SRC,
        quip_solver_cuda::capacity::MSA_DEFAULT_NODES,
        &[],
    ),
    ("sa-wide", SA_SRC, 512, &[SA_WIDE_DEFINE]),
    ("sa-dense", SA_SRC, 5000, &["-DQUIP_SA_DENSE"]),
    (
        "sa-wi8-dense",
        SA_SRC,
        5000,
        &["-DQUIP_SA_DENSE", "-DQUIP_SA_COEF_I8_DELTA_I32"],
    ),
    (
        "sa-wide-dense",
        SA_SRC,
        5000,
        &["-DQUIP_SA_DENSE", SA_WIDE_DEFINE],
    ),
    (
        "sa-f32-dense",
        SA_SRC,
        5000,
        &["-DQUIP_SA_DENSE", "-DQUIP_SA_COEF_F32"],
    ),
    ("sa-global", SA_SRC, 5000, &["-DQUIP_SA_GLOBAL_STATE"]),
    (
        "sa-wide-global",
        SA_SRC,
        5000,
        &["-DQUIP_SA_GLOBAL_STATE", SA_WIDE_DEFINE],
    ),
    ("sa-wi8", SA_SRC, 5000, &["-DQUIP_SA_COEF_I8_DELTA_I32"]),
    (
        "sa-wi8-global",
        SA_SRC,
        5000,
        &["-DQUIP_SA_GLOBAL_STATE", "-DQUIP_SA_COEF_I8_DELTA_I32"],
    ),
    ("sa-f32", SA_SRC, 5000, &["-DQUIP_SA_COEF_F32"]),
    (
        "sa-f32-global",
        SA_SRC,
        5000,
        &["-DQUIP_SA_GLOBAL_STATE", "-DQUIP_SA_COEF_F32"],
    ),
    (
        "msa-weighted-i32",
        MSA_SRC,
        quip_solver_cuda::capacity::MSA_DEFAULT_NODES,
        &["-DQUIP_MSA_WEIGHTED", "-DQUIP_MSA_LANE_I32"],
    ),
    (
        "msa-weighted-f32",
        MSA_SRC,
        quip_solver_cuda::capacity::MSA_DEFAULT_NODES,
        &["-DQUIP_MSA_WEIGHTED", "-DQUIP_MSA_LANE_F32"],
    ),
    (
        "msa-weighted-int8",
        MSA_SRC,
        quip_solver_cuda::capacity::MSA_DEFAULT_NODES,
        &[
            "-DQUIP_MSA_WEIGHTED",
            "-DQUIP_MSA_LANE_I32",
            "-DQUIP_MSA_COEF_I8",
        ],
    ),
    (
        "msa-real-f32",
        MSA_SRC,
        quip_solver_cuda::capacity::MSA_DEFAULT_NODES,
        &[
            "-DQUIP_MSA_WEIGHTED",
            "-DQUIP_MSA_LANE_F32",
            "-DQUIP_MSA_COEF_F32",
        ],
    ),
    // The screen sizes its shared memory per launch; the node define is unused.
    ("screen", SCREEN_SRC, 0, &[]),
    ("cluster", CLUSTER_SRC, 0, &[]),
    ("flow_loops", FLOW_LOOPS_SRC, 0, &[]),
    ("dipolar", DIPOLAR_SRC, 0, &[]),
    ("torus", TORUS_SRC, 0, &[]),
];

/// Reports whether the caller must return without testing anything, and says
/// so on stderr when it does.
///
/// The compilation tests here measure what the *toolkit* accepts, so they only carry
/// meaning on the pinned CUDA 12.9 one. A newer toolkit does not merely fail
/// them, it misreports them. CUDA 13 dropped `sm_70` and `sm_72` and renamed
/// `compute_101`, so the supported-architecture matrix
/// fails on three architectures while the kernels are fine, and
/// [`floor_is_real_one_arch_below_fails`] passes for the wrong reason — NVRTC
/// rejects `compute_62` as an unknown `-arch` value long before it can reject
/// `__nanosleep`. A wrong answer in either direction is worse than no answer.
///
/// GitLab sets `CI` in every job. The `Makefile` passes it into the CI image,
/// so `make test-archs` and `make test-gpu` count as well. Nothing else does,
/// which is the intent: the toolkit these tests need only exists there.
///
/// The GPU `test` job of the pipeline sets `QUIP_SKIP_ARCH_COVERAGE`, because
/// the `arch-coverage` job runs these tests on a host with no GPU.
fn skip_outside_ci(test: &str) -> bool {
    if std::env::var_os("QUIP_SKIP_ARCH_COVERAGE").is_some() {
        drop(writeln!(
            std::io::stderr(),
            "SKIP {test}: the arch-coverage job runs it."
        ));
        return true;
    }
    if std::env::var_os("CI").is_some() {
        return false;
    }
    // Straight to fd 2 rather than `eprintln!`, which libtest captures and
    // then discards for a passing test. A skip nobody sees reads exactly like
    // a test that ran and found nothing wrong.
    drop(writeln!(
        std::io::stderr(),
        "SKIP {test}: needs the CUDA 12.9 toolkit. Run `make test-archs`."
    ));
    true
}

/// Compile one kernel for one arch and assemble the PTX for that same arch.
fn compile_and_assemble(
    name: &str,
    src: &str,
    nodes: usize,
    arch: i32,
    defines: &[&str],
) -> Result<(), String> {
    let mut opts = CompileOptions {
        use_fast_math: Some(true),
        options: vec![
            format!("-DQUIP_MAX_NODES={nodes}"),
            format!("--gpu-architecture=compute_{arch}"),
        ],
        ..Default::default()
    };
    opts.options.extend(defines.iter().map(|s| (*s).to_owned()));
    let ptx = compile_ptx_with_opts(src, opts)
        .map_err(|e| format!("{name} @ compute_{arch}: NVRTC: {e}"))?;

    let mut child = Command::new("ptxas")
        .args([
            format!("-arch=sm_{arch}"),
            "-o".into(),
            "/dev/null".into(),
            "/dev/stdin".into(),
        ])
        .stdin(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("{name} @ sm_{arch}: ptxas spawn: {e} (CUDA toolkit on PATH?)"))?;
    child
        .stdin
        .take()
        .expect("piped stdin")
        .write_all(ptx.to_src().as_bytes())
        .map_err(|e| format!("{name} @ sm_{arch}: ptxas stdin: {e}"))?;
    let out = child
        .wait_with_output()
        .map_err(|e| format!("{name} @ sm_{arch}: ptxas wait: {e}"))?;
    if out.status.success() {
        Ok(())
    } else {
        Err(format!(
            "{name} @ sm_{arch}: ptxas: {}",
            String::from_utf8_lossy(&out.stderr)
        ))
    }
}

fn assert_kernel_variants(arch: i32, kernel: &str) {
    if skip_outside_ci(&format!("{kernel} @ compute_{arch}")) {
        return;
    }
    let started = std::time::Instant::now();
    let mut checked = 0;
    let mut failures = Vec::new();
    for &(name, src, nodes, defines) in KERNEL_VARIANTS {
        if name.split('-').next() == Some(kernel) {
            checked += 1;
            if let Err(error) = compile_and_assemble(name, src, nodes, arch, defines) {
                failures.push(error);
            }
        }
    }
    if kernel == "cluster" || kernel == "flow_loops" {
        drop(writeln!(std::io::stderr(),
            "{kernel} @ compute_{arch}: compile and assembly {:.3}s; device execution UNTESTED (toolkit-only check)",
            started.elapsed().as_secs_f64()));
    }
    assert!(checked > 0, "no variants for {kernel}");
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

macro_rules! architecture_tests {
    ($($module:ident => $arch:literal),+ $(,)?) => {
        #[test]
        fn architecture_matrix_matches_support_contract() {
            assert_eq!(&[$($arch),+], SUPPORTED_ARCHS);
            for &(name, ..) in KERNEL_VARIANTS {
                assert!(matches!(name.split('-').next(), Some("sa" | "gibbs" | "msa" | "screen" | "cluster" | "flow_loops" | "dipolar" | "torus")));
            }
        }

        $(mod $module {
            #[test]
            #[ignore = "needs the CUDA 12.9 toolkit (make test-archs runs it in the CI image)"]
            fn sa() { super::assert_kernel_variants($arch, "sa"); }

            #[test]
            #[ignore = "needs the CUDA 12.9 toolkit (make test-archs runs it in the CI image)"]
            fn gibbs() { super::assert_kernel_variants($arch, "gibbs"); }

            #[test]
            #[ignore = "needs the CUDA 12.9 toolkit (make test-archs runs it in the CI image)"]
            fn msa() { super::assert_kernel_variants($arch, "msa"); }

            #[test]
            #[ignore = "needs the CUDA 12.9 toolkit (make test-archs runs it in the CI image)"]
            fn screen() { super::assert_kernel_variants($arch, "screen"); }

            #[test]
            #[ignore = "needs the CUDA 12.9 toolkit (make test-archs runs it in the CI image)"]
            fn cluster() { super::assert_kernel_variants($arch, "cluster"); }

            #[test]
            #[ignore = "needs the CUDA 12.9 toolkit (make test-archs runs it in the CI image)"]
            fn flow_loops() { super::assert_kernel_variants($arch, "flow_loops"); }

            #[test]
            #[ignore = "needs the CUDA 12.9 toolkit (make test-archs runs it in the CI image)"]
            fn dipolar() { super::assert_kernel_variants($arch, "dipolar"); }

            #[test]
            #[ignore = "needs the CUDA 12.9 toolkit (make test-archs runs it in the CI image)"]
            fn torus() { super::assert_kernel_variants($arch, "torus"); }
        })+
    };
}

architecture_tests! {
    sm_70 => 70, sm_72 => 72, sm_75 => 75,
    sm_80 => 80, sm_86 => 86, sm_87 => 87, sm_89 => 89,
    sm_90 => 90, sm_100 => 100, sm_101 => 101, sm_103 => 103,
    sm_120 => 120, sm_121 => 121,
}

#[test]
#[ignore = "needs the CUDA 12.9 toolkit (make test-archs runs it in the CI image)"]
fn floor_is_real_one_arch_below_fails() {
    if skip_outside_ci("floor_is_real_one_arch_below_fails") {
        return;
    }
    // The contract's lower bound is meaningful: one step below the floor the
    // kernels must NOT build (they call `__nanosleep`, sm_70+). If this
    // starts passing, the kernels gained a pre-Volta path and SUPPORTED_ARCHS
    // should be widened deliberately.
    let below = SUPPORTED_ARCHS[0] - 8; // 70 -> 62 (Pascal)
    assert!(
        compile_and_assemble("sa", SA_SRC, 512, below, &[]).is_err(),
        "sa unexpectedly built at compute_{below}; revisit SUPPORTED_ARCHS"
    );
}
