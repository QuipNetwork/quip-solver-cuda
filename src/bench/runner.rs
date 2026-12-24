use super::{
    assemble_record, backend_name, best_energy_metric, check_reads, default_bench_nodes,
    load_models, take_cell, uses_real, BenchContext, BenchError, BenchModel, CellConfig, HostSpans,
    MsaPath, RunArgs, SpanAggregator,
};
use crate::capacity::default_nodes;
use crate::cuda_device::CudaDevice;
use crate::schema::{Metric, Source};
use crate::streaming::{
    bench_many, bench_many_real, bench_plan, build_beta_schedule, float_plan, stream_width,
    DeviceTimings,
};
use crate::{KernelKind, SampleParams};
use std::collections::HashMap;
use std::fs::File;
use std::io::Write as _;
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tracing_subscriber::prelude::*;

fn reject_foreign_kernel_flags(kernel: KernelKind, args: &RunArgs) -> Result<(), BenchError> {
    if args.msa_path.is_some() && kernel != KernelKind::Msa {
        return Err(BenchError::Args(
            "--msa-path requires the MSA kernel".into(),
        ));
    }
    if args.msa_shared_spins.is_some() && kernel != KernelKind::Msa {
        return Err(BenchError::Args(
            "--msa-shared-spins requires the MSA kernel".into(),
        ));
    }
    Ok(())
}

fn sweep_counts(args: &RunArgs) -> &[u64] {
    if args.sweeps.is_empty() {
        &[1024]
    } else {
        args.sweeps.as_slice()
    }
}

/// Open the device and run every sweep count in `args`.
pub(super) fn run_run(
    device_index: usize,
    kernel: KernelKind,
    max_nodes: Option<usize>,
    args: &RunArgs,
) -> Result<(), BenchError> {
    reject_foreign_kernel_flags(kernel, args)?;
    std::fs::create_dir_all(&args.out).map_err(|e| BenchError::Io(e.to_string()))?;
    let sweeps = sweep_counts(args);
    let models = load_models(args)?;
    let (agg_layer, totals) = SpanAggregator::new();
    let flame = args
        .flame
        .as_ref()
        .map(|p| tracing_flame::FlameLayer::with_file(p).map_err(|e| BenchError::Io(e.to_string())))
        .transpose()?;
    let (flame_layer, flame_guard) = match flame {
        Some((layer, guard)) => (Some(layer), Some(guard)),
        None => (None, None),
    };
    let subscriber = tracing_subscriber::registry()
        .with(agg_layer)
        .with(flame_layer);
    tracing::subscriber::with_default(subscriber, || {
        measure_grid(
            device_index,
            kernel,
            max_nodes,
            args,
            sweeps,
            &models,
            &totals,
        )
    })?;
    if let Some(guard) = flame_guard {
        guard.flush().map_err(|e| BenchError::Io(e.to_string()))?;
    }
    Ok(())
}

fn measure_grid(
    device_index: usize,
    kernel: KernelKind,
    max_nodes: Option<usize>,
    args: &RunArgs,
    sweeps: &[u64],
    models: &[BenchModel],
    totals: &Arc<Mutex<HashMap<&'static str, u64>>>,
) -> Result<(), BenchError> {
    // Open for the kernel actually being benched, at the requested
    // capacity: the defaulting `open` would compile SA at 5000 and reject
    // any larger graph regardless of which binary is running.
    let mut device = open_bench_device(device_index, kernel, max_nodes, args.reads)?;
    device.msa_shared_spins_cap = args.msa_shared_spins;
    let nonces = bench_nonces(&device, kernel, args)?;
    let device_name = device
        .name()
        .unwrap_or_else(|_| format!("cuda-{device_index}"));
    // The JIT compile happened inside `open()`, under this same
    // subscriber, so its span landed in `totals` before any cell runs.
    let mut jit_ns = take_cell(totals).get("jit").copied();
    let ctx = BenchContext {
        device: &device,
        kernel,
        nonces,
        backend: backend_name(kernel),
        device_name,
        totals: Arc::clone(totals),
    };
    for &num_sweeps in sweeps {
        run_cell(&ctx, args, num_sweeps, models, &mut jit_ns)?;
    }
    Ok(())
}

fn open_bench_device(
    device_index: usize,
    kernel: KernelKind,
    max_nodes: Option<usize>,
    reads: u64,
) -> Result<CudaDevice, BenchError> {
    let mut device = CudaDevice::open_with_nodes(
        device_index,
        kernel,
        max_nodes.unwrap_or_else(|| default_nodes(kernel)),
    )
    .map_err(|e| BenchError::Device(e.to_string()))?;
    check_reads(kernel, reads)?;
    if max_nodes.is_none() {
        device.max_nodes = default_bench_nodes(kernel, &device.limits, reads);
    }
    Ok(device)
}

fn bench_nonces(
    device: &CudaDevice,
    kernel: KernelKind,
    args: &RunArgs,
) -> Result<usize, BenchError> {
    let width = stream_width(device, kernel);
    let nonces = args
        .nonces
        .map_or(width, |n| usize::try_from(n).unwrap_or(usize::MAX));
    if nonces > width {
        return Err(BenchError::Args(format!(
            "--nonces {nonces} exceeds the device's stream width of {width}"
        )));
    }
    Ok(nonces)
}

/// Run every model at one `num_sweeps` grid cell, appending one JSON line
/// per (model, measured repeat) to a single
/// `<out>/<backend>_n<nodes>_s<num_sweeps>.jsonl` file. `nodes` is read off
/// the first model: every model in a `bench run` invocation shares one
/// topology (the synthetic circulant graph's `--nodes`, or `--topology`'s node set).
fn run_cell(
    ctx: &BenchContext<'_>,
    args: &RunArgs,
    num_sweeps: u64,
    models: &[BenchModel],
    jit_ns: &mut Option<u64>,
) -> Result<(), BenchError> {
    let nodes = models
        .first()
        .and_then(|m| u64::try_from(m.graph.num_nodes()).ok())
        .unwrap_or(args.nodes);
    let path = args
        .out
        .join(format!("{}_n{nodes}_s{num_sweeps}.jsonl", ctx.backend));
    let mut file = File::create(&path).map_err(|e| BenchError::Io(e.to_string()))?;
    for model in models {
        run_model(ctx, args, num_sweeps, model, &mut file, jit_ns)?;
    }
    Ok(())
}

struct PreparedModel<'a> {
    graph: &'a crate::IsingGraph,
    params: SampleParams,
    msa_lane: Option<crate::cuda_device::MsaLane>,
    real: bool,
    cfg: CellConfig,
}

fn prepare_model<'a>(
    ctx: &BenchContext<'_>,
    args: &RunArgs,
    num_sweeps: u64,
    model: &'a BenchModel,
) -> Result<PreparedModel<'a>, BenchError> {
    let graph = &model.graph;
    let params = SampleParams {
        num_reads: usize::try_from(args.reads).unwrap_or(usize::MAX),
        num_sweeps: usize::try_from(num_sweeps).unwrap_or(usize::MAX),
        sweeps_per_beta: usize::try_from(args.sweeps_per_beta).unwrap_or(1),
        ..SampleParams::default()
    };
    let msa_lane = args.msa_path.and_then(MsaPath::lane);
    let real = uses_real(args);
    let plan = if real {
        float_plan(graph)
    } else {
        bench_plan(graph, ctx.kernel, msa_lane)
    }
    .map_err(|e| BenchError::Device(e.to_string()))?;
    let (beta, sweeps_per_beta) = build_beta_schedule(
        graph,
        params.num_sweeps,
        params.sweeps_per_beta,
        params.beta_range,
        params.schedule,
        plan.beta_factor(),
    );
    let cfg = CellConfig {
        reads: args.reads,
        num_sweeps,
        sweeps_per_beta: u64::try_from(sweeps_per_beta).unwrap_or(1),
        num_betas: u64::try_from(beta.len()).unwrap_or(1),
        nodes: u64::try_from(graph.num_nodes()).unwrap_or(args.nodes),
        edges: u64::try_from(graph.edges.len()).unwrap_or(0),
    };
    Ok(PreparedModel {
        graph,
        params,
        msa_lane,
        real,
        cfg,
    })
}

fn sample_model(
    ctx: &BenchContext<'_>,
    prepared: &PreparedModel<'_>,
    offset: f64,
) -> Result<(Option<Metric>, DeviceTimings), BenchError> {
    if prepared.real {
        let (reads, dev) =
            bench_many_real(ctx.device, prepared.graph, &prepared.params, ctx.nonces)
                .map_err(|e| BenchError::Device(e.to_string()))?;
        let best = reads
            .iter()
            .map(|read| read.energy + offset)
            .reduce(f64::min)
            .map(|energy| Metric::new("best_energy", energy, "energy", Source::CounterDerived));
        return Ok((best, dev));
    }
    let (reads, dev) = bench_many(
        ctx.device,
        prepared.graph,
        &prepared.params,
        ctx.kernel,
        prepared.msa_lane,
        ctx.nonces,
    )
    .map_err(|e| BenchError::Device(e.to_string()))?;
    Ok((best_energy_metric(&reads), dev))
}

struct MeasuredSample<'a> {
    best: Option<Metric>,
    dev: &'a DeviceTimings,
    spans: &'a HashMap<&'static str, u64>,
    model_total_ns: u64,
}

fn write_measured(
    ctx: &BenchContext<'_>,
    model: &BenchModel,
    prepared: &PreparedModel<'_>,
    sample: MeasuredSample<'_>,
    jit_ns: &mut Option<u64>,
    file: &mut File,
) -> Result<(), BenchError> {
    let host = HostSpans {
        problem_setup_ns: sample.spans.get("problem_setup").copied().unwrap_or(0),
        beta_build_ns: sample.spans.get("beta_build").copied().unwrap_or(0),
        energy_score_ns: sample.spans.get("energy_score").copied().unwrap_or(0),
        jit_ns: jit_ns.take(),
    };
    let mut record = assemble_record(
        ctx.backend,
        &ctx.device_name,
        &model.nonce,
        &model.topology_hash,
        &prepared.cfg,
        sample.dev,
        &host,
        sample.model_total_ns,
    );
    record.metrics.extend(sample.best);
    #[allow(clippy::cast_precision_loss)] // counts far below 2^53
    record.metrics.push(Metric::new(
        "concurrent_models",
        ctx.nonces as f64,
        "count",
        Source::Tracing,
    ));
    if ctx.kernel == KernelKind::Msa {
        let layout = crate::streaming::msa_layout(
            ctx.device,
            prepared.graph.num_nodes(),
            prepared.params.num_reads,
        );
        #[allow(clippy::cast_precision_loss)] // counts far below 2^53
        record.metrics.push(Metric::new(
            "shared_spins",
            layout.shared_spins as f64,
            "spins",
            Source::Tracing,
        ));
    }
    let line = serde_json::to_string(&record).map_err(|e| BenchError::Io(e.to_string()))?;
    writeln!(file, "{line}").map_err(|e| BenchError::Io(e.to_string()))
}

/// Warm up, then measure `args.repeats` isolated single-shot runs of one
/// model at one `num_sweeps` grid cell, appending each measured repeat's
/// JSON line to `file`.
fn run_model(
    ctx: &BenchContext<'_>,
    args: &RunArgs,
    num_sweeps: u64,
    model: &BenchModel,
    file: &mut File,
    jit_ns: &mut Option<u64>,
) -> Result<(), BenchError> {
    let prepared = prepare_model(ctx, args, num_sweeps, model)?;
    for i in 0..(args.warmup + args.repeats) {
        take_cell(&ctx.totals); // clear stale totals before the measured call
        let model_start = Instant::now();
        let (best, dev) = sample_model(ctx, &prepared, model.offset)?;
        let model_total_ns = u64::try_from(model_start.elapsed().as_nanos()).unwrap_or(u64::MAX);
        let spans = take_cell(&ctx.totals);
        if i < args.warmup {
            continue;
        }
        write_measured(
            ctx,
            model,
            &prepared,
            MeasuredSample {
                best,
                dev: &dev,
                spans: &spans,
                model_total_ns,
            },
            jit_ns,
            file,
        )?;
    }
    Ok(())
}
