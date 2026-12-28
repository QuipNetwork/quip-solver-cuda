# `quip-solver-cuda`

CUDA Ising miners for the [quip.network](https://gitlab.com/quip.network) v0.3 mining protocol.
Each solver has its own binary. See the list below. **amd64 only.**

Each process binds one CUDA device (`--device N`) and drives it directly.
The coordinator takes N from the `[cuda.N]` config section and passes it as
`--device N`. The miner warns at startup when its `cuda-N` label and `--device`
disagree, and the label never overrides the flag.
Solver kernels and the lease probe (`kernels/screen.cu`) are JIT-compiled via NVRTC at
runtime through `cudarc`'s `dynamic-loading` feature. **Building this crate
does not require the CUDA toolkit.** Running the binaries needs a CUDA GPU
and driver.

Supported GPUs have compute capability 7.0 (Volta) through 12.1 (consumer
Blackwell). The floor comes from the kernels (`__nanosleep` is sm_70+).
The ceiling comes from NVRTC 12.9 (`cuda-12090` in `Cargo.toml`).
The miner compiles kernels for each device's detected capability, clamped into
that range. A capability that the toolkit lacks, such as 8.8, gets the next
lower architecture and loads through the driver's forward-compatible PTX JIT.
`SUPPORTED_ARCHS` in
`src/cuda_device.rs` is the contract and `tests/arch_coverage.rs` enforces it
(`make test-archs`). The host scores energies with the canonical
`quip_protocol::scoring::energy_milli` so results match consensus.
`quip-cuda-msa` keeps as many spins as fit in the opt-in shared memory per
block and spills the rest to a per-nonce buffer in device memory. Node and
coupler limits come from device memory divided among instances,
one per SM. With 15 GiB free, 48 SMs and 128 reads, the A4000 advertises
3,987,491 uncoupled nodes. It also fits 44,486,028 dense couplers at 9,433 complete nodes.
These independent Binary limits use the default 64-beta schedule. A model near both limits can
exceed memory. The miner checks each model before allocation, including its
precision and schedule length. Shared memory sets how many spins stay on chip.
The miner refuses a session whose buffers exceed device memory. At 200,000 nodes
and 4,000,000 edges with 48 models, the A4000 measured about 2 GiB for unit
models and 5.2 GiB for weighted i32 models (see the
[A4000 spill measurements](docs/perf/2026-10-msa-dram-spill-a4000.md)).

SA and Gibbs also derive their limits from device memory split among instances.
SA uses one SM per instance. Gibbs uses four SMs per instance.
A device with 48 SMs runs 48 SA instances or 12 Gibbs instances.

SA uses local state for sparse models through 5,000 nodes. Larger sparse models use global state.
Gibbs keeps its static shared array for sparse models through 4,800 nodes.
Other Gibbs models keep a shared spin prefix. The rest of the spins use device memory.

Both kernels choose the sparse or dense route that needs less memory.
Their node limits describe Binary models with no edges. Their coupler limits describe complete Binary models.
These limits use the default read count and 64 beta entries.
Each model must fit with its own edges, precision, and beta count.
Use `--max-nodes` to set a lower node limit.

Run `quip-cuda-sa --probe-capacity`, `quip-cuda-gibbs --probe-capacity`, or `quip-cuda-msa --probe-capacity` to show the device capacity grid.
Add `--device N` to select a GPU or `--json` for machine-readable output.
The JSON includes the kernel name.

The grid uses the read cap and 64 beta entries.
It shows Binary, Int8, Int32, and Float32 limits for degree 20, degree 60, and complete models.
Precision applies to both fields and couplers. Int32 also counts its integer acceptance tables where required.

Each cell shows variables, couplers, bytes per instance, and the storage tier.
SA tiers are local, global, and dense. Gibbs and MSA use shared, spill, and dense tiers.
Without measured slowdown data, the probe reports unknown slowdown for SA and Gibbs.
Use `quip-cuda-msa bench run --complete N --precision int8 --out DIR` to benchmark a complete graph.
The precision options are `binary`, `int8`, `int32`, and `float`.
By default, `bench run` anneals as many models at once as a miner does: one for each instance the device holds.
Use `--nonces 1` to measure the time of one model alone.

## Binaries

| binary | algorithm |
|--------|-----------|
| `quip-cuda-sa` | simulated annealing (Metropolis) |
| `quip-cuda-msa` | multi-spin coded simulated annealing, 64 reads per word |
| `quip-cuda-msa-descent` | the `quip-cuda-msa` kernel, then host greedy and loop descent |
| `quip-cuda-gibbs` | heat-bath Gibbs |
| `quip-cuda-otsuka` | Otsuka cluster annealing for `quip/twisted-ice-dimer` jobs, CUDA SA otherwise |
| `quip-cuda-torus` | continuous-angle Collective Switched Motion (arXiv:2605.30355), shared-memory accelerated for planar and torus graphs |

Each [release](https://gitlab.com/quip.network/quip-solver-cuda/-/releases)
provides prebuilt `amd64` binaries.

## Model limits

All three binaries list `exact-coefficients` in `--capabilities`.
They refuse any model that they cannot represent exactly, with a capacity error.

The model scale is the greatest common divisor (`GCD`) of its nonzero coefficients.
The scale uses milli units.

At each spin, add `|h|` and all `|J|` on its edges.
The local field bound is the largest of these sums.

- **SA:** solves every whole-milli model up to a local field of 536,870,911 milli.
  SA uses the int8 kernel when `max_i(|h_i| + sum_j |J_ij|) / GCD_step <= 63`.
  This bound keeps the flip delta within int8 because `2 * field <= 127`.
  Larger deltas use i32 arithmetic, with i8 coefficients when the scaled values fit.
  Wider coefficients use the fixed-point wide kernel.
  A complete graph with unit couplings and zero fields has field 63 at 64 nodes. It uses int8.
  At 65 nodes, its field is 64 and it uses wide.
  Its accept decision uses integers only, so the same seed gives the same decision on every GPU.
  The SA identity advertises 536,870,910 milli because `quip-solver-core` 0.0.3 `--solve` does not round coefficients (QUI-1813).
  The wide kernel cannot accept a move whose Metropolis probability is below about 7.6e-6.
- **Gibbs:** uses i8 storage when absolute coefficients are at most 127 times the model's GCD step.
  Wider whole-milli coefficients use i32 storage and field arithmetic.
  The wide path accepts local fields up to 536,870,911 milli.
- **MSA:** chooses sparse or dense storage by calibrated edge density and memory footprint, with sparse support past degree 62 on both unit and weighted models.
  Models with `h` in {-1, 0, 1} and `J` in {-1, 1} use the unit-weight kernel.
  Other models use the weighted kernel at the model's GCD step.
  Its local field bound is 16,777,215 times that step, or 16,777,215 milli at scale 1.
  On sparse storage, the weighted kernel with whole-step coefficients gives each replica its own Metropolis draw.
  It has an F32 lane and an I32 lane. The solver selects the lane from the color classes of the topology and the read count.
  It selects F32 when the largest color class times the count of 64-read words is at most 4, and I32 for each larger model.
  The integer accept decision of I32 is the same on every GPU model. The decision of F32 is not required to be.
  Both sparse and dense storage serve jobs up to 1,024 reads in power-of-two 64-read words (1 to 16 words).
  See the [weighted lane](docs/benchmarks/2026-10-msa-weighted-lanes.md) and [dense-model](docs/benchmarks/2026-11-msa-weighted-dense.md) measurements, plus the [spillover expansion](docs/benchmarks/2026-12-msa-spillover-parity.md) report.

The unit mining paths pass the timing and energy checks against `main` at `8826ca3` on the RTX A4000.
See the [base and branch comparison](docs/benchmarks/2026-10-exact-coefficients-corpus.md) for per-binary results and evidence.

## Build

```sh
cargo build --release
```

`cudarc` uses `dynamic-loading`, so the build links against no CUDA libraries.
The miner loads the CUDA driver and compiles kernels at process start.

[quip.network/quip-solver-core](https://gitlab.com/quip.network/quip-solver-core)
publishes the solver contract (`quip-proto`, `quip-protocol`, `quip-solver-core`) to crates.io.

## Running

Requires a CUDA-capable GPU and driver at runtime.

**Connect to a coordinator** (production):

```sh
quip-cuda-sa --quip-coordinator unix:///run/quip/coord.sock --device 0
```

**Driver / fixed-input (run in isolation).** Use the coordinator's
`drive` harness pointed at the binary — `--source random` for golden-drawn
problems, `--source list <jsonl>` for a fixed replay:

```sh
quip-coordinator drive --miner ./quip-cuda-sa \
  --source random --topology-preset advantage2-system1 \
  --count 8 --num-reads 16 --num-sweeps 1030 --report out.jsonl
```

**Introspection:**

```sh
quip-cuda-sa --capabilities   # capabilities JSON
quip-cuda-sa --check          # probe the backend is runnable
```

`--capabilities` does not open the device. It reports limits for a small
reference device (64 MiB free, one SM). A session reports the limits of the
device it opens. If the device does not open, `--check`, `--solve`, and a
session exit 69. This includes a host with no visible GPU, and a host with the
driver but no NVRTC.

### Beta ladder

This crate builds on release 0.0.18 of the solver contract and speaks protocol version 3.
It refuses a coordinator that answers with version 2, so update the coordinator first.

A version 3 coordinator can send a beta range and a schedule kind. The solver takes each value from the first source that has it:

1. The job, for one model.
2. `Configure`, for the session.
3. The range that the solver derives from the coefficients of the model, and a geometric schedule.

Each job of the SA, Gibbs, and MSA binaries runs its own ladder. Two jobs share a launch when these three are equal:

- The edge list.
- The sweeps, the sweeps for each beta, and the reads.
- The coefficient path and step.

Models with different weights derive different ranges, and one launch serves them.
A job with a linear schedule and a job with a geometric schedule also share a launch.

`--solve` reports the ladder that the kernel ran in `sampler.beta_ladder`.

## Multi-spin kernel (`quip-cuda-msa`)

`kernels/msa.cu` is a CUDA port of the multi-spin coded simulated annealing
in `quip-solver-cpu`'s `quip-cpu-msa` (Isakov, Zintchenko, Rønnow, Troyer,
*Optimised simulated annealing for Ising spin glasses*, Comput. Phys. Commun.
192, 2015). 64 replicas share one 64-bit word per spin. A job of 128 reads is
two words. The Metropolis test is an integer comparison against a per-rung
threshold table. Spins update one color class at a time, with the same greedy
coloring the Gibbs kernel uses. One block anneals one problem in shared
memory with a global spill buffer. The full MSA kernel computes no energies. The host rescores every sample with
`energy_milli`, so results are consensus-scored like the other kernels.

The unit kernel uses couplings and fields by sign. Consensus problems have
`J` in {-1, 1} and `h` in {-1, 0, 1}, which it represents exactly.
Other supported whole-milli models use the weighted kernel at their own scale.
The miner refuses any model that exceeds the coefficient or local field bounds.
Unit models past degree 62 run the wide bit-sliced sparse kernel unless dense storage is faster or smaller in device memory.

The first K spins live in shared memory. To get K, subtract 8720 bytes from the opt-in shared memory per block.
Divide by 8 times the number of replica words. At 128 reads, two words use 16 bytes per spin.
A 99 KB part holds 5791 spins.
Turing uses 64 reads and holds 7102 spins in shared memory.
Spins past K live in a per-nonce global buffer,
which reaches L2 and then DRAM as the graph grows. Placement does not change
the samples: a spilled run returns the same reads as an all-shared run of the
same seed. Without `--max-nodes`, the miner uses its device-derived node limit.
The flag sets a lower cap. A value that exceeds the device limit fails at open.
The error names the largest capacity that fits.
See the [A4000 spill measurements](docs/perf/2026-10-msa-dram-spill-a4000.md)
for the throughput at each size.

Two host-side changes came with it and apply to `quip-cuda-sa` too:

* **Stop on cancel.** When the coordinator cancels a round, in-flight models
  stop at the next rung instead of running to completion. The new round
  starts within milliseconds rather than after a full batch.
* **Parallel scoring.** The host rescores downloaded samples on `QUIP_SCORE_THREADS`
  threads (default 4). With one thread the sampler capped a fast kernel at
  about 20 jobs per second and left the GPU idle between batches.

## Host descent (`quip-cuda-msa-descent`)

`quip-cuda-msa-descent` runs the `quip-cuda-msa` kernel and then the
`msa-nat-loop/1` descent on the host for each job:

1. Natural-move greedy descent on every read. The moves are single flips,
   coupled pairs, the 3-spin and 4-spin subsets of each tile, and the rigid
   groups of strong bonds.
2. Loop descent on the read with the lowest raw energy: up to 10 rounds of
   a worm descent on the gauged K4 tiles, then greedy descent. The worm seed
   comes from the job seed.
3. The loop state replaces the greedy state of that read only when its
   energy is lower.

The binary rescores every returned state exactly on the job graph. When the
descent cannot run or a check fails, the job logs a warning and returns the
raw kernel reads. A `quip/charged-ice@1` job, with any valid parameters,
takes its tiles from the instance metadata, checked against the job graph.
A plain job recovers its tiles from the couplings. Each tile is a K4 clique
whose six couplings have the same size and the gauged antiferromagnetic sign
pattern, with at most two tiles per spin. Recovery skips a model with a
degree over 32, or one that needs more than 64 coupling lookups per edge.
Such a model gets greedy descent without tiles.

The descent runs on jobs with at most 262,144 nodes and 4,194,304 edges. A
job of 200,000 nodes at degree 20 fits. A larger job logs the skip and returns
its raw reads. The binary lists only `ISING_SAMPLE` and rejects coordinator
leases with `UNSUPPORTED_KIND`. The binary logs `kernel_s`,
`descent_s`, and the raw, greedy, loop, and final best energies of each job.

`tests/msa_descent.rs` checks the descent against the research code on
regenerated charged-ice instances, with the tiles in the same order. A plain
job lists its recovered tiles in ascending node order and seeds the worm from
the job seed. The archived research run used another tile order and a seed
from the nonce, and a comparison with the archived results is statistical,
not read by read.

Every sweep but the last of an anneal leaves one node out, chosen afresh each
sweep. The kernels accept a flat move (`ΔE = 0`) without a draw, so on a model
with no linear field a sweep that visited every node the same way each time
moved the domain walls of a chain in step, and a read kept the energy of its
random start (QUI-1980). `quip-cuda-sa` draws the node from the thread's
stream. The sparse `quip-cuda-msa` unit kernel takes it per replica word from
the high half of a hash of the slot seed and the sweep position. The
sparse weighted kernel with whole-step coefficients leaves no node out.
It takes a flat move 15 times in 16. The dense
kernel and the lease screen take one node for all replicas from the same kind
of hash. A model of one node leaves none out. `tests/zero_field_gpu.rs` runs a
zero-field ring and a zero-field Max-Cut lattice through `--solve` on both
binaries.

## Lease screening (`quip-cuda-msa`)

MSA accepts coordinator salt leases and screens each salt before a full solve.
By default, the probe draws couplings on the device with ChaCha8 and runs
4 reads for 512 sweeps. An adaptive energy cutoff keeps about 1 in 16 salts.
Probe target hits always proceed. The miner also audits about 1 in 200 rejects.
Kept and audited salts receive a full MSA solve with exact host scoring.

The probe requires zero fields, both −1000 and +1000 milli couplings, degree
at most 20, and a topology that fits the device's shared memory.
Other supported models use Direct mode, which fully solves every salt.
This includes weighted models and the production topology on Turing's 64 KB budget.
SA and Gibbs solve jobs sent by the coordinator.

Plain stream sessions do not take the lease turn. A sustained full-width plain
stream on the same device can delay a lease probe and its cancellation until
the plain session drains.

The coordinator supplies these keys in the miner configuration:

| `[screen]` key | Default | Accepted values |
| --- | --- | --- |
| `enabled` | `true` | `true` or `false`. Set `false` for Direct mode. |
| `keep_denominator` | `16` | 2–100,000. Target keep fraction is 1/value. |
| `audit_denominator` | `200` | 0 or 2–1,000,000. Audit fraction of rejects is 1/value. Zero disables audits. |
| `probe_reads_log2` | `2` | 2–5, for 4–32 reads. |
| `probe_sweeps` | `512` | 1–2048. |

Invalid numeric values log an error and keep the previous value.
Audits observe full-solve quality but do not adjust the cutoff.

On an RTX A4000 with Aglais, a ten-minute trial found 6.7 times as many
target hits per second as Direct mode. Direct shared the GPU late in that trial.
The first eight minutes gave a ratio of 6.2.
See the [calibration and session results](docs/perf/2026-10-cuda-lease-screen.md) for methods and limits.

The probe kernel comes from rdyplayerB's
[QuipNetwork/quip-solver-cuda#1](https://github.com/QuipNetwork/quip-solver-cuda/pull/1).

## Torus solver (`quip-cuda-torus`)

`quip-cuda-torus` runs continuous-angle Collective Switched Motion (Zick, Shukla,
Marakov, arXiv:2605.30355) on one CUDA GPU. Each spin maps to an angle in
`[0, 360)` degrees. A sweep updates every edge in one proper edge-color class in
parallel and applies a dual-window twist near a random axis every 3 sweeps.
Readout picks the lowest-energy spin vector across 100 circle bisectors. Local
fields couple each angle to a per-trial moving ghost angle that steps against
the net field torque.

When one trial's angle row (`4 * N` bytes) fits inside opt-in block shared
memory (up to about 24,576 nodes on `sm_86`), `torus_anneal_smem` keeps angles
on chip across every sweep. Larger models fall back to `torus_anneal_global`.
The solver ignores `beta_range`, `sweeps_per_beta`, and `schedule` because this
dynamics has no inverse temperature. Set `QUIP_TORUS_WIDTH` to a power-of-two
warp count (`32` through `1024`) to override the automatic threads-per-trial
width.

## Otsuka cluster miner (`quip-cuda-otsuka`)

`quip-cuda-otsuka` anneals `quip/twisted-ice-dimer` jobs with tile and pair
cluster moves and sends every other job to CUDA SA. Between kernel launches the
host runs a population step, as the CPU Otsuka sampler does: it resamples the
reads by their true energies and swaps Houdayer clusters between pairs of reads
from beta 3.

| Setting (`[cuda.N]` key, or environment) | Default | Meaning |
| --- | --- | --- |
| `otsuka_beta` / `QUIP_OTSUKA_BETA` | `1,8` | Beta range for jobs that carry none. `stock` keeps the job's own range. |
| `otsuka_resamples` / `QUIP_OTSUKA_RESAMPLES` | `256` | Population steps per anneal. `0` turns them off. |
| `otsuka_houdayer` / `QUIP_OTSUKA_HOUDAYER` | `1` | Houdayer rounds per population step. |
| `otsuka_chunk` / `QUIP_OTSUKA_CHUNK` | `16` | Sweeps per kernel launch. |
| `otsuka_reads`, `otsuka_sweeps` / `QUIP_OTSUKA_READS`, `QUIP_OTSUKA_SWEEPS` | job budget | Pin the replicas and sweeps of every job. |
| `QUIP_OTSUKA_TILE_MILLI`, `QUIP_OTSUKA_PAIR_MILLI` | `250` | Cluster-draw weights, the research default. `1000` is full weight. |
| `QUIP_OTSUKA_WEAK_SCALE` | `1.5` | Scale on the weak couplings in the anneal model. Reported energies stay exact. |

On the first Aglais twisted-ice graph (4,575 nodes, recipe w62-p1200) with an
RTX 5090 Laptop GPU, the previous settings reached about −5,030 in 33 s per salt.
The defaults in the table reach about −5,054 in 2.4 s at 160 reads by 8,192 sweeps.

### Lease screening

With `QUIP_OTSUKA_SCREEN="threads,warm,keep"` set, the miner works family
leases itself. It generates every salt on `threads` CPU threads, scores each
instance from four structural counts, and keeps the best `keep`. The GPU solves
only the kept salts. The best few get a short solve, and the best of those gets
one long anneal. See `src/cluster/screen_lease.rs` for the score and the other settings
(`QUIP_OTSUKA_SCREEN_RUNGS`, `QUIP_OTSUKA_SCREEN_SCORE`,
`QUIP_OTSUKA_SCREEN_HOLDERS`). A typical value is `20,10000,48` on a 24-thread
host. Each miner process owns one GPU and starts its own generator threads, so
on a host with more than one GPU, divide `threads` between the processes.
Leave cores for the host population step. On a 32-thread host with two A4000
cards, a probe took 6.5 s with 10 threads per process and 13.5 s with 14.

On the current Aglais graph (4,560 nodes, recipe w45-p1350) and the same
machine, 600 s bench rounds averaged a best energy of −5,074.4 without screening
(every salt solved at 160 by 8,192, the best re-solved deeper) and −5,082.3 with
it. Running live, the miner's share of rounds rose from 1 in about 600 to about
6 %.

On two RTX A4000 cards, screening reached a round best 12.5 units lower than
solving every salt, and an estimated 8 to 11 % of rounds. See the
[A4000 round measurements](docs/perf/2026-11-16-otsuka-rounds-a4000.md).

## Sharing the graphics processor

`--yielding` lets the miner share a GPU. The NVML governor measures the load
from other processes and compares it against `--utilization`. It does not use
device-wide `utilization` for this decision, because that figure counts the
miner's own kernels. A busy miner holds device-wide `utilization` near 100
percent, so a governor that read it would throttle against itself.

When another process passes the ceiling, the miner ends its current session and
waits. Ending the session is what frees the SMs. The kernel is persistent and
holds its SMs until teardown, so a pause inside a session yields nothing.

Per-process attribution needs both NVML support and a process ID that matches.
Inside a container, or on WSL2, the governor falls back to device-wide
`utilization` and logs which method it uses. The fallback applies only while
another process holds a context. A miner alone on a GPU never throttles.

## Session recovery

Each device handle precreates 64 pairs of compute and transfer streams.
At most 64 sessions per handle run concurrently.
Further sessions wait for a pair to return after teardown drains both streams.
Session setup creates no streams while persistent kernels run.

The driver ends a self-feeding session and builds a new one in two cases.

The pipeline goes empty. Nothing is in flight and the queue holds nothing, so no
completion can arrive. The kernel is persistent and keeps every SM it launched
with, so a wait inside the session holds the device for no work. After the
pipeline stays empty for 2 seconds, the driver ends the session and parks in a
blocking receive. The next seed starts a new session.

No slot completes. The host waits for a slot to complete. The kernel waits for a slot to become ready.
If these states diverge, both sides wait. Each side behaves as written. Neither can detect the stall. The driver
sets the cutoff to the larger of the floor and 4 times the longest gap between completions.
The default floor is the larger of 600 seconds and the job's total sweep count times 0.0004 seconds.
The total sweep count is the number of beta entries times the sweeps per beta in the built schedule.
Jobs in one session share these sweep settings.
At 8,388,608 sweeps, the default floor is 3,355.4432 seconds, about 56 minutes.

All three binaries accept `--stall-secs-per-sweep <SECONDS>` to change the per-sweep allowance.
Only positive, finite values are valid.

Use `--stall-floor-secs <SECONDS>` to set a fixed floor of at least 1 whole second.
This flag replaces the scaled floor and its 600-second lower bound.
The cutoff can still grow to 4 times the longest observed completion gap.
The driver rejects held jobs once the cutoff passes. It then starts a new session.
The coordinator refunds the credits for those jobs.
The driver logs one line:

```text
quip-solver-cuda: no slot completed in 612.4s; rebuilding the self-feeding session
```

## Driver time budget

The stream driver can account for its own wall clock, one window at a time.
Use it to find where driver time goes when throughput falls.

Accounting is off by default. The table lists the environment variables.
`QUIP_SCORE_THREADS` applies to every binary whether accounting is on or off.

| Variable | Effect |
| -- | -- |
| `QUIP_DRIVER_BUDGET` | Set to `1` to turn accounting on. Any other value leaves it off. |
| `QUIP_DRIVER_BUDGET_WINDOW` | Report period in seconds. Default 60. |
| `QUIP_DRIVER_BUDGET_OUT` | Path to append one JSON object per window. Optional. |
| `QUIP_SCORE_THREADS` | Host threads that score one job's reads. Default 4. Values below 1 fall back to the default. |

Each window logs one line:

```text
[QUI-870 budget] win=12 up=48.0min att/s=2.60 | poll=3.1% ul=1.2% dl=8.4% score=6.0% consumer=71.0% throttle=0.0% spin=10.2% unacct=0.1%
```

The buckets are `poll` (ctrl mailbox reads), `ul` (slot uploads), `dl` (sample
downloads), `score` (host-side energy scoring), `consumer` (blocking sends to
the result channel), `throttle` (time yielded to another GPU user), and `spin`
(the idle backoff). `unacct` is window time that no bucket claimed.

Read the output by asking which bucket grows while `att/s` falls. A growing
`unacct` share is a result too. It means the cost sits outside every region the
driver measures.

### Soak test

`tests/driver_budget_soak.rs` drives the streaming loop for a set duration. It
records `att/s` alongside the NVML readings for board power, core clock, and temperature:

```sh
QUIP_DRIVER_BUDGET=1 QUIP_DRIVER_BUDGET_WINDOW=300 \
QUIP_DRIVER_BUDGET_OUT=/tmp/soak_budget.jsonl \
QUIP_SOAK_MINUTES=240 QUIP_SOAK_SAMPLE_SECS=120 \
QUIP_SOAK_SAMPLE_OUT=/tmp/soak_samples.csv \
cargo test --release --features long-tests --test driver_budget_soak -- --ignored --nocapture
```

Read the clock column before the throughput column. A card that throttles on
temperature loses core clock, and that loss looks like a software decay.

## Tests

```sh
cargo test --release                       # host-only tests
cargo test --release -- --include-ignored  # adds the CUDA-device tests
make test-long                            # adds the manual long GPU tests
```

The ten-minute `pipeline::whole_pipeline` benchmark skips unless `LEASE_PIPELINE_OUT`
names a directory that contains `corpus-4096.csv` from the
[lease screen calibration](docs/perf/2026-10-cuda-lease-screen.md).

`tests/arch_coverage.rs` needs the pinned CUDA 12.9 toolkit, so it skips unless
the environment sets `CI`. Run it with `make test-archs`, which supplies both
the toolkit and the variable. On a different toolkit the test measures that
toolkit's own architecture support instead of the kernels, so a skip is the
correct result. Each skipped test prints a `SKIP` line.

Conformance/golden and handshake tests drive the binary in isolation via
`quip-solver-conformance`'s driver and check energies against its bundled
golden vectors.
Tests that need a live CUDA device carry `#[ignore]`, so a machine without a
GPU reports them as ignored. Run them with `--include-ignored`
on a CUDA host.

## Continuous integration

A branch pipeline runs three jobs together:

- `test` runs `fmt`, `clippy`, and the GPU suite on a GPU host. One `test` job runs at a time, because the capacity tests compare the free memory of the card before and after an allocation.
- `arch-coverage` runs `tests/arch_coverage.rs` on a host with no GPU. The default branch always runs it. Another branch runs it when a kernel, `src/cuda_device.rs`, the test, a Cargo manifest, or the toolchain differs from the default branch.
- `build-amd64` builds the binaries.

A new commit on a branch cancels the pipeline of the commit before it. A pipeline of the default branch or of a tag always finishes.

A tag pipeline runs no tests. The `tag-on-main` job fails a tag whose commit is not on the default branch, where the commit already passed the tests. Push a release tag after the pipeline of that commit passes.

The jobs run on a toolchain image that `.gitlab/ci-toolchain.Dockerfile`
defines. The image holds the CUDA 12.9.1 toolkit, the C build tools, and Rust
1.97.1 with clippy and rustfmt. The jobs install nothing. `make ci-image` builds
the same file for the local `make` targets.

The jobs pull the image by digest, from `TOOLCHAIN_IMAGE` in `.gitlab-ci.yml`.
To change the image:

1. Edit the Dockerfile and push the branch. A branch push that changes the
   Dockerfile runs the `build-toolchain-image` job. On other pipelines the job
   is manual.
2. Copy the `TOOLCHAIN_IMAGE=...` line that the job prints into
   `.gitlab-ci.yml`, and commit it.

Run the job by hand to pick up a new base image without a Dockerfile change.
The build context is empty, so a `Cargo.lock` change never needs a rebuild. A
change to `rust-toolchain.toml` needs the same version in the Dockerfile.

## License

AGPL-3.0-or-later. See [LICENSE](LICENSE).
