# Weighted multi-spin kernel on dense and sparse models

The weighted multi-spin kernel, or `MSA`, now gives each replica its own Metropolis draw.
On the `RTX A4000` the kernel is about 10 times faster than the weighted kernel of release 0.3.7 on dense models, and 2.3 times faster on the Advantage2 topology.
Simulated annealing, or `SA`, is 15% to 30% faster than `MSA` on complete graphs from degree 10. `MSA` is 53 to 88 times faster than `SA` on the Advantage2 topology.
This page records the measurements for `QUI-2554`.

## Setup

- Device 0 is an `NVIDIA RTX A4000` with compute capability 8.6.
- The `quip-solver-cuda-ci` image supplies `CUDA 12.9.1`.
- The base is release 0.3.7, commit `02a9597` on `main`. The measured branch is `feature/qui-2554`.
- The runs are from December 2, 2026.

Each dense model is the complete graph `K_n` of `tests/msa_weighted_dense_gpu.rs`.
Its couplings and fields are quarter units from −2 to 1.75.
Each run uses 2,000 sweeps and four sweeps for each beta rung.
A time is the kernel time of `bench_one`, and each value is the lowest of three or five runs.

The Advantage2 rows use the eight models of the corpus of the [October page](2026-10-msa-weighted-lanes.md), at 64 reads and 1,024 sweeps.
`bench run --precision int8` draws fields and couplings to 127. `--precision binary` keeps the unit models.
Each time is the median over five repeats of the mean time for each sweep. Each energy is the mean best energy over 40 records.

## Results

### The workload of the ticket

`K_20` has degree 19. The run uses 64 reads.

| Measure | Release 0.3.7 | Branch |
| --- | ---: | ---: |
| `MSA` kernel time | 326.1 ms | 32.9 ms |
| `SA` kernel time | 25.2 ms | 25.3 ms |
| Distinct states of 64 reads at a fixed temperature | 3 | 64 |
| Distinct states of 128 reads at a fixed temperature | not measured | 128 |

The fixed temperature is a beta of 0.05 for 512 sweeps. On the branch, both weighted lanes give the same counts.

### Kernel time by degree

`K_n` has degree `n − 1`. The run uses 64 reads. Times are in milliseconds.

| Degree | `MSA` I32, release 0.3.7 | `MSA` I32, branch | `MSA` F32, branch | `SA` |
| ---: | ---: | ---: | ---: | ---: |
| 5 | 84.8 | 5.9 | 5.7 | 6.1 |
| 10 | 169.1 | 17.1 | 16.9 | 13.3 |
| 15 | 253.5 | 27.1 | 23.1 | 20.9 |
| 17 | 287.3 | 27.1 | 27.0 | 23.8 |
| 20 | 338.2 | 33.3 | 33.1 | 29.5 |
| 30 | 1,267.4 | 67.8 | 67.8 | 53.4 |
| 40 | 1,714.0 | 103.3 | 102.9 | 84.5 |
| 50 | 3,034.1 | 160.6 | 160.2 | 125.7 |
| 60 | 3,687.4 | 212.8 | 211.6 | 169.0 |

`SA` is faster than `MSA` on these complete graphs from degree 10.
The sparse limit of the `MSA` kernels is degree 62. A denser model uses the dense `MSA` kernel, which this work does not change.

### Advantage2

The topology has 4,577 spins. Times are for each sweep.

| Weights | Kernel | Time | Mean best energy |
| --- | --- | ---: | ---: |
| To 127 | `MSA` I32 lane, release 0.3.7 | 347.3 µs | −1,095,062 |
| To 127 | `MSA` I32 lane, branch | 150.7 µs | −1,094,762 |
| To 127 | `MSA` F32 lane, release 0.3.7 | 393.1 µs | −1,094,303 |
| To 127 | `MSA` F32 lane, branch | 214.1 µs | −1,094,919 |
| To 127 | `SA`, branch | 7,893.7 µs | −1,094,767 |
| Unit | `MSA` unit kernel, branch | 118.7 µs | −14,744.6 |
| Unit | `MSA` I32 lane, branch | 120.6 µs | −14,742.4 |
| Unit | `MSA` F32 lane, branch | 200.0 µs | −14,736.9 |
| Unit | `SA`, branch | 10,468.5 µs | −14,747.9 |

On unit models, the weighted I32 lane takes 1.6% more time than the unit kernel. Its mean best energy is 2.2 higher, of 14,745.

### Lane selection

The size of a color class sets the faster lane, and the degree does not.
The kernel runs one thread for each lane while a class times the count of replica words is at most 4. In a larger class, one thread tests 8 to 64 lanes.
The I32 lane takes four lanes from one draw word, and the F32 lane takes two.

The model is `c` separate copies of `K_n`, which gives color classes of `c` spins at degree `n − 1`.
The run uses 64 reads and 1,000 sweeps. Each time is the lowest of five runs, in milliseconds.

| Class size | Degree 5 I32 | Degree 5 F32 | Degree 19 I32 | Degree 19 F32 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 3.0 | 2.9 | 16.5 | 16.4 |
| 2 | 3.1 | 3.0 | 17.3 | 17.3 |
| 4 | 3.4 | 3.2 | 19.7 | 19.8 |
| 8 | 10.3 | 13.6 | 34.6 | 45.4 |
| 16 | 10.5 | 13.9 | 35.1 | 46.4 |
| 32 | 15.1 | 18.9 | 51.6 | 64.0 |
| 64 | 16.2 | 22.5 | 63.7 | 83.7 |
| 128 | 18.9 | 30.3 | 82.5 | 121.2 |

More reads move the boundary by the count of words. At 1,024 reads the I32 lane is faster at each class size.
The solver selects F32 where the largest class times the count of words is at most 4, and I32 for each other model.
A caller of `bench run` can force a lane with `--msa-path`.

### Best energy at degree 39 and degree 60

| Model | Degree | `MSA` best energy | `SA` best energy |
| --- | ---: | ---: | ---: |
| `K_40` | 39 | −404,000 | −404,000 |
| `K_61` | 60 | −920,500 | −920,500 |

Release 0.3.7 gives the same four energies.

### More than 128 reads

A job can now run 16 replica words. Release 0.3.7 stops at 128 reads.

| `K_20` reads | Kernel time |
| ---: | ---: |
| 64 | 32.8 ms |
| 1,024 | 69.6 ms |

These two times come from one test, which runs each size once after a warm-up.

## What changed in the kernel

- Each lane of each replica word has its own draw. Each thread steps its own xoshiro128++ generator, seeded from the job seed. One draw word is two outputs of the generator. It gives the draws of four lanes on the I32 lane and of two lanes on the F32 lane.
  A seed repeats its reads on one build. The reads change with the block size and with the layout of a color class.
- On the I32 lane, the Metropolis test reads a threshold table for the current rung where the rung has one. No branch depends on the lane. The F32 lane computes the exponential for each lane.
- A flip that leaves the energy unchanged passes 15 times in 16.
- A thread sums the bond weights of its lanes in packed registers.
  The largest local field of the model sets the lane width: 8, 16, or 32 bits.
- A small color class runs one thread for each lane. In a larger class, a thread owns 1, 2, 4, or 8 bytes of a word.

## Limits

- One block of 256 threads runs one model on one streaming multiprocessor.
- A job gets at most 1,024 reads on sparse storage. Dense storage stays at the default read count of the device.
- The change covers models with whole-step coefficients on sparse storage. The unit kernel, the kernel for real coefficients, and the dense kernel keep the code of release 0.3.7.
- The unit kernel still shares one draw between the replicas of a spin, and this work does not measure or change that.
- The Advantage2 rows use weights to 127. The October page used weights to 5, so the two pages do not compare.
- This page does not measure a launch whose jobs run different beta ladders.
