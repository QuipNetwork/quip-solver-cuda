# Weighted multi-spin kernel on small, dense models

The weighted multi-spin kernel, or `MSA`, now gives each replica its own Metropolis draw.
On the `RTX A4000` the kernel runs dense models from degree 15 to degree 60 faster than simulated annealing, or `SA`.
On the Advantage2 topology the kernel is faster than the previous weighted kernel.
This page records the measurements for `QUI-2554`.

## Setup

- Device 0 is an `NVIDIA RTX A4000` with compute capability 8.6.
- The driver is 615.71.10. The `quip-solver-cuda-ci` image supplies `CUDA 12.9.1`.
- The base is commit `d04f51c` on `main`. The measured branch is `feature/qui-2554`.
- The runs are from November 28, 2026.

Each dense model is the complete graph `K_n` of `tests/msa_weighted_dense_gpu.rs`.
Its couplings and fields are quarter units from −2 to 1.75.
Each run uses 2,000 sweeps and four sweeps for each beta rung.
A time is the kernel time of `bench_one`, and each value is the lowest of three or five runs.

The Advantage2 row uses the cell of the [October page](2026-10-msa-weighted-lanes.md).
That cell is the weighted I32 lane with weights to 5, at 64 reads and 1,024 sweeps.
The value is the median over 40 records of the mean time for each sweep.

## Results

### The workload of the ticket

`K_20` has degree 19. The run uses 64 reads.

| Measure | Base | Branch |
| --- | ---: | ---: |
| `MSA` kernel time | 515.0 ms | 34.2 ms |
| `SA` kernel time | 37.4 ms | 38.3 ms |
| Distinct states of 64 reads at a fixed temperature | 3 | 64 |
| Distinct states of 128 reads at a fixed temperature | not measured | 128 |

The fixed temperature is a beta of 0.05 for 512 sweeps. Both weighted lanes give the same counts.

### Advantage2

| Kernel | Time for each sweep | Mean best energy |
| --- | ---: | ---: |
| October page | 355.4 µs | not recorded here |
| Base, measured again | 350.5 µs and 352.6 µs | −48,980.625 |
| Branch, I32 lane | 121.1 µs | −48,971.125 |
| Branch, F32 lane | 138.5 µs | −48,986.125 |

The F32 row is from before the change to flips that leave the energy unchanged.

The I32 lane is slower on each dense model of the next table, and faster on this sparse cell. [Lane selection](#lane-selection) gives the cause.

### Kernel time by degree

`K_n` has degree `n − 1`. The run uses 64 reads. Times are in milliseconds.

| Degree | `MSA` I32 | `MSA` F32 | `SA` |
| ---: | ---: | ---: | ---: |
| 5 | 6.3 | 5.8 | 5.0 |
| 10 | 14.7 | 14.2 | 14.6 |
| 15 | 24.4 | 23.7 | 27.3 |
| 17 | 28.3 | 27.6 | 37.8 |
| 20 | 34.7 | 34.0 | 56.5 |
| 30 | 70.4 | 69.4 | 115.7 |
| 40 | 106.7 | 105.4 | 186.4 |
| 50 | 164.5 | 162.9 | 263.2 |
| 60 | 217.3 | 215.2 | 368.1 |

`MSA` is faster than `SA` from degree 15. Below degree 15 `MSA` is slower at 64 reads.
The degree limit of the weighted kernel is 60.

### Lane selection

The size of a color class sets the faster lane, and the degree does not.
The kernel runs one thread for each lane while a class times the count of replica words is at most 4. In a larger class, one thread tests 8 to 64 lanes.
The I32 lane takes four lanes from one draw word, and the F32 lane takes two.

The model is `c` separate copies of `K_n`, which gives color classes of `c` spins at degree `n − 1`.
The run uses 64 reads and 1,000 sweeps. Each time is the lowest of five runs, in milliseconds.

| Class size | Degree 5 I32 | Degree 5 F32 | Degree 19 I32 | Degree 19 F32 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 3.8 | 3.5 | 16.7 | 16.3 |
| 2 | 3.9 | 3.6 | 17.6 | 17.2 |
| 4 | 4.2 | 3.9 | 20.0 | 19.5 |
| 8 | 10.5 | 10.8 | 35.1 | 36.7 |
| 16 | 10.6 | 10.9 | 35.6 | 37.1 |
| 32 | 15.1 | 15.8 | 51.2 | 53.5 |
| 64 | 15.8 | 17.3 | 62.8 | 67.8 |
| 128 | 18.3 | 21.3 | 80.8 | 90.5 |

More reads move the boundary by the count of words. At 128 reads the F32 lane is faster to a class size of 2. At 1,024 reads the I32 lane is faster at each class size.
The solver selects F32 where the largest class times the count of words is at most 4, and I32 for each other model.
A caller of `bench run` can force a lane with `--msa-path`.

### Best energy past degree 20

The base refuses these models. At a raised limit, the base kernel returned one state, with an energy higher than the best energy of `SA`.

| Model | Degree | `MSA` best energy | `SA` best energy |
| --- | ---: | ---: | ---: |
| `K_40` | 39 | −404,000 | −404,000 |
| `K_61` | 60 | −920,500 | −920,500 |

### More than 128 reads

A job can now run 16 replica words where the state of its model fits.

| `K_20` reads | Kernel time |
| ---: | ---: |
| 64 | 34.2 ms |
| 1,024 | 72.7 ms |

These two times come from one test, which runs each size once after a warm-up.

## What changed in the kernel

- Each lane of each replica word has its own draw. Each thread steps its own xoshiro128++ generator, seeded from the job seed. One draw word is two outputs of the generator. It gives the draws of four lanes on the I32 lane and of two lanes on the F32 lane.
  A seed repeats its reads on one build. The reads change with the block size and with the layout of a color class.
- On the I32 lane, the Metropolis test reads a threshold table for the current rung where the rung has one. No branch depends on the lane. The F32 lane computes the exponential for each lane.
- A flip that leaves the energy unchanged passes 15 times in 16. Before, each such flip passed, and a ring with no fields did not reach its ground state.
- A thread sums the bond weights of its lanes in packed registers.
  The largest local field of the model sets the lane width: 8, 16, or 32 bits.
- A small color class runs one thread for each lane. In a larger class, a thread owns 1, 2, 4, or 8 bytes of a word.

## Limits

- One block of 256 threads runs one model on one streaming multiprocessor.
  The multiprocessor holds 1,536 resident threads.
- On `K_20` at 64 reads, 64 of the 256 threads work in each color step.
  At 1,024 reads, 128 threads work, and each thread holds 8 lanes.
- The kernel uses 168 registers for each thread, so a multiprocessor holds one block.
- A job gets at most 1,024 reads. The solver refuses a job whose model does not hold the words that it asks for.
- The unit kernel still shares one draw between the replicas of a spin, and this work does not measure or change that.
- A weighted kernel takes about one second longer to compile on a cold start. The caches hide this on later starts.
- This page does not measure a launch whose jobs run different beta ladders.
