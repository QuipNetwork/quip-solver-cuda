# Multi-spin spillover expansion and routing parity

The multi-spin kernel, or `MSA`, now removes the degree-62 sparse cap and scales dense storage to 1,024 reads.
Real-coefficient sparse sampling also shares the weighted lane and byte dispatcher, and storage routing now uses graph density and memory footprint rather than a fixed degree cutoff.
On an idle `RTX A4000`, sparse low-density graphs at degree 64 run 25 to 142 times faster than the old forced-dense fallback, dense `K_256` runs 1.13 to 1.35 times faster at 128 reads while scaling to 21.14 giga-spin updates per second at 1,024 reads, and the unit degree-62 mining kernel keeps zero stack frame and zero register regression.

## Setup

- Device 1 is an `NVIDIA RTX A4000` with compute capability 8.6, 48 SMs, 16 GiB GDDR6, and a 100 W power limit.
- The `quip-solver-cuda-ci` container supplies `CUDA 12.9.1` and `nvcc`/`ptxas` 12.9.
- The base commit is release `v0.3.8-rc3` (`70d9421` on `main`). The legacy worktree `.worktrees/msa-deg48` sits on `d04f51c` (`v0.3.5-rc3`, 165 commits behind `main`) with a two-line `MSA_MAX_DEG = 48` edit.
- All baseline, Task 2 weighted sparse, Task 3 dense, small-clique, and `N = 4,000` Family 2 crossover sweeps ran with zero other compute processes on Device 1 (`nvidia-smi` verified before and after).
- The `bio-sa-quantum` shape comparison ran while external `quip-cuda-sa` jobs shared Device 1. Both `.worktrees/msa-deg48` and the new branch ran back-to-back under the same shared load.
- Full-load timings use 48 concurrent models (one block per SM) and report median two-point folded device time per sweep across three repeats after one warm-up run.

## Kernel resource usage (`sm_86`)

`ptxas -v` on `sm_86` reports zero stack frame, zero spill stores, zero spill loads, and 16 bytes of static shared memory across every shipped entry point except the dedicated wide-degree sparse entry point (`cuda_msa_wide_self_feeding`), which isolates the 25-plane counter so `cuda_msa_self_feeding` stays untouched:

| Build | Entry point | Registers | Stack frame | Spills | Static shared |
| --- | --- | ---: | ---: | ---: | ---: |
| Unit | `cuda_msa_self_feeding` | 134 | 0 B | 0 B | 16 B |
| Unit | `cuda_msa_wide_self_feeding` | 220 | 408 B | 0 B | 16 B |
| Unit | `cuda_msa_dense_self_feeding` | 72 | 0 B | 0 B | 16 B |
| Weighted `int8` | `cuda_msa_self_feeding` | 118 | 0 B | 0 B | 16 B |
| Weighted `int8` | `cuda_msa_dense_self_feeding` | 48 | 0 B | 0 B | 16 B |
| Weighted `i32` | `cuda_msa_self_feeding` | 118 | 0 B | 0 B | 16 B |
| Weighted `i32` | `cuda_msa_dense_self_feeding` | 47 | 0 B | 0 B | 16 B |
| Weighted `f32` | `cuda_msa_self_feeding` | 118 | 0 B | 0 B | 16 B |
| Weighted `f32` | `cuda_msa_dense_self_feeding` | 40 | 0 B | 0 B | 16 B |
| Real `f32` | `cuda_msa_self_feeding` | 85 | 0 B | 0 B | 16 B |
| Real `f32` | `cuda_msa_dense_self_feeding` | 40 | 0 B | 0 B | 16 B |

## Weighted sparse speedup (idle Device 1, 48 SMs, 128 reads)

Removing the redundant neighbor reload loop past degree 20 and unifying `QUIP_MSA_COEF_F32` onto the lane and byte dispatcher (`MSA_F32_GROUP = 32`, `MSA_WEIGHTED_TILE = 4`) improved every weighted sparse benchmark while keeping Binary unchanged:

| Model | Precision | `v0.3.8-rc3` (µs/sweep) | Branch (µs/sweep) | Speedup |
| --- | --- | ---: | ---: | ---: |
| `N = 4,577`, degree 20 | `Binary` | 252.10 | 252.10 | 1.00x |
| `N = 4,577`, degree 20 | `Int8` | 432.07 | 400.06 | 1.08x |
| `N = 4,577`, degree 20 | `Int32` | 776.39 | 746.53 | 1.04x |
| `N = 4,577`, degree 20 | `Float32` | 1,076.54 | 1,015.60 | 1.06x |
| `N = 5,000`, degree 60 | `Int8` | 1,745.81 | 1,385.56 | 1.26x |
| `N = 5,000`, degree 60 | `Int32` | 2,018.43 | 1,725.15 | 1.17x |
| `N = 5,000`, degree 60 | `Float32` | 4,620.65 | 3,000.42 | 1.54x |

## Cooperative 1,024-read dense throughput (idle Device 1, 48 SMs)

Replacing the 128-read cap with cooperative column striping (`replicas < 256`), compile-time templated single-row-read tiling (`replicas` in 256, 512, 1,024), 4-byte shared coefficient tiles, hoisted cancel checks, and a per-rung threshold table on integer weighted lanes speeds up dense `K_256` across all four precisions at 128 reads and scales throughput at 1,024 reads:

| Model | Precision | `v0.3.8-rc3` 128 reads (µs/sweep) | Branch 128 reads (µs/sweep) | Speedup (128 reads) | Branch 1,024 reads (µs/sweep) | Branch 1,024 reads (G/s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `K_256` | `Binary` | 215.24 | 165.08 | 1.30x | 595.27 | 21.14 |
| `K_256` | `Int8` | 679.24 | 502.18 | 1.35x | 2,806.73 | 4.48 |
| `K_256` | `Int32` | 624.13 | 551.58 | 1.13x | 2,865.24 | 4.39 |
| `K_256` | `Float32` | 623.43 | 530.06 | 1.18x | 2,219.52 | 5.67 |
| `K_1000` | `Binary` | not measured | 3,437.00 | not applicable | 20,367.87 | 2.41 |
| `K_1000` | `Int8` | not measured | 6,591.19 | not applicable | 57,469.28 | 0.86 |
| `K_1000` | `Int32` | not measured | 7,175.15 | not applicable | 59,123.03 | 0.83 |
| `K_1000` | `Float32` | not measured | 6,328.19 | not applicable | 57,983.41 | 0.85 |

## Calibrated Sparse-to-Dense crossover (idle Device 1, 48 SMs, 128 reads)

### Small complete graphs (`K_16` to `K_256`)

Values show `sparse_us / dense_us` per sweep. Values greater than 1.00 mean dense storage is faster.

| Nodes | `Binary` | `Int8` | `Int32` | `Float32` |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 5.53x | 0.94x | 0.81x | 0.87x |
| 20 | 6.24x | 1.04x | 0.82x | 0.94x |
| 32 | 9.05x | 1.40x | 1.18x | 1.38x |
| 48 | 10.49x | 1.99x | 1.63x | 1.83x |
| 64 | 12.23x | 2.43x | 2.00x | 2.26x |
| 128 | 19.04x | 4.60x | 4.43x | 5.69x |
| 256 | 29.96x | 5.77x | 7.45x | 7.25x |

At `N = 32` (`MSA_DENSE_MIN_NODES`), dense storage beats sparse storage across all four precisions at both 64 and 128 reads.

### Family 2 degree sweep (`N = 4,000`, 128 reads)

Times are in milliseconds per sweep (`sparse / dense`). Ratios below 1.00 mean sparse storage is faster.

| Degree | Density | `Binary` | `Int8` | `Int32` | `Float32` |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 20 | 0.50% | 0.39 / 46.66 (0.008x) | 0.21 / 110.11 (0.002x) | 0.70 / 130.83 (0.005x) | 1.01 / 90.99 (0.011x) |
| 60 | 1.50% | 1.03 / 47.27 (0.022x) | 1.08 / 112.03 (0.010x) | 1.76 / 132.32 (0.013x) | 3.30 / 91.56 (0.036x) |
| 64 | 1.60% | 1.89 / 47.36 (0.040x) | 0.79 / 112.02 (0.007x) | 1.77 / 132.44 (0.013x) | 3.45 / 91.86 (0.038x) |
| 128 | 3.20% | 2.64 / 48.10 (0.055x) | 2.44 / 111.86 (0.022x) | 4.23 / 133.06 (0.032x) | 5.02 / 91.68 (0.055x) |
| 256 | 6.40% | 4.78 / 48.08 (0.099x) | 6.88 / 112.22 (0.061x) | 9.63 / 131.84 (0.073x) | 11.47 / 92.11 (0.124x) |
| 512 | 12.80% | 20.95 / 47.54 (0.441x) | 30.22 / 113.25 (0.267x) | 47.64 / 132.89 (0.358x) | 41.59 / 91.10 (0.457x) |
| 1,024 | 25.61% | 80.11 / 46.53 (1.722x) | 96.49 / 113.89 (0.847x) | 139.84 / 131.97 (1.060x) | 120.74 / 91.53 (1.319x) |
| 2,048 | 51.21% | 317.37 / 46.86 (6.773x) | 369.66 / 114.99 (3.215x) | 510.80 / 133.00 (3.841x) | 438.94 / 92.57 (4.742x) |

Log-linear interpolation gives the calibrated `msa_dense_speed_crossover` density thresholds in `src/capacity.rs`: 0.19 (`Binary`), 0.22 (`Float32`), 0.25 (`Int32`), and 0.28 (`Int8`).
At degree 64 (`N = 4,000`), staying on sparse storage eliminates the old forced-dense cliff and runs 25x faster on `Binary`, 142x faster on `Int8`, 75x faster on `Int32`, and 27x faster on `Float32`.

## Comparison against `.worktrees/msa-deg48` (`bio-sa-quantum` shapes)

Synthetic circulant graphs matching the `bio-sa-quantum` panel shapes ran back-to-back on shared Device 1 (`1,024` sweeps, four sweeps per beta, weighted `Int8`):

| Shape | `.worktrees/msa-deg48` (1 nonce, 128 reads) | Branch (1 nonce, 128 reads) | Branch (48 nonces, 128 reads) | Branch (48 nonces, 1,024 reads) |
| --- | --- | --- | --- | --- |
| `N = 77`, degree 28 | 857.75 µs/sweep (0.01 G/s) | 169.03 µs/sweep (5.07x faster) | 262.55 µs/sweep (1.80 G/s) | 961.37 µs/sweep (3.94 G/s) |
| `N = 77`, degree 50 | refused (`max degree 50 > 48`) | 255.23 µs/sweep | 287.57 µs/sweep (1.65 G/s) | 988.51 µs/sweep (3.83 G/s) |
| `N = 205`, degree 54 | refused (`max degree 54 > 48`) | 460.07 µs/sweep | 730.33 µs/sweep (1.72 G/s) | 1,338.29 µs/sweep (7.53 G/s) |
| `N = 511`, degree 60 | refused (`max degree 60 > 48`) | 1,158.82 µs/sweep | 1,045.84 µs/sweep (3.00 G/s) | 2,370.30 µs/sweep (10.60 G/s) |
| `N = 5,000`, degree 64 | refused (`max degree 64 > 48`) | 3,389.25 µs/sweep | 3,760.05 µs/sweep (8.17 G/s) | 31,885.97 µs/sweep (7.71 G/s) |

On `N = 5,000`, degree 64 `Binary` (`48` nonces, 128 reads), `v0.3.8-rc3` ran in 82,214.47 µs/sweep (0.37 G/s) on idle Device 1 because degree 64 forced dense storage.
The new branch runs the same model in 3,519.70 µs/sweep (8.73 G/s) even under shared GPU load, a 23.4x speedup over idle `v0.3.8-rc3`.
