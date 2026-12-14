// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2025 QUIP Protocol Contributors
//
// Torus (Collective Switched Motion; Zick, Shukla, Marakov, arXiv:2605.30355)
// on one CUDA GPU.
//
// Variables are continuous angles x_i in [0, 360) degrees, one row of `n`
// angles per trial (read). Energy follows the protocol convention:
//   E = sum_i h_i s_i + sum_(i,j) J_ij s_i s_j  (minimize).
//
// Each sweep walks the proper edge-colour classes in order. Edges in one class
// share no endpoint, so every edge in the class updates in parallel without
// races:
//   d = wrap180(x_i - x_j);
//   step = a * J_ij * (d >= 0 ? +1 : -1);
//   x_i = wrap360(x_i + step);
//   x_j = wrap360(x_j - step);
//
// When local fields are present, every node couples to a per-trial moving
// ghost angle r:
//   hs = h_i * (wrap180(x_i - r) >= 0 ? +1 : -1);
//   x_i = wrap360(x_i + a * hs);
//   r   = wrap360(r - a * sign(sum_i hs));
//
// The step `a` ramps linearly from `a0` to 0 over `sweeps_total`. Every
// `dwt_period` sweeps, a dual-window twist rotates angles within 45 degrees of
// `theta` or `theta + 180` (random per trial and twist) by `dwt_ratio * a`.
// Coefficients arrive normalized by max(|h|, |J|).
//
// Two annealing entry points share identical arithmetic:
// - `torus_anneal_smem`: one trial per block with x[0..n] resident in dynamic
//   shared memory for zero DRAM traffic during sweeps (up to opt-in smem / 4
//   nodes, e.g. ~24,576 nodes on sm_86).
// - `torus_anneal_global`: global-memory fallback for larger graphs, packing
//   `blockDim.x / width` trials per block.
//
// `torus_bisect_global` scores `bisectors` circle bisectors per trial so the
// host reads out the lowest-energy spin vector.

__device__ __forceinline__ unsigned int torus_mix_lowbias32(unsigned int x) {
    x ^= x >> 16;
    x *= 0x7feb352dU;
    x ^= x >> 15;
    x *= 0x846ca68bU;
    x ^= x >> 16;
    return x;
}

__device__ __forceinline__ float torus_u01(
    unsigned int a, unsigned int b, unsigned int c, unsigned int d
) {
    return (float)(torus_mix_lowbias32(
        a ^ torus_mix_lowbias32(b ^ torus_mix_lowbias32(c ^ torus_mix_lowbias32(d)))) >> 8)
        * (1.0f / 16777216.0f);
}

__device__ __forceinline__ float torus_wrap180(float d) {
    return d - 360.0f * floorf((d + 180.0f) * (1.0f / 360.0f));
}

__device__ __forceinline__ float torus_wrap360(float x) {
    return x - 360.0f * floorf(x * (1.0f / 360.0f));
}

__device__ __forceinline__ float torus_warp_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float torus_fsign(float v) {
    return (v > 0.0f) ? 1.0f : ((v < 0.0f) ? -1.0f : 0.0f);
}

// Global-memory fallback for graphs whose angle row exceeds block opt-in
// shared memory. `width` threads (a multiple of 32 dividing `blockDim.x`)
// advance one trial; `blockDim.x / width` (at most 32) trials share a block.
extern "C" __global__ void torus_anneal_global(
    float* __restrict__ X,
    const unsigned int* __restrict__ eu,
    const unsigned int* __restrict__ ev,
    const float* __restrict__ ej,
    const unsigned int* __restrict__ cstart,
    const float* __restrict__ h,
    float* __restrict__ ghost,
    unsigned int n,
    unsigned int colours,
    unsigned int sweeps_total,
    unsigned int sweep_begin,
    unsigned int sweep_end,
    unsigned int dwt_period,
    float a0,
    float dwt_ratio,
    unsigned int seed_lo,
    unsigned int seed_hi,
    unsigned int has_fields,
    unsigned int width
) {
    const unsigned int tid = threadIdx.x;
    const unsigned int tsz = blockDim.x;
    const unsigned int lane = tid & 31u;
    const unsigned int sg = tid >> 5;
    const unsigned int tpt = tsz / width;
    const unsigned int lt = tid / width;
    const unsigned int ltid = tid % width;
    const unsigned int trial = blockIdx.x * tpt + lt;

    float* x = X + (unsigned long long)trial * (unsigned long long)n;
    __shared__ float partial[32];
    __shared__ float refs[32];

    if (sweep_begin == 0u) {
        for (unsigned int i = ltid; i < n; i += width) {
            x[i] = 360.0f * torus_u01(seed_lo, seed_hi, trial, i);
        }
        if (ltid == 0u) {
            ghost[trial] = 0.0f;
        }
        __syncthreads();
    }
    if (ltid == 0u) {
        refs[lt] = ghost[trial];
    }
    __syncthreads();

    for (unsigned int s = sweep_begin; s < sweep_end; ++s) {
        const float a = a0 * (1.0f - (float)s / (float)sweeps_total);
        for (unsigned int c = 0u; c < colours; ++c) {
            const unsigned int k0 = __ldg(&cstart[c]);
            const unsigned int k1 = __ldg(&cstart[c + 1u]);
            for (unsigned int k = k0 + ltid; k < k1; k += width) {
                const unsigned int i = __ldg(&eu[k]);
                const unsigned int j = __ldg(&ev[k]);
                const float xi = x[i];
                const float xj = x[j];
                const float d = torus_wrap180(xi - xj);
                const float st = a * __ldg(&ej[k]) * (d >= 0.0f ? 1.0f : -1.0f);
                x[i] = torus_wrap360(xi + st);
                x[j] = torus_wrap360(xj - st);
            }
            __syncthreads();
        }
        if (has_fields != 0u) {
            const float r = refs[lt];
            float torque = 0.0f;
            for (unsigned int i = ltid; i < n; i += width) {
                const float xi = x[i];
                const float hs = __ldg(&h[i]) * (torus_wrap180(xi - r) >= 0.0f ? 1.0f : -1.0f);
                x[i] = torus_wrap360(xi + a * hs);
                torque += hs;
            }
            torque = torus_warp_sum(torque);
            if (lane == 0u) {
                partial[sg] = torque;
            }
            __syncthreads();
            if (ltid == 0u) {
                float t = 0.0f;
                const unsigned int sg0 = lt * (width >> 5);
                const unsigned int sg1 = (lt + 1u) * (width >> 5);
                for (unsigned int k = sg0; k < sg1; ++k) {
                    t += partial[k];
                }
                refs[lt] = torus_wrap360(r - a * torus_fsign(t));
            }
            __syncthreads();
        }
        if (dwt_period != 0u && (s + 1u) % dwt_period == 0u) {
            const float theta = 360.0f * torus_u01(
                seed_lo ^ 0x9e3779b9U, seed_hi, trial, (s + 1u) / dwt_period);
            const float rot = dwt_ratio * a;
            for (unsigned int i = ltid; i < n; i += width) {
                const float xi = x[i];
                float dd = xi - theta + 45.0f;
                dd -= 180.0f * floorf(dd * (1.0f / 180.0f));
                if (dd < 90.0f) {
                    x[i] = torus_wrap360(xi + rot);
                }
            }
            __syncthreads();
        }
    }
    if (ltid == 0u) {
        ghost[trial] = refs[lt];
    }
}

// Shared-memory-resident kernel: one trial per block, x[0..n] stays in dynamic
// shared memory across all sweeps in [sweep_begin, sweep_end).
extern "C" __global__ void torus_anneal_smem(
    float* __restrict__ X,
    const unsigned int* __restrict__ eu,
    const unsigned int* __restrict__ ev,
    const float* __restrict__ ej,
    const unsigned int* __restrict__ cstart,
    const float* __restrict__ h,
    float* __restrict__ ghost,
    unsigned int n,
    unsigned int colours,
    unsigned int sweeps_total,
    unsigned int sweep_begin,
    unsigned int sweep_end,
    unsigned int dwt_period,
    float a0,
    float dwt_ratio,
    unsigned int seed_lo,
    unsigned int seed_hi,
    unsigned int has_fields
) {
    extern __shared__ float sx[];
    __shared__ float partial[32];
    __shared__ float ref_angle;

    const unsigned int tid = threadIdx.x;
    const unsigned int width = blockDim.x;
    const unsigned int lane = tid & 31u;
    const unsigned int sg = tid >> 5;
    const unsigned int trial = blockIdx.x;

    float* x_global = X + (unsigned long long)trial * (unsigned long long)n;

    if (sweep_begin == 0u) {
        for (unsigned int i = tid; i < n; i += width) {
            sx[i] = 360.0f * torus_u01(seed_lo, seed_hi, trial, i);
        }
        if (tid == 0u) {
            ref_angle = 0.0f;
        }
    } else {
        for (unsigned int i = tid; i < n; i += width) {
            sx[i] = x_global[i];
        }
        if (tid == 0u) {
            ref_angle = ghost[trial];
        }
    }
    __syncthreads();

    for (unsigned int s = sweep_begin; s < sweep_end; ++s) {
        const float a = a0 * (1.0f - (float)s / (float)sweeps_total);
        for (unsigned int c = 0u; c < colours; ++c) {
            const unsigned int k0 = __ldg(&cstart[c]);
            const unsigned int k1 = __ldg(&cstart[c + 1u]);
            for (unsigned int k = k0 + tid; k < k1; k += width) {
                const unsigned int i = __ldg(&eu[k]);
                const unsigned int j = __ldg(&ev[k]);
                const float xi = sx[i];
                const float xj = sx[j];
                const float d = torus_wrap180(xi - xj);
                const float st = a * __ldg(&ej[k]) * (d >= 0.0f ? 1.0f : -1.0f);
                sx[i] = torus_wrap360(xi + st);
                sx[j] = torus_wrap360(xj - st);
            }
            __syncthreads();
        }
        if (has_fields != 0u) {
            const float r = ref_angle;
            float torque = 0.0f;
            for (unsigned int i = tid; i < n; i += width) {
                const float xi = sx[i];
                const float hs = __ldg(&h[i]) * (torus_wrap180(xi - r) >= 0.0f ? 1.0f : -1.0f);
                sx[i] = torus_wrap360(xi + a * hs);
                torque += hs;
            }
            torque = torus_warp_sum(torque);
            if (lane == 0u) {
                partial[sg] = torque;
            }
            __syncthreads();
            if (tid == 0u) {
                float t = 0.0f;
                const unsigned int num_warps = width >> 5;
                for (unsigned int k = 0u; k < num_warps; ++k) {
                    t += partial[k];
                }
                ref_angle = torus_wrap360(r - a * torus_fsign(t));
            }
            __syncthreads();
        }
        if (dwt_period != 0u && (s + 1u) % dwt_period == 0u) {
            const float theta = 360.0f * torus_u01(
                seed_lo ^ 0x9e3779b9U, seed_hi, trial, (s + 1u) / dwt_period);
            const float rot = dwt_ratio * a;
            for (unsigned int i = tid; i < n; i += width) {
                const float xi = sx[i];
                float dd = xi - theta + 45.0f;
                dd -= 180.0f * floorf(dd * (1.0f / 180.0f));
                if (dd < 90.0f) {
                    sx[i] = torus_wrap360(xi + rot);
                }
            }
            __syncthreads();
        }
    }

    for (unsigned int i = tid; i < n; i += width) {
        x_global[i] = sx[i];
    }
    if (tid == 0u) {
        ghost[trial] = ref_angle;
    }
}

// One thread per (trial, bisector): scores the better of the two spin
// orientations produced by bisector `k` (`k * 180 / bisectors`) on trial `t`.
extern "C" __global__ void torus_bisect_global(
    const float* __restrict__ X,
    const unsigned int* __restrict__ eu,
    const unsigned int* __restrict__ ev,
    const float* __restrict__ ej,
    const unsigned int* __restrict__ cstart,
    const float* __restrict__ h,
    float* __restrict__ E,
    const float* __restrict__ ghost,
    unsigned int n,
    unsigned int colours,
    unsigned int has_fields,
    unsigned int bisectors,
    unsigned int trials
) {
    const unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= trials * bisectors) {
        return;
    }
    const unsigned int t = gid / bisectors;
    const unsigned int k = gid % bisectors;
    const float phi = (float)k * (180.0f / (float)bisectors);
    const bool ref = torus_wrap360(ghost[t] - phi) < 180.0f;
    const float* x = X + (unsigned long long)t * (unsigned long long)n;
    float e = 0.0f;
    const unsigned int m = __ldg(&cstart[colours]);
    for (unsigned int q = 0u; q < m; ++q) {
        const bool si = (torus_wrap360(x[__ldg(&eu[q])] - phi) < 180.0f) == ref;
        const bool sj = (torus_wrap360(x[__ldg(&ev[q])] - phi) < 180.0f) == ref;
        e += (si == sj) ? __ldg(&ej[q]) : -__ldg(&ej[q]);
    }
    float f = 0.0f;
    if (has_fields != 0u) {
        for (unsigned int i = 0u; i < n; ++i) {
            const bool si = (torus_wrap360(x[i] - phi) < 180.0f) == ref;
            f += si ? __ldg(&h[i]) : -__ldg(&h[i]);
        }
    }
    E[gid] = e - fabsf(f);
}
