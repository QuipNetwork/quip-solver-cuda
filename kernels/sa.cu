// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2025 QUIP Protocol Contributors

// ==============================================================================
// CUDA SIMULATED ANNEALING - SELF-FEEDING PERSISTENT KERNEL
// ==============================================================================
// Architecture: self-feeding persistent kernel with 3-slot rotating buffers.
// Each nonce owns exactly 1 block (1 SM). Each thread processes one read
// independently using thread-local unpacked state + delta_energy workspace.
//
// No inter-block coordination needed (blocks_per_nonce = 1).
// No shared memory spin state (thread-local unpacked_state[QUIP_MAX_NODES]).
// No color loop (SA sweeps all vars sequentially per thread).

// Largest N this kernel's thread-local state supports. The host supplies it
// through NVRTC as -D QUIP_MAX_NODES=<n>; the default matches the historical
// fixed size so a plain compile is unchanged. This array is per thread, so
// raising it multiplies the local-memory footprint by the thread count.
#ifdef QUIP_SA_DENSE
#ifndef QUIP_SA_GLOBAL_STATE
#define QUIP_SA_GLOBAL_STATE
#endif
#endif

#ifndef QUIP_MAX_NODES
#define QUIP_MAX_NODES 5000
#endif

// ==============================================================================
// NonceControl layout (flat int array, CTRL_STRIDE ints per nonce)
// ==============================================================================
// Slot states
#define SLOT_EMPTY    0
#define SLOT_READY    1
#define SLOT_ACTIVE   2
#define SLOT_COMPLETE 3

// Field offsets within each nonce's control block
#define CTRL_STRIDE       8
#define CTRL_SLOT_STATE_0 0
#define CTRL_SLOT_STATE_1 1
#define CTRL_SLOT_STATE_2 2
#define CTRL_ACTIVE_SLOT  3
// [4] unused (blocks_done not needed for 1 block/nonce)
// [5] unused (work_queue not needed for 1 block/nonce)
#define CTRL_EXIT_NOW     6
// [7] unused (generation not needed for 1 block/nonce)

// Values the host writes to CTRL_EXIT_NOW. Any nonzero value ends the waits
// for a READY slot below. EXIT_ABORT is also honoured inside the sweep loop:
// the block leaves mid-model and never publishes the slot. EXIT_AFTER_MODEL
// lets the current model finish and publish first, which the isolated bench
// path (streaming::bench_one) relies on when it pre-arms the flag.
#define EXIT_AFTER_MODEL 1
#define EXIT_ABORT       2

// Debug flags (can be overridden via -D compiler flags)
#ifndef DEBUG_KERNEL
#define DEBUG_KERNEL 0
#endif
#ifndef DEBUG_VERBOSE
#define DEBUG_VERBOSE 0
#endif

// Fast math constants
#define RNG_SCALE 2.32830643653869628906e-10f  // 1.0f / 2^32

// Coefficient width. The default build is the int8 kernel every mining job
// runs, and its preprocessed source is byte-for-byte today's: each typedef
// below names the type the line used before. -DQUIP_SA_WIDE builds the
// exact fixed-point fallback (src/coefficients.rs, src/accept_table.rs):
// i32 coefficients and delta, and an integer-only Metropolis test.
#ifdef QUIP_SA_COEF_I8_DELTA_I32
#define QUIP_SA_WIDE
#endif
#if defined(QUIP_SA_COEF_F32) && defined(QUIP_SA_WIDE)
#error "SA float and integer coefficient defines are mutually exclusive"
#endif
#ifdef QUIP_SA_COEF_F32
typedef float coef_t;
typedef float delta_t;
typedef float energy_t;
#elif defined(QUIP_SA_WIDE)
#ifdef QUIP_SA_COEF_I8_DELTA_I32
typedef signed char coef_t;
#else
typedef int coef_t;
#endif
typedef int delta_t;
typedef long long energy_t;
#define NEGLOG_MASK 65535
#else
typedef signed char coef_t;
typedef signed char delta_t;
typedef int energy_t;
#endif
#if defined(QUIP_SA_WIDE) && !defined(QUIP_SA_COEF_I8_DELTA_I32)
static_assert(sizeof(coef_t) == 4, "wide build uses i32 coefficients");
#endif

extern "C" {

// "No node": the value that makes a sweep leave no node out.
#define SA_NO_SIT_OUT 0xFFFFFFFFu

// The node in [0, n) that one sweep leaves out, from one uniform draw.
//
// Flat moves are always accepted and a sweep visits the nodes in index order.
// If every sweep visited every node, each sweep would shift every domain wall
// of a zero-field chain one site the same way and no two walls would ever
// meet. A wall that reaches the node left out stays where it is for that
// sweep, and the wall behind it catches up. Same rule as quip-solver-cpu's
// sampler_core.rs (QUI-1980). A model of fewer than two nodes leaves none out.
__device__ __forceinline__ unsigned int sit_out_node(unsigned int draw, int n) {
    return n < 2 ? SA_NO_SIT_OUT : __umulhi(draw, (unsigned int)n);
}

// splitmix64 finaliser: seeds each thread's stream from the slot seed and
// the thread index.
__device__ __forceinline__ unsigned long long sa_splitmix64(unsigned long long x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

// MANDATORY: every read draws from its own stream. Reads that share draws
// make the same moves once their states match (tests/rng_streams_gpu.rs).
//
// xoshiro128++ (Blackman and Vigna, 2019): four 32-bit words of state per
// thread, period 2^128 - 1. Same generator as the MSA kernels.
struct SaRng {
    unsigned int a, b, c, d;

    // splitmix64 is a bijection that maps zero to a value that is not zero,
    // so the four words are never all zero.
    __device__ __forceinline__ void seed(unsigned long long x) {
        const unsigned long long s0 = sa_splitmix64(x);
        const unsigned long long s1 = sa_splitmix64(s0);
        a = (unsigned int)s0;
        b = (unsigned int)(s0 >> 32);
        c = (unsigned int)s1;
        d = (unsigned int)(s1 >> 32);
    }

    __device__ __forceinline__ unsigned int next() {
        const unsigned int sum = a + d;
        const unsigned int r = ((sum << 7) | (sum >> 25)) + a;
        const unsigned int t = b << 9;
        c ^= a;
        d ^= b;
        b ^= c;
        a ^= d;
        c ^= t;
        d = (d << 11) | (d >> 21);
        return r;
    }
};

// Bit-packing helpers for output
__device__ void set_spin_packed(
    int var, signed char spin, signed char* packed
) {
    int byte_idx = var >> 3;
    int bit_idx = var & 7;
    signed char bit = (spin < 0) ? 1 : 0;
    signed char mask = 1 << bit_idx;
    if (bit) {
        packed[byte_idx] |= mask;
    } else {
        packed[byte_idx] &= ~mask;
    }
}

// Compute delta energy for flipping variable (unpacked state)
__device__ delta_t get_flip_energy_unpacked(
    int var,
    const signed char* unpacked_state,
    const int* csr_row_ptr,
    const int* csr_col_ind,
    const coef_t* csr_J_vals,
    int n,
    const coef_t* h
#ifdef QUIP_SA_GLOBAL_STATE
    , int total_threads, int global_tid
#endif
) {
#ifdef QUIP_SA_DENSE
    const int start = var * n;
    const int end = start + n;
#else
    const int start = __ldg(&csr_row_ptr[var]);
    const int end = __ldg(&csr_row_ptr[var + 1]);
#endif

#ifdef QUIP_SA_COEF_F32
    float energy = 0;
#else
    int energy = 0;
#endif

    if (h != NULL) {
#ifdef QUIP_SA_COEF_F32
        energy += __ldg(&h[var]);
#else
        energy += (int)__ldg(&h[var]);
#endif
    }

    #pragma unroll 20
    for (int p = start; p < end; ++p) {
#ifdef QUIP_SA_DENSE
        const int neighbor = p - start;
#else
        const int neighbor = __ldg(&csr_col_ind[p]);
#endif
        const coef_t Jij = __ldg(&csr_J_vals[p]);
#ifdef QUIP_SA_GLOBAL_STATE
        energy += unpacked_state[(long long)neighbor * total_threads + global_tid] * Jij;
#else
        energy += unpacked_state[neighbor] * Jij;
#endif
    }

#ifdef QUIP_SA_GLOBAL_STATE
    return (delta_t)(-2 * unpacked_state[(long long)var * total_threads + global_tid] * energy);
#else
    return (delta_t)(-2 * unpacked_state[var] * energy);
#endif
}


// ==============================================================================
// KERNEL: Self-feeding persistent SA with 3-slot rotating buffers
// ==============================================================================
// Each nonce owns 1 block = 1 SM. Each thread processes one read.
// Thread 0 manages slot transitions via atomicCAS.
// No inter-block sync needed.

__global__ void cuda_sa_self_feeding(
    // Shared topology (constant across all slots)
    const int* __restrict__ csr_row_ptr,
    const int* __restrict__ csr_col_ind,

    // Per-slot flat buffers (slot_idx = nonce_id * 3 + slot_id)
    const coef_t* __restrict__ slot_J_vals,
    const coef_t* __restrict__ slot_h_vals,
    signed char* slot_samples,
    int* slot_energies,

    // Shared beta schedule
    const float* __restrict__ beta_schedule, // [slot_idx][num_betas]
    int num_betas,
    int sweeps_per_beta,

    // Control array (CTRL_STRIDE ints per nonce)
    volatile int* nonce_ctrl,

    // Config
    int num_nonces,
    int num_reads,
    int N,
    int nnz,
    int max_packed_size,
    unsigned int base_seed,

    // Workspace (per global thread, interleaved in the global instantiation)
    delta_t* delta_energy_workspace,
    int max_N
#ifdef QUIP_SA_GLOBAL_STATE
    , signed char* state_workspace
#endif
#ifdef QUIP_SA_WIDE
    , const long long* __restrict__ beta_fixed // [slot_idx][num_betas]
    , const int* __restrict__ delta_cut // [slot_idx][num_betas]
    , const long long* __restrict__ neglog_table
#endif
) {
    int tid = threadIdx.x;
    int nonce_id = blockIdx.x;
    if (nonce_id >= num_nonces) return;

    int ctrl_base = nonce_id * CTRL_STRIDE;

    // Shared memory for slot coordination
    __shared__ int s_active_slot;

    // Thread 0: claim first READY slot via atomicCAS.
    //
    // Waits for a slot instead of giving up after one pass. The host's slot
    // uploads -- and the SLOT_READY write that publishes them -- run on its
    // transfer stream while this launch runs on the compute stream, and the
    // two are deliberately unordered, so a block can start before its own
    // cold-start slot has been marked READY. Returning on that first empty
    // pass retired the nonce for the rest of the session: the host keeps
    // admitting jobs to it, but no block is left to run them, so those jobs
    // never reach SLOT_COMPLETE and the driver waits forever on a completion
    // that cannot arrive. Same failure QUI-828 fixed in the model loop's slot
    // wait below; this claim kept the old give-up-immediately behavior.
    //
    // Bounded exactly as that wait is: only an explicit host EXIT_NOW ends
    // it, and the host always raises it on teardown (signal_exit).
    int active_slot = -1;
    if (tid == 0) {
        while (true) {
            for (int s = 0; s < 3; s++) {
                int old = atomicCAS(
                    (int*)&nonce_ctrl[ctrl_base + s],
                    SLOT_READY, SLOT_ACTIVE
                );
                if (old == SLOT_READY) {
                    active_slot = s;
                    break;
                }
            }
            if (active_slot >= 0) {
                nonce_ctrl[
                    ctrl_base + CTRL_ACTIVE_SLOT
                ] = active_slot;
                __threadfence();
                break;
            }
            if (nonce_ctrl[
                    ctrl_base + CTRL_EXIT_NOW]) {
                break;  // host ended the stream
            }
            __nanosleep(10000);  // 10us
        }
        s_active_slot = active_slot;
    }
    __syncthreads();
    active_slot = s_active_slot;
    if (active_slot < 0) return;

    // === Model loop: process slots until none READY ===
    while (true) {
        int slot_idx = nonce_id * 3 + active_slot;
        const coef_t* my_J = &slot_J_vals[
            (long long)slot_idx * nnz];
        const coef_t* my_h = &slot_h_vals[
            (long long)slot_idx * N];
#ifdef QUIP_SA_GLOBAL_STATE
        long long sample_base = (long long)slot_idx * num_reads * max_packed_size;
#else
        int sample_base = slot_idx * num_reads
                          * max_packed_size;
#endif
        int energy_base = slot_idx * num_reads;

        unsigned int slot_seed =
            base_seed + (unsigned int)(
                nonce_id * 3 + active_slot);

        // Set by a thread that leaves the sweep loop early on EXIT_ABORT.
        // Threads past num_reads never enter the loop and stay false.
        bool aborted = false;

        // Each thread processes one read
        if (tid < num_reads) {
            int packed_size = (N + 7) / 8;

            // Mining-size local state or interleaved global state
#ifdef QUIP_SA_GLOBAL_STATE
            signed char* unpacked_state = state_workspace;
            int total_threads = num_nonces * blockDim.x;
#else
            signed char unpacked_state[QUIP_MAX_NODES];
#endif

            // Delta energy workspace (unique per global thread)
            int global_tid = blockIdx.x * blockDim.x + tid;
#ifdef QUIP_SA_GLOBAL_STATE
            delta_t* delta_energy = delta_energy_workspace;
#else
            delta_t* delta_energy =
                &delta_energy_workspace[
                    (long long)global_tid * max_N];
#endif

            // One stream per thread and slot.
            SaRng rng;
            rng.seed(((unsigned long long)slot_seed << 32) | (unsigned int)tid);

            // Random initial state
            for (int var = 0; var < N; var++) {
                unsigned int r = rng.next();
#ifdef QUIP_SA_GLOBAL_STATE
                unpacked_state[(long long)var * total_threads + global_tid] =
#else
                unpacked_state[var] =
#endif
                    (r & 1) ? (signed char)-1
                            : (signed char)1;
            }

            // Build initial delta_energy including h
            for (int var = 0; var < N; var++) {
#ifdef QUIP_SA_GLOBAL_STATE
                delta_energy[(long long)var * total_threads + global_tid] =
#else
                delta_energy[var] =
#endif
                    get_flip_energy_unpacked(
                        var, unpacked_state,
                        csr_row_ptr, csr_col_ind,
#ifdef QUIP_SA_GLOBAL_STATE
                        my_J, N, my_h, total_threads, global_tid);
#else
                        my_J, N, my_h);
#endif
            }

            // Initial energy (h + J terms)
            energy_t current_energy = 0;
            for (int i = 0; i < N; i++) {
#ifdef QUIP_SA_GLOBAL_STATE
                signed char spin_i = unpacked_state[(long long)i * total_threads + global_tid];
#else
                signed char spin_i = unpacked_state[i];
#endif
                current_energy +=
#ifdef QUIP_SA_COEF_F32
                    __ldg(&my_h[i]) * spin_i;
#else
                    (int)__ldg(&my_h[i]) * spin_i;
#endif
#ifdef QUIP_SA_DENSE
                const int start = i * N;
                const int end = start + N;
#else
                const int start =
                    __ldg(&csr_row_ptr[i]);
                const int end =
                    __ldg(&csr_row_ptr[i + 1]);
#endif
                for (int p = start; p < end; ++p) {
#ifdef QUIP_SA_DENSE
                    const int j = p - start;
#else
                    const int j =
                        __ldg(&csr_col_ind[p]);
#endif
                    if (j > i) {
                        const coef_t Jij =
                            __ldg(&my_J[p]);
                        const signed char spin_j =
#ifdef QUIP_SA_GLOBAL_STATE
                            unpacked_state[(long long)j * total_threads + global_tid];
#else
                            unpacked_state[j];
#endif
                        current_energy +=
                            Jij * spin_i * spin_j;
                    }
                }
            }
            // === SA sweep loop ===
            // Abort-on-cancel: the host writes EXIT_ABORT when the
            // coordinator abandons the round. EXIT_AFTER_MODEL is not
            // honoured here, so a pre-armed exit still anneals the model.
            // Poll every 8 sweeps so large `sweeps_per_beta` schedules cancel
            // without waiting through thousands of sweeps per rung.
            unsigned int sweep_step = 0u;
            for (int beta_idx = 0;
                 beta_idx < num_betas && !aborted;
                 beta_idx++) {
#ifdef QUIP_SA_WIDE
                const long long rung_beta = __ldg(&beta_fixed[(long long)slot_idx * num_betas + beta_idx]);
                const int rung_cut = __ldg(&delta_cut[(long long)slot_idx * num_betas + beta_idx]);
#else
                float beta = __ldg(
                    &beta_schedule[(long long)slot_idx * num_betas + beta_idx]);
#ifndef QUIP_SA_COEF_F32
                float threshold = 22.18f / beta;
#endif
#endif

                for (int sweep = 0;
                     sweep < sweeps_per_beta;
                     sweep++) {
                    if ((sweep_step++ & 7u) == 0u &&
                        nonce_ctrl[ctrl_base + CTRL_EXIT_NOW] == EXIT_ABORT) {
                        aborted = true;
                        break;
                    }
                    // One draw per sweep picks the node that sits it out.
                    // The last sweep of the anneal leaves none out, so every
                    // node is settled at the coldest rung; the draw is made
                    // either way.
                    const unsigned int sit_out_draw = rng.next();
                    const bool last_sweep =
                        beta_idx == num_betas - 1 && sweep == sweeps_per_beta - 1;
                    const unsigned int skip =
                        last_sweep ? SA_NO_SIT_OUT : sit_out_node(sit_out_draw, N);
                    for (int var = 0; var < N; var++) {
                        if ((unsigned int)var == skip) {
                            continue;
                        }
                        delta_t de =
#ifdef QUIP_SA_GLOBAL_STATE
                            delta_energy[(long long)var * total_threads + global_tid];
#else
                            delta_energy[var];
#endif

#ifdef QUIP_SA_WIDE
                        if (de > rung_cut) {
                            continue;
                        }
                        bool flip_spin = false;
                        if (de <= 0) {
                            flip_spin = true;
                        } else {
                            const unsigned int r = rng.next();
                            flip_spin =
                                (long long)de * rung_beta
                                < __ldg(&neglog_table[r & NEGLOG_MASK]);
                        }
#elif defined(QUIP_SA_COEF_F32)
                        // Match the real MSA acceptance with this thread's draw.
                        // 23 bits keep k + 0.5f exact and the uniform below 1.
                        bool flip_spin = de <= 0;
                        if (!flip_spin) {
                            const unsigned int draw = rng.next();
                            const float u = ((float)(draw >> 9) + 0.5f) * 1.1920929e-7f;
                            flip_spin = u < __expf(-beta * de);
                        }
#else
                        if (de >= threshold) {
                            continue;
                        }
                        bool flip_spin = false;

                        if (de <= 0) {
                            flip_spin = true;
                        } else {
                            const float accept_prob =
                                __expf(
                                    -__int2float_rn(de)
                                    * beta);
                            const float rand_uniform =
                                __uint2float_rn(rng.next())
                                * RNG_SCALE;
                            flip_spin =
                                (accept_prob
                                 > rand_uniform);
                        }
#endif

                        if (flip_spin) {
                            current_energy += de;

                            const signed char
                                var_spin =
#ifdef QUIP_SA_GLOBAL_STATE
                                    unpacked_state[(long long)var * total_threads + global_tid];
#else
                                    unpacked_state[
                                        var];
#endif
                            const signed char
                                multiplier =
                                    4 * var_spin;
#ifdef QUIP_SA_DENSE
                            const int start = var * N;
                            const int end = start + N;
#else
                            const int start =
                                __ldg(
                                    &csr_row_ptr[
                                        var]);
                            const int end =
                                __ldg(
                                    &csr_row_ptr[
                                        var + 1]);
#endif
                            for (int p = start;
                                 p < end; ++p) {
#ifdef QUIP_SA_DENSE
                                const int neighbor = p - start;
                                if (neighbor == var) continue;
#else
                                const int neighbor =
                                    __ldg(
                                        &csr_col_ind[
                                            p]);
#endif
                                const coef_t
                                    Jij = __ldg(
                                        &my_J[p]);
                                const signed char
                                    ns =
#ifdef QUIP_SA_GLOBAL_STATE
                                        unpacked_state[(long long)neighbor * total_threads + global_tid];
#else
                                        unpacked_state[
                                            neighbor];
#endif
#ifdef QUIP_SA_COEF_F32
                                delta_t* neighbor_delta = &delta_energy[
#ifdef QUIP_SA_GLOBAL_STATE
                                    (long long)neighbor * total_threads + global_tid];
#else
                                    neighbor];
#endif
                                // 4*J may overflow even when the updated delta fits.
                                *neighbor_delta = fmaf((float)(multiplier * ns), Jij, *neighbor_delta);
#else
#ifdef QUIP_SA_GLOBAL_STATE
                                delta_energy[(long long)neighbor * total_threads + global_tid] +=
#else
                                delta_energy[
                                    neighbor] +=
#endif
                                    multiplier
                                    * Jij * ns;
#endif
                            }

#ifdef QUIP_SA_GLOBAL_STATE
                            unpacked_state[(long long)var * total_threads + global_tid] =
#else
                            unpacked_state[var] =
#endif
                                -var_spin;
#ifdef QUIP_SA_GLOBAL_STATE
                            delta_energy[(long long)var * total_threads + global_tid] = -de;
#else
                            delta_energy[var] = -de;
#endif
                        }
                    }
                }
            }

            // Pack and write the final state. Skipped for an aborted model:
            // the host never reads a slot it did not see COMPLETE.
            if (!aborted) {
                // Pack final state to bit format. Sized from the same macro
                // as `unpacked_state` it packs: a fixed size here would be
                // overrun by any N above `size * 8`, and the two must not
                // drift apart.
#ifdef QUIP_SA_GLOBAL_STATE
                signed char* out_sample = &slot_samples[
                    sample_base + (long long)tid * max_packed_size];
                for (int b = 0; b < packed_size; b++) {
                    unsigned char packed = 0;
                    for (int bit = 0; bit < 8 && b * 8 + bit < N; bit++) {
                        if (unpacked_state[(long long)(b * 8 + bit) * total_threads + global_tid] < 0)
                            packed |= 1u << bit;
                    }
                    out_sample[b] = (signed char)packed;
                }

#else
                signed char packed_state[(QUIP_MAX_NODES + 7) / 8];
                for (int b = 0; b < packed_size; b++)
                    packed_state[b] = 0;
                for (int i = 0; i < N; i++) {
                    set_spin_packed(
                        i, unpacked_state[i],
                        packed_state);
                }

                // Write packed samples to output
                signed char* out_sample =
                    &slot_samples[
                        sample_base
                        + tid * max_packed_size];
                for (int b = 0; b < packed_size; b++)
                    out_sample[b] = packed_state[b];

#endif
                // Write energy to output
                slot_energies[energy_base + tid] =
                    (int)current_energy;
            }
        }

        // Block-uniform verdict on the model. Each thread peeks the abort
        // flag on its own schedule, so one thread can leave the sweep loop
        // while another finishes; the slot is published only if no thread
        // aborted. __syncthreads_or is a barrier as well, so it replaces the
        // plain __syncthreads that stood here.
        int model_aborted = __syncthreads_or(aborted ? 1 : 0);

        // Fence every thread's global writes so the host
        // sees energy/sample data before SLOT_COMPLETE.
        // __syncthreads is a thread barrier, NOT a memory
        // fence: without __threadfence the volatile COMPLETE
        // write can reach L2 before the non-volatile
        // energy/sample writes, causing the host to read
        // stale data.
        if (tid < num_reads) {
            __threadfence();
        }
        __syncthreads();

        // Thread 0: publish, then find next READY
        if (tid == 0) {
            if (model_aborted) {
                // Never publish a half-annealed model: the host reads only
                // slots it saw COMPLETE.
                s_active_slot = -1;
            } else {
                nonce_ctrl[ctrl_base + active_slot] =
                    SLOT_COMPLETE;

                // Check exit flag
                if (nonce_ctrl[
                        ctrl_base + CTRL_EXIT_NOW]) {
                    s_active_slot = -1;
                } else {
                // Find next READY slot. Wait through transient feeder
                // starvation instead of the old bounded ~100ms retry
                // (10000 x 10us): that cap let a momentarily-empty feeder
                // kill the block, after which the nonce was dropped
                // permanently and the miner's attempt rate decayed
                // block-by-block until restart (QUI-828). Only an explicit
                // host EXIT_NOW ends the block now -- the host always raises
                // it on stream teardown (signal_exit, in both the streaming
                // loop's finally and the batch path), so this cannot hang.
                int next_slot = -1;
                while (true) {
                    for (int s = 0; s < 3; s++) {
                        int old = atomicCAS(
                            (int*)&nonce_ctrl[
                                ctrl_base + s],
                            SLOT_READY,
                            SLOT_ACTIVE
                        );
                        if (old == SLOT_READY) {
                            next_slot = s;
                            break;
                        }
                    }
                    if (next_slot >= 0) break;
                    if (nonce_ctrl[
                            ctrl_base + CTRL_EXIT_NOW]) {
                        break;  // host ended the stream
                    }
                    __nanosleep(10000);  // 10us
                }

                if (next_slot >= 0) {
                    nonce_ctrl[
                        ctrl_base + CTRL_ACTIVE_SLOT
                    ] = next_slot;
                    __threadfence();
                }
                s_active_slot = next_slot;
                }
            }
        }
        __syncthreads();
        active_slot = s_active_slot;
        if (active_slot < 0) return;
    }
}

}  // extern "C"
