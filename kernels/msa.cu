// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2025 QUIP Protocol Contributors

// ==============================================================================
// CUDA MULTI-SPIN CODED SIMULATED ANNEALING - SELF-FEEDING PERSISTENT KERNEL
// ==============================================================================
// Architecture: self-feeding persistent kernel with 3-slot rotating buffers,
// the same control plane and output layout as cuda_sa_self_feeding in sa.cu,
// so the host session code is shared. Each nonce owns exactly 1 block (1 SM).
// One block anneals one model: 64 replicas share each 64-bit word of spin
// state, `words` words per spin, so a 128-read job is two words.
//
// Algorithm: Isakov, Zintchenko, Ronnow, Troyer, "Optimised simulated
// annealing for Ising spin glasses", Comput. Phys. Commun. 192 (2015), as
// implemented by quip-solver-cpu's sa_msc.rs. With b_i the bit of spin i and
// c_ij the bit of J_ij, l_ij = c_ij ^ b_i ^ b_j is set on the replicas where
// the bond is satisfied. Summing the d incident bonds into bit planes gives L
// per replica, and the Metropolis test is the integer comparison
// L <= (d + M) / 2, where M is a geometric draw shared by every replica of a
// word, read from a per-rung threshold row at a random per-sweep offset. A
// field h_i in {-1, 0, +1} is one more bond to a spin pinned at +1.
//
// The shared draw is the unit build's. Replicas that share every draw merge
// onto one trajectory on a small model (QUI-2554), so the weighted build
// draws once for each lane of each word.
//
// Preconditions the host enforces (streaming::build_msa_state): in the unit
// build every spin has at most MSA_MAX_DEG neighbours. The unit build reads
// couplings and fields by sign, and the host sends it unit models only.
// Weighted builds read them at full width, and the host bounds the local
// field at 2^24 - 1 scale units.
//
// Spins are updated one colour class at a time (the host's greedy colouring,
// as gibbs.cu uses), so no two spins updated together interact. In the unit
// build each thread owns one word of one spin per step: thread t handles word
// t % words of spins t / words, t / words + blockDim.x / words, and so on.
//
// The weighted build divides a class so that every thread has lanes. A class
// of few words runs one thread for each lane. A larger class gives a thread
// 1, 2, 4 or 8 bytes of a word, and the thread sums the bond weights of all
// its lanes in packed registers (msa_flips). Its neighbour loop runs to the
// spin's degree, so MSA_MAX_DEG does not bound it. The block size must be a
// multiple of 32.
//
// Spin state lives in dynamic shared memory sized per launch, so there is no
// QUIP_MAX_NODES here: the host's capacity model (capacity::msa_budget) bounds
// N against the device's opt-in shared memory. Energies are not computed on
// the device; the host rescores every sample with energy_milli.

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
// for a READY slot. Only EXIT_ABORT is honoured inside the sweep loop: the
// block leaves mid-model and never publishes the slot. EXIT_AFTER_MODEL lets
// the current model finish and publish first, which the isolated bench path
// (streaming::bench_one) relies on when it pre-arms the flag.
#define EXIT_AFTER_MODEL 1
#define EXIT_ABORT       2

// ==============================================================================
// Multi-spin constants
// ==============================================================================
// Bit planes of the satisfied-bond counter. MSA_MAX_DEG neighbours plus one
// field bond need a count up to 21; six planes hold up to 63.
#define MSA_PLANES    6
#define MSA_MAX_COUNT 63
// Acceptance thresholds per rung: cut[m] for m in 0..=MSA_MAX_FIELD.
#define MSA_MAX_FIELD 63
// Threshold row per rung, in bytes. A power of two so the per-sweep offset
// is a mask.
#define MSA_ROW       8192
#define MSA_ROW_MASK  (MSA_ROW - 1)
// Neighbours prefetched and counted per spin in the unit build: Zephyr's
// degree bound (capacity::MSA_MAX_DEGREE mirrors this). The host sends a
// denser model to a weighted build. That build takes any degree and keeps
// the first MSA_MAX_DEG neighbours of a spin in registers.
#define MSA_MAX_DEG   20
// Draws of 65536 that take a flip which leaves the energy unchanged: 15 in
// 16. A colour class that always takes such a flip moves the walls of a
// zero-field model in step, so two walls do not meet. Any probability below
// one keeps detailed balance. sa.cu has the same rule.
#define MSA_ZERO_ACCEPT 61440

// Coefficient width. The default build is the unit-weight kernel every
// mining job runs.
// -DQUIP_MSA_WEIGHTED builds the weighted kernel (QUI-1641, after the CPU
// design in QUI-1398): i32 coefficients and a per-lane local field. Exactly
// one lane arithmetic is chosen: QUIP_MSA_LANE_I32 (integer-only Metropolis
// against the host's -ln(u) table, the same on every GPU) or
// QUIP_MSA_LANE_F32 (an __expf test).
#ifdef QUIP_MSA_WEIGHTED
typedef int msa_coef_t;
#if defined(QUIP_MSA_LANE_I32) == defined(QUIP_MSA_LANE_F32)
#error "a weighted msa build needs exactly one of QUIP_MSA_LANE_I32 and QUIP_MSA_LANE_F32"
#endif
#define NEGLOG_MASK 65535
// A draw word holds four 16-bit table indexes (I32) or two 23-bit uniforms
// (F32): MSA_DRAW_LANES lanes share one. The rung parameters are the values
// of the sweep loop that the Metropolis test reads.
#ifdef QUIP_MSA_LANE_I32
#define MSA_DRAW_SHIFT 2
#define MSA_RUNG_PARAMS \
    const unsigned short* kt, unsigned int kt_last, long long rung_beta, int rung_cut, \
    const long long* neglog_table
#define MSA_RUNG_ARGS kt, kt_last, rung_beta, rung_cut, neglog_table
// Entries of the per-rung threshold table. Entry g counts the draws that
// accept a flip of cost 2 * g at this rung, so a lane test is one shared
// load and one compare. The table uses the cut and row space, which only the
// unit build reads.
#define MSA_KT_LEN (((MSA_MAX_FIELD + 1) * 8 + MSA_ROW) / 2)
// Whether the rung has a table: kt_last is zero when it has none.
#define MSA_RUNG_TABLE (kt_last != 0u)
#else
#define MSA_DRAW_SHIFT 1
#define MSA_RUNG_PARAMS float beta
#define MSA_RUNG_ARGS beta
#define MSA_RUNG_TABLE false
#endif
#define MSA_DRAW_LANES (1 << MSA_DRAW_SHIFT)
static_assert(sizeof(msa_coef_t) == 4, "weighted msa uses i32 coefficients");
#else
typedef signed char msa_coef_t;
#endif

typedef unsigned long long u64;

extern "C" {

// xorshift64: one stream per thread, seeded from the slot seed below.
__device__ __forceinline__ u64 xs64(u64 &s) {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
}

// splitmix64 finaliser, used to derive per-slot, per-thread and per-sweep
// seeds from small integers.
__device__ __forceinline__ u64 splitmix64(u64 x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

#ifdef QUIP_MSA_WEIGHTED
// Next draw word of a thread: two outputs of xoshiro128++ (Blackman and
// Vigna, 2019) on the thread's own state of four 32-bit words. The period is
// 2^128 - 1.
// The model loop seeds the state from the slot seed through splitmix64, so a
// seed repeats its reads on one build. The reads depend on which thread
// updates which lanes: they change with the block size and with the layout of
// a class.
__device__ __forceinline__ unsigned int lane_step(
    unsigned int &a, unsigned int &b, unsigned int &c, unsigned int &d
) {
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

__device__ __forceinline__ u64 lane_draw(u64 &s0, u64 &s1) {
    unsigned int a = (unsigned int)s0, b = (unsigned int)(s0 >> 32);
    unsigned int c = (unsigned int)s1, d = (unsigned int)(s1 >> 32);
    const unsigned int lo = lane_step(a, b, c, d);
    const unsigned int hi = lane_step(a, b, c, d);
    s0 = a | ((u64)b << 32);
    s1 = c | ((u64)d << 32);
    return lo | ((u64)hi << 32);
}

#ifdef QUIP_MSA_LANE_I32
// Count of -ln(u) table entries above x: the draws k that accept a scaled
// cost x. The table falls strictly, so this is the first entry at or below x.
// Entry k is -ln((k + 0.5) / 65536) in 32.32 fixed point, which puts the
// answer near 65536 * exp(-x / 2^32). The two loops move that guess to the
// exact entry, so the result does not depend on the float arithmetic.
__device__ __forceinline__ int msa_threshold(long long x, const long long* neglog_table) {
    int k = min(max((int)(65536.0f * __expf((float)x * -2.3283064e-10f)), 0), NEGLOG_MASK);
    while (k > 0 && __ldg(&neglog_table[k - 1]) <= x) {
        --k;
    }
    while (k <= NEGLOG_MASK && __ldg(&neglog_table[k]) > x) {
        ++k;
    }
    return k;
}
#endif

// Metropolis test for a lane whose flip costs 2 * g, with slot `slot` of draw
// word d. `table` is MSA_RUNG_TABLE. No branch depends on the lane, so the
// threads of a warp stay together.
__device__ __forceinline__ unsigned int msa_lane_ok(
    int g, u64 d, int slot, bool table, MSA_RUNG_PARAMS
) {
#ifdef QUIP_MSA_LANE_I32
    const unsigned int k = (unsigned int)(d >> (16 * slot)) & NEGLOG_MASK;
    if (table) {
        // A cost below zero wraps past kt_last, whose entry rejects, and
        // the first term accepts. Entry 0 is MSA_ZERO_ACCEPT.
        return (unsigned int)(g < 0)
            | (unsigned int)(k < (unsigned int)kt[min((unsigned int)g, kt_last)]);
    }
    // No table at this rung: the test of the -ln(u) table itself. The clamp
    // keeps the product in range where the cut already rejects.
    const int de = min(max(2 * g, 0), rung_cut);
    return (unsigned int)(g < 0)
        | ((unsigned int)(g == 0) & (unsigned int)(k < MSA_ZERO_ACCEPT))
        | ((unsigned int)(g > 0) & (unsigned int)(2 * g <= rung_cut)
           & (unsigned int)((long long)de * rung_beta < __ldg(&neglog_table[k])));
#else
    // 23 bits keep k + 0.5f exact, so u never reaches 1.0f.
    const float u = ((float)((d >> (32 * slot + 9)) & 0x7fffffull) + 0.5f) * 1.1920929e-7f;
    const float p = (g == 0) ? MSA_ZERO_ACCEPT * 1.52587890625e-5f : __expf(-beta * (float)(2 * g));
    return (unsigned int)(g < 0) | (unsigned int)(u < p);
#endif
}

// Adds a bond of weight w to the lanes of `acc` where bit r of `u` is set.
// Register r holds the lanes r, r + W, r + 2 * W, ... of a 32-lane half
// word, each in a field of W bits; `ones` has the low bit of every field.
__device__ __forceinline__ void msa_add_bond(
    unsigned int* acc, const int W, unsigned int ones, unsigned int u, int w
) {
    #pragma unroll
    for (int r = 0; r < W; ++r) {
        acc[r] += (unsigned int)w * ((u >> r) & ones);
    }
}

// Accept bits of the first nl lanes of a 32-lane half word, from the bond
// weights in `acc`. Lane W * m + r is field m of register r. `table` is
// constant at every call, so each rung mode gets its own loop.
__device__ __forceinline__ unsigned int msa_decide(
    const unsigned int* acc, const int W, int nl, int a, u64 &draw0, u64 &draw1,
    const bool table, MSA_RUNG_PARAMS
) {
    const unsigned int field = W == 8 ? 0xffu : W == 16 ? 0xffffu : 0xffffffffu;
    unsigned int ok = 0u;
    for (int m = 0; W * m < nl; ++m) {
        #pragma unroll
        for (int r = 0; r < W; r += 2 * MSA_DRAW_LANES) {
            const int l = W * m + r;
            if (l < nl) {
                // The draw words of two groups are taken first, in the
                // order of the groups.
                u64 dd[2];
                dd[0] = lane_draw(draw0, draw1);
                dd[1] = lane_draw(draw0, draw1);
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const u64 d = dd[h];
                    unsigned int group = 0u;
                    #pragma unroll
                    for (int s = 0; s < MSA_DRAW_LANES; ++s) {
                        const int q = (int)((acc[r + h * MSA_DRAW_LANES + s] >> (W * m)) & field);
                        group |= msa_lane_ok(2 * q - a, d, s, table, MSA_RUNG_ARGS) << s;
                    }
                    ok |= group << (l + h * MSA_DRAW_LANES);
                }
            }
        }
    }
    return ok;
}

// Accepted flips of `lanes` lanes of a spin, whose bits are `bi` and whose
// neighbours' lanes start at bit `shift` of word `ww`. A neighbour is in
// another colour class, so no thread writes its word in this step. `idle` is
// the index of a word that no thread writes during a sweep.
//
// In lane l the flip costs 2 * g, g = 2 * Q - A, where A is |h| + sum |J|
// and Q is the weight of the satisfied bonds. Bond j is satisfied where
// sign(J) ^ b_i ^ b_j is set (the unit build's l_ij), and the field is a
// bond to a spin pinned at +1. Q is at most A, so lanes of W bits hold it
// when no spin of the model has A at or above 2^W, and 32 / W lanes share a
// register: one shift, one mask and one multiply-add then add a bond to
// every lane of the register.
__device__ __forceinline__ u64 msa_flips(
    const int W, const u64* state, int words, int ww, int shift, int lanes, u64 bi, int h,
    const int* __restrict__ csr_col_ind, const msa_coef_t* __restrict__ my_J,
    int pstart, int pend, int idle, u64 &draw0, u64 &draw1, MSA_RUNG_PARAMS
) {
    const unsigned int ones = W == 8 ? 0x01010101u : W == 16 ? 0x00010001u : 1u;
    // The first MSA_MAX_DEG neighbours stay in registers for both halves.
    // Their indexes and couplings come first: independent global loads, in
    // flight together before the shared loads that need the indexes.
    int nb[MSA_MAX_DEG];
    int jj[MSA_MAX_DEG];
    u64 su[MSA_MAX_DEG];
    #pragma unroll
    for (int q = 0; q < MSA_MAX_DEG; ++q) {
        const int p = pstart + q;
        const bool has = p < pend;
        // A missing neighbour has weight 0 and reads the idle word.
        nb[q] = has ? __ldg(&csr_col_ind[p]) : idle;
        jj[q] = has ? __ldg(&my_J[p]) : 0;
    }
    int a = abs(h);
    #pragma unroll
    for (int q = 0; q < MSA_MAX_DEG; ++q) {
        // Spin bit 1 is -1.
        su[q] = (state[nb[q] * words + ww] >> shift) ^ bi ^ (jj[q] < 0 ? ~0ull : 0ull);
        jj[q] = abs(jj[q]);
        a += jj[q];
    }
    for (int p = pstart + MSA_MAX_DEG; p < pend; ++p) {
        a += abs(__ldg(&my_J[p]));
    }
    const u64 hu = bi ^ (h < 0 ? ~0ull : 0ull);
    u64 accept = 0ull;
    for (int half = 0; half * 32 < lanes; ++half) {
        unsigned int acc[32];
        #pragma unroll
        for (int r = 0; r < W; ++r) {
            acc[r] = 0u;
        }
        msa_add_bond(acc, W, ones, (unsigned int)(hu >> (32 * half)), abs(h));
        #pragma unroll
        for (int q = 0; q < MSA_MAX_DEG; ++q) {
            msa_add_bond(acc, W, ones, (unsigned int)(su[q] >> (32 * half)), jj[q]);
        }
        for (int p = pstart + MSA_MAX_DEG; p < pend; ++p) {
            const int J = __ldg(&my_J[p]);
            const u64 sj = state[__ldg(&csr_col_ind[p]) * words + ww] >> shift;
            msa_add_bond(acc, W, ones,
                         (unsigned int)((sj ^ bi ^ (J < 0 ? ~0ull : 0ull)) >> (32 * half)), abs(J));
        }
        const int nl = min(lanes - 32 * half, 32);
        const unsigned int ok = MSA_RUNG_TABLE
            ? msa_decide(acc, W, nl, a, draw0, draw1, true, MSA_RUNG_ARGS)
            : msa_decide(acc, W, nl, a, draw0, draw1, false, MSA_RUNG_ARGS);
        accept |= (u64)ok << (32 * half);
    }
    return accept;
}
#endif

// Carry-save adder: (h, l) = a + b + c per lane.
__device__ __forceinline__ void csa(u64 &h, u64 &l, u64 a, u64 b, u64 c) {
    u64 u = a ^ b;
    h = (a & b) | (u & c);
    l = u ^ c;
}

// Per-lane popcount of 21 one-bit inputs (missing inputs are zero words)
// into planes[0..5] = ones, twos, fours, eights, sixteens, 0. A Harley-Seal
// tree: about 100 operations instead of 21 x 18 for a ripple add.
__device__ __forceinline__ void popcount21(const u64* x, u64* planes) {
    u64 ones = 0, twos = 0, fours = 0, eights = 0;
    u64 tA, tB, fA, fB, eA, eB, sA, sB;
    csa(tA, ones, ones, x[0], x[1]);
    csa(tB, ones, ones, x[2], x[3]);
    csa(fA, twos, twos, tA, tB);
    csa(tA, ones, ones, x[4], x[5]);
    csa(tB, ones, ones, x[6], x[7]);
    csa(fB, twos, twos, tA, tB);
    csa(eA, fours, fours, fA, fB);
    csa(tA, ones, ones, x[8], x[9]);
    csa(tB, ones, ones, x[10], x[11]);
    csa(fA, twos, twos, tA, tB);
    csa(tA, ones, ones, x[12], x[13]);
    csa(tB, ones, ones, x[14], x[15]);
    csa(fB, twos, twos, tA, tB);
    csa(eB, fours, fours, fA, fB);
    csa(sA, eights, eights, eA, eB);
    csa(tA, ones, ones, x[16], x[17]);
    csa(tB, ones, ones, x[18], x[19]);
    csa(fA, twos, twos, tA, tB);
    tA = ones & x[20];
    ones ^= x[20];
    fB = twos & tA;
    twos ^= tA;
    csa(eA, fours, fours, fA, fB);
    sB = eights & eA;
    eights ^= eA;
    planes[0] = ones;
    planes[1] = twos;
    planes[2] = fours;
    planes[3] = eights;
    // At most 21 inputs, so at most one of the two sixteens carries is set.
    planes[4] = sA | sB;
    planes[5] = 0ull;
}

// Mask of lanes whose 6-bit counter is <= limit (bit-serial compare, LSB
// first). Total: a limit at or above MSA_MAX_COUNT admits every count.
__device__ __forceinline__ u64 le_constant(const u64* planes, int limit) {
    int bound = limit + 1;
    if (bound > MSA_MAX_COUNT) {
        return ~0ull;
    }
    u64 ge = ~0ull;
    #pragma unroll
    for (int k = 0; k < MSA_PLANES; ++k) {
        u64 set = 0ull - (u64)((bound >> k) & 1);
        u64 p = planes[k];
        u64 both = p & ge;
        u64 either = p ^ ge;
        ge = both | (either & ~set);
    }
    return ~ge;
}

// ==============================================================================
// KERNEL: Self-feeding persistent multi-spin SA with 3-slot rotating buffers
// ==============================================================================
// Each nonce owns 1 block = 1 SM. The block anneals every replica word of
// every spin; thread 0 manages slot transitions via atomicCAS. No
// inter-block sync needed.
//
// Dynamic shared memory layout (bytes): N * words u64 of spin state, then
// MSA_MAX_FIELD + 1 u64 acceptance cuts, then MSA_ROW bytes of threshold
// draws. The host computes the total (capacity::msa_shared_bytes) and passes
// it as the launch's shared_mem_bytes. The weighted builds read no cut and no
// row: the I32 lane keeps the rung's threshold table in that space, and both
// lanes use its first word while a model starts.

__global__ void cuda_msa_self_feeding(
    // Shared topology (constant across all slots)
    const int* __restrict__ csr_row_ptr,
    const int* __restrict__ csr_col_ind,

    // Colour classes (shared topology, not tiled per nonce)
    const int* __restrict__ color_starts,
    const int* __restrict__ color_counts,
    const int* __restrict__ color_nodes,
    int num_colors,

    // Per-slot flat buffers (slot_idx = nonce_id * 3 + slot_id)
    const msa_coef_t* __restrict__ slot_J_vals,
    const msa_coef_t* __restrict__ slot_h_vals,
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
    int words
#ifdef QUIP_MSA_LANE_I32
    , const long long* __restrict__ beta_fixed // [slot_idx][num_betas]
    , const int* __restrict__ delta_cut // [slot_idx][num_betas]
    , const long long* __restrict__ neglog_table
#endif
) {
    extern __shared__ u64 smem[];
    u64* state = smem;                                        // N * words
    u64* cut = smem + (size_t)N * (size_t)words;              // MSA_MAX_FIELD + 1
#ifndef QUIP_MSA_WEIGHTED
    unsigned char* row = (unsigned char*)(cut + (MSA_MAX_FIELD + 1));  // MSA_ROW
#endif
    // Static members. capacity::MSA_STATIC_SHARED_BYTES (16) bounds their
    // size: the host refuses a loaded function that reports more.
    __shared__ int s_active_slot;
    __shared__ int s_abort;

    int tid = threadIdx.x;
    int nonce_id = blockIdx.x;
    if (nonce_id >= num_nonces) return;

    int ctrl_base = nonce_id * CTRL_STRIDE;

    // Thread 0: claim first READY slot via atomicCAS. Waits for a slot
    // instead of giving up after one pass, for the reasons on the same wait
    // in sa.cu (QUI-828): the host's cold-start uploads run on another
    // stream, so a block can start before its slot is marked READY. Only an
    // explicit host EXIT_NOW ends the wait, and teardown always raises it.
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
                nonce_ctrl[ctrl_base + CTRL_ACTIVE_SLOT] = active_slot;
                __threadfence();
                break;
            }
            if (nonce_ctrl[ctrl_base + CTRL_EXIT_NOW]) {
                break;  // host ended the stream
            }
            __nanosleep(10000);  // 10us
        }
        s_active_slot = active_slot;
    }
    __syncthreads();
    active_slot = s_active_slot;
    if (active_slot < 0) return;

#ifdef QUIP_MSA_LANE_I32
    unsigned short* kt = (unsigned short*)cut;
    // A threshold fits 16 bits when 2 * beta reaches the last table entry.
    const long long kt_min_beta = (__ldg(&neglog_table[NEGLOG_MASK]) + 1) / 2;
#endif

    // Thread-to-word mapping. `words` is a power of two (up to 16), so the
    // word index is a mask of the thread id.
#ifndef QUIP_MSA_WEIGHTED
    const int w = tid & (words - 1);
    const int g = tid / words;
    const int gstride = blockDim.x / words;
#endif
#ifdef QUIP_MSA_WEIGHTED
    const int word_shift = 31 - __clz(words);
#endif
    const int total = N * words;
    const int packed_size = (N + 7) / 8;

    // === Model loop: process slots until none READY ===
    while (true) {
        int slot_idx = nonce_id * 3 + active_slot;
        const msa_coef_t* my_J = &slot_J_vals[(long long)slot_idx * nnz];
        const msa_coef_t* my_h = &slot_h_vals[(long long)slot_idx * N];
        long long sample_base = (long long)slot_idx * num_reads * max_packed_size;
        long long energy_base = (long long)slot_idx * num_reads;

        // RNG: one xorshift64 stream per thread, derived from the slot seed.
        u64 slot_seed = splitmix64(
            ((u64)base_seed << 8) ^ (u64)(nonce_id * 3 + active_slot));
        u64 rng = splitmix64(slot_seed ^ ((u64)(tid + 1) * 0x9E3779B97F4A7C15ull));
        if (rng == 0) rng = 0xdeadbeefcafef00dull;

#ifdef QUIP_MSA_WEIGHTED
        // Draw stream of this thread, apart from the stream that sets the
        // initial state. splitmix64 is a bijection and maps zero to a value
        // that is not zero, so the two words are never both zero.
        u64 draw0 = splitmix64(rng);
        u64 draw1 = splitmix64(draw0);

        // Largest |h| + sum |J| of a spin. It bounds every flip cost, so it
        // sets the lane width and the length of the threshold table.
        int* fmax_shared = (int*)cut;
        if (tid == 0) {
            *fmax_shared = 0;
        }
        int fmax = 0;
        for (int i = tid; i < N; i += blockDim.x) {
            int a = abs(__ldg(&my_h[i]));
            const int pend = __ldg(&csr_row_ptr[i + 1]);
            for (int p = __ldg(&csr_row_ptr[i]); p < pend; ++p) {
                a += abs(__ldg(&my_J[p]));
            }
            fmax = max(fmax, a);
        }
#endif

        // Random initial state: every replica of every spin.
        for (int i = tid; i < total; i += blockDim.x) {
            state[i] = xs64(rng);
        }
        __syncthreads();
#ifdef QUIP_MSA_WEIGHTED
        atomicMax(fmax_shared, fmax);
        __syncthreads();
        fmax = *fmax_shared;
#endif

        // === Multi-spin sweep loop ===
        bool aborted = false;
        for (int beta_idx = 0; beta_idx < num_betas; ++beta_idx) {
            // Abort-on-cancel: the host writes EXIT_ABORT when the
            // coordinator abandons the round. The decision goes through
            // shared memory so every thread leaves the loop at the same
            // rung; the loop body has barriers, so a per-thread break would
            // deadlock the block.
            if ((beta_idx & 7) == 0) {
                if (tid == 0) {
                    s_abort = (nonce_ctrl[ctrl_base + CTRL_EXIT_NOW] == EXIT_ABORT);
                }
                __syncthreads();
                if (s_abort) {
                    aborted = true;
                    break;
                }
            }

            // Acceptance cuts for this rung: cut[m] = exp(-2 beta m) scaled
            // to the u64 range, non-increasing in m.
            float beta = __ldg(&beta_schedule[(long long)slot_idx * num_betas + beta_idx]);
#ifndef QUIP_MSA_WEIGHTED
            if (tid <= MSA_MAX_FIELD) {
                // cut[0] is the zero-cost flip: MSA_ZERO_ACCEPT, raised to
                // cut[1] on a rung hot enough that a cost of 2 passes more.
                double p = (tid == 0)
                    ? fmax(MSA_ZERO_ACCEPT / 65536.0, exp(-2.0 * (double)beta))
                    : exp(-2.0 * (double)beta * (double)tid);
                cut[tid] = (p >= 1.0) ? ~0ull : (u64)(p * 18446744073709551616.0);
            }
            __syncthreads();

            // Threshold row for this rung: each entry is one more than the
            // largest m with u < cut[m], the geometric draw the paper shares
            // across lanes. Zero means that no cost passes, not even zero.
            for (int i = tid; i < MSA_ROW; i += blockDim.x) {
                u64 u = xs64(rng);
                int m = 0;
                while (m <= MSA_MAX_FIELD && u < cut[m]) {
                    ++m;
                }
                row[i] = (unsigned char)m;
            }
            __syncthreads();

#endif
#ifdef QUIP_MSA_LANE_I32
            const long long rung_beta = __ldg(&beta_fixed[(long long)slot_idx * num_betas + beta_idx]);
            const int rung_cut = __ldg(&delta_cut[(long long)slot_idx * num_betas + beta_idx]);
            // MSA_ZERO_ACCEPT for g = 0, thresholds for g = 1..=g_lim, then
            // a zero, which every cost past the cut reads. kt_last is zero when the rung gets no
            // table: the range does not fit, or a threshold needs 17 bits.
            const int g_lim = min(fmax, rung_cut >> 1);
            const unsigned int kt_last =
                (g_lim + 2 <= MSA_KT_LEN && rung_beta >= kt_min_beta)
                    ? (unsigned int)(g_lim + 1) : 0u;
            if (kt_last != 0u) {
                for (int g = tid; g <= g_lim + 1; g += blockDim.x) {
                    kt[g] = (g >= 1 && g <= g_lim)
                        ? (unsigned short)msa_threshold(2ll * g * rung_beta, neglog_table)
                        : (unsigned short)(g == 0 ? MSA_ZERO_ACCEPT : 0);
                }
            }
            __syncthreads();
#endif

            for (int sweep = 0; sweep < sweeps_per_beta; ++sweep) {
                // Random cyclic shift of the row per sweep, uniform across
                // the block.
                int off = (int)(splitmix64(
                    slot_seed ^ ((u64)beta_idx << 20) ^ (u64)sweep) & MSA_ROW_MASK);

                for (int c = 0; c < num_colors; ++c) {
#ifdef QUIP_MSA_WEIGHTED
                    const int start = __ldg(&color_starts[c]);
                    const int cnt = __ldg(&color_counts[c]);
                    const int word_items = cnt * words;
                    if (word_items * 64 <= (int)blockDim.x) {
                        // Lane mode: one thread for each lane. A warp owns 32
                        // lanes of one word and writes them as one u32 from
                        // its first thread. The test below is the same for
                        // every thread of a warp, which __ballot_sync needs.
                        const int warp = tid >> 5;
                        const int l32 = tid & 31;
                        if (warp < word_items * 2) {
                            const int half = warp & 1;
                            const int wi = warp >> 1;
                            const int ww = wi & (words - 1);
                            const int var = __ldg(&color_nodes[start + (wi >> word_shift)]);
                            unsigned int* own = (unsigned int*)state
                                + ((size_t)(var * words + ww) * 2 + half);
                            const unsigned int mine = (*own >> l32) & 1u;
                            int field = __ldg(&my_h[var]);
                            const int pend = __ldg(&csr_row_ptr[var + 1]);
                            for (int p = __ldg(&csr_row_ptr[var]); p < pend; ++p) {
                                const int J = __ldg(&my_J[p]);
                                // This warp's half of the neighbour's
                                // word, so no warp reads what another
                                // writes. Spin bit 1 is -1.
                                const unsigned int sj = ((const unsigned int*)state)[
                                    (size_t)(__ldg(&csr_col_ind[p]) * words + ww) * 2 + half]
                                    >> l32;
                                field += (sj & 1u) ? -J : J;
                            }
                            // One draw word for each thread: it uses the
                            // top slot.
                            const u64 d = lane_draw(draw0, draw1);
                            const bool ok = msa_lane_ok(
                                mine ? field : -field, d, MSA_DRAW_LANES - 1,
                                MSA_RUNG_TABLE, MSA_RUNG_ARGS) != 0u;
                            const unsigned int flips = __ballot_sync(0xffffffffu, ok);
                            if (l32 == 0) {
                                *own ^= flips;
                            }
                        }
                    } else {
                        // Byte mode. Bytes of a word that one thread updates:
                        // all 8 when the class fills the block, fewer while
                        // that leaves threads idle.
                        int bytes = 8;
                        int chunk_shift = 0;
                        while (bytes > 1 && word_items * (8 / bytes) * 2 <= (int)blockDim.x) {
                            bytes >>= 1;
                            ++chunk_shift;
                        }
                        const int chunks = 8 / bytes;
                        const int lanes = bytes * 8;
                        const int items = word_items * chunks;
                        for (int item = tid; item < items; item += blockDim.x) {
                            const int chunk = item & (chunks - 1);
                            const int wi = item >> chunk_shift;
                            const int ww = wi & (words - 1);
                            const int var = __ldg(&color_nodes[start + (wi >> word_shift)]);
                            const int shift = chunk * lanes;
                            const int h = __ldg(&my_h[var]);
                            const int pstart = __ldg(&csr_row_ptr[var]);
                            const int pend = __ldg(&csr_row_ptr[var + 1]);
                            // Other threads write the other bytes of this
                            // word, so read and write only these.
                            unsigned char* own = (unsigned char*)state
                                + ((size_t)(var * words + ww) * 8 + chunk * bytes);
                            u64 bi = 0ull;
                            if (bytes == 8) {
                                bi = state[var * words + ww];
                            } else {
                                for (int b = 0; b < bytes; ++b) {
                                    bi |= (u64)own[b] << (8 * b);
                                }
                            }
                            // The lane width that holds the largest field.
                            u64 accept;
                            if (fmax < 256) {
                                accept = msa_flips(8, state, words, ww, shift, lanes, bi, h,
                                    csr_col_ind, my_J, pstart, pend, N, draw0, draw1, MSA_RUNG_ARGS);
                            } else if (fmax < 65536) {
                                accept = msa_flips(16, state, words, ww, shift, lanes, bi, h,
                                    csr_col_ind, my_J, pstart, pend, N, draw0, draw1, MSA_RUNG_ARGS);
                            } else {
                                accept = msa_flips(32, state, words, ww, shift, lanes, bi, h,
                                    csr_col_ind, my_J, pstart, pend, N, draw0, draw1, MSA_RUNG_ARGS);
                            }
                            const u64 next = bi ^ accept;
                            if (bytes == 8) {
                                state[var * words + ww] = next;
                            } else {
                                for (int b = 0; b < bytes; ++b) {
                                    own[b] = (unsigned char)(next >> (8 * b));
                                }
                            }
                        }
                    }
#else
                    int start = __ldg(&color_starts[c]);
                    int cnt = __ldg(&color_counts[c]);
                    for (int k = g; k < cnt; k += gstride) {
                        int var = __ldg(&color_nodes[start + k]);
                        int pstart = __ldg(&csr_row_ptr[var]);
                        int pend = __ldg(&csr_row_ptr[var + 1]);
                        int h = __ldg(&my_h[var]);

                        // Prefetch every neighbour index and coupling
                        // (independent global loads, L1-resident) before
                        // touching shared memory.
                        int nb[MSA_MAX_DEG];
                        int jj[MSA_MAX_DEG];
                        #pragma unroll
                        for (int q = 0; q < MSA_MAX_DEG; ++q) {
                            int p = pstart + q;
                            bool ok = p < pend;
                            nb[q] = ok ? __ldg(&csr_col_ind[p]) : 0;
                            jj[q] = ok ? (int)__ldg(&my_J[p]) : 0;
                        }

                        // Satisfied-bond bits per neighbour, plus the field
                        // as a ghost bond to a spin pinned at +1.
                        u64 bi = state[var * words + w];
                        u64 x[MSA_MAX_DEG + 1];
                        int d = 0;
                        #pragma unroll
                        for (int q = 0; q < MSA_MAX_DEG; ++q) {
                            int J = jj[q];
                            u64 sj = state[nb[q] * words + w];
                            u64 l = ((J < 0) ? ~0ull : 0ull) ^ bi ^ sj;
                            x[q] = (J != 0) ? l : 0ull;
                            d += (J != 0);
                        }
                        x[MSA_MAX_DEG] = (h != 0) ? ((h < 0) ? ~bi : bi) : 0ull;
                        d += (h != 0);

                        // Metropolis: accept where L <= (d + M) / 2. M is -1
                        // where the draw passes no cost, and the shift
                        // rounds down, so a zero-cost lane then stays.
                        u64 planes[MSA_PLANES];
                        popcount21(x, planes);
                        int m = (int)row[(var + off) & MSA_ROW_MASK] - 1;
                        int limit = (d + m) >> 1;
                        u64 accept = (limit >= d) ? ~0ull : le_constant(planes, limit);
                        state[var * words + w] = bi ^ accept;
                    }
#endif
                    __syncthreads();
                }
            }
        }

        // Pack replicas 0..num_reads-1 (bit 1 == spin -1, as sa.cu does).
        // Skipped for an aborted model: the host never reads a slot it did
        // not see COMPLETE.
        if (!aborted) {
            for (int r = tid; r < num_reads; r += blockDim.x) {
                int rw = r >> 6;
                if (rw >= words) rw = words - 1;
                int lane = r & 63;
                signed char* out =
                    &slot_samples[sample_base + (long long)r * max_packed_size];
                for (int b = 0; b < packed_size; ++b) {
                    unsigned int byte = 0;
                    int base = b * 8;
                    #pragma unroll
                    for (int bit = 0; bit < 8; ++bit) {
                        int var = base + bit;
                        if (var < N) {
                            byte |= (unsigned int)((state[var * words + rw] >> lane) & 1ull)
                                    << bit;
                        }
                    }
                    out[b] = (signed char)byte;
                }
                // The host rescores from spins; the kernel tracks no energy.
                slot_energies[energy_base + r] = 0;
            }
        }

        // All threads done writing samples
        __syncthreads();

        // Fence every thread's global writes so the host sees the samples
        // before SLOT_COMPLETE. __syncthreads is a thread barrier, NOT a
        // memory fence (see sa.cu).
        __threadfence();
        __syncthreads();

        // Thread 0: publish, then find the next READY slot
        if (tid == 0) {
            if (aborted) {
                // Never publish a half-annealed model: the host reads only
                // slots it saw COMPLETE.
                s_active_slot = -1;
            } else {
                nonce_ctrl[ctrl_base + active_slot] = SLOT_COMPLETE;

                // Check exit flag
                if (nonce_ctrl[ctrl_base + CTRL_EXIT_NOW]) {
                    s_active_slot = -1;
                } else {
                    // Find next READY slot. Waits through transient feeder
                    // starvation; only an explicit host EXIT_NOW ends it
                    // (see the same wait in sa.cu, QUI-828).
                    int next_slot = -1;
                    while (true) {
                        for (int s = 0; s < 3; s++) {
                            int old = atomicCAS(
                                (int*)&nonce_ctrl[ctrl_base + s],
                                SLOT_READY, SLOT_ACTIVE
                            );
                            if (old == SLOT_READY) {
                                next_slot = s;
                                break;
                            }
                        }
                        if (next_slot >= 0) break;
                        if (nonce_ctrl[ctrl_base + CTRL_EXIT_NOW]) {
                            break;  // host ended the stream
                        }
                        __nanosleep(10000);  // 10us
                    }

                    if (next_slot >= 0) {
                        nonce_ctrl[ctrl_base + CTRL_ACTIVE_SLOT] = next_slot;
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
