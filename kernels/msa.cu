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
// L <= (d + M) / 2, where M is a geometric draw. Each replica draws its own
// M, bit-sliced across the 64 lanes of a word (metropolis_lanes): the paper
// shares one M between the replicas of a word, and shared draws merge the
// replicas into a few states (QUI-2590). A field h_i in {-1, 0, +1} is one
// more bond to a spin pinned at +1.
//
// Preconditions the host enforces (streaming::build_msa_state): every spin
// has at most MSA_MAX_DEG (62) neighbours, counted MSA_CHUNK at a time. The
// unit build reads couplings and fields by sign, and the host sends it unit
// models only. Weighted builds read them at full width, and the host bounds
// the local field at 2^24 - 1 scale units.
//
// Spins are updated one colour class at a time (the host's greedy colouring,
// as gibbs.cu uses), so no two spins updated together interact. Each thread
// owns one word of one spin per step: thread t handles word t % words of
// spins t / words, t / words + blockDim.x / words, and so on.
//
// A weighted build with integer coefficients (QUIP_MSA_PACKED) gives every
// lane of every replica word its own Metropolis draw, from a xoshiro128++
// stream for each thread. A class small enough runs one thread for each
// lane. In a larger class a thread owns 1, 2, 4 or 8 bytes of a word and
// sums the bond weights of its lanes in packed registers.
//
// Spin state: spins 0..k_shared-1 live in dynamic shared memory, spins
// k_shared..N-1 in this nonce's slice of a global spill buffer.
// capacity::MSA_MAX_NODES bounds N; shared memory only sets how many spins
// stay on chip. The host sets k_shared to the most spins the opt-in shared
// memory holds (streaming::msa_layout), so a graph that fits never touches
// the spill buffer. Placement does not change the RNG stream or the update
// order: a spilled run returns the same samples as an all-shared run of the
// same seed.
// Energies are not computed on the device; the host rescores every sample
// with energy_milli.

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
// Bit planes of the fast satisfied-bond counter. MSA_MAX_DEG neighbours plus one
// field bond need a count up to 63; six planes hold exactly that. Spins with
// more than MSA_MAX_DEG neighbours use the wide MSA_WIDE_PLANES counter
// (supporting up to 2^24 - 2 neighbours without carry wrap).
#define MSA_PLANES      6
#define MSA_MAX_COUNT   63
#define MSA_WIDE_PLANES 25
#define MSA_WIDE_BITS   24
// Shared scratch after the spin state: MSA_MAX_FIELD + 1 u64 and MSA_ROW
// bytes (capacity::MSA_FIXED_SHARED_BYTES). The packed path keeps its
// threshold table there (MSA_KT_LEN).
#define MSA_MAX_FIELD 63
#define MSA_ROW       8192
// Neighbours per counting pass: one popcount21 tree takes MSA_CHUNK
// neighbours plus the field bond. A spin of degree <= MSA_CHUNK takes one
// pass with the inputs the single-pass kernel used.
#define MSA_CHUNK     20
// Most neighbours per spin. With the field bond the count reaches 63, the
// most MSA_PLANES planes hold. The host refuses a denser topology
// (capacity::MSA_MAX_DEGREE mirrors this).
#define MSA_MAX_DEG   62

// Coefficient width. The default build is the unit-weight kernel every
// mining job runs, and it contains no weighted code.
// -DQUIP_MSA_WEIGHTED builds the weighted kernel (QUI-1641, after the CPU
// design in QUI-1398): i32 coefficients by default and a per-lane local field.
// QUIP_MSA_COEF_I8 selects i8 storage; QUIP_MSA_COEF_F32 selects real storage. Exactly
// one lane arithmetic is chosen: QUIP_MSA_LANE_I32 (integer-only Metropolis
// against the host's -ln(u) table, the same on every GPU) or
// QUIP_MSA_LANE_F32 (an __expf test).
#ifdef QUIP_MSA_WEIGHTED
#if defined(QUIP_MSA_COEF_I8) && defined(QUIP_MSA_COEF_F32)
#error "choose exactly one weighted coefficient storage type"
#endif
#if defined(QUIP_MSA_COEF_I8)
typedef signed char msa_coef_t;
#elif defined(QUIP_MSA_COEF_F32)
typedef float msa_coef_t;
#ifndef QUIP_MSA_LANE_F32
#error "f32 coefficient storage requires the f32 lane"
#endif
#else
typedef int msa_coef_t;
#endif
#if defined(QUIP_MSA_LANE_I32) == defined(QUIP_MSA_LANE_F32)
#error "a weighted msa build needs exactly one of QUIP_MSA_LANE_I32 and QUIP_MSA_LANE_F32"
#endif
#define NEGLOG_MASK 65535
#ifndef QUIP_MSA_COEF_F32
// Integer coefficients take the packed SWAR path: a thread sums the bond
// weights of its lanes in packed 8/16/32-bit registers.
#define QUIP_MSA_PACKED
#endif
// Draws of 65536 that take a flip which leaves the energy unchanged: 15 in
// 16. A colour class that always takes such a flip moves the walls of a
// zero-field model in step, so two walls do not meet. Any probability below
// one keeps detailed balance. The unit build leaves one node out of each
// sweep instead (sit_out_node).
#define MSA_ZERO_ACCEPT 61440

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
// load and one compare. The table uses the shared scratch after the spin
// state.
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
#ifndef QUIP_MSA_COEF_I8
static_assert(sizeof(msa_coef_t) == 4, "wide coefficient storage is four bytes");
#endif
#else
typedef signed char msa_coef_t;
#endif

// Preserve integer local fields for the existing builds, including the unit lane.
#ifdef QUIP_MSA_COEF_F32
typedef float msa_field_t;
#else
typedef int msa_field_t;
#endif

typedef unsigned long long u64;

// splitmix64 finaliser, used to derive per-slot, per-thread and per-sweep
// seeds from small integers.
__device__ __forceinline__ u64 splitmix64(u64 x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

// Next draw word of a thread: two outputs of xoshiro128++ (Blackman and
// Vigna, 2019) on the thread's own state of four 32-bit words. The period is
// 2^128 - 1.
// Every MSA path draws from this generator: the initial state and the
// Metropolis draws of the sparse kernel, and the draws of the dense kernel.
// stream_seed seeds a thread from the slot seed through splitmix64, so a seed
// repeats its reads on one build. The reads depend on which thread updates
// which lanes: they change with the block size and with the layout of a class.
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

// State of one thread's stream. splitmix64 is a bijection and maps zero to a
// value that is not zero, so the two words are never both zero.
__device__ __forceinline__ void stream_seed(u64 x, u64 &s0, u64 &s1) {
    s0 = splitmix64(x);
    s1 = splitmix64(s0);
}

// "No node": the value that makes a sweep leave no node out.
#define MSA_NO_SIT_OUT (-1)

// The node in [0, n) that replica word `w` leaves out of one sweep.
//
// Flat moves are always accepted and the colour order is fixed, so with every
// node updated the domain walls of a zero-field chain all advance two sites
// per sweep and walls on the same sublattice never meet. A wall that reaches
// the node left out waits one step, changes sublattice and meets the rest.
// Same rule as quip-solver-cpu's sa_msc.rs (QUI-1980).
//
// `sweep_hash` is the per-sweep hash of the slot seed and the sweep position;
// the node comes from its high half. Every thread of the block computes the same node and no RNG stream
// moves. A second hash here measured 15% slower on an RTX 4090. A model of
// fewer than two nodes leaves none out.
__device__ __forceinline__ int sit_out_node(u64 sweep_hash, int w, int n) {
    if (n < 2) {
        return MSA_NO_SIT_OUT;
    }
    const unsigned int hi = (unsigned int)(sweep_hash >> 32) ^ ((unsigned int)w * 0x9E3779B9u);
    return (int)__umulhi(hi, (unsigned int)n);
}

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

// acc += add per lane, MSA_PLANES-bit ripple add. The host bounds every
// count at MSA_MAX_COUNT, so the final carry is always zero.
__device__ __forceinline__ void add_planes(u64* acc, const u64* add) {
    u64 carry = 0ull;
    #pragma unroll
    for (int k = 0; k < MSA_PLANES; ++k) {
        u64 a = acc[k];
        u64 b = add[k];
        u64 t = a ^ b;
        acc[k] = t ^ carry;
        carry = (a & b) | (t & carry);
    }
}

// ==============================================================================
// Spin storage
// ==============================================================================
// Where spin `var`'s replica word `w` lives. SPILL == false is the all-shared
// case (k == N): every access is a shared-memory access, as before the spill
// buffer existed. Spill words use plain loads and stores, never __ldg: this
// block writes them, and __syncthreads makes the writes visible to the
// block's other threads.
template <bool SPILL>
struct SpinStore {
    u64* shared_state;
    u64* spill_state;
    int k;
    int words;

    __device__ __forceinline__ u64& at(int var, int w) const {
        if (!SPILL || var < k) {
            return shared_state[var * words + w];
        }
        return spill_state[(size_t)(var - k) * (size_t)words + w];
    }
};

// One model's inputs and outputs, already offset to the active slot, so both
// SpinStore instantiations of anneal_model share one argument list.
struct MsaModel {
    const int* csr_row_ptr;
    const int* csr_col_ind;
    const int* color_starts;
    const int* color_counts;
    const int* color_nodes;
    int num_colors;
    const msa_coef_t* J;
    const msa_coef_t* h;
    signed char* samples;
    int* energies;
    const float* beta_schedule;
    int num_betas;
    int sweeps_per_beta;
    volatile int* exit_flag;
    int num_reads;
    int N;
    int max_packed_size;
    int words;
    u64 slot_seed;
#ifdef QUIP_MSA_LANE_I32
    const long long* beta_fixed;
    const int* delta_cut;
    const long long* neglog_table;
#endif
};

#ifdef QUIP_MSA_PACKED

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
// another colour class, so no thread writes its word in this step.
//
// In lane l the flip costs 2 * g, g = 2 * Q - A, where A is |h| + sum |J|
// and Q is the weight of the satisfied bonds. For W = 8 and W = 16, both
// 32-lane halves stay in registers so every neighbour is read once at any
// degree. For W = 32, lanes <= 32 takes one pass and lanes == 64 merges `a`
// into the first half pass, streaming neighbours in 4-entry tiles.
#define MSA_WEIGHTED_TILE 4

template <bool SPILL, int W>
__device__ __forceinline__ u64 msa_flips(
    const SpinStore<SPILL>& st, int ww, int shift, int lanes, u64 bi, int h,
    const int* __restrict__ csr_col_ind, const msa_coef_t* __restrict__ my_J,
    int pstart, int pend, int var, u64 &draw0, u64 &draw1, MSA_RUNG_PARAMS
) {
    const unsigned int ones = W == 8 ? 0x01010101u : W == 16 ? 0x00010001u : 1u;
    const u64 hu = bi ^ (h < 0 ? ~0ull : 0ull);
    const int ah = abs(h);

    if (W <= 16) {
        unsigned int acc_lo[W];
        unsigned int acc_hi[W];
        #pragma unroll
        for (int r = 0; r < W; ++r) {
            acc_lo[r] = 0u;
            acc_hi[r] = 0u;
        }
        msa_add_bond(acc_lo, W, ones, (unsigned int)hu, ah);
        if (lanes > 32) {
            msa_add_bond(acc_hi, W, ones, (unsigned int)(hu >> 32), ah);
        }
        int a = ah;
        for (int base = pstart; base < pend; base += MSA_WEIGHTED_TILE) {
            int nb[MSA_WEIGHTED_TILE];
            int jj[MSA_WEIGHTED_TILE];
            #pragma unroll
            for (int q = 0; q < MSA_WEIGHTED_TILE; ++q) {
                const int p = base + q;
                const bool has = p < pend;
                nb[q] = has ? __ldg(&csr_col_ind[p]) : var;
                jj[q] = has ? (int)__ldg(&my_J[p]) : 0;
            }
            #pragma unroll
            for (int q = 0; q < MSA_WEIGHTED_TILE; ++q) {
                const int jv = jj[q];
                const int aj = abs(jv);
                a += aj;
                const u64 su = (st.at(nb[q], ww) >> shift) ^ bi ^ (jv < 0 ? ~0ull : 0ull);
                msa_add_bond(acc_lo, W, ones, (unsigned int)su, aj);
                if (lanes > 32) {
                    msa_add_bond(acc_hi, W, ones, (unsigned int)(su >> 32), aj);
                }
            }
        }
        const int nl0 = min(lanes, 32);
        const unsigned int ok0 = MSA_RUNG_TABLE
            ? msa_decide(acc_lo, W, nl0, a, draw0, draw1, true, MSA_RUNG_ARGS)
            : msa_decide(acc_lo, W, nl0, a, draw0, draw1, false, MSA_RUNG_ARGS);
        u64 accept = (u64)ok0;
        if (lanes > 32) {
            const int nl1 = lanes - 32;
            const unsigned int ok1 = MSA_RUNG_TABLE
                ? msa_decide(acc_hi, W, nl1, a, draw0, draw1, true, MSA_RUNG_ARGS)
                : msa_decide(acc_hi, W, nl1, a, draw0, draw1, false, MSA_RUNG_ARGS);
            accept |= (u64)ok1 << 32;
        }
        return accept;
    }

    int a = ah;
    u64 accept = 0ull;
    for (int half = 0; half * 32 < lanes; ++half) {
        unsigned int acc[W];
        #pragma unroll
        for (int r = 0; r < W; ++r) {
            acc[r] = 0u;
        }
        msa_add_bond(acc, W, ones, (unsigned int)(hu >> (32 * half)), ah);
        for (int base = pstart; base < pend; base += MSA_WEIGHTED_TILE) {
            int nb[MSA_WEIGHTED_TILE];
            int jj[MSA_WEIGHTED_TILE];
            #pragma unroll
            for (int q = 0; q < MSA_WEIGHTED_TILE; ++q) {
                const int p = base + q;
                const bool has = p < pend;
                nb[q] = has ? __ldg(&csr_col_ind[p]) : var;
                jj[q] = has ? (int)__ldg(&my_J[p]) : 0;
            }
            #pragma unroll
            for (int q = 0; q < MSA_WEIGHTED_TILE; ++q) {
                const int jv = jj[q];
                const int aj = abs(jv);
                if (half == 0) {
                    a += aj;
                }
                const u64 su = (st.at(nb[q], ww) >> shift) ^ bi ^ (jv < 0 ? ~0ull : 0ull);
                msa_add_bond(acc, W, ones, (unsigned int)(su >> (32 * half)), aj);
            }
        }
        const int nl = min(lanes - 32 * half, 32);
        const unsigned int ok = MSA_RUNG_TABLE
            ? msa_decide(acc, W, nl, a, draw0, draw1, true, MSA_RUNG_ARGS)
            : msa_decide(acc, W, nl, a, draw0, draw1, false, MSA_RUNG_ARGS);
        accept |= (u64)ok << (32 * half);
    }
    return accept;
}
#elif defined(QUIP_MSA_COEF_F32)
// Real-coefficient Metropolis test for one lane whose flip costs 2 * g.
__device__ __forceinline__ unsigned int msa_lane_ok_f32(
    float g, u64 d, int slot, float beta
) {
    const float u = ((float)((d >> (32 * slot + 9)) & 0x7fffffull) + 0.5f) * 1.1920929e-7f;
    const float p = (g == 0.0f) ? MSA_ZERO_ACCEPT * 1.52587890625e-5f : __expf(-beta * (2.0f * g));
    return (unsigned int)(g < 0.0f) | (unsigned int)(u < p);
}

// Byte-mode flip mask for real-coefficient sparse spins. Processes `lanes`
// (8, 16, 32, or 64) in register groups of MSA_F32_GROUP floats, streaming
// neighbours in 4-entry tiles so each neighbour is read once per group.
#define MSA_F32_GROUP 32
#define MSA_WEIGHTED_TILE 4

template <bool SPILL>
__device__ __forceinline__ u64 msa_flips_f32(
    const SpinStore<SPILL>& st, int ww, int shift, int lanes, u64 bi, float h,
    const int* __restrict__ csr_col_ind, const msa_coef_t* __restrict__ my_J,
    int pstart, int pend, int var, u64 &draw0, u64 &draw1, float beta
) {
    u64 accept = 0ull;
    for (int l0 = 0; l0 < lanes; l0 += MSA_F32_GROUP) {
        float acc[MSA_F32_GROUP];
        #pragma unroll
        for (int l = 0; l < MSA_F32_GROUP; ++l) {
            acc[l] = h;
        }
        const int gshift = shift + l0;
        for (int base = pstart; base < pend; base += MSA_WEIGHTED_TILE) {
            int nb[MSA_WEIGHTED_TILE];
            float jj[MSA_WEIGHTED_TILE];
            #pragma unroll
            for (int q = 0; q < MSA_WEIGHTED_TILE; ++q) {
                const int p = base + q;
                const bool has = p < pend;
                nb[q] = has ? __ldg(&csr_col_ind[p]) : var;
                jj[q] = has ? __ldg(&my_J[p]) : 0.0f;
            }
            #pragma unroll
            for (int q = 0; q < MSA_WEIGHTED_TILE; ++q) {
                const unsigned int sw = (unsigned int)(st.at(nb[q], ww) >> gshift);
                const float jv = jj[q];
                #pragma unroll
                for (int l = 0; l < MSA_F32_GROUP; ++l) {
                    acc[l] += ((sw >> l) & 1u) ? -jv : jv;
                }
            }
        }
        const int ng = min(lanes - l0, MSA_F32_GROUP);
        for (int l = 0; l < ng; l += 2) {
            const u64 d = lane_draw(draw0, draw1);
            const unsigned int mine0 = (unsigned int)((bi >> (l0 + l)) & 1ull);
            const unsigned int ok0 = msa_lane_ok_f32(mine0 ? acc[l] : -acc[l], d, 0, beta);
            accept |= (u64)ok0 << (l0 + l);
            if (l + 1 < ng) {
                const unsigned int mine1 = (unsigned int)((bi >> (l0 + l + 1)) & 1ull);
                const unsigned int ok1 = msa_lane_ok_f32(mine1 ? acc[l + 1] : -acc[l + 1], d, 1, beta);
                accept |= (u64)ok1 << (l0 + l + 1);
            }
        }
    }
    return accept;
}
#endif

#ifndef QUIP_MSA_WEIGHTED
// Most random words one bit-sliced Bernoulli mask reads. A lane still open
// after them is rejected, a bias of at most 2^-32 for each test.
#define MSA_BERNOULLI_BITS 32

// Two xoshiro128++ streams of one thread for the unit path's draws.
struct MsaStreams {
    u64 a0, a1, b0, b1;
};

// Acceptance cut of a flip that costs m: exp(-2 beta m) in u64 fixed point.
__device__ __forceinline__ u64 accept_cut(float beta, int m) {
    const double p = exp(-2.0 * (double)beta * (double)m);
    return (p >= 1.0) ? ~0ull : (u64)(p * 18446744073709551616.0);
}

// True on every thread of the warp while any of them holds `x`. Loops that
// test it run in step across the warp: a thread whose lanes are settled draws
// words it discards, so every lane still decides on its own draws. Lockstep
// loops beat divergent ones by about 40% at full load (QUI-2590).
__device__ __forceinline__ bool warp_any(bool x) {
    return __any_sync(__activemask(), x);
}

// One bit of the comparison of each open lane's uniform with p, from bit b
// of p and one random word r: a lane whose bit of r is below the bit of p is
// below p, a lane above it is not, and an equal lane stays open.
__device__ __forceinline__ void compare_bit(u64 p, int b, u64 r, u64 &below, u64 &open) {
    if ((p >> b) & 1ull) {
        below |= open & ~r;
        open &= r;
    } else {
        open &= ~r;
    }
}

// Lanes of `care` whose own uniform falls below p / 2^64. Each lane compares
// a uniform of its own with p bit by bit from the top bit, and each random
// word settles about half of the lanes still open. Two streams give the two
// words of a step, so their generator steps overlap. Lanes outside `care` are
// zero. The branch on the bits of p is the same for every thread of a rung.
__device__ __forceinline__ u64 bernoulli_lanes(u64 p, u64 care, MsaStreams &rs) {
    if (p == ~0ull) {
        return care;
    }
    if (p == 0ull) {
        return 0ull;
    }
    u64 below = 0ull;
    u64 open = care;
    for (int b = 63; b > 63 - MSA_BERNOULLI_BITS && warp_any(open != 0ull); b -= 2) {
        const u64 r0 = lane_draw(rs.a0, rs.a1);
        const u64 r1 = lane_draw(rs.b0, rs.b1);
        compare_bit(p, b, r0, below, open);
        compare_bit(p, b - 1, r1, below, open);
    }
    return below;
}

// MANDATORY: every lane draws for itself. Lanes that share a draw make the
// same move in the same state, so replicas merge and a job returns a few
// distinct reads (QUI-2590; tests/rng_streams_gpu.rs).
//
// Lanes that flip. `planes` holds the satisfied count L of each lane and d
// is the bond count, field included. A flip costs c = 2L - d steps of
// 2 beta: lanes with c <= 0 flip, and a lane with c > 0 flips with
// probability q^c, q = exp(-2 beta), that is after c Bernoulli(q) successes
// in a row. The costs of one spin step by two, so after the first step each
// step takes one Bernoulli(q^2) mask. The walk stops when no lane of the warp
// is left.
__device__ __forceinline__ u64 metropolis_lanes(
    const u64* planes, int d, u64 q1, u64 q2, MsaStreams &rs) {
    const int half = d >> 1;
    u64 settled = le_constant(planes, half);
    u64 accept = settled;
    u64 alive = ~settled;
    if (!warp_any(alive != 0ull)) {
        return accept;
    }
    // First step: c = 1 for an odd d, c = 2 for an even d.
    alive = bernoulli_lanes((d & 1) ? q1 : q2, alive, rs);
    for (int j = 1; warp_any(alive != 0ull); ++j) {
        // le_constant admits every lane once half + j reaches d.
        const u64 upto = le_constant(planes, half + j);
        accept |= upto & ~settled & alive;
        alive &= ~upto;
        settled = upto;
        alive = bernoulli_lanes(q2, alive, rs);
    }
    return accept;
}
#endif

#ifndef QUIP_MSA_WEIGHTED
// Satisfied-bond count of spin `var` across the 64 lanes of word `w`, into
// MSA_PLANES bit planes, and the bond count d (field included). The field
// rides in the first pass's 21st input; later passes leave it zero.
template <bool SPILL>
__device__ __forceinline__ int count_satisfied(
    const MsaModel& mdl, const SpinStore<SPILL>& st,
    u64 bi, int w, int pstart, int pend, int h, u64* planes) {
    int d = 0;
    bool first = true;
    for (int base = pstart; first || base < pend; base += MSA_CHUNK) {
        int nb[MSA_CHUNK];
        int jj[MSA_CHUNK];
        #pragma unroll
        for (int q = 0; q < MSA_CHUNK; ++q) {
            int p = base + q;
            bool ok = p < pend;
            nb[q] = ok ? __ldg(&mdl.csr_col_ind[p]) : 0;
            jj[q] = ok ? (int)__ldg(&mdl.J[p]) : 0;
        }
        u64 x[MSA_CHUNK + 1];
        #pragma unroll
        for (int q = 0; q < MSA_CHUNK; ++q) {
            int J = jj[q];
            u64 sj = st.at(nb[q], w);
            u64 l = ((J < 0) ? ~0ull : 0ull) ^ bi ^ sj;
            x[q] = (J != 0) ? l : 0ull;
            d += (J != 0);
        }
        if (first) {
            x[MSA_CHUNK] = (h != 0) ? ((h < 0) ? ~bi : bi) : 0ull;
            d += (h != 0);
            popcount21(x, planes);
            first = false;
        } else {
            x[MSA_CHUNK] = 0ull;
            u64 part[MSA_PLANES];
            popcount21(x, part);
            add_planes(planes, part);
        }
    }
    return d;
}

// Wide bit-plane helpers for spins with degree > MSA_MAX_DEG.
// Isolated in a __noinline__ helper so their 25-plane registers never bloat
// the fast <= 62 degree path.
__device__ __forceinline__ void add_planes_wide(u64* acc, const u64* add5) {
    u64 carry = 0ull;
    #pragma unroll
    for (int k = 0; k < MSA_WIDE_PLANES; ++k) {
        const u64 a = acc[k];
        const u64 b = (k < 5) ? add5[k] : 0ull;
        const u64 t = a ^ b;
        acc[k] = t ^ carry;
        carry = (a & b) | (t & carry);
    }
}

__device__ __forceinline__ u64 le_constant_wide(const u64* planes, int limit) {
    const int bound = limit + 1;
    if (bound >= (1 << MSA_WIDE_PLANES)) {
        return ~0ull;
    }
    u64 ge = ~0ull;
    #pragma unroll
    for (int k = 0; k < MSA_WIDE_PLANES; ++k) {
        const u64 set = 0ull - (u64)((bound >> k) & 1);
        const u64 p = planes[k];
        const u64 both = p & ge;
        const u64 either = p ^ ge;
        ge = both | (either & ~set);
    }
    return ~ge;
}

__device__ __forceinline__ void add_const_wide(u64* dst, const u64* src, int c) {
    u64 carry = 0ull;
    #pragma unroll
    for (int k = 0; k < MSA_WIDE_PLANES; ++k) {
        const u64 a = src[k];
        const u64 b = 0ull - (u64)((c >> k) & 1);
        const u64 t = a ^ b;
        dst[k] = t ^ carry;
        carry = (a & b) | (t & carry);
    }
}

__device__ __forceinline__ u64 le_planes_wide(const u64* a, const u64* b) {
    u64 le = ~0ull;
    #pragma unroll
    for (int k = 0; k < MSA_WIDE_PLANES; ++k) {
        const u64 ak = a[k];
        const u64 bk = b[k];
        le = (~ak & bk) | (~(ak ^ bk) & le);
    }
    return le;
}

// Exact O(log d) bit-sliced Metropolis for wide-degree unit spins.
// cut[0..23] holds p_bit[b] = q^(2^(b+1)) / (1 + q^(2^(b+1))) and
// cut[24..48] holds p_ov[B] = (q^2)^(2^B), precomputed once per beta rung.
template <bool SPILL>
__device__ __noinline__ u64 unit_accept_wide(
    const MsaModel& mdl, const SpinStore<SPILL>& st,
    u64 bi, int w, int pstart, int pend, int h,
    u64 q1, u64 q2, const u64* cut, MsaStreams& rs
) {
    u64 planes[MSA_WIDE_PLANES];
    #pragma unroll
    for (int k = 0; k < MSA_WIDE_PLANES; ++k) {
        planes[k] = 0ull;
    }
    int d = 0;
    bool first_chunk = true;
    for (int base = pstart; first_chunk || base < pend; base += MSA_CHUNK) {
        int nb[MSA_CHUNK];
        int jj[MSA_CHUNK];
        #pragma unroll
        for (int q = 0; q < MSA_CHUNK; ++q) {
            const int p = base + q;
            const bool ok = p < pend;
            nb[q] = ok ? __ldg(&mdl.csr_col_ind[p]) : 0;
            jj[q] = ok ? (int)__ldg(&mdl.J[p]) : 0;
        }
        u64 x[MSA_CHUNK + 1];
        #pragma unroll
        for (int q = 0; q < MSA_CHUNK; ++q) {
            const int J = jj[q];
            const u64 sj = st.at(nb[q], w);
            const u64 l = ((J < 0) ? ~0ull : 0ull) ^ bi ^ sj;
            x[q] = (J != 0) ? l : 0ull;
            d += (J != 0);
        }
        if (first_chunk) {
            x[MSA_CHUNK] = (h != 0) ? ((h < 0) ? ~bi : bi) : 0ull;
            d += (h != 0);
            first_chunk = false;
        } else {
            x[MSA_CHUNK] = 0ull;
        }
        u64 part[MSA_PLANES];
        popcount21(x, part);
        add_planes_wide(planes, part);
    }

    const int half = d >> 1;
    const u64 settled = le_constant_wide(planes, half);
    const u64 alive = ~settled;
    if (!warp_any(alive != 0ull)) {
        return settled;
    }
    const u64 first = bernoulli_lanes((d & 1) ? q1 : q2, alive, rs);
    const int max_k = d - half - 1;
    const int B = (max_k > 0) ? (32 - __clz((unsigned int)max_k)) : 0;
    const u64 overflow = (B > 0) ? bernoulli_lanes(cut[MSA_WIDE_BITS + B], first, rs) : 0ull;
    const u64 care = first & ~overflow;
    if (!warp_any(care != 0ull)) {
        return settled | overflow;
    }

    u64 g_planes[MSA_WIDE_PLANES];
    #pragma unroll
    for (int k = 0; k < MSA_WIDE_PLANES; ++k) {
        g_planes[k] = 0ull;
    }
    for (int b = 0; b < MSA_WIDE_BITS && warp_any(b < B && care != 0ull); ++b) {
        const u64 pb = cut[b];
        if (pb == 0ull) {
            break;
        }
        g_planes[b] = bernoulli_lanes(pb, (b < B) ? care : 0ull, rs);
    }
    u64 thresh[MSA_WIDE_PLANES];
    add_const_wide(thresh, g_planes, half + 1);
    return settled | overflow | (care & le_planes_wide(planes, thresh));
}
#else
// Metropolis test of one dense weighted replica lane with its own draw.
// Accepts flat moves (g == 0) unconditionally because dense MSA updates nodes
// sequentially with sit_out_node rather than in simultaneous colour classes.
__device__ __forceinline__ bool dense_weighted_ok(
    msa_field_t field, unsigned int mine, u64 draw,
#ifdef QUIP_MSA_LANE_I32
    bool table, MSA_RUNG_PARAMS
#else
    float beta
#endif
) {
    const msa_field_t g = mine ? field : -field;
#ifdef QUIP_MSA_LANE_I32
    if (g <= 0) {
        return true;
    }
    const unsigned int k = (unsigned int)(draw & NEGLOG_MASK);
    if (table) {
        return k < (unsigned int)kt[min((unsigned int)g, kt_last)];
    }
    const int de = 2 * g;
    return de <= rung_cut && (long long)de * rung_beta < __ldg(&neglog_table[k]);
#else
    if (g <= (msa_field_t)0) {
        return true;
    }
    // 23 bits keep k + 0.5f exact, so u never reaches 1.0f.
    const float u = ((float)(draw >> 41) + 0.5f) * 1.1920929e-7f;
    return u < __expf(-beta * (float)(2 * g));
#endif
}
#endif

// Anneal one model and pack its reads. Returns true when the host aborted the
// model (EXIT_ABORT); the caller then never publishes the slot. `cut`, `row`
// and `s_abort` are the block's shared scratch.
// WIDE == false strips all wide-degree unit code at compile time so the
// deg <= 62 mining kernel keeps its exact register count and zero stack frame.
template <bool SPILL, bool WIDE = false>
__device__ __forceinline__ bool anneal_model(
    const MsaModel& mdl, const SpinStore<SPILL>& st,
    u64* cut, unsigned char* row, int* s_abort, u64 draw0, u64 draw1) {
    const int tid = threadIdx.x;
    const int words = mdl.words;
    // `words` is a power of two (1..=16), so the word index is a mask.
#ifndef QUIP_MSA_WEIGHTED
    const int w = tid & (words - 1);
    const int g = tid / words;
    const int gstride = blockDim.x / words;
    // The thread's stream plus a second one, seeded from the first stream's
    // words, so the two words of a Bernoulli step come from independent
    // generators. The initial state below advances only the first.
    MsaStreams rs;
    stream_seed(draw1 ^ 0xA5A5A5A55A5A5A5Aull, rs.b0, rs.b1);
#else
    const int word_shift = 31 - __clz(words);
#ifdef QUIP_MSA_PACKED
#ifdef QUIP_MSA_LANE_I32
    const long long* neglog_table = mdl.neglog_table;
    unsigned short* kt = (unsigned short*)cut;
    // A threshold fits 16 bits when 2 * beta reaches the last table entry.
    const long long kt_min_beta = (__ldg(&neglog_table[NEGLOG_MASK]) + 1) / 2;
#endif
    // Largest |h| + sum |J| of a spin. It bounds every flip cost, so it sets
    // the lane width and the length of the threshold table.
    int* fmax_shared = (int*)cut;
    if (tid == 0) {
        *fmax_shared = 0;
    }
    int fmax = 0;
    for (int i = tid; i < mdl.N; i += blockDim.x) {
        int a = abs((int)__ldg(&mdl.h[i]));
        const int pend = __ldg(&mdl.csr_row_ptr[i + 1]);
        for (int p = __ldg(&mdl.csr_row_ptr[i]); p < pend; ++p) {
            a += abs((int)__ldg(&mdl.J[p]));
        }
        fmax = max(fmax, a);
    }
#endif
#endif
    const int total = mdl.N * words;
    const int packed_size = (mdl.N + 7) / 8;

    // Random initial state: every replica of every spin. Index i is spin
    // i / words, word i % words: the order the all-shared kernel wrote.
    for (int i = tid; i < total; i += blockDim.x) {
        st.at(i / words, i & (words - 1)) = lane_draw(draw0, draw1);
    }
#ifndef QUIP_MSA_WEIGHTED
    rs.a0 = draw0;
    rs.a1 = draw1;
#endif
    __syncthreads();
#ifdef QUIP_MSA_PACKED
    atomicMax(fmax_shared, fmax);
    __syncthreads();
    fmax = *fmax_shared;
#endif

    bool aborted = false;
    unsigned int sweep_step = 0u;
    for (int beta_idx = 0; beta_idx < mdl.num_betas && !aborted; ++beta_idx) {
        float beta = __ldg(&mdl.beta_schedule[beta_idx]);
#ifndef QUIP_MSA_WEIGHTED
        // Acceptance of one and two steps of cost at this rung, plus the
        // binary-decomposed geometric bit probabilities for wide-degree spins
        // in the unused cut[0..48] shared scratch (compiled only for WIDE).
        const u64 q1 = accept_cut(beta, 1);
        const u64 q2 = accept_cut(beta, 2);
        if (WIDE) {
            if (tid < MSA_WIDE_BITS) {
                const double x = ldexp(-4.0 * (double)beta, tid);
                if (x < -45.0) {
                    cut[tid] = 0ull;
                } else {
                    const double rb = exp(x);
                    const double p = rb / (1.0 + rb);
                    cut[tid] = (u64)(p * 18446744073709551616.0);
                }
            }
            if (tid <= MSA_WIDE_BITS) {
                const double ox = ldexp(-4.0 * (double)beta, tid);
                if (ox >= 0.0) {
                    cut[MSA_WIDE_BITS + tid] = ~0ull;
                } else if (ox < -45.0) {
                    cut[MSA_WIDE_BITS + tid] = 0ull;
                } else {
                    const double p = exp(ox);
                    cut[MSA_WIDE_BITS + tid] =
                        (p >= 1.0) ? ~0ull : (u64)(p * 18446744073709551616.0);
                }
            }
            __syncthreads();
        }
#endif
#ifdef QUIP_MSA_LANE_I32
        const long long rung_beta = __ldg(&mdl.beta_fixed[beta_idx]);
        const int rung_cut = __ldg(&mdl.delta_cut[beta_idx]);
#endif
#if defined(QUIP_MSA_PACKED) && defined(QUIP_MSA_LANE_I32)
        // MSA_ZERO_ACCEPT for g = 0, thresholds for g = 1..=g_lim, then a
        // zero, which every cost past the cut reads. kt_last is zero when the
        // rung gets no table: the range does not fit, or a threshold needs
        // 17 bits.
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

        for (int sweep = 0; sweep < mdl.sweeps_per_beta; ++sweep) {
            // Abort-on-cancel, decided through shared memory so every thread
            // leaves at the same sweep (the loop body has barriers).
            if ((sweep_step++ & 7u) == 0u) {
                if (tid == 0) {
                    *s_abort = (*mdl.exit_flag == EXIT_ABORT);
                }
                __syncthreads();
                if (*s_abort) {
                    aborted = true;
                    break;
                }
            }
#ifndef QUIP_MSA_WEIGHTED
            const u64 sweep_hash = splitmix64(
                mdl.slot_seed ^ ((u64)beta_idx << 20) ^ (u64)sweep);
            // The last sweep of the anneal leaves no node out, so every node
            // is settled at the coldest rung.
            const bool last_sweep =
                beta_idx == mdl.num_betas - 1 && sweep == mdl.sweeps_per_beta - 1;
            const int skip = last_sweep
                ? MSA_NO_SIT_OUT
                : sit_out_node(sweep_hash, w, mdl.N);
#endif

            for (int c = 0; c < mdl.num_colors; ++c) {
#ifdef QUIP_MSA_WEIGHTED
                const int start = __ldg(&mdl.color_starts[c]);
                const int cnt = __ldg(&mdl.color_counts[c]);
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
                        const int var = __ldg(&mdl.color_nodes[start + (wi >> word_shift)]);
                        unsigned int* own = (unsigned int*)&st.at(var, ww) + half;
                        const unsigned int mine = (*own >> l32) & 1u;
                        msa_field_t field = (msa_field_t)__ldg(&mdl.h[var]);
                        const int pend = __ldg(&mdl.csr_row_ptr[var + 1]);
                        for (int p = __ldg(&mdl.csr_row_ptr[var]); p < pend; ++p) {
                            const msa_field_t J = (msa_field_t)__ldg(&mdl.J[p]);
                            // This warp's half of the neighbour's
                            // word, so no warp reads what another
                            // writes. Spin bit 1 is -1.
                            const unsigned int sj = ((const unsigned int*)&st.at(
                            __ldg(&mdl.csr_col_ind[p]), ww))[half] >> l32;
                            field += (sj & 1u) ? -J : J;
                        }
                        // One draw word for each thread: it uses the
                        // top slot.
                        const u64 d = lane_draw(draw0, draw1);
#ifdef QUIP_MSA_PACKED
                        const bool ok = msa_lane_ok(
                            mine ? field : -field, d, MSA_DRAW_LANES - 1,
                            MSA_RUNG_TABLE, MSA_RUNG_ARGS) != 0u;
#else
                        const bool ok = msa_lane_ok_f32(
                            mine ? field : -field, d, MSA_DRAW_LANES - 1, beta) != 0u;
#endif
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
                        const int var = __ldg(&mdl.color_nodes[start + (wi >> word_shift)]);
                        const int shift = chunk * lanes;
                        const msa_field_t h = (msa_field_t)__ldg(&mdl.h[var]);
                        const int pstart = __ldg(&mdl.csr_row_ptr[var]);
                        const int pend = __ldg(&mdl.csr_row_ptr[var + 1]);
                        // Other threads write the other bytes of this
                        // word, so read and write only these.
                        unsigned char* own = (unsigned char*)&st.at(var, ww) + chunk * bytes;
                        u64 bi = 0ull;
                        if (bytes == 8) {
                            bi = st.at(var, ww);
                        } else {
                            for (int b = 0; b < bytes; ++b) {
                                bi |= (u64)own[b] << (8 * b);
                            }
                        }
                        u64 accept;
#ifdef QUIP_MSA_PACKED
                        // The lane width that holds the largest field.
                        if (fmax < 256) {
                            accept = msa_flips<SPILL, 8>(st, ww, shift, lanes, bi, h,
                            mdl.csr_col_ind, mdl.J, pstart, pend, var, draw0, draw1,
                            MSA_RUNG_ARGS);
                        } else if (fmax < 65536) {
                            accept = msa_flips<SPILL, 16>(st, ww, shift, lanes, bi, h,
                            mdl.csr_col_ind, mdl.J, pstart, pend, var, draw0, draw1,
                            MSA_RUNG_ARGS);
                        } else {
                            accept = msa_flips<SPILL, 32>(st, ww, shift, lanes, bi, h,
                            mdl.csr_col_ind, mdl.J, pstart, pend, var, draw0, draw1,
                            MSA_RUNG_ARGS);
                        }
#else
                        accept = msa_flips_f32<SPILL>(st, ww, shift, lanes, bi, h,
                            mdl.csr_col_ind, mdl.J, pstart, pend, var, draw0, draw1, beta);
#endif
                        const u64 next = bi ^ accept;
                        if (bytes == 8) {
                            st.at(var, ww) = next;
                        } else {
                            for (int b = 0; b < bytes; ++b) {
                                own[b] = (unsigned char)(next >> (8 * b));
                            }
                        }
                    }
                }
#else
                int start = __ldg(&mdl.color_starts[c]);
                int cnt = __ldg(&mdl.color_counts[c]);
                for (int k = g; k < cnt; k += gstride) {
                    int var = __ldg(&mdl.color_nodes[start + k]);
                    if (var == skip) {
                        continue;
                    }
                    int pstart = __ldg(&mdl.csr_row_ptr[var]);
                    int pend = __ldg(&mdl.csr_row_ptr[var + 1]);
                    msa_field_t h = __ldg(&mdl.h[var]);

                    u64 bi = st.at(var, w);
                    if (!WIDE || pend - pstart <= MSA_MAX_DEG) {
                        u64 planes[MSA_PLANES];
                        int d = count_satisfied(mdl, st, bi, w, pstart, pend, h, planes);
                        st.at(var, w) = bi ^ metropolis_lanes(planes, d, q1, q2, rs);
                    } else {
                        st.at(var, w) = bi ^ unit_accept_wide(
                            mdl, st, bi, w, pstart, pend, h, q1, q2, cut, rs);
                    }
                }
#endif
                __syncthreads();
            }
        }
    }

    // Pack replicas 0..num_reads-1 (bit 1 == spin -1, as sa.cu does).
    // Skipped for an aborted model: the host never reads a slot it did not
    // see COMPLETE.
    if (!aborted) {
        for (int r = tid; r < mdl.num_reads; r += blockDim.x) {
            int rw = r >> 6;
            if (rw >= words) rw = words - 1;
            int lane = r & 63;
            signed char* out = &mdl.samples[(long long)r * mdl.max_packed_size];
            for (int b = 0; b < packed_size; ++b) {
                unsigned int byte = 0;
                int base = b * 8;
                #pragma unroll
                for (int bit = 0; bit < 8; ++bit) {
                    int var = base + bit;
                    if (var < mdl.N) {
                        byte |= (unsigned int)((st.at(var, rw) >> lane) & 1ull) << bit;
                    }
                }
                out[b] = (signed char)byte;
            }
            // The host rescores from spins; the kernel tracks no energy.
            mdl.energies[r] = 0;
        }
    }
    return aborted;
}

// ==============================================================================
// KERNEL: Self-feeding persistent multi-spin SA with 3-slot rotating buffers
// ==============================================================================
// Each nonce owns 1 block = 1 SM. Thread 0 manages slot transitions via
// atomicCAS. No inter-block sync needed.
//
// Dynamic shared memory layout (bytes): k_shared * words u64 of spin state,
// then MSA_MAX_FIELD + 1 u64 and MSA_ROW bytes of scratch for the packed
// path's threshold table. The host computes the total (capacity::msa_shared_bytes
// at k_shared) and passes it as the launch's shared_mem_bytes. spill_state
// holds (N - k_shared) * words u64 per nonce, nonce-major.

template <bool WIDE>
__device__ __forceinline__ void run_msa_self_feeding(
    const int* __restrict__ csr_row_ptr,
    const int* __restrict__ csr_col_ind,
    const int* __restrict__ color_starts,
    const int* __restrict__ color_counts,
    const int* __restrict__ color_nodes,
    int num_colors,
    const msa_coef_t* __restrict__ slot_J_vals,
    const msa_coef_t* __restrict__ slot_h_vals,
    signed char* slot_samples,
    int* slot_energies,
    const float* __restrict__ beta_schedule, // [slot_idx][num_betas]
    int num_betas,
    int sweeps_per_beta,
    volatile int* nonce_ctrl,
    int num_nonces,
    int num_reads,
    int N,
    int nnz,
    int max_packed_size,
    unsigned int base_seed,
    int words,
    u64* spill_state,
    int k_shared,
    u64* smem,
    int* s_active_slot,
    int* s_abort
#ifdef QUIP_MSA_LANE_I32
    , const long long* __restrict__ beta_fixed // [slot_idx][num_betas]
    , const int* __restrict__ delta_cut // [slot_idx][num_betas]
    , const long long* __restrict__ neglog_table
#endif
) {
    u64* state = smem;                                             // k_shared * words
    u64* cut = smem + (size_t)k_shared * (size_t)words;            // MSA_MAX_FIELD + 1
    unsigned char* row = (unsigned char*)(cut + (MSA_MAX_FIELD + 1));  // MSA_ROW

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
        *s_active_slot = active_slot;
    }
    __syncthreads();
    active_slot = *s_active_slot;
    if (active_slot < 0) return;

    u64* my_spill = spill_state
        + (size_t)nonce_id * (size_t)(N - (k_shared < N ? k_shared : N)) * (size_t)words;
    const SpinStore<false> all_shared = {state, my_spill, N, words};
    const SpinStore<true> split = {state, my_spill, k_shared, words};

    // === Model loop: process slots until none READY ===
    while (true) {
        int slot_idx = nonce_id * 3 + active_slot;
        MsaModel mdl;
        mdl.csr_row_ptr = csr_row_ptr;
        mdl.csr_col_ind = csr_col_ind;
        mdl.color_starts = color_starts;
        mdl.color_counts = color_counts;
        mdl.color_nodes = color_nodes;
        mdl.num_colors = num_colors;
        mdl.J = &slot_J_vals[(long long)slot_idx * nnz];
        mdl.h = &slot_h_vals[(long long)slot_idx * N];
        mdl.samples = &slot_samples[(long long)slot_idx * num_reads * max_packed_size];
        mdl.energies = &slot_energies[(long long)slot_idx * num_reads];
        mdl.beta_schedule = &beta_schedule[(long long)slot_idx * num_betas];
        mdl.num_betas = num_betas;
        mdl.sweeps_per_beta = sweeps_per_beta;
        mdl.exit_flag = &nonce_ctrl[ctrl_base + CTRL_EXIT_NOW];
        mdl.num_reads = num_reads;
        mdl.N = N;
        mdl.max_packed_size = max_packed_size;
        mdl.words = words;
        // RNG: one xoshiro128++ stream per thread, derived from the slot seed.
        mdl.slot_seed = splitmix64(
            ((u64)base_seed << 8) ^ (u64)(nonce_id * 3 + active_slot));
#ifdef QUIP_MSA_LANE_I32
        mdl.beta_fixed = &beta_fixed[(long long)slot_idx * num_betas];
        mdl.delta_cut = &delta_cut[(long long)slot_idx * num_betas];
        mdl.neglog_table = neglog_table;
#endif
        u64 draw0, draw1;
        stream_seed(mdl.slot_seed ^ ((u64)(tid + 1) * 0x9E3779B97F4A7C15ull), draw0, draw1);

        const bool aborted = (k_shared >= N)
            ? anneal_model<false, WIDE>(mdl, all_shared, cut, row, s_abort, draw0, draw1)
            : anneal_model<true, WIDE>(mdl, split, cut, row, s_abort, draw0, draw1);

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
                *s_active_slot = -1;
            } else {
                nonce_ctrl[ctrl_base + active_slot] = SLOT_COMPLETE;

                // Check exit flag
                if (nonce_ctrl[ctrl_base + CTRL_EXIT_NOW]) {
                    *s_active_slot = -1;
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
                    *s_active_slot = next_slot;
                }
            }
        }
        __syncthreads();
        active_slot = *s_active_slot;
        if (active_slot < 0) return;
    }
}

extern "C" __global__ void cuda_msa_self_feeding(
    const int* __restrict__ csr_row_ptr,
    const int* __restrict__ csr_col_ind,
    const int* __restrict__ color_starts,
    const int* __restrict__ color_counts,
    const int* __restrict__ color_nodes,
    int num_colors,
    const msa_coef_t* __restrict__ slot_J_vals,
    const msa_coef_t* __restrict__ slot_h_vals,
    signed char* slot_samples,
    int* slot_energies,
    const float* __restrict__ beta_schedule, // [slot_idx][num_betas]
    int num_betas,
    int sweeps_per_beta,
    volatile int* nonce_ctrl,
    int num_nonces,
    int num_reads,
    int N,
    int nnz,
    int max_packed_size,
    unsigned int base_seed,
    int words,
    u64* spill_state,
    int k_shared
#ifdef QUIP_MSA_LANE_I32
    , const long long* __restrict__ beta_fixed // [slot_idx][num_betas]
    , const int* __restrict__ delta_cut // [slot_idx][num_betas]
    , const long long* __restrict__ neglog_table
#endif
) {
    extern __shared__ u64 smem[];
    // Static members. capacity::MSA_STATIC_SHARED_BYTES (16) bounds their
    // size: the host refuses a loaded function that reports more.
    __shared__ int s_active_slot;
    __shared__ int s_abort;
    run_msa_self_feeding<false>(
        csr_row_ptr, csr_col_ind, color_starts, color_counts, color_nodes, num_colors,
        slot_J_vals, slot_h_vals, slot_samples, slot_energies, beta_schedule,
        num_betas, sweeps_per_beta, nonce_ctrl, num_nonces, num_reads, N, nnz,
        max_packed_size, base_seed, words, spill_state, k_shared,
        smem, &s_active_slot, &s_abort
#ifdef QUIP_MSA_LANE_I32
        , beta_fixed, delta_cut, neglog_table
#endif
    );
}

#ifndef QUIP_MSA_WEIGHTED
extern "C" __global__ void cuda_msa_wide_self_feeding(
    const int* __restrict__ csr_row_ptr,
    const int* __restrict__ csr_col_ind,
    const int* __restrict__ color_starts,
    const int* __restrict__ color_counts,
    const int* __restrict__ color_nodes,
    int num_colors,
    const msa_coef_t* __restrict__ slot_J_vals,
    const msa_coef_t* __restrict__ slot_h_vals,
    signed char* slot_samples,
    int* slot_energies,
    const float* __restrict__ beta_schedule, // [slot_idx][num_betas]
    int num_betas,
    int sweeps_per_beta,
    volatile int* nonce_ctrl,
    int num_nonces,
    int num_reads,
    int N,
    int nnz,
    int max_packed_size,
    unsigned int base_seed,
    int words,
    u64* spill_state,
    int k_shared
) {
    extern __shared__ u64 smem[];
    __shared__ int s_active_slot;
    __shared__ int s_abort;
    run_msa_self_feeding<true>(
        csr_row_ptr, csr_col_ind, color_starts, color_counts, color_nodes, num_colors,
        slot_J_vals, slot_h_vals, slot_samples, slot_energies, beta_schedule,
        num_betas, sweeps_per_beta, nonce_ctrl, num_nonces, num_reads, N, nnz,
        max_packed_size, base_seed, words, spill_state, k_shared,
        smem, &s_active_slot, &s_abort
    );
}
#endif

// Dense Binary and Weighted MSA: one 256-thread block per instance, three
// independent row-major coefficient matrices (one per slot). Keeping all three
// copies preserves overlapped uploads and the sparse slot/control protocol.
//
// Visit spins in fixed index order with sit_out_node. Spins retain the
// 64-replicas-per-u64 layout (power-of-two words in 1..=16, up to 1,024 reads)
// plus a transposed 32-nodes-per-u32 view contiguous along the replica axis.
// When replicas < 256 (64 or 128), all 256 threads cooperate across columns
// with stride = 256 / replicas and reduce through shared partial[256]. When
// replicas >= 256 (256, 512, or 1,024), each row/tile of J is read from DRAM
// once while each thread accumulates PASSES = replicas / 256 replicas in
// registers (templated on PASSES in {1, 2, 4} to avoid local-memory spills).
// Integer weighted builds also populate the per-rung kt[MSA_KT_LEN] table in
// dynamic shared memory. RNG state depends only on seed, slot, and thread.
#ifndef QUIP_MSA_WEIGHTED
template <int PASSES>
__device__ __forceinline__ void dense_binary_tile_step(
    int node, int N, int node_words, int replicas, int num_reads, int tid,
    int h_node, float beta,
    const unsigned int* row_signs, const unsigned int* row_present,
    unsigned int* by_replica, unsigned int* ballots,
    u64 &draw0, u64 &draw1
) {
    int fields[PASSES];
    #pragma unroll
    for (int p = 0; p < PASSES; ++p) {
        fields[p] = h_node;
    }
    for (int w = 0; w < node_words; ++w) {
        const unsigned int present = row_present[w];
        const unsigned int signs = row_signs[w];
        const int base_pop = __popc(present);
        const unsigned int* br = by_replica + (size_t)w * replicas + tid;
        #pragma unroll
        for (int p = 0; p < PASSES; ++p) {
            const unsigned int disagree = (br[p * 256] ^ signs) & present;
            fields[p] += base_pop - 2 * __popc(disagree);
        }
    }
    const size_t node_row = (size_t)(node >> 5) * replicas;
    const unsigned int node_bit = 1u << (node & 31);
    #pragma unroll
    for (int p = 0; p < PASSES; ++p) {
        const int rep = p * 256 + tid;
        const unsigned int cur = by_replica[node_row + rep];
        const int spin = (cur & node_bit) ? -1 : 1;
        const int delta = -2 * spin * fields[p];
        const float u = (float)((lane_draw(draw0, draw1) >> 40) + 1ull) * (1.0f / 16777216.0f);
        const bool flip = rep < num_reads && (delta <= 0 || u < __expf(-beta * (float)delta));
        if (flip) by_replica[node_row + rep] = cur ^ node_bit;
        const unsigned int mask = __ballot_sync(0xffffffffu, flip);
        if ((tid & 31) == 0) ballots[p * 8 + (tid >> 5)] = mask;
    }
}
#else
template <int PASSES>
__device__ __forceinline__ void dense_weighted_tile_step(
    int node, int N, int replicas, int num_reads, int tid,
    const msa_coef_t* __restrict__ J_row, msa_field_t h_node,
    msa_field_t* row, unsigned int* by_replica, unsigned int* ballots,
    u64 &draw0, u64 &draw1,
#ifdef QUIP_MSA_LANE_I32
    bool table, MSA_RUNG_PARAMS
#else
    float beta
#endif
) {
    msa_field_t fields[PASSES];
    #pragma unroll
    for (int p = 0; p < PASSES; ++p) {
        fields[p] = h_node;
    }
    for (int base = 0; base < N; base += 256) {
        const int j = base + tid;
        row[tid] = (j < N && j != node) ? (msa_field_t)__ldg(&J_row[j]) : (msa_field_t)0;
        __syncthreads();
        for (int offset = 0; offset < 256 && base + offset < N; offset += 32) {
            unsigned int spins[PASSES];
            const unsigned int* br =
                by_replica + (size_t)((base + offset) >> 5) * replicas + tid;
            #pragma unroll
            for (int p = 0; p < PASSES; ++p) {
                spins[p] = br[p * 256];
            }
            #pragma unroll
            for (int bit = 0; bit < 32; ++bit) {
                const msa_field_t coef = row[offset + bit];
                #pragma unroll
                for (int p = 0; p < PASSES; ++p) {
                    fields[p] += ((spins[p] >> bit) & 1u) ? -coef : coef;
                }
            }
        }
        __syncthreads();
    }
    const size_t node_row = (size_t)(node >> 5) * replicas;
    const unsigned int node_bit = 1u << (node & 31);
    #pragma unroll
    for (int p = 0; p < PASSES; ++p) {
        const int rep = p * 256 + tid;
        const unsigned int cur = by_replica[node_row + rep];
        const unsigned int mine = (cur & node_bit) ? 1u : 0u;
        const u64 d = lane_draw(draw0, draw1);
        const bool flip = rep < num_reads && dense_weighted_ok(
            fields[p], mine, d,
#ifdef QUIP_MSA_LANE_I32
            table, MSA_RUNG_ARGS
#else
            beta
#endif
        );
        if (flip) by_replica[node_row + rep] = cur ^ node_bit;
        const unsigned int mask = __ballot_sync(0xffffffffu, flip);
        if ((tid & 31) == 0) ballots[p * 8 + (tid >> 5)] = mask;
    }
}
#endif

extern "C" __global__ void cuda_msa_dense_self_feeding(
    const msa_coef_t* __restrict__ slot_J_vals,
    const msa_coef_t* __restrict__ slot_h_vals,
    signed char* slot_samples,
    int* slot_energies,
    const float* __restrict__ beta_schedule, // [slot_idx][num_betas]
    int num_betas,
    int sweeps_per_beta,
    volatile int* nonce_ctrl,
    int num_nonces,
    int num_reads,
    int N,
    int max_packed_size,
    unsigned int base_seed,
    int words,
    u64* spin_state,
    unsigned int* replica_spins
#ifdef QUIP_MSA_LANE_I32
    , const long long* __restrict__ beta_fixed // [slot_idx][num_betas]
    , const int* __restrict__ delta_cut // [slot_idx][num_betas]
    , const long long* __restrict__ neglog_table
#endif
) {
    extern __shared__ unsigned int dense_scratch[];
    const int node_words = (N + 31) / 32;
#ifndef QUIP_MSA_WEIGHTED
    unsigned int* row_signs = dense_scratch;
    unsigned int* row_present = row_signs + node_words;
    int* partial = (int*)(row_present + node_words); // 256 entries
    unsigned int* ballots = (unsigned int*)(partial + 256); // 32 entries
#else
    msa_field_t* row = (msa_field_t*)dense_scratch; // 256 entries (1,024 bytes)
    msa_field_t* partial = row + 256; // 256 entries (1,024 bytes)
    unsigned int* ballots = (unsigned int*)(partial + 256); // 32 entries (128 bytes)
#ifdef QUIP_MSA_LANE_I32
    unsigned short* kt = (unsigned short*)(ballots + 32); // MSA_KT_LEN entries
#endif
#endif
    __shared__ int s_active_slot;
    __shared__ int s_abort;
    const int tid = threadIdx.x;
    const int nonce = blockIdx.x;
    if (nonce >= num_nonces) return;
    const int ctrl_base = nonce * CTRL_STRIDE;
    const int replicas = words * 64;
    u64* state = spin_state + (size_t)nonce * N * words;
    unsigned int* by_replica = replica_spins + (size_t)nonce * node_words * replicas;
    int active_slot = -1;
    if (tid == 0) {
        while (true) {
            for (int s = 0; s < 3; ++s) {
                if (atomicCAS((int*)&nonce_ctrl[ctrl_base + s], SLOT_READY, SLOT_ACTIVE) == SLOT_READY) {
                    active_slot = s;
                    break;
                }
            }
            if (active_slot >= 0) {
                nonce_ctrl[ctrl_base + CTRL_ACTIVE_SLOT] = active_slot;
                __threadfence();
                break;
            }
            if (nonce_ctrl[ctrl_base + CTRL_EXIT_NOW]) break;
            __nanosleep(10000);
        }
        s_active_slot = active_slot;
    }
    __syncthreads();
    active_slot = s_active_slot;
    while (active_slot >= 0) {
        const int slot = nonce * 3 + active_slot;
        const msa_coef_t* J = slot_J_vals + (size_t)slot * N * N;
        const msa_coef_t* h = slot_h_vals + (size_t)slot * N;
        const u64 seed = splitmix64(((u64)base_seed << 8) ^ (u64)slot);
        u64 draw0, draw1;
        stream_seed(seed ^ ((u64)(tid + 1) * 0x9E3779B97F4A7C15ull), draw0, draw1);
        for (int i = tid; i < N * words; i += blockDim.x) {
            state[i] = splitmix64(seed ^ ((u64)(i / words) << 8) ^ (u64)(i % words));
        }
        if (tid == 0) s_abort = nonce_ctrl[ctrl_base + CTRL_EXIT_NOW] == EXIT_ABORT;
        __syncthreads();
        // Build the transposed view once across all replicas (up to 1,024).
        for (int w = 0; w < node_words && !s_abort; ++w) {
            if ((w & 63) == 63) {
                if (tid == 0) s_abort = nonce_ctrl[ctrl_base + CTRL_EXIT_NOW] == EXIT_ABORT;
                __syncthreads();
                if (s_abort) break;
            }
            for (int rep = tid; rep < replicas; rep += blockDim.x) {
                unsigned int bits = 0;
                const int rw = rep >> 6;
                const int rb = rep & 63;
                for (int bit = 0; bit < 32; ++bit) {
                    const int node = w * 32 + bit;
                    if (node < N) {
                        bits |= (unsigned int)((state[(size_t)node * words + rw] >> rb) & 1ull) << bit;
                    }
                }
                by_replica[(size_t)w * replicas + rep] = bits;
            }
        }
        __syncthreads();
#ifdef QUIP_MSA_LANE_I32
        int fmax = 0;
        if (!s_abort) {
            const int warp = tid >> 5;
            const int lane = tid & 31;
            const int warps = blockDim.x >> 5;
            for (int i = warp; i < N; i += warps) {
                int row_sum = 0;
                const msa_coef_t* Ji = J + (size_t)i * N;
                for (int j = lane; j < N; j += 32) {
                    if (j != i) row_sum += abs((int)__ldg(&Ji[j]));
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    row_sum += __shfl_down_sync(0xffffffffu, row_sum, off);
                }
                if (lane == 0) {
                    row_sum += abs((int)__ldg(&h[i]));
                    fmax = max(fmax, row_sum);
                }
            }
        }
        int* fmax_shared = (int*)ballots;
        if (tid == 0) *fmax_shared = 0;
        __syncthreads();
        if ((tid & 31) == 0) atomicMax(fmax_shared, fmax);
        __syncthreads();
        fmax = *fmax_shared;
        const long long kt_min_beta = (__ldg(&neglog_table[NEGLOG_MASK]) + 1) / 2;
#endif
        for (int beta_idx = 0; beta_idx < num_betas && !s_abort; ++beta_idx) {
#ifdef QUIP_MSA_LANE_I32
            const long long rung_beta = __ldg(&beta_fixed[(size_t)slot * num_betas + beta_idx]);
            const int rung_cut = __ldg(&delta_cut[(size_t)slot * num_betas + beta_idx]);
            const int g_lim = max(0, min(fmax, rung_cut >> 1));
            const unsigned int kt_last =
                (g_lim + 2 <= MSA_KT_LEN && rung_beta >= kt_min_beta)
                    ? (unsigned int)(g_lim + 1) : 0u;
            if (kt_last != 0u) {
                for (int g = tid; g <= g_lim + 1; g += blockDim.x) {
                    kt[g] = (g >= 1 && g <= g_lim)
                        ? (unsigned short)msa_threshold(2ll * g * rung_beta, neglog_table)
                        : (unsigned short)0;
                }
            }
            __syncthreads();
#else
            const float beta = __ldg(&beta_schedule[(size_t)slot * num_betas + beta_idx]);
#endif
            for (int sweep = 0; sweep < sweeps_per_beta && !s_abort; ++sweep) {
                // One node sits each sweep out for every replica; the last
                // sweep leaves none out. The dense kernel visits the nodes in
                // index order, like SA.
                const bool last_sweep = beta_idx == num_betas - 1 && sweep == sweeps_per_beta - 1;
                const int skip = last_sweep
                    ? MSA_NO_SIT_OUT
                    : sit_out_node(
                          splitmix64(seed ^ ((u64)beta_idx << 20) ^ (u64)sweep), 0, N);
                for (int node = 0; node < N; ++node) {
                    if ((node & 63) == 0) {
                        if (tid == 0) s_abort = nonce_ctrl[ctrl_base + CTRL_EXIT_NOW] == EXIT_ABORT;
                        __syncthreads();
                        if (s_abort) break;
                    }
                    if (node == skip) {
                        continue;
                    }
                    const msa_coef_t* J_row = J + (size_t)node * N;
#ifndef QUIP_MSA_WEIGHTED
                    // Every warp votes, including padding lanes in the last
                    // tile, so each ballot has its complete participation mask.
                    for (int base = 0; base < N; base += blockDim.x) {
                        const int j = base + tid;
                        const int coef = j < N && j != node ? (int)__ldg(&J_row[j]) : 0;
                        const unsigned int signs = __ballot_sync(0xffffffffu, coef < 0);
                        const unsigned int present = __ballot_sync(0xffffffffu, coef != 0);
                        if ((tid & 31) == 0 && j < N) {
                            row_signs[j >> 5] = signs;
                            row_present[j >> 5] = present;
                        }
                    }
                    __syncthreads();
                    const int h_node = (int)__ldg(&h[node]);
                    if (replicas < 256) {
                        int field = h_node;
                        if (node_words >= 32) {
                            // Cooperative column striping pays off once each
                            // thread has enough 32-spin chunks to amortise the
                            // reduction barrier.
                            const int stride = 256 / replicas;
                            const int rep = tid & (replicas - 1);
                            const int sub = tid / replicas;
                            int acc = 0;
                            for (int w = sub; w < node_words; w += stride) {
                                const unsigned int present = row_present[w];
                                const unsigned int disagree =
                                    (by_replica[(size_t)w * replicas + rep] ^ row_signs[w]) & present;
                                acc += __popc(present) - 2 * __popc(disagree);
                            }
                            partial[sub * replicas + rep] = acc;
                            __syncthreads();
                            if (tid < replicas) {
                                for (int s = 0; s < stride; ++s) {
                                    field += partial[s * replicas + tid];
                                }
                            }
                        } else if (tid < replicas) {
                            for (int w = 0; w < node_words; ++w) {
                                const unsigned int present = row_present[w];
                                const unsigned int disagree =
                                    (by_replica[(size_t)w * replicas + tid] ^ row_signs[w]) & present;
                                field += __popc(present) - 2 * __popc(disagree);
                            }
                        }
                        if (tid < replicas) {
                            const size_t node_row = (size_t)(node >> 5) * replicas;
                            const unsigned int node_bit = 1u << (node & 31);
                            const unsigned int cur = by_replica[node_row + tid];
                            const int spin = (cur & node_bit) ? -1 : 1;
                            const int delta = -2 * spin * field;
                            // Always advance once per spin, even on downhill moves.
                            const float u =
                                (float)((lane_draw(draw0, draw1) >> 40) + 1ull) * (1.0f / 16777216.0f);
                            const bool flip =
                                tid < num_reads && (delta <= 0 || u < __expf(-beta * (float)delta));
                            if (flip) by_replica[node_row + tid] = cur ^ node_bit;
                            const unsigned int mask = __ballot_sync(0xffffffffu, flip);
                            if ((tid & 31) == 0) ballots[tid >> 5] = mask;
                        }
                    } else if (replicas == 256) {
                        dense_binary_tile_step<1>(
                            node, N, node_words, replicas, num_reads, tid, h_node, beta,
                            row_signs, row_present, by_replica, ballots, draw0, draw1);
                    } else if (replicas == 512) {
                        dense_binary_tile_step<2>(
                            node, N, node_words, replicas, num_reads, tid, h_node, beta,
                            row_signs, row_present, by_replica, ballots, draw0, draw1);
                    } else {
                        dense_binary_tile_step<4>(
                            node, N, node_words, replicas, num_reads, tid, h_node, beta,
                            row_signs, row_present, by_replica, ballots, draw0, draw1);
                    }
#else
                    const msa_field_t h_node = (msa_field_t)__ldg(&h[node]);
                    if (replicas < 256) {
                        const int stride = 256 / replicas;
                        const int rep = tid & (replicas - 1);
                        const int sub = tid / replicas;
                        msa_field_t acc = (msa_field_t)0;
                        for (int base = 0; base < N; base += 256) {
                            const int j = base + tid;
                            row[tid] = (j < N && j != node)
                                ? (msa_field_t)__ldg(&J_row[j])
                                : (msa_field_t)0;
                            __syncthreads();
                            for (int c = sub; c < 8 && base + c * 32 < N; c += stride) {
                                const int offset = c * 32;
                                const unsigned int spins =
                                    by_replica[(size_t)((base + offset) >> 5) * replicas + rep];
                                #pragma unroll
                                for (int bit = 0; bit < 32; ++bit) {
                                    const msa_field_t coef = row[offset + bit];
                                    acc += ((spins >> bit) & 1u) ? -coef : coef;
                                }
                            }
                            __syncthreads();
                        }
                        partial[sub * replicas + rep] = acc;
                        __syncthreads();
                        if (tid < replicas) {
                            msa_field_t field = h_node;
                            for (int s = 0; s < stride; ++s) {
                                field += partial[s * replicas + tid];
                            }
                            const size_t node_row = (size_t)(node >> 5) * replicas;
                            const unsigned int node_bit = 1u << (node & 31);
                            const unsigned int cur = by_replica[node_row + tid];
                            const unsigned int mine = (cur & node_bit) ? 1u : 0u;
                            const u64 d = lane_draw(draw0, draw1);
                            const bool flip = tid < num_reads && dense_weighted_ok(
                                field, mine, d,
#ifdef QUIP_MSA_LANE_I32
                                MSA_RUNG_TABLE, MSA_RUNG_ARGS
#else
                                beta
#endif
                            );
                            if (flip) by_replica[node_row + tid] = cur ^ node_bit;
                            const unsigned int mask = __ballot_sync(0xffffffffu, flip);
                            if ((tid & 31) == 0) ballots[tid >> 5] = mask;
                        }
                    } else if (replicas == 256) {
                        dense_weighted_tile_step<1>(
                            node, N, replicas, num_reads, tid, J_row, h_node,
                            row, by_replica, ballots, draw0, draw1,
#ifdef QUIP_MSA_LANE_I32
                            MSA_RUNG_TABLE, MSA_RUNG_ARGS
#else
                            beta
#endif
                        );
                    } else if (replicas == 512) {
                        dense_weighted_tile_step<2>(
                            node, N, replicas, num_reads, tid, J_row, h_node,
                            row, by_replica, ballots, draw0, draw1,
#ifdef QUIP_MSA_LANE_I32
                            MSA_RUNG_TABLE, MSA_RUNG_ARGS
#else
                            beta
#endif
                        );
                    } else {
                        dense_weighted_tile_step<4>(
                            node, N, replicas, num_reads, tid, J_row, h_node,
                            row, by_replica, ballots, draw0, draw1,
#ifdef QUIP_MSA_LANE_I32
                            MSA_RUNG_TABLE, MSA_RUNG_ARGS
#else
                            beta
#endif
                        );
                    }
#endif
                    __syncthreads();
                    if (tid < words) {
                        const u64 flip = (u64)ballots[tid * 2] | ((u64)ballots[tid * 2 + 1] << 32);
                        state[(size_t)node * words + tid] ^= flip;
                    }
                    __syncthreads();
                }
            }
        }
        if (!s_abort) {
            for (int r = tid; r < num_reads; r += blockDim.x) {
                signed char* out = slot_samples + ((size_t)slot * num_reads + r) * max_packed_size;
                const int rw = r >> 6;
                const int rb = r & 63;
                for (int b = 0; b < max_packed_size; ++b) {
                    unsigned int byte = 0;
                    for (int bit = 0; bit < 8; ++bit) {
                        const int node = b * 8 + bit;
                        if (node < N) byte |= ((state[(size_t)node * words + rw] >> rb) & 1ull) << bit;
                    }
                    out[b] = (signed char)byte;
                }
                slot_energies[(size_t)slot * num_reads + r] = 0; // host scores exact energy
            }
        }
        __syncthreads();
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            s_active_slot = -1;
            if (!s_abort) {
                nonce_ctrl[ctrl_base + active_slot] = SLOT_COMPLETE;
                __threadfence();
                if (!nonce_ctrl[ctrl_base + CTRL_EXIT_NOW]) {
                    while (true) {
                        for (int s = 0; s < 3; ++s) {
                            if (atomicCAS((int*)&nonce_ctrl[ctrl_base + s], SLOT_READY, SLOT_ACTIVE) == SLOT_READY) {
                                s_active_slot = s;
                                break;
                            }
                        }
                        if (s_active_slot >= 0 || nonce_ctrl[ctrl_base + CTRL_EXIT_NOW]) break;
                        __nanosleep(10000);
                    }
                    if (s_active_slot >= 0) {
                        nonce_ctrl[ctrl_base + CTRL_ACTIVE_SLOT] = s_active_slot;
                        __threadfence();
                    }
                }
            }
        }
        __syncthreads();
        active_slot = s_active_slot;
    }
}
