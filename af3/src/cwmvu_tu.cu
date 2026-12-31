// In-process GPU CW-MVU + Adaptive Sigma Planner for cf-af3.
// Standalone CUDA TU (auto-discovered by build.sh).
#include "cwmvu_inproc.h"
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace cwmvu_impl {
namespace cg = cooperative_groups;

#define CWMVU_TRY(call)                                                        \
    do {                                                                       \
        cudaError_t err__ = (call);                                            \
        if (err__ != cudaSuccess) {                                            \
            fprintf(stderr, "CWMVU CUDA error %s:%d: %s\n", __FILE__, __LINE__,\
                    cudaGetErrorString(err__));                                \
            return false;                                                      \
        }                                                                      \
    } while (0)

// ============================================================================
// Compact GPU edge structs & constants
// ============================================================================

struct alignas(4) ClashEdge { uint16_t i, j; };
struct alignas(4) ChiralQuartet {
    uint16_t i0, i1, i2, i3;
    float sign, margin, w;
};
struct alignas(4) CsrTight { int j; float target, tol; };
struct alignas(4) CsrUb    { int j; float target, w; };
struct alignas(4) CsrBb    { int j; float lo, hi; };
struct alignas(4) CsrPrior { int j; float d, w_signed; };

static constexpr int DIM = 8;
static constexpr int LBFGS_M = 10;
static constexpr int LBFGS_SLOTS = LBFGS_M + 1;
static constexpr int BLOCK_THREADS = 256;
static constexpr int BLOCK_WARPS = BLOCK_THREADS / 32; // 8 warps per block
static constexpr int MAX_GRID_BLOCKS = 256;
static constexpr int MAX_BLKS_PER_R = 256;
static constexpr int MAX_DOTS = 6 + 6 * LBFGS_M; // 66
static constexpr int K_CLASH_MAX = 32;
static constexpr int MAX_RESTARTS = 5;
static constexpr int MAX_TOKENS = 8192;
static constexpr size_t VRAM_SAFETY_HEADROOM = (size_t)1024 * 1024 * 1024; // 1 GiB

struct LBFGSScalars {
    int n_stored;
    int ring[LBFGS_M];
    int free_slot;
    double SS[LBFGS_SLOTS][LBFGS_SLOTS];
    double SY[LBFGS_SLOTS][LBFGS_SLOTS];
    double YY[LBFGS_SLOTS][LBFGS_SLOTS];
    double rho[LBFGS_SLOTS];
    double Sg[LBFGS_SLOTS];
    double Yg[LBFGS_SLOTS];
    double gg;
    float SS_n[LBFGS_SLOTS][LBFGS_SLOTS];
    float SY_n[LBFGS_SLOTS][LBFGS_SLOTS];
    float YY_n[LBFGS_SLOTS][LBFGS_SLOTS];
    float rho_n[LBFGS_SLOTS];
    float inv_sig[LBFGS_SLOTS];
    float inv_tau[LBFGS_SLOTS];
    float sig[LBFGS_SLOTS];
    float tau[LBFGS_SLOTS];
    double last_E;
    int last_iters;
    int ls_iters;
    int eval_calls;
};

struct EnergyParams {
    int N;
    int n_active; // count of tokens with skip_opt[i] == 0 (always >= 4)
    const uint8_t* skip_opt;
    const int* d_n_chiral;
    const int* tight_ptr;
    const CsrTight* tight_adj;
    const int* ub_ptr;
    const CsrUb* ub_adj;
    const int* bb_ptr;
    const CsrBb* bb_adj;
    const int* prior_ptr;
    const CsrPrior* prior_adj;
    const ChiralQuartet* chiral;

    float mu_tight, mu_upper, ub_huber_delta;
    float mu_bb, mu_repulsion, mu_prior;
    float clash_w_soft, clash_w_hard, clash_r1, clash_r2;
    float lam_dim, mu_chiral;
};

struct BatchedSolverBuffers {
    float* x;          // [R * N * DIM]
    float* g;          // [R * N * DIM]
    float* d;          // [R * N * DIM]
    float* x_try;      // [R * N * DIM]
    float* g_try;      // [R * N * DIM]
    float* s_buf;      // [R * LBFGS_SLOTS * N * DIM]
    float* y_buf;      // [R * LBFGS_SLOTS * N * DIM]
    LBFGSScalars* sc;  // [R]
    ClashEdge* clash;  // [R * clash_stride]
    int* d_n_clash;    // [R]
    double* blk_E;     // [R * 2 * MAX_BLKS_PER_R]
    float* sum_ring;   // [R * 3 * (DIM + 1)]
    float* dots_ring;  // [R * 3 * MAX_DOTS]
    int* ctrl;         // [MAX_RESTARTS]
    double* ctrl_E;    // [MAX_RESTARTS * 2]
    int clash_stride;
};

#ifdef CWMVU_UNIT_TEST
struct SumAuditEntry {
    int iter;
    int kind;     // 0=init, 1=pass2, 2=ls, 3=fallback
    int restart;
    float gpu_sum[DIM + 1];
    double ref_sum[DIM + 1];
};
struct AuditBuf {
    SumAuditEntry* entries;
    int* count;
    int cap;
};
#endif

// Explicit IEEE-754 bit-test finite checks (immune to --use_fast_math / -ffinite-math-only!).
__device__ __forceinline__ bool is_finite_f(float x) {
    return (__float_as_uint(x) & 0x7f800000u) != 0x7f800000u;
}

__device__ __forceinline__ bool is_finite_d(double x) {
    const unsigned long long bits = static_cast<unsigned long long>(__double_as_longlong(x));
    return ((bits >> 52) & 0x7ffULL) != 0x7ffULL;
}

static inline bool is_finite_f_host(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    return (u & 0x7f800000u) != 0x7f800000u;
}

static inline bool is_finite_d_host(double x) {
    uint64_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    return ((u >> 52) & 0x7ffULL) != 0x7ffULL;
}

// ============================================================================
// Device math & warp helpers
// ============================================================================

__device__ __forceinline__ void smooth_relu(float x, float& val, float& deriv) {
    const float z = 10.0f * x;
    if (z > 20.0f) { val = x; deriv = 1.0f; }
    else if (z < -20.0f) { val = 0.0f; deriv = 0.0f; }
    else if (z > 0.0f) { float e = expf(-z); val = x + 0.1f * log1pf(e); deriv = 1.0f / (1.0f + e); }
    else { float e = expf(z); val = 0.1f * log1pf(e); deriv = e / (1.0f + e); }
}

__device__ __forceinline__ float warp_reduce_sum_f(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
    return v;
}

__device__ __forceinline__ float warp_reduce_max_f(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffff, v, off));
    return v;
}

__device__ __forceinline__ double warp_reduce_sum_d(double v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
    return v;
}

// Coherent ordinary vector loads (never __ldg on coordinates modified across grid.sync!).
__device__ __forceinline__ void load_vec8(const float* __restrict__ base, int atom, float out[8]) {
    const float4* p4 = reinterpret_cast<const float4*>(base + (size_t)atom * 8);
    const float4 v0 = p4[0];
    const float4 v1 = p4[1];
    out[0] = v0.x; out[1] = v0.y; out[2] = v0.z; out[3] = v0.w;
    out[4] = v1.x; out[5] = v1.y; out[6] = v1.z; out[7] = v1.w;
}

__device__ __forceinline__ uint32_t hash_u32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

// ============================================================================
// 1. Warp-Coalesced GPU Distogram Stats Kernel (1 warp per upper-tri pair)
// ============================================================================

__global__ void distogramStatsWarpK(
    const float* __restrict__ logits,
    int N, int bins,
    float* __restrict__ p_in_out,
    float* __restrict__ mean_d_out,
    float* __restrict__ sd_d_out,
    float* __restrict__ q90_d_out,
    int* __restrict__ dBadLogit)
{
    const size_t warp_id = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const size_t nPairs = (size_t)N * ((size_t)N + 1) / 2;
    if (warp_id >= nPairs) return;

    const double dN = (double)N;
    const double bq = 2.0 * dN + 1.0;
    double ri = floor(0.5 * (bq - sqrt(fmax(0.0, bq * bq - 8.0 * (double)warp_id))));
    int i = (int)ri;
    if (i < 0) i = 0;
    if (i >= N) i = N - 1;
    auto triStart = [N](int r) -> size_t {
        return (size_t)r * (size_t)N - (size_t)r * (size_t)(r - 1) / 2;
    };
    while (i + 1 < N && triStart(i + 1) <= warp_id) i++;
    while (i > 0 && triStart(i) > warp_id) i--;
    const int j = i + (int)(warp_id - triStart(i));

    const size_t idx = (size_t)i * (size_t)N + (size_t)j;
    const float* row = logits + idx * (size_t)bins;
    const int nFin = bins - 1;
    const float fb = 2.15625f;
    const float lb = 21.53125f;
    const float step = (nFin > 1) ? ((lb - fb) / (float)(nFin - 1)) : 0.f;

    float p_in = 0.f, mean_d = 0.f, sd_d = 1e-3f, q90 = lb;
    int bad = 0;

    if (bins == 64) {
        const float v0 = __ldg(&row[lane]);
        const float v1 = __ldg(&row[lane + 32]);
        const unsigned badMask = __ballot_sync(0xffffffff, !is_finite_f(v0) || !is_finite_f(v1));
        if (badMask != 0u) {
            bad = 1;
        } else {
            float mx = warp_reduce_max_f(fmaxf(v0, v1));
            mx = __shfl_sync(0xffffffff, mx, 0);

            const float e0 = expf(v0 - mx);
            const float e1 = expf(v1 - mx);
            float sumAll = warp_reduce_sum_f(e0 + e1);
            sumAll = __shfl_sync(0xffffffff, sumAll, 0);
            const float invAll = 1.f / fmaxf(sumAll, 1e-12f);

            const float p0 = e0 * invAll;
            const float p1 = (lane < 31) ? (e1 * invAll) : 0.f; // bin 63 is overflow
            p_in = warp_reduce_sum_f(p0 + p1);
            p_in = __shfl_sync(0xffffffff, p_in, 0);
            const float invIn = 1.f / fmaxf(p_in, 1e-8f);

            const float pn0 = p0 * invIn;
            const float pn1 = p1 * invIn;
            const float c0 = fb + (float)lane * step;
            const float c1 = fb + (float)(lane + 32) * step;

            mean_d = warp_reduce_sum_f(pn0 * c0 + pn1 * c1);
            mean_d = __shfl_sync(0xffffffff, mean_d, 0);

            const float d0 = c0 - mean_d;
            const float d1 = c1 - mean_d;
            float var_d = warp_reduce_sum_f(pn0 * d0 * d0 + pn1 * d1 * d1);
            var_d = __shfl_sync(0xffffffff, var_d, 0);
            sd_d = sqrtf(fmaxf(var_d, 1e-6f));

            float cdf0 = pn0;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                float up = __shfl_up_sync(0xffffffff, cdf0, off);
                if (lane >= off) cdf0 += up;
            }
            const float sum0 = __shfl_sync(0xffffffff, cdf0, 31);
            float cdf1 = pn1;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                float up = __shfl_up_sync(0xffffffff, cdf1, off);
                if (lane >= off) cdf1 += up;
            }
            cdf1 += sum0;
            const unsigned m0 = __ballot_sync(0xffffffff, cdf0 >= 0.90f);
            const unsigned m1 = __ballot_sync(0xffffffff, (lane < 31) && (cdf1 >= 0.90f));
            const int b90 = (m0 != 0u) ? (__ffs(m0) - 1) : ((m1 != 0u) ? (32 + __ffs(m1) - 1) : 62);
            q90 = fb + (float)b90 * step;
        }
    } else if (lane == 0) {
        float mx = -1e30f;
        for (int b = 0; b < bins; ++b) {
            float vb = row[b];
            if (!is_finite_f(vb)) { bad = 1; break; }
            mx = fmaxf(mx, vb);
        }
        if (!bad) {
            float probs[128];
            float sumAll = 0.f;
            for (int b = 0; b < bins; ++b) { float e = expf(row[b] - mx); probs[b] = e; sumAll += e; }
            const float invAll = 1.f / fmaxf(sumAll, 1e-12f);
            for (int b = 0; b < nFin; ++b) { probs[b] *= invAll; p_in += probs[b]; }
            const float invIn = 1.f / fmaxf(p_in, 1e-8f);
            for (int b = 0; b < nFin; ++b) mean_d += (probs[b] * invIn) * (fb + (float)b * step);
            float var_d = 0.f, cdf = 0.f;
            bool got90 = false;
            for (int b = 0; b < nFin; ++b) {
                const float pn = probs[b] * invIn;
                const float c = fb + (float)b * step;
                var_d += pn * (c - mean_d) * (c - mean_d);
                cdf += pn;
                if (!got90 && cdf >= 0.90f) { q90 = c; got90 = true; }
            }
            sd_d = sqrtf(fmaxf(var_d, 1e-6f));
        }
    }

    if (lane == 0) {
        if (bad || !is_finite_f(p_in) || !is_finite_f(mean_d) || !is_finite_f(sd_d) || !is_finite_f(q90)) {
            atomicExch(dBadLogit, 1);
            p_in = 0.f; mean_d = 0.f; sd_d = 1.f; q90 = lb;
        }
        p_in_out[idx] = p_in;
        mean_d_out[idx] = mean_d;
        sd_d_out[idx] = sd_d;
        q90_d_out[idx] = q90;
        if (i != j) {
            const size_t idxT = (size_t)j * (size_t)N + (size_t)i;
            p_in_out[idxT] = p_in;
            mean_d_out[idxT] = mean_d;
            sd_d_out[idxT] = sd_d;
            q90_d_out[idxT] = q90;
        }
    }
}

// ============================================================================
// 2. Race-Free 100% GPU Mixed-Modality Edge Gather + Symmetric CSR Builder
//    Each gather kernel writes EXCLUSIVELY to row i of uint8_t dEdgeFlag (zero
//    cross-block atomics, zero mixed atomic/non-atomic races!), followed by a
//    tiny symmetrizeFlagsK kernel between passes. Streaming chunk-512 top-K
//    compaction guarantees exact top-K for ANY N up to 65535 without truncation!
// ============================================================================

__device__ __forceinline__ bool betterCand(float va, uint16_t ja, float vb, uint16_t jb) {
    return (va > vb) || (va == vb && ja < jb);
}

// Compact shared candidate array [0..cnt-1] in-place down to exact top-K (K <= 64)
// with deterministic smaller-j tie-breaking.
__device__ int compactTopK(
    float* sh_sc, uint16_t* sh_j, int cnt, int K,
    float* s_wval, uint16_t* s_wj, int* s_widx,
    float* tmp_sc, uint16_t* tmp_j)
{
    if (cnt <= K) return cnt;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    for (int pick = 0; pick < K; ++pick) {
        float best_v = -1.f;
        uint16_t best_j = 0xffffu;
        int best_p = -1;
        for (int p = tid; p < cnt; p += blockDim.x) {
            const float v = sh_sc[p];
            const uint16_t jp = sh_j[p];
            if (v > -1.f && (best_p < 0 || betterCand(v, jp, best_v, best_j))) {
                best_v = v; best_j = jp; best_p = p;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffff, best_v, off);
            const unsigned oju = __shfl_down_sync(0xffffffff, (unsigned)best_j, off);
            const int op = __shfl_down_sync(0xffffffff, best_p, off);
            const uint16_t oj = (uint16_t)oju;
            if (op >= 0 && (best_p < 0 || betterCand(ov, oj, best_v, best_j))) {
                best_v = ov; best_j = oj; best_p = op;
            }
        }
        if (lane == 0) { s_wval[warp] = best_v; s_wj[warp] = best_j; s_widx[warp] = best_p; }
        __syncthreads();
        if (tid == 0) {
            float gv = -1.f;
            uint16_t gj = 0xffffu;
            int gp = -1;
            for (int w = 0; w < 8; ++w) {
                if (s_widx[w] >= 0 && (gp < 0 || betterCand(s_wval[w], s_wj[w], gv, gj))) {
                    gv = s_wval[w]; gj = s_wj[w]; gp = s_widx[w];
                }
            }
            if (gp >= 0) {
                tmp_sc[pick] = gv;
                tmp_j[pick] = gj;
                sh_sc[gp] = -2.f;
            } else {
                tmp_sc[pick] = -2.f;
                tmp_j[pick] = 0xffffu;
            }
        }
        __syncthreads();
    }
    if (tid < K) {
        sh_sc[tid] = tmp_sc[tid];
        sh_j[tid] = tmp_j[tid];
    }
    __syncthreads();
    return K;
}

// Mark exact top-K entries exclusively into row i of dEdgeFlag (zero cross-block races!).
__device__ void selectTopKAndMarkRow(
    float* sh_sc, uint16_t* sh_j, int cnt, int K,
    uint8_t* f_row, uint8_t bit,
    float* s_wval, uint16_t* s_wj, int* s_widx)
{
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (cnt <= 0 || K <= 0) return;
    if (cnt <= K) {
        for (int p = tid; p < cnt; p += blockDim.x) {
            if (sh_sc[p] > -1.f) f_row[sh_j[p]] |= bit;
        }
        return;
    }
    for (int pick = 0; pick < K; ++pick) {
        float best_v = -1.f;
        uint16_t best_j = 0xffffu;
        int best_p = -1;
        for (int p = tid; p < cnt; p += blockDim.x) {
            const float v = sh_sc[p];
            const uint16_t jp = sh_j[p];
            if (v > -1.f && (best_p < 0 || betterCand(v, jp, best_v, best_j))) {
                best_v = v; best_j = jp; best_p = p;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffff, best_v, off);
            const unsigned oju = __shfl_down_sync(0xffffffff, (unsigned)best_j, off);
            const int op = __shfl_down_sync(0xffffffff, best_p, off);
            const uint16_t oj = (uint16_t)oju;
            if (op >= 0 && (best_p < 0 || betterCand(ov, oj, best_v, best_j))) {
                best_v = ov; best_j = oj; best_p = op;
            }
        }
        if (lane == 0) { s_wval[warp] = best_v; s_wj[warp] = best_j; s_widx[warp] = best_p; }
        __syncthreads();
        if (tid == 0) {
            float gv = -1.f;
            uint16_t gj = 0xffffu;
            int gp = -1;
            for (int w = 0; w < 8; ++w) {
                if (s_widx[w] >= 0 && (gp < 0 || betterCand(s_wval[w], s_wj[w], gv, gj))) {
                    gv = s_wval[w]; gj = s_wj[w]; gp = s_widx[w];
                }
            }
            if (gp >= 0) {
                sh_sc[gp] = -2.f;
                f_row[gj] |= bit;
            }
        }
        __syncthreads();
    }
}

__global__ void symmetrizeFlagsK(int N, uint8_t* __restrict__ dEdgeFlag) {
    const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t nStrict = (size_t)N * (size_t)(N - 1) / 2;
    if (tid >= nStrict) return;
    // Invert strict upper-triangular index tid -> (i, j) with 0 <= i < j < N
    const double dM = (double)(N - 1);
    const double bq = 2.0 * dM + 1.0;
    int i = (int)floor(0.5 * (bq - sqrt(fmax(0.0, bq * bq - 8.0 * (double)tid))));
    if (i < 0) i = 0;
    if (i >= N - 1) i = N - 2;
    auto triStart = [N](int r) -> size_t {
        return (size_t)r * (size_t)(N - 1) - (size_t)r * (size_t)(r - 1) / 2;
    };
    while (i + 1 < N - 1 && triStart(i + 1) <= tid) i++;
    while (i > 0 && triStart(i) > tid) i--;
    const int j = i + 1 + (int)(tid - triStart(i));
    const size_t a = (size_t)i * N + j;
    const size_t b = (size_t)j * N + i;
    const uint8_t merged = (uint8_t)(dEdgeFlag[a] | dEdgeFlag[b]);
    if (merged) {
        dEdgeFlag[a] = merged;
        dEdgeFlag[b] = merged;
    }
}

__global__ void gatherTightUbK(
    int N, int passKind, // 0=Tight, 1=UB
    const int* __restrict__ dAsym,
    const uint8_t* __restrict__ dTokKind,
    const uint8_t* __restrict__ dSkipOpt,
    const float* __restrict__ dPin,
    const float* __restrict__ dSd,
    uint8_t* __restrict__ dEdgeFlag,
    int inter_cap, int intra_cap)
{
    const int i = blockIdx.x;
    if (i >= N || dSkipOpt[i]) return;
    const int tid = threadIdx.x;
    const int ai = dAsym[i];
    const bool prot_i = (dTokKind[i] == cwmvu::TOK_PROTEIN);
    const float* p_row = dPin + (size_t)i * N;
    const float* s_row = dSd + (size_t)i * N;
    uint8_t* f_row = dEdgeFlag + (size_t)i * N;

    constexpr int MAX_C = 1024;
    constexpr int CHUNK = 512;
    __shared__ float sh_isc[MAX_C], sh_asc[MAX_C];
    __shared__ uint16_t sh_ij[MAX_C], sh_aj[MAX_C];
    __shared__ int cnt_i, cnt_a;
    __shared__ float s_wval[8];
    __shared__ uint16_t s_wj[8];
    __shared__ int s_widx[8];
    __shared__ float tmp_sc[64];
    __shared__ uint16_t tmp_j[64];
    if (tid == 0) { cnt_i = 0; cnt_a = 0; }
    __syncthreads();

    for (int j_base = 0; j_base < N; j_base += CHUNK) {
        const int j_end = min(N, j_base + CHUNK);
        for (int j = j_base + tid; j < j_end; j += blockDim.x) {
            if (j == i || dSkipOpt[j]) continue;
            if (passKind == 1 && (f_row[j] & 1u)) continue;
            const float pin = __ldg(&p_row[j]);
            if (passKind == 0) {
                if (!(pin >= 0.85f)) continue;
            } else {
                if (!(pin >= 0.45f)) continue;
            }
            const float sd = __ldg(&s_row[j]);
            if (passKind == 0 && !(sd <= 1.6f)) continue;
            const bool same = (dAsym[j] == ai);
            const bool prot_j = (dTokKind[j] == cwmvu::TOK_PROTEIN);
            const int sep = abs(i - j);
            if (same && prot_i && prot_j && sep <= 3) continue;
            if (same && !prot_i && !prot_j && sep <= 1) continue;
            const float sc = (passKind == 0) ? (pin / (sd + 0.25f)) : (pin / (sd + 0.5f));
            if (!is_finite_f(sc)) continue;
            if (!same || (prot_i != prot_j)) {
                int p = atomicAdd(&cnt_i, 1);
                if (p < MAX_C) { sh_isc[p] = sc; sh_ij[p] = (uint16_t)j; }
            } else {
                int p = atomicAdd(&cnt_a, 1);
                if (p < MAX_C) { sh_asc[p] = sc; sh_aj[p] = (uint16_t)j; }
            }
        }
        __syncthreads();
        if (j_end < N) {
            if (cnt_i > MAX_C - CHUNK) {
                int nc = compactTopK(sh_isc, sh_ij, min(cnt_i, MAX_C), inter_cap,
                                     s_wval, s_wj, s_widx, tmp_sc, tmp_j);
                if (tid == 0) cnt_i = nc;
                __syncthreads();
            }
            if (cnt_a > MAX_C - CHUNK) {
                int nc = compactTopK(sh_asc, sh_aj, min(cnt_a, MAX_C), intra_cap,
                                     s_wval, s_wj, s_widx, tmp_sc, tmp_j);
                if (tid == 0) cnt_a = nc;
                __syncthreads();
            }
        }
    }

    const int ci = min(cnt_i, MAX_C);
    const int ca = min(cnt_a, MAX_C);
    const uint8_t bit = (passKind == 0) ? 1u : 2u;
    selectTopKAndMarkRow(sh_isc, sh_ij, ci, inter_cap, f_row, bit, s_wval, s_wj, s_widx);
    selectTopKAndMarkRow(sh_asc, sh_aj, ca, intra_cap, f_row, bit, s_wval, s_wj, s_widx);
}

__global__ void gatherSawK(
    int N,
    const int* __restrict__ dAsym,
    const uint8_t* __restrict__ dTokKind,
    uint8_t* __restrict__ dEdgeFlag,
    int prior_k, int prior_horizon, uint32_t seed)
{
    const int i = blockIdx.x;
    if (i >= N || dTokKind[i] != cwmvu::TOK_PROTEIN) return;
    const int tid = threadIdx.x;
    const int ai = dAsym[i];
    uint8_t* f_row = dEdgeFlag + (size_t)i * N;

    constexpr int MAX_C = 256; // 2*prior_horizon+1 <= 201 < 256
    __shared__ float sh_sc[MAX_C];
    __shared__ uint16_t sh_j[MAX_C];
    __shared__ int cnt;
    __shared__ float s_wval[8];
    __shared__ uint16_t s_wj[8];
    __shared__ int s_widx[8];
    if (tid == 0) cnt = 0;
    __syncthreads();

    const int j_lo = max(0, i - prior_horizon);
    const int j_hi = min(N - 1, i + prior_horizon);
    for (int j = j_lo + tid; j <= j_hi; j += blockDim.x) {
        if (abs(j - i) <= 6) continue;
        if (dTokKind[j] != cwmvu::TOK_PROTEIN || dAsym[j] != ai) continue;
        if (f_row[j] & 3u) continue;
        const uint32_t h = hash_u32(seed ^ ((uint32_t)i * 2654435761u) ^ ((uint32_t)j * 2246822519u));
        const float sc = (float)(h & 0x00ffffffu) * (1.0f / 16777216.0f) + 1e-6f;
        int p = atomicAdd(&cnt, 1);
        if (p < MAX_C) { sh_sc[p] = sc; sh_j[p] = (uint16_t)j; }
    }
    __syncthreads();
    selectTopKAndMarkRow(sh_sc, sh_j, min(cnt, MAX_C), prior_k, f_row, 4u, s_wval, s_wj, s_widx);
}

__global__ void gatherOobK(
    int N,
    const int* __restrict__ dAsym,
    const uint8_t* __restrict__ dSkipOpt,
    const float* __restrict__ dPin,
    uint8_t* __restrict__ dEdgeFlag,
    int oob_k, uint32_t seed)
{
    const int i = blockIdx.x;
    if (i >= N || dSkipOpt[i]) return;
    const int tid = threadIdx.x;
    const int ai = dAsym[i];
    const float* p_row = dPin + (size_t)i * N;
    uint8_t* f_row = dEdgeFlag + (size_t)i * N;

    constexpr int MAX_C = 1024;
    constexpr int CHUNK = 512;
    __shared__ float sh_isc[MAX_C], sh_asc[MAX_C];
    __shared__ uint16_t sh_ij[MAX_C], sh_aj[MAX_C];
    __shared__ int cnt_i, cnt_a, has_any_inter;
    __shared__ float s_wval[8];
    __shared__ uint16_t s_wj[8];
    __shared__ int s_widx[8];
    __shared__ float tmp_sc[64];
    __shared__ uint16_t tmp_j[64];
    if (tid == 0) { cnt_i = 0; cnt_a = 0; has_any_inter = 0; }
    __syncthreads();

    const int max_q_inter = (oob_k * 2) / 3;
    const int max_q_intra = oob_k; // keep up to oob_k intra in case inter==0

    for (int j_base = 0; j_base < N; j_base += CHUNK) {
        const int j_end = min(N, j_base + CHUNK);
        for (int j = j_base + tid; j < j_end; j += blockDim.x) {
            if (j == i || dSkipOpt[j]) continue;
            if (f_row[j] & 7u) continue;
            const float pin = __ldg(&p_row[j]);
            if (!(pin < 0.10f)) continue;
            const bool same = (dAsym[j] == ai);
            if (same && abs(j - i) <= 12) continue;
            const uint32_t h = hash_u32(seed ^ ((uint32_t)i * 2654435761u) ^ ((uint32_t)j * 2246822519u));
            const float sc = (float)(h & 0x00ffffffu) * (1.0f / 16777216.0f) + 1e-6f;
            if (!same) {
                int p = atomicAdd(&cnt_i, 1);
                if (p < MAX_C) { sh_isc[p] = sc; sh_ij[p] = (uint16_t)j; }
            } else {
                int p = atomicAdd(&cnt_a, 1);
                if (p < MAX_C) { sh_asc[p] = sc; sh_aj[p] = (uint16_t)j; }
            }
        }
        __syncthreads();
        if (tid == 0 && cnt_i > 0) has_any_inter = 1;
        __syncthreads();
        if (j_end < N) {
            if (cnt_i > MAX_C - CHUNK) {
                int nc = compactTopK(sh_isc, sh_ij, min(cnt_i, MAX_C), max_q_inter,
                                     s_wval, s_wj, s_widx, tmp_sc, tmp_j);
                if (tid == 0) cnt_i = nc;
                __syncthreads();
            }
            if (cnt_a > MAX_C - CHUNK) {
                int nc = compactTopK(sh_asc, sh_aj, min(cnt_a, MAX_C), max_q_intra,
                                     s_wval, s_wj, s_widx, tmp_sc, tmp_j);
                if (tid == 0) cnt_a = nc;
                __syncthreads();
            }
        }
    }

    const int ci = min(cnt_i, MAX_C);
    const int ca = min(cnt_a, MAX_C);
    const int q_inter = has_any_inter ? max_q_inter : 0;
    const int q_intra = has_any_inter ? (oob_k / 3) : oob_k;
    selectTopKAndMarkRow(sh_isc, sh_ij, ci, q_inter, f_row, 8u, s_wval, s_wj, s_widx);
    selectTopKAndMarkRow(sh_asc, sh_aj, ca, q_intra, f_row, 8u, s_wval, s_wj, s_widx);
}

__device__ __forceinline__ int bbBoundsForPair(
    int i, int j, const int* dAsym, const uint8_t* dTokKind, float& lo, float& hi)
{
    const int sep = abs(j - i);
    if (sep < 1 || sep > 3) return 0;
    const int a = min(i, j), b = max(i, j);
    const int aa = dAsym[a];
    if (dTokKind[a] == cwmvu::TOK_PROTEIN) {
        for (int k = a; k <= b; ++k) {
            if (dTokKind[k] != cwmvu::TOK_PROTEIN || dAsym[k] != aa) return 0;
        }
        if (sep == 1) { lo = 3.5f; hi = 4.0f; return 1; }
        if (sep == 2) { lo = 4.85f; hi = 7.5f; return 1; }
        lo = 4.4f; hi = 11.0f; return 1;
    } else if (sep == 1 && dTokKind[a] == cwmvu::TOK_NUCLEIC &&
               dTokKind[b] == cwmvu::TOK_NUCLEIC && dAsym[b] == aa) {
        lo = 3.5f; hi = 8.5f; return 1;
    }
    return 0;
}

__global__ void countCsrAndChiralK(
    int N,
    const int* __restrict__ dAsym,
    const uint8_t* __restrict__ dTokKind,
    const uint8_t* __restrict__ dSkipOpt,
    const float* __restrict__ dPin,
    const float* __restrict__ dMean,
    const float* __restrict__ dSd,
    const float* __restrict__ dQ90,
    const uint8_t* __restrict__ dEdgeFlag,
    float ub_margin,
    int* __restrict__ dTightDeg,
    int* __restrict__ dUbDeg,
    int* __restrict__ dBbDeg,
    int* __restrict__ dPriorDeg,
    ChiralQuartet* __restrict__ dChiral,
    int* __restrict__ dNChiral)
{
    const int i = blockIdx.x;
    if (i >= N) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const uint8_t* f_row = dEdgeFlag + (size_t)i * N;
    const float* q_row = dQ90 + (size_t)i * N;
    const bool sk_i = (dSkipOpt[i] != 0);

    int dt = 0, du = 0, db = 0, dp = 0;
    for (int j = tid; j < N; j += blockDim.x) {
        if (j == i) continue;
        const uint8_t fl = f_row[j];
        if (fl & 1u) {
            dt++;
        } else if (fl & 2u) {
            du++;
            const float tgt = fmaxf(__ldg(&q_row[j]) - ub_margin, 0.f);
            if (!sk_i && !dSkipOpt[j] && tgt > 0.f) dp++;
        } else if (fl & 12u) {
            dp++;
        }
        if (abs(j - i) <= 3) {
            float lo, hi;
            if (bbBoundsForPair(i, j, dAsym, dTokKind, lo, hi)) db++;
        }
    }

    auto wsum = [](int v) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
        return v;
    };
    dt = wsum(dt); du = wsum(du); db = wsum(db); dp = wsum(dp);
    __shared__ int s[4][8];
    if (lane == 0) { s[0][warp] = dt; s[1][warp] = du; s[2][warp] = db; s[3][warp] = dp; }
    __syncthreads();

    if (tid == 0) {
        int tt = 0, tu = 0, tb = 0, tp = 0;
        for (int w = 0; w < 8; ++w) { tt += s[0][w]; tu += s[1][w]; tb += s[2][w]; tp += s[3][w]; }
        dTightDeg[i] = tt;
        dUbDeg[i] = tu;
        dBbDeg[i] = tb;
        dPriorDeg[i] = tp;

        if (i + 3 < N &&
            dTokKind[i] == cwmvu::TOK_PROTEIN && dTokKind[i + 1] == cwmvu::TOK_PROTEIN &&
            dTokKind[i + 2] == cwmvu::TOK_PROTEIN && dTokKind[i + 3] == cwmvu::TOK_PROTEIN) {
            const int a = dAsym[i];
            if (dAsym[i + 1] == a && dAsym[i + 2] == a && dAsym[i + 3] == a) {
                const size_t off = (size_t)i * N + (i + 3);
                if (dPin[off] >= 0.55f && dSd[off] <= 2.2f) {
                    const float md = dMean[off];
                    if (md <= 6.5f) {
                        int p = atomicAdd(dNChiral, 1);
                        dChiral[p] = {(uint16_t)i, (uint16_t)(i + 1), (uint16_t)(i + 2), (uint16_t)(i + 3),
                                      +1.0f, 0.50f, 1.5f};
                    } else if (md >= 8.5f) {
                        int p = atomicAdd(dNChiral, 1);
                        dChiral[p] = {(uint16_t)i, (uint16_t)(i + 1), (uint16_t)(i + 2), (uint16_t)(i + 3),
                                      -1.0f, 0.20f, 0.6f};
                    }
                }
            }
        }
    }
}

__global__ void prefixSum4K(
    int N,
    const int* __restrict__ dt, const int* __restrict__ du,
    const int* __restrict__ db, const int* __restrict__ dp,
    int* __restrict__ pt, int* __restrict__ pu,
    int* __restrict__ pb, int* __restrict__ pp,
    int* __restrict__ totals4)
{
    const int k = threadIdx.x;
    if (k >= 4) return;
    const int* src = (k == 0) ? dt : (k == 1 ? du : (k == 2 ? db : dp));
    int* dst = (k == 0) ? pt : (k == 1 ? pu : (k == 2 ? pb : pp));
    int acc = 0;
    for (int i = 0; i < N; ++i) {
        dst[i] = acc;
        acc += src[i];
    }
    dst[N] = acc;
    totals4[k] = acc;
}

__global__ void fillCsrK(
    int N,
    const int* __restrict__ dAsym,
    const uint8_t* __restrict__ dTokKind,
    const uint8_t* __restrict__ dSkipOpt,
    const float* __restrict__ dPin,
    const float* __restrict__ dMean,
    const float* __restrict__ dSd,
    const float* __restrict__ dQ90,
    const uint8_t* __restrict__ dEdgeFlag,
    float ub_margin, float band_lb, float oob_w, float prior_cap,
    const int* __restrict__ pt, const int* __restrict__ pu,
    const int* __restrict__ pb, const int* __restrict__ pp,
    CsrTight* __restrict__ at, CsrUb* __restrict__ au,
    CsrBb* __restrict__ ab, CsrPrior* __restrict__ ap)
{
    const int i = blockIdx.x;
    if (i >= N) return;
    const int tid = threadIdx.x;
    const uint8_t* f_row = dEdgeFlag + (size_t)i * N;
    const float* p_row = dPin + (size_t)i * N;
    const float* m_row = dMean + (size_t)i * N;
    const float* s_row = dSd + (size_t)i * N;
    const float* q_row = dQ90 + (size_t)i * N;
    const bool sk_i = (dSkipOpt[i] != 0);
    const float w_oob_signed = -(oob_w * 100.0f);

    __shared__ int cur[4];
    if (tid == 0) { cur[0] = pt[i]; cur[1] = pu[i]; cur[2] = pb[i]; cur[3] = pp[i]; }
    __syncthreads();

    for (int j = tid; j < N; j += blockDim.x) {
        if (j == i) continue;
        const uint8_t fl = f_row[j];
        if (fl & 1u) {
            int pos = atomicAdd(&cur[0], 1);
            at[pos] = {j, fmaxf(__ldg(&m_row[j]) - ub_margin, 0.f), 0.f};
        } else if (fl & 2u) {
            const float tgt = fmaxf(__ldg(&q_row[j]) - ub_margin, 0.f);
            int posU = atomicAdd(&cur[1], 1);
            au[posU] = {j, tgt, 50.f};
            if (!sk_i && !dSkipOpt[j] && tgt > 0.f) {
                const float pin = __ldg(&p_row[j]);
                const float sd = __ldg(&s_row[j]);
                int posP = atomicAdd(&cur[3], 1);
                if (band_lb > 0.f && pin >= 0.65f) {
                    const float lo = fmaxf(3.5f, __ldg(&m_row[j]) - 1.5f * sd);
                    const float w_lb = (band_lb * 100.f) * pin / (sd + 0.5f);
                    ap[posP] = {j, lo, -w_lb};
                } else {
                    const float m = fminf(fmaxf(0.5f * pin, 0.15f), 0.80f);
                    ap[posP] = {j, fmaxf(m * tgt, 0.f), -100.f * m};
                }
            }
        } else if (fl & 4u) {
            const float d_saw = fminf(3.8f * powf((float)abs(j - i), 0.6f), prior_cap);
            int posP = atomicAdd(&cur[3], 1);
            ap[posP] = {j, d_saw, -1.0f};
        } else if (fl & 8u) {
            int posP = atomicAdd(&cur[3], 1);
            ap[posP] = {j, 21.0f, w_oob_signed};
        }
        if (abs(j - i) <= 3) {
            float lo, hi;
            if (bbBoundsForPair(i, j, dAsym, dTokKind, lo, hi)) {
                int posB = atomicAdd(&cur[2], 1);
                ab[posB] = {j, lo, hi};
            }
        }
    }
}

// ============================================================================
// 3. Batched 3D k-NN Clash Rebuild (grid.y = R restarts in parallel)
// ============================================================================

__global__ void build_clash_edges_batched_kernel(
    const float* __restrict__ coords_all,
    const int* __restrict__ chain_id,
    const uint8_t* __restrict__ is_aux,
    int N, int k_clash,
    ClashEdge* __restrict__ out_edges_all,
    int* __restrict__ d_n_clash_all,
    int clash_stride)
{
    constexpr int TILE = 512;
    __shared__ float sx[TILE], sy[TILE], sz[TILE];

    const int r = blockIdx.y;
    const float* coords = coords_all + (size_t)r * N * DIM;
    ClashEdge* out_edges = out_edges_all + (size_t)r * clash_stride;
    int* d_n_clash = d_n_clash_all + r;

    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const bool valid_i = (i < N) && (is_aux[i] == 0);
    const int kk = min(k_clash - 1, K_CLASH_MAX);

    float xi = 0.f, yi = 0.f, zi = 0.f;
    if (valid_i) {
        xi = coords[(size_t)i * DIM + 0];
        yi = coords[(size_t)i * DIM + 1];
        zi = coords[(size_t)i * DIM + 2];
    }

    float best_d2[K_CLASH_MAX];
    int best_j[K_CLASH_MAX];
    for (int k = 0; k < kk; ++k) { best_d2[k] = 1e30f; best_j[k] = -1; }
    float max_d2 = 1e30f;
    int max_pos = 0;

    for (int tile_start = 0; tile_start < N; tile_start += TILE) {
        int tile_len = min(TILE, N - tile_start);
        for (int t = threadIdx.x; t < tile_len; t += blockDim.x) {
            int idx = tile_start + t;
            sx[t] = coords[(size_t)idx * DIM + 0];
            sy[t] = coords[(size_t)idx * DIM + 1];
            sz[t] = coords[(size_t)idx * DIM + 2];
        }
        __syncthreads();
        if (valid_i && kk > 0) {
            for (int t = 0; t < tile_len; ++t) {
                int j = tile_start + t;
                if (j == i) continue;
                float dx = xi - sx[t], dy = yi - sy[t], dz = zi - sz[t];
                float d2 = dx * dx + dy * dy + dz * dz;
                if (d2 < max_d2) {
                    best_d2[max_pos] = d2;
                    best_j[max_pos] = j;
                    float md = best_d2[0];
                    int mp = 0;
                    for (int k = 1; k < kk; ++k) {
                        if (best_d2[k] > md) { md = best_d2[k]; mp = k; }
                    }
                    max_d2 = md;
                    max_pos = mp;
                }
            }
        }
        __syncthreads();
    }

    if (valid_i) {
        int cid_i = chain_id[i];
        uint16_t keep_j[K_CLASH_MAX];
        int cnt = 0;
        for (int k = 0; k < kk; ++k) {
            int j = best_j[k];
            if (j <= i || is_aux[j]) continue;
            if (cid_i == chain_id[j] && (j - i) == 1) continue;
            keep_j[cnt++] = (uint16_t)j;
        }
        if (cnt > 0) {
            int base = atomicAdd(d_n_clash, cnt);
            for (int k = 0; k < cnt; ++k) {
                if (base + k < clash_stride) out_edges[base + k] = {(uint16_t)i, keep_j[k]};
            }
        }
    }
}

// ============================================================================
// 4. Multi-Block Lockstep-Batched Cooperative L-BFGS Solver
//    - All R restarts execute concurrently across the cooperative grid.
//    - Strictly per-restart sum_ring / dots_ring advancement (fixes P0-1!).
//    - Coherent load_vec8 (fixes P1-2!), ligand exclusion from global repulsion,
//      nonfinite trial rejection (fixes P1-7!), and register-safe sh_stop shuffle.
// ============================================================================

template <bool COMPUTE_GRAD>
__device__ void eval_energy_grad_batched(
    const float* __restrict__ coords,
    float* __restrict__ g,
    const EnergyParams& ep,
    const ClashEdge* __restrict__ clash,
    int n_clash,
    const double sum_coords[DIM],
    double sum_sq,
    double* __restrict__ blk_E_out,
    double s_warp[BLOCK_WARPS],
    int blk_rank, int blks_per_r)
{
    const int tid_in_blk = threadIdx.x;
    const int lane = tid_in_blk & 31;
    const int warp_in_blk = tid_in_blk >> 5;
    const int tid = blk_rank * BLOCK_THREADS + tid_in_blk;
    const int total_threads = blks_per_r * BLOCK_THREADS;
    const int warp_global = blk_rank * BLOCK_WARPS + warp_in_blk;
    const int total_warps = blks_per_r * BLOCK_WARPS;
    const int N = ep.N;
    const int nAct = ep.n_active;
    const float invN = 1.0f / (float)nAct;
    const float rep_coeff = -2.0f * ep.mu_repulsion * invN;
    const float lam = ep.lam_dim;

    float mean_c[DIM];
    #pragma unroll
    for (int c = 0; c < DIM; ++c) mean_c[c] = (float)(sum_coords[c] * (double)invN);

    double e_warp_double = 0.0;
    if (tid == 0) {
        if (!is_finite_d(sum_sq)) {
            e_warp_double = NAN;
        } else if (ep.mu_repulsion != 0.0f) {
            double sc2 = 0.0;
            #pragma unroll
            for (int c = 0; c < DIM; ++c) sc2 += sum_coords[c] * sum_coords[c];
            double dN = (double)nAct;
            e_warp_double -= (double)ep.mu_repulsion * ((dN * sum_sq - sc2) / (dN * dN));
        }
    }

    // Parts 1..4: 1 warp per active atom i (skip_opt tokens excluded from repulsion & edges!)
    for (int i = warp_global; i < N; i += total_warps) {
        if (ep.skip_opt && ep.skip_opt[i]) continue;
        float xi[DIM];
        load_vec8(coords, i, xi);
        float gi[DIM];
        #pragma unroll
        for (int c = 0; c < DIM; ++c) gi[c] = 0.0f;
        float e_half = 0.0f;

        // (1) Tight edges
        {
            const int s = ep.tight_ptr[i], e = ep.tight_ptr[i + 1];
            const float mu = ep.mu_tight;
            for (int k = s + lane; k < e; k += 32) {
                CsrTight te = ep.tight_adj[k];
                float xj[DIM]; load_vec8(coords, te.j, xj);
                float diff[DIM], d2 = 1e-16f;
                #pragma unroll
                for (int c = 0; c < DIM; ++c) { float dc = xi[c] - xj[c]; diff[c] = dc; d2 = fmaf(dc, dc, d2); }
                float inv_d = rsqrtf(d2);
                float err = d2 * inv_d - te.target;
                e_half = fmaf(mu * err, err, e_half);
                if (COMPUTE_GRAD) {
                    float f = 2.0f * mu * err * inv_d;
                    #pragma unroll
                    for (int c = 0; c < DIM; ++c) gi[c] = fmaf(f, diff[c], gi[c]);
                }
            }
        }
        // (2) UB Huber edges (exact skip when d < target - 2)
        {
            const int s = ep.ub_ptr[i], e = ep.ub_ptr[i + 1];
            const float mu = ep.mu_upper, delta = ep.ub_huber_delta;
            for (int k = s + lane; k < e; k += 32) {
                CsrUb ue = ep.ub_adj[k];
                float xj[DIM]; load_vec8(coords, ue.j, xj);
                float diff[DIM], d2 = 1e-16f;
                #pragma unroll
                for (int c = 0; c < DIM; ++c) { float dc = xi[c] - xj[c]; diff[c] = dc; d2 = fmaf(dc, dc, d2); }
                float t_lo = ue.target - 2.0f;
                if (t_lo > 0.0f && d2 < t_lo * t_lo) continue;
                float inv_d = rsqrtf(d2);
                float exc, dexc;
                smooth_relu(d2 * inv_d - ue.target, exc, dexc);
                float mw = mu * ue.w, loss, dloss;
                if (delta > 0.0f && exc > delta) { loss = 2.0f * delta * exc - delta * delta; dloss = 2.0f * delta * dexc; }
                else { loss = exc * exc; dloss = 2.0f * exc * dexc; }
                e_half = fmaf(mw, loss, e_half);
                if (COMPUTE_GRAD) {
                    float f = mw * dloss * inv_d;
                    #pragma unroll
                    for (int c = 0; c < DIM; ++c) gi[c] = fmaf(f, diff[c], gi[c]);
                }
            }
        }
        // (3) Backbone range edges
        {
            const int s = ep.bb_ptr[i], e = ep.bb_ptr[i + 1];
            const float mu = ep.mu_bb;
            for (int k = s + lane; k < e; k += 32) {
                CsrBb be = ep.bb_adj[k];
                float xj[DIM]; load_vec8(coords, be.j, xj);
                float diff[DIM], d2 = 1e-16f;
                #pragma unroll
                for (int c = 0; c < DIM; ++c) { float dc = xi[c] - xj[c]; diff[c] = dc; d2 = fmaf(dc, dc, d2); }
                float inv_d = rsqrtf(d2), d = d2 * inv_d;
                float ov, dov, un, dun;
                smooth_relu(d - be.hi, ov, dov);
                smooth_relu(be.lo - d, un, dun);
                e_half = fmaf(mu, ov * ov + un * un, e_half);
                if (COMPUTE_GRAD) {
                    float f = 2.0f * mu * (ov * dov - un * dun) * inv_d;
                    #pragma unroll
                    for (int c = 0; c < DIM; ++c) gi[c] = fmaf(f, diff[c], gi[c]);
                }
            }
        }
        // (4) Prior / band-LB / OOB edges
        {
            const int s = ep.prior_ptr[i], e = ep.prior_ptr[i + 1];
            const float mu = ep.mu_prior;
            for (int k = s + lane; k < e; k += 32) {
                CsrPrior pe = ep.prior_adj[k];
                float xj[DIM]; load_vec8(coords, pe.j, xj);
                float diff[DIM], d2 = 1e-16f;
                #pragma unroll
                for (int c = 0; c < DIM; ++c) { float dc = xi[c] - xj[c]; diff[c] = dc; d2 = fmaf(dc, dc, d2); }
                if (pe.w_signed < 0.0f) {
                    float t_hi = pe.d + 2.0f;
                    if (d2 > t_hi * t_hi) continue;
                } else {
                    float t_lo = pe.d - 2.0f;
                    if (t_lo > 0.0f && d2 < t_lo * t_lo) continue;
                }
                float inv_d = rsqrtf(d2);
                float sgn = (pe.w_signed < 0.0f) ? -1.0f : 1.0f;
                float pen, dpen;
                smooth_relu(sgn * (d2 * inv_d - pe.d), pen, dpen);
                float mw = mu * fabsf(pe.w_signed);
                e_half = fmaf(mw * pen, pen, e_half);
                if (COMPUTE_GRAD) {
                    float f = 2.0f * mw * pen * dpen * sgn * inv_d;
                    #pragma unroll
                    for (int c = 0; c < DIM; ++c) gi[c] = fmaf(f, diff[c], gi[c]);
                }
            }
        }

        float e_atom = 0.5f * warp_reduce_sum_f(e_half);
        if (lane == 0) {
            float e_dim = 0.0f;
            #pragma unroll
            for (int c = 3; c < DIM; ++c) e_dim = fmaf(lam * xi[c], xi[c], e_dim);
            e_warp_double += (double)e_atom + (double)e_dim;
        }
        if (COMPUTE_GRAD) {
            #pragma unroll
            for (int c = 0; c < DIM; ++c) {
                float gc = warp_reduce_sum_f(gi[c]);
                if (lane == 0) {
                    if (ep.mu_repulsion != 0.0f) gc += rep_coeff * (xi[c] - mean_c[c]);
                    if (c >= 3) gc += 2.0f * lam * xi[c];
                    atomicAdd(&g[(size_t)i * DIM + c], gc);
                }
            }
        }
    }

    // (5) Dynamic 3D clash edges
    float e_extra = 0.0f;
    {
        const float ws = ep.clash_w_soft, wh = ep.clash_w_hard, r1 = ep.clash_r1, r2 = ep.clash_r2;
        for (int e = tid; e < n_clash; e += total_threads) {
            ClashEdge ce = clash[e];
            int i = ce.i, j = ce.j;
            float xi[DIM], xj[DIM], diff[DIM];
            load_vec8(coords, i, xi); load_vec8(coords, j, xj);
            float d2 = 1e-16f;
            #pragma unroll
            for (int c = 0; c < DIM; ++c) { float dc = xi[c] - xj[c]; diff[c] = dc; d2 = fmaf(dc, dc, d2); }
            if (d2 > 42.25f) continue;
            float inv_d = rsqrtf(d2), d = d2 * inv_d;
            float sp, dsp, hp, dhp;
            smooth_relu(r1 - d, sp, dsp);
            smooth_relu(r2 - d, hp, dhp);
            e_extra += ws * sp * sp + wh * hp * hp;
            if (COMPUTE_GRAD) {
                float f = -2.0f * (ws * sp * dsp + wh * hp * dhp) * inv_d;
                if (f != 0.0f) {
                    #pragma unroll
                    for (int c = 0; c < DIM; ++c) {
                        float gf = f * diff[c];
                        atomicAdd(&g[(size_t)i * DIM + c], gf);
                        atomicAdd(&g[(size_t)j * DIM + c], -gf);
                    }
                }
            }
        }
    }

    // (6) 4D-annealed L-AA chiral quartets
    const int n_ch = *(ep.d_n_chiral);
    if (ep.mu_chiral != 0.0f && n_ch > 0) {
        const float mu_ch = ep.mu_chiral, delta = 0.25f, inv55 = 1.0f / 55.0f;
        for (int q = tid; q < n_ch; q += total_threads) {
            ChiralQuartet cq = ep.chiral[q];
            int i0 = cq.i0, i1 = cq.i1, i2 = cq.i2, i3 = cq.i3;
            float x0 = coords[(size_t)i0*DIM+0], y0 = coords[(size_t)i0*DIM+1], z0 = coords[(size_t)i0*DIM+2];
            float x1 = coords[(size_t)i1*DIM+0], y1 = coords[(size_t)i1*DIM+1], z1 = coords[(size_t)i1*DIM+2];
            float x2 = coords[(size_t)i2*DIM+0], y2 = coords[(size_t)i2*DIM+1], z2 = coords[(size_t)i2*DIM+2];
            float x3 = coords[(size_t)i3*DIM+0], y3 = coords[(size_t)i3*DIM+1], z3 = coords[(size_t)i3*DIM+2];
            float v1x = x1-x0, v1y = y1-y0, v1z = z1-z0;
            float v2x = x2-x1, v2y = y2-y1, v2z = z2-z1;
            float v3x = x3-x2, v3y = y3-y2, v3z = z3-z2;
            float c12x = v1y*v2z - v1z*v2y, c12y = v1z*v2x - v1x*v2z, c12z = v1x*v2y - v1y*v2x;
            float vol = (c12x*v3x + c12y*v3y + c12z*v3z) * inv55;
            float exc, dexc;
            smooth_relu(cq.margin - cq.sign * vol, exc, dexc);
            float loss, dloss;
            if (exc <= delta) { loss = exc * exc; dloss = 2.0f * exc * dexc; }
            else { loss = 2.0f * delta * exc - delta * delta; dloss = 2.0f * delta * dexc; }
            float mw = mu_ch * cq.w;
            e_extra += mw * loss;
            if (COMPUTE_GRAD) {
                float a = mw * dloss * (-cq.sign) * inv55;
                if (a != 0.0f) {
                    float gv1x = a*(v2y*v3z - v2z*v3y), gv1y = a*(v2z*v3x - v2x*v3z), gv1z = a*(v2x*v3y - v2y*v3x);
                    float gv2x = a*(v3y*v1z - v3z*v1y), gv2y = a*(v3z*v1x - v3x*v1z), gv2z = a*(v3x*v1y - v3y*v1x);
                    float gv3x = a*c12x, gv3y = a*c12y, gv3z = a*c12z;
                    atomicAdd(&g[(size_t)i0*DIM+0], -gv1x);       atomicAdd(&g[(size_t)i0*DIM+1], -gv1y);       atomicAdd(&g[(size_t)i0*DIM+2], -gv1z);
                    atomicAdd(&g[(size_t)i1*DIM+0], gv1x - gv2x); atomicAdd(&g[(size_t)i1*DIM+1], gv1y - gv2y); atomicAdd(&g[(size_t)i1*DIM+2], gv1z - gv2z);
                    atomicAdd(&g[(size_t)i2*DIM+0], gv2x - gv3x); atomicAdd(&g[(size_t)i2*DIM+1], gv2y - gv3y); atomicAdd(&g[(size_t)i2*DIM+2], gv2z - gv3z);
                    atomicAdd(&g[(size_t)i3*DIM+0], gv3x);        atomicAdd(&g[(size_t)i3*DIM+1], gv3y);        atomicAdd(&g[(size_t)i3*DIM+2], gv3z);
                }
            }
        }
    }

    float ew = warp_reduce_sum_f(e_extra);
    if (lane == 0) s_warp[warp_in_blk] = e_warp_double + (double)ew;
    __syncthreads();
    if (warp_in_blk == 0 && lane == 0) {
        double bsum = 0.0;
        #pragma unroll
        for (int w = 0; w < BLOCK_WARPS; ++w) bsum += s_warp[w];
        blk_E_out[blk_rank] = bsum;
    }
}

__device__ void compute_symbolic_lbfgs_pure_fp32(
    const LBFGSScalars& sh, float& sh_cg,
    float sh_as[LBFGS_M], float sh_ay[LBFGS_M], double& sh_slope, int lane)
{
    const int M = sh.n_stored;
    if (M == 0) {
        if (lane == 0) {
            double gn = sqrt(sh.gg + 1e-30);
            float cg0 = (gn > 1.0) ? (float)(-1.0 / gn) : -1.0f;
            sh_cg = cg0;
            sh_slope = (double)cg0 * sh.gg;
        }
        return;
    }
    float gg_f = (float)sh.gg;
    float inv_nu_f = rsqrtf(gg_f + 1e-30f);
    float nu_f = gg_f * inv_nu_f;
    int newest = sh.ring[M - 1];
    float gamma_f = (float)(sh.SY[newest][newest] / (sh.YY[newest][newest] + 1e-30));
    float inv_gamma_f = 1.0f / (gamma_f + 1e-30f);

    int rq = (lane < M) ? sh.ring[lane] : 0;
    float inv_sig_q = (lane < M) ? sh.inv_sig[rq] : 0.0f;
    float inv_tau_q = (lane < M) ? sh.inv_tau[rq] : 0.0f;
    float sg_n = (lane < M) ? ((float)sh.Sg[rq] * inv_sig_q * inv_nu_f) : 0.0f;
    float yg_n = (lane < M) ? ((float)sh.Yg[rq] * inv_tau_q * inv_nu_f) : 0.0f;
    float rho_n = (lane < M) ? sh.rho_n[rq] : 0.0f;
    float ratio_q = (lane < M) ? (sh.sig[rq] * inv_tau_q * inv_gamma_f) : 0.0f;

    float cg_n = -1.0f, as_q = 0.0f, ay_q = 0.0f, alpha_q = 0.0f;
    for (int p = M - 1; p >= 0; --p) {
        int sl = sh.ring[p];
        float sg_p = __shfl_sync(0xffffffff, sg_n, p);
        float rho_p = __shfl_sync(0xffffffff, rho_n, p);
        float term = (lane < M) ? fmaf(as_q, sh.SS_n[sl][rq], ay_q * sh.SY_n[sl][rq]) : 0.0f;
        term += __shfl_down_sync(0xffffffff, term, 8);
        term += __shfl_down_sync(0xffffffff, term, 4);
        term += __shfl_down_sync(0xffffffff, term, 2);
        term += __shfl_down_sync(0xffffffff, term, 1);
        float ai = rho_p * (__shfl_sync(0xffffffff, term, 0) + cg_n * sg_p);
        if (lane == p) { alpha_q = ai; ay_q -= ai; }
    }
    for (int p = 0; p < M; ++p) {
        int sl = sh.ring[p];
        float yg_p = __shfl_sync(0xffffffff, yg_n, p);
        float rho_p = __shfl_sync(0xffffffff, rho_n, p);
        float term = (lane < M) ? fmaf(as_q, sh.SY_n[rq][sl], ay_q * sh.YY_n[sl][rq]) : 0.0f;
        term += __shfl_down_sync(0xffffffff, term, 8);
        term += __shfl_down_sync(0xffffffff, term, 4);
        term += __shfl_down_sync(0xffffffff, term, 2);
        term += __shfl_down_sync(0xffffffff, term, 1);
        float beta = rho_p * (__shfl_sync(0xffffffff, term, 0) + cg_n * yg_p);
        if (lane == p) as_q += (ratio_q * alpha_q - beta);
    }
    float sterm = (lane < M) ? fmaf(as_q, sg_n, ay_q * yg_n) : 0.0f;
    sterm += __shfl_down_sync(0xffffffff, sterm, 8);
    sterm += __shfl_down_sync(0xffffffff, sterm, 4);
    sterm += __shfl_down_sync(0xffffffff, sterm, 2);
    sterm += __shfl_down_sync(0xffffffff, sterm, 1);
    float slp_n = __shfl_sync(0xffffffff, sterm, 0) + cg_n;

    double slp = (double)gamma_f * sh.gg * (double)slp_n;
    float cg_out = gamma_f * cg_n;
    float gn_f = gamma_f * nu_f;
    float as_out = gn_f * inv_sig_q * as_q;
    float ay_out = gn_f * inv_tau_q * ay_q;
    if (!(slp < 0.0) || !is_finite_d(slp)) { cg_out = -1.0f; as_out = 0.0f; ay_out = 0.0f; slp = -sh.gg; }
    if (lane == 0) { sh_cg = cg_out; sh_slope = slp; }
    if (lane < M) { sh_as[lane] = as_out; sh_ay[lane] = ay_out; }
}

__device__ __forceinline__ void emit_coord_sum_atomic(
    float val_c, float sq_val,
    float s_sum[BLOCK_WARPS][DIM + 1],
    float* __restrict__ sum_out, float* __restrict__ sum_clear,
    int blk_rank, int warp, int lane, int tid_in_blk)
{
    val_c += __shfl_down_sync(0xffffffff, val_c, 16);
    val_c += __shfl_down_sync(0xffffffff, val_c, 8);
    if (lane < DIM) s_sum[warp][lane] = val_c;
    float wsq = warp_reduce_sum_f(sq_val);
    if (lane == 0) s_sum[warp][DIM] = wsq;
    if (blk_rank == 0 && tid_in_blk <= DIM && sum_clear) sum_clear[tid_in_blk] = 0.f;
    __syncthreads();
    if (tid_in_blk <= DIM) {
        float tot = 0.f;
        #pragma unroll
        for (int w = 0; w < BLOCK_WARPS; ++w) tot += s_sum[w][tid_in_blk];
        atomicAdd(&sum_out[tid_in_blk], tot);
    }
}

__global__ __launch_bounds__(BLOCK_THREADS, 2)
void lbfgs_stage_batched_coop_kernel(
    BatchedSolverBuffers bbuf,
    EnergyParams ep,
    int R, int blks_per_r,
    int stage_iters, float tol, float ftol_f, float c1, int max_ls, int score_only, int nm_win
#ifdef CWMVU_UNIT_TEST
    , AuditBuf audit
#endif
)
{
    cg::grid_group grid = cg::this_grid();
    const int r = blockIdx.x / blks_per_r;
    const int blk_rank = blockIdx.x % blks_per_r;
    const bool valid_r = (r < R);
    const int tid_in_blk = threadIdx.x;
    const int lane = tid_in_blk & 31;
    const int warp = tid_in_blk >> 5;
    const int tid = blk_rank * BLOCK_THREADS + tid_in_blk;
    const int total_threads = blks_per_r * BLOCK_THREADS;
    const int D_total = ep.N * DIM;
    const int n_blk_dof = min(blks_per_r, (D_total + BLOCK_THREADS - 1) / BLOCK_THREADS);

    const int rr = valid_r ? r : 0;
    float* x      = bbuf.x     + (size_t)rr * D_total;
    float* g      = bbuf.g     + (size_t)rr * D_total;
    float* d      = bbuf.d     + (size_t)rr * D_total;
    float* x_try  = bbuf.x_try + (size_t)rr * D_total;
    float* g_try  = bbuf.g_try + (size_t)rr * D_total;
    float* s_buf  = bbuf.s_buf + (size_t)rr * LBFGS_SLOTS * D_total;
    float* y_buf  = bbuf.y_buf + (size_t)rr * LBFGS_SLOTS * D_total;
    LBFGSScalars* p_sc = bbuf.sc + rr;
    const ClashEdge* clash = bbuf.clash + (size_t)rr * bbuf.clash_stride;
    const int n_clash = min(bbuf.d_n_clash[rr], bbuf.clash_stride);
    double* blk_E = bbuf.blk_E + (size_t)rr * 2 * MAX_BLKS_PER_R;
    float* sum_ring = bbuf.sum_ring + (size_t)rr * 3 * (DIM + 1);
    float* dots_ring = bbuf.dots_ring + (size_t)rr * 3 * MAX_DOTS;

    __shared__ LBFGSScalars sh;
    __shared__ double s_warp[BLOCK_WARPS];
    __shared__ float s_sum[BLOCK_WARPS][DIM + 1];
    __shared__ float s_dots[BLOCK_WARPS][MAX_DOTS];
    __shared__ double sh_sum_c[DIM];
    __shared__ double sh_sum_sq;
    __shared__ float sh_cg;
    __shared__ float sh_as[LBFGS_M], sh_ay[LBFGS_M];
    __shared__ double sh_slope, sh_E;
    __shared__ int sh_stop;

    if (valid_r) {
        if (tid_in_blk == 0) sh = *p_sc;
        if (blk_rank == 0) {
            for (int k = tid_in_blk; k < 3 * (DIM + 1); k += BLOCK_THREADS) sum_ring[k] = 0.f;
            for (int k = tid_in_blk; k < 3 * MAX_DOTS; k += BLOCK_THREADS) dots_ring[k] = 0.f;
            for (int k = tid_in_blk; k < 2 * MAX_BLKS_PER_R; k += BLOCK_THREADS) blk_E[k] = 0.0;
        }
        if (!score_only) {
            for (int idx = tid; idx < D_total; idx += total_threads) g[idx] = 0.f;
        }
    }
    __syncthreads();
    grid.sync();

    int e_ping = 0, s_slot = 0, d_slot = 0;

    // Strict per-restart ring invariant: ONLY read & advance s_slot after sites where THIS restart emitted!
    auto read_sum_if = [&](bool emitted, int audit_it, int audit_kind, const float* audit_vec) {
        if (emitted) {
            const float* si = &sum_ring[s_slot * (DIM + 1)];
            if (tid_in_blk <= DIM) {
                if (tid_in_blk < DIM) sh_sum_c[tid_in_blk] = (double)si[tid_in_blk];
                else sh_sum_sq = (double)si[DIM];
            }
#ifdef CWMVU_UNIT_TEST
            if (audit.entries && blk_rank == 0 && tid_in_blk == 0) {
                int pos = atomicAdd(audit.count, 1);
                if (pos < audit.cap) {
                    SumAuditEntry& ae = audit.entries[pos];
                    ae.iter = audit_it;
                    ae.kind = audit_kind;
                    ae.restart = rr;
                    for (int c = 0; c <= DIM; ++c) { ae.gpu_sum[c] = si[c]; ae.ref_sum[c] = 0.0; }
                    for (int i = 0; i < ep.N; ++i) {
                        if (ep.skip_opt && ep.skip_opt[i]) continue;
                        for (int c = 0; c < DIM; ++c) {
                            double v = (double)audit_vec[(size_t)i * DIM + c];
                            ae.ref_sum[c] += v;
                            ae.ref_sum[DIM] += v * v;
                        }
                    }
                }
            }
#else
            (void)audit_it; (void)audit_kind; (void)audit_vec;
#endif
            s_slot = (s_slot + 1) % 3;
        }
        __syncthreads();
    };

    auto reduce_E = [&](bool active) -> double {
        if (active && warp == 0) {
            double v = 0.0;
            for (int b = lane; b < blks_per_r; b += 32) v += blk_E[e_ping * MAX_BLKS_PER_R + b];
            v = warp_reduce_sum_d(v);
            if (lane == 0) sh_E = v;
        }
        __syncthreads();
        e_ping ^= 1;
        return active ? sh_E : 0.0;
    };

    // Initial coord sum of x
    if (valid_r && blk_rank < n_blk_dof) {
        float sc_my = 0.f, sq_my = 0.f;
        for (int idx = tid; idx < D_total; idx += total_threads) {
            const float v = x[idx];
            if (!is_finite_f(v)) { sq_my = NAN; }
            else if (!ep.skip_opt || !ep.skip_opt[idx / DIM]) { sc_my += v; sq_my = fmaf(v, v, sq_my); }
        }
        emit_coord_sum_atomic(sc_my, sq_my, s_sum,
                              &sum_ring[s_slot * (DIM + 1)],
                              &sum_ring[((s_slot + 1) % 3) * (DIM + 1)],
                              blk_rank, warp, lane, tid_in_blk);
    }
    grid.sync();
    read_sum_if(valid_r, -1, 0, x);

    if (score_only) {
        if (valid_r) {
            eval_energy_grad_batched<false>(x, nullptr, ep, clash, n_clash, sh_sum_c, sh_sum_sq,
                                            &blk_E[e_ping * MAX_BLKS_PER_R], s_warp, blk_rank, blks_per_r);
        }
        grid.sync();
        double E = reduce_E(valid_r);
        if (valid_r && blk_rank == 0 && tid_in_blk == 0) p_sc->last_E = E;
        return;
    }

    if (valid_r) {
        eval_energy_grad_batched<true>(x, g, ep, clash, n_clash, sh_sum_c, sh_sum_sq,
                                       &blk_E[e_ping * MAX_BLKS_PER_R], s_warp, blk_rank, blks_per_r);
    }
    grid.sync();
    double E_cur = reduce_E(valid_r);
    double E_prev = 1e300;

    // Recompute gg, Sg, Yg for stage entry gradient
    {
        if (valid_r) {
            const int M = sh.n_stored;
            const int n_dots = 1 + 2 * M;
            if (blk_rank == 0) {
                float* clr = &dots_ring[((d_slot + 1) % 3) * MAX_DOTS];
                for (int k = tid_in_blk; k < MAX_DOTS; k += BLOCK_THREADS) clr[k] = 0.f;
            }
            if (blk_rank < n_blk_dof) {
                float gg_f = 0.f;
                for (int idx = tid; idx < D_total; idx += total_threads) { float gi = g[idx]; gg_f = fmaf(gi, gi, gg_f); }
                float gg_w = warp_reduce_sum_f(gg_f);
                if (lane == 0) s_dots[warp][0] = gg_w;
                for (int p = 0; p < M; ++p) {
                    int sl = sh.ring[p];
                    const float* sp = &s_buf[(size_t)sl * D_total];
                    const float* yp = &y_buf[(size_t)sl * D_total];
                    float sg_f = 0.f, yg_f = 0.f;
                    for (int idx = tid; idx < D_total; idx += total_threads) {
                        float gi = g[idx]; sg_f = fmaf(sp[idx], gi, sg_f); yg_f = fmaf(yp[idx], gi, yg_f);
                    }
                    float r_sg = warp_reduce_sum_f(sg_f), r_yg = warp_reduce_sum_f(yg_f);
                    if (lane == 0) { s_dots[warp][1 + p] = r_sg; s_dots[warp][1 + M + p] = r_yg; }
                }
                __syncthreads();
                if (tid_in_blk < n_dots) {
                    float tot = 0.f;
                    #pragma unroll
                    for (int w = 0; w < BLOCK_WARPS; ++w) tot += s_dots[w][tid_in_blk];
                    atomicAdd(&dots_ring[d_slot * MAX_DOTS + tid_in_blk], tot);
                }
            }
        }
        grid.sync();
        if (valid_r) {
            const int M = sh.n_stored;
            const float* dr = &dots_ring[d_slot * MAX_DOTS];
            if (tid_in_blk == 0) {
                sh.gg = (double)dr[0];
                for (int p = 0; p < M; ++p) {
                    int sl = sh.ring[p];
                    sh.Sg[sl] = (double)dr[1 + p];
                    sh.Yg[sl] = (double)dr[1 + M + p];
                }
            }
            d_slot = (d_slot + 1) % 3;
        }
        __syncthreads();
    }

    auto reduce_E_of = [&](int k, int ping) -> double {
        double v = 0.0;
        const double* be = bbuf.blk_E + (size_t)k * 2 * MAX_BLKS_PER_R + ping * MAX_BLKS_PER_R;
        for (int b = lane; b < blks_per_r; b += 32) v += be[b];
        v = warp_reduce_sum_d(v);
        return __shfl_sync(0xffffffff, v, 0);
    };

    int it = 0;
    int my_iters = 0, my_ls = 0, my_evals = 1;
    bool my_done = !valid_r || !is_finite_d(E_cur) || !is_finite_d(sh.gg);
    const double ftol = (double)ftol_f;
    double e_hist[8]; int eh_len = 1, eh_pos = 1;
    if (nm_win > 8) nm_win = 8;
    if (nm_win < 1) nm_win = 1;
    e_hist[0] = E_cur;
    __shared__ int sh_any_ls;
    __shared__ double sh_E_all[MAX_RESTARTS];

    while (it < stage_iters) {
        if (valid_r && !my_done) {
            if (warp == 0) {
                int stop_reg = 0;
                if (lane == 0) {
                    double gnorm = sqrt(sh.gg);
                    double dE = fabs(E_cur - E_prev);
                    double scale = fmax(fmax(fabs(E_cur), fabs(E_prev)), 1.0);
                    bool e_conv = (it > 0) && (dE / scale < ftol);
                    stop_reg = (!is_finite_d(gnorm) || !is_finite_d(E_cur) || gnorm <= (double)tol || e_conv) ? 1 : 0;
                    sh_stop = stop_reg;
                }
                stop_reg = __shfl_sync(0xffffffff, stop_reg, 0);
                if (!stop_reg) {
                    compute_symbolic_lbfgs_pure_fp32(sh, sh_cg, sh_as, sh_ay, sh_slope, lane);
                }
            }
            __syncthreads();
            if (sh_stop) my_done = true;
        }
        double E_ref = E_cur;
        if (nm_win > 1) { for (int h = 0; h < eh_len; ++h) if (e_hist[h] > E_ref) E_ref = e_hist[h]; }
        if (valid_r && blk_rank == 0 && tid_in_blk == 0) {
            bbuf.ctrl[r] = my_done ? 1 : 0;
            bbuf.ctrl_E[r * 2 + 0] = my_done ? 1e300 : E_ref;
            bbuf.ctrl_E[r * 2 + 1] = my_done ? 0.0 : ((double)c1 * sh_slope);
        }

        // Pass 2: d, x_try = x + d, g_try = 0, coord sum
        const bool emit_pass2 = !my_done;
        if (emit_pass2 && blk_rank < n_blk_dof) {
            const int M = sh.n_stored;
            const float cg_f = sh_cg;
            float sc_my = 0.f, sq_my = 0.f;
            for (int idx = tid; idx < D_total; idx += total_threads) {
                float di = cg_f * g[idx];
                for (int p = 0; p < M; ++p) {
                    int sl = sh.ring[p];
                    di = fmaf(sh_as[p], s_buf[(size_t)sl * D_total + idx], di);
                    di = fmaf(sh_ay[p], y_buf[(size_t)sl * D_total + idx], di);
                }
                d[idx] = di;
                float xt = x[idx] + di;
                x_try[idx] = xt;
                g_try[idx] = 0.f;
                if (!is_finite_f(xt)) { sq_my = NAN; }
                else if (!ep.skip_opt || !ep.skip_opt[idx / DIM]) { sc_my += xt; sq_my = fmaf(xt, xt, sq_my); }
            }
            emit_coord_sum_atomic(sc_my, sq_my, s_sum,
                                  &sum_ring[s_slot * (DIM + 1)],
                                  &sum_ring[((s_slot + 1) % 3) * (DIM + 1)],
                                  blk_rank, warp, lane, tid_in_blk);
        }
        grid.sync(); // SYNC #1

        bool all_done = true;
        for (int k = 0; k < R; ++k) if (bbuf.ctrl[k] == 0) { all_done = false; break; }
        if (all_done) break;

        read_sum_if(emit_pass2, it, 1, x_try);

        if (!my_done) {
            eval_energy_grad_batched<true>(x_try, g_try, ep, clash, n_clash, sh_sum_c, sh_sum_sq,
                                           &blk_E[e_ping * MAX_BLKS_PER_R], s_warp, blk_rank, blks_per_r);
        }
        grid.sync(); // SYNC #2

        if (warp == 0) {
            int any_ls = 0;
            for (int k = 0; k < R; ++k) {
                double Ek = (bbuf.ctrl[k] == 0) ? reduce_E_of(k, e_ping) : 0.0;
                if (lane == 0) {
                    sh_E_all[k] = Ek;
                    if (bbuf.ctrl[k] == 0) {
                        double thresh = bbuf.ctrl_E[k * 2 + 0] + bbuf.ctrl_E[k * 2 + 1];
                        if (!(is_finite_d(Ek) && Ek <= thresh)) any_ls = 1;
                    }
                }
            }
            if (lane == 0) sh_any_ls = any_ls;
        }
        __syncthreads();
        e_ping ^= 1;

        double E_try = valid_r ? sh_E_all[rr] : 0.0;
        if (!my_done) my_evals++;
        bool accepted = my_done || (is_finite_d(E_try) && (E_try <= E_ref + (double)c1 * sh_slope));
        bool needed_ls = !accepted;
        bool any_need_ls = (sh_any_ls != 0);

        if (any_need_ls) {
            int acc_mask = 0;
            for (int k = 0; k < R; ++k) {
                if (bbuf.ctrl[k] != 0) acc_mask |= (1 << k);
                else {
                    double Ek = sh_E_all[k];
                    double thresh = bbuf.ctrl_E[k * 2 + 0] + bbuf.ctrl_E[k * 2 + 1];
                    if (is_finite_d(Ek) && Ek <= thresh) acc_mask |= (1 << k);
                }
            }
            const int full_mask = (1 << R) - 1;
            double alpha = 0.5;
            for (int ls = 1; ls < max_ls && acc_mask != full_mask; ++ls) {
                const bool emit_ls = !accepted;
                if (emit_ls && blk_rank < n_blk_dof) {
                    float af = (float)alpha, sc_my = 0.f, sq_my = 0.f;
                    for (int idx = tid; idx < D_total; idx += total_threads) {
                        float xt = fmaf(af, d[idx], x[idx]);
                        x_try[idx] = xt;
                        if (!is_finite_f(xt)) { sq_my = NAN; }
                        else if (!ep.skip_opt || !ep.skip_opt[idx / DIM]) { sc_my += xt; sq_my = fmaf(xt, xt, sq_my); }
                    }
                    emit_coord_sum_atomic(sc_my, sq_my, s_sum,
                                          &sum_ring[s_slot * (DIM + 1)],
                                          &sum_ring[((s_slot + 1) % 3) * (DIM + 1)],
                                          blk_rank, warp, lane, tid_in_blk);
                }
                grid.sync();
                // ONLY restarts that emitted read & advance s_slot -> preserves accepted restarts' sh_sum_c/sq & ring invariant!
                read_sum_if(emit_ls, it, 2, x_try);
                if (!accepted) {
                    my_ls++; my_evals++;
                    eval_energy_grad_batched<false>(x_try, nullptr, ep, clash, n_clash, sh_sum_c, sh_sum_sq,
                                                    &blk_E[e_ping * MAX_BLKS_PER_R], s_warp, blk_rank, blks_per_r);
                }
                grid.sync();
                if (warp == 0) {
                    for (int k = 0; k < R; ++k) {
                        if (!(acc_mask & (1 << k))) {
                            double Ek = reduce_E_of(k, e_ping);
                            if (lane == 0) sh_E_all[k] = Ek;
                        }
                    }
                }
                __syncthreads();
                e_ping ^= 1;
                for (int k = 0; k < R; ++k) {
                    if (!(acc_mask & (1 << k))) {
                        double Ek = sh_E_all[k];
                        double thresh = bbuf.ctrl_E[k * 2 + 0] + alpha * bbuf.ctrl_E[k * 2 + 1];
                        if (is_finite_d(Ek) && Ek <= thresh) acc_mask |= (1 << k);
                    }
                }
                if (!accepted) {
                    E_try = sh_E_all[rr];
                    if (acc_mask & (1 << rr)) accepted = true;
                }
                alpha *= 0.5;
            }
            const bool emit_fb = (needed_ls && !accepted);
            if (needed_ls) {
                if (!accepted && blk_rank < n_blk_dof) {
                    // Safe bounded steepest-descent fallback step when all Armijo trials fail
                    const float gnorm_f = sqrtf(fmaxf((float)sh.gg, 1e-30f));
                    const float step_fb = fminf(1e-4f, 0.1f / fmaxf(gnorm_f, 1.0f));
                    float sc_my = 0.f, sq_my = 0.f;
                    for (int idx = tid; idx < D_total; idx += total_threads) {
                        const float gv = g[idx];
                        float xt = is_finite_f(gv) ? (x[idx] - step_fb * gv) : NAN;
                        x_try[idx] = xt; g_try[idx] = 0.f;
                        if (!is_finite_f(xt)) { sq_my = NAN; }
                        else if (!ep.skip_opt || !ep.skip_opt[idx / DIM]) { sc_my += xt; sq_my = fmaf(xt, xt, sq_my); }
                    }
                    emit_coord_sum_atomic(sc_my, sq_my, s_sum,
                                          &sum_ring[s_slot * (DIM + 1)],
                                          &sum_ring[((s_slot + 1) % 3) * (DIM + 1)],
                                          blk_rank, warp, lane, tid_in_blk);
                } else if (accepted) {
                    for (int idx = tid; idx < D_total; idx += total_threads) g_try[idx] = 0.f;
                }
            }
            grid.sync();
            // ONLY unaccepted fallback restarts emitted -> accepted restarts keep exact sh_sum_c/sq & zeroed sum_ring[s_slot]!
            read_sum_if(emit_fb, it, 3, x_try);

            if (needed_ls) {
                my_evals++;
                eval_energy_grad_batched<true>(x_try, g_try, ep, clash, n_clash, sh_sum_c, sh_sum_sq,
                                               &blk_E[e_ping * MAX_BLKS_PER_R], s_warp, blk_rank, blks_per_r);
            }
            grid.sync();
            double Et_fin = reduce_E(needed_ls);
            if (needed_ls) E_try = Et_fin;
        }

        // Nonfinite guard (P1-7): never commit a nonfinite trial step into x/g!
        if (!my_done && !is_finite_d(E_try)) {
            my_done = true;
        }

        // Pass 1: update x, g, s_buf, y_buf and reduce L-BFGS inner products
        {
            if (!my_done) {
                const int M = sh.n_stored;
                const int fs = sh.free_slot;
                const int n_dots = 6 + 6 * M;
                if (blk_rank == 0) {
                    float* clr = &dots_ring[((d_slot + 1) % 3) * MAX_DOTS];
                    for (int k = tid_in_blk; k < MAX_DOTS; k += BLOCK_THREADS) clr[k] = 0.f;
                }
                if (blk_rank < n_blk_dof) {
                    float* sk_buf = &s_buf[(size_t)fs * D_total];
                    float* yk_buf = &y_buf[(size_t)fs * D_total];
                    float sy_a = 0.f, ss_a = 0.f, yy_a = 0.f, gg_a = 0.f, sg_a = 0.f, yg_a = 0.f;
                    for (int idx = tid; idx < D_total; idx += total_threads) {
                        float xn = x_try[idx], gn = g_try[idx];
                        float sk = xn - x[idx], yk = gn - g[idx];
                        x[idx] = xn; g[idx] = gn;
                        sk_buf[idx] = sk; yk_buf[idx] = yk;
                        sy_a = fmaf(sk, yk, sy_a); ss_a = fmaf(sk, sk, ss_a); yy_a = fmaf(yk, yk, yy_a);
                        gg_a = fmaf(gn, gn, gg_a); sg_a = fmaf(sk, gn, sg_a); yg_a = fmaf(yk, gn, yg_a);
                    }
                    float r0 = warp_reduce_sum_f(sy_a), r1 = warp_reduce_sum_f(ss_a), r2 = warp_reduce_sum_f(yy_a);
                    float r3 = warp_reduce_sum_f(gg_a), r4 = warp_reduce_sum_f(sg_a), r5 = warp_reduce_sum_f(yg_a);
                    if (lane == 0) {
                        s_dots[warp][0] = r0; s_dots[warp][1] = r1; s_dots[warp][2] = r2;
                        s_dots[warp][3] = r3; s_dots[warp][4] = r4; s_dots[warp][5] = r5;
                    }
                    for (int p = 0; p < M; ++p) {
                        int sl = sh.ring[p];
                        const float* sp = &s_buf[(size_t)sl * D_total];
                        const float* yp = &y_buf[(size_t)sl * D_total];
                        float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f, d4 = 0.f, d5 = 0.f;
                        for (int idx = tid; idx < D_total; idx += total_threads) {
                            float sk = sk_buf[idx], yk = yk_buf[idx], gn = g[idx];
                            float sv = sp[idx], yv = yp[idx];
                            d0 = fmaf(sv, sk, d0); d1 = fmaf(sv, yk, d1); d2 = fmaf(yv, sk, d2);
                            d3 = fmaf(yv, yk, d3); d4 = fmaf(sv, gn, d4); d5 = fmaf(yv, gn, d5);
                        }
                        d0 = warp_reduce_sum_f(d0); d1 = warp_reduce_sum_f(d1); d2 = warp_reduce_sum_f(d2);
                        d3 = warp_reduce_sum_f(d3); d4 = warp_reduce_sum_f(d4); d5 = warp_reduce_sum_f(d5);
                        if (lane == 0) {
                            int b = 6 + 6 * p;
                            s_dots[warp][b+0] = d0; s_dots[warp][b+1] = d1; s_dots[warp][b+2] = d2;
                            s_dots[warp][b+3] = d3; s_dots[warp][b+4] = d4; s_dots[warp][b+5] = d5;
                        }
                    }
                    __syncthreads();
                    if (tid_in_blk < n_dots) {
                        float tot = 0.f;
                        #pragma unroll
                        for (int w = 0; w < BLOCK_WARPS; ++w) tot += s_dots[w][tid_in_blk];
                        atomicAdd(&dots_ring[d_slot * MAX_DOTS + tid_in_blk], tot);
                    }
                }
            }
            grid.sync(); // SYNC #3

            if (!my_done) {
                const int M = sh.n_stored;
                const int fs = sh.free_slot;
                const float* dr = &dots_ring[d_slot * MAX_DOTS];
                if (warp == 0) {
                    const double sy = (double)dr[0];
                    const double ss = (double)dr[1];
                    const double yy = (double)dr[2];
                    if (lane == 0) {
                        sh.gg = (double)dr[3];
                        for (int p = 0; p < M; ++p) {
                            int sl = sh.ring[p];
                            sh.Sg[sl] = (double)dr[6 + 6 * p + 4];
                            sh.Yg[sl] = (double)dr[6 + 6 * p + 5];
                        }
                    }
                    __syncwarp();
                    if (is_finite_d(sy) && is_finite_d(ss) && is_finite_d(yy) && sy > 1e-10 * sqrt(ss * yy + 1e-30)) {
                        const float sig_f = sqrtf(fmaxf((float)ss, 1e-30f));
                        const float tau_f = sqrtf(fmaxf((float)yy, 1e-30f));
                        const float inv_sig_f = 1.0f / sig_f;
                        const float inv_tau_f = 1.0f / tau_f;
                        if (lane == 0) {
                            sh.SS[fs][fs] = ss; sh.SY[fs][fs] = sy; sh.YY[fs][fs] = yy;
                            sh.rho[fs] = 1.0 / sy;
                            sh.Sg[fs] = (double)dr[4]; sh.Yg[fs] = (double)dr[5];
                            sh.sig[fs] = sig_f; sh.tau[fs] = tau_f;
                            sh.inv_sig[fs] = inv_sig_f; sh.inv_tau[fs] = inv_tau_f;
                            sh.SS_n[fs][fs] = 1.0f;
                            sh.SY_n[fs][fs] = (float)sy * inv_sig_f * inv_tau_f;
                            sh.YY_n[fs][fs] = 1.0f;
                            sh.rho_n[fs] = 1.0f / fmaxf(sh.SY_n[fs][fs], 1e-30f);
                        }
                        __syncwarp();
                        if (lane < M) {
                            int sl = sh.ring[lane];
                            int b = 6 + 6 * lane;
                            double v_ss = (double)dr[b + 0];
                            double v_sy_old_new = (double)dr[b + 1];
                            double v_sy_new_old = (double)dr[b + 2];
                            double v_yy = (double)dr[b + 3];
                            sh.SS[sl][fs] = v_ss; sh.SS[fs][sl] = v_ss;
                            sh.SY[sl][fs] = v_sy_old_new; sh.SY[fs][sl] = v_sy_new_old;
                            sh.YY[sl][fs] = v_yy; sh.YY[fs][sl] = v_yy;
                            float ss_n = (float)v_ss * sh.inv_sig[sl] * inv_sig_f;
                            float yy_n = (float)v_yy * sh.inv_tau[sl] * inv_tau_f;
                            sh.SS_n[sl][fs] = ss_n; sh.SS_n[fs][sl] = ss_n;
                            sh.SY_n[sl][fs] = (float)v_sy_old_new * sh.inv_sig[sl] * inv_tau_f;
                            sh.SY_n[fs][sl] = (float)v_sy_new_old * inv_sig_f * sh.inv_tau[sl];
                            sh.YY_n[sl][fs] = yy_n; sh.YY_n[fs][sl] = yy_n;
                        }
                        __syncwarp();
                        if (lane == 0) {
                            if (M < LBFGS_M) {
                                sh.ring[M] = fs;
                                sh.n_stored = M + 1;
                                sh.free_slot = (M + 1 < LBFGS_SLOTS) ? (M + 1) : 0;
                            } else {
                                int evicted = sh.ring[0];
                                for (int p = 0; p < LBFGS_M - 1; ++p) sh.ring[p] = sh.ring[p + 1];
                                sh.ring[LBFGS_M - 1] = fs;
                                sh.free_slot = evicted;
                            }
                        }
                    }
                }
                E_prev = E_cur;
                E_cur = E_try;
                if (nm_win > 1) { e_hist[eh_pos % nm_win] = E_cur; eh_pos++; if (eh_len < nm_win) eh_len++; }
                my_iters++;
                d_slot = (d_slot + 1) % 3;
            }
            __syncthreads();
        }
        it++;
    }

    if (valid_r && blk_rank == 0 && tid_in_blk == 0) {
        sh.last_E = E_cur;
        sh.last_iters += my_iters;
        sh.ls_iters += my_ls;
        sh.eval_calls += my_evals;
        *p_sc = sh;
    }
}

// ============================================================================
// 5. GPU Post-Solve: Center 3D, Place Ligand Centroids, Chiral & Residual Stats
// ============================================================================

__global__ void projectCenterAndLigandsK(
    int N, int R,
    const float* __restrict__ dX8,
    const uint8_t* __restrict__ dTokKind,
    const float* __restrict__ dPin,
    const float* __restrict__ dMean,
    int ligAnchor,
    float* __restrict__ dOut3d)
{
    const int r = blockIdx.x;
    if (r >= R) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float* x8 = dX8 + (size_t)r * N * DIM;
    float* x3 = dOut3d + (size_t)r * N * 3;

    float sx = 0.f, sy = 0.f, sz = 0.f;
    int cnt = 0;
    for (int i = tid; i < N; i += blockDim.x) {
        if (dTokKind[i] != cwmvu::TOK_LIGAND) {
            sx += x8[(size_t)i * DIM + 0];
            sy += x8[(size_t)i * DIM + 1];
            sz += x8[(size_t)i * DIM + 2];
            cnt++;
        }
    }
    sx = warp_reduce_sum_f(sx); sy = warp_reduce_sum_f(sy); sz = warp_reduce_sum_f(sz);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) cnt += __shfl_down_sync(0xffffffff, cnt, off);

    __shared__ float sm[3][8];
    __shared__ int sc[8];
    __shared__ float mean3[3];
    if (lane == 0) { sm[0][warp] = sx; sm[1][warp] = sy; sm[2][warp] = sz; sc[warp] = cnt; }
    __syncthreads();
    if (tid == 0) {
        double tx = 0, ty = 0, tz = 0; int tc = 0;
        for (int w = 0; w < 8; ++w) { tx += sm[0][w]; ty += sm[1][w]; tz += sm[2][w]; tc += sc[w]; }
        double inv = (tc > 0) ? (1.0 / (double)tc) : 0.0;
        mean3[0] = (float)(tx * inv); mean3[1] = (float)(ty * inv); mean3[2] = (float)(tz * inv);
    }
    __syncthreads();

    for (int i = tid; i < N; i += blockDim.x) {
        if (dTokKind[i] != cwmvu::TOK_LIGAND) {
            x3[(size_t)i * 3 + 0] = x8[(size_t)i * DIM + 0] - mean3[0];
            x3[(size_t)i * 3 + 1] = x8[(size_t)i * DIM + 1] - mean3[1];
            x3[(size_t)i * 3 + 2] = x8[(size_t)i * DIM + 2] - mean3[2];
        } else {
            x3[(size_t)i * 3 + 0] = 0.f; x3[(size_t)i * 3 + 1] = 0.f; x3[(size_t)i * 3 + 2] = 0.f;
        }
    }
    __syncthreads();

    if (ligAnchor) {
        for (int i = tid; i < N; i += blockDim.x) {
            if (dTokKind[i] != cwmvu::TOK_LIGAND) continue;
            const float* p_row = dPin + (size_t)i * N;
            const float* m_row = dMean + (size_t)i * N;
            float bw[12]; int bj[12];
            int kcnt = 0;
            float min_w = 1e30f; int min_p = 0;
            for (int j = 0; j < N; ++j) {
                if (dTokKind[j] == cwmvu::TOK_LIGAND) continue;
                const float pin = __ldg(&p_row[j]);
                if (!(pin >= 0.50f)) continue;
                const float w = pin / (__ldg(&m_row[j]) + 1.0f);
                if (kcnt < 12) {
                    bw[kcnt] = w; bj[kcnt] = j;
                    if (w < min_w) { min_w = w; min_p = kcnt; }
                    kcnt++;
                } else if (w > min_w) {
                    bw[min_p] = w; bj[min_p] = j;
                    min_w = bw[0]; min_p = 0;
                    for (int k = 1; k < 12; ++k) if (bw[k] < min_w) { min_w = bw[k]; min_p = k; }
                }
            }
            if (kcnt > 0) {
                float lx = 0.f, ly = 0.f, lz = 0.f, ws = 0.f;
                for (int k = 0; k < kcnt; ++k) {
                    int j = bj[k]; float w = bw[k];
                    lx += w * x3[(size_t)j * 3 + 0];
                    ly += w * x3[(size_t)j * 3 + 1];
                    lz += w * x3[(size_t)j * 3 + 2];
                    ws += w;
                }
                if (ws > 1e-8f) {
                    x3[(size_t)i * 3 + 0] = lx / ws;
                    x3[(size_t)i * 3 + 1] = ly / ws;
                    x3[(size_t)i * 3 + 2] = lz / ws;
                }
            }
        }
    }
}

__global__ void evalChiralAllK(
    int N, int R, int nCh,
    const float* __restrict__ dX3,
    const int* __restrict__ dTokChIdx,
    const ChiralQuartet* __restrict__ dChiral,
    const int* __restrict__ dNChiral,
    int* __restrict__ dChOk,   // [R * nCh]
    int* __restrict__ dChTot)  // [R * nCh]
{
    const int nq = *dNChiral;
    const int r = blockIdx.y;
    const int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= R || q >= nq) return;
    const ChiralQuartet cq = dChiral[q];
    const int cid = dTokChIdx[cq.i0];
    if (cid < 0 || cid >= nCh) return;
    const float* x3 = dX3 + (size_t)r * N * 3;
    const float* p0 = x3 + (size_t)cq.i0 * 3;
    const float* p1 = x3 + (size_t)cq.i1 * 3;
    const float* p2 = x3 + (size_t)cq.i2 * 3;
    const float* p3 = x3 + (size_t)cq.i3 * 3;
    const float v1x = p1[0]-p0[0], v1y = p1[1]-p0[1], v1z = p1[2]-p0[2];
    const float v2x = p2[0]-p1[0], v2y = p2[1]-p1[1], v2z = p2[2]-p1[2];
    const float v3x = p3[0]-p2[0], v3y = p3[1]-p2[1], v3z = p3[2]-p2[2];
    const float vol = (v1y*v2z - v1z*v2y)*v3x + (v1z*v2x - v1x*v2z)*v3y + (v1x*v2y - v1y*v2x)*v3z;
    atomicAdd(&dChTot[(size_t)r * nCh + cid], 1);
    if (cq.sign * vol > 0.f) atomicAdd(&dChOk[(size_t)r * nCh + cid], 1);
}

__global__ void evalResidualsAllK(
    int N, int R, int nCh,
    const float* __restrict__ dX3,
    const int* __restrict__ dAsym,
    const uint8_t* __restrict__ dTokKind,
    const int* __restrict__ dTokChIdx,
    const float* __restrict__ dPin,
    const float* __restrict__ dMean,
    const float* __restrict__ dSd,
    double* __restrict__ dChIntraSq,  // [R * nCh]
    int* __restrict__ dChIntraCnt,    // [R * nCh]
    double* __restrict__ dChInterSq,  // [R * nCh]
    int* __restrict__ dChInterCnt,    // [R * nCh]
    double* __restrict__ dGlobSq,     // [R * 2] (0=intra, 1=inter)
    int* __restrict__ dGlobCnt)       // [R * 2]
{
    const int i = blockIdx.x;
    const int r = blockIdx.y;
    if (i >= N || r >= R || dTokKind[i] == cwmvu::TOK_LIGAND) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int ai = dAsym[i];
    const int ci = dTokChIdx[i];
    const bool pi = (dTokKind[i] == cwmvu::TOK_PROTEIN);
    const float* x3 = dX3 + (size_t)r * N * 3;
    const float xi = x3[(size_t)i * 3 + 0], yi = x3[(size_t)i * 3 + 1], zi = x3[(size_t)i * 3 + 2];
    const float* p_row = dPin + (size_t)i * N;
    const float* m_row = dMean + (size_t)i * N;
    const float* s_row = dSd + (size_t)i * N;

    double loc_intra_sq = 0.0, loc_inter_sq = 0.0, loc_gi_sq = 0.0, loc_ge_sq = 0.0;
    int loc_intra_c = 0, loc_inter_c = 0, loc_gi_c = 0, loc_ge_c = 0;

    for (int j = i + 1 + tid; j < N; j += blockDim.x) {
        if (dTokKind[j] == cwmvu::TOK_LIGAND) continue;
        if (!(__ldg(&p_row[j]) >= 0.70f)) continue;
        const int aj = dAsym[j];
        const bool same = (ai == aj);
        if (same && (j - i) <= 3) continue;
        const float dx = xi - x3[(size_t)j * 3 + 0];
        const float dy = yi - x3[(size_t)j * 3 + 1];
        const float dz = zi - x3[(size_t)j * 3 + 2];
        const float d = sqrtf(dx * dx + dy * dy + dz * dz);
        const float diff = fabsf(d - __ldg(&m_row[j])) - __ldg(&s_row[j]);
        const float e = is_finite_f(diff) ? fmaxf(0.f, diff) : NAN;
        const double e2 = (double)e * (double)e;
        if (same) {
            loc_intra_sq += e2; loc_intra_c++;
            if (pi && dTokKind[j] == cwmvu::TOK_PROTEIN) { loc_gi_sq += e2; loc_gi_c++; }
        } else {
            loc_inter_sq += e2; loc_inter_c++;
            const int cj = dTokChIdx[j];
            if (cj >= 0 && cj < nCh) {
                atomicAdd(&dChInterSq[(size_t)r * nCh + cj], e2);
                atomicAdd(&dChInterCnt[(size_t)r * nCh + cj], 1);
            }
            if (pi && dTokKind[j] == cwmvu::TOK_PROTEIN) { loc_ge_sq += e2; loc_ge_c++; }
        }
    }

    auto wsumd = [](double v) { return warp_reduce_sum_d(v); };
    auto wsumi = [](int v) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
        return v;
    };
    loc_intra_sq = wsumd(loc_intra_sq); loc_inter_sq = wsumd(loc_inter_sq);
    loc_gi_sq = wsumd(loc_gi_sq);       loc_ge_sq = wsumd(loc_ge_sq);
    loc_intra_c = wsumi(loc_intra_c);   loc_inter_c = wsumi(loc_inter_c);
    loc_gi_c = wsumi(loc_gi_c);         loc_ge_c = wsumi(loc_ge_c);

    if (lane == 0) {
        if (ci >= 0 && ci < nCh) {
            if (loc_intra_c > 0) {
                atomicAdd(&dChIntraSq[(size_t)r * nCh + ci], loc_intra_sq);
                atomicAdd(&dChIntraCnt[(size_t)r * nCh + ci], loc_intra_c);
            }
            if (loc_inter_c > 0) {
                atomicAdd(&dChInterSq[(size_t)r * nCh + ci], loc_inter_sq);
                atomicAdd(&dChInterCnt[(size_t)r * nCh + ci], loc_inter_c);
            }
        }
        if (loc_gi_c > 0) {
            atomicAdd(&dGlobSq[r * 2 + 0], loc_gi_sq);
            atomicAdd(&dGlobCnt[r * 2 + 0], loc_gi_c);
        }
        if (loc_ge_c > 0) {
            atomicAdd(&dGlobSq[r * 2 + 1], loc_ge_sq);
            atomicAdd(&dGlobCnt[r * 2 + 1], loc_ge_c);
        }
    }
}

// ============================================================================
// Host isotropic 8D walk init (<0.05ms) & Zero-Leak RAII Two-Slab GPU Workspace
// ============================================================================

static void iso_init_mixed(
    int N, const int* asym_id, const std::vector<uint8_t>& tok_kind,
    uint64_t seed, float* out, double chain_sep = 100.0)
{
    std::fill(out, out + (size_t)N * DIM, 0.0f);
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> n01(0.0, 1.0);
    double step[DIM];
    int chain_idx = 0;
    for (int i = 0; i < N; ++i) {
        if (tok_kind[i] == cwmvu::TOK_LIGAND) continue;
        const double bond = (tok_kind[i] == cwmvu::TOK_NUCLEIC) ? 5.8 : 3.85;
        if (i == 0 || asym_id[i] != asym_id[i - 1] || tok_kind[i - 1] == cwmvu::TOK_LIGAND) {
            if (i > 0 || chain_sep > 25.0) {
                double n2 = 0.0;
                for (int c = 0; c < DIM; ++c) step[c] = n01(rng);
                if (chain_sep > 25.0) {
                    step[chain_idx % DIM] += 3.0 * (((chain_idx / DIM) % 2 == 0) ? 1.0 : -1.0);
                }
                for (int c = 0; c < DIM; ++c) n2 += step[c] * step[c];
                const double sc = chain_sep / std::sqrt(n2 + 1e-12);
                for (int c = 0; c < DIM; ++c) out[(size_t)i * DIM + c] = (float)(step[c] * sc);
                chain_idx++;
            }
            continue;
        }
        double n2 = 0.0;
        for (int c = 0; c < DIM; ++c) { step[c] = n01(rng); n2 += step[c] * step[c]; }
        const double sc = bond / std::sqrt(n2 + 1e-12);
        for (int c = 0; c < DIM; ++c) out[(size_t)i * DIM + c] = out[(size_t)(i - 1) * DIM + c] + (float)(step[c] * sc);
    }
}

static inline size_t align256(size_t n) { return (n + 255ULL) & ~255ULL; }

struct SlabPlanner {
    size_t offset = 0;
    template <typename T>
    size_t reserve(size_t count) {
        size_t pos = offset;
        offset += align256(std::max<size_t>(count, 1) * sizeof(T));
        return pos;
    }
    template <typename T>
    static T* ptrAt(void* base, size_t off) {
        return reinterpret_cast<T*>(static_cast<uint8_t*>(base) + off);
    }
};

// Zero-retention RAII GPU workspace: 2 aligned slabs allocated per call and freed deterministically
// on scope exit -> zero retained VRAM between jobs, zero device/thread leaks, zero ON->OFF drift!
struct ScopedWorkspace {
    cudaStream_t stream = nullptr;
    bool synced = false;
    cwmvu::ScratchAllocFn scratchAlloc = nullptr;
    void* scratchCtx = nullptr;
    void* mainSlab = nullptr;
    void* csrSlab = nullptr;
    bool ownsMain = false;
    bool ownsCsr = false;
    cudaEvent_t ev0 = nullptr, ev1 = nullptr, ev2 = nullptr, ev3 = nullptr;

    float *dPin = nullptr, *dMean = nullptr, *dSd = nullptr, *dQ90 = nullptr;
    uint8_t* dEdgeFlag = nullptr;

    int *dAsym = nullptr, *dChainId = nullptr, *dTokChIdx = nullptr;
    uint8_t *dTokKind = nullptr, *dIsAux = nullptr, *dSkipOpt = nullptr;

    int *dTightDeg = nullptr, *dUbDeg = nullptr, *dBbDeg = nullptr, *dPriorDeg = nullptr;
    int *dTightPtr = nullptr, *dUbPtr = nullptr, *dBbPtr = nullptr, *dPriorPtr = nullptr;
    int *dTotals4 = nullptr, *dNChiral = nullptr, *dBadLogit = nullptr;
    CsrTight* dTightAdj = nullptr;
    CsrUb*    dUbAdj    = nullptr;
    CsrBb*    dBbAdj    = nullptr;
    CsrPrior* dPriorAdj = nullptr;
    ChiralQuartet* dChiral = nullptr;

    BatchedSolverBuffers bbuf{};
    float* dOut3d = nullptr;

    int *dChOk = nullptr, *dChTot = nullptr;
    double *dChIntraSq = nullptr, *dChInterSq = nullptr, *dGlobSq = nullptr;
    int *dChIntraCnt = nullptr, *dChInterCnt = nullptr, *dGlobCnt = nullptr;

    explicit ScopedWorkspace(cudaStream_t s, cwmvu::ScratchAllocFn alloc = nullptr, void* ctx = nullptr)
        : stream(s), scratchAlloc(alloc), scratchCtx(ctx) {}
    ScopedWorkspace(const ScopedWorkspace&) = delete;
    ScopedWorkspace& operator=(const ScopedWorkspace&) = delete;

    ~ScopedWorkspace() {
        if ((ownsMain || ownsCsr) && !synced) {
            (void)cudaStreamSynchronize(stream);
        }
        if (ev0) (void)cudaEventDestroy(ev0);
        if (ev1) (void)cudaEventDestroy(ev1);
        if (ev2) (void)cudaEventDestroy(ev2);
        if (ev3) (void)cudaEventDestroy(ev3);
        if (ownsCsr && csrSlab) (void)cudaFree(csrSlab);
        if (ownsMain && mainSlab) (void)cudaFree(mainSlab);
    }

    static size_t computeMainBytes(int N, int R, int nCh, int k_clash) {
        SlabPlanner sp;
        const size_t nn = (size_t)N * (size_t)N;
        const size_t rD = (size_t)R * (size_t)N * DIM;
        const size_t rc = (size_t)R * (size_t)std::max(1, nCh);
        const size_t cstride = (size_t)N * (size_t)std::max(1, k_clash);
        sp.reserve<float>(nn); sp.reserve<float>(nn); sp.reserve<float>(nn); sp.reserve<float>(nn);
        sp.reserve<uint8_t>(nn);
        sp.reserve<int>(N); sp.reserve<int>(N); sp.reserve<int>(N);
        sp.reserve<uint8_t>(N); sp.reserve<uint8_t>(N); sp.reserve<uint8_t>(N);
        sp.reserve<int>(N); sp.reserve<int>(N); sp.reserve<int>(N); sp.reserve<int>(N);
        sp.reserve<int>(N + 1); sp.reserve<int>(N + 1); sp.reserve<int>(N + 1); sp.reserve<int>(N + 1);
        sp.reserve<int>(4); sp.reserve<int>(1); sp.reserve<int>(1);
        sp.reserve<ChiralQuartet>(N);
        sp.reserve<float>(rD); sp.reserve<float>(rD); sp.reserve<float>(rD);
        sp.reserve<float>(rD); sp.reserve<float>(rD);
        sp.reserve<float>((size_t)LBFGS_SLOTS * rD);
        sp.reserve<float>((size_t)LBFGS_SLOTS * rD);
        sp.reserve<LBFGSScalars>(R);
        sp.reserve<ClashEdge>((size_t)R * cstride);
        sp.reserve<int>(R);
        sp.reserve<double>((size_t)R * 2 * MAX_BLKS_PER_R);
        sp.reserve<float>((size_t)R * 3 * (DIM + 1));
        sp.reserve<float>((size_t)R * 3 * MAX_DOTS);
        sp.reserve<int>(MAX_RESTARTS);
        sp.reserve<double>(MAX_RESTARTS * 2);
        sp.reserve<float>((size_t)R * (size_t)N * 3);
        sp.reserve<int>(rc); sp.reserve<int>(rc);
        sp.reserve<double>(rc); sp.reserve<int>(rc);
        sp.reserve<double>(rc); sp.reserve<int>(rc);
        sp.reserve<double>((size_t)R * 2); sp.reserve<int>((size_t)R * 2);
        return sp.offset;
    }

    bool allocMain(int N, int R, int nCh, int k_clash) {
        SlabPlanner sp;
        const size_t nn = (size_t)N * (size_t)N;
        const size_t rD = (size_t)R * (size_t)N * DIM;
        const size_t rc = (size_t)R * (size_t)std::max(1, nCh);
        const int cstride = N * std::max(1, k_clash);
        bbuf.clash_stride = cstride;

        const size_t oPin = sp.reserve<float>(nn);
        const size_t oMean = sp.reserve<float>(nn);
        const size_t oSd = sp.reserve<float>(nn);
        const size_t oQ90 = sp.reserve<float>(nn);
        const size_t oEdgeFlag = sp.reserve<uint8_t>(nn);

        const size_t oAsym = sp.reserve<int>(N);
        const size_t oChainId = sp.reserve<int>(N);
        const size_t oTokChIdx = sp.reserve<int>(N);
        const size_t oTokKind = sp.reserve<uint8_t>(N);
        const size_t oIsAux = sp.reserve<uint8_t>(N);
        const size_t oSkipOpt = sp.reserve<uint8_t>(N);

        const size_t oTightDeg = sp.reserve<int>(N);
        const size_t oUbDeg = sp.reserve<int>(N);
        const size_t oBbDeg = sp.reserve<int>(N);
        const size_t oPriorDeg = sp.reserve<int>(N);
        const size_t oTightPtr = sp.reserve<int>(N + 1);
        const size_t oUbPtr = sp.reserve<int>(N + 1);
        const size_t oBbPtr = sp.reserve<int>(N + 1);
        const size_t oPriorPtr = sp.reserve<int>(N + 1);
        const size_t oTotals4 = sp.reserve<int>(4);
        const size_t oNChiral = sp.reserve<int>(1);
        const size_t oBadLogit = sp.reserve<int>(1);
        const size_t oChiral = sp.reserve<ChiralQuartet>(N);

        const size_t oX = sp.reserve<float>(rD);
        const size_t oG = sp.reserve<float>(rD);
        const size_t oD = sp.reserve<float>(rD);
        const size_t oXTry = sp.reserve<float>(rD);
        const size_t oGTry = sp.reserve<float>(rD);
        const size_t oSBuf = sp.reserve<float>((size_t)LBFGS_SLOTS * rD);
        const size_t oYBuf = sp.reserve<float>((size_t)LBFGS_SLOTS * rD);
        const size_t oSc = sp.reserve<LBFGSScalars>(R);
        const size_t oClash = sp.reserve<ClashEdge>((size_t)R * (size_t)cstride);
        const size_t oNClash = sp.reserve<int>(R);
        const size_t oBlkE = sp.reserve<double>((size_t)R * 2 * MAX_BLKS_PER_R);
        const size_t oSumRing = sp.reserve<float>((size_t)R * 3 * (DIM + 1));
        const size_t oDotsRing = sp.reserve<float>((size_t)R * 3 * MAX_DOTS);
        const size_t oCtrl = sp.reserve<int>(MAX_RESTARTS);
        const size_t oCtrlE = sp.reserve<double>(MAX_RESTARTS * 2);
        const size_t oOut3d = sp.reserve<float>((size_t)R * (size_t)N * 3);

        const size_t oChOk = sp.reserve<int>(rc);
        const size_t oChTot = sp.reserve<int>(rc);
        const size_t oChIntraSq = sp.reserve<double>(rc);
        const size_t oChIntraCnt = sp.reserve<int>(rc);
        const size_t oChInterSq = sp.reserve<double>(rc);
        const size_t oChInterCnt = sp.reserve<int>(rc);
        const size_t oGlobSq = sp.reserve<double>((size_t)R * 2);
        const size_t oGlobCnt = sp.reserve<int>((size_t)R * 2);

        if (scratchAlloc) {
            mainSlab = scratchAlloc("cwmvu.main", sp.offset, scratchCtx);
            if (!mainSlab) return false;
            ownsMain = false;
        } else {
            size_t freeB = 0, totalB = 0;
            if (cudaMemGetInfo(&freeB, &totalB) == cudaSuccess) {
                const size_t estCsr = (size_t)N * 256ULL * 16ULL;
                if (sp.offset + estCsr + (256ULL << 20) > freeB) {
                    return false;
                }
            }
            cudaError_t err = cudaMalloc(&mainSlab, sp.offset);
            if (err != cudaSuccess) {
                if (err == cudaErrorMemoryAllocation) (void)cudaGetLastError();
                mainSlab = nullptr;
                return false;
            }
            ownsMain = true;
        }
        dPin = SlabPlanner::ptrAt<float>(mainSlab, oPin);
        dMean = SlabPlanner::ptrAt<float>(mainSlab, oMean);
        dSd = SlabPlanner::ptrAt<float>(mainSlab, oSd);
        dQ90 = SlabPlanner::ptrAt<float>(mainSlab, oQ90);
        dEdgeFlag = SlabPlanner::ptrAt<uint8_t>(mainSlab, oEdgeFlag);

        dAsym = SlabPlanner::ptrAt<int>(mainSlab, oAsym);
        dChainId = SlabPlanner::ptrAt<int>(mainSlab, oChainId);
        dTokChIdx = SlabPlanner::ptrAt<int>(mainSlab, oTokChIdx);
        dTokKind = SlabPlanner::ptrAt<uint8_t>(mainSlab, oTokKind);
        dIsAux = SlabPlanner::ptrAt<uint8_t>(mainSlab, oIsAux);
        dSkipOpt = SlabPlanner::ptrAt<uint8_t>(mainSlab, oSkipOpt);

        dTightDeg = SlabPlanner::ptrAt<int>(mainSlab, oTightDeg);
        dUbDeg = SlabPlanner::ptrAt<int>(mainSlab, oUbDeg);
        dBbDeg = SlabPlanner::ptrAt<int>(mainSlab, oBbDeg);
        dPriorDeg = SlabPlanner::ptrAt<int>(mainSlab, oPriorDeg);
        dTightPtr = SlabPlanner::ptrAt<int>(mainSlab, oTightPtr);
        dUbPtr = SlabPlanner::ptrAt<int>(mainSlab, oUbPtr);
        dBbPtr = SlabPlanner::ptrAt<int>(mainSlab, oBbPtr);
        dPriorPtr = SlabPlanner::ptrAt<int>(mainSlab, oPriorPtr);
        dTotals4 = SlabPlanner::ptrAt<int>(mainSlab, oTotals4);
        dNChiral = SlabPlanner::ptrAt<int>(mainSlab, oNChiral);
        dBadLogit = SlabPlanner::ptrAt<int>(mainSlab, oBadLogit);
        dChiral = SlabPlanner::ptrAt<ChiralQuartet>(mainSlab, oChiral);

        bbuf.x = SlabPlanner::ptrAt<float>(mainSlab, oX);
        bbuf.g = SlabPlanner::ptrAt<float>(mainSlab, oG);
        bbuf.d = SlabPlanner::ptrAt<float>(mainSlab, oD);
        bbuf.x_try = SlabPlanner::ptrAt<float>(mainSlab, oXTry);
        bbuf.g_try = SlabPlanner::ptrAt<float>(mainSlab, oGTry);
        bbuf.s_buf = SlabPlanner::ptrAt<float>(mainSlab, oSBuf);
        bbuf.y_buf = SlabPlanner::ptrAt<float>(mainSlab, oYBuf);
        bbuf.sc = SlabPlanner::ptrAt<LBFGSScalars>(mainSlab, oSc);
        bbuf.clash = SlabPlanner::ptrAt<ClashEdge>(mainSlab, oClash);
        bbuf.d_n_clash = SlabPlanner::ptrAt<int>(mainSlab, oNClash);
        bbuf.blk_E = SlabPlanner::ptrAt<double>(mainSlab, oBlkE);
        bbuf.sum_ring = SlabPlanner::ptrAt<float>(mainSlab, oSumRing);
        bbuf.dots_ring = SlabPlanner::ptrAt<float>(mainSlab, oDotsRing);
        bbuf.ctrl = SlabPlanner::ptrAt<int>(mainSlab, oCtrl);
        bbuf.ctrl_E = SlabPlanner::ptrAt<double>(mainSlab, oCtrlE);
        dOut3d = SlabPlanner::ptrAt<float>(mainSlab, oOut3d);

        dChOk = SlabPlanner::ptrAt<int>(mainSlab, oChOk);
        dChTot = SlabPlanner::ptrAt<int>(mainSlab, oChTot);
        dChIntraSq = SlabPlanner::ptrAt<double>(mainSlab, oChIntraSq);
        dChIntraCnt = SlabPlanner::ptrAt<int>(mainSlab, oChIntraCnt);
        dChInterSq = SlabPlanner::ptrAt<double>(mainSlab, oChInterSq);
        dChInterCnt = SlabPlanner::ptrAt<int>(mainSlab, oChInterCnt);
        dGlobSq = SlabPlanner::ptrAt<double>(mainSlab, oGlobSq);
        dGlobCnt = SlabPlanner::ptrAt<int>(mainSlab, oGlobCnt);

        CWMVU_TRY(cudaEventCreate(&ev0));
        CWMVU_TRY(cudaEventCreate(&ev1));
        CWMVU_TRY(cudaEventCreate(&ev2));
        CWMVU_TRY(cudaEventCreate(&ev3));
        return true;
    }

    bool allocCsr(int nTight, int nUb, int nBb, int nPrior) {
        SlabPlanner sp;
        const size_t oT = sp.reserve<CsrTight>((size_t)std::max(1, nTight));
        const size_t oU = sp.reserve<CsrUb>((size_t)std::max(1, nUb));
        const size_t oB = sp.reserve<CsrBb>((size_t)std::max(1, nBb));
        const size_t oP = sp.reserve<CsrPrior>((size_t)std::max(1, nPrior));
        if (scratchAlloc) {
            csrSlab = scratchAlloc("cwmvu.csr", sp.offset, scratchCtx);
            if (!csrSlab) return false;
            ownsCsr = false;
        } else {
            cudaError_t err = cudaMalloc(&csrSlab, sp.offset);
            if (err != cudaSuccess) {
                if (err == cudaErrorMemoryAllocation) (void)cudaGetLastError();
                csrSlab = nullptr;
                return false;
            }
            ownsCsr = true;
        }
        dTightAdj = SlabPlanner::ptrAt<CsrTight>(csrSlab, oT);
        dUbAdj    = SlabPlanner::ptrAt<CsrUb>(csrSlab, oU);
        dBbAdj    = SlabPlanner::ptrAt<CsrBb>(csrSlab, oB);
        dPriorAdj = SlabPlanner::ptrAt<CsrPrior>(csrSlab, oP);
        return true;
    }
};

static inline int parseIntEnv(const char* k, int def) {
    const char* v = getenv(k);
    if (!v || !*v) return def;
    char* end = nullptr;
    long val = std::strtol(v, &end, 10);
    if (end == v || val < INT_MIN || val > INT_MAX) return def;
    return (int)val;
}

static inline float parseFloatEnv(const char* k, float def) {
    const char* v = getenv(k);
    if (!v || !*v) return def;
    char* end = nullptr;
    float val = std::strtof(v, &end);
    if (end == v || !is_finite_f_host(val)) return def;
    return val;
}

static inline float finiteOr(float v, float def) {
    return is_finite_f_host(v) ? v : def;
}

} // namespace cwmvu_impl

// ============================================================================
// Public API (namespace cwmvu)
// ============================================================================

namespace cwmvu {

Config configFromEnv() {
    Config c;
    // Fast OFF exit (P2-1): literally one getenv() call when disabled!
    const char* mv = getenv("AF3_CWMVU");
    if (!mv || !*mv) return c;
    const int m = cwmvu_impl::parseIntEnv("AF3_CWMVU", 0);
    if (m <= 0) return c;
    if (m != 1 && m != 2) {
        fprintf(stderr, "CWMVU: ignoring unsupported AF3_CWMVU=%d (supported: 0, 1, 2)\n", m);
        return c;
    }
    c.mode         = m;
    c.iters        = cwmvu_impl::parseIntEnv("AF3_CWMVU_ITERS", c.iters);
    c.restarts     = std::clamp(cwmvu_impl::parseIntEnv("AF3_CWMVU_RESTARTS", c.restarts), 1, cwmvu_impl::MAX_RESTARTS);
    c.nFine        = std::max(6, cwmvu_impl::parseIntEnv("AF3_CWMVU_NFINE", c.nFine));
    c.nFineLarge   = std::max(6, cwmvu_impl::parseIntEnv("AF3_CWMVU_NFINE_LARGE", c.nFineLarge));
    c.largeCut     = std::max(1, cwmvu_impl::parseIntEnv("AF3_CWMVU_LARGE_CUT", c.largeCut));
    c.splitAt      = std::max(0.0f, cwmvu_impl::parseFloatEnv("AF3_CWMVU_SPLIT_AT", c.splitAt));
    c.coarseRate   = std::clamp(cwmvu_impl::parseFloatEnv("AF3_CWMVU_COARSE_RATE", c.coarseRate), 0.5f, 10.0f);
    c.minSteps     = std::clamp(cwmvu_impl::parseIntEnv("AF3_CWMVU_MIN_STEPS", c.minSteps), 8, 200);
    c.maxSteps     = std::clamp(cwmvu_impl::parseIntEnv("AF3_CWMVU_MAX_STEPS", c.maxSteps), c.minSteps, 200);
    c.tightSigma   = std::clamp(cwmvu_impl::parseFloatEnv("AF3_CWMVU_TIGHT_SIGMA", c.tightSigma), 4.0f, 64.0f);
    c.looseSigma   = std::clamp(cwmvu_impl::parseFloatEnv("AF3_CWMVU_LOOSE_SIGMA", c.looseSigma), c.tightSigma, 5120.0f);
    c.ligSigma     = std::clamp(cwmvu_impl::parseFloatEnv("AF3_CWMVU_LIG_SIGMA", c.ligSigma), 4.0f, 5120.0f);
    c.naSigma      = std::clamp(cwmvu_impl::parseFloatEnv("AF3_CWMVU_NA_SIGMA", c.naSigma), 4.0f, 5120.0f);
    c.blendAlpha   = std::clamp(cwmvu_impl::parseFloatEnv("AF3_CWMVU_BLEND", c.blendAlpha), 0.0f, 1.0f);
    c.ligAnchor    = cwmvu_impl::parseIntEnv("AF3_CWMVU_LIG_ANCHOR", c.ligAnchor) ? 1 : 0;
    c.noStep0Churn = cwmvu_impl::parseIntEnv("AF3_CWMVU_NO_STEP0_CHURN", c.noStep0Churn) ? 1 : 0;
    c.gamma0       = cwmvu_impl::parseFloatEnv("AF3_CWMVU_GAMMA0", c.gamma0);
    c.gammaLo      = cwmvu_impl::parseFloatEnv("AF3_CWMVU_GAMMA_LO", c.gammaLo);
    c.gammaCut     = std::max(0.0f, cwmvu_impl::parseFloatEnv("AF3_CWMVU_GAMMA_CUT", c.gammaCut));
    c.gammaAdapt   = cwmvu_impl::parseIntEnv("AF3_CWMVU_GAMMA_ADAPT", c.gammaAdapt) ? 1 : 0;
    c.fbInter      = cwmvu_impl::parseFloatEnv("AF3_CWMVU_FALLBACK_INTER", c.fbInter);
    c.forceSigma0  = std::max(0.0f, cwmvu_impl::parseFloatEnv("AF3_CWMVU_FORCE_SIGMA0", c.forceSigma0));
    c.forceSteps   = std::max(0, cwmvu_impl::parseIntEnv("AF3_CWMVU_FORCE_STEPS", c.forceSteps));
    c.verbose      = cwmvu_impl::parseIntEnv("AF3_CWMVU_VERBOSE", c.verbose) ? 1 : 0;
    return c;
}

size_t estimateRequiredBytes(int N, int bins, int restarts) {
    if (N < 8 || N > cwmvu_impl::MAX_TOKENS || bins < 3 || bins > 128) return 0;
    const int R = std::clamp(restarts, 1, cwmvu_impl::MAX_RESTARTS);
    const size_t nn = (size_t)N * (size_t)N;
    // disto.logits + disto.half (caller) + main workspace slab + conservative CSR slab
    const size_t distoBytes = 2ULL * nn * (size_t)bins * sizeof(float);
    const size_t mainBytes  = cwmvu_impl::ScopedWorkspace::computeMainBytes(N, R, std::min(N, 64), cwmvu_impl::K_CLASH_MAX);
    const size_t csrEst     = (size_t)N * 256ULL * 16ULL;
    return distoBytes + mainBytes + csrEst + cwmvu_impl::VRAM_SAFETY_HEADROOM;
}

bool buildPlanFromDistogram(
    const float* dLogits, int N, int bins, int dense,
    const int* hAsymId, const int* hAtomNameChars, const float* hPredMask,
    const int* hIsLigand, const int* hIsDna, const int* hIsRna,
    uint64_t baseSeed, const Config& cfgIn, Plan& out, cudaStream_t stream,
    ScratchAllocFn scratchAlloc, void* scratchCtx)
{
    out = Plan{};

    // Strict public API argument validation (P1-12)
    if ((cfgIn.mode != 1 && cfgIn.mode != 2) ||
        !dLogits || !hAsymId || !hAtomNameChars || !hPredMask ||
        N < 8 || N > cwmvu_impl::MAX_TOKENS || bins < 3 || bins > 128 || dense <= 0) {
        return false;
    }
    const size_t nAtomsSz = (size_t)N * (size_t)dense;
    if (nAtomsSz == 0 || nAtomsSz > (size_t)(INT_MAX / 3)) return false;

    // Sanitize & clamp every Config field independently of configFromEnv() (P1-12, P2-8)
    Config cfg = cfgIn;
    const int R = std::clamp(cfg.restarts, 1, cwmvu_impl::MAX_RESTARTS);
    const int eff_iters = (cfg.iters > 0) ? std::clamp(cfg.iters, 35, 10000) : 700;
    cfg.restarts   = R;
    cfg.iters      = eff_iters;
    cfg.nFine      = std::clamp(cfg.nFine, 6, 160);
    cfg.nFineLarge = std::clamp(cfg.nFineLarge, 6, 160);
    cfg.largeCut   = std::max(1, cfg.largeCut);
    cfg.splitAt    = std::max(0.0f, cwmvu_impl::finiteOr(cfg.splitAt, 1.6f));
    cfg.coarseRate = std::clamp(cwmvu_impl::finiteOr(cfg.coarseRate, 2.2f), 0.5f, 10.0f);
    cfg.minSteps   = std::clamp(cfg.minSteps, 8, 200);
    cfg.maxSteps   = std::clamp(cfg.maxSteps, cfg.minSteps, 200);
    cfg.tightSigma = std::clamp(cwmvu_impl::finiteOr(cfg.tightSigma, 16.0f), 4.0f, 64.0f);
    cfg.looseSigma = std::clamp(cwmvu_impl::finiteOr(cfg.looseSigma, 512.0f), cfg.tightSigma, 5120.0f);
    cfg.ligSigma   = std::clamp(cwmvu_impl::finiteOr(cfg.ligSigma, 64.0f), 4.0f, 5120.0f);
    cfg.naSigma    = std::clamp(cwmvu_impl::finiteOr(cfg.naSigma, 64.0f), 4.0f, 5120.0f);
    cfg.blendAlpha = std::clamp(cwmvu_impl::finiteOr(cfg.blendAlpha, 0.7f), 0.0f, 1.0f);
    cfg.gamma0     = cwmvu_impl::finiteOr(cfg.gamma0, 0.6f);
    cfg.gammaLo    = cwmvu_impl::finiteOr(cfg.gammaLo, 0.25f);
    cfg.gammaCut   = std::max(0.0f, cwmvu_impl::finiteOr(cfg.gammaCut, 16.0f));
    cfg.fbInter    = cwmvu_impl::finiteOr(cfg.fbInter, 0.30f);
    cfg.forceSigma0 = std::max(0.0f, cwmvu_impl::finiteOr(cfg.forceSigma0, 0.0f));
    cfg.forceSteps  = std::max(0, cfg.forceSteps);

    auto tAll0 = std::chrono::steady_clock::now();

    // 1. Classify tokens & chains on CPU (<0.1ms)
    std::vector<uint8_t> tokKind(N, TOK_LIGAND), isAux(N, 0), skipOpt(N, 0);
    std::vector<int> chainId(N, 0), tokChIdx(N, -1);
    int nProtTok = 0, nNucTok = 0, nLigTok = 0, nAux = 0;
    for (int tk = 0; tk < N; ++tk) {
        bool hasCA = false, hasN = false, hasC = false, hasC1p = false;
        for (int a = 0; a < dense; ++a) {
            const size_t slot = (size_t)tk * dense + a;
            if (hPredMask[slot] == 0.f) continue;
            char nm[5]; int nl = 0;
            for (int c = 0; c < 4; ++c) {
                int v = hAtomNameChars[slot * 4 + c];
                if (v > 0 && nl < 4) nm[nl++] = (char)(v + 32);
            }
            if (nl == 2 && nm[0] == 'C' && nm[1] == 'A') hasCA = true;
            else if (nl == 1 && nm[0] == 'N') hasN = true;
            else if (nl == 1 && nm[0] == 'C') hasC = true;
            else if ((nl == 3 && nm[0] == 'C' && nm[1] == '1' && nm[2] == '\'') ||
                     (nl == 3 && nm[0] == 'C' && nm[1] == '4' && nm[2] == '\'')) hasC1p = true;
        }
        const bool flagLig = hIsLigand && hIsLigand[tk] != 0;
        const bool flagNa  = (hIsDna && hIsDna[tk] != 0) || (hIsRna && hIsRna[tk] != 0);
        if (flagLig) { tokKind[tk] = TOK_LIGAND; nLigTok++; }
        else if (flagNa) { tokKind[tk] = TOK_NUCLEIC; nNucTok++; }
        else if (hasCA && (hasN || hasC)) { tokKind[tk] = TOK_PROTEIN; nProtTok++; }
        else if (hasC1p) { tokKind[tk] = TOK_NUCLEIC; nNucTok++; }
        else { tokKind[tk] = TOK_LIGAND; nLigTok++; }
        if (tokKind[tk] != TOK_PROTEIN) { isAux[tk] = 1; nAux++; }
        if (tokKind[tk] == TOK_LIGAND) skipOpt[tk] = 1;
    }
    // CW-MVU models protein C-alpha backbone + L-AA chirality + 3D clash edges; nucleic-acid
    // complexes lack 3D clash/chiral constraints and fall back cleanly to stock diffusion.
    if (nNucTok > 0 || nProtTok < 4) return false;
    const int nActive = nProtTok;

    int cid = 0;
    for (int i = 1; i < N; ++i) { if (hAsymId[i] != hAsymId[i - 1]) cid++; chainId[i] = cid; }
    int auxCid = cid + 1;
    for (int i = 0; i < N; ++i) if (isAux[i]) chainId[i] = auxCid++;

    struct ChainInfo {
        int asym = 0; uint8_t kind = TOK_PROTEIN; int len = 0;
        float chiral = 1.f; float intra = 0.f; float inter = 0.f; float sigma = 16.f;
    };
    std::vector<ChainInfo> chains;
    std::unordered_map<int, int> asymToIdx;
    for (int i = 0; i < N; ++i) {
        if (tokKind[i] == TOK_LIGAND) continue;
        int a = hAsymId[i];
        auto it = asymToIdx.find(a);
        if (it == asymToIdx.end()) {
            int idx = (int)chains.size();
            asymToIdx[a] = idx;
            chains.push_back({a, tokKind[i], 0, 1.f, 0.f, 0.f, cfg.tightSigma});
            it = asymToIdx.find(a);
        }
        tokChIdx[i] = it->second;
        chains[it->second].len++;
    }
    const int nCh = std::max(1, (int)chains.size());

    // Query CURRENT device cooperative capability & capacity (P1-1: never hardcode GPU 0 or fabricate capacity!)
    int curDev = -1, coopCap = 0, numSMs = 0, maxPerSM = 0;
    CWMVU_TRY(cudaGetDevice(&curDev));
    CWMVU_TRY(cudaDeviceGetAttribute(&coopCap, cudaDevAttrCooperativeLaunch, curDev));
    CWMVU_TRY(cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, curDev));
    CWMVU_TRY(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &maxPerSM, cwmvu_impl::lbfgs_stage_batched_coop_kernel, cwmvu_impl::BLOCK_THREADS, 0));
    const int maxCoopGridBlks = (coopCap && numSMs > 0 && maxPerSM > 0) ? (numSMs * maxPerSM) : 0;
    if (maxCoopGridBlks < R) {
        if (cfg.verbose) {
            fprintf(stderr, "CWMVU: device %d cooperative capacity %d < R=%d (coop=%d, SMs=%d, occ=%d); skipping\n",
                    curDev, maxCoopGridBlks, R, coopCap, numSMs, maxPerSM);
        }
        return false;
    }

    int k_clash = 16;
    if (nAux > 0 && N > nAux) k_clash = (int)std::lround(16.0 * (double)N / (double)(N - nAux));
    k_clash = std::min(std::min(k_clash, cwmvu_impl::K_CLASH_MAX), std::max(1, N - 1));

    // Allocate transient GPU slab (caller SCRATCH pool when provided, or zero-leak RAII slab) (P1-3)
    cwmvu_impl::ScopedWorkspace ws(stream, scratchAlloc, scratchCtx);
    if (!ws.allocMain(N, R, nCh, k_clash)) {
        if (cfg.verbose) fprintf(stderr, "CWMVU: insufficient VRAM for N=%d R=%d; skipping cleanly\n", N, R);
        return false;
    }

    // 2. GPU Warp-Coalesced Distogram Stats (with nonfinite logit detection)
    CWMVU_TRY(cudaMemsetAsync(ws.dBadLogit, 0, sizeof(int), stream));
    CWMVU_TRY(cudaEventRecord(ws.ev0, stream));
    const size_t nPairs = (size_t)N * ((size_t)N + 1) / 2;
    const int dgBlocks = (int)((nPairs + 7) / 8);
    cwmvu_impl::distogramStatsWarpK<<<dgBlocks, 256, 0, stream>>>(
        dLogits, N, bins, ws.dPin, ws.dMean, ws.dSd, ws.dQ90, ws.dBadLogit);
    CWMVU_TRY(cudaGetLastError());
    CWMVU_TRY(cudaEventRecord(ws.ev1, stream));

    // Upload compact N-length metadata + R isotropic 8D inits async (collision-free SplitMix64 seed!)
    auto mix64 = [](uint64_t z) -> uint64_t {
        z += 0x9e3779b97f4a7c15ULL;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    };
    const uint64_t cwSeed = mix64(baseSeed);
    std::vector<float> hInitAll((size_t)R * N * cwmvu_impl::DIM);
    for (int r = 0; r < R; ++r) {
        cwmvu_impl::iso_init_mixed(N, hAsymId, tokKind, cwSeed + (uint64_t)r,
                                   hInitAll.data() + (size_t)r * N * cwmvu_impl::DIM, 100.0);
    }
    CWMVU_TRY(cudaMemcpyAsync(ws.dAsym, hAsymId, N * sizeof(int), cudaMemcpyHostToDevice, stream));
    CWMVU_TRY(cudaMemcpyAsync(ws.dChainId, chainId.data(), N * sizeof(int), cudaMemcpyHostToDevice, stream));
    CWMVU_TRY(cudaMemcpyAsync(ws.dTokChIdx, tokChIdx.data(), N * sizeof(int), cudaMemcpyHostToDevice, stream));
    CWMVU_TRY(cudaMemcpyAsync(ws.dTokKind, tokKind.data(), N * sizeof(uint8_t), cudaMemcpyHostToDevice, stream));
    CWMVU_TRY(cudaMemcpyAsync(ws.dIsAux, isAux.data(), N * sizeof(uint8_t), cudaMemcpyHostToDevice, stream));
    CWMVU_TRY(cudaMemcpyAsync(ws.dSkipOpt, skipOpt.data(), N * sizeof(uint8_t), cudaMemcpyHostToDevice, stream));
    CWMVU_TRY(cudaMemcpyAsync(ws.bbuf.x, hInitAll.data(), hInitAll.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    CWMVU_TRY(cudaMemsetAsync(ws.bbuf.sc, 0, (size_t)R * sizeof(cwmvu_impl::LBFGSScalars), stream));
    CWMVU_TRY(cudaMemsetAsync(ws.bbuf.ctrl, 0, cwmvu_impl::MAX_RESTARTS * sizeof(int), stream));
    CWMVU_TRY(cudaMemsetAsync(ws.bbuf.ctrl_E, 0, cwmvu_impl::MAX_RESTARTS * 2 * sizeof(double), stream));

    // 3. Race-Free 100% GPU Edge Gather + Symmetric CSR Builder
    CWMVU_TRY(cudaMemsetAsync(ws.dEdgeFlag, 0, (size_t)N * N * sizeof(uint8_t), stream));
    CWMVU_TRY(cudaMemsetAsync(ws.dNChiral, 0, sizeof(int), stream));

    const size_t nStrict = (size_t)N * (size_t)(N - 1) / 2;
    const int symBlks = (int)((nStrict + 255) / 256);

    cwmvu_impl::gatherTightUbK<<<N, 256, 0, stream>>>(
        N, 0, ws.dAsym, ws.dTokKind, ws.dSkipOpt, ws.dPin, ws.dSd, ws.dEdgeFlag, 24, 28);
    cwmvu_impl::symmetrizeFlagsK<<<symBlks, 256, 0, stream>>>(N, ws.dEdgeFlag);

    cwmvu_impl::gatherTightUbK<<<N, 256, 0, stream>>>(
        N, 1, ws.dAsym, ws.dTokKind, ws.dSkipOpt, ws.dPin, ws.dSd, ws.dEdgeFlag, 24, 32);
    cwmvu_impl::symmetrizeFlagsK<<<symBlks, 256, 0, stream>>>(N, ws.dEdgeFlag);

    cwmvu_impl::gatherSawK<<<N, 256, 0, stream>>>(
        N, ws.dAsym, ws.dTokKind, ws.dEdgeFlag, 24, 100, 42u);
    cwmvu_impl::symmetrizeFlagsK<<<symBlks, 256, 0, stream>>>(N, ws.dEdgeFlag);

    cwmvu_impl::gatherOobK<<<N, 256, 0, stream>>>(
        N, ws.dAsym, ws.dSkipOpt, ws.dPin, ws.dEdgeFlag, 48, 42u + 99991u);
    cwmvu_impl::symmetrizeFlagsK<<<symBlks, 256, 0, stream>>>(N, ws.dEdgeFlag);

    cwmvu_impl::countCsrAndChiralK<<<N, 256, 0, stream>>>(
        N, ws.dAsym, ws.dTokKind, ws.dSkipOpt, ws.dPin, ws.dMean, ws.dSd, ws.dQ90, ws.dEdgeFlag,
        0.02f, ws.dTightDeg, ws.dUbDeg, ws.dBbDeg, ws.dPriorDeg, ws.dChiral, ws.dNChiral);
    cwmvu_impl::prefixSum4K<<<1, 32, 0, stream>>>(
        N, ws.dTightDeg, ws.dUbDeg, ws.dBbDeg, ws.dPriorDeg,
        ws.dTightPtr, ws.dUbPtr, ws.dBbPtr, ws.dPriorPtr, ws.dTotals4);
    CWMVU_TRY(cudaGetLastError());

    int hTotals[4] = {0, 0, 0, 0}, hNChiral = 0, hBadLogit = 0;
    CWMVU_TRY(cudaMemcpyAsync(hTotals, ws.dTotals4, 4 * sizeof(int), cudaMemcpyDeviceToHost, stream));
    CWMVU_TRY(cudaMemcpyAsync(&hNChiral, ws.dNChiral, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CWMVU_TRY(cudaMemcpyAsync(&hBadLogit, ws.dBadLogit, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CWMVU_TRY(cudaStreamSynchronize(stream));
    if (hBadLogit != 0) {
        ws.synced = true;
        if (cfg.verbose) fprintf(stderr, "CWMVU: nonfinite distogram logits detected; skipping cleanly\n");
        return false;
    }

    if (!ws.allocCsr(hTotals[0], hTotals[1], hTotals[2], hTotals[3])) {
        ws.synced = true;
        if (cfg.verbose) fprintf(stderr, "CWMVU: insufficient VRAM for CSR slab; skipping cleanly\n");
        return false;
    }

    const float prior_cap = 5.0f * std::pow((float)N, 0.4f);
    cwmvu_impl::fillCsrK<<<N, 256, 0, stream>>>(
        N, ws.dAsym, ws.dTokKind, ws.dSkipOpt, ws.dPin, ws.dMean, ws.dSd, ws.dQ90, ws.dEdgeFlag,
        0.02f, 50.0f, 25.0f, prior_cap,
        ws.dTightPtr, ws.dUbPtr, ws.dBbPtr, ws.dPriorPtr,
        ws.dTightAdj, ws.dUbAdj, ws.dBbAdj, ws.dPriorAdj);
    CWMVU_TRY(cudaGetLastError());
    CWMVU_TRY(cudaEventRecord(ws.ev2, stream));

    // 4. Multi-Block Lockstep-Batched Concurrent Cooperative L-BFGS Solver
    cwmvu_impl::EnergyParams ep{};
    ep.N = N; ep.n_active = nActive; ep.skip_opt = ws.dSkipOpt;
    ep.d_n_chiral = ws.dNChiral;
    ep.tight_ptr = ws.dTightPtr; ep.tight_adj = ws.dTightAdj;
    ep.ub_ptr = ws.dUbPtr;       ep.ub_adj = ws.dUbAdj;
    ep.bb_ptr = ws.dBbPtr;       ep.bb_adj = ws.dBbAdj;
    ep.prior_ptr = ws.dPriorPtr; ep.prior_adj = ws.dPriorAdj;
    ep.chiral = ws.dChiral;
    ep.mu_tight = 100.0f; ep.mu_upper = 50.0f; ep.ub_huber_delta = 2.0f;
    ep.mu_bb = 500.0f; ep.mu_repulsion = 1.0f; ep.mu_prior = 0.01f;
    ep.clash_w_soft = 50.0f; ep.clash_w_hard = 2000.0f;
    ep.clash_r1 = 4.5f; ep.clash_r2 = 4.0f;

    // 7-stage uniform annealing schedule (4D-to-3D squeeze + chiral quartets)
    const float lam_sched[7] = {0.0f, 0.005f, 0.02f, 0.1f, 1.0f, 10.0f, 100.0f};
    const float ch_sched[7]  = {0.0f, 80.0f, 150.0f, 150.0f, 100.0f, 20.0f, 0.0f};
    const float w_sched[7]   = {1.f/7.f, 1.f/7.f, 1.f/7.f, 1.f/7.f, 1.f/7.f, 1.f/7.f, 1.f/7.f};
    float tol = 1e-4f, ftol = 1e-10f, c1v = 1e-4f;
    int max_ls = 20, nm_win = 1;
    const dim3 clashGrid((N + 255) / 256, R);

    const int cappedGrid = std::min(cwmvu_impl::MAX_GRID_BLOCKS, maxCoopGridBlks);
    const int maxPerR = cappedGrid / R; // guaranteed >= 1 because maxCoopGridBlks >= R
    const int needPerR = std::max(1, (N + 7) / 8);
    int blks_per_r = std::min(maxPerR, std::min(cwmvu_impl::MAX_BLKS_PER_R, std::max(16, needPerR)));
    blks_per_r = std::max(1, std::min(blks_per_r, maxPerR));
    const int totalGridBlks = blks_per_r * R;
    int R_arg = R;
#ifdef CWMVU_UNIT_TEST
    cwmvu_impl::AuditBuf nullAudit{nullptr, nullptr, 0};
#endif

    auto launchCoop = [&](float lam, float mch, int iters_s, int score_only) -> bool {
        ep.lam_dim = lam;
        ep.mu_chiral = mch;
#ifdef CWMVU_UNIT_TEST
        void* args[] = {&ws.bbuf, &ep, &R_arg, &blks_per_r, &iters_s, &tol, &ftol, &c1v, &max_ls, &score_only, &nm_win, &nullAudit};
#else
        void* args[] = {&ws.bbuf, &ep, &R_arg, &blks_per_r, &iters_s, &tol, &ftol, &c1v, &max_ls, &score_only, &nm_win};
#endif
        CWMVU_TRY(cudaLaunchCooperativeKernel(
            (void*)cwmvu_impl::lbfgs_stage_batched_coop_kernel,
            dim3(totalGridBlks), dim3(cwmvu_impl::BLOCK_THREADS), args, 0, stream));
        return true;
    };

    for (int s = 0; s < 7; ++s) {
        CWMVU_TRY(cudaMemsetAsync(ws.bbuf.d_n_clash, 0, (size_t)R * sizeof(int), stream));
        cwmvu_impl::build_clash_edges_batched_kernel<<<clashGrid, 256, 0, stream>>>(
            ws.bbuf.x, ws.dChainId, ws.dIsAux, N, k_clash, ws.bbuf.clash, ws.bbuf.d_n_clash, ws.bbuf.clash_stride);
        CWMVU_TRY(cudaGetLastError());
        const int st_it = std::max(5, (int)std::lround((float)eff_iters * w_sched[s]));
        if (!launchCoop(lam_sched[s], ch_sched[s], st_it, 0)) return false;
    }
    // Final score pass
    CWMVU_TRY(cudaMemsetAsync(ws.bbuf.d_n_clash, 0, (size_t)R * sizeof(int), stream));
    cwmvu_impl::build_clash_edges_batched_kernel<<<clashGrid, 256, 0, stream>>>(
        ws.bbuf.x, ws.dChainId, ws.dIsAux, N, k_clash, ws.bbuf.clash, ws.bbuf.d_n_clash, ws.bbuf.clash_stride);
    CWMVU_TRY(cudaGetLastError());
    if (!launchCoop(0.0f, (R > 1) ? 100.0f : 0.0f, 0, 1)) return false;

    // 5. GPU Post-Solve: Center 3D + Ligand Centroids + Chiral + Residuals
    cwmvu_impl::projectCenterAndLigandsK<<<R, 256, 0, stream>>>(
        N, R, ws.bbuf.x, ws.dTokKind, ws.dPin, ws.dMean, cfg.ligAnchor, ws.dOut3d);

    const size_t rc = (size_t)R * (size_t)nCh;
    CWMVU_TRY(cudaMemsetAsync(ws.dChOk, 0, rc * sizeof(int), stream));
    CWMVU_TRY(cudaMemsetAsync(ws.dChTot, 0, rc * sizeof(int), stream));
    CWMVU_TRY(cudaMemsetAsync(ws.dChIntraSq, 0, rc * sizeof(double), stream));
    CWMVU_TRY(cudaMemsetAsync(ws.dChIntraCnt, 0, rc * sizeof(int), stream));
    CWMVU_TRY(cudaMemsetAsync(ws.dChInterSq, 0, rc * sizeof(double), stream));
    CWMVU_TRY(cudaMemsetAsync(ws.dChInterCnt, 0, rc * sizeof(int), stream));
    CWMVU_TRY(cudaMemsetAsync(ws.dGlobSq, 0, (size_t)R * 2 * sizeof(double), stream));
    CWMVU_TRY(cudaMemsetAsync(ws.dGlobCnt, 0, (size_t)R * 2 * sizeof(int), stream));

    if (hNChiral > 0) {
        cwmvu_impl::evalChiralAllK<<<dim3((hNChiral + 255) / 256, R), 256, 0, stream>>>(
            N, R, nCh, ws.dOut3d, ws.dTokChIdx, ws.dChiral, ws.dNChiral, ws.dChOk, ws.dChTot);
    }
    cwmvu_impl::evalResidualsAllK<<<dim3(N, R), 256, 0, stream>>>(
        N, R, nCh, ws.dOut3d, ws.dAsym, ws.dTokKind, ws.dTokChIdx, ws.dPin, ws.dMean, ws.dSd,
        ws.dChIntraSq, ws.dChIntraCnt, ws.dChInterSq, ws.dChInterCnt, ws.dGlobSq, ws.dGlobCnt);
    CWMVU_TRY(cudaGetLastError());
    CWMVU_TRY(cudaEventRecord(ws.ev3, stream));

    std::vector<float> hAll3d((size_t)R * N * 3);
    std::vector<cwmvu_impl::LBFGSScalars> hSc(R);
    std::vector<int> hChOk(rc), hChTot(rc), hChIntraCnt(rc), hChInterCnt(rc), hGlobCnt((size_t)R * 2);
    std::vector<double> hChIntraSq(rc), hChInterSq(rc), hGlobSq((size_t)R * 2);

    CWMVU_TRY(cudaMemcpyAsync(hAll3d.data(), ws.dOut3d, hAll3d.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CWMVU_TRY(cudaMemcpyAsync(hSc.data(), ws.bbuf.sc, (size_t)R * sizeof(cwmvu_impl::LBFGSScalars), cudaMemcpyDeviceToHost, stream));
    CWMVU_TRY(cudaMemcpyAsync(hChOk.data(), ws.dChOk, rc * sizeof(int), cudaMemcpyDeviceToHost, stream));
    CWMVU_TRY(cudaMemcpyAsync(hChTot.data(), ws.dChTot, rc * sizeof(int), cudaMemcpyDeviceToHost, stream));
    CWMVU_TRY(cudaMemcpyAsync(hChIntraSq.data(), ws.dChIntraSq, rc * sizeof(double), cudaMemcpyDeviceToHost, stream));
    CWMVU_TRY(cudaMemcpyAsync(hChIntraCnt.data(), ws.dChIntraCnt, rc * sizeof(int), cudaMemcpyDeviceToHost, stream));
    CWMVU_TRY(cudaMemcpyAsync(hChInterSq.data(), ws.dChInterSq, rc * sizeof(double), cudaMemcpyDeviceToHost, stream));
    CWMVU_TRY(cudaMemcpyAsync(hChInterCnt.data(), ws.dChInterCnt, rc * sizeof(int), cudaMemcpyDeviceToHost, stream));
    CWMVU_TRY(cudaMemcpyAsync(hGlobSq.data(), ws.dGlobSq, (size_t)R * 2 * sizeof(double), cudaMemcpyDeviceToHost, stream));
    CWMVU_TRY(cudaMemcpyAsync(hGlobCnt.data(), ws.dGlobCnt, (size_t)R * 2 * sizeof(int), cudaMemcpyDeviceToHost, stream));
    CWMVU_TRY(cudaStreamSynchronize(stream));
    ws.synced = true;

    float evDgMs = 0.f, evPrepMs = 0.f, evSolveMs = 0.f;
    (void)cudaEventElapsedTime(&evDgMs, ws.ev0, ws.ev1);
    (void)cudaEventElapsedTime(&evPrepMs, ws.ev1, ws.ev2);
    (void)cudaEventElapsedTime(&evSolveMs, ws.ev2, ws.ev3);
    out.dgramReduceMs = (double)evDgMs;
    out.prepMs = (double)evPrepMs;
    out.solveGpuMs = (double)evSolveMs;

    // 6. Validate finite restart coordinates, energies, & residuals via bit-test (safe under --use_fast_math!)
    std::vector<int> order;
    order.reserve(R);
    for (int r = 0; r < R; ++r) {
        if (!cwmvu_impl::is_finite_d_host(hSc[r].last_E)) continue;
        if (!cwmvu_impl::is_finite_d_host(hGlobSq[r * 2 + 0]) || !cwmvu_impl::is_finite_d_host(hGlobSq[r * 2 + 1])) continue;
        bool finCoords = true;
        const float* p3 = hAll3d.data() + (size_t)r * N * 3;
        for (size_t k = 0; k < (size_t)N * 3; ++k) {
            if (!cwmvu_impl::is_finite_f_host(p3[k])) { finCoords = false; break; }
        }
        if (!finCoords) continue;
        bool finCh = true;
        for (int c = 0; c < (int)chains.size(); ++c) {
            if (!cwmvu_impl::is_finite_d_host(hChIntraSq[(size_t)r * nCh + c]) ||
                !cwmvu_impl::is_finite_d_host(hChInterSq[(size_t)r * nCh + c])) { finCh = false; break; }
        }
        if (!finCh) continue;
        order.push_back(r);
    }
    if (order.empty()) {
        if (cfg.verbose) fprintf(stderr, "CWMVU: all %d restarts produced nonfinite output; skipping cleanly\n", R);
        return false;
    }
    const int nValidR = (int)order.size();
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        if (hSc[a].last_E != hSc[b].last_E) return hSc[a].last_E < hSc[b].last_E;
        return a < b;
    });

    // 6b. Exact global 3D mirror reflection (z -> -z) for any restart whose global chirality < 0.50.
    // Reflection preserves ALL pairwise distances identically while flipping all chiral volumes (0.16 -> 0.84)!
    for (int r : order) {
        int totOk = 0, totAll = 0;
        for (int c = 0; c < (int)chains.size(); ++c) {
            totOk += hChOk[(size_t)r * nCh + c];
            totAll += hChTot[(size_t)r * nCh + c];
        }
        if (totAll >= 4 && (double)totOk < 0.5 * (double)totAll) {
            float* p3 = hAll3d.data() + (size_t)r * N * 3;
            for (int tk = 0; tk < N; ++tk) p3[tk * 3 + 2] = -p3[tk * 3 + 2];
            for (int c = 0; c < (int)chains.size(); ++c) {
                hChOk[(size_t)r * nCh + c] = hChTot[(size_t)r * nCh + c] - hChOk[(size_t)r * nCh + c];
            }
        }
    }

    auto minChiralOf = [&](int r) {
        double mc = 1.0;
        for (int c = 0; c < (int)chains.size(); ++c) {
            int tot = hChTot[(size_t)r * nCh + c];
            if (tot >= 4) mc = std::min(mc, (double)hChOk[(size_t)r * nCh + c] / (double)tot);
        }
        return mc;
    };
    std::vector<double> chScores(nValidR, 1.0);
    for (int k = 0; k < nValidR; ++k) chScores[k] = minChiralOf(order[k]);
    int bestK = 0;
    if (chScores[0] < 0.55 && nValidR > 1) {
        for (int k = 1; k < nValidR; ++k) if (chScores[k] > chScores[bestK]) bestK = k;
    }
    const double bestCh = chScores[bestK];
    int secondK = -1;
    for (int k = 0; k < nValidR; ++k) {
        if (k != bestK && chScores[k] >= 0.55 && chScores[k] >= bestCh - 0.10) { secondK = k; break; }
    }
    const int idx0 = order[bestK];
    const int idx1 = (secondK >= 0) ? order[secondK] : idx0;

    // Populate chain stats for idx0
    int nProtCh = 0, nNucCh = 0, minProtLen = INT_MAX;
    for (int c = 0; c < (int)chains.size(); ++c) {
        auto& ci = chains[c];
        int ct = hChTot[(size_t)idx0 * nCh + c];
        if (ct >= 4) ci.chiral = (float)hChOk[(size_t)idx0 * nCh + c] / (float)ct;
        int ic = hChIntraCnt[(size_t)idx0 * nCh + c], ec = hChInterCnt[(size_t)idx0 * nCh + c];
        ci.intra = ic ? (float)std::sqrt(std::max(0.0, hChIntraSq[(size_t)idx0 * nCh + c] / (double)ic)) : 0.f;
        ci.inter = ec ? (float)std::sqrt(std::max(0.0, hChInterSq[(size_t)idx0 * nCh + c] / (double)ec)) : 0.f;
        if (ci.kind == TOK_PROTEIN) { nProtCh++; minProtLen = std::min(minProtLen, ci.len); }
        else if (ci.kind == TOK_NUCLEIC) nNucCh++;
    }
    const float intraRms = hGlobCnt[idx0 * 2 + 0]
        ? (float)std::sqrt(std::max(0.0, hGlobSq[idx0 * 2 + 0] / (double)hGlobCnt[idx0 * 2 + 0])) : 0.f;
    const float interRms = hGlobCnt[idx0 * 2 + 1]
        ? (float)std::sqrt(std::max(0.0, hGlobSq[idx0 * 2 + 1] / (double)hGlobCnt[idx0 * 2 + 1])) : 0.f;

    // 7. Compute per-chain release sigmas + global sigma0 + adaptive step budget
    const float tightCap = std::max(cfg.tightSigma, 32.0f);
    float globalSig0 = cfg.tightSigma;
    if (nProtCh == 1 && nNucCh == 0 && nLigTok == 0) {
        globalSig0 = std::clamp(12.0f + 16.0f * intraRms, 12.0f, 20.0f);
        if (!chains.empty()) chains[0].sigma = globalSig0;
    } else {
        for (auto& cs : chains) {
            if (cs.kind == TOK_NUCLEIC) cs.sigma = (cs.inter >= 0.35f) ? std::max(cfg.naSigma, 128.0f) : cfg.naSigma;
            else if (cs.len <= 30) cs.sigma = cfg.ligSigma;
            else if (cs.inter >= 0.30f || cs.chiral < 0.65f) cs.sigma = cfg.looseSigma;
            else cs.sigma = std::clamp(cfg.tightSigma + 24.0f * (cs.intra + 2.0f * cs.inter), cfg.tightSigma, tightCap);
        }
        if (interRms >= 0.30f || bestCh < 0.65) globalSig0 = cfg.looseSigma;
        else if (nProtCh > 1 && minProtLen <= 30) globalSig0 = cfg.ligSigma;
        else if (nNucCh > 0) globalSig0 = std::max(cfg.naSigma, std::clamp(cfg.tightSigma + 24.0f * (intraRms + 2.0f * interRms), cfg.tightSigma, tightCap));
        else if (nLigTok > 0 && cfg.mode == 2) globalSig0 = cfg.ligSigma;
        else if (nProtCh == 1) globalSig0 = std::clamp(12.0f + 16.0f * intraRms, 12.0f, 20.0f);
        else globalSig0 = std::clamp(cfg.tightSigma + 24.0f * (intraRms + 2.0f * interRms), cfg.tightSigma, tightCap);
        for (const auto& cs : chains) globalSig0 = std::max(globalSig0, cs.sigma);
        if (nLigTok > 0 && cfg.mode == 2) globalSig0 = std::max(globalSig0, cfg.ligSigma);
    }
    if (cfg.forceSigma0 > 0.0f) globalSig0 = std::clamp(cfg.forceSigma0, 1.0f, 5120.0f);

    int effMode = cfg.mode;

    // SDE variance-matched churn schedule (P1-9: gammaLo < 0 inherits gamma0 as documented!)
    float effGammaHi = cfg.gamma0, effGammaLo = cfg.gammaLo;
    if (cfg.gammaAdapt) {
        const float baseHi = (cfg.gamma0 >= 0.0f) ? cfg.gamma0 : 0.8f;
        const float baseLo = (cfg.gammaLo >= 0.0f) ? cfg.gammaLo : baseHi;
        if (interRms < 0.25f && globalSig0 <= 32.5f && bestCh >= 0.65) {
            effGammaHi = baseLo; effGammaLo = baseLo;
        } else {
            effGammaHi = baseHi; effGammaLo = baseLo;
        }
    }

    // Zero-GT self-certifying guard: if multi-chain inter-chain residual exceeds fbInter OR any
    // protein chain remains mirror-inverted after global reflection (bestCh < 0.50), return an
    // inactive plan cleanly so cf-af3 runs genuine bit-exact stock diffusion!
    const bool useFallback = (cfg.fbInter > 0.0f && ((nProtCh > 1 && interRms >= cfg.fbInter) || bestCh < 0.50));
    if (useFallback) {
        const double totMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tAll0).count();
        if (cfg.verbose) {
            fprintf(stderr,
                    "[CWMVU4 mode=%d->stock] N=%d(P=%dch/%dt,NA=%dch/%dt,Lig=%dt) R=%d it=%d sd=%llu | "
                    "edges(T=%d U=%d B=%d P=%d C=%d) E0=%.0f(it=%d,ls=%d) | "
                    "dg=%.2fms prep=%.2fms gpu=%.2fms tot=%.2fms | "
                    "chiral=%.2f intra=%.3f inter=%.3f fb=1 -> inactive (stock diffusion)\n",
                    cfg.mode, N, nProtCh, nProtTok, nNucCh, nNucTok, nLigTok, R, eff_iters, (unsigned long long)cwSeed,
                    hTotals[0]/2, hTotals[1]/2, hTotals[2]/2, hTotals[3]/2, hNChiral, hSc[idx0].last_E, hSc[idx0].last_iters, hSc[idx0].ls_iters,
                    out.dgramReduceMs, out.prepMs, out.solveGpuMs, totMs,
                    bestCh, intraRms, interRms);
        }
        out = Plan{};
        return false;
    }
    const bool effNoStep0 = (cfg.noStep0Churn != 0);

    if (effMode == 2) {
        float minSig = globalSig0;
        for (const auto& cs : chains) minSig = std::min(minSig, cs.sigma);
        if (nLigTok > 0) minSig = std::min(minSig, cfg.ligSigma);
        if (minSig >= globalSig0 * 0.95f) effMode = 1;
    }

    const int effNFine = ((N >= cfg.largeCut || nNucCh > 0) && cfg.nFineLarge > cfg.nFine)
        ? cfg.nFineLarge : cfg.nFine;

    const double smax = std::round((double)globalSig0 / 16.0 * 10000.0) / 10000.0;
    int totSteps = 30;
    double splitAt = 0.0;
    int splitAbove = 0;
    if (cfg.splitAt > 0.0f && (double)globalSig0 > (double)cfg.splitAt * 1.5) {
        splitAt = (double)cfg.splitAt;
        const double logSpan = std::log((double)globalSig0 / splitAt);
        splitAbove = std::max(4, (int)std::lround((double)cfg.coarseRate * logSpan));
        totSteps = std::clamp(splitAbove + effNFine, cfg.minSteps, cfg.maxSteps);
        if (cfg.forceSteps > 0) totSteps = std::clamp(cfg.forceSteps, cfg.minSteps, cfg.maxSteps);
    } else {
        const double smin_r  = std::pow(0.0004, 1.0 / 7.0);
        const double sfine_r = std::pow(0.1,    1.0 / 7.0);
        const double smax_r  = std::pow(std::max(smax, 0.001), 1.0 / 7.0);
        totSteps = std::clamp((int)std::lround((double)effNFine * (smax_r - smin_r) / (sfine_r - smin_r)),
                              cfg.minSteps, cfg.maxSteps);
        if (cfg.forceSteps > 0) totSteps = std::clamp(cfg.forceSteps, cfg.minSteps, cfg.maxSteps);
    }
    // Strictly enforce sampler split invariant: 1 <= splitAbove < totSteps (P2-8)
    if (splitAt > 0.0) {
        if (totSteps <= 2) {
            splitAt = 0.0;
            splitAbove = 0;
        } else {
            splitAbove = std::clamp(splitAbove, 1, totSteps - 1);
            if (totSteps - splitAbove < 4 && totSteps >= 8) {
                splitAbove = std::max(1, totSteps - std::min(effNFine, totSteps - 1));
            }
            splitAbove = std::clamp(splitAbove, 1, totSteps - 1);
        }
    }

    // 8. Broadcast 5 candidates to dense atom slots [5][N*dense*3]
    const int nAtoms = (int)nAtomsSz;
    const int candIdx[5] = {idx0, idx1, idx0, idx1, idx0};
    out.active = true; out.mode = effMode; out.nTokens = N; out.nAtoms = nAtoms; out.dense = dense;
    out.nCands = 5; out.steps = totSteps; out.sigmaMax = smax; out.splitAt = splitAt; out.splitAbove = splitAbove;
    out.blendAlpha = cfg.blendAlpha; out.noStep0Churn = effNoStep0;
    out.effGammaHi = effGammaHi; out.effGammaLo = effGammaLo; out.gammaCut = cfg.gammaCut;
    out.intraRms = intraRms; out.interRms = interRms; out.minChiral = (float)bestCh;
    out.nProtChains = nProtCh; out.nNucleicChains = nNucCh; out.nLigTokens = nLigTok;
    out.effIters = eff_iters;

    out.initAtomXyz.assign((size_t)5 * (size_t)nAtoms * 3, 0.f);
    for (int c = 0; c < 5; ++c) {
        const float* src = hAll3d.data() + (size_t)candIdx[c] * N * 3;
        float* dst = out.initAtomXyz.data() + (size_t)c * (size_t)nAtoms * 3;
        for (int tk = 0; tk < N; ++tk) {
            const float tx = src[tk * 3 + 0], ty = src[tk * 3 + 1], tz = src[tk * 3 + 2];
            for (int a = 0; a < dense; ++a) {
                const size_t slot = (size_t)tk * dense + a;
                if (hPredMask[slot] != 0.f) {
                    dst[slot * 3 + 0] = tx; dst[slot * 3 + 1] = ty; dst[slot * 3 + 2] = tz;
                }
            }
        }
    }

    if (effMode == 2) {
        out.atomSigma.assign((size_t)nAtoms, globalSig0);
        for (int tk = 0; tk < N; ++tk) {
            float sig = globalSig0;
            if (tokKind[tk] == TOK_LIGAND) sig = cfg.ligSigma;
            else if (tokChIdx[tk] >= 0 && tokChIdx[tk] < (int)chains.size()) sig = chains[tokChIdx[tk]].sigma;
            for (int a = 0; a < dense; ++a) {
                const size_t slot = (size_t)tk * dense + a;
                if (hPredMask[slot] != 0.f) out.atomSigma[slot] = sig;
            }
        }
    }

    out.totalMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tAll0).count();
    if (cfg.verbose) {
        fprintf(stderr,
                "[CWMVU4 mode=%d->%d] N=%d(P=%dch/%dt,NA=%dch/%dt,Lig=%dt) R=%d it=%d sd=%llu | "
                "edges(T=%d U=%d B=%d P=%d C=%d) E0=%.0f(it=%d,ls=%d) | "
                "dg=%.2fms prep=%.2fms gpu=%.2fms tot=%.2fms | "
                "chiral=%.2f intra=%.3f inter=%.3f fb=%d -> T=%d(nf=%d) sig0=%.1fA(smax=%.4f,split=%.1f:%d,use2=%d) "
                "churn(s0off=%d,gHi=%.2f,gLo=%.2f,cut=%.1f)\n",
                cfg.mode, effMode, N, nProtCh, nProtTok, nNucCh, nNucTok, nLigTok, R, eff_iters, (unsigned long long)cwSeed,
                hTotals[0]/2, hTotals[1]/2, hTotals[2]/2, hTotals[3]/2, hNChiral, hSc[idx0].last_E, hSc[idx0].last_iters, hSc[idx0].ls_iters,
                out.dgramReduceMs, out.prepMs, out.solveGpuMs, out.totalMs,
                bestCh, intraRms, interRms, (int)useFallback, totSteps, effNFine, globalSig0, smax, splitAt, splitAbove, (int)(secondK >= 0),
                (int)out.noStep0Churn, effGammaHi, effGammaLo, out.gammaCut);
    }
    return true;
}

} // namespace cwmvu

#ifdef CWMVU_UNIT_TEST
// ============================================================================
// Unit-test-only instrumentation exports (NEVER compiled in production cf-af3!)
// ============================================================================
namespace cwmvu_test {

struct DirectAuditResult {
    int n_audit = 0;
    double max_sum_abs_err = 0.0;
    double max_sum_rel_err = 0.0;
    int worst_kind = -1;
    int worst_iter = -1;
    int ls_count_total = 0;
    std::vector<double> final_E;
    std::vector<float> final_x;
    std::vector<float> final_g;
    std::vector<int> iters_done;
    std::vector<int> ls_done;
};

__global__ void evalSingleGradTestK(
    const float* x, float* g, cwmvu_impl::EnergyParams ep,
    const cwmvu_impl::ClashEdge* clash, int n_clash,
    const double* d_sum_c, double sum_sq, double* blk_E)
{
    __shared__ double s_warp[cwmvu_impl::BLOCK_WARPS];
    double sc[cwmvu_impl::DIM];
    for (int c = 0; c < cwmvu_impl::DIM; ++c) sc[c] = d_sum_c[c];
    cwmvu_impl::eval_energy_grad_batched<true>(x, g, ep, clash, n_clash, sc, sum_sq, blk_E, s_warp, blockIdx.x, gridDim.x);
}

bool runDirectLbfgsAudit(
    int N, int R, int blks_per_r, int stage_iters, int max_ls,
    const std::vector<float>& x0_all,
    const std::vector<uint8_t>& skip_opt,
    const std::vector<int>& tight_ptr, const std::vector<cwmvu_impl::CsrTight>& tight_adj,
    const std::vector<int>& ub_ptr, const std::vector<cwmvu_impl::CsrUb>& ub_adj,
    const std::vector<int>& bb_ptr, const std::vector<cwmvu_impl::CsrBb>& bb_adj,
    const std::vector<int>& prior_ptr, const std::vector<cwmvu_impl::CsrPrior>& prior_adj,
    const std::vector<cwmvu_impl::ChiralQuartet>& chiral,
    const std::vector<cwmvu_impl::ClashEdge>& clash_r0,
    float lam_dim, float mu_chiral, float mu_repulsion,
    DirectAuditResult& res)
{
    using namespace cwmvu_impl;
    const size_t D_tot = (size_t)N * DIM;
    const size_t rD = (size_t)R * D_tot;
    const int nAct = (int)std::count(skip_opt.begin(), skip_opt.end(), (uint8_t)0);

    BatchedSolverBuffers bbuf{};
    bbuf.clash_stride = std::max(1, (int)clash_r0.size());
    cudaMalloc(&bbuf.x, rD * sizeof(float));
    cudaMalloc(&bbuf.g, rD * sizeof(float));
    cudaMalloc(&bbuf.d, rD * sizeof(float));
    cudaMalloc(&bbuf.x_try, rD * sizeof(float));
    cudaMalloc(&bbuf.g_try, rD * sizeof(float));
    cudaMalloc(&bbuf.s_buf, (size_t)LBFGS_SLOTS * rD * sizeof(float));
    cudaMalloc(&bbuf.y_buf, (size_t)LBFGS_SLOTS * rD * sizeof(float));
    cudaMalloc(&bbuf.sc, R * sizeof(LBFGSScalars));
    cudaMalloc(&bbuf.clash, (size_t)R * bbuf.clash_stride * sizeof(ClashEdge));
    cudaMalloc(&bbuf.d_n_clash, R * sizeof(int));
    cudaMalloc(&bbuf.blk_E, (size_t)R * 2 * MAX_BLKS_PER_R * sizeof(double));
    cudaMalloc(&bbuf.sum_ring, (size_t)R * 3 * (DIM + 1) * sizeof(float));
    cudaMalloc(&bbuf.dots_ring, (size_t)R * 3 * MAX_DOTS * sizeof(float));
    cudaMalloc(&bbuf.ctrl, MAX_RESTARTS * sizeof(int));
    cudaMalloc(&bbuf.ctrl_E, MAX_RESTARTS * 2 * sizeof(double));

    cudaMemcpy(bbuf.x, x0_all.data(), rD * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(bbuf.sc, 0, R * sizeof(LBFGSScalars));
    std::vector<int> h_ncl(R, (int)clash_r0.size());
    cudaMemcpy(bbuf.d_n_clash, h_ncl.data(), R * sizeof(int), cudaMemcpyHostToDevice);
    if (!clash_r0.empty()) {
        for (int r = 0; r < R; ++r) {
            cudaMemcpy(bbuf.clash + (size_t)r * bbuf.clash_stride, clash_r0.data(),
                       clash_r0.size() * sizeof(ClashEdge), cudaMemcpyHostToDevice);
        }
    }

    uint8_t* dSkip = nullptr; int *dTP = nullptr, *dUP = nullptr, *dBP = nullptr, *dPP = nullptr, *dNCh = nullptr;
    CsrTight* dTA = nullptr; CsrUb* dUA = nullptr; CsrBb* dBA = nullptr; CsrPrior* dPA = nullptr; ChiralQuartet* dCh = nullptr;
    cudaMalloc(&dSkip, N); cudaMemcpy(dSkip, skip_opt.data(), N, cudaMemcpyHostToDevice);
    cudaMalloc(&dTP, (N + 1) * 4); cudaMemcpy(dTP, tight_ptr.data(), (N + 1) * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&dUP, (N + 1) * 4); cudaMemcpy(dUP, ub_ptr.data(), (N + 1) * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&dBP, (N + 1) * 4); cudaMemcpy(dBP, bb_ptr.data(), (N + 1) * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&dPP, (N + 1) * 4); cudaMemcpy(dPP, prior_ptr.data(), (N + 1) * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&dTA, std::max<size_t>(1, tight_adj.size()) * sizeof(CsrTight));
    if (!tight_adj.empty()) cudaMemcpy(dTA, tight_adj.data(), tight_adj.size() * sizeof(CsrTight), cudaMemcpyHostToDevice);
    cudaMalloc(&dUA, std::max<size_t>(1, ub_adj.size()) * sizeof(CsrUb));
    if (!ub_adj.empty()) cudaMemcpy(dUA, ub_adj.data(), ub_adj.size() * sizeof(CsrUb), cudaMemcpyHostToDevice);
    cudaMalloc(&dBA, std::max<size_t>(1, bb_adj.size()) * sizeof(CsrBb));
    if (!bb_adj.empty()) cudaMemcpy(dBA, bb_adj.data(), bb_adj.size() * sizeof(CsrBb), cudaMemcpyHostToDevice);
    cudaMalloc(&dPA, std::max<size_t>(1, prior_adj.size()) * sizeof(CsrPrior));
    if (!prior_adj.empty()) cudaMemcpy(dPA, prior_adj.data(), prior_adj.size() * sizeof(CsrPrior), cudaMemcpyHostToDevice);
    cudaMalloc(&dNCh, 4); int nch = (int)chiral.size(); cudaMemcpy(dNCh, &nch, 4, cudaMemcpyHostToDevice);
    cudaMalloc(&dCh, std::max<size_t>(1, chiral.size()) * sizeof(ChiralQuartet));
    if (!chiral.empty()) cudaMemcpy(dCh, chiral.data(), chiral.size() * sizeof(ChiralQuartet), cudaMemcpyHostToDevice);

    EnergyParams ep{};
    ep.N = N; ep.n_active = nAct; ep.skip_opt = dSkip; ep.d_n_chiral = dNCh;
    ep.tight_ptr = dTP; ep.tight_adj = dTA; ep.ub_ptr = dUP; ep.ub_adj = dUA;
    ep.bb_ptr = dBP; ep.bb_adj = dBA; ep.prior_ptr = dPP; ep.prior_adj = dPA;
    ep.chiral = dCh;
    ep.mu_tight = 100.f; ep.mu_upper = 50.f; ep.ub_huber_delta = 2.0f;
    ep.mu_bb = 500.f; ep.mu_repulsion = mu_repulsion; ep.mu_prior = 0.01f;
    ep.clash_w_soft = 50.f; ep.clash_w_hard = 2000.f; ep.clash_r1 = 4.5f; ep.clash_r2 = 4.0f;
    ep.lam_dim = lam_dim; ep.mu_chiral = mu_chiral;

    const int auditCap = 16384;
    AuditBuf audit{};
    audit.cap = auditCap;
    cudaMalloc(&audit.entries, auditCap * sizeof(SumAuditEntry));
    cudaMalloc(&audit.count, sizeof(int));
    cudaMemset(audit.count, 0, sizeof(int));

    float tol = 1e-6f, ftol = 1e-12f, c1 = 1e-4f;
    int score_only = 0, nm_win = 1;
    int R_arg = R, bpr = blks_per_r, sit = stage_iters, mls = max_ls;
    void* args[] = {&bbuf, &ep, &R_arg, &bpr, &sit, &tol, &ftol, &c1, &mls, &score_only, &nm_win, &audit};
    cudaError_t err = cudaLaunchCooperativeKernel(
        (void*)lbfgs_stage_batched_coop_kernel, dim3(R * blks_per_r), dim3(BLOCK_THREADS), args, 0, 0);
    cudaError_t serr = cudaDeviceSynchronize();

    int nAud = 0;
    cudaMemcpy(&nAud, audit.count, sizeof(int), cudaMemcpyDeviceToHost);
    nAud = std::min(nAud, auditCap);
    std::vector<SumAuditEntry> hAud(nAud);
    if (nAud > 0) cudaMemcpy(hAud.data(), audit.entries, nAud * sizeof(SumAuditEntry), cudaMemcpyDeviceToHost);

    res = DirectAuditResult{};
    res.n_audit = nAud;
    for (const auto& ae : hAud) {
        for (int c = 0; c <= DIM; ++c) {
            double absE = std::fabs((double)ae.gpu_sum[c] - ae.ref_sum[c]);
            double relE = absE / std::max(1.0, std::fabs(ae.ref_sum[c]));
            if (relE > res.max_sum_rel_err) {
                res.max_sum_rel_err = relE;
                res.max_sum_abs_err = absE;
                res.worst_kind = ae.kind;
                res.worst_iter = ae.iter;
            }
        }
    }
    std::vector<LBFGSScalars> hSc(R);
    cudaMemcpy(hSc.data(), bbuf.sc, R * sizeof(LBFGSScalars), cudaMemcpyDeviceToHost);
    res.final_E.resize(R); res.iters_done.resize(R); res.ls_done.resize(R);
    for (int r = 0; r < R; ++r) {
        res.final_E[r] = hSc[r].last_E;
        res.iters_done[r] = hSc[r].last_iters;
        res.ls_done[r] = hSc[r].ls_iters;
        res.ls_count_total += hSc[r].ls_iters;
    }
    res.final_x.resize(rD); res.final_g.resize(rD);
    cudaMemcpy(res.final_x.data(), bbuf.x, rD * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(res.final_g.data(), bbuf.g, rD * sizeof(float), cudaMemcpyDeviceToHost);

    cudaFree(audit.entries); cudaFree(audit.count);
    cudaFree(dSkip); cudaFree(dTP); cudaFree(dUP); cudaFree(dBP); cudaFree(dPP);
    cudaFree(dTA); cudaFree(dUA); cudaFree(dBA); cudaFree(dPA); cudaFree(dNCh); cudaFree(dCh);
    cudaFree(bbuf.x); cudaFree(bbuf.g); cudaFree(bbuf.d); cudaFree(bbuf.x_try); cudaFree(bbuf.g_try);
    cudaFree(bbuf.s_buf); cudaFree(bbuf.y_buf); cudaFree(bbuf.sc); cudaFree(bbuf.clash);
    cudaFree(bbuf.d_n_clash); cudaFree(bbuf.blk_E); cudaFree(bbuf.sum_ring); cudaFree(bbuf.dots_ring);
    cudaFree(bbuf.ctrl); cudaFree(bbuf.ctrl_E);
    return (err == cudaSuccess && serr == cudaSuccess);
}

bool evalEnergyGradGpu(
    int N, int blks,
    const std::vector<float>& x,
    const std::vector<uint8_t>& skip_opt,
    const std::vector<int>& tight_ptr, const std::vector<cwmvu_impl::CsrTight>& tight_adj,
    const std::vector<int>& ub_ptr, const std::vector<cwmvu_impl::CsrUb>& ub_adj,
    const std::vector<int>& bb_ptr, const std::vector<cwmvu_impl::CsrBb>& bb_adj,
    const std::vector<int>& prior_ptr, const std::vector<cwmvu_impl::CsrPrior>& prior_adj,
    const std::vector<cwmvu_impl::ChiralQuartet>& chiral,
    const std::vector<cwmvu_impl::ClashEdge>& clash,
    float lam_dim, float mu_chiral, float mu_repulsion,
    double& outE, std::vector<float>& outG)
{
    using namespace cwmvu_impl;
    const int nAct = (int)std::count(skip_opt.begin(), skip_opt.end(), (uint8_t)0);
    double sum_c[DIM] = {0}, sum_sq = 0.0;
    for (int i = 0; i < N; ++i) {
        if (skip_opt[i]) continue;
        for (int c = 0; c < DIM; ++c) {
            double v = (double)x[(size_t)i * DIM + c];
            sum_c[c] += v; sum_sq += v * v;
        }
    }
    float *dX = nullptr, *dG = nullptr; double *dSc = nullptr, *dBE = nullptr;
    uint8_t* dSkip = nullptr; int *dTP = nullptr, *dUP = nullptr, *dBP = nullptr, *dPP = nullptr, *dNCh = nullptr;
    CsrTight* dTA = nullptr; CsrUb* dUA = nullptr; CsrBb* dBA = nullptr; CsrPrior* dPA = nullptr;
    ChiralQuartet* dCh = nullptr; ClashEdge* dCl = nullptr;

    cudaMalloc(&dX, x.size() * 4); cudaMemcpy(dX, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&dG, x.size() * 4); cudaMemset(dG, 0, x.size() * 4);
    cudaMalloc(&dSc, DIM * 8); cudaMemcpy(dSc, sum_c, DIM * 8, cudaMemcpyHostToDevice);
    cudaMalloc(&dBE, blks * 8);
    cudaMalloc(&dSkip, N); cudaMemcpy(dSkip, skip_opt.data(), N, cudaMemcpyHostToDevice);
    cudaMalloc(&dTP, (N + 1) * 4); cudaMemcpy(dTP, tight_ptr.data(), (N + 1) * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&dUP, (N + 1) * 4); cudaMemcpy(dUP, ub_ptr.data(), (N + 1) * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&dBP, (N + 1) * 4); cudaMemcpy(dBP, bb_ptr.data(), (N + 1) * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&dPP, (N + 1) * 4); cudaMemcpy(dPP, prior_ptr.data(), (N + 1) * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&dTA, std::max<size_t>(1, tight_adj.size()) * sizeof(CsrTight));
    if (!tight_adj.empty()) cudaMemcpy(dTA, tight_adj.data(), tight_adj.size() * sizeof(CsrTight), cudaMemcpyHostToDevice);
    cudaMalloc(&dUA, std::max<size_t>(1, ub_adj.size()) * sizeof(CsrUb));
    if (!ub_adj.empty()) cudaMemcpy(dUA, ub_adj.data(), ub_adj.size() * sizeof(CsrUb), cudaMemcpyHostToDevice);
    cudaMalloc(&dBA, std::max<size_t>(1, bb_adj.size()) * sizeof(CsrBb));
    if (!bb_adj.empty()) cudaMemcpy(dBA, bb_adj.data(), bb_adj.size() * sizeof(CsrBb), cudaMemcpyHostToDevice);
    cudaMalloc(&dPA, std::max<size_t>(1, prior_adj.size()) * sizeof(CsrPrior));
    if (!prior_adj.empty()) cudaMemcpy(dPA, prior_adj.data(), prior_adj.size() * sizeof(CsrPrior), cudaMemcpyHostToDevice);
    cudaMalloc(&dNCh, 4); int nch = (int)chiral.size(); cudaMemcpy(dNCh, &nch, 4, cudaMemcpyHostToDevice);
    cudaMalloc(&dCh, std::max<size_t>(1, chiral.size()) * sizeof(ChiralQuartet));
    if (!chiral.empty()) cudaMemcpy(dCh, chiral.data(), chiral.size() * sizeof(ChiralQuartet), cudaMemcpyHostToDevice);
    cudaMalloc(&dCl, std::max<size_t>(1, clash.size()) * sizeof(ClashEdge));
    if (!clash.empty()) cudaMemcpy(dCl, clash.data(), clash.size() * sizeof(ClashEdge), cudaMemcpyHostToDevice);

    EnergyParams ep{};
    ep.N = N; ep.n_active = nAct; ep.skip_opt = dSkip; ep.d_n_chiral = dNCh;
    ep.tight_ptr = dTP; ep.tight_adj = dTA; ep.ub_ptr = dUP; ep.ub_adj = dUA;
    ep.bb_ptr = dBP; ep.bb_adj = dBA; ep.prior_ptr = dPP; ep.prior_adj = dPA;
    ep.chiral = dCh;
    ep.mu_tight = 100.f; ep.mu_upper = 50.f; ep.ub_huber_delta = 2.0f;
    ep.mu_bb = 500.f; ep.mu_repulsion = mu_repulsion; ep.mu_prior = 0.01f;
    ep.clash_w_soft = 50.f; ep.clash_w_hard = 2000.f; ep.clash_r1 = 4.5f; ep.clash_r2 = 4.0f;
    ep.lam_dim = lam_dim; ep.mu_chiral = mu_chiral;

    evalSingleGradTestK<<<blks, BLOCK_THREADS>>>(dX, dG, ep, dCl, (int)clash.size(), dSc, sum_sq, dBE);
    cudaError_t serr = cudaDeviceSynchronize();
    std::vector<double> hBE(blks);
    cudaMemcpy(hBE.data(), dBE, blks * 8, cudaMemcpyDeviceToHost);
    outE = 0.0;
    for (double v : hBE) outE += v;
    outG.resize(x.size());
    cudaMemcpy(outG.data(), dG, x.size() * 4, cudaMemcpyDeviceToHost);

    cudaFree(dX); cudaFree(dG); cudaFree(dSc); cudaFree(dBE);
    cudaFree(dSkip); cudaFree(dTP); cudaFree(dUP); cudaFree(dBP); cudaFree(dPP);
    cudaFree(dTA); cudaFree(dUA); cudaFree(dBA); cudaFree(dPA); cudaFree(dNCh); cudaFree(dCh); cudaFree(dCl);
    return serr == cudaSuccess;
}

} // namespace cwmvu_test
#endif
