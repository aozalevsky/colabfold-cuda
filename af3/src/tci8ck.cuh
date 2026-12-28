// tci8ck.cuh - Coarse-Pass All-Block Hybrid Top-K Active-Pivot Compact-K int8 triangle contraction on Hopper (sm_90a).
//
// Computes P[c][i][j] = alpha * sum_k A[c][i][k] * B[c][j][k]  (A, B, P int8 [C][np][np], active mm x mm, C = 128)
// using a 1x1x1 non-cluster warp-specialized WGMMA s8 kernel (128x256x128, SW128, NST=4, META_N=8, static 4 barriers,
// 0 spills, 0 stack, 0 C75xx) preceded by a 512-CTA 128B-aligned block-norm sweep (fastNorms512K128, 0 atomics, matched
// 228 KiB MaxShared carveout + Hopper PDL).
//
// For each 128x256 output tile, the producer warp ranks BK=128 pivot blocks by s_k = ||A_ik|| * max(||B_j0k||, ||B_j1k||)
// via a warp bitonic sort and streams only the top pivots reaching cumulative energy >= rho * sum(s_k) (capped at maxKeep
// highest-energy pivots when keepFrac < 1).
//
// Piggybacks cleanly on C323's early-coarse trunk schedule (lfmath::TRUNK_COARSE, passes 2..7):
//   - Coarse passes (coarsePass=true, passes 2..7): ALL 48 Pairformer blocks (slots 0..95, mm >= 1000) run Hybrid Top-K
//     Compact-K inside the captured trunk CUDA Graph.
//   - Final full-precision polish passes (coarsePass=false, passes 8..10): automatically falls back to dense cuBLASLt
//     across b00..b35 (and b36..b47 when AF3_TC_I8_CK_LATE=0, default) with zero extra graph captures!
//
// Declaration-only by default (included by tricontract.cuh); define TCI8CK_IMPL in fp8pair.cu to emit the device unit
// without touching af3.cu's SASS or warp-split partition layout.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

namespace tci8ck {
// True when Compact-K (AF3_TC_I8_CK=1) or dense exact comparison (AF3_TC_I8_CK=2) is enabled.
bool isEnabled();

// Allocate persistent per-device thread-local GPU workspace and configure kernel attributes before CUDA Graph capture.
cudaError_t prepareFold(cudaStream_t stream);

// Launch Hybrid Top-K Compact-K (AF3_TC_I8_CK=1) or bit-exact dense s8 comparison (AF3_TC_I8_CK=2).
// Sets handled=false on any ineligible slot/pass/width/shape so the caller falls back cleanly to dense cuBLASLt,
// and returns cudaError_t explicitly so the caller routes CUDA launch errors through its standard CK()/lfExit path.
cudaError_t launch(int np, size_t cs, int C, int mm, int slot, bool coarsePass,
                   const void* a, const void* b, void* p, const float* alphaPtr,
                   cudaStream_t stream, bool* handled);

// Print per-fold Compact-K tile and K-block skip statistics (when AF3_TC_I8_CK_SAY=1).
void printStats(cudaStream_t stream);
}  // namespace tci8ck

#ifdef TCI8CK_IMPL
#include <cuda.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace tci8ck {
namespace detail {

struct Cfg {
  int mode = 0;         // AF3_TC_I8_CK: 0=off (stock cuBLASLt), 1=Compact-K, 2=dense exact check
  int sub = 32;         // AF3_TC_I8_CK_SUB: 32 (4 rows/tile) or 16 (8 rows/tile)
  int slotMin = 0;      // AF3_TC_I8_CK_SLOT: first PF slot on coarse passes (default 0 = all 48 blocks)
  int slotMax = 96;     // AF3_TC_I8_CK_SLOT_MAX: exclusive end PF slot (<=96, MSA >= 112 untouched)
  int minN = 1000;      // AF3_TC_I8_CK_MINN: minimum mm on coarse passes (default 1000)
  int lateMode = 0;     // AF3_TC_I8_CK_LATE: 0=100% dense cuBLASLt on polish passes 8..10; 1=keep b36..b47 sparse
  int lateSlotMin = 72; // AF3_TC_I8_CK_LATE_SLOT: first PF slot when coarsePass=false & lateMode=1
  int lateMinN = 1200;  // AF3_TC_I8_CK_LATE_MINN: minimum mm when coarsePass=false & lateMode=1
  int say = 0;          // AF3_TC_I8_CK_SAY: 1=print skip telemetry at endFold()
  float rho = 0.92f;        // AF3_TC_I8_CK_RHO: cumulative energy keep ratio on coarse passes
  float rhoLate = 0.95f;    // AF3_TC_I8_CK_RHO_LATE: cumulative energy keep ratio on late polish (lateMode=1)
  float keepMid = 0.45f;    // AF3_TC_I8_CK_KEEP_MID: max kept K fraction on b00..b35 (coarse passes)
  float keepLate = 0.40f;   // AF3_TC_I8_CK_KEEP: max kept K fraction on b36..b47 (coarse passes)
};

static const Cfg& cfg() {
  static const Cfg c = [] {
    Cfg x{};
    auto gi = [](const char* k, int d) { const char* v = getenv(k); return v ? atoi(v) : d; };
    auto gf = [](const char* k, float d) { const char* v = getenv(k); return v ? (float)atof(v) : d; };
    x.mode = gi("AF3_TC_I8_CK", 0);
    x.sub = gi("AF3_TC_I8_CK_SUB", 32);
    x.slotMin = std::max(0, gi("AF3_TC_I8_CK_SLOT", 0));
    x.slotMax = std::min(96, gi("AF3_TC_I8_CK_SLOT_MAX", 96));
    x.minN = gi("AF3_TC_I8_CK_MINN", 1000);
    x.lateMode = gi("AF3_TC_I8_CK_LATE", 0);
    x.lateSlotMin = std::max(0, gi("AF3_TC_I8_CK_LATE_SLOT", 72));
    x.lateMinN = gi("AF3_TC_I8_CK_LATE_MINN", 1200);
    x.say = gi("AF3_TC_I8_CK_SAY", 0);
    x.rho = gf("AF3_TC_I8_CK_RHO", 0.92f);
    x.rhoLate = gf("AF3_TC_I8_CK_RHO_LATE", 0.95f);
    x.keepLate = gf("AF3_TC_I8_CK_KEEP", 0.40f);
    x.keepMid = gf("AF3_TC_I8_CK_KEEP_MID", 0.45f);
    return x;
  }();
  return c;
}

using FnTmaEncode = CUresult(CUDAAPI*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*,
                                       const cuuint64_t*, const cuuint64_t*, const cuuint32_t*,
                                       const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                                       CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

static FnTmaEncode getTmaEncode() {
  static const FnTmaEncode fn = []() -> FnTmaEncode {
    void* ptr = nullptr;
    cudaDriverEntryPointQueryResult q = cudaDriverEntryPointSymbolNotFound;
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &ptr, 12000, cudaEnableDefault, &q) == cudaSuccess &&
        ptr && q == cudaDriverEntryPointSuccess) {
      return reinterpret_cast<FnTmaEncode>(ptr);
    }
    return nullptr;
  }();
  return fn;
}

static bool makeMap3(CUtensorMap& m, CUtensorMapDataType dt, const void* ptr,
                     std::array<uint64_t, 3> dims, std::array<uint64_t, 2> strides,
                     std::array<uint32_t, 3> box, CUtensorMapSwizzle sw) {
  FnTmaEncode fn = getTmaEncode();
  if (!fn) return false;
  m = {};
  const cuuint32_t es[3] = {1, 1, 1};
  const CUresult r = fn(&m, dt, 3, const_cast<void*>(ptr), dims.data(), strides.data(), box.data(), es,
                        CU_TENSOR_MAP_INTERLEAVE_NONE, sw, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  return r == CUDA_SUCCESS;
}

struct Params256 {
  CUtensorMap ma, mb, mp;
  const float *normA, *normB, *alphaPtr;
  unsigned int* counter;
  unsigned long long* dStats;  // [4]: totTiles, zeroTiles, totK, keptK (nullable)
  int mm, NM, NN, NK128, C, totalTiles, maxKeep, denseOnly;
  float rho;
};

struct Meta {
  int tileId, c, bm, bn, nAct;
};

static constexpr int NST128 = 4, META_N = 8;
static constexpr int SA128 = 128 * 128, SB128 = 256 * 128, STG128 = SA128 + SB128;  // 49,152 B
static constexpr int SC256 = 128 * 256;                                              // 32,768 B
static constexpr int O_C128 = NST128 * STG128;                                       // 196,608 B
static constexpr int O_M128 = O_C128 + SC256;                                        // 229,376 B
static constexpr int O_B128 = O_M128 + 256;
static constexpr int SMEM128 = O_B128 + 256;                                         // 229,888 B <= 232,448 B
static_assert(SMEM128 <= 232448, "tci8ck shared memory exceeds Hopper 228 KiB limit");

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void barInit(uint64_t* b, uint32_t c) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(su(b)), "r"(c) : "memory");
}
__device__ __forceinline__ void barArrive(uint64_t* b) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0];\n}\n" :: "r"(su(b)) : "memory");
}
__device__ __forceinline__ void barExpect(uint64_t* b, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n"
               :: "r"(su(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void barWait(uint64_t* b, uint32_t phase) {
  uint32_t ok = 0;
  while (!ok) {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(su(b)), "r"(phase) : "memory");
  }
}
__device__ __forceinline__ void tma3(uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
__device__ __forceinline__ uint64_t desc128(uint32_t a) {
  return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ uint16_t packS8Pair(float v0, float v1) {
  int i0, i1;
  asm("cvt.rni.sat.s8.f32 %0, %1;\n" : "=r"(i0) : "f"(v0));
  asm("cvt.rni.sat.s8.f32 %0, %1;\n" : "=r"(i1) : "f"(v1));
  return (uint16_t)((i0 & 0xff) | ((i1 & 0xff) << 8));
}
__device__ __forceinline__ void wgSync(int wg) {
  if (wg == 0) asm volatile("barrier.cta.sync 1, 128;\n" ::: "memory");
  else         asm volatile("barrier.cta.sync 2, 128;\n" ::: "memory");
}

template <int MAX_K>
__device__ __forceinline__ void warpBitonicSortDesc(float& val, int& idx, int lane) {
#pragma unroll
  for (int k = 2; k <= MAX_K; k <<= 1) {
    const bool asc = ((lane & k) != 0);
#pragma unroll
    for (int j = k >> 1; j > 0; j >>= 1) {
      const float oVal = __shfl_xor_sync(0xffffffffu, val, j);
      const int oIdx = __shfl_xor_sync(0xffffffffu, idx, j);
      const bool hi = ((lane & j) != 0);
      if (asc ? (hi ? (val < oVal) : (val > oVal)) : (hi ? (val > oVal) : (val < oVal))) {
        val = oVal; idx = oIdx;
      }
    }
  }
}

__device__ __forceinline__ uint32_t warpSelectCompactK(float sVal, int lane, int NK, float rho, int maxKeep) {
  const float v = (lane < NK) ? sVal : 0.0f;
  float sumE = v;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) sumE += __shfl_xor_sync(0xffffffffu, sumE, off);
  if (sumE <= 0.0f) return 0u;
  float sv = (lane < NK) ? sVal : -1.0f;
  int idx = lane;
  float pref = 0.0f;
  if (NK <= 16) {
    warpBitonicSortDesc<16>(sv, idx, lane);
    pref = (sv > 0.0f) ? sv : 0.0f;
#pragma unroll
    for (int off = 1; off < 16; off <<= 1) {
      const float up = __shfl_up_sync(0xffffffffu, pref, off);
      if (lane >= off) pref += up;
    }
  } else {
    warpBitonicSortDesc<32>(sv, idx, lane);
    pref = (sv > 0.0f) ? sv : 0.0f;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const float up = __shfl_up_sync(0xffffffffu, pref, off);
      if (lane >= off) pref += up;
    }
  }
  const float prevPref = pref - ((sv > 0.0f) ? sv : 0.0f);
  const float target = rho * sumE;
  const bool keep = (sv > 0.0f) && (lane == 0 || (lane < maxKeep && prevPref < target));
  uint32_t bit = keep ? (1u << idx) : 0u;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) bit |= __shfl_xor_sync(0xffffffffu, bit, off);
  return bit;
}

template <int SD>
__device__ __forceinline__ void mma256S8(int32_t (&d)[128], uint64_t da, uint64_t db) {
  if constexpr (SD == 0) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n256k32.s32.s8.s8 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
        "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
        "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
        "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
        "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,"
        "%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,"
        "%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, 0;\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7]),
          "=r"(d[8]), "=r"(d[9]), "=r"(d[10]), "=r"(d[11]), "=r"(d[12]), "=r"(d[13]), "=r"(d[14]), "=r"(d[15]),
          "=r"(d[16]), "=r"(d[17]), "=r"(d[18]), "=r"(d[19]), "=r"(d[20]), "=r"(d[21]), "=r"(d[22]), "=r"(d[23]),
          "=r"(d[24]), "=r"(d[25]), "=r"(d[26]), "=r"(d[27]), "=r"(d[28]), "=r"(d[29]), "=r"(d[30]), "=r"(d[31]),
          "=r"(d[32]), "=r"(d[33]), "=r"(d[34]), "=r"(d[35]), "=r"(d[36]), "=r"(d[37]), "=r"(d[38]), "=r"(d[39]),
          "=r"(d[40]), "=r"(d[41]), "=r"(d[42]), "=r"(d[43]), "=r"(d[44]), "=r"(d[45]), "=r"(d[46]), "=r"(d[47]),
          "=r"(d[48]), "=r"(d[49]), "=r"(d[50]), "=r"(d[51]), "=r"(d[52]), "=r"(d[53]), "=r"(d[54]), "=r"(d[55]),
          "=r"(d[56]), "=r"(d[57]), "=r"(d[58]), "=r"(d[59]), "=r"(d[60]), "=r"(d[61]), "=r"(d[62]), "=r"(d[63]),
          "=r"(d[64]), "=r"(d[65]), "=r"(d[66]), "=r"(d[67]), "=r"(d[68]), "=r"(d[69]), "=r"(d[70]), "=r"(d[71]),
          "=r"(d[72]), "=r"(d[73]), "=r"(d[74]), "=r"(d[75]), "=r"(d[76]), "=r"(d[77]), "=r"(d[78]), "=r"(d[79]),
          "=r"(d[80]), "=r"(d[81]), "=r"(d[82]), "=r"(d[83]), "=r"(d[84]), "=r"(d[85]), "=r"(d[86]), "=r"(d[87]),
          "=r"(d[88]), "=r"(d[89]), "=r"(d[90]), "=r"(d[91]), "=r"(d[92]), "=r"(d[93]), "=r"(d[94]), "=r"(d[95]),
          "=r"(d[96]), "=r"(d[97]), "=r"(d[98]), "=r"(d[99]), "=r"(d[100]), "=r"(d[101]), "=r"(d[102]), "=r"(d[103]),
          "=r"(d[104]), "=r"(d[105]), "=r"(d[106]), "=r"(d[107]), "=r"(d[108]), "=r"(d[109]), "=r"(d[110]), "=r"(d[111]),
          "=r"(d[112]), "=r"(d[113]), "=r"(d[114]), "=r"(d[115]), "=r"(d[116]), "=r"(d[117]), "=r"(d[118]), "=r"(d[119]),
          "=r"(d[120]), "=r"(d[121]), "=r"(d[122]), "=r"(d[123]), "=r"(d[124]), "=r"(d[125]), "=r"(d[126]), "=r"(d[127])
        : "l"(da), "l"(db));
  } else {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n256k32.s32.s8.s8 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
        "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
        "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
        "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
        "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,"
        "%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,"
        "%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, 1;\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
          "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]),
          "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]),
          "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31]),
          "+r"(d[32]), "+r"(d[33]), "+r"(d[34]), "+r"(d[35]), "+r"(d[36]), "+r"(d[37]), "+r"(d[38]), "+r"(d[39]),
          "+r"(d[40]), "+r"(d[41]), "+r"(d[42]), "+r"(d[43]), "+r"(d[44]), "+r"(d[45]), "+r"(d[46]), "+r"(d[47]),
          "+r"(d[48]), "+r"(d[49]), "+r"(d[50]), "+r"(d[51]), "+r"(d[52]), "+r"(d[53]), "+r"(d[54]), "+r"(d[55]),
          "+r"(d[56]), "+r"(d[57]), "+r"(d[58]), "+r"(d[59]), "+r"(d[60]), "+r"(d[61]), "+r"(d[62]), "+r"(d[63]),
          "+r"(d[64]), "+r"(d[65]), "+r"(d[66]), "+r"(d[67]), "+r"(d[68]), "+r"(d[69]), "+r"(d[70]), "+r"(d[71]),
          "+r"(d[72]), "+r"(d[73]), "+r"(d[74]), "+r"(d[75]), "+r"(d[76]), "+r"(d[77]), "+r"(d[78]), "+r"(d[79]),
          "+r"(d[80]), "+r"(d[81]), "+r"(d[82]), "+r"(d[83]), "+r"(d[84]), "+r"(d[85]), "+r"(d[86]), "+r"(d[87]),
          "+r"(d[88]), "+r"(d[89]), "+r"(d[90]), "+r"(d[91]), "+r"(d[92]), "+r"(d[93]), "+r"(d[94]), "+r"(d[95]),
          "+r"(d[96]), "+r"(d[97]), "+r"(d[98]), "+r"(d[99]), "+r"(d[100]), "+r"(d[101]), "+r"(d[102]), "+r"(d[103]),
          "+r"(d[104]), "+r"(d[105]), "+r"(d[106]), "+r"(d[107]), "+r"(d[108]), "+r"(d[109]), "+r"(d[110]), "+r"(d[111]),
          "+r"(d[112]), "+r"(d[113]), "+r"(d[114]), "+r"(d[115]), "+r"(d[116]), "+r"(d[117]), "+r"(d[118]), "+r"(d[119]),
          "+r"(d[120]), "+r"(d[121]), "+r"(d[122]), "+r"(d[123]), "+r"(d[124]), "+r"(d[125]), "+r"(d[126]), "+r"(d[127])
        : "l"(da), "l"(db));
  }
}
#endif

// 512-CTA 128B-cache-line-aligned BK=128 block-norm sweep (SUB=32 or 16, 0 atomics, 0 SMEM, PDL).
template <int SUB>
__global__ void fastNorms512K128(const int8_t* __restrict__ A, const int8_t* __restrict__ B,
                                 float* __restrict__ normA128, float* __restrict__ normB128,
                                 unsigned int* __restrict__ dCnt,
                                 int np, size_t cs, int mm, int NM, int NK128) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  const int bid = blockIdx.x, half = bid & 1, z = bid >> 1;
  const bool isB = (z >= 128);
  const int c = isB ? (z - 128) : z;
  const int8_t* base = (isB ? B : A) + (size_t)c * cs;
  float* dst = (isB ? normB128 : normA128) + (size_t)c * (NM * NK128);
  const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int rLane = lane >> 3, c16 = (lane & 7) * 16;
  const int nTiles = NM * NK128;
  const int tStart = (half == 0) ? 0 : (nTiles >> 1);
  const int tEnd = (half == 0) ? (nTiles >> 1) : nTiles;

  for (int tile = tStart + wid; tile < tEnd; tile += 8) {
    const int bm = tile / NK128, bk = tile - bm * NK128;
    const int k = bk * 128 + c16;
    int32_t acc = 0;
#pragma unroll
    for (int p = 0; p < (32 / SUB); ++p) {
      const int r = bm * 128 + (rLane * (32 / SUB) + p) * SUB;
      const int4 v = (r < mm && k < mm) ? __ldg(reinterpret_cast<const int4*>(base + (size_t)r * np + k))
                                        : make_int4(0, 0, 0, 0);
      acc = __dp4a(v.x, v.x, acc);
      acc = __dp4a(v.y, v.y, acc);
      acc = __dp4a(v.z, v.z, acc);
      acc = __dp4a(v.w, v.w, acc);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if (lane == 0) dst[tile] = sqrtf((float)acc * (float)SUB);
  }
  if (bid == 0 && threadIdx.x == 0) *dCnt = 0u;
  __syncthreads();
  if (threadIdx.x == 0) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#else
  (void)A; (void)B; (void)normA128; (void)normB128; (void)dCnt; (void)np; (void)cs; (void)mm; (void)NM; (void)NK128;
#endif
}

// Persistent 1x1x1 non-cluster warp-specialized WGMMA s8 Compact-K contraction (128x256x128, SW128, NST=4, 3 barriers).
__global__ void __launch_bounds__(384, 1) tcFast256K128(const __grid_constant__ Params256 p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sRing = smem;
  uint8_t* sC = smem + O_C128;
  Meta* sMeta = reinterpret_cast<Meta*>(smem + O_M128);
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + O_B128);
  uint64_t* empty = full + NST128;
  uint64_t* metaFull = empty + NST128;
  uint64_t* metaEmpty = metaFull + META_N;

  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0);
  const int wiw = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, q = lane & 3;
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n prefetch.tensormap [%2];\n"
                 :: "l"(&p.ma), "l"(&p.mb), "l"(&p.mp) : "memory");
#pragma unroll
    for (int s = 0; s < NST128; ++s) { barInit(full + s, 1); barInit(empty + s, 2); }
#pragma unroll
    for (int s = 0; s < META_N; ++s) { barInit(metaFull + s, 1); barInit(metaEmpty + s, 2); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  asm volatile("griddepcontrol.wait;\n" ::: "memory");

  if (wg == 2) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (wiw == 0) {
      const int NMN = p.NM * p.NN, NK128 = p.NK128;
      int seq = 0, mSeq = 0;
      unsigned int locTotT = 0, locDrpT = 0, locTotK = 0, locKptK = 0;
      for (;;) {
        const int mSlot = mSeq & (META_N - 1);
        if (lane == 0 && mSeq >= META_N) barWait(metaEmpty + mSlot, (uint32_t)(((mSeq - META_N) >> 3) & 1));
        int tId = 0;
        if (lane == 0) tId = (int)atomicAdd(p.counter, 1u);
        tId = __shfl_sync(0xffffffffu, tId, 0);
        if (tId >= p.totalTiles) {
          if (lane == 0) { sMeta[mSlot].tileId = -1; barArrive(metaFull + mSlot); }
          break;
        }
        const int c = tId / NMN, rem = tId - c * NMN;
        const int bm = rem / p.NN, bn2 = rem - bm * p.NN;

        uint32_t actMask;
        if (p.denseOnly) {
          actMask = (NK128 >= 32) ? 0xffffffffu : ((1u << NK128) - 1u);
        } else {
          float s = 0.0f;
          if (lane < NK128) {
            const int bn0 = bn2 * 2, bn1 = min(p.NM - 1, bn0 + 1);
            const float* a = p.normA + ((size_t)c * p.NM + bm) * NK128;
            const float* b0 = p.normB + ((size_t)c * p.NM + bn0) * NK128;
            const float* b1 = p.normB + ((size_t)c * p.NM + bn1) * NK128;
            s = __ldg(a + lane) * fmaxf(__ldg(b0 + lane), __ldg(b1 + lane));
          }
          actMask = warpSelectCompactK(s, lane, NK128, p.rho, p.maxKeep);
        }
        const int nAct = __popc(actMask);
        if (lane == 0) {
          if (p.dStats) {
            locTotT++; if (nAct == 0) locDrpT++;
            locTotK += (unsigned)NK128; locKptK += (unsigned)nAct;
          }
          sMeta[mSlot] = {tId, c, bm, bn2, nAct};
          barArrive(metaFull + mSlot);
          while (actMask) {
            const int bk2 = __ffs(actMask) - 1; actMask &= actMask - 1u;
            const int slot = seq & (NST128 - 1);
            if (seq >= NST128) barWait(empty + slot, (uint32_t)(((seq >> 2) - 1) & 1));
            const uint32_t dst = su(sRing) + (uint32_t)(slot * STG128);
            const int k0 = bk2 * 128;
            barExpect(full + slot, (uint32_t)STG128);
            tma3(dst, &p.ma, full + slot, k0, bm * 128, c);
            tma3(dst + SA128, &p.mb, full + slot, k0, bn2 * 256, c);
            seq++;
          }
        }
        mSeq++;
      }
      if (lane == 0 && p.dStats) {
        atomicAdd(&p.dStats[0], (unsigned long long)locTotT);
        atomicAdd(&p.dStats[1], (unsigned long long)locDrpT);
        atomicAdd(&p.dStats[2], (unsigned long long)locTotK);
        atomicAdd(&p.dStats[3], (unsigned long long)locKptK);
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
  const bool wgLead = (wiw == 0 && lane == 0);
  const float al = __ldg(p.alphaPtr);
  uint8_t* myC = sC + wg * (64 * 256);
  const uint32_t rr = (uint32_t)(16 * wiw + g), sA_wg = (uint32_t)(wg * 64 * 128);
  bool stored = false; int seq = 0, mSeq = 0;

  for (;;) {
    const int mSlot = mSeq & (META_N - 1);
    barWait(metaFull + mSlot, (uint32_t)((mSeq >> 3) & 1));
    const int tId = __shfl_sync(~0u, sMeta[mSlot].tileId, 0);
    if (tId < 0) break;
    const int c = __shfl_sync(~0u, sMeta[mSlot].c, 0);
    const int bm = __shfl_sync(~0u, sMeta[mSlot].bm, 0);
    const int bn2 = __shfl_sync(~0u, sMeta[mSlot].bn, 0);
    const int nAct = __shfl_sync(~0u, sMeta[mSlot].nAct, 0);
    wgSync(wg);
    if (wgLead) barArrive(metaEmpty + mSlot);
    mSeq++;

    int32_t acc[128];
    if (nAct > 0) {
      const int slot0 = seq & (NST128 - 1);
      barWait(full + slot0, (uint32_t)((seq >> 2) & 1));
      const uint32_t stg0 = su(sRing) + (uint32_t)(slot0 * STG128);
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      mma256S8<0>(acc, desc128(stg0 + sA_wg), desc128(stg0 + SA128));
      mma256S8<1>(acc, desc128(stg0 + sA_wg + 32), desc128(stg0 + SA128 + 32));
      mma256S8<1>(acc, desc128(stg0 + sA_wg + 64), desc128(stg0 + SA128 + 64));
      mma256S8<1>(acc, desc128(stg0 + sA_wg + 96), desc128(stg0 + SA128 + 96));
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      seq++; int prev1 = slot0;
#pragma unroll 1
      for (int step = 1; step < nAct; ++step, ++seq) {
        const int slot = seq & (NST128 - 1);
        barWait(full + slot, (uint32_t)((seq >> 2) & 1));
        const uint32_t stg = su(sRing) + (uint32_t)(slot * STG128);
        asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
        mma256S8<1>(acc, desc128(stg + sA_wg), desc128(stg + SA128));
        mma256S8<1>(acc, desc128(stg + sA_wg + 32), desc128(stg + SA128 + 32));
        mma256S8<1>(acc, desc128(stg + sA_wg + 64), desc128(stg + SA128 + 64));
        mma256S8<1>(acc, desc128(stg + sA_wg + 96), desc128(stg + SA128 + 96));
        asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        if (wgLead) barArrive(empty + prev1);
        prev1 = slot;
      }
      asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
      if (wgLead) barArrive(empty + prev1);
    }

    if (stored && wgLead) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
    if (stored) wgSync(wg);
    const bool hasHi = (bn2 * 256 + 128 < p.mm);
    if (nAct == 0) {
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        const uint32_t col = (uint32_t)(8 * j + 2 * q);
        *reinterpret_cast<uint16_t*>(myC + rr * 128u + (col ^ ((rr & 7u) << 4))) = 0;
        *reinterpret_cast<uint16_t*>(myC + (rr + 8u) * 128u + (col ^ (((rr + 8u) & 7u) << 4))) = 0;
      }
      if (hasHi) {
        uint8_t* dstH = myC + 8192;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          const uint32_t col = (uint32_t)(8 * j + 2 * q);
          *reinterpret_cast<uint16_t*>(dstH + rr * 128u + (col ^ ((rr & 7u) << 4))) = 0;
          *reinterpret_cast<uint16_t*>(dstH + (rr + 8u) * 128u + (col ^ (((rr + 8u) & 7u) << 4))) = 0;
        }
      }
    } else {
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        const uint32_t col = (uint32_t)(8 * j + 2 * q);
        *reinterpret_cast<uint16_t*>(myC + rr * 128u + (col ^ ((rr & 7u) << 4))) =
            packS8Pair(al * (float)acc[4 * j], al * (float)acc[4 * j + 1]);
        *reinterpret_cast<uint16_t*>(myC + (rr + 8u) * 128u + (col ^ (((rr + 8u) & 7u) << 4))) =
            packS8Pair(al * (float)acc[4 * j + 2], al * (float)acc[4 * j + 3]);
      }
      if (hasHi) {
        uint8_t* dstH = myC + 8192;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          const int jj = 16 + j;
          const uint32_t col = (uint32_t)(8 * j + 2 * q);
          *reinterpret_cast<uint16_t*>(dstH + rr * 128u + (col ^ ((rr & 7u) << 4))) =
              packS8Pair(al * (float)acc[4 * jj], al * (float)acc[4 * jj + 1]);
          *reinterpret_cast<uint16_t*>(dstH + (rr + 8u) * 128u + (col ^ (((rr + 8u) & 7u) << 4))) =
              packS8Pair(al * (float)acc[4 * jj + 2], al * (float)acc[4 * jj + 3]);
        }
      }
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    wgSync(wg);
    if (wgLead) {
      const int rowOut = bm * 128 + wg * 64;
      if (rowOut < p.mm) {
        asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                     :: "l"(&p.mp), "r"(su(myC)), "r"(bn2 * 256), "r"(rowOut), "r"(c) : "memory");
        if (hasHi) {
          asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                       :: "l"(&p.mp), "r"(su(myC + 8192)), "r"(bn2 * 256 + 128), "r"(rowOut), "r"(c) : "memory");
        }
      }
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }
    stored = true;
  }
  if (wgLead) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
  // Wait for both math warpgroups' final TMA stores before releasing PDL dependents (WG2 already returned).
  asm volatile("barrier.cta.sync 3, 256;\n" ::: "memory");
  if (wg == 0 && wgLead) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#else
  (void)p;
#endif
}

static constexpr int MAX_DEVS = 32;
struct Arena {
  float *normA = nullptr, *normB = nullptr;
  unsigned int* dCnt = nullptr;
  unsigned long long* dStats = nullptr;
  int sms = 0;
  bool ready = false;
};
static thread_local Arena G[MAX_DEVS];

static Arena* curArena() {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= MAX_DEVS) return nullptr;
  return &G[dev];
}

static Arena* ensureArena() {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= MAX_DEVS) return nullptr;
  Arena& a = G[dev];
  if (a.ready) return &a;
  constexpr size_t kNormBytes = (size_t)128 * 32 * 32 * sizeof(float);
  if (cudaDeviceGetAttribute(&a.sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || a.sms <= 0) return nullptr;
  if (cudaMalloc(&a.normA, kNormBytes) != cudaSuccess ||
      cudaMalloc(&a.normB, kNormBytes) != cudaSuccess ||
      cudaMalloc(&a.dCnt, sizeof(unsigned int)) != cudaSuccess ||
      cudaMalloc(&a.dStats, 4 * sizeof(unsigned long long)) != cudaSuccess) {
    cudaFree(a.normA); cudaFree(a.normB); cudaFree(a.dCnt); cudaFree(a.dStats);
    a = {};
    return nullptr;
  }
  if (cudaFuncSetAttribute(tcFast256K128, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM128) != cudaSuccess ||
      cudaFuncSetAttribute(tcFast256K128, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared) != cudaSuccess ||
      cudaFuncSetAttribute(fastNorms512K128<32>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared) != cudaSuccess ||
      cudaFuncSetAttribute(fastNorms512K128<16>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared) != cudaSuccess ||
      cudaMemset(a.dStats, 0, 4 * sizeof(unsigned long long)) != cudaSuccess) {
    cudaFree(a.normA); cudaFree(a.normB); cudaFree(a.dCnt); cudaFree(a.dStats);
    a = {};
    return nullptr;
  }
  (void)getTmaEncode();
  a.ready = true;
  return &a;
}

template <typename Fn, typename... Args>
static inline cudaError_t pdlLaunch(Fn fn, dim3 grid, dim3 block, size_t smem, cudaStream_t stream, Args... args) {
  cudaLaunchConfig_t cfgL{};
  cfgL.gridDim = grid; cfgL.blockDim = block; cfgL.dynamicSmemBytes = smem; cfgL.stream = stream;
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cfgL.attrs = &attr; cfgL.numAttrs = 1;
  return cudaLaunchKernelEx(&cfgL, fn, args...);
}

}  // namespace detail

bool isEnabled() { return detail::cfg().mode > 0; }

cudaError_t prepareFold(cudaStream_t stream) {
  if (!isEnabled()) return cudaSuccess;
  detail::Arena* a = detail::ensureArena();
  if (!a) return cudaSuccess;
  return cudaMemsetAsync(a->dStats, 0, 4 * sizeof(unsigned long long), stream);
}

cudaError_t launch(int np, size_t cs, int C, int mm, int slot, bool coarsePass,
                   const void* a, const void* b, void* p, const float* alphaPtr,
                   cudaStream_t stream, bool* handled) {
  if (handled) *handled = false;
  const auto& c = detail::cfg();
  if (c.mode <= 0) return cudaSuccess;
  detail::Arena* ar = detail::curArena();
  if (!ar || !ar->ready || C != 128 || mm <= 0 || mm > np) return cudaSuccess;
  if (((np | mm) & 15) != 0 || (cs & 15) != 0) return cudaSuccess;
  if ((((uintptr_t)a | (uintptr_t)b | (uintptr_t)p) & 15u) != 0) return cudaSuccess;

  const bool denseOnly = (c.mode == 2);
  float rho = 1.0f;
  float keepF = 1.0f;
  if (denseOnly) {
    if (slot < c.slotMin || slot >= c.slotMax || mm < c.minN) return cudaSuccess;
  } else if (coarsePass) {
    if (slot < c.slotMin || slot >= c.slotMax || mm < c.minN) return cudaSuccess;
    rho = c.rho;
    keepF = (slot >= 72) ? c.keepLate : c.keepMid;
    if (!(rho > 0.0f && rho < 1.0f) && !(keepF > 0.0f && keepF < 1.0f)) return cudaSuccess;
  } else {
    // Polish passes (passes 8..10 on C323): dense cuBLASLt across b00..b35 (and b36..b47 when lateMode==0).
    if (c.lateMode <= 0 || slot < c.lateSlotMin || slot >= c.slotMax || mm < c.lateMinN) return cudaSuccess;
    rho = c.rhoLate;
    keepF = 1.0f;
    if (!(rho > 0.0f && rho < 1.0f)) return cudaSuccess;
  }

  const int NM = (mm + 127) / 128;
  const int NN = (mm + 255) / 256;
  const int NK128 = (mm + 127) / 128;
  if (NK128 <= 0 || NK128 > 32) return cudaSuccess;
  const int maxKeep = (keepF <= 0.0f || keepF >= 1.0f) ? NK128 : std::max(1, (int)ceilf(keepF * (float)NK128 - 1e-4f));

  const std::array<uint64_t, 3> dims = {(uint64_t)mm, (uint64_t)mm, (uint64_t)C};
  const std::array<uint64_t, 2> str = {(uint64_t)np, (uint64_t)cs};
  detail::Params256 pr{};
  if (!detail::makeMap3(pr.ma, CU_TENSOR_MAP_DATA_TYPE_UINT8, a, dims, str, {128, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B) ||
      !detail::makeMap3(pr.mb, CU_TENSOR_MAP_DATA_TYPE_UINT8, b, dims, str, {128, 256, 1}, CU_TENSOR_MAP_SWIZZLE_128B) ||
      !detail::makeMap3(pr.mp, CU_TENSOR_MAP_DATA_TYPE_UINT8, p, dims, str, {128, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B)) {
    return cudaSuccess;
  }

  cudaError_t err = cudaSuccess;
  if (denseOnly) {
    err = cudaMemsetAsync(ar->dCnt, 0, sizeof(unsigned int), stream);
  } else if (c.sub == 16) {
    err = detail::pdlLaunch(detail::fastNorms512K128<16>, dim3(C * 4), dim3(256), 0, stream,
                            reinterpret_cast<const int8_t*>(a), reinterpret_cast<const int8_t*>(b),
                            ar->normA, ar->normB, ar->dCnt, np, cs, mm, NM, NK128);
  } else {
    err = detail::pdlLaunch(detail::fastNorms512K128<32>, dim3(C * 4), dim3(256), 0, stream,
                            reinterpret_cast<const int8_t*>(a), reinterpret_cast<const int8_t*>(b),
                            ar->normA, ar->normB, ar->dCnt, np, cs, mm, NM, NK128);
  }
  if (err != cudaSuccess) return err;

  pr.normA = ar->normA;
  pr.normB = ar->normB;
  pr.alphaPtr = alphaPtr;
  pr.counter = ar->dCnt;
  pr.dStats = (c.say > 0) ? ar->dStats : nullptr;
  pr.mm = mm;
  pr.NM = NM;
  pr.NN = NN;
  pr.NK128 = NK128;
  pr.C = C;
  pr.totalTiles = C * NM * NN;
  pr.maxKeep = maxKeep;
  pr.denseOnly = denseOnly ? 1 : 0;
  pr.rho = (rho > 0.0f && rho < 1.0f) ? rho : 1.0f;

  err = detail::pdlLaunch(detail::tcFast256K128, dim3(ar->sms), dim3(384), detail::SMEM128, stream, pr);
  if (err != cudaSuccess) return err;
  if (handled) *handled = true;
  return cudaSuccess;
}

void printStats(cudaStream_t stream) {
  if (!isEnabled() || detail::cfg().say <= 0) return;
  detail::Arena* ar = detail::curArena();
  if (!ar || !ar->ready || !ar->dStats) return;
  unsigned long long h[4] = {};
  if (cudaMemcpyAsync(h, ar->dStats, sizeof(h), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
      cudaStreamSynchronize(stream) != cudaSuccess) {
    return;
  }
  if (h[0] > 0) {
    fprintf(stderr, "tci8ck: tiles=%llu zero=%llu (%.1f%%) | K128=%llu kept=%llu (skip=%.1f%%)\n",
            h[0], h[1], 100.0 * (double)h[1] / (double)h[0],
            h[2], h[3], 100.0 * (1.0 - (double)h[3] / (double)h[2]));
  }
}

}  // namespace tci8ck
#endif  // TCI8CK_IMPL
