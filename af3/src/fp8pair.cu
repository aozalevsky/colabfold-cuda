// AF3's unit of the pair track's e4m3 kernels (fp8kern.cuh): gridIn8K, triIn8K without biases, pairTransition8K's SwiGLU
// form - a translation unit of its own (a kernel's code depends on the size of the unit it is compiled in: dev/af2.md).
// The host side (fp8host.cuh, in af3.cu's unit) prepares the weights and calls the launchers below.
// (#875: AF3's pair stream is f16, zstream.cuh. The same line in af3.cu and fp8pair.cu: the two units share the pair. -DAF3_Z_F16=0: bf16)
#ifndef AF3_Z_F16
#define AF3_Z_F16 1
#endif
#include "fp8kern.cuh"
#include "fp8pair.h"
namespace f8a {
using namespace f8k;
static thread_local bool PAIR_BF16 = false;                 // (#875: the 16-bit pair is bf16 in an f16 build - fusedtriangle.cuh's BF16_PAIR)
void pairIsBf16(bool on) { PAIR_BF16 = on; }
template <class K> static void smemOnce(K kernel, bool& done, size_t bytes) {
  if (!done) { cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes); done = true; }
}
void launchGridIn8(bool pairBf16, int warps, const float* pair, const float* lnScale, const float* lnOffset, const __nv_fp8_e4m3* W8,
                   float alpha, half* out, int n, size_t q0, size_t rows, bool tr, const __nv_fp8_e4m3* Wb8, float alphaB, half* bias,
                   int heads, int stride, bool swap, const float* qb, uint8_t* kv8, uint8_t* vt8, size_t wlo, size_t whi, cudaStream_t stream) {
  const size_t smem = gridIn8Smem(warps);
  auto go = [&](auto wtag, auto ptag) {
    constexpr int WARPS = decltype(wtag)::value; using PT = typename decltype(ptag)::type;
    static thread_local bool done = false;
    smemOnce(gridIn8K<WARPS, PT>, done, smem);
    gridIn8K<WARPS, PT><<<(unsigned)((rows + 16 * WARPS - 1) / (16 * WARPS)), 32 * WARPS, smem, stream>>>(
      pair, lnScale, lnOffset, W8, alpha, out, n, q0, rows, tr, Wb8, alphaB, bias, heads, stride, swap, qb, kv8, vt8, wlo, whi);
  };
  struct BF { using type = zs::T; }; struct BO { using type = __nv_bfloat16; }; struct FL { using type = float; };
  if (warps == 8) { if (pairBf16 && zs::F16 && PAIR_BF16) go(std::integral_constant<int, 8>{}, BO{}); else if (pairBf16) go(std::integral_constant<int, 8>{}, BF{}); else go(std::integral_constant<int, 8>{}, FL{}); }
  else { if (pairBf16 && zs::F16 && PAIR_BF16) go(std::integral_constant<int, 4>{}, BO{}); else if (pairBf16) go(std::integral_constant<int, 4>{}, BF{}); else go(std::integral_constant<int, 4>{}, FL{}); }
}
void launchTriIn8(bool pairBf16, const float* pair, const float* mask, const float* lnScale, const float* lnOffset, const __nv_fp8_e4m3* Wt8,
                  float alpha, __nv_fp8_e4m3* a, __nv_fp8_e4m3* b, void* t2, bool t2e4m3, int n, int np, size_t cs, Rect rm,
                  cudaStream_t stream) {
  const size_t smem = triIn8Smem();
  f8k::Rect r; r.i0 = rm.i0; r.J = rm.J; r.j0 = rm.j0; r.size = rm.size; r.T = rm.T; r.ab0 = rm.ab0; r.ab1 = rm.ab1;
  auto go = [&](auto ptag, auto ttag) {
    using PT = typename decltype(ptag)::type; using T2 = typename decltype(ttag)::type;
    static thread_local bool done = false;
    smemOnce(triIn8K<PT, T2, false>, done, smem);
    triIn8K<PT, T2, false><<<(unsigned)((cs + 127) / 128), 128, smem, stream>>>(pair, mask, lnScale, lnOffset, Wt8, alpha, a, b, (T2*)t2, n, np, cs, nullptr, r);
  };
  struct BF { using type = zs::T; }; struct BO { using type = __nv_bfloat16; }; struct FL { using type = float; }; struct TH { using type = half; }; struct T8 { using type = F8; };
  if (pairBf16 && zs::F16 && PAIR_BF16) { if (t2e4m3) go(BO{}, T8{}); else go(BO{}, TH{}); }
  else if (pairBf16) { if (t2e4m3) go(BF{}, T8{}); else go(BF{}, TH{}); }
  else { if (t2e4m3) go(FL{}, T8{}); else go(FL{}, TH{}); }
}
size_t transition8Smem(int wm) {
  const size_t R = (size_t)16 * wm, hs = (size_t)2 * R * PT8_NC * 2, xs = R * 128 > hs ? R * 128 : hs;
  const size_t stage = (size_t)2 * PT8_NC * 128 + (size_t)PT8_NC * 128 * 2;      // a's and b's e4m3 tiles, W2's f16 chunk
  const size_t ys = (size_t)2 * wm * 16 * (32 + 4) * 4;        // the residual's staging, a warp 16 rows of 32 columns
  return xs + 2 * stage > ys ? xs + 2 * stage : ys;
}
void launchTransition8(bool pairBf16, int wm, float* x, const float* lnScale, const float* lnOffset, const __nv_fp8_e4m3* W1t,
                       const half* W2h, size_t rows, int I, float s1, cudaStream_t stream) {
  const void* W2t = W2h; const float s2 = 1.f;
  const size_t smem = transition8Smem(wm);
  auto go = [&](auto wtag, auto ptag) {
    constexpr int WM = decltype(wtag)::value; using PT = typename decltype(ptag)::type;
    static thread_local bool done = false;
    smemOnce(pairTransition8K<WM, PT, true>, done, smem);
    pairTransition8K<WM, PT, true><<<(unsigned)((rows + 16 * WM - 1) / (16 * WM)), 64 * WM, smem, stream>>>(x, lnScale, lnOffset, W1t, W2t, rows, I, nullptr, nullptr, s1, s2);
  };
  struct BF { using type = zs::T; }; struct BO { using type = __nv_bfloat16; }; struct FL { using type = float; };
  if (wm == 8) { if (pairBf16 && zs::F16 && PAIR_BF16) go(std::integral_constant<int, 8>{}, BO{}); else if (pairBf16) go(std::integral_constant<int, 8>{}, BF{}); else go(std::integral_constant<int, 8>{}, FL{}); }
  else { if (pairBf16 && zs::F16 && PAIR_BF16) go(std::integral_constant<int, 4>{}, BO{}); else if (pairBf16) go(std::integral_constant<int, 4>{}, BF{}); else go(std::integral_constant<int, 4>{}, FL{}); }
}
}  // namespace f8a

namespace trtoma {
template <class T> static __device__ __forceinline__ float toF(T v) {
  if constexpr (std::is_same_v<T, float>) { return v; }
  else if constexpr (std::is_same_v<T, half>) { return __half2float(v); }
  else if constexpr (std::is_same_v<T, __nv_bfloat16>) { return __bfloat162float(v); }
  else { return zs::toF(v); }
}
template <class T> static __device__ __forceinline__ T fromF(float v) {
  if constexpr (std::is_same_v<T, float>) { return v; }
  else if constexpr (std::is_same_v<T, half>) { return __float2half(v); }
  else if constexpr (std::is_same_v<T, __nv_bfloat16>) { return __float2bfloat16(v); }
  else { return zs::fromF(v); }
}

__global__ void poolSingleMaskK(const float* __restrict__ single, const float* __restrict__ seqMask,
                                float* __restrict__ singleC, float* __restrict__ singleC0, float* __restrict__ seqMaskC,
                                const int* __restrict__ grpTok0, const int* __restrict__ grpTok1, int m, int Cs) {
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t total = (size_t)m * Cs;
  if (idx >= total) return;
  const int g = (int)(idx / Cs), c = (int)(idx % Cs);
  const int t0 = grpTok0[g], t1 = grpTok1[g];
  const float v = t1 >= 0 ? 0.5f * (single[(size_t)t0 * Cs + c] + single[(size_t)t1 * Cs + c]) : single[(size_t)t0 * Cs + c];
  singleC[idx] = v;
  singleC0[idx] = v;
  if (c == 0) seqMaskC[g] = t1 >= 0 ? 0.5f * (seqMask[t0] + seqMask[t1]) : seqMask[t0];
}

template <class PT>
__global__ void poolPairK(const PT* __restrict__ pair, const float* __restrict__ pairMask,
                          PT* __restrict__ pairC, float* __restrict__ pairMaskC,
                          float* __restrict__ triMaskOut, float* __restrict__ triMaskIn,
                          float triSingW, float triPairW,
                          const int* __restrict__ grpTok0, const int* __restrict__ grpTok1, int n, int m, int C) {
  const int g = (int)blockIdx.y, h = (int)blockIdx.x;
  if (g >= m || h >= m) return;
  const int i0 = grpTok0[g], i1 = grpTok1[g];
  const int j0 = grpTok0[h], j1 = grpTok1[h];
  const float inv = (i1 >= 0 && j1 >= 0) ? 0.25f : ((i1 >= 0 || j1 >= 0) ? 0.5f : 1.f);
  const size_t dstBase = ((size_t)g * m + h) * C;
  const size_t b00 = ((size_t)i0 * n + j0) * C;
  const size_t b01 = j1 >= 0 ? ((size_t)i0 * n + j1) * C : 0;
  const size_t b10 = i1 >= 0 ? ((size_t)i1 * n + j0) * C : 0;
  const size_t b11 = (i1 >= 0 && j1 >= 0) ? ((size_t)i1 * n + j1) * C : 0;
  for (int c = (int)threadIdx.x; c < C; c += (int)blockDim.x) {
    float sum = toF(pair[b00 + c]);
    if (j1 >= 0) sum += toF(pair[b01 + c]);
    if (i1 >= 0) sum += toF(pair[b10 + c]);
    if (i1 >= 0 && j1 >= 0) sum += toF(pair[b11 + c]);
    pairC[dstBase + c] = fromF<PT>(sum * inv);
  }
  if (threadIdx.x == 0) {
    float ms = pairMask[(size_t)i0 * n + j0];
    if (j1 >= 0) ms += pairMask[(size_t)i0 * n + j1];
    if (i1 >= 0) ms += pairMask[(size_t)i1 * n + j0];
    if (i1 >= 0 && j1 >= 0) ms += pairMask[(size_t)i1 * n + j1];
    const float pm = ms * inv;
    pairMaskC[(size_t)g * m + h] = pm;
    if (triMaskOut) triMaskOut[(size_t)g * m + h] = pm * (j1 < 0 ? triSingW : triPairW);
    if (triMaskIn)  triMaskIn[(size_t)g * m + h]  = pm * (i1 < 0 ? triSingW : triPairW);
  }
}

__global__ void unpoolSingleK(float* __restrict__ single, const float* __restrict__ singleC, const float* __restrict__ singleC0,
                              const int* __restrict__ grpTok0, const int* __restrict__ grpTok1, int m, int Cs, int mode, float alpha) {
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t total = (size_t)m * Cs;
  if (idx >= total) return;
  const int g = (int)(idx / Cs), c = (int)(idx % Cs);
  const int t0 = grpTok0[g], t1 = grpTok1[g];
  const float sc = singleC[idx];
  if (mode == 2) {
    single[(size_t)t0 * Cs + c] = sc;
    if (t1 >= 0) single[(size_t)t1 * Cs + c] = sc;
  } else {
    const float d = sc - singleC0[idx];
    single[(size_t)t0 * Cs + c] += alpha * d;
    if (t1 >= 0) single[(size_t)t1 * Cs + c] += alpha * d;
  }
}

template <class PT>
__global__ void unpoolPairK(PT* __restrict__ pair, const PT* __restrict__ pairC,
                            const int* __restrict__ grpTok0, const int* __restrict__ grpTok1,
                            int n, int m, int C, int mode, float alpha) {
  const int g = (int)blockIdx.y, h = (int)blockIdx.x;
  if (g >= m || h >= m) return;
  const int i0 = grpTok0[g], i1 = grpTok1[g];
  if (g == h) {
    if (mode == 3 || mode == 4) return;
    if (mode == 5 && i1 >= 0) return;
  }
  const int j0 = grpTok0[h], j1 = grpTok1[h];
  const float inv = (i1 >= 0 && j1 >= 0) ? 0.25f : ((i1 >= 0 || j1 >= 0) ? 0.5f : 1.f);
  const size_t srcBase = ((size_t)g * m + h) * C;
  const size_t b00 = ((size_t)i0 * n + j0) * C;
  const size_t b01 = j1 >= 0 ? ((size_t)i0 * n + j1) * C : 0;
  const size_t b10 = i1 >= 0 ? ((size_t)i1 * n + j0) * C : 0;
  const size_t b11 = (i1 >= 0 && j1 >= 0) ? ((size_t)i1 * n + j1) * C : 0;
  const bool w00 = !(mode == 4 && (i0 - j0 <= 1 && j0 - i0 <= 1));
  const bool w01 = j1 >= 0 && !(mode == 4 && (i0 - j1 <= 1 && j1 - i0 <= 1));
  const bool w10 = i1 >= 0 && !(mode == 4 && (i1 - j0 <= 1 && j0 - i1 <= 1));
  const bool w11 = (i1 >= 0 && j1 >= 0) && !(mode == 4 && (i1 - j1 <= 1 && j1 - i1 <= 1));
  for (int c = (int)threadIdx.x; c < C; c += (int)blockDim.x) {
    const PT pc = pairC[srcBase + c];
    if (mode == 2) {
      pair[b00 + c] = pc;
      if (j1 >= 0) pair[b01 + c] = pc;
      if (i1 >= 0) pair[b10 + c] = pc;
      if (i1 >= 0 && j1 >= 0) pair[b11 + c] = pc;
    } else {
      const float v00 = toF(pair[b00 + c]);
      const float v01 = j1 >= 0 ? toF(pair[b01 + c]) : 0.f;
      const float v10 = i1 >= 0 ? toF(pair[b10 + c]) : 0.f;
      const float v11 = (i1 >= 0 && j1 >= 0) ? toF(pair[b11 + c]) : 0.f;
      float sum = v00;
      if (j1 >= 0) sum += v01;
      if (i1 >= 0) sum += v10;
      if (i1 >= 0 && j1 >= 0) sum += v11;
      const PT c0 = fromF<PT>(sum * inv);
      const float d = toF(pc) - toF(c0);
      if (w00) pair[b00 + c] = fromF<PT>(v00 + alpha * d);
      if (w01) pair[b01 + c] = fromF<PT>(v01 + alpha * d);
      if (w10) pair[b10 + c] = fromF<PT>(v10 + alpha * d);
      if (w11) pair[b11 + c] = fromF<PT>(v11 + alpha * d);
    }
  }
}

void launchPool(bool pair16, const float* pair, const float* single, const float* pairMask, const float* seqMask,
                float* pairC, float* singleC, float* singleC0, float* pairMaskC, float* seqMaskC,
                const int* grpTok0, const int* grpTok1, int n, int m, int C, int Cs, cudaStream_t stream,
                float* triMaskOut, float* triMaskIn, float triSingW, float triPairW) {
  const size_t sTot = (size_t)m * Cs;
  poolSingleMaskK<<<(unsigned)((sTot + 255) / 256), 256, 0, stream>>>(
      single, seqMask, singleC, singleC0, seqMaskC, grpTok0, grpTok1, m, Cs);
  const dim3 grid((unsigned)m, (unsigned)m);
  const int thr = C >= 128 ? 128 : 64;
  auto go = [&](auto ptag) {
    using PT = typename decltype(ptag)::type;
    poolPairK<PT><<<grid, thr, 0, stream>>>(
        reinterpret_cast<const PT*>(pair), pairMask, reinterpret_cast<PT*>(pairC),
        pairMaskC, triMaskOut, triMaskIn, triSingW, triPairW, grpTok0, grpTok1, n, m, C);
  };
  struct BF { using type = zs::T; }; struct BO { using type = __nv_bfloat16; }; struct FL { using type = float; };
  if (pair16 && zs::F16 && f8a::PAIR_BF16) go(BO{});
  else if (pair16) go(BF{});
  else go(FL{});
}

void launchUnpool(bool pair16, float* pair, float* single, const float* pairC,
                  const float* singleC, const float* singleC0, const int* grpTok0, const int* grpTok1,
                  int n, int m, int C, int Cs, int mode, float alpha, cudaStream_t stream) {
  const size_t sTot = (size_t)m * Cs;
  unpoolSingleK<<<(unsigned)((sTot + 255) / 256), 256, 0, stream>>>(
      single, singleC, singleC0, grpTok0, grpTok1, m, Cs, mode, alpha);
  const dim3 grid((unsigned)m, (unsigned)m);
  const int thr = C >= 128 ? 128 : 64;
  auto go = [&](auto ptag) {
    using PT = typename decltype(ptag)::type;
    unpoolPairK<PT><<<grid, thr, 0, stream>>>(
        reinterpret_cast<PT*>(pair), reinterpret_cast<const PT*>(pairC),
        grpTok0, grpTok1, n, m, C, mode, alpha);
  };
  struct BF { using type = zs::T; }; struct BO { using type = __nv_bfloat16; }; struct FL { using type = float; };
  if (pair16 && zs::F16 && f8a::PAIR_BF16) go(BO{});
  else if (pair16) go(BF{});
  else go(FL{});
}

template <class TB>
__global__ void keyMultBiasK(TB* __restrict__ bias, const int* __restrict__ grpTok1,
                             const float* __restrict__ seqMaskC,
                             int n, int stride, int heads, float delta, bool biasTrans) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t total = (size_t)heads * n * n;
  if (t >= total) return;
  const int j = (int)(t % n);
  const size_t rest = t / n;
  const int i = (int)(rest % n);
  const int keyIdx = biasTrans ? i : j;
  if (grpTok1[keyIdx] >= 0) return;
  if (seqMaskC && seqMaskC[keyIdx] <= 0.f) return;
  const int h = (int)(rest / n);
  const size_t off = ((size_t)h * n + i) * stride + j;
  const float v = toF(bias[off]);
  if (v <= -1e4f) return;
  bias[off] = fromF<TB>(v + delta);
}

void launchKeyMultBias(half* bias, const int* grpTok1, const float* seqMaskC,
                       int n, int stride, int heads, float delta, cudaStream_t stream, bool biasTrans) {
  const size_t total = (size_t)heads * n * n;
  if (total == 0) return;
  keyMultBiasK<half><<<(unsigned)((total + 255) / 256), 256, 0, stream>>>(
      bias, grpTok1, seqMaskC, n, stride, heads, delta, biasTrans);
}

void launchKeyMultBias(float* bias, const int* grpTok1, const float* seqMaskC,
                       int n, int stride, int heads, float delta, cudaStream_t stream, bool biasTrans) {
  const size_t total = (size_t)heads * n * n;
  if (total == 0) return;
  keyMultBiasK<float><<<(unsigned)((total + 255) / 256), 256, 0, stream>>>(
      bias, grpTok1, seqMaskC, n, stride, heads, delta, biasTrans);
}

template <class TB>
__global__ void singleKeyMultBiasK(TB* __restrict__ pl, const int* __restrict__ grpTok1,
                                   const float* __restrict__ seqMaskC,
                                   int n, size_t plHead, int heads, float delta) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t total = (size_t)heads * n * n;
  if (t >= total) return;
  const int j = (int)(t % n);
  if (grpTok1[j] >= 0) return;
  if (seqMaskC && seqMaskC[j] <= 0.f) return;
  const size_t rest = t / n;
  const int i = (int)(rest % n);
  const int h = (int)(rest / n);
  const size_t off = (size_t)h * plHead + (size_t)i * n + j;
  const float v = toF(pl[off]);
  if (v <= -1e4f) return;
  pl[off] = fromF<TB>(v + delta);
}

void launchSingleKeyMultBias(half* pl, const int* grpTok1, const float* seqMaskC,
                             int n, size_t plHead, int heads, float delta, cudaStream_t stream) {
  const size_t total = (size_t)heads * n * n;
  if (total == 0) return;
  singleKeyMultBiasK<half><<<(unsigned)((total + 255) / 256), 256, 0, stream>>>(
      pl, grpTok1, seqMaskC, n, plHead, heads, delta);
}

void launchSingleKeyMultBias(float* pl, const int* grpTok1, const float* seqMaskC,
                             int n, size_t plHead, int heads, float delta, cudaStream_t stream) {
  const size_t total = (size_t)heads * n * n;
  if (total == 0) return;
  singleKeyMultBiasK<float><<<(unsigned)((total + 255) / 256), 256, 0, stream>>>(
      pl, grpTok1, seqMaskC, n, plHead, heads, delta);
}

template <class PT>
__global__ void gatherPairStripF32K(const PT* __restrict__ pair,
                                    const int* __restrict__ protIdx, const int* __restrict__ ligIdx,
                                    float* __restrict__ outF32, int n, int nProt, int nLig, int C) {
  const size_t halfRows = (size_t)nProt * nLig;
  const size_t total = (size_t)2 * halfRows * C;
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int c = (int)(idx % C);
  const size_t row = idx / C;
  const bool trans = row >= halfRows;
  const size_t r = trans ? (row - halfRows) : row;
  const int p = (int)(r / nLig), l = (int)(r % nLig);
  const int ip = protIdx[p], jl = ligIdx[l];
  const size_t src = (trans ? ((size_t)jl * n + ip) : ((size_t)ip * n + jl)) * C + c;
  outF32[idx] = toF(pair[src]);
}

void launchGatherPairStripF32(bool pair16, const float* pair, const int* protIdx, const int* ligIdx,
                              float* outF32, int n, int nProt, int nLig, int C, cudaStream_t stream) {
  const size_t total = (size_t)2 * nProt * nLig * C;
  if (total == 0) return;
  const unsigned gr = (unsigned)((total + 255) / 256);
  auto go = [&](auto ptag) {
    using PT = typename decltype(ptag)::type;
    gatherPairStripF32K<PT><<<gr, 256, 0, stream>>>(
        reinterpret_cast<const PT*>(pair), protIdx, ligIdx, outF32, n, nProt, nLig, C);
  };
  struct BF { using type = zs::T; }; struct BO { using type = __nv_bfloat16; }; struct FL { using type = float; };
  if (pair16 && zs::F16 && f8a::PAIR_BF16) go(BO{});
  else if (pair16) go(BF{});
  else go(FL{});
}

__global__ void pocketScoreStripK(const float* __restrict__ halfLogits, float* __restrict__ protMaxP,
                                  int nProt, int nLig, int bins, int nearBins, float symScale) {
  const int p = (int)blockIdx.x;
  if (p >= nProt) return;
  const size_t halfRows = (size_t)nProt * nLig;
  float best = 0.f;
  for (int l = (int)threadIdx.x; l < nLig; l += (int)blockDim.x) {
    const size_t r = (size_t)p * nLig + l;
    const float* l0 = halfLogits + r * bins;
    const float* l1 = halfLogits + (halfRows + r) * bins;
    float mx = -1e30f;
    for (int b = 0; b < bins; ++b) mx = fmaxf(mx, (l0[b] + l1[b]) * symScale);
    float tot = 0.f, near = 0.f;
    for (int b = 0; b < bins; ++b) {
      const float e = expf((l0[b] + l1[b]) * symScale - mx);
      tot += e;
      if (b < nearBins) near += e;
    }
    const float prob = tot > 0.f ? (near / tot) : 0.f;
    if (prob > best) best = prob;
  }
  for (int o = 16; o > 0; o >>= 1) best = fmaxf(best, __shfl_xor_sync(0xffffffffu, best, o));
  __shared__ float sMax[4];
  if ((threadIdx.x & 31) == 0) sMax[threadIdx.x >> 5] = best;
  __syncthreads();
  if (threadIdx.x == 0) {
    float gBest = sMax[0];
    for (int w = 1; w < (int)(blockDim.x >> 5); ++w) gBest = fmaxf(gBest, sMax[w]);
    if (gBest > protMaxP[p]) protMaxP[p] = gBest;
  }
}

void launchPocketScoreStrip(const float* halfLogits, float* protMaxP,
                            int nProt, int nLig, int bins, int nearBins, float symScale, cudaStream_t stream) {
  if (nProt <= 0 || nLig <= 0 || bins <= 0) return;
  pocketScoreStripK<<<(unsigned)nProt, 128, 0, stream>>>(halfLogits, protMaxP, nProt, nLig, bins, nearBins, symScale);
}
}  // namespace trtoma
