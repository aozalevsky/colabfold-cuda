// AF3's unit of the pair track's e4m3 kernels (fp8kern.cuh, compiled in fp8pair.cu): what af3.cu's unit calls. The host
// side (fp8host.cuh) decides when a form applies and prepares the e4m3 weights.
#pragma once
#include <cstdint>
#include <cstddef>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
namespace f8a {
void pairIsBf16(bool on);     // (#875) the 16-bit pair of the calls below is bf16, in a build whose stream is f16
struct Rect { int i0 = 0, J = 0, j0 = 0; size_t size = 0; bool T = false; int ab0 = 0, ab1 = -1; };
// gridInK's form at C 128, NQ 512, NC 64 columns a stage (64 x 128 bytes), one row tile a warp
constexpr size_t gridIn8Smem(int warps) {
  const size_t st = (size_t)64 * 128, xs = (size_t)16 * warps * 128, ys = (size_t)16 * warps * (64 + 8) * 2;
  return 2 * st + (xs > st + ys ? xs : st + ys);
}
// triIn256K's form at C 128, 4 warps x 2 row tiles, two e4m3 tiles a stage
constexpr size_t triIn8Smem() {
  const size_t rows = (size_t)128 * 128, stage = (size_t)2 * 16 * 128, ab = (size_t)2 * 8 * (128 + 8), t2s = (size_t)4 * 16 * 32 * 2;
  const size_t main = 2 * stage + (ab > t2s ? ab : t2s);
  return rows > main ? rows : main;
}
// the SwiGLU transition at C 128, wm row tiles of 16 a block: the rows, two stages of a's, b's and W2's chunks, the
// residual's staging
size_t transition8Smem(int wm);
void launchGridIn8(bool pairBf16, int warps, const float* pair, const float* lnScale, const float* lnOffset, const __nv_fp8_e4m3* W8,
                   float alpha, half* out, int n, size_t q0, size_t rows, bool tr, const __nv_fp8_e4m3* Wb8, float alphaB, half* bias,
                   int heads, int stride, bool swap, const float* qb, uint8_t* kv8, uint8_t* vt8, size_t wlo, size_t whi, cudaStream_t stream);
// t2: the gate, f16 or (t2e4m3) e4m3; no biases (AF3's lineage)
void launchTriIn8(bool pairBf16, const float* pair, const float* mask, const float* lnScale, const float* lnOffset, const __nv_fp8_e4m3* Wt8,
                  float alpha, __nv_fp8_e4m3* a, __nv_fp8_e4m3* b, void* t2, bool t2e4m3, int n, int np, size_t cs, Rect rm,
                  cudaStream_t stream);
// x += SwiGLU(LN(x) W1) W2 at C 128, the hybrid form: W1t [2 I][C] e4m3 (a's rows then b's) at scale s1 (with the rows'),
// the intermediate f16 and W2 f16 as stored ([I][C], W2h)
void launchTransition8(bool pairBf16, int wm, float* x, const float* lnScale, const float* lnOffset, const __nv_fp8_e4m3* W1t,
                       const half* W2h, size_t rows, int I, float s1, cudaStream_t stream);
}
namespace trtoma {
// Early-pass 2:1 contiguous same-chain Pairformer token coarsening (AF3_TRUNK_TOMA):
// pool full-resolution pair/single/masks into coarse buffers (no pairC0 needed: unpoolPairK recomputes
// the exact 00,01,10,11 mean rounded once through PT from unmodified full-resolution pair),
// and unpool back into full-resolution pair/single via residual-delta (mode 1), direct (mode 2),
// diagonal-group protected residual-delta (mode 3, default: skips all g == h on pair), peptide-bond protected
// (mode 4: skips g == h or |i-j| <= 1), or merged-group-only diagonal protected (mode 5: skips g == h only when
// grpTok1[g] >= 0, updating singleton ligand/DNA/RNA/modified/covalent/tail diagonals cleanly).
void launchPool(bool pair16, const float* pair, const float* single, const float* pairMask, const float* seqMask,
                float* pairC, float* singleC, float* singleC0, float* pairMaskC, float* seqMaskC,
                const int* grpTok0, const int* grpTok1, int n, int m, int C, int Cs, cudaStream_t stream,
                float* triMaskOut = nullptr, float* triMaskIn = nullptr, float triSingW = 1.f, float triPairW = 1.f);
void launchUnpool(bool pair16, float* pair, float* single, const float* pairC,
                  const float* singleC, const float* singleC0, const int* grpTok0, const int* grpTok1,
                  int n, int m, int C, int Cs, int mode, float alpha, cudaStream_t stream);
// Opt-in AF3_TRUNK_TOMA_KEYMULT=1: add `delta` (-1.0f in base-2 half bias, -ln2 in f32) to unmasked singleton
// (grpTok1[j] < 0) key columns j < n of bias[heads][n][stride], leaving merged groups and padding [n, stride) untouched.
void launchKeyMultBias(half* bias, const int* grpTok1, const float* seqMaskC,
                       int n, int stride, int heads, float delta, cudaStream_t stream, bool biasTrans = false);
void launchKeyMultBias(float* bias, const int* grpTok1, const float* seqMaskC,
                       int n, int stride, int heads, float delta, cudaStream_t stream, bool biasTrans = false);
// Opt-in AF3_TRUNK_TOMA_STKM=1: add `delta` (-ln2) to unmasked singleton key columns j < n of single-track pair logits pl[heads][plHead].
void launchSingleKeyMultBias(half* pl, const int* grpTok1, const float* seqMaskC,
                             int n, size_t plHead, int heads, float delta, cudaStream_t stream);
void launchSingleKeyMultBias(float* pl, const int* grpTok1, const float* seqMaskC,
                             int n, size_t plHead, int heads, float delta, cudaStream_t stream);
// Opt-in AF3_TRUNK_TOMA_POCKET: Pass-0 distogram strip gather + max P(d < cutoff) per protein residue vs non-protein tokens.
void launchGatherPairStripF32(bool pair16, const float* pair, const int* protIdx, const int* ligIdx,
                              float* outF32, int n, int nProt, int nLig, int C, cudaStream_t stream);
void launchPocketScoreStrip(const float* halfLogits, float* protMaxP,
                            int nProt, int nLig, int bins, int nearBins, float symScale, cudaStream_t stream);
}
