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
// Opt-in DaTMe (arXiv:2610.22370) variable-size CSR pool/unpool + spatiotemporal signal kernel:
void launchDatmeSignals(const float* single, const float* prevSingle,
                        const int* segBeg, const int* segEnd,
                        float* outTemp, float* outSpat,
                        int n, int Cs, int scaleS, cudaStream_t stream);
void launchPoolCsr(bool pair16, const float* pair, const float* single, const float* pairMask, const float* seqMask,
                   float* pairC, float* singleC, float* singleC0, float* pairMaskC, float* seqMaskC,
                   const int* grpOff, const int* grpTok, int n, int m, int C, int Cs, cudaStream_t stream);
void launchUnpoolCsr(bool pair16, float* pair, float* single, const float* pairC,
                     const float* singleC, const float* singleC0, const int* grpOff, const int* grpTok,
                     int n, int m, int C, int Cs, int mode, float alpha, cudaStream_t stream);
}

// Dynamics-aware Token Merging (DaTMe, arXiv:2610.22370) partner selection for 1D polymer chains.
// Pure host C++17 (no CUDA deps): deterministic role assignment (anchors S_con, safe sources S_src),
// P-partition spatially distributed source completion (S_src*), and locality-constrained routing to D.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace datme {

struct Config {
  int mode = 1;         // 1=dual temp+spat (DaTMe Alg. 1), 2=temp-only, 3=spat-only, 4=det-random control
  float ratio = 0.50f;  // target compression ratio r on mergeable protein tokens (ignored if targetMerge > 0)
  int targetMerge = -1; // exact merge count n_tgt = N - M_static for apples-to-apples matched-ratio comparison
  float anchorFrac = -1.f; // <0: exact DaTMe TopFrac_{1-r}; >0: explicit anchor fraction on temp & spat
  int maxGrp = 4;       // max tokens merged into one cluster (clamped >= 2)
  int partitions = 4;   // P spatial grid partitions for balanced source completion (DaTMe default P=4)
  bool contig = true;   // true: anchor-partitioned 1D Voronoi contiguous intervals [m0..m1]; false: general CSR
  uint64_t seed = 1u;   // deterministic seed for mode==4 random control
};

struct Plan {
  int m = 0;
  int nProt = 0;
  int nAnchors = 0;
  int nSrcCore = 0;
  int nSrcTotal = 0;
  int nDst = 0;
  int maxGrpActual = 1;
  // CSR representation (always populated, sorted by group representative token index):
  std::vector<int> grpOff;   // length m + 1
  std::vector<int> grpTok;   // length n
  // Contiguous representation (valid when cfg.contig == true): m0[g]=first, m1[g]=-1 (size 1) or last (size >= 2)
  std::vector<int> m0;       // length m
  std::vector<int> m1;       // length m
  std::vector<int> tok2m;    // length n
};

inline uint64_t splitmix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

// Compute contiguous same-chain consecutive-residue non-keep1 segments [segBeg[i], segEnd[i]) for every token i.
inline void buildPolymerSegments(int n, const std::vector<uint8_t>& keep1,
                                 const int* asym, const int* resIdx,
                                 std::vector<int>& segBeg, std::vector<int>& segEnd) {
  segBeg.resize(n);
  segEnd.resize(n);
  for (int i = 0; i < n; ) {
    if (keep1[i]) {
      segBeg[i] = i;
      segEnd[i] = i + 1;
      ++i;
      continue;
    }
    int j = i + 1;
    while (j < n && !keep1[j] &&
           (!asym || asym[j] == asym[i]) &&
           (!resIdx || resIdx[j] == resIdx[j - 1] + 1)) {
      ++j;
    }
    for (int k = i; k < j; ++k) {
      segBeg[k] = i;
      segEnd[k] = j;
    }
    i = j;
  }
}

// Execute DaTMe Algorithm 1 (arXiv:2610.22370) on polymer tokens [!keep1[i]].
inline Plan buildPlan(int n, const std::vector<uint8_t>& keep1,
                      const int* asym, const int* resIdx,
                      const std::vector<float>& tempSig,
                      const std::vector<float>& spatSig,
                      const Config& cfg, bool keepEnds = false) {
  Plan pl{};
  const int maxG = std::max(2, std::min(16, cfg.maxGrp));
  const int P = std::max(1, cfg.partitions);

  // Build effective keep1 (adding optional chain termini) and contiguous segments.
  std::vector<uint8_t> effKeep = keep1;
  std::vector<int> segBeg, segEnd;
  buildPolymerSegments(n, keep1, asym, resIdx, segBeg, segEnd);
  if (keepEnds) {
    for (int i = 0; i < n; ) {
      const int e = segEnd[i];
      if (!effKeep[i] && (e - i) >= 4) {
        effKeep[i] = 1;
        effKeep[e - 1] = 1;
      }
      i = e;
    }
    buildPolymerSegments(n, effKeep, asym, resIdx, segBeg, segEnd);
  }

  // Collect mergeable protein tokens (only in segments of length >= 2).
  std::vector<int> prot;
  prot.reserve(n);
  std::vector<int> tok2p(n, -1);
  int numSegs = 0;
  for (int i = 0; i < n; ) {
    const int e = segEnd[i];
    if (!effKeep[i] && (e - i) >= 2) {
      ++numSegs;
      for (int k = i; k < e; ++k) {
        tok2p[k] = (int)prot.size();
        prot.push_back(k);
      }
    } else if (!effKeep[i]) {
      effKeep[i] = 1; // isolated length-1 segment stays 1:1
    }
    i = e;
  }

  const int np = (int)prot.size();
  pl.nProt = np;
  if (np < 2) {
    pl.m = n;
    pl.grpOff.resize(n + 1);
    pl.grpTok.resize(n);
    pl.m0.resize(n);
    pl.m1.assign(n, -1);
    pl.tok2m.resize(n);
    for (int i = 0; i < n; ++i) {
      pl.grpOff[i] = i;
      pl.grpTok[i] = i;
      pl.m0[i] = i;
      pl.tok2m[i] = i;
    }
    pl.grpOff[n] = n;
    return pl;
  }

  // Maximum feasible merges respecting at least 1 destination per segment and maxG per destination.
  int maxPossibleMerges = 0;
  for (int i = 0; i < n; ) {
    const int e = segEnd[i];
    if (!effKeep[i]) {
      const int L = e - i;
      const int minGroups = (L + maxG - 1) / maxG;
      maxPossibleMerges += (L - minGroups);
    }
    i = e;
  }
  int nTgt = (cfg.targetMerge >= 0) ? cfg.targetMerge : (int)std::floor((double)cfg.ratio * (double)np);
  nTgt = std::max(0, std::min(nTgt, maxPossibleMerges));
  if (nTgt == 0) {
    pl.m = n;
    pl.grpOff.resize(n + 1);
    pl.grpTok.resize(n);
    pl.m0.resize(n);
    pl.m1.assign(n, -1);
    pl.tok2m.resize(n);
    for (int i = 0; i < n; ++i) {
      pl.grpOff[i] = i;
      pl.grpTok[i] = i;
      pl.m0[i] = i;
      pl.tok2m[i] = i;
    }
    pl.grpOff[n] = n;
    return pl;
  }

  // Extract per-protein-token scores for ranking.
  std::vector<float> tVal(np, 0.f), sVal(np, 0.f);
  for (int p = 0; p < np; ++p) {
    const int tok = prot[p];
    if (cfg.mode == 4) {
      const float r0 = (float)(splitmix64(((uint64_t)tok << 32) ^ cfg.seed ^ 0x1111ULL) & 0xffffffULL) / 16777216.f;
      const float r1 = (float)(splitmix64(((uint64_t)tok << 32) ^ cfg.seed ^ 0x2222ULL) & 0xffffffULL) / 16777216.f;
      tVal[p] = r0;
      sVal[p] = r1;
    } else {
      const float tv = (tok < (int)tempSig.size() && std::isfinite(tempSig[tok])) ? tempSig[tok] : 0.f;
      const float sv = (tok < (int)spatSig.size() && std::isfinite(spatSig[tok])) ? spatSig[tok] : 0.f;
      tVal[p] = (cfg.mode == 3) ? sv : tv;
      sVal[p] = (cfg.mode == 2) ? tv : sv;
    }
  }

  // Deterministic ascending rank orders on temp & spat.
  std::vector<int> ordT(np), ordS(np), rankT(np), rankS(np);
  for (int p = 0; p < np; ++p) { ordT[p] = p; ordS[p] = p; }
  std::stable_sort(ordT.begin(), ordT.end(), [&](int a, int b) { return tVal[a] < tVal[b]; });
  std::stable_sort(ordS.begin(), ordS.end(), [&](int a, int b) { return sVal[a] < sVal[b]; });
  for (int r = 0; r < np; ++r) { rankT[ordT[r]] = r; rankS[ordS[r]] = r; }

  // 1. Dynamics-Aware Role Assignment (Algorithm 1 lines 6-7):
  //    S_src = BotFrac_r(M_temp) ∩ BotFrac_r(M_spat)
  //    S_con = TopFrac_{1-r}(M_temp) ∩ TopFrac_{1-r}(M_spat) \ S_src
  std::vector<uint8_t> isSrcCore(np, 0), isAnchor(np, 0);
  {
    std::vector<uint8_t> lowT(np, 0), lowS(np, 0);
    for (int r = 0; r < nTgt; ++r) { lowT[ordT[r]] = 1; lowS[ordS[r]] = 1; }
    for (int p = 0; p < np; ++p) {
      if (lowT[p] && lowS[p]) isSrcCore[p] = 1;
    }
  }
  {
    const int highCnt = (cfg.anchorFrac > 0.f)
        ? std::clamp((int)std::floor((double)cfg.anchorFrac * (double)np), 1, np)
        : std::clamp(np - nTgt, 1, np);
    std::vector<uint8_t> hiT(np, 0), hiS(np, 0);
    for (int r = np - highCnt; r < np; ++r) { hiT[ordT[r]] = 1; hiS[ordS[r]] = 1; }
    std::vector<int> ancCand;
    ancCand.reserve(np);
    for (int p = 0; p < np; ++p) {
      if (hiT[p] && hiS[p] && !isSrcCore[p]) {
        isAnchor[p] = 1;
        ancCand.push_back(p);
      }
    }
    // Cap anchors so remaining non-anchor tokens can still absorb nTgt merges within maxG.
    // Need at least ceil(nTgt / (maxG - 1)) destinations (and >= numSegs destinations).
    const int minDstNeeded = std::max(numSegs, (nTgt + maxG - 2) / (maxG - 1));
    const int maxAnc = std::max(0, np - nTgt - minDstNeeded);
    if ((int)ancCand.size() > maxAnc) {
      std::stable_sort(ancCand.begin(), ancCand.end(), [&](int a, int b) {
        return (rankT[a] + rankS[a]) > (rankT[b] + rankS[b]);
      });
      for (int idx = maxAnc; idx < (int)ancCand.size(); ++idx) isAnchor[ancCand[idx]] = 0;
    }
  }

  // 2. Spatially Distributed Source Completion (Algorithm 1 lines 10-12):
  std::vector<uint8_t> isSrc = isSrcCore;
  int srcCnt = 0;
  for (int p = 0; p < np; ++p) if (isSrc[p]) ++srcCnt;
  if (srcCnt < nTgt) {
    const int extra = nTgt - srcCnt;
    std::vector<std::vector<int>> cells(P);
    for (int p = 0; p < np; ++p) {
      if (isSrc[p] || isAnchor[p]) continue;
      const int cid = std::min(P - 1, (int)((int64_t)p * P / np));
      cells[cid].push_back(p);
    }
    // Deterministic ascending combined rank inside each spatial cell (lowest importance merged first!).
    for (int c = 0; c < P; ++c) {
      std::stable_sort(cells[c].begin(), cells[c].end(), [&](int a, int b) {
        return (rankT[a] + rankS[a]) < (rankT[b] + rankS[b]);
      });
    }
    std::vector<size_t> cur(P, 0);
    const int baseQ = extra / P, remQ = extra % P;
    int taken = 0;
    for (int c = 0; c < P; ++c) {
      const size_t q = std::min(cells[c].size(), (size_t)(baseQ + (c < remQ ? 1 : 0)));
      for (size_t k = 0; k < q; ++k) { isSrc[cells[c][k]] = 1; ++taken; }
      cur[c] = q;
    }
    while (taken < extra) {
      bool prog = false;
      for (int c = 0; c < P && taken < extra; ++c) {
        if (cur[c] < cells[c].size()) {
          isSrc[cells[c][cur[c]++]] = 1;
          ++taken;
          prog = true;
        }
      }
      if (!prog) break;
    }
    srcCnt += taken;
  }

  // 3. Locality-Constrained Routing (Algorithm 1 lines 15-19):
  //    Build per-group token lists, guaranteeing chain-boundary isolation and maxGrp cap.
  std::vector<std::vector<int>> groups;
  groups.reserve(n);

  if (cfg.contig) {
    // Anchor-partitioned 1D Voronoi intervals: every anchor stays 1:1; each non-anchor contiguous
    // sub-run [r0, r1) routes every SRC token to its nearest DST token inside [r0, r1), which is
    // mathematically guaranteed to yield contiguous intervals [lo..hi] without ever crossing an anchor!
    auto emitContigSpan = [&](int lo, int hi) {
      const int len = hi - lo + 1;
      if (len <= maxG) {
        std::vector<int> g(len);
        for (int k = 0; k < len; ++k) g[k] = lo + k;
        groups.push_back(std::move(g));
        return;
      }
      const int nChunks = (len + maxG - 1) / maxG;
      const int base = len / nChunks, rem = len % nChunks;
      int cur = lo;
      for (int c = 0; c < nChunks; ++c) {
        const int sz = base + (c < rem ? 1 : 0);
        std::vector<int> g(sz);
        for (int k = 0; k < sz; ++k) g[k] = cur + k;
        groups.push_back(std::move(g));
        cur += sz;
      }
    };

    for (int i = 0; i < n; ) {
      if (effKeep[i]) {
        groups.push_back({ i });
        ++i;
        continue;
      }
      const int se = segEnd[i];
      int cur = i;
      while (cur < se) {
        const int pCur = tok2p[cur];
        if (isAnchor[pCur]) {
          groups.push_back({ cur });
          ++cur;
          continue;
        }
        int r1 = cur + 1;
        while (r1 < se && !isAnchor[tok2p[r1]]) ++r1;
        // Collect DST tokens in sub-run [cur, r1).
        std::vector<int> dsts;
        for (int t = cur; t < r1; ++t) {
          if (!isSrc[tok2p[t]]) dsts.push_back(t);
        }
        if (dsts.empty()) {
          // Entire sub-run marked SRC: merge as contiguous span(s) <= maxG.
          emitContigSpan(cur, r1 - 1);
        } else {
          // Exact 1D nearest-DST Voronoi cells inside [cur, r1).
          const int nd = (int)dsts.size();
          int cellLo = cur;
          for (int di = 0; di < nd; ++di) {
            const int cellHi = (di + 1 < nd) ? ((dsts[di] + dsts[di + 1]) / 2) : (r1 - 1);
            emitContigSpan(cellLo, cellHi);
            cellLo = cellHi + 1;
          }
        }
        cur = r1;
      }
      i = se;
    }
    // Exact-budget calibration for contig mode (guarantees M == n - nTgt when feasible under maxG):
    const int wantM = n - nTgt;
    auto canMergeAdj = [&](size_t idx, bool allowAnchor) -> bool {
      if (idx + 1 >= groups.size()) return false;
      const auto& a = groups[idx];
      const auto& b = groups[idx + 1];
      if ((int)(a.size() + b.size()) > maxG) return false;
      const int ta = a.back(), tb = b.front();
      if (tb != ta + 1) return false;
      if (effKeep[ta] || effKeep[tb]) return false;
      if (segBeg[ta] != segBeg[tb]) return false;
      if (!allowAnchor && (isAnchor[tok2p[ta]] || isAnchor[tok2p[tb]])) return false;
      return true;
    };
    while ((int)groups.size() > wantM) {
      int bestIdx = -1;
      int bestScore = 1 << 30;
      for (int passAnc = 0; passAnc < 2 && bestIdx < 0; ++passAnc) {
        const bool allowAnc = (passAnc == 1);
        for (size_t gi = 0; gi + 1 < groups.size(); ++gi) {
          if (!canMergeAdj(gi, allowAnc)) continue;
          int sc = 0;
          for (int t : groups[gi]) sc += rankT[tok2p[t]] + rankS[tok2p[t]];
          for (int t : groups[gi + 1]) sc += rankT[tok2p[t]] + rankS[tok2p[t]];
          sc /= (int)(groups[gi].size() + groups[gi + 1].size());
          if (sc < bestScore) { bestScore = sc; bestIdx = (int)gi; }
        }
      }
      if (bestIdx < 0) break;
      auto& a = groups[bestIdx];
      const auto& b = groups[bestIdx + 1];
      for (int t : a) isAnchor[tok2p[t]] = 0;
      for (int t : b) isAnchor[tok2p[t]] = 0;
      a.insert(a.end(), b.begin(), b.end());
      groups.erase(groups.begin() + bestIdx + 1);
    }
    while ((int)groups.size() < wantM) {
      // Split the merged group (size >= 2) with the highest average importance in half.
      int bestIdx = -1;
      int bestScore = -1;
      for (size_t gi = 0; gi < groups.size(); ++gi) {
        if (groups[gi].size() < 2) continue;
        int sc = 0;
        for (int t : groups[gi]) sc += rankT[tok2p[t]] + rankS[tok2p[t]];
        sc /= (int)groups[gi].size();
        if (sc > bestScore) { bestScore = sc; bestIdx = (int)gi; }
      }
      if (bestIdx < 0) break;
      auto g = std::move(groups[bestIdx]);
      const size_t mid = g.size() / 2;
      std::vector<int> left(g.begin(), g.begin() + mid);
      std::vector<int> right(g.begin() + mid, g.end());
      groups[bestIdx] = std::move(left);
      groups.insert(groups.begin() + bestIdx + 1, std::move(right));
    }
  } else {
    // General CSR routing: anchors stay 1:1, each SRC token in segment [i, se) routes to its nearest
    // same-segment DST token with capacity < maxG (may cross an anchor if closer).
    for (int i = 0; i < n; ) {
      if (effKeep[i]) {
        groups.push_back({ i });
        ++i;
        continue;
      }
      const int se = segEnd[i];
      std::vector<int> dsts, srcs;
      for (int t = i; t < se; ++t) {
        const int p = tok2p[t];
        if (isAnchor[p]) groups.push_back({ t });
        else if (isSrc[p]) srcs.push_back(t);
        else dsts.push_back(t);
      }
      // Ensure enough destinations exist to respect maxG on this segment.
      const int needDst = (int)((srcs.size() + dsts.size() + maxG - 1) / maxG);
      if ((int)dsts.size() < needDst && !srcs.empty()) {
        // Promote highest-importance SRC tokens in this segment to DST.
        std::stable_sort(srcs.begin(), srcs.end(), [&](int a, int b) {
          const int pa = tok2p[a], pb = tok2p[b];
          return (rankT[pa] + rankS[pa]) > (rankT[pb] + rankS[pb]);
        });
        const int prom = std::min((int)srcs.size(), needDst - (int)dsts.size());
        for (int k = 0; k < prom; ++k) dsts.push_back(srcs[k]);
        srcs.erase(srcs.begin(), srcs.begin() + prom);
        std::sort(dsts.begin(), dsts.end());
      }
      std::vector<std::vector<int>> buckets(dsts.size());
      for (size_t di = 0; di < dsts.size(); ++di) buckets[di].push_back(dsts[di]);
      for (int sTok : srcs) {
        int bestDi = -1, bestDist = 1 << 30;
        for (size_t di = 0; di < dsts.size(); ++di) {
          if ((int)buckets[di].size() >= maxG) continue;
          const int dist = std::abs(sTok - dsts[di]);
          if (dist < bestDist || (dist == bestDist && bestDi >= 0 && buckets[di].size() < buckets[bestDi].size())) {
            bestDist = dist;
            bestDi = (int)di;
          }
        }
        if (bestDi >= 0) buckets[bestDi].push_back(sTok);
        else groups.push_back({ sTok });
      }
      for (auto& bk : buckets) {
        std::sort(bk.begin(), bk.end());
        groups.push_back(std::move(bk));
      }
      i = se;
    }
    // Keep groups sorted monotonically by first token index for 2D pair locality!
    std::stable_sort(groups.begin(), groups.end(), [](const std::vector<int>& a, const std::vector<int>& b) {
      return a[0] < b[0];
    });
  }

  // Finalize Plan arrays and diagnostics.
  pl.m = (int)groups.size();
  pl.grpOff.resize(pl.m + 1);
  pl.grpTok.clear();
  pl.grpTok.reserve(n);
  pl.m0.resize(pl.m);
  pl.m1.resize(pl.m);
  pl.tok2m.assign(n, -1);
  int maxActual = 1;
  for (int g = 0; g < pl.m; ++g) {
    pl.grpOff[g] = (int)pl.grpTok.size();
    const auto& bk = groups[g];
    maxActual = std::max(maxActual, (int)bk.size());
    pl.m0[g] = bk.front();
    pl.m1[g] = (bk.size() > 1) ? bk.back() : -1;
    for (int t : bk) {
      pl.grpTok.push_back(t);
      pl.tok2m[t] = g;
    }
  }
  pl.grpOff[pl.m] = (int)pl.grpTok.size();
  pl.maxGrpActual = maxActual;
  for (int p = 0; p < np; ++p) {
    if (isAnchor[p]) ++pl.nAnchors;
    if (isSrcCore[p]) ++pl.nSrcCore;
    if (isSrc[p]) ++pl.nSrcTotal;
  }
  pl.nDst = np - pl.nAnchors - pl.nSrcTotal;
  return pl;
}

}  // namespace datme
