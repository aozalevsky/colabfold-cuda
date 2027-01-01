#pragma once
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace cwmvu {

enum TokenKind : uint8_t {
  TOK_PROTEIN = 0,
  TOK_NUCLEIC = 1,
  TOK_LIGAND  = 2,
};

struct Config {
  int mode = 0;              // AF3_CWMVU: 0=off, 1=in-proc CW-MVU + adaptive sched, 2=GPU per-bead RePaint release
  int iters = 700;           // AF3_CWMVU_ITERS (total L-BFGS iterations across 7 annealing stages)
  int restarts = 2;          // AF3_CWMVU_RESTARTS (1..5 concurrent restarts)
  int nFine = 24;            // AF3_CWMVU_NFINE (fine steps below splitAt)
  int nFineLarge = 28;       // AF3_CWMVU_NFINE_LARGE (fine steps for N>=largeCut or nucleic complexes)
  int largeCut = 1100;       // AF3_CWMVU_LARGE_CUT (token threshold for nFineLarge)
  float splitAt = 1.0f;      // AF3_CWMVU_SPLIT_AT (0=uniform geometric, >0=two-segment geometric split at splitAt A)
  float coarseRate = 2.2f;   // AF3_CWMVU_COARSE_RATE (steps per unit ln(sigma0/splitAt) above splitAt)
  int minSteps = 12;         // AF3_CWMVU_MIN_STEPS
  int maxSteps = 80;         // AF3_CWMVU_MAX_STEPS
  float tightSigma = 16.0f;  // AF3_CWMVU_TIGHT_SIGMA (base release sigma for tight chains, A)
  float looseSigma = 512.0f; // AF3_CWMVU_LOOSE_SIGMA (release sigma for high-inter-residual chains, A)
  float ligSigma = 64.0f;    // AF3_CWMVU_LIG_SIGMA (release sigma for short peptides & ligands, A)
  float naSigma = 64.0f;     // AF3_CWMVU_NA_SIGMA (release sigma for DNA/RNA, A)
  float blendAlpha = 0.7f;   // AF3_CWMVU_BLEND (0..1 anchoring strength for Mode 2)
  int ligAnchor = 1;         // AF3_CWMVU_LIG_ANCHOR (1=place ligands at pocket centroid; 0=origin)
  // SDE variance-matched churn schedule
  int noStep0Churn = 1;      // AF3_CWMVU_NO_STEP0_CHURN (1=bypass step-0 churn on non-fallback CW-MVU prior)
  float gamma0 = 0.6f;       // AF3_CWMVU_GAMMA0 (<0 = stock sampler gamma0; >=0 = high-sigma gamma0)
  float gammaLo = 0.25f;     // AF3_CWMVU_GAMMA_LO (<0 = inherit gamma0; >=0 = reduced churn below gammaCut)
  float gammaCut = 16.0f;    // AF3_CWMVU_GAMMA_CUT (A threshold switching gamma0 -> gammaLo)
  int gammaAdapt = 1;        // AF3_CWMVU_GAMMA_ADAPT (1=uncertainty-coupled: tight targets use gammaLo throughout)
  // Zero-GT unresolved-elbow guard: if interRms >= fbInter on multi-chain proteins, return inactive plan
  // so cf-af3 runs genuine stock 200-step diffusion (zero fallback schedule approximation!).
  float fbInter = 0.30f;     // AF3_CWMVU_FALLBACK_INTER (<=0 disables; >=threshold falls back to stock)
  // Overrides & logging
  float forceSigma0 = 0.0f;  // AF3_CWMVU_FORCE_SIGMA0 (>0 overrides global sigma0 in A)
  int forceSteps = 0;        // AF3_CWMVU_FORCE_STEPS (>0 overrides total steps, bounded by [minSteps, maxSteps])
  int verbose = 0;           // AF3_CWMVU_VERBOSE
};

struct Plan {
  bool active = false;
  int mode = 0;              // 1 or 2
  int nTokens = 0;
  int nAtoms = 0;
  int dense = 0;
  int nCands = 0;            // 5 candidates mapped to batch samples
  int steps = 0;             // adaptive diffusion step count
  double sigmaMax = 0.0;     // adaptive sigmaMax (sigma0 = 16 * sigmaMax)
  double splitAt = 0.0;      // two-segment geometric splitAt (A), 0=off
  int splitAbove = 0;        // steps above splitAt (strictly 1 <= splitAbove < steps when splitAt > 0)
  float blendAlpha = 0.7f;
  // SDE churn schedule parameters (evaluated per-step in sampler.cuh, CUDA-graph compatible)
  bool noStep0Churn = false;
  float effGammaHi = -1.0f;  // <0 means stock sampler gamma0
  float effGammaLo = -1.0f;  // <0 means inherit effGammaHi
  float gammaCut = 16.0f;

  // [nCands][nAtoms * 3] initial coordinates (token coord broadcast to live atoms of token)
  std::vector<float> initAtomXyz;
  // [nAtoms] per-atom release threshold sigma_i in Angstroms (used when mode == 2)
  std::vector<float> atomSigma;

  // Diagnostics & timings (ms)
  double dgramReduceMs = 0.0;
  double prepMs = 0.0;
  double solveGpuMs = 0.0;
  double totalMs = 0.0;
  float intraRms = 0.f;
  float interRms = 0.f;
  float minChiral = 1.f;
  int nProtChains = 0;
  int nNucleicChains = 0;
  int nLigTokens = 0;
  int effIters = 0;
};

// Fast OFF-path env reader: single getenv("AF3_CWMVU") check when disabled.
Config configFromEnv();

// Conservative VRAM estimate (bytes) including caller disto.logits + disto.half + transient CW-MVU workspace.
// Returns 0 if (N, bins, restarts) is ineligible.
size_t estimateRequiredBytes(int N, int bins, int restarts);

// Optional caller-provided GPU scratch allocator callback (e.g. cf-af3's scratch<uint8_t>).
// When non-null, CW-MVU carves its transient buffers from the caller's pool (zero raw cudaMallocs
// outside the app's allocator). When null, CW-MVU uses an RAII slab freed before returning.
using ScratchAllocFn = void* (*)(const char* name, size_t bytes, void* ctx);

// Build CW-MVU initialization & per-bead release plan directly from GPU distogram logits [N, N, bins].
// Runs on `stream` with zero file I/O and releases all temporary GPU workspace before returning.
// Returns false cleanly on ineligibility, insufficient VRAM/cooperative capacity, or numerical failure
// (never calls exit()).
bool buildPlanFromDistogram(
    const float* dLogits, int N, int bins, int dense,
    const int* hAsymId, const int* hAtomNameChars, const float* hPredMask,
    const int* hIsLigand, const int* hIsDna, const int* hIsRna,
    uint64_t baseSeed, const Config& cfg, Plan& out, cudaStream_t stream,
    ScratchAllocFn scratchAlloc = nullptr, void* scratchCtx = nullptr);

} // namespace cwmvu
