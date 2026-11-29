/**
 * Pure TypeScript math & step-cost engine for
 * Chapter 5.1: With vs. Without KV Cache.
 */

export interface KvStepBreakdown {
  step: number;               // 1-indexed generation step
  totalSeqLen: number;        // promptLen + step - 1
  tokensComputedNoCache: number;
  tokensComputedWithCache: number; // promptLen on step 1 (prefill), 1 on step >= 2
  tokensReusedFromCache: number;
  cumTokensNoCache: number;
  cumTokensWithCache: number;
  kvCacheMB: number;
}

/**
 * Simulates autoregressive generation of `genTokens` tokens starting from `promptLen`.
 * Tracks exact token projections computed per step, cumulative compute, and KV cache growth.
 */
export function simulateKvCacheGeneration(params: {
  promptLen: number;
  genTokens: number;
  nLayers: number;
  nKvHeads: number;
  dHead: number;
  bytesPerElem?: number;
}): {
  steps: KvStepBreakdown[];
  totalTokensNoCache: number;
  totalTokensWithCache: number;
  computeSpeedupRatio: number;
  finalKvCacheMB: number;
} {
  const {
    promptLen,
    genTokens,
    nLayers,
    nKvHeads,
    dHead,
    bytesPerElem = 2,
  } = params;

  const P = Math.max(1, Math.floor(promptLen));
  const G = Math.max(1, Math.floor(genTokens));
  const bytesPerTokenAllLayers = 2 * nLayers * nKvHeads * dHead * bytesPerElem;

  const steps: KvStepBreakdown[] = [];
  let cumNoCache = 0;
  let cumWithCache = 0;

  for (let s = 1; s <= G; s++) {
    const totalSeqLen = P + s - 1;
    const computedNoCache = totalSeqLen;
    const computedWithCache = s === 1 ? P : 1;
    const reused = totalSeqLen - computedWithCache;

    cumNoCache += computedNoCache;
    cumWithCache += computedWithCache;

    const kvCacheMB = (totalSeqLen * bytesPerTokenAllLayers) / (1024 * 1024);

    steps.push({
      step: s,
      totalSeqLen,
      tokensComputedNoCache: computedNoCache,
      tokensComputedWithCache: computedWithCache,
      tokensReusedFromCache: reused,
      cumTokensNoCache: cumNoCache,
      cumTokensWithCache: cumWithCache,
      kvCacheMB,
    });
  }

  return {
    steps,
    totalTokensNoCache: cumNoCache,
    totalTokensWithCache: cumWithCache,
    computeSpeedupRatio: cumNoCache / Math.max(1, cumWithCache),
    finalKvCacheMB: steps[steps.length - 1]?.kvCacheMB ?? 0,
  };
}

/**
 * Verifies exact mathematical equivalence of causal self-attention output for the last token
 * when computing full Q·K^T vs. reusing cached K/V for all prior tokens [0..N-2] + computing only Q/K/V for token N-1.
 */
export function verifyKvCacheAttentionParity(
  Q: number[][], // [N][d]
  K: number[][], // [N][d]
  V: number[][]  // [N][d]
): { maxAbsDiff: number; cachedOutput: number[]; fullOutput: number[] } {
  const n = Q.length;
  const d = Q[0]?.length ?? 1;
  const invSqrtD = 1 / Math.sqrt(d);

  const computeLastTokenAttn = (qLast: number[], kAll: number[][], vAll: number[][]) => {
    const scores = kAll.map((kVec) => {
      let dot = 0;
      for (let j = 0; j < d; j++) dot += qLast[j] * kVec[j];
      return dot * invSqrtD;
    });
    const maxS = Math.max(...scores);
    const exps = scores.map((s) => Math.exp(s - maxS));
    const sum = exps.reduce((a, b) => a + b, 0);
    const weights = exps.map((e) => e / sum);

    const out = new Array<number>(d).fill(0);
    for (let t = 0; t < n; t++) {
      for (let j = 0; j < d; j++) out[j] += weights[t] * vAll[t][j];
    }
    return out;
  };

  // Without cache: full sequence recomputed
  const fullOutput = computeLastTokenAttn(Q[n - 1], K, V);
  // With cache: K_cache = K[0..n-2] concatenated with K_new = K[n-1]
  const kCached = [...K.slice(0, n - 1), K[n - 1]];
  const vCached = [...V.slice(0, n - 1), V[n - 1]];
  const cachedOutput = computeLastTokenAttn(Q[n - 1], kCached, vCached);

  let maxAbsDiff = 0;
  for (let j = 0; j < d; j++) {
    maxAbsDiff = Math.max(maxAbsDiff, Math.abs(fullOutput[j] - cachedOutput[j]));
  }

  return { maxAbsDiff, cachedOutput, fullOutput };
}
