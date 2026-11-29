/**
 * Pure TypeScript mathematical & algorithmic engine for
 * Chapter 2.2: Full Attention vs. Sliding Window Attention (SWA).
 */

export type AttentionPattern = 'full' | 'sliding-window' | 'hybrid';

export interface MaskStats {
  seqLen: number;
  windowSize: number;
  fullCausalPairs: number;
  swaPairs: number;
  pairReductionRatio: number; // e.g., 0.25 means SWA computes 25% of full causal pairs
  computeSavingsPct: number;  // e.g., 75 means 75% fewer attention pairs
  kvCacheTokensFull: number;
  kvCacheTokensSwa: number;
}

/**
 * Returns whether Query token `qIdx` can attend to Key token `kIdx`
 * under a causal mask with optional Sliding Window size `W`.
 *
 * Convention (standard Mistral / Gemma 2):
 * A window size of W means each token attends to itself plus the previous (W - 1) tokens:
 *   0 <= qIdx - kIdx < W
 */
export function isAllowedInWindow(qIdx: number, kIdx: number, windowSize: number): boolean {
  if (kIdx > qIdx) return false; // causal mask
  return qIdx - kIdx < windowSize;
}

/**
 * Generates an N x N boolean causal mask matrix for Full Attention or Sliding Window Attention.
 */
export function buildAttentionMask(
  seqLen: number,
  windowSize: number,
  mode: 'full' | 'sliding-window'
): boolean[][] {
  const effectiveW = mode === 'full' ? seqLen : Math.max(1, windowSize);
  const mask: boolean[][] = [];
  for (let q = 0; q < seqLen; q++) {
    const row: boolean[] = new Array(seqLen);
    for (let k = 0; k < seqLen; k++) {
      row[k] = isAllowedInWindow(q, k, effectiveW);
    }
    mask.push(row);
  }
  return mask;
}

/**
 * Exact count of valid (query, key) attention pairs in causal Full Attention vs. SWA.
 * - Full causal: N * (N + 1) / 2
 * - Sliding Window W (clamped to N):
 *     for rows 0..W-1: 1 + 2 + ... + W = W*(W+1)/2
 *     for rows W..N-1: (N - W) * W
 */
export function computeSwaStats(seqLen: number, windowSize: number): MaskStats {
  const N = Math.max(1, Math.floor(seqLen));
  const W = Math.max(1, Math.min(N, Math.floor(windowSize)));

  const fullCausalPairs = (N * (N + 1)) / 2;
  const swaPairs = (W * (W + 1)) / 2 + (N - W) * W;
  const pairReductionRatio = swaPairs / fullCausalPairs;
  const computeSavingsPct = (1 - pairReductionRatio) * 100;

  return {
    seqLen: N,
    windowSize: W,
    fullCausalPairs,
    swaPairs,
    pairReductionRatio,
    computeSavingsPct,
    kvCacheTokensFull: N,
    kvCacheTokensSwa: Math.min(N, W),
  };
}

/**
 * Computes the effective backward receptive field (in tokens) of a token at Layer `layerCount`
 * (1-indexed) when every layer uses Sliding Window size W.
 *
 * At Layer 1: sees self + (W - 1) past tokens = W tokens.
 * Each additional layer adds (W - 1) earlier tokens:
 *   receptiveField(L, W) = 1 + L * (W - 1)
 */
export function computeReceptiveField(layerCount: number, windowSize: number): number {
  const L = Math.max(1, Math.floor(layerCount));
  const W = Math.max(1, Math.floor(windowSize));
  return 1 + L * (W - 1);
}

/**
 * Computes which token indices [0..seqLen-1] can influence `targetTokenIdx`
 * after `layerCount` layers of Sliding Window Attention with window size `W`.
 * Returns for each layer l (1..layerCount) the minimum reachable source token index.
 */
export function traceReceptiveFieldByLayer(
  targetTokenIdx: number,
  layerCount: number,
  windowSize: number
): Array<{ layer: number; minReachableIdx: number; maxReachableIdx: number; span: number }> {
  const rows = [];
  for (let l = 1; l <= layerCount; l++) {
    const reach = computeReceptiveField(l, windowSize);
    const minIdx = Math.max(0, targetTokenIdx - (reach - 1));
    rows.push({
      layer: l,
      minReachableIdx: minIdx,
      maxReachableIdx: targetTokenIdx,
      span: targetTokenIdx - minIdx + 1,
    });
  }
  return rows;
}

/**
 * Applies a Sliding Window mask to a real pre-mask QK score matrix (N x N) and recomputes
 * row-wise causal Softmax weights so users can compare real GPT-2 Full Attention vs. SWA.
 */
export function recomputeWindowedAttentionWeights(
  qkScaled: number[][],
  windowSize: number
): number[][] {
  const N = qkScaled.length;
  const W = Math.max(1, Math.floor(windowSize));
  const weights: number[][] = [];

  for (let q = 0; q < N; q++) {
    const row = new Array<number>(N).fill(0);
    let maxScore = -Infinity;

    for (let k = 0; k <= q; k++) {
      if (q - k < W) {
        if (qkScaled[q][k] > maxScore) maxScore = qkScaled[q][k];
      }
    }

    let sumExp = 0;
    for (let k = 0; k <= q; k++) {
      if (q - k < W) {
        const e = Math.exp(qkScaled[q][k] - maxScore);
        row[k] = e;
        sumExp += e;
      }
    }

    if (sumExp > 0) {
      for (let k = 0; k <= q; k++) {
        row[k] /= sumExp;
      }
    }
    weights.push(row);
  }
  return weights;
}

/**
 * Estimates total KV cache memory (in MB) across all layers to demonstrate how
 * SWA (windowing along sequence) and GQA (sharing KV heads) compose independently.
 *
 * Supports hybrid local/global architectures (e.g., Gemma 2's 1:1 alternating local/global).
 */
export function computeHybridKvCacheMB(params: {
  nLayers: number;
  nKvHeads: number;
  dHead: number;
  seqLen: number;
  windowSize: number;
  globalLayerRatio: number; // 0 = pure SWA, 0.5 = 1:1 hybrid (Gemma 2), 1 = full global
  bytesPerElem?: number;    // 2 for FP16/BF16
  batchSize?: number;
}): {
  fullKvMB: number;
  effectiveKvMB: number;
  savingsPct: number;
  localLayers: number;
  globalLayers: number;
} {
  const {
    nLayers,
    nKvHeads,
    dHead,
    seqLen,
    windowSize,
    globalLayerRatio,
    bytesPerElem = 2,
    batchSize = 1,
  } = params;

  const clampedRatio = Math.max(0, Math.min(1, globalLayerRatio));
  const globalLayers = Math.round(nLayers * clampedRatio);
  const localLayers = nLayers - globalLayers;

  // 2 tensors (K and V) per layer
  const bytesPerTokenPerLayer = 2 * nKvHeads * dHead * bytesPerElem * batchSize;
  const fullBytes = nLayers * seqLen * bytesPerTokenPerLayer;
  const effectiveTokensLocal = Math.min(seqLen, Math.max(1, windowSize));
  const effectiveBytes =
    (globalLayers * seqLen + localLayers * effectiveTokensLocal) * bytesPerTokenPerLayer;

  const toMB = (b: number) => b / (1024 * 1024);
  const fullKvMB = toMB(fullBytes);
  const effectiveKvMB = toMB(effectiveBytes);
  const savingsPct = fullBytes > 0 ? (1 - effectiveBytes / fullBytes) * 100 : 0;

  return {
    fullKvMB,
    effectiveKvMB,
    savingsPct,
    localLayers,
    globalLayers,
  };
}
