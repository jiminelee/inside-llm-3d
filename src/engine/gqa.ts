/**
 * Pure TypeScript math & architecture-simulation engine for
 * Chapter 3.1: MHA vs. MQA vs. GQA.
 */

export type PrecisionType = 'fp16' | 'bf16' | 'fp8';

export const PRECISION_BYTES: Record<PrecisionType, number> = {
  fp16: 2,
  bf16: 2,
  fp8: 1,
};

export interface GqaHeadMapping {
  qHead: number;
  kvHead: number;
  groupSize: number;
}

/**
 * Returns the Query-head -> KV-head assignment for `nQueryHeads` and `nKvHeads`.
 * Note: GQA/MQA never reduces the number of Query heads; it only groups K/V heads.
 */
export function buildHeadMapping(nQueryHeads: number, nKvHeads: number): GqaHeadMapping[] {
  const safeKv = Math.max(1, Math.min(nQueryHeads, nKvHeads));
  const groupSize = nQueryHeads / safeKv;
  return Array.from({ length: nQueryHeads }, (_, qHead) => ({
    qHead,
    kvHead: Math.min(safeKv - 1, Math.floor(qHead / groupSize)),
    groupSize,
  }));
}

export function getAttentionVariantLabel(nQueryHeads: number, nKvHeads: number): 'MHA' | 'GQA' | 'MQA' {
  if (nKvHeads >= nQueryHeads) return 'MHA';
  if (nKvHeads <= 1) return 'MQA';
  return 'GQA';
}

/**
 * Architecture Simulation (mean-pooling KV heads per group, matching Ainslie et al. 2023 uptraining init):
 * Given real GPT-2 per-head Q, K, V slices [nHeads][seqLen][sliceDim],
 * averages K and V within each KV group and recomputes causal scaled dot-product attention
 * and Softmax weights for every Query head.
 */
export function simulateGroupedAttention(params: {
  qHeads: number[][][]; // [H_q][N][d]
  kHeads: number[][][]; // [H_q][N][d]
  vHeads: number[][][]; // [H_q][N][d]
  nKvHeads: number;
}): {
  groupedK: number[][][];     // [H_kv][N][d]
  groupedV: number[][][];     // [H_kv][N][d]
  attnWeights: number[][][];  // [H_q][N][N]
  attnOutputs: number[][][];  // [H_q][N][d]
} {
  const { qHeads, kHeads, vHeads, nKvHeads } = params;
  const nQ = qHeads.length;
  const seqLen = qHeads[0]?.length ?? 0;
  const d = qHeads[0]?.[0]?.length ?? 1;
  const safeKv = Math.max(1, Math.min(nQ, nKvHeads));
  const mapping = buildHeadMapping(nQ, safeKv);

  // 1. Mean-pool K and V across each group of heads
  const groupedK: number[][][] = [];
  const groupedV: number[][][] = [];

  for (let kv = 0; kv < safeKv; kv++) {
    const members = mapping.filter((m) => m.kvHead === kv).map((m) => m.qHead);
    const invM = 1 / Math.max(1, members.length);

    const kMean: number[][] = Array.from({ length: seqLen }, (_, t) =>
      Array.from({ length: d }, (_, j) => {
        let sum = 0;
        for (const h of members) sum += kHeads[h][t][j];
        return sum * invM;
      })
    );
    const vMean: number[][] = Array.from({ length: seqLen }, (_, t) =>
      Array.from({ length: d }, (_, j) => {
        let sum = 0;
        for (const h of members) sum += vHeads[h][t][j];
        return sum * invM;
      })
    );
    groupedK.push(kMean);
    groupedV.push(vMean);
  }

  // 2. Recompute causal scaled dot-product attention & output per Query head
  const invSqrtD = 1 / Math.sqrt(d);
  const attnWeights: number[][][] = [];
  const attnOutputs: number[][][] = [];

  for (let qh = 0; qh < nQ; qh++) {
    const kvIdx = mapping[qh].kvHead;
    const Q = qHeads[qh];
    const K = groupedK[kvIdx];
    const V = groupedV[kvIdx];

    const weights: number[][] = [];
    const outputs: number[][] = [];

    for (let qPos = 0; qPos < seqLen; qPos++) {
      const scores = new Array<number>(qPos + 1);
      let maxScore = -Infinity;
      for (let kPos = 0; kPos <= qPos; kPos++) {
        let dot = 0;
        for (let j = 0; j < d; j++) dot += Q[qPos][j] * K[kPos][j];
        const scaled = dot * invSqrtD;
        scores[kPos] = scaled;
        if (scaled > maxScore) maxScore = scaled;
      }

      const row = new Array<number>(seqLen).fill(0);
      let sumExp = 0;
      for (let kPos = 0; kPos <= qPos; kPos++) {
        const e = Math.exp(scores[kPos] - maxScore);
        row[kPos] = e;
        sumExp += e;
      }
      for (let kPos = 0; kPos <= qPos; kPos++) {
        row[kPos] /= Math.max(sumExp, 1e-12);
      }
      weights.push(row);

      const outVec = new Array<number>(d).fill(0);
      for (let kPos = 0; kPos <= qPos; kPos++) {
        const w = row[kPos];
        for (let j = 0; j < d; j++) {
          outVec[j] += w * V[kPos][j];
        }
      }
      outputs.push(outVec);
    }

    attnWeights.push(weights);
    attnOutputs.push(outputs);
  }

  return { groupedK, groupedV, attnWeights, attnOutputs };
}

/**
 * Mean absolute difference between two [seqLen][seqLen] causal attention matrices (0..1).
 */
export function computeAttentionDrift(matA: number[][], matB: number[][]): number {
  const n = Math.min(matA.length, matB.length);
  let sum = 0;
  let count = 0;
  for (let q = 0; q < n; q++) {
    for (let k = 0; k <= q; k++) {
      sum += Math.abs((matA[q]?.[k] ?? 0) - (matB[q]?.[k] ?? 0));
      count++;
    }
  }
  return count > 0 ? sum / count : 0;
}

export interface GqaCostMetrics {
  kvProjectionParamsPerLayer: number;
  mhaKvProjectionParamsPerLayer: number;
  kvCacheBytes: number;
  mhaKvCacheBytes: number;
  kvCacheMB: number;
  mhaKvCacheMB: number;
  decodeKvReadMBPerToken: number;
  kvReductionFactor: number;
}

/**
 * Theoretical KV projection parameter count, KV cache size, and decode-step KV read volume.
 */
export function computeGqaCostMetrics(params: {
  nLayers: number;
  dModel: number;
  nQueryHeads: number;
  nKvHeads: number;
  dHead: number;
  contextLength: number;
  batchSize: number;
  precision: PrecisionType;
}): GqaCostMetrics {
  const {
    nLayers,
    dModel,
    nQueryHeads,
    nKvHeads,
    dHead,
    contextLength,
    batchSize,
    precision,
  } = params;

  const bytesPerElem = PRECISION_BYTES[precision];
  const safeKv = Math.max(1, Math.min(nQueryHeads, nKvHeads));

  // W_K and W_V projections per layer: 2 * d_model * (H_kv * d_head)
  const kvProjectionParamsPerLayer = 2 * dModel * (safeKv * dHead);
  const mhaKvProjectionParamsPerLayer = 2 * dModel * (nQueryHeads * dHead);

  // Total KV cache across all layers for batchSize sequences of length contextLength
  const kvCacheBytes = 2 * nLayers * safeKv * dHead * contextLength * batchSize * bytesPerElem;
  const mhaKvCacheBytes =
    2 * nLayers * nQueryHeads * dHead * contextLength * batchSize * bytesPerElem;

  const toMB = (b: number) => b / (1024 * 1024);

  return {
    kvProjectionParamsPerLayer,
    mhaKvProjectionParamsPerLayer,
    kvCacheBytes,
    mhaKvCacheBytes,
    kvCacheMB: toMB(kvCacheBytes),
    mhaKvCacheMB: toMB(mhaKvCacheBytes),
    // During autoregressive decode of 1 new token, the GPU must read the entire KV cache once per layer
    decodeKvReadMBPerToken: toMB(kvCacheBytes),
    kvReductionFactor: nQueryHeads / safeKv,
  };
}
