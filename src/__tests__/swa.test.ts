import { describe, expect, it } from 'vitest';
import {
  buildAttentionMask,
  computeHybridKvCacheMB,
  computeReceptiveField,
  computeSwaStats,
  recomputeWindowedAttentionWeights,
  traceReceptiveFieldByLayer,
} from '../engine/swa';

describe('Sliding Window Attention (SWA) engine', () => {
  it('computes exact Full vs. SWA valid attention pairs', () => {
    // N = 8, W = 3:
    // Full causal = 8 * 9 / 2 = 36
    // SWA rows: 1 + 2 + 3 + 3 + 3 + 3 + 3 + 3 = 21
    const stats = computeSwaStats(8, 3);
    expect(stats.fullCausalPairs).toBe(36);
    expect(stats.swaPairs).toBe(21);
    expect(stats.computeSavingsPct).toBeCloseTo((1 - 21 / 36) * 100, 6);
  });

  it('equals full causal attention when windowSize >= seqLen', () => {
    const stats = computeSwaStats(16, 32);
    expect(stats.swaPairs).toBe(stats.fullCausalPairs);
    expect(stats.computeSavingsPct).toBeCloseTo(0, 6);
  });

  it('builds accurate causal banded mask', () => {
    const mask = buildAttentionMask(5, 2, 'sliding-window');
    // Row 3 (token 3) can attend only to tokens 2 and 3
    expect(mask[3]).toEqual([false, false, true, true, false]);
    // Row 0 attends only to token 0
    expect(mask[0]).toEqual([true, false, false, false, false]);
  });

  it('grows multi-layer receptive field linearly as 1 + L*(W - 1)', () => {
    expect(computeReceptiveField(1, 4)).toBe(4);
    expect(computeReceptiveField(2, 4)).toBe(7);
    expect(computeReceptiveField(4, 4)).toBe(13);

    const trace = traceReceptiveFieldByLayer(10, 3, 4);
    expect(trace[0].minReachableIdx).toBe(7); // 10 - 3
    expect(trace[1].minReachableIdx).toBe(4); // 10 - 6
    expect(trace[2].minReachableIdx).toBe(1); // 10 - 9
  });

  it('recomputes valid normalized Softmax weights within the sliding window', () => {
    const mockQk = [
      [1.0, 0.5, 0.2, 0.1],
      [0.3, 1.2, 0.4, 0.2],
      [2.0, 0.5, 1.5, 0.1],
      [3.0, 0.2, 0.8, 1.1],
    ];
    const w = recomputeWindowedAttentionWeights(mockQk, 2);
    // Row 3 with W=2: tokens 0 and 1 must be strictly masked out (0.0)
    expect(w[3][0]).toBe(0);
    expect(w[3][1]).toBe(0);
    expect(w[3][2] + w[3][3]).toBeCloseTo(1.0, 10);
  });

  it('composes SWA and GQA independently in KV cache calculation', () => {
    // 32 layers, d_head=128, seqLen=32768, W=4096
    // Pure SWA with 32 KV heads (MHA) vs 8 KV heads (GQA 4x)
    const mhaSwa = computeHybridKvCacheMB({
      nLayers: 32,
      nKvHeads: 32,
      dHead: 128,
      seqLen: 32768,
      windowSize: 4096,
      globalLayerRatio: 0,
    });
    const gqaSwa = computeHybridKvCacheMB({
      nLayers: 32,
      nKvHeads: 8,
      dHead: 128,
      seqLen: 32768,
      windowSize: 4096,
      globalLayerRatio: 0,
    });

    // GQA reduces KV cache by exact 4x on top of SWA's 8x reduction
    expect(mhaSwa.effectiveKvMB / gqaSwa.effectiveKvMB).toBeCloseTo(4.0, 6);
    expect(mhaSwa.savingsPct).toBeCloseTo(87.5, 6);
  });
});
