import { describe, expect, it } from 'vitest';
import {
  simulateKvCacheGeneration,
  verifyKvCacheAttentionParity,
} from '../engine/kvCache';

describe('KV Cache math & parity engine', () => {
  it('reduces per-step token projections from O(N^2) cumulative to O(N)', () => {
    // Prompt 100 tokens, generate 100 tokens
    const sim = simulateKvCacheGeneration({
      promptLen: 100,
      genTokens: 100,
      nLayers: 12,
      nKvHeads: 12,
      dHead: 64,
    });

    // Without cache: 100 + 101 + ... + 199 = 14,950 token projections
    expect(sim.totalTokensNoCache).toBe(14_950);
    // With cache: 100 (prefill) + 99 * 1 (decode) = 199 token projections
    expect(sim.totalTokensWithCache).toBe(199);
    expect(sim.computeSpeedupRatio).toBeCloseTo(14_950 / 199, 4);
  });

  it('produces mathematically identical attention outputs with and without KV cache', () => {
    const Q = [
      [0.4, -0.2, 0.9, 0.1],
      [-0.3, 0.8, 0.2, -0.5],
      [0.7, 0.1, -0.6, 0.8],
    ];
    const K = [
      [0.2, 0.6, -0.1, 0.4],
      [0.5, -0.3, 0.7, 0.2],
      [-0.4, 0.9, 0.3, -0.2],
    ];
    const V = [
      [1.0, 0.2, -0.5, 0.3],
      [-0.2, 0.8, 0.6, -0.1],
      [0.4, -0.7, 0.9, 0.5],
    ];

    const parity = verifyKvCacheAttentionParity(Q, K, V);
    expect(parity.maxAbsDiff).toBeLessThan(1e-12);
  });
});
