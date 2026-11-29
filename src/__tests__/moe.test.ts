import { describe, expect, it } from 'vitest';
import {
  computeExpertUtilization,
  computeMoeParams,
  computeSampleRouterLogits,
  MOE_SAMPLE_TOKENS,
  routeTokenTopK,
} from '../engine/moe';

describe('Mixture of Experts (MoE) routing & parameter engine', () => {
  it('selects Top-K experts and renormalizes their gating weights to 1.0', () => {
    const logits = [0.2, 2.5, -0.5, 1.8, 0.1, 0.4, 0.9, -0.2];
    const routed = routeTokenTopK(0, 'python', logits, 2);

    expect(routed.selectedExperts).toEqual([1, 3]);
    const weightSum = routed.renormalizedWeights.reduce((a, b) => a + b, 0);
    expect(weightSum).toBeCloseTo(1.0, 10);
    expect(routed.renormalizedWeights[0]).toBeGreaterThan(routed.renormalizedWeights[1]);
  });

  it('clearly separates Total vs. Active parameters and accounts for Shared Expert', () => {
    const noShared = computeMoeParams({
      dModel: 4096,
      dFfExpert: 14336,
      numExperts: 8,
      topK: 2,
      hasSharedExpert: false,
    });
    // 2 of 8 experts active -> ~25% active
    expect(noShared.activeFraction).toBeCloseTo(0.25, 2);
    expect(noShared.totalFfnParamsPerLayer).toBeGreaterThan(noShared.activeFfnParamsPerLayer * 3.9);

    const withShared = computeMoeParams({
      dModel: 4096,
      dFfExpert: 14336,
      numExperts: 8,
      topK: 2,
      hasSharedExpert: true,
    });
    // (2 + 1 shared) / (8 + 1 shared) = 3/9 = 33.3%
    expect(withShared.activeFraction).toBeCloseTo(1 / 3, 2);
  });

  it('tracks expert utilization load ratios summing to 1.0', () => {
    const routings = MOE_SAMPLE_TOKENS.map((t, idx) =>
      routeTokenTopK(idx, t.label, computeSampleRouterLogits(idx, 8), 2)
    );
    const util = computeExpertUtilization(routings, 8);
    const sumRatio = util.experts.reduce((acc, e) => acc + e.loadRatio, 0);
    expect(sumRatio).toBeCloseTo(1.0, 6);
  });
});
