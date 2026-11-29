import { describe, expect, it } from 'vitest';
import {
  computeExpectedSpeculativeSpeedup,
  simulateSpeculativeRound,
} from '../engine/speculative';

describe('Speculative Decoding engine', () => {
  it('discards all draft tokens strictly after the first rejection and always emits >= 1 token', () => {
    const round = simulateSpeculativeRound({
      gamma: 5,
      acceptanceRate: 0.5,
      mode: 'greedy',
      seed: 42,
    });

    expect(round.totalTokensEmitted).toBe(round.acceptedCount + 1);
    expect(round.totalTokensEmitted).toBeGreaterThanOrEqual(1);
    expect(round.totalTokensEmitted).toBeLessThanOrEqual(6);

    if (round.firstRejectIdx !== null) {
      for (let i = 0; i < round.firstRejectIdx; i++) {
        expect(round.draftTokens[i].status).toBe('accepted');
      }
      expect(round.draftTokens[round.firstRejectIdx].status).toBe('rejected');
      for (let i = round.firstRejectIdx + 1; i < round.draftTokens.length; i++) {
        expect(round.draftTokens[i].status).toBe('discarded');
      }
    }
  });

  it('distinguishes Target Forward Pass Reduction from Wall-Clock Speedup (draft cost c)', () => {
    const res = computeExpectedSpeculativeSpeedup({
      gamma: 4,
      alpha: 0.8,
      draftCostRatio: 0.1,
    });

    // E[tokens] = (1 - 0.8^5) / (1 - 0.8) = 3.3616
    expect(res.expectedTokensPerRound).toBeCloseTo(3.3616, 4);
    expect(res.targetPassReduction).toBeCloseTo(3.3616, 4);
    // Wall-clock speedup = 3.3616 / (4 * 0.1 + 1) = 3.3616 / 1.4 = 2.4011
    expect(res.wallClockSpeedup).toBeCloseTo(3.3616 / 1.4, 4);
    expect(res.wallClockSpeedup).toBeLessThan(res.targetPassReduction);
  });
});
