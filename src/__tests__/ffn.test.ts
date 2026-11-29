import { describe, expect, it } from 'vitest';
import {
  computeFfnCosts,
  gelu,
  matchedSwiGluDim,
  silu,
  swigluChannel,
} from '../engine/ffn';

describe('GELU vs. SwiGLU FFN math engine', () => {
  it('evaluates GELU and SiLU accurately at key points', () => {
    expect(gelu(0)).toBeCloseTo(0, 6);
    expect(silu(0)).toBeCloseTo(0, 6);
    expect(gelu(3)).toBeCloseTo(2.996, 2);
    expect(silu(3)).toBeCloseTo(3 / (1 + Math.exp(-3)), 6);
    // Both have a small smooth negative dip around x = -1
    expect(gelu(-1)).toBeLessThan(0);
    expect(silu(-1)).toBeLessThan(0);
  });

  it('computes SwiGLU gated product accurately', () => {
    // When gateVal = 0, SiLU(0) = 0 -> blocks upVal
    expect(swigluChannel(0, 5.0)).toBeCloseTo(0, 6);
    // When gateVal = 2, SiLU(2) > 1.7 -> amplifies upVal
    expect(swigluChannel(2, 1.5)).toBeCloseTo(silu(2) * 1.5, 6);
  });

  it('distinguishes equal-dim (1.5x params) vs. equal-budget (8/3 d -> 1.0x params)', () => {
    // GPT-2 Small: d_model = 768, GELU d_ff = 3072
    const equalDim = computeFfnCosts(768, 3072, 3072);
    expect(equalDim.paramRatio).toBeCloseTo(1.5, 6);

    const matchedDim = matchedSwiGluDim(768, 64); // 2048
    expect(matchedDim).toBe(2048);
    const equalBudget = computeFfnCosts(768, 3072, matchedDim);
    expect(equalBudget.paramRatio).toBeCloseTo(1.0, 6);
  });
});
