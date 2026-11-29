import { describe, expect, it } from 'vitest';
import {
  evaluateModernBlock,
  getComparisonModels,
  PRESET_SPECS,
} from '../engine/modernLlm';

describe('Modern LLM synthesis engine', () => {
  it('identifies GPT-2 baseline vs Modern Dense vs Modern MoE presets accurately', () => {
    const gpt2 = evaluateModernBlock(PRESET_SPECS.gpt2);
    const dense = evaluateModernBlock(PRESET_SPECS['modern-dense']);
    const moe = evaluateModernBlock(PRESET_SPECS['modern-moe']);

    expect(gpt2.coreUpgradesEnabled).toBe(0);
    expect(gpt2.kvCacheReduction).toBe(1);
    expect(gpt2.ffnMatrices).toBe(2);
    expect(gpt2.normPassesPerNorm).toBe(2);

    expect(dense.coreUpgradesEnabled).toBe(4);
    expect(dense.kvCacheReduction).toBe(4);
    expect(dense.kvCacheGbAt32k).toBeCloseTo(gpt2.kvCacheGbAt32k / 4, 6);
    expect(dense.ffnMatrices).toBe(3);
    expect(dense.normPassesPerNorm).toBe(1);
    expect(dense.activeFfnFraction).toBe(1);

    expect(moe.coreUpgradesEnabled).toBe(4);
    expect(moe.activeFfnFraction).toBe(0.25);
    expect(moe.totalFfnCapacityMultiplier).toBe(8);
  });

  it('exposes verified real-world LLM configs including GPT-2 and 2025–2026 frontier models', () => {
    const models = getComparisonModels();
    expect(models.length).toBeGreaterThanOrEqual(6);
    expect(models.some((m) => m.id === 'gpt2-small')).toBe(true);
    expect(models.some((m) => m.year === 2026)).toBe(true);
  });
});
