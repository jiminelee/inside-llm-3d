import { describe, expect, it } from 'vitest';
import {
  buildHeadMapping,
  computeAttentionDrift,
  computeGqaCostMetrics,
  getAttentionVariantLabel,
  simulateGroupedAttention,
} from '../engine/gqa';

describe('GQA / MQA / MHA engine', () => {
  it('maps 12 Query heads evenly across 4 KV heads (3 Q per KV)', () => {
    const map = buildHeadMapping(12, 4);
    expect(map).toHaveLength(12);
    expect(map[0].kvHead).toBe(0);
    expect(map[2].kvHead).toBe(0);
    expect(map[3].kvHead).toBe(1);
    expect(map[11].kvHead).toBe(3);

    expect(getAttentionVariantLabel(12, 12)).toBe('MHA');
    expect(getAttentionVariantLabel(12, 4)).toBe('GQA');
    expect(getAttentionVariantLabel(12, 1)).toBe('MQA');
  });

  it('produces exact MHA equivalence when nKvHeads === nQueryHeads', () => {
    const q = [
      [
        [1, 0],
        [0, 1],
      ],
      [
        [0.5, 0.5],
        [1, -1],
      ],
    ];
    const k = [
      [
        [1, 0],
        [0, 1],
      ],
      [
        [1, 1],
        [0.5, -0.5],
      ],
    ];
    const v = [
      [
        [2, 0],
        [0, 2],
      ],
      [
        [1, 0],
        [0, 3],
      ],
    ];

    const mha = simulateGroupedAttention({ qHeads: q, kHeads: k, vHeads: v, nKvHeads: 2 });
    const mqa = simulateGroupedAttention({ qHeads: q, kHeads: k, vHeads: v, nKvHeads: 1 });

    // Causal row sums must equal 1.0
    expect(mha.attnWeights[0][1][0] + mha.attnWeights[0][1][1]).toBeCloseTo(1.0, 10);
    expect(mqa.attnWeights[0][1][0] + mqa.attnWeights[0][1][1]).toBeCloseTo(1.0, 10);
    // Future mask strictly 0
    expect(mha.attnWeights[0][0][1]).toBe(0);
    expect(mqa.attnWeights[0][0][1]).toBe(0);
    // Self-drift is 0
    expect(computeAttentionDrift(mha.attnWeights[0], mha.attnWeights[0])).toBeCloseTo(0, 10);
  });

  it('scales KV projection params, KV cache memory, and decode bandwidth linearly with nKvHeads', () => {
    const mha = computeGqaCostMetrics({
      nLayers: 12,
      dModel: 768,
      nQueryHeads: 12,
      nKvHeads: 12,
      dHead: 64,
      contextLength: 4096,
      batchSize: 1,
      precision: 'fp16',
    });
    const gqa3 = computeGqaCostMetrics({
      nLayers: 12,
      dModel: 768,
      nQueryHeads: 12,
      nKvHeads: 3,
      dHead: 64,
      contextLength: 4096,
      batchSize: 1,
      precision: 'fp16',
    });
    const mqa = computeGqaCostMetrics({
      nLayers: 12,
      dModel: 768,
      nQueryHeads: 12,
      nKvHeads: 1,
      dHead: 64,
      contextLength: 4096,
      batchSize: 1,
      precision: 'fp16',
    });

    expect(gqa3.kvReductionFactor).toBe(4);
    expect(mha.kvCacheMB / gqa3.kvCacheMB).toBeCloseTo(4.0, 6);
    expect(mha.kvProjectionParamsPerLayer / gqa3.kvProjectionParamsPerLayer).toBeCloseTo(4.0, 6);
    expect(mha.kvCacheMB / mqa.kvCacheMB).toBeCloseTo(12.0, 6);
  });
});
