import { describe, expect, it } from 'vitest';
import {
  applyRoPE,
  computeInverseFrequencies,
  computeRelativeDotSweep,
  dotProduct,
  l2Norm,
  rotate2D,
} from '../engine/rope';
import type { ModernRopeBundle } from '../data/ropeDataLoader';
import rawQwenRopeBundle from '../../public/data/modern/qwen25-rope.json';

describe('RoPE mathematical engine', () => {
  it('preserves vector L2 norm under orthogonal rotation (both pairing conventions)', () => {
    const vec = Array.from({ length: 64 }, (_, i) => Math.sin(i * 0.7) * 0.5);
    const origNorm = l2Norm(vec);

    for (const pairing of ['half-split', 'interleaved'] as const) {
      const rot = applyRoPE(vec, 17, 10_000, pairing);
      expect(l2Norm(rot)).toBeCloseTo(origNorm, 8);
    }
  });

  it('satisfies exact relative position invariance: (R_m q)·(R_n k) depends ONLY on (m - n)', () => {
    const q = Array.from({ length: 64 }, (_, i) => Math.cos(i * 0.31) * 0.6);
    const k = Array.from({ length: 64 }, (_, i) => Math.sin(i * 0.47) * 0.6);

    for (const pairing of ['half-split', 'interleaved'] as const) {
      // Shift both m and n by +25; relative distance (m - n = 7) stays identical
      const dotA = dotProduct(applyRoPE(q, 10, 10_000, pairing), applyRoPE(k, 3, 10_000, pairing));
      const dotB = dotProduct(applyRoPE(q, 35, 10_000, pairing), applyRoPE(k, 28, 10_000, pairing));
      expect(dotA).toBeCloseTo(dotB, 10);
    }
  });

  it('is identity at position 0', () => {
    const vec = [1.2, -0.5, 0.8, 2.1, -1.7, 0.3, 0.9, -0.4];
    const rot0 = applyRoPE(vec, 0, 1_000_000, 'half-split');
    rot0.forEach((v, i) => expect(v).toBeCloseTo(vec[i], 10));
  });

  it('produces monotonically decreasing frequencies across dimension pairs', () => {
    const freqs = computeInverseFrequencies(64, 10_000);
    expect(freqs).toHaveLength(32);
    expect(freqs[0]).toBeCloseTo(1.0, 10);
    for (let i = 1; i < freqs.length; i++) {
      expect(freqs[i]).toBeLessThan(freqs[i - 1]);
    }
  });

  it('rotates 2D unit vector by 90 degrees accurately', () => {
    const [rx, ry] = rotate2D(1, 0, Math.PI / 2);
    expect(rx).toBeCloseTo(0, 10);
    expect(ry).toBeCloseTo(1, 10);
  });

  it('computes relative dot sweep matching direct dot products', () => {
    const q = [1, 0, 0.5, -0.5, 0.2, 0.8, -0.3, 0.4];
    const k = [0.6, 0.4, -0.2, 0.7, 0.1, -0.5, 0.9, 0.2];
    const sweep = computeRelativeDotSweep(q, k, 5, 8, 10_000, 'half-split');
    expect(sweep).toHaveLength(9);
    expect(sweep[5].relativeOffset).toBe(0);
    expect(sweep[5].dot).toBeCloseTo(dotProduct(q, k), 10);
  });

  it('matches real PyTorch Qwen2.5-0.5B post-RoPE Q and K activations within rounding error', () => {
    const bundle = rawQwenRopeBundle as ModernRopeBundle;
    const head0 = bundle.layers[0].heads[0];

    for (let pos = 0; pos < bundle.seqLen; pos++) {
      const computedQ = applyRoPE(
        head0.qBeforeRope[pos],
        pos,
        bundle.model.ropeTheta,
        bundle.model.ropePairing
      );
      const computedK = applyRoPE(
        head0.kBeforeRope[pos],
        pos,
        bundle.model.ropeTheta,
        bundle.model.ropePairing
      );

      for (let d = 0; d < bundle.model.dHead; d++) {
        expect(computedQ[d]).toBeCloseTo(head0.qAfterRope[pos][d], 2);
        expect(computedK[d]).toBeCloseTo(head0.kAfterRope[pos][d], 2);
      }
    }
  });
});
