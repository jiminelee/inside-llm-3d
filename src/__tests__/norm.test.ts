import { describe, expect, it } from 'vitest';
import {
  applyLayerNorm,
  applyRmsNorm,
  computeVectorStats,
  perturbVector,
  vectorCosine,
} from '../engine/norm';

describe('LayerNorm vs. RMSNorm math engine', () => {
  it('LayerNorm produces zero mean and unit variance regardless of shift or scale', () => {
    const base = [-1.2, 0.4, 2.1, -0.7, 1.5, 0.1, -2.0, 0.9];
    const shifted = perturbVector(base, 5.0, 2.5);
    const lnBase = applyLayerNorm(base);
    const lnShifted = applyLayerNorm(shifted);

    const stats = computeVectorStats(lnShifted);
    expect(stats.mean).toBeCloseTo(0, 6);
    expect(stats.variance).toBeCloseTo(1, 4);

    // LayerNorm is invariant to both positive scaling and additive shifts
    lnBase.forEach((v, i) => expect(v).toBeCloseTo(lnShifted[i], 4));
  });

  it('RMSNorm produces unit RMS and is scale-invariant but NOT shift-invariant', () => {
    const base = [-1.2, 0.4, 2.1, -0.7, 1.5, 0.1, -2.0, 0.9];
    const scaled = perturbVector(base, 0, 3.0);
    const shifted = perturbVector(base, 3.0, 1.0);

    const rmsBase = applyRmsNorm(base);
    const rmsScaled = applyRmsNorm(scaled);
    const rmsShifted = applyRmsNorm(shifted);

    expect(computeVectorStats(rmsBase).rms).toBeCloseTo(1, 4);
    expect(computeVectorStats(rmsShifted).rms).toBeCloseTo(1, 4);

    // Scale-invariant
    rmsBase.forEach((v, i) => expect(v).toBeCloseTo(rmsScaled[i], 4));

    // Shifted input retains a positive mean under RMSNorm (no mean centering)
    expect(computeVectorStats(rmsShifted).mean).toBeGreaterThan(0.5);
  });

  it('LayerNorm and RMSNorm are identical when input already has zero mean', () => {
    const zeroMean = [-2, -1, 0, 1, 2];
    const ln = applyLayerNorm(zeroMean);
    const rms = applyRmsNorm(zeroMean);
    expect(vectorCosine(ln, rms)).toBeCloseTo(1.0, 6);
    ln.forEach((v, i) => expect(v).toBeCloseTo(rms[i], 5));
  });
});
