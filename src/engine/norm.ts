/**
 * Pure TypeScript math engine for Chapter 4.1: LayerNorm vs. RMSNorm.
 */

export interface VectorStats {
  mean: number;
  variance: number;
  std: number;
  rms: number;
  min: number;
  max: number;
}

export function computeVectorStats(x: number[]): VectorStats {
  const n = x.length;
  if (n === 0) {
    return { mean: 0, variance: 0, std: 0, rms: 0, min: 0, max: 0 };
  }

  let sum = 0;
  let sumSq = 0;
  let min = Infinity;
  let max = -Infinity;

  for (let i = 0; i < n; i++) {
    const v = x[i];
    sum += v;
    sumSq += v * v;
    if (v < min) min = v;
    if (v > max) max = v;
  }

  const mean = sum / n;
  let varSum = 0;
  for (let i = 0; i < n; i++) {
    const d = x[i] - mean;
    varSum += d * d;
  }
  const variance = varSum / n;
  const std = Math.sqrt(variance);
  const rms = Math.sqrt(sumSq / n);

  return { mean, variance, std, rms, min, max };
}

/**
 * Standard Layer Normalization (without learned affine gamma/beta):
 *   LN(x)_i = (x_i - mean(x)) / sqrt(var(x) + eps)
 */
export function applyLayerNorm(x: number[], eps = 1e-5): number[] {
  const { mean, variance } = computeVectorStats(x);
  const invStd = 1 / Math.sqrt(variance + eps);
  return x.map((v) => (v - mean) * invStd);
}

/**
 * Root Mean Square Layer Normalization (without learned affine gamma):
 *   RMSNorm(x)_i = x_i / sqrt(mean(x^2) + eps)
 */
export function applyRmsNorm(x: number[], eps = 1e-5): number[] {
  const n = x.length || 1;
  let sumSq = 0;
  for (let i = 0; i < x.length; i++) sumSq += x[i] * x[i];
  const invRms = 1 / Math.sqrt(sumSq / n + eps);
  return x.map((v) => v * invRms);
}

/**
 * Applies interactive user perturbation: y_i = scale * x_i + shift.
 */
export function perturbVector(x: number[], shift: number, scale: number): number[] {
  return x.map((v) => v * scale + shift);
}

/**
 * Cosine similarity between two equal-length vectors.
 */
export function vectorCosine(a: number[], b: number[]): number {
  let dot = 0;
  let na = 0;
  let nb = 0;
  const n = Math.min(a.length, b.length);
  for (let i = 0; i < n; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  const denom = Math.sqrt(na) * Math.sqrt(nb);
  return denom > 1e-12 ? dot / denom : 0;
}

/**
 * Bins values into a fixed-range histogram for comparing activation distributions.
 */
export function buildHistogram(
  values: number[],
  bins = 16,
  rangeMin = -3,
  rangeMax = 3
): Array<{ center: number; count: number; ratio: number }> {
  const counts = new Array<number>(bins).fill(0);
  const span = Math.max(1e-6, rangeMax - rangeMin);
  for (const v of values) {
    const norm = (v - rangeMin) / span;
    const idx = Math.max(0, Math.min(bins - 1, Math.floor(norm * bins)));
    counts[idx]++;
  }
  const maxCount = Math.max(1, ...counts);
  return counts.map((count, i) => ({
    center: rangeMin + ((i + 0.5) / bins) * span,
    count,
    ratio: count / maxCount,
  }));
}
