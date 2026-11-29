export type RopePairing = 'half-split' | 'interleaved';

/**
 * Computes RoPE inverse frequencies:
 *   theta_i = base^(-2i / dHead),  for i = 0 .. (dHead / 2 - 1)
 */
export function computeInverseFrequencies(dHead: number, baseTheta = 10_000): number[] {
  const half = Math.floor(dHead / 2);
  const freqs: number[] = new Array(half);
  for (let i = 0; i < half; i++) {
    freqs[i] = Math.pow(baseTheta, (-2 * i) / dHead);
  }
  return freqs;
}

/**
 * Rotation angle (radians) for a specific token position and 2D dimension pair.
 */
export function computeRotationAngle(
  position: number,
  pairIndex: number,
  dHead: number,
  baseTheta = 10_000
): number {
  const invFreq = Math.pow(baseTheta, (-2 * pairIndex) / dHead);
  return position * invFreq;
}

/**
 * Exact 2D counterclockwise rotation by angleRad:
 *   x' = x cos(phi) - y sin(phi)
 *   y' = x sin(phi) + y cos(phi)
 */
export function rotate2D(x: number, y: number, angleRad: number): [number, number] {
  const c = Math.cos(angleRad);
  const s = Math.sin(angleRad);
  return [x * c - y * s, x * s + y * c];
}

/**
 * Extracts the i-th 2D pair (x, y) from a head vector under either:
 * - 'half-split': (v[i], v[i + d/2]) — HuggingFace Llama / Qwen2 / Mistral convention
 * - 'interleaved': (v[2i], v[2i + 1]) — Original RoFormer paper convention
 */
export function extractPair(
  vector: number[],
  pairIndex: number,
  pairing: RopePairing = 'half-split'
): [number, number] {
  const half = Math.floor(vector.length / 2);
  const safePair = Math.max(0, Math.min(half - 1, pairIndex));
  if (pairing === 'half-split') {
    return [vector[safePair] ?? 0, vector[safePair + half] ?? 0];
  }
  return [vector[safePair * 2] ?? 0, vector[safePair * 2 + 1] ?? 0];
}

/**
 * Applies Rotary Position Embedding (RoPE) to a single head vector of length dHead.
 * Preserves vector L2 norm (orthogonal rotation).
 */
export function applyRoPE(
  vector: number[],
  position: number,
  baseTheta = 10_000,
  pairing: RopePairing = 'half-split'
): number[] {
  const dHead = vector.length;
  const half = Math.floor(dHead / 2);
  const out = new Array<number>(dHead);
  const freqs = computeInverseFrequencies(dHead, baseTheta);

  for (let i = 0; i < half; i++) {
    const angle = position * freqs[i];
    if (pairing === 'half-split') {
      const [rx, ry] = rotate2D(vector[i], vector[i + half], angle);
      out[i] = rx;
      out[i + half] = ry;
    } else {
      const [rx, ry] = rotate2D(vector[2 * i], vector[2 * i + 1], angle);
      out[2 * i] = rx;
      out[2 * i + 1] = ry;
    }
  }
  return out;
}

export function dotProduct(a: number[], b: number[]): number {
  const n = Math.min(a.length, b.length);
  let sum = 0;
  for (let i = 0; i < n; i++) {
    sum += a[i] * b[i];
  }
  return sum;
}

export function l2Norm(v: number[]): number {
  let sum = 0;
  for (let i = 0; i < v.length; i++) {
    sum += v[i] * v[i];
  }
  return Math.sqrt(sum);
}

export function cosineSimilarity(a: number[], b: number[]): number {
  const denom = l2Norm(a) * l2Norm(b);
  if (denom < 1e-12) return 0;
  return dotProduct(a, b) / denom;
}

export interface RelativeDotPoint {
  keyPos: number;
  relativeOffset: number; // queryPos - keyPos
  dot: number;
  scaledDot: number;
}

/**
 * Sweeps Key position n = 0 .. maxKeyPos for a fixed Query position m,
 * computing (R_m q) · (R_n k) and scaled attention logit (R_m q) · (R_n k) / sqrt(d_head).
 */
export function computeRelativeDotSweep(
  qBase: number[],
  kBase: number[],
  queryPos: number,
  maxKeyPos: number,
  baseTheta = 10_000,
  pairing: RopePairing = 'half-split'
): RelativeDotPoint[] {
  const dHead = qBase.length || 1;
  const invSqrtD = 1 / Math.sqrt(dHead);
  const qRot = applyRoPE(qBase, queryPos, baseTheta, pairing);
  const points: RelativeDotPoint[] = [];

  for (let n = 0; n <= maxKeyPos; n++) {
    const kRot = applyRoPE(kBase, n, baseTheta, pairing);
    const dot = dotProduct(qRot, kRot);
    points.push({
      keyPos: n,
      relativeOffset: queryPos - n,
      dot,
      scaledDot: dot * invSqrtD,
    });
  }
  return points;
}

/**
 * Computes the wavelength (in tokens for one full 2*pi rotation) for each dimension pair.
 */
export function computePairWavelengths(dHead: number, baseTheta = 10_000): number[] {
  return computeInverseFrequencies(dHead, baseTheta).map((f) => (2 * Math.PI) / f);
}
