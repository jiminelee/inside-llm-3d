/**
 * Pure TypeScript math & cost engine for Chapter 4.2: GELU FFN vs. SwiGLU FFN.
 */

const SQRT_2_OVER_PI = Math.sqrt(2 / Math.PI);

/**
 * Standard GPT-2 tanh-approximation of GELU:
 *   0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
 */
export function gelu(x: number): number {
  const inner = SQRT_2_OVER_PI * (x + 0.044715 * x * x * x);
  return 0.5 * x * (1 + Math.tanh(inner));
}

export function sigmoid(x: number): number {
  return 1 / (1 + Math.exp(-x));
}

/**
 * SiLU / Swish (beta = 1):
 *   x * sigmoid(x)
 */
export function silu(x: number): number {
  return x * sigmoid(x);
}

export function relu(x: number): number {
  return x > 0 ? x : 0;
}

/**
 * SwiGLU element-wise gated output for a single channel:
 *   SwiGLU(gateVal, upVal) = SiLU(gateVal) * upVal
 */
export function swigluChannel(gateVal: number, upVal: number): number {
  return silu(gateVal) * upVal;
}

/**
 * Computes parameter-matched intermediate dimension for SwiGLU given d_model:
 * Standard FFN has 2 matrices (2 * d_model * d_ff_gelu).
 * SwiGLU has 3 matrices (3 * d_model * d_ff_swiglu).
 * Matching params gives d_ff_swiglu = (2/3) * d_ff_gelu = (8/3) * d_model (rounded to multiple).
 */
export function matchedSwiGluDim(dModel: number, multipleOf = 64): number {
  const raw = (8 / 3) * dModel;
  return Math.max(multipleOf, Math.round(raw / multipleOf) * multipleOf);
}

export interface FfnCostComparison {
  dModel: number;
  geluDim: number;
  swigluDim: number;
  geluParamsPerLayer: number;
  swigluParamsPerLayer: number;
  paramRatio: number;
  geluFlopsPerTokenPerLayer: number;
  swigluFlopsPerTokenPerLayer: number;
}

/**
 * Parameter count (weights only, no bias) and MAC/FLOPs (2 * params per token)
 * for Standard 2-matrix GELU FFN vs. 3-matrix SwiGLU FFN.
 */
export function computeFfnCosts(
  dModel: number,
  geluDim: number,
  swigluDim: number
): FfnCostComparison {
  // GELU FFN: W_up (d -> d_ff) + W_down (d_ff -> d) = 2 * d * d_ff
  const geluParamsPerLayer = 2 * dModel * geluDim;
  // SwiGLU FFN: W_gate (d -> d_ff) + W_up (d -> d_ff) + W_down (d_ff -> d) = 3 * d * d_ff
  const swigluParamsPerLayer = 3 * dModel * swigluDim;

  return {
    dModel,
    geluDim,
    swigluDim,
    geluParamsPerLayer,
    swigluParamsPerLayer,
    paramRatio: swigluParamsPerLayer / Math.max(1, geluParamsPerLayer),
    geluFlopsPerTokenPerLayer: 2 * geluParamsPerLayer,
    swigluFlopsPerTokenPerLayer: 2 * swigluParamsPerLayer,
  };
}
