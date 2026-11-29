/**
 * Pure TypeScript algorithm & cost engine for
 * Chapter 4.3: Dense FFN vs. Mixture of Experts (MoE).
 */

export interface TokenRoutingResult {
  tokenIndex: number;
  tokenLabel: string;
  logits: number[];
  probs: number[];
  selectedExperts: number[]; // Top-K expert indices sorted descending by prob
  renormalizedWeights: number[]; // Top-K weights summing to 1.0
}

export interface ExpertUtilization {
  expertIdx: number;
  tokenCount: number;
  loadRatio: number; // fraction of total expert slots assigned to this expert
}

export interface MoeParamBreakdown {
  denseFfnParamsPerLayer: number;
  totalFfnParamsPerLayer: number;
  activeFfnParamsPerLayer: number;
  activeFraction: number; // active / total
  capacityMultiplier: number; // total / dense
}

export const MOE_SAMPLE_TOKENS = [
  { label: 'The', domain: 'syntax' },
  { label: 'python', domain: 'code' },
  { label: 'function', domain: 'code' },
  { label: 'computes', domain: 'math' },
  { label: 'quantum', domain: 'science' },
  { label: 'gravity', domain: 'science' },
  { label: 'in', domain: 'syntax' },
  { label: 'Paris', domain: 'entity' },
] as const;

/**
 * Deterministic, domain-structured router logits (Algorithm Simulation)
 * so similar tokens (e.g., code vs. science vs. syntax) visibly specialize across experts.
 */
export function computeSampleRouterLogits(
  tokenIndex: number,
  numExperts: number
): number[] {
  const domainSeeds: Record<string, number> = {
    syntax: 0,
    code: 1,
    math: 2,
    science: 3,
    entity: 4,
  };
  const tok = MOE_SAMPLE_TOKENS[tokenIndex % MOE_SAMPLE_TOKENS.length];
  const baseSeed = domainSeeds[tok.domain] ?? 0;

  return Array.from({ length: numExperts }, (_, e) => {
    const primaryTarget = baseSeed % numExperts;
    const secondaryTarget = (baseSeed * 2 + 1) % numExperts;
    const distPrimary = Math.min(
      Math.abs(e - primaryTarget),
      numExperts - Math.abs(e - primaryTarget)
    );
    const distSecondary = Math.min(
      Math.abs(e - secondaryTarget),
      numExperts - Math.abs(e - secondaryTarget)
    );
    const wave = Math.sin((tokenIndex + 1) * 1.3 + (e + 1) * 0.9) * 0.45;
    return 2.4 * Math.exp(-distPrimary * 1.1) + 1.15 * Math.exp(-distSecondary * 1.4) + wave;
  });
}

export function softmax(logits: number[]): number[] {
  if (!logits.length) return [];
  const maxVal = Math.max(...logits);
  const exps = logits.map((v) => Math.exp(v - maxVal));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / Math.max(sum, 1e-12));
}

/**
 * Performs standard Top-K router gating:
 * 1. Softmax over all E experts
 * 2. Select Top-K experts by probability
 * 3. Renormalize the Top-K weights so they sum to 1.0
 */
export function routeTokenTopK(
  tokenIndex: number,
  tokenLabel: string,
  logits: number[],
  topK: number
): TokenRoutingResult {
  const probs = softmax(logits);
  const k = Math.max(1, Math.min(logits.length, topK));
  const ranked = probs
    .map((p, idx) => ({ idx, p }))
    .sort((a, b) => b.p - a.p)
    .slice(0, k);

  const selectedExperts = ranked.map((r) => r.idx);
  const topSum = ranked.reduce((acc, r) => acc + r.p, 0);
  const renormalizedWeights = ranked.map((r) => r.p / Math.max(topSum, 1e-12));

  return {
    tokenIndex,
    tokenLabel,
    logits,
    probs,
    selectedExperts,
    renormalizedWeights,
  };
}

/**
 * Computes expert utilization (load balance) across a batch of routed tokens.
 */
export function computeExpertUtilization(
  routings: TokenRoutingResult[],
  numExperts: number
): {
  experts: ExpertUtilization[];
  idealLoad: number;
  maxLoadImbalance: number; // maxTokenCount / idealTokenCount
} {
  const counts = new Array<number>(numExperts).fill(0);
  let totalAssignments = 0;

  for (const r of routings) {
    for (const e of r.selectedExperts) {
      if (e >= 0 && e < numExperts) {
        counts[e]++;
        totalAssignments++;
      }
    }
  }

  const idealPerExpert = totalAssignments / Math.max(1, numExperts);
  const maxCount = Math.max(0, ...counts);

  return {
    experts: counts.map((tokenCount, expertIdx) => ({
      expertIdx,
      tokenCount,
      loadRatio: totalAssignments > 0 ? tokenCount / totalAssignments : 0,
    })),
    idealLoad: 1 / Math.max(1, numExperts),
    maxLoadImbalance: idealPerExpert > 0 ? maxCount / idealPerExpert : 1,
  };
}

/**
 * Computes Total vs. Active FFN parameters per layer for MoE (with optional Shared Expert).
 * Uses SwiGLU FFN per expert: 3 * d_model * d_ff.
 */
export function computeMoeParams(params: {
  dModel: number;
  dFfExpert: number;
  numExperts: number;
  topK: number;
  hasSharedExpert: boolean;
}): MoeParamBreakdown {
  const { dModel, dFfExpert, numExperts, topK, hasSharedExpert } = params;
  const perExpert = 3 * dModel * dFfExpert;
  const routerParams = dModel * numExperts;
  const sharedCount = hasSharedExpert ? 1 : 0;
  const activeCount = Math.min(numExperts, Math.max(1, topK)) + sharedCount;
  const totalCount = numExperts + sharedCount;

  const totalFfnParamsPerLayer = totalCount * perExpert + routerParams;
  const activeFfnParamsPerLayer = activeCount * perExpert + routerParams;

  return {
    denseFfnParamsPerLayer: perExpert,
    totalFfnParamsPerLayer,
    activeFfnParamsPerLayer,
    activeFraction: activeFfnParamsPerLayer / Math.max(1, totalFfnParamsPerLayer),
    capacityMultiplier: totalFfnParamsPerLayer / Math.max(1, perExpert),
  };
}
