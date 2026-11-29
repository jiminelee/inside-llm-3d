/**
 * Pure TypeScript algorithm & latency engine for
 * Chapter 5.2: Standard vs. Speculative Decoding.
 */

export type VerificationMode = 'greedy' | 'rejection-sampling';

export type DraftTokenStatus = 'accepted' | 'rejected' | 'discarded';

export interface VerifiedDraftToken {
  index: number;
  draftToken: string;
  targetTopToken: string;
  draftProbQ: number;   // q(x)
  targetProbP: number;  // p(x)
  acceptProb: number;   // min(1, p/q) for rejection sampling; 1 or 0 for greedy
  status: DraftTokenStatus;
}

export interface SpeculativeRoundResult {
  draftTokens: VerifiedDraftToken[];
  acceptedCount: number;
  firstRejectIdx: number | null;
  emittedTargetToken: string; // either correction at firstRejectIdx or +1 bonus token
  totalTokensEmitted: number; // acceptedCount + 1 (always in [1 .. gamma + 1])
}

const CANDIDATE_POOL = [
  { draft: ' the', alt: ' a' },
  { draft: ' quick', alt: ' fast' },
  { draft: ' brown', alt: ' red' },
  { draft: ' fox', alt: ' dog' },
  { draft: ' jumps', alt: ' leaps' },
  { draft: ' over', alt: ' across' },
  { draft: ' the', alt: ' that' },
];

/**
 * Deterministic pseudo-random generator (Mulberry32) so interactive rounds are reproducible per seed.
 */
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Simulates one Speculative Decoding round of `gamma` draft tokens verified in parallel
 * by the Target model under either Greedy or Probabilistic Rejection Sampling.
 */
export function simulateSpeculativeRound(params: {
  gamma: number;
  acceptanceRate: number; // target expected agreement alpha in (0.1 .. 0.99)
  mode: VerificationMode;
  seed: number;
}): SpeculativeRoundResult {
  const { gamma, acceptanceRate, mode, seed } = params;
  const g = Math.max(1, Math.min(6, Math.floor(gamma)));
  const alpha = Math.max(0.05, Math.min(0.99, acceptanceRate));
  const rand = mulberry32(seed);

  const draftTokens: VerifiedDraftToken[] = [];
  let firstRejectIdx: number | null = null;

  for (let i = 0; i < g; i++) {
    const pair = CANDIDATE_POOL[i % CANDIDATE_POOL.length];
    const draftProbQ = 0.55 + rand() * 0.35; // 0.55 .. 0.90

    if (firstRejectIdx !== null) {
      // Everything strictly after the first rejection MUST be discarded!
      draftTokens.push({
        index: i,
        draftToken: pair.draft,
        targetTopToken: pair.draft,
        draftProbQ,
        targetProbP: draftProbQ * alpha,
        acceptProb: 0,
        status: 'discarded',
      });
      continue;
    }

    if (mode === 'greedy') {
      const agrees = rand() < alpha;
      const targetTopToken = agrees ? pair.draft : pair.alt;
      const targetProbP = agrees ? Math.min(0.98, draftProbQ + 0.05) : Math.max(0.05, draftProbQ * 0.35);
      if (agrees) {
        draftTokens.push({
          index: i,
          draftToken: pair.draft,
          targetTopToken,
          draftProbQ,
          targetProbP,
          acceptProb: 1,
          status: 'accepted',
        });
      } else {
        firstRejectIdx = i;
        draftTokens.push({
          index: i,
          draftToken: pair.draft,
          targetTopToken,
          draftProbQ,
          targetProbP,
          acceptProb: 0,
          status: 'rejected',
        });
      }
    } else {
      // Probabilistic Rejection Sampling: accept with prob min(1, p(x) / q(x))
      // Draw targetProbP around draftProbQ * alpha so expected acceptance tracks alpha
      const ratioDraw = rand() < alpha ? 0.95 + rand() * 0.35 : 0.15 + rand() * 0.65;
      const targetProbP = Math.max(0.02, Math.min(0.98, draftProbQ * ratioDraw));
      const acceptProb = Math.min(1, targetProbP / Math.max(1e-6, draftProbQ));
      const accepted = rand() <= acceptProb;

      if (accepted) {
        draftTokens.push({
          index: i,
          draftToken: pair.draft,
          targetTopToken: pair.draft,
          draftProbQ,
          targetProbP,
          acceptProb,
          status: 'accepted',
        });
      } else {
        firstRejectIdx = i;
        draftTokens.push({
          index: i,
          draftToken: pair.draft,
          targetTopToken: pair.alt,
          draftProbQ,
          targetProbP,
          acceptProb,
          status: 'rejected',
        });
      }
    }
  }

  const acceptedCount = firstRejectIdx === null ? g : firstRejectIdx;
  const emittedTargetToken =
    firstRejectIdx === null
      ? CANDIDATE_POOL[g % CANDIDATE_POOL.length].draft // Bonus token when all gamma accepted
      : draftTokens[firstRejectIdx].targetTopToken;     // Corrected token from residual distribution

  return {
    draftTokens,
    acceptedCount,
    firstRejectIdx,
    emittedTargetToken,
    totalTokensEmitted: acceptedCount + 1,
  };
}

/**
 * Exact expected tokens emitted per target forward pass and realistic wall-clock speedup
 * from Leviathan et al. (2023):
 *   E[tokens] = (1 - alpha^(gamma + 1)) / (1 - alpha)
 *   Target pass reduction factor = E[tokens]
 *   Wall-clock speedup = E[tokens] / (gamma * c + 1), where c = t_draft / t_target
 *
 * Clearly distinguishes Target Forward Pass Reduction from Actual Wall-Clock Speedup!
 */
export function computeExpectedSpeculativeSpeedup(params: {
  gamma: number;
  alpha: number;         // per-token acceptance probability
  draftCostRatio: number; // c = t_draft / t_target (e.g., 0.08 means draft is 12.5x faster)
}): {
  expectedTokensPerRound: number;
  targetPassReduction: number;
  wallClockSpeedup: number;
} {
  const { gamma, alpha, draftCostRatio } = params;
  const g = Math.max(1, Math.floor(gamma));
  const a = Math.max(0, Math.min(0.9999, alpha));
  const c = Math.max(0.01, draftCostRatio);

  const expectedTokensPerRound =
    Math.abs(1 - a) < 1e-6 ? g + 1 : (1 - Math.pow(a, g + 1)) / (1 - a);

  const targetPassReduction = expectedTokensPerRound;
  const wallClockSpeedup = expectedTokensPerRound / (g * c + 1);

  return {
    expectedTokensPerRound,
    targetPassReduction,
    wallClockSpeedup,
  };
}
