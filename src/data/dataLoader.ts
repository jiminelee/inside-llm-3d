import { ManifestData, PromptBundle, TopCandidate } from '../types/transformer';

const promptCache = new Map<string, PromptBundle>();

const BASE_URL = import.meta.env.BASE_URL;

export async function fetchManifest(): Promise<ManifestData> {
  const res = await fetch(`${BASE_URL}data/manifest.json`);
  if (!res.ok) {
    throw new Error(`Failed to load dataset manifest (HTTP ${res.status})`);
  }
  return res.json();
}

export async function fetchPromptBundle(promptId: string, fileUrl?: string): Promise<PromptBundle> {
  const cached = promptCache.get(promptId);
  if (cached) return cached;

  const relativePath = fileUrl ? fileUrl.replace(/^\//, '') : `data/prompts/${promptId}.json`;
  const res = await fetch(`${BASE_URL}${relativePath}`);
  if (!res.ok) {
    throw new Error(`Failed to load prompt activations for "${promptId}" (HTTP ${res.status})`);
  }
  const data: PromptBundle = await res.json();
  promptCache.set(promptId, data);
  return data;
}

export interface ComputedCandidate extends TopCandidate {
  scaledLogit: number;
  tempProb: number; // Softmax prob after Temperature only (normalized among top-30 + tail approximation)
  finalProb: number; // Final normalized prob after Top-K & Top-P filtering
  cumulativeProb: number;
  keptByTopK: boolean;
  keptByTopP: boolean;
  isKept: boolean;
}

/**
 * Real-time client-side Softmax + Temperature + Top-K + Top-P (Nucleus) calculator
 * operating on actual GPT-2 top-30 logits.
 */
export function computeInteractiveSampling(
  candidates: TopCandidate[],
  temperature: number,
  topK: number,
  topP: number,
  topMassAtT1 = 0.95
): ComputedCandidate[] {
  if (!candidates.length) return [];

  const safeTemp = Math.max(0.05, temperature);
  const maxLogit = candidates[0].rawLogit;

  // 1. Scale by temperature
  const expVals = candidates.map((c) => Math.exp((c.rawLogit - maxLogit) / safeTemp));
  const sumTopExp = expVals.reduce((acc, v) => acc + v, 0);

  // Estimate tail mass scaling gently with temperature so T=1 matches actual GPT-2 mass
  const tailRatioAtT1 = Math.max(0, (1 - topMassAtT1) / Math.max(topMassAtT1, 1e-4));
  const tailScale = Math.pow(tailRatioAtT1, 1 / Math.sqrt(safeTemp));
  const totalDenom = sumTopExp * (1 + (isFinite(tailScale) ? Math.min(tailScale, 3.0) : 0));

  const tempProbs = expVals.map((v) => v / Math.max(totalDenom, 1e-12));

  // 2. Apply Top-K & Top-P (candidates are already sorted descending by logit)
  let runningCum = 0;
  const flags = candidates.map((_, idx) => {
    const keptByTopK = idx < topK;
    // Nucleus (Top-P): keep tokens until cumulative probability reaches topP (always keep rank 0)
    const keptByTopP = idx === 0 || runningCum < topP;
    const pAmongTop = expVals[idx] / Math.max(sumTopExp, 1e-12);
    runningCum += pAmongTop;
    return { keptByTopK, keptByTopP, cumulativeProb: Math.min(1, runningCum) };
  });

  const keptExpSum = candidates.reduce((acc, _, idx) => {
    const isKept = flags[idx].keptByTopK && flags[idx].keptByTopP;
    return isKept ? acc + expVals[idx] : acc;
  }, 0);

  return candidates.map((c, idx) => {
    const { keptByTopK, keptByTopP, cumulativeProb } = flags[idx];
    const isKept = keptByTopK && keptByTopP;
    const finalProb = isKept ? expVals[idx] / Math.max(keptExpSum, 1e-12) : 0;

    return {
      ...c,
      scaledLogit: (c.rawLogit - maxLogit + 10) / safeTemp,
      tempProb: tempProbs[idx],
      finalProb,
      cumulativeProb,
      keptByTopK,
      keptByTopP,
      isKept,
    };
  });
}

export function drawSampleCandidate(items: ComputedCandidate[], rand = Math.random()): ComputedCandidate | null {
  const kept = items.filter((i) => i.isKept && i.finalProb > 0);
  if (!kept.length) return items[0] ?? null;

  let acc = 0;
  for (const item of kept) {
    acc += item.finalProb;
    if (rand <= acc) return item;
  }
  return kept[kept.length - 1];
}
