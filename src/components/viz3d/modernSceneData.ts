export interface ModernTokenItem {
  index: number;
  displayToken: string;
  visibleToken: string;
  tokenId: number;
  hasLeadingSpace: boolean;
  isGenerated?: boolean;
  gqaGroup: number; // 0, 1, or 2 (3 Query tokens share 1 KV group)
  topExperts: [number, number]; // Top-2 of 8 experts
  expertWeights: [number, number];
  embSlice: number[];
  rms1Slice: number[];
  qSlice: number[];
  ffnInSlice: number[];
  ffnOutSlice: number[];
}

export interface ModernWordGroup {
  wordIndex: number;
  rawWordText: string;
  tokenIndices: number[];
  centerX: number;
  widthX: number;
  isMultiSubword: boolean;
}

export interface ModernCandidateItem {
  tokenId: number;
  visibleToken: string;
  rawLogit: number;
  prob: number;
  specStatus: 'accepted-1' | 'accepted-2' | 'bonus' | 'other';
}

export const MODERN_STAGE_Z = {
  tokenizer: -14.5,
  wordEmbedding: -9.2,
  rmsNormGate: -4.1,
  selfAttention: 1.8,
  moeFfn: 8.2,
  logitsSampling: 16.2,
} as const;

export type ModernStageId =
  | 'overview'
  | 'tokenizer'
  | 'word-embedding'
  | 'rms-norm'
  | 'self-attention'
  | 'moe-ffn'
  | 'logits-sampling'
  | 'speculative-loop';

export interface ModernStageMeta {
  id: ModernStageId;
  stepNum: string;
  shortLabel: string;
  fullLabel: string;
  zPos: number;
  accentHex: string;
  cameraPos: [number, number, number];
  cameraTarget: [number, number, number];
}

export const MODERN_STAGE_LIST: ModernStageMeta[] = [
  {
    id: 'overview',
    stepNum: 'ALL',
    shortLabel: 'Overview',
    fullLabel: 'Full Modern Sparse MoE Pipeline',
    zPos: 2.2,
    accentHex: '#818cf8',
    cameraPos: [39.5, 27.5, 34.5],
    cameraTarget: [0, 1.7, 2.4],
  },
  {
    id: 'tokenizer',
    stepNum: '01',
    shortLabel: 'Tokenizer',
    fullLabel: 'STEP 01 · Byte-Level BPE Tokenizer (151K–256K Vocab)',
    zPos: MODERN_STAGE_Z.tokenizer,
    accentHex: '#38bdf8',
    cameraPos: [0, 5.2, MODERN_STAGE_Z.tokenizer + 11.4],
    cameraTarget: [0, 2.0, MODERN_STAGE_Z.tokenizer],
  },
  {
    id: 'word-embedding',
    stepNum: '02',
    shortLabel: 'Token Emb',
    fullLabel: 'STEP 02 · Token Embedding Lookup (No Additive W_pos!)',
    zPos: MODERN_STAGE_Z.wordEmbedding,
    accentHex: '#34d399',
    cameraPos: [0, 5.65, MODERN_STAGE_Z.wordEmbedding + 11.4],
    cameraTarget: [0, 2.85, MODERN_STAGE_Z.wordEmbedding - 0.35],
  },
  {
    id: 'rms-norm',
    stepNum: '03',
    shortLabel: 'RMSNorm',
    fullLabel: 'STEP 03 · Pre-RMSNorm (Pure RMS Scaling · No Mean Shift)',
    zPos: MODERN_STAGE_Z.rmsNormGate,
    accentHex: '#22d3ee',
    cameraPos: [0, 5.8, MODERN_STAGE_Z.rmsNormGate + 11.2],
    cameraTarget: [0, 2.0, MODERN_STAGE_Z.rmsNormGate],
  },
  {
    id: 'self-attention',
    stepNum: '04',
    shortLabel: 'RoPE + GQA',
    fullLabel: 'STEP 04 · RoPE Rotary Q/K + Grouped-Query Attention + KV Cache',
    zPos: MODERN_STAGE_Z.selfAttention,
    accentHex: '#a78bfa',
    cameraPos: [0, 6.8, MODERN_STAGE_Z.selfAttention + 12.0],
    cameraTarget: [0, 2.2, MODERN_STAGE_Z.selfAttention],
  },
  {
    id: 'moe-ffn',
    stepNum: '05',
    shortLabel: 'SwiGLU MoE',
    fullLabel: 'STEP 05 · Sparse SwiGLU Mixture-of-Experts (Top-2 of 8 Experts)',
    zPos: MODERN_STAGE_Z.moeFfn,
    accentHex: '#f472b6',
    cameraPos: [9.6, 7.2, MODERN_STAGE_Z.moeFfn + 10.6],
    cameraTarget: [0, 2.25, MODERN_STAGE_Z.moeFfn],
  },
  {
    id: 'logits-sampling',
    stepNum: '06',
    shortLabel: 'Logits · Softmax',
    fullLabel: 'STEP 06 · Final RMSNorm → Vocabulary Logits & Softmax',
    zPos: MODERN_STAGE_Z.logitsSampling,
    accentHex: '#22d3ee',
    cameraPos: [0, 5.6, MODERN_STAGE_Z.logitsSampling + 11.5],
    cameraTarget: [0, 2.1, MODERN_STAGE_Z.logitsSampling],
  },
  {
    id: 'speculative-loop',
    stepNum: '07',
    shortLabel: 'Speculative Loop',
    fullLabel: 'STEP 07 · Speculative Parallel Verify & Return Loop',
    zPos: 2.2,
    accentHex: '#4ade80',
    cameraPos: [42.5, 26.5, 29.5],
    cameraTarget: [0, 2.0, 2.4],
  },
];

export const MODERN_STAGE_MAP: Record<ModernStageId, ModernStageMeta> = Object.fromEntries(
  MODERN_STAGE_LIST.map((m) => [m.id, m])
) as Record<ModernStageId, ModernStageMeta>;

export function getModernTokenX(index: number, seqLen: number, spacing = 1.55): number {
  return (index - (seqLen - 1) / 2) * spacing;
}

/** Deterministic 32-channel slice generator matching VectorPillar visual dynamic range */
export function makeVectorSlice(seed: number, amp = 0.28, len = 32): number[] {
  const out: number[] = [];
  for (let i = 0; i < len; i++) {
    const v =
      Math.sin(seed * 1.73 + i * 0.91) * 0.58 +
      Math.cos(seed * 0.89 - i * 1.47) * 0.42;
    out.push(v * amp);
  }
  return out;
}

const RAW_TOKENS: Omit<
  ModernTokenItem,
  'embSlice' | 'rms1Slice' | 'qSlice' | 'ffnInSlice' | 'ffnOutSlice'
>[] = [
  {
    index: 0,
    displayToken: 'Modern',
    visibleToken: 'Modern',
    tokenId: 31842,
    hasLeadingSpace: false,
    gqaGroup: 0,
    topExperts: [1, 5],
    expertWeights: [0.62, 0.38],
  },
  {
    index: 1,
    displayToken: ' open',
    visibleToken: '␣open',
    tokenId: 1825,
    hasLeadingSpace: true,
    gqaGroup: 0,
    topExperts: [2, 6],
    expertWeights: [0.58, 0.42],
  },
  {
    index: 2,
    displayToken: '-weight',
    visibleToken: '-weight',
    tokenId: 49210,
    hasLeadingSpace: false,
    gqaGroup: 0,
    topExperts: [2, 4],
    expertWeights: [0.66, 0.34],
  },
  {
    index: 3,
    displayToken: ' models',
    visibleToken: '␣models',
    tokenId: 4219,
    hasLeadingSpace: true,
    gqaGroup: 1,
    topExperts: [0, 5],
    expertWeights: [0.55, 0.45],
  },
  {
    index: 4,
    displayToken: ' reason',
    visibleToken: '␣reason',
    tokenId: 2931,
    hasLeadingSpace: true,
    gqaGroup: 1,
    topExperts: [3, 7],
    expertWeights: [0.64, 0.36],
  },
  {
    index: 5,
    displayToken: ' fast',
    visibleToken: '␣fast',
    tokenId: 2643,
    hasLeadingSpace: true,
    gqaGroup: 1,
    topExperts: [1, 4],
    expertWeights: [0.59, 0.41],
  },
  {
    index: 6,
    displayToken: 'er',
    visibleToken: 'er',
    tokenId: 261,
    hasLeadingSpace: false,
    gqaGroup: 2,
    topExperts: [1, 6],
    expertWeights: [0.53, 0.47],
  },
  {
    index: 7,
    displayToken: ' every',
    visibleToken: '␣every',
    tokenId: 1475,
    hasLeadingSpace: true,
    gqaGroup: 2,
    topExperts: [0, 3],
    expertWeights: [0.61, 0.39],
  },
  {
    index: 8,
    displayToken: ' step',
    visibleToken: '␣step',
    tokenId: 3094,
    hasLeadingSpace: true,
    isGenerated: true,
    gqaGroup: 2,
    topExperts: [2, 5],
    expertWeights: [0.68, 0.32],
  },
];

export const MODERN_TOKENS: ModernTokenItem[] = RAW_TOKENS.map((t) => ({
  ...t,
  embSlice: makeVectorSlice(t.tokenId * 0.01 + 1.1, 0.28),
  rms1Slice: makeVectorSlice(t.tokenId * 0.01 + 2.4, 0.3),
  qSlice: makeVectorSlice(t.tokenId * 0.01 + 4.7, 1.35),
  ffnInSlice: makeVectorSlice(t.tokenId * 0.01 + 6.3, 0.29),
  ffnOutSlice: makeVectorSlice(t.tokenId * 0.01 + 8.9, 0.31),
}));

/** Shared GQA K & V vectors (only 3 KV heads shared across 9 tokens!) */
export const SHARED_GQA_KV = [0, 1, 2].map((g) => ({
  group: g,
  kSlice: makeVectorSlice(31 + g * 5.1, 1.35),
  vSlice: makeVectorSlice(73 + g * 4.3, 1.05),
}));

/** 8 Sparse SwiGLU Expert Gate & Up 32-channel vectors */
export const MOE_EXPERT_SLICES = Array.from({ length: 8 }, (_, e) => ({
  expertIdx: e,
  gateSlice: makeVectorSlice(110 + e * 3.7, 0.34),
  upSlice: makeVectorSlice(160 + e * 4.1, 0.34),
}));

export const FINAL_RMS_SLICE = makeVectorSlice(222.5, 1.85);

/** Causal attention weights for each token attending to earlier tokens */
export function getModernAttnWeights(targetIdx: number, layerIdx: number): number[] {
  const raw: number[] = [];
  for (let i = 0; i < MODERN_TOKENS.length; i++) {
    if (i > targetIdx) {
      raw.push(0);
    } else {
      const dist = targetIdx - i;
      const score =
        (i === targetIdx ? 1.1 : 0.4) +
        Math.exp(-dist * 0.35) * 1.4 +
        Math.sin((i + 1) * (layerIdx + 2) * 0.9) * 0.55;
      raw.push(Math.max(0.05, score));
    }
  }
  const sum = raw.reduce((a, b) => a + b, 0) || 1;
  return raw.map((v) => v / sum);
}

/** Build BPE word groups (exact Part I TokenizerStage logic) */
export function buildModernWordGroups(tokens: ModernTokenItem[]): {
  wordGroups: ModernWordGroup[];
  tokenToGroup: Map<number, ModernWordGroup>;
} {
  const groups: ModernWordGroup[] = [];
  const map = new Map<number, ModernWordGroup>();

  for (const tok of tokens) {
    if (groups.length === 0 || tok.hasLeadingSpace) {
      groups.push({
        wordIndex: groups.length,
        rawWordText: tok.displayToken.trimStart(),
        tokenIndices: [tok.index],
        centerX: 0,
        widthX: 1.2,
        isMultiSubword: false,
      });
    } else {
      const last = groups[groups.length - 1];
      last.rawWordText += tok.displayToken;
      last.tokenIndices.push(tok.index);
      last.isMultiSubword = true;
    }
  }

  for (const g of groups) {
    const xs = g.tokenIndices.map((idx) => getModernTokenX(idx, tokens.length));
    const minX = Math.min(...xs);
    const maxX = Math.max(...xs);
    g.centerX = (minX + maxX) * 0.5;
    g.widthX = Math.max(1.18, maxX - minX + 1.22);
    for (const idx of g.tokenIndices) {
      map.set(idx, g);
    }
  }

  return { wordGroups: groups, tokenToGroup: map };
}

/** 14 Semicircular Vocabulary Candidates at Output Amphitheater */
export const MODERN_CANDIDATES: ModernCandidateItem[] = [
  { tokenId: 901, visibleToken: '␣with', rawLogit: 18.4, prob: 0.38, specStatus: 'accepted-1' },
  { tokenId: 902, visibleToken: '␣using', rawLogit: 17.1, prob: 0.19, specStatus: 'other' },
  { tokenId: 903, visibleToken: '␣via', rawLogit: 16.4, prob: 0.11, specStatus: 'other' },
  { tokenId: 904, visibleToken: '␣across', rawLogit: 15.9, prob: 0.08, specStatus: 'other' },
  { tokenId: 905, visibleToken: '␣through', rawLogit: 15.3, prob: 0.06, specStatus: 'other' },
  { tokenId: 906, visibleToken: '␣in', rawLogit: 14.8, prob: 0.04, specStatus: 'other' },
  { tokenId: 907, visibleToken: '␣at', rawLogit: 14.3, prob: 0.03, specStatus: 'other' },
  { tokenId: 908, visibleToken: '␣while', rawLogit: 14.0, prob: 0.03, specStatus: 'other' },
  { tokenId: 909, visibleToken: '␣by', rawLogit: 13.7, prob: 0.02, specStatus: 'other' },
  { tokenId: 910, visibleToken: '␣and', rawLogit: 13.4, prob: 0.02, specStatus: 'other' },
  { tokenId: 911, visibleToken: '␣on', rawLogit: 13.0, prob: 0.01, specStatus: 'other' },
  { tokenId: 912, visibleToken: '␣for', rawLogit: 12.7, prob: 0.01, specStatus: 'other' },
  { tokenId: 913, visibleToken: '.', rawLogit: 12.5, prob: 0.01, specStatus: 'other' },
  { tokenId: 914, visibleToken: ',', rawLogit: 12.2, prob: 0.01, specStatus: 'other' },
];
