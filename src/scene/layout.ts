import { StageId } from '../types/transformer';

export const STAGE_ORDER: StageId[] = [
  'overview',
  'tokenizer',
  'word-embedding',
  'pos-embedding',
  'self-attention',
  'ffn',
  'logits-softmax',
  'sampling',
  'autoregressive',
];

export interface StageMeta {
  id: StageId;
  stepNum: string;
  label: string;
  shortLabel: string;
  zPos: number;
  accentHex: string;
  cameraPos: [number, number, number];
  cameraTarget: [number, number, number];
}

export const STAGE_Z = {
  tokenizer: -14.5,
  wordEmbedding: -9.2,
  posEmbedding: -3.9,
  selfAttention: 1.8,
  ffn: 7.8,
  logitsSampling: 16.0,
} as const;

export const STAGE_META_MAP: Record<StageId, StageMeta> = {
  overview: {
    id: 'overview',
    stepNum: 'ALL',
    label: 'Full Pipeline Overview',
    shortLabel: 'Overview',
    zPos: 2.2,
    accentHex: '#818cf8',
    cameraPos: [39.5, 27.5, 34.5],
    cameraTarget: [0, 1.7, 2.4],
  },
  tokenizer: {
    id: 'tokenizer',
    stepNum: '01',
    label: 'BPE Subword Tokenizer',
    shortLabel: 'Tokenizer',
    zPos: STAGE_Z.tokenizer,
    accentHex: '#38bdf8',
    cameraPos: [0, 5.2, STAGE_Z.tokenizer + 11.4],
    cameraTarget: [0, 2.0, STAGE_Z.tokenizer],
  },
  'word-embedding': {
    id: 'word-embedding',
    stepNum: '02',
    label: 'Word Embedding Lookup',
    shortLabel: 'Word Emb',
    zPos: STAGE_Z.wordEmbedding,
    accentHex: '#34d399',
    cameraPos: [0, 5.65, STAGE_Z.wordEmbedding + 11.4],
    cameraTarget: [0, 2.85, STAGE_Z.wordEmbedding - 0.35],
  },
  'pos-embedding': {
    id: 'pos-embedding',
    stepNum: '03',
    label: 'Positional Embedding',
    shortLabel: 'Pos Emb',
    zPos: STAGE_Z.posEmbedding,
    accentHex: '#fbbf24',
    cameraPos: [0, 6.35, STAGE_Z.posEmbedding + 11.8],
    cameraTarget: [0, 2.25, STAGE_Z.posEmbedding],
  },
  'self-attention': {
    id: 'self-attention',
    stepNum: '04',
    label: 'Multi-Head Self-Attention',
    shortLabel: 'Attention',
    zPos: STAGE_Z.selfAttention,
    accentHex: '#a78bfa',
    cameraPos: [0, 6.8, STAGE_Z.selfAttention + 12.0],
    cameraTarget: [0, 2.2, STAGE_Z.selfAttention],
  },
  ffn: {
    id: 'ffn',
    stepNum: '05',
    label: 'Feed-Forward Network & Residual',
    shortLabel: 'FFN / MLP',
    zPos: STAGE_Z.ffn,
    accentHex: '#f472b6',
    cameraPos: [9.6, 7.2, STAGE_Z.ffn + 10.4],
    cameraTarget: [0, 2.25, STAGE_Z.ffn],
  },
  'logits-softmax': {
    id: 'logits-softmax',
    stepNum: '06',
    label: 'Logits & Softmax',
    shortLabel: 'Logits · Softmax',
    zPos: STAGE_Z.logitsSampling,
    accentHex: '#22d3ee',
    cameraPos: [0, 5.6, STAGE_Z.logitsSampling + 11.5],
    cameraTarget: [0, 2.1, STAGE_Z.logitsSampling],
  },
  sampling: {
    id: 'sampling',
    stepNum: '07',
    label: 'Sampling Strategy',
    shortLabel: 'Sampling',
    zPos: STAGE_Z.logitsSampling,
    accentHex: '#fb923c',
    cameraPos: [0, 5.2, STAGE_Z.logitsSampling + 10.6],
    cameraTarget: [0, 2.1, STAGE_Z.logitsSampling],
  },
  autoregressive: {
    id: 'autoregressive',
    stepNum: '08',
    label: 'Autoregressive Generation Loop',
    shortLabel: 'Autoregressive',
    zPos: 2.2,
    accentHex: '#4ade80',
    cameraPos: [42.5, 26.5, 29.5],
    cameraTarget: [0, 2.0, 2.4],
  },
};

export function getTokenX(index: number, seqLen: number, spacing = 1.55): number {
  return (index - (seqLen - 1) / 2) * spacing;
}

export function valueToDivergingColor(val: number, maxAbs = 0.35): string {
  const norm = Math.max(-1, Math.min(1, val / maxAbs));
  if (norm >= 0) {
    const t = norm;
    const r = Math.round(24 + t * 32);
    const g = Math.round(70 + t * 165);
    const b = Math.round(115 + t * 135);
    return `rgb(${r},${g},${b})`;
  } else {
    const t = -norm;
    const r = Math.round(65 + t * 185);
    const g = Math.round(45 + t * 40);
    const b = Math.round(80 + t * 50);
    return `rgb(${r},${g},${b})`;
  }
}
