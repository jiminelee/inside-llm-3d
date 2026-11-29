/**
 * Verified architectural configurations of landmark open-weight LLMs
 * from GPT-2 (2019 baseline) through 2025–2026 frontier open-weight models.
 * Sources: Official model cards, technical reports, and HuggingFace config.json files.
 */
export interface LlmModelConfig {
  id: string;
  name: string;
  year: number;
  paramsTotal: string;
  paramsActive: string;
  dModel: number;
  nLayers: number;
  nQueryHeads: number;
  nKvHeads: number;
  dHead: number;
  dFf: number;
  contextLength: number;
  contextLabel: string;
  positionEncoding: string;
  attentionType:
    | 'MHA'
    | 'GQA'
    | 'MQA'
    | 'GQA + SWA'
    | 'MLA + Sparse'
    | 'Hybrid DeltaNet + GQA';
  attentionLabel: string;
  normType: 'LayerNorm' | 'RMSNorm';
  ffnType: 'GELU' | 'SwiGLU' | 'GeGLU' | 'SwiGLU MoE' | 'GeGLU MoE';
  ropeTheta?: number;
  slidingWindow?: number;
  expertsTotal?: number;
  expertsActive?: number;
}

export const VERIFIED_LLM_CONFIGS: LlmModelConfig[] = [
  {
    id: 'gpt2-small',
    name: 'GPT-2 Small',
    year: 2019,
    paramsTotal: '124M',
    paramsActive: '124M',
    dModel: 768,
    nLayers: 12,
    nQueryHeads: 12,
    nKvHeads: 12,
    dHead: 64,
    dFf: 3072,
    contextLength: 1024,
    contextLabel: '1K',
    positionEncoding: 'Learned Absolute PE',
    attentionType: 'MHA',
    attentionLabel: 'MHA (12:12)',
    normType: 'LayerNorm',
    ffnType: 'GELU',
  },
  {
    id: 'qwen3-32b',
    name: 'Qwen3-32B',
    year: 2025,
    paramsTotal: '32.8B',
    paramsActive: '32.8B',
    dModel: 5120,
    nLayers: 64,
    nQueryHeads: 64,
    nKvHeads: 8,
    dHead: 128,
    dFf: 25600,
    contextLength: 131072,
    contextLabel: '128K',
    positionEncoding: 'RoPE',
    attentionType: 'GQA',
    attentionLabel: 'GQA (64:8)',
    normType: 'RMSNorm',
    ffnType: 'SwiGLU',
    ropeTheta: 1_000_000,
  },
  {
    id: 'llama-4-scout',
    name: 'Llama 4 Scout',
    year: 2025,
    paramsTotal: '109B',
    paramsActive: '17B',
    dModel: 5120,
    nLayers: 48,
    nQueryHeads: 40,
    nKvHeads: 8,
    dHead: 128,
    dFf: 8192,
    contextLength: 10_000_000,
    contextLabel: '10M',
    positionEncoding: 'iRoPE (RoPE + NoPE)',
    attentionType: 'GQA',
    attentionLabel: 'GQA (40:8)',
    normType: 'RMSNorm',
    ffnType: 'SwiGLU MoE',
    expertsTotal: 16,
    expertsActive: 1,
  },
  {
    id: 'qwen3-235b-a22b',
    name: 'Qwen3-235B-A22B',
    year: 2025,
    paramsTotal: '235B',
    paramsActive: '22B',
    dModel: 4096,
    nLayers: 94,
    nQueryHeads: 64,
    nKvHeads: 4,
    dHead: 128,
    dFf: 1536,
    contextLength: 131072,
    contextLabel: '128K',
    positionEncoding: 'RoPE',
    attentionType: 'GQA',
    attentionLabel: 'GQA (64:4)',
    normType: 'RMSNorm',
    ffnType: 'SwiGLU MoE',
    expertsTotal: 128,
    expertsActive: 8,
  },
  {
    id: 'deepseek-v3.2',
    name: 'DeepSeek-V3.2',
    year: 2025,
    paramsTotal: '685B',
    paramsActive: '37B',
    dModel: 7168,
    nLayers: 61,
    nQueryHeads: 128,
    nKvHeads: 128,
    dHead: 128,
    dFf: 2048,
    contextLength: 163840,
    contextLabel: '160K',
    positionEncoding: 'RoPE (Decoupled)',
    attentionType: 'MLA + Sparse',
    attentionLabel: 'MLA + Sparse Attn',
    normType: 'RMSNorm',
    ffnType: 'SwiGLU MoE',
    expertsTotal: 256,
    expertsActive: 8,
  },
  {
    id: 'gemma-4-26b-a4b',
    name: 'Gemma 4 26B A4B',
    year: 2026,
    paramsTotal: '26B',
    paramsActive: '4B',
    dModel: 2816,
    nLayers: 30,
    nQueryHeads: 16,
    nKvHeads: 8,
    dHead: 128,
    dFf: 704,
    contextLength: 262144,
    contextLabel: '256K',
    positionEncoding: 'RoPE',
    attentionType: 'GQA + SWA',
    attentionLabel: 'GQA + SWA (16:8)',
    normType: 'RMSNorm',
    ffnType: 'GeGLU MoE',
    expertsTotal: 128,
    expertsActive: 4,
  },
  {
    id: 'qwen3.5-397b-a17b',
    name: 'Qwen3.5-397B-A17B',
    year: 2026,
    paramsTotal: '397B',
    paramsActive: '17B',
    dModel: 4096,
    nLayers: 60,
    nQueryHeads: 32,
    nKvHeads: 2,
    dHead: 128,
    dFf: 1024,
    contextLength: 262144,
    contextLabel: '256K',
    positionEncoding: 'RoPE',
    attentionType: 'Hybrid DeltaNet + GQA',
    attentionLabel: 'DeltaNet + GQA',
    normType: 'RMSNorm',
    ffnType: 'SwiGLU MoE',
  },
];
