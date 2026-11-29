import { LlmModelConfig, VERIFIED_LLM_CONFIGS } from '../data/modelConfigs';

export interface ModernBlockSpec {
  useRope: boolean;
  useRmsNorm: boolean;
  useGqa: boolean;
  useSwiglu: boolean;
  useMoe: boolean;
}

export interface ModernBlockMetrics {
  /** Number of upgrades enabled out of the 4 core modern upgrades (RoPE, RMSNorm, GQA, SwiGLU) */
  coreUpgradesEnabled: number;
  /** KV Cache size in MB for a reference 32-layer, d_model=4096, 32K-context FP16 model */
  kvCacheGbAt32k: number;
  /** Baseline MHA KV Cache size in GB for comparison */
  baselineKvCacheGbAt32k: number;
  /** KV Cache reduction factor (1x for MHA, 4x for GQA 32:8) */
  kvCacheReduction: number;
  /** Max practical context label */
  contextCapability: string;
  /** Norm operations per block (LayerNorm = 2 stats passes, RMSNorm = 1 stats pass) */
  normPassesPerNorm: number;
  /** FFN matrices per active expert */
  ffnMatrices: number;
  /** Active vs Total FFN capacity ratio */
  activeFfnFraction: number;
  /** Total FFN capacity multiplier relative to dense baseline */
  totalFfnCapacityMultiplier: number;
  /** Closest matching real-world architecture family */
  matchingFamily: string;
}

export const PRESET_SPECS: Record<'gpt2' | 'modern-dense' | 'modern-moe', ModernBlockSpec> = {
  gpt2: {
    useRope: false,
    useRmsNorm: false,
    useGqa: false,
    useSwiglu: false,
    useMoe: false,
  },
  'modern-dense': {
    useRope: true,
    useRmsNorm: true,
    useGqa: true,
    useSwiglu: true,
    useMoe: false,
  },
  'modern-moe': {
    useRope: true,
    useRmsNorm: true,
    useGqa: true,
    useSwiglu: true,
    useMoe: true,
  },
};

/**
 * Evaluates architectural metrics for any custom combination of Transformer upgrades
 * using a standardized 8B-class reference backbone (32 layers, 32 Q heads, d_head=128, FP16)
 * so each toggle's impact is directly comparable on a consistent scale.
 */
export function evaluateModernBlock(spec: ModernBlockSpec): ModernBlockMetrics {
  const nLayers = 32;
  const nQHeads = 32;
  const nKvHeads = spec.useGqa ? 8 : 32;
  const dHead = 128;
  const seqLen = 32_768;
  const bytesPerElem = 2; // FP16/BF16

  // KV Cache bytes = 2 (K & V) * nLayers * seqLen * nKvHeads * dHead * 2 bytes
  const kvBytes = 2 * nLayers * seqLen * nKvHeads * dHead * bytesPerElem;
  const baselineKvBytes = 2 * nLayers * seqLen * nQHeads * dHead * bytesPerElem;

  const kvCacheGbAt32k = kvBytes / 1024 ** 3;
  const baselineKvCacheGbAt32k = baselineKvBytes / 1024 ** 3;
  const kvCacheReduction = nQHeads / nKvHeads;

  const coreUpgradesEnabled =
    (spec.useRope ? 1 : 0) +
    (spec.useRmsNorm ? 1 : 0) +
    (spec.useGqa ? 1 : 0) +
    (spec.useSwiglu ? 1 : 0);

  let matchingFamily = 'Custom Hybrid Transformer';
  if (coreUpgradesEnabled === 0 && !spec.useMoe) {
    matchingFamily = 'GPT-2 Baseline Architecture';
  } else if (coreUpgradesEnabled === 4 && !spec.useMoe) {
    matchingFamily = 'Modern Dense Stack';
  } else if (coreUpgradesEnabled === 4 && spec.useMoe) {
    matchingFamily = 'Modern Sparse MoE Stack';
  }

  return {
    coreUpgradesEnabled,
    kvCacheGbAt32k,
    baselineKvCacheGbAt32k,
    kvCacheReduction,
    contextCapability: spec.useRope ? '32K – 128K+ (Scalable)' : 'Fixed 1K – 2K Table',
    normPassesPerNorm: spec.useRmsNorm ? 1 : 2,
    ffnMatrices: spec.useSwiglu ? 3 : 2,
    activeFfnFraction: spec.useMoe ? 0.25 : 1.0, // Top-2 of 8 experts
    totalFfnCapacityMultiplier: spec.useMoe ? 8 : 1,
    matchingFamily,
  };
}

export function getComparisonModels(): LlmModelConfig[] {
  return VERIFIED_LLM_CONFIGS;
}
