export type DataSourceMode =
  | 'real-activations'
  | 'architecture-simulation'
  | 'algorithm-simulation'
  | 'theoretical-analysis';

export type ChapterStatus = 'available' | 'coming-soon';

export interface ChapterMeta {
  id: string;
  partId: string;
  number: string;
  route: string;
  title: string;
  shortTitle: string;
  problemSummary: string;
  solutionSummary: string;
  status: ChapterStatus;
  phase: string;
  dataModes: DataSourceMode[];
  relationshipNote: string;
  accentHex: string;
  seoTitle: string;
  seoDescription: string;
}

export interface PartMeta {
  id: string;
  roman: string;
  label: string;
  title: string;
  coreQuestion: string;
  summary: string;
  accentHex: string;
  chapters: ChapterMeta[];
}

export const DATA_SOURCE_LABELS: Record<
  DataSourceMode,
  { label: string; shortLabel: string; description: string; badgeClass: string }
> = {
  'real-activations': {
    label: 'Real Model Activations',
    shortLabel: 'Real Activations',
    description: 'Precomputed weights, activations, attention scores, or logits extracted from a real trained model.',
    badgeClass: 'bg-emerald-500/15 border-emerald-400/40 text-emerald-300',
  },
  'architecture-simulation': {
    label: 'Architecture Simulation',
    shortLabel: 'Arch Simulation',
    description: 'Real or synthetic tensors passed through modified architectural operations in the browser.',
    badgeClass: 'bg-sky-500/15 border-sky-400/40 text-sky-300',
  },
  'algorithm-simulation': {
    label: 'Algorithm Simulation',
    shortLabel: 'Algo Simulation',
    description: 'Exact step-by-step execution of an inference or routing algorithm implemented in TypeScript.',
    badgeClass: 'bg-violet-500/15 border-violet-400/40 text-violet-300',
  },
  'theoretical-analysis': {
    label: 'Theoretical Analysis',
    shortLabel: 'Theoretical',
    description: 'Mathematical cost models for parameter count, KV cache memory, and FLOPs.',
    badgeClass: 'bg-amber-500/15 border-amber-400/40 text-amber-300',
  },
};

export const CURRICULUM_PARTS: PartMeta[] = [
  {
    id: 'part-1',
    roman: 'Part I',
    label: 'Part I · Baseline',
    title: 'The Origin — Inside GPT-2',
    coreQuestion: 'How does a Transformer generate text?',
    summary:
      'Start with the 2019 baseline: real GPT-2 Small (124M) activations from BPE tokenization to autoregressive sampling.',
    accentHex: '#818cf8',
    chapters: [
      {
        id: 'gpt2',
        partId: 'part-1',
        number: '1.1–1.7',
        route: '/part-1/gpt2',
        title: 'Inside GPT-2 Small (Full 3D Pipeline)',
        shortTitle: 'Inside GPT-2',
        problemSummary: 'Establish the baseline Transformer architecture before comparing modern innovations.',
        solutionSummary:
          'Explore all 8 stages with real GPT-2 Small activations: BPE, Learned Absolute PE, MHA, GELU FFN, LayerNorm, Logits, and Autoregressive Loop.',
        status: 'available',
        phase: 'Baseline',
        dataModes: ['real-activations'],
        relationshipNote: 'Baseline reference for every subsequent chapter',
        accentHex: '#818cf8',
        seoTitle: 'Part I: Inside GPT-2 (3D Interactive Visualizer) — Inside LLM 3D',
        seoDescription:
          'Explore real precomputed GPT-2 Small (124M) activations in 3D from BPE tokenization through Multi-Head Self-Attention, FFN, and Autoregressive sampling.',
      },
    ],
  },
  {
    id: 'part-2',
    roman: 'Part II',
    label: 'Part II · Context',
    title: 'Beyond the Context Limit',
    coreQuestion: 'How did LLMs learn to handle longer sequences?',
    summary:
      'Break past fixed position tables and quadratic attention costs so models can read much longer prompts.',
    accentHex: '#fbbf24',
    chapters: [
      {
        id: 'rope',
        partId: 'part-2',
        number: '2.1',
        route: '/part-2/rope',
        title: 'Learned Absolute PE vs. RoPE',
        shortTitle: 'Absolute PE vs. RoPE',
        problemSummary:
          'GPT-2 uses a fixed 1,024-slot position table—so it hits a hard length ceiling and has to re-learn local word patterns at every slot.',
        solutionSummary:
          'Rotate Q and K vector pairs by position angles so attention scores naturally depend on how far apart two tokens are (m − n).',
        status: 'available',
        phase: 'Phase 1',
        dataModes: ['real-activations', 'architecture-simulation'],
        relationshipNote: 'Replaces fixed position tables; works alongside GQA & SWA',
        accentHex: '#fbbf24',
        seoTitle: '2.1 Learned Absolute PE vs. RoPE — Inside LLM 3D',
        seoDescription:
          'Compare GPT-2 learned absolute position embeddings with Rotary Position Embeddings (RoPE) through interactive 2D/3D vector rotation.',
      },
      {
        id: 'swa',
        partId: 'part-2',
        number: '2.2',
        route: '/part-2/swa',
        title: 'Full Attention vs. Sliding Window Attention',
        shortTitle: 'Full vs. Sliding Window',
        problemSummary:
          'In full attention, doubling prompt length quadruples the token-to-token comparisons (O(N²)), making long contexts expensive.',
        solutionSummary:
          'Let each token attend only to its last W neighbors per layer—stacked across L layers, information still reaches up to L × W tokens back.',
        status: 'available',
        phase: 'Phase 2',
        dataModes: ['real-activations', 'algorithm-simulation', 'theoretical-analysis'],
        relationshipNote: 'Stacks cleanly with GQA (solves a different axis of cost)',
        accentHex: '#f59e0b',
        seoTitle: '2.2 Full Attention vs. Sliding Window Attention — Inside LLM 3D',
        seoDescription:
          'Visualize causal attention masks, local sliding windows, multi-layer receptive fields, and hybrid local/global attention.',
      },
    ],
  },
  {
    id: 'part-3',
    roman: 'Part III',
    label: 'Part III · Attention',
    title: 'Rethinking Attention',
    coreQuestion: 'How did attention become more memory-efficient?',
    summary:
      'Cut the memory needed to store and read past Keys & Values during generation without losing Query head diversity.',
    accentHex: '#a78bfa',
    chapters: [
      {
        id: 'gqa',
        partId: 'part-3',
        number: '3.1',
        route: '/part-3/gqa',
        title: 'MHA vs. MQA vs. GQA',
        shortTitle: 'MHA vs. MQA vs. GQA',
        problemSummary:
          'Standard Multi-Head Attention keeps a separate Key and Value head for every Query head, making KV cache memory reads the main bottleneck during text generation.',
        solutionSummary:
          'Keep all Query heads, but let groups of them share fewer Key/Value heads (GQA) or one shared pair (MQA) to slash KV memory.',
        status: 'available',
        phase: 'Phase 1',
        dataModes: ['architecture-simulation', 'theoretical-analysis'],
        relationshipNote: 'Keeps all Query heads; combines cleanly with RoPE & SWA',
        accentHex: '#a78bfa',
        seoTitle: '3.1 MHA vs. MQA vs. GQA — Inside LLM 3D',
        seoDescription:
          'Compare Multi-Head, Multi-Query, and Grouped-Query Attention with interactive KV head grouping, attention recomputation, and KV cache memory analysis.',
      },
    ],
  },
  {
    id: 'part-4',
    roman: 'Part IV',
    label: 'Part IV · Transformer Block',
    title: 'Reinventing the Transformer Block',
    coreQuestion: 'How did the Transformer building block itself evolve?',
    summary:
      'Make normalization simpler and faster, give FFN neurons a selective gate, and let models grow huge without running every weight on every word.',
    accentHex: '#f472b6',
    chapters: [
      {
        id: 'rmsnorm',
        partId: 'part-4',
        number: '4.1',
        route: '/part-4/rmsnorm',
        title: 'LayerNorm vs. RMSNorm',
        shortTitle: 'LayerNorm vs. RMSNorm',
        problemSummary:
          'LayerNorm scans every vector twice (first to subtract the mean, then to divide by spread), adding avoidable GPU overhead at every layer.',
        solutionSummary:
          'RMSNorm skips mean subtraction and rescales purely by vector magnitude (Root Mean Square) in one pass—same stability, less work.',
        status: 'available',
        phase: 'Phase 1',
        dataModes: ['real-activations', 'algorithm-simulation'],
        relationshipNote: 'Simpler drop-in replacement for LayerNorm (Llama, Gemma, Qwen)',
        accentHex: '#34d399',
        seoTitle: '4.1 LayerNorm vs. RMSNorm — Inside LLM 3D',
        seoDescription:
          'Inspect real GPT-2 hidden states normalized with LayerNorm vs. RMSNorm, comparing mean centering, variance, and RMS scaling.',
      },
      {
        id: 'swiglu',
        partId: 'part-4',
        number: '4.2',
        route: '/part-4/swiglu',
        title: 'GELU FFN vs. SwiGLU FFN',
        shortTitle: 'GELU vs. SwiGLU FFN',
        problemSummary:
          'A standard GELU FFN pushes every neuron through one fixed curve, with no separate valve to selectively boost or silence features.',
        solutionSummary:
          'SwiGLU adds a learned SiLU gate branch that multiplies the value branch element-wise, shrinking width to ~8/3 d_model to keep total parameters matched.',
        status: 'available',
        phase: 'Phase 1',
        dataModes: ['architecture-simulation', 'theoretical-analysis'],
        relationshipNote: 'Higher accuracy per parameter; standard in modern dense LLMs',
        accentHex: '#f472b6',
        seoTitle: '4.2 GELU FFN vs. SwiGLU FFN — Inside LLM 3D',
        seoDescription:
          'Compare standard GELU FFNs with gated SwiGLU FFNs, activation curves, and parameter-matched intermediate dimensions.',
      },
      {
        id: 'moe',
        partId: 'part-4',
        number: '4.3',
        route: '/part-4/moe',
        title: 'Dense FFN vs. Mixture of Experts',
        shortTitle: 'Dense FFN vs. MoE',
        problemSummary:
          'In a dense FFN, every word runs through 100% of the weights—so making the model 10× more knowledgeable also makes every token 10× more expensive.',
        solutionSummary:
          'A lightweight router sends each token to only its Top-K specialist experts, growing total knowledge while keeping active compute per token small.',
        status: 'available',
        phase: 'Phase 4',
        dataModes: ['algorithm-simulation', 'theoretical-analysis'],
        relationshipNote: 'Decouples total knowledge from active compute (total ≠ active)',
        accentHex: '#fb923c',
        seoTitle: '4.3 Dense FFN vs. Mixture of Experts (MoE) — Inside LLM 3D',
        seoDescription:
          'Explore token routing, Top-K expert selection, load balancing, and total vs. active parameter trade-offs in Mixture of Experts.',
      },
    ],
  },
  {
    id: 'part-5',
    roman: 'Part V',
    label: 'Part V · Inference',
    title: 'The Evolution of Inference',
    coreQuestion: 'How did LLM generation become faster?',
    summary:
      'See how generation speeds up dramatically by caching past Keys & Values and verifying multiple guessed tokens at once.',
    accentHex: '#22d3ee',
    chapters: [
      {
        id: 'kv-cache',
        partId: 'part-5',
        number: '5.1',
        route: '/part-5/kv-cache',
        title: 'With vs. Without KV Cache',
        shortTitle: 'KV Cache',
        problemSummary:
          'Naive generation recomputes Keys and Values for the entire prompt from scratch on every new word, repeating the exact same math.',
        solutionSummary:
          'Save past Keys and Values in GPU memory and compute only the newest token—trading memory for massive speedups with 100% identical outputs.',
        status: 'available',
        phase: 'Phase 3',
        dataModes: ['real-activations', 'algorithm-simulation', 'theoretical-analysis'],
        relationshipNote: 'Lossless inference speedup (works even on GPT-2)',
        accentHex: '#22d3ee',
        seoTitle: '5.1 With vs. Without KV Cache — Inside LLM 3D',
        seoDescription:
          'Visualize K/V tensor reuse across decoding steps, cumulative FLOPs savings, KV cache memory growth, and logit equivalence.',
      },
      {
        id: 'speculative',
        partId: 'part-5',
        number: '5.2',
        route: '/part-5/speculative',
        title: 'Standard vs. Speculative Decoding',
        shortTitle: 'Speculative Decoding',
        problemSummary:
          'Generating one word at a time wastes GPU parallel capacity—loading massive weights just to check a single token.',
        solutionSummary:
          'Let a tiny fast model draft γ words ahead, then have the large model verify them all in one parallel pass—preserving the exact same output distribution.',
        status: 'available',
        phase: 'Phase 3',
        dataModes: ['algorithm-simulation', 'theoretical-analysis'],
        relationshipNote: 'Lossless speedup; real gain depends on draft speed & accept rate',
        accentHex: '#4ade80',
        seoTitle: '5.2 Standard vs. Speculative Decoding — Inside LLM 3D',
        seoDescription:
          'Step through draft generation, parallel target verification, greedy vs. rejection sampling, and acceptance trade-offs.',
      },
    ],
  },
  {
    id: 'part-6',
    roman: 'Part VI',
    label: 'Part VI · Synthesis',
    title: 'Putting It All Together',
    coreQuestion: 'What does a modern LLM actually look like?',
    summary:
      'See every upgrade combined into one interactive 3D modern Transformer block, side-by-side with GPT-2.',
    accentHex: '#4ade80',
    chapters: [
      {
        id: 'modern-llm',
        partId: 'part-6',
        number: '6.1',
        route: '/part-6/modern-llm',
        title: 'Modern LLM Architecture in 3D',
        shortTitle: 'Modern LLM 3D',
        problemSummary:
          'Learning each upgrade in isolation makes it hard to picture how they all fit together inside a single forward pass.',
        solutionSummary:
          'Walk through a complete modern LLM block (RoPE + RMSNorm + GQA + SwiGLU + MoE) directly contrasted with Part I GPT-2.',
        status: 'available',
        phase: 'Phase 5',
        dataModes: ['architecture-simulation', 'theoretical-analysis'],
        relationshipNote: 'Unifies RoPE + RMSNorm + GQA + SwiGLU + MoE in 3D',
        accentHex: '#4ade80',
        seoTitle: 'Part VI: Putting It All Together (Modern LLM 3D) — Inside LLM 3D',
        seoDescription:
          'Explore how RoPE, RMSNorm, GQA, and SwiGLU combine inside a modern LLM forward pass compared to GPT-2.',
      },
    ],
  },
];

export const ALL_CHAPTERS: ChapterMeta[] = CURRICULUM_PARTS.flatMap((part) => part.chapters);

export function getChapterByRoute(route: string): ChapterMeta | undefined {
  return ALL_CHAPTERS.find((c) => c.route === route);
}

export function getPartById(partId: string): PartMeta | undefined {
  return CURRICULUM_PARTS.find((p) => p.id === partId);
}

export function getAdjacentChapters(route: string): {
  prev: ChapterMeta | null;
  next: ChapterMeta | null;
} {
  const idx = ALL_CHAPTERS.findIndex((c) => c.route === route);
  if (idx === -1) return { prev: null, next: null };
  return {
    prev: idx > 0 ? ALL_CHAPTERS[idx - 1] : null,
    next: idx < ALL_CHAPTERS.length - 1 ? ALL_CHAPTERS[idx + 1] : null,
  };
}
