import { useMemo } from 'react';
import { Layers } from 'lucide-react';
import { getChapterByRoute } from '../../app/curriculum';
import { ChapterLayout, ChapterReference } from '../../components/chapter/ChapterLayout';
import { ModernLlmDiffDiagram } from '../../components/viz2d/ModernLlmDiffDiagram';
import { ModernLlm3DCanvas } from '../../components/viz3d/ModernLlm3DCanvas';
import {
  evaluateModernBlock,
  getComparisonModels,
  PRESET_SPECS,
} from '../../engine/modernLlm';

const MODERN_LLM_REFERENCES: ChapterReference[] = [
  {
    title: 'The Llama 3 Herd of Models',
    authors: 'Llama Team, AI @ Meta',
    year: '2024',
    url: 'https://arxiv.org/abs/2407.21783',
    note: 'Canonical dense modern LLM recipe combining RoPE, RMSNorm, GQA, and SwiGLU at 8B–405B scale.',
  },
  {
    title: 'Qwen2.5 Technical Report',
    authors: 'Qwen Team, Alibaba',
    year: '2024',
    url: 'https://arxiv.org/abs/2412.15115',
    note: 'High-efficiency RoPE + RMSNorm + aggressive GQA (14:2 in 0.5B) + SwiGLU architecture used in our real activation inspections.',
  },
  {
    title: 'Mixtral of Experts',
    authors: 'Albert Q. Jiang et al. (Mistral AI)',
    year: '2024',
    url: 'https://arxiv.org/abs/2401.04088',
    note: 'Combines the modern RoPE + RMSNorm + GQA + SwiGLU backbone with Sparse Top-2 Mixture-of-Experts FFN layers.',
  },
];

export default function ModernLlmChapter() {
  const chapter = getChapterByRoute('/part-6/modern-llm')!;
  const spec = PRESET_SPECS['modern-moe'];

  const metrics = useMemo(() => evaluateModernBlock(spec), [spec]);
  const comparisonModels = useMemo(() => getComparisonModels(), []);

  return (
    <ChapterLayout
      chapter={chapter}
      dataNote="The 3D Modern LLM pipeline illustrates an end-to-end architectural simulation combining RoPE, RMSNorm, GQA + SWA, SwiGLU MoE, and Speculative Decoding. Landmark model specs are verified from official model cards and HuggingFace configs."
      /* ==================== SECTION 1: THE ORIGINAL DESIGN ==================== */
      originalDesign={
        <div className="max-w-3xl space-y-3 text-[15px] leading-7 text-slate-200">
          <p>
            Back in <strong className="text-white">Part I</strong>, we traced a complete token
            forward pass through <strong className="text-white">GPT-2 (2019)</strong>: Token
            Embedding + Learned Absolute Position Table, Pre-LayerNorm, Full Multi-Head Attention
            (MHA), and a 2-Matrix Dense GELU Feed-Forward Network.
          </p>
          <p className="max-w-3xl text-[15px] leading-7 text-slate-200">
            Remarkably, modern frontier LLMs still build on that{' '}
            <strong className="text-slate-200">exact same decoder-only Transformer skeleton</strong>.
            Rather than replacing the architecture from scratch, the field systematically upgraded
            its bottlenecks one module at a time.
          </p>
        </div>
      }
      /* ==================== SECTION 2: THE PROBLEM ==================== */
      theProblem={
        <div className="rounded-2xl border border-rose-500/30 bg-rose-950/15 p-5 space-y-4">
          <div>
            <div className="text-base font-bold text-white">
              Why the 2019 GPT-2 Recipe Hit Scaling Walls at Modern Contexts &amp; Sizes
            </div>
            <p className="max-w-3xl text-sm leading-relaxed text-slate-300 mt-1.5">
              Scaling GPT-2 from 124M parameters and 1,024 tokens to 70B+ parameters and 128K
              contexts exposed three compounding bottlenecks:
            </p>
          </div>

          <div className="grid gap-4 md:grid-cols-3 text-sm">
            <div className="rounded-xl border border-rose-500/30 bg-slate-950/80 p-4 space-y-1.5">
              <div className="font-mono text-xs font-bold uppercase text-rose-300">
                Context Wall
              </div>
              <div className="font-bold text-white">Hard Position Cap &amp; O(N²)</div>
              <p className="text-slate-300 leading-relaxed">
                Learned absolute tables could not extrapolate beyond training length, while full
                attention scaled quadratically with sequence length.
              </p>
            </div>

            <div className="rounded-xl border border-rose-500/30 bg-slate-950/80 p-4 space-y-1.5">
              <div className="font-mono text-xs font-bold uppercase text-rose-300">
                Memory Bandwidth Wall
              </div>
              <div className="font-bold text-white">MHA KV Cache Explosion</div>
              <p className="text-slate-300 leading-relaxed">
                Storing dedicated K/V heads for every Query head turned autoregressive decoding into
                a GPU memory-bandwidth bottleneck.
              </p>
            </div>

            <div className="rounded-xl border border-rose-500/30 bg-slate-950/80 p-4 space-y-1.5">
              <div className="font-mono text-xs font-bold uppercase text-rose-300">
                Compute &amp; Capacity Wall
              </div>
              <div className="font-bold text-white">Norm Overhead &amp; Dense FFNs</div>
              <p className="text-slate-300 leading-relaxed">
                Two-pass LayerNorm added unnecessary memory traffic, and dense 2-matrix GELU FFNs
                locked model knowledge directly to per-token compute.
              </p>
            </div>
          </div>
        </div>
      }
      /* ==================== SECTION 3: THE INNOVATION ==================== */
      theInnovation={
        <div className="space-y-4">
          <p className="max-w-3xl text-[15px] leading-7 text-slate-200">
            Putting Parts II–V together reveals the <strong className="text-white">Modern LLM Blueprint</strong>:
            each upgrade targets a different stage of the Transformer block, so they{' '}
            <strong className="text-emerald-300">compose cleanly without conflicting</strong>.
          </p>

          <ModernLlmDiffDiagram />

          <div className="grid gap-4 md:grid-cols-3 text-sm">
            <div className="rounded-xl border border-emerald-500/30 bg-emerald-950/15 p-4 space-y-1.5">
              <div className="font-mono text-xs font-bold uppercase text-emerald-300">
                Modular Upgrades
              </div>
              <div className="font-bold text-white">Independent Pieces That Stack</div>
              <p className="text-slate-300 leading-relaxed">
                RoPE rotates Q/K inside attention; GQA shares those K/V heads; RMSNorm simplifies
                normalization; SwiGLU + Sparse MoE upgrades the FFN. Each targets a different stage
                so they stack without conflict.
              </p>
            </div>

            <div className="rounded-xl border border-emerald-500/30 bg-emerald-950/15 p-4 space-y-1.5">
              <div className="font-mono text-xs font-bold uppercase text-emerald-300">
                Training + Serving
              </div>
              <div className="font-bold text-white">Designed for Real-World Speed</div>
              <p className="text-slate-300 leading-relaxed">
                Model choices like GQA and SWA directly shrink the runtime KV Cache, while
                Speculative Decoding speeds up text generation without touching the trained weights.
              </p>
            </div>

            <div className="rounded-xl border border-emerald-500/30 bg-emerald-950/15 p-4 space-y-1.5">
              <div className="font-mono text-xs font-bold uppercase text-emerald-300">
                Same Core Skeleton
              </div>
              <div className="font-bold text-white">Residual Stream Intact</div>
              <p className="text-slate-300 leading-relaxed">
                Underneath all these upgrades, the core assembly line carrying token vectors through
                Attention and FFN layers stays true to the GPT-2 intuition from Part I.
              </p>
            </div>
          </div>
        </div>
      }
      /* ==================== SECTION 4: INTERACTIVE EXPERIMENT ==================== */
      interactiveExperiment={
        <div className="space-y-5">
          <div className="rounded-2xl border border-slate-800 bg-slate-950/85 p-4 space-y-4">
            {/* 3D Modern Sparse MoE Transformer Block */}
            <ModernLlm3DCanvas spec={spec} />

            {/* Architecture Profile */}
            <div className="rounded-xl border border-indigo-500/35 bg-indigo-950/20 p-4 space-y-3 font-mono text-xs">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="font-sans text-xs font-bold text-white">
                  Modern Sparse MoE Block Profile (8B-Class Reference @ 32K Context)
                </span>
                <span className="rounded-full border border-emerald-400/45 bg-emerald-950/50 px-2.5 py-0.5 text-[11px] font-bold text-emerald-300">
                  {metrics.matchingFamily}
                </span>
              </div>

              <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
                <div className="rounded-lg border border-slate-800 bg-slate-950/80 p-3 space-y-1.5">
                  <div className="text-xs text-slate-400">KV Cache @ 32K (FP16)</div>
                  <div className="text-sm font-bold text-cyan-300">
                    {metrics.kvCacheGbAt32k.toFixed(1)} GB
                    <span className="ml-1.5 text-xs text-emerald-300">
                      ({metrics.kvCacheReduction}× smaller)
                    </span>
                  </div>
                  <div className="h-2 w-full rounded-full bg-slate-900 overflow-hidden">
                    <div
                      className="h-full rounded-full bg-cyan-400"
                      style={{
                        width: `${(metrics.kvCacheGbAt32k / metrics.baselineKvCacheGbAt32k) * 100}%`,
                      }}
                    />
                  </div>
                </div>

                <div className="rounded-lg border border-slate-800 bg-slate-950/80 p-3 space-y-1">
                  <div className="text-xs text-slate-400">Context Scaling</div>
                  <div className="text-sm font-bold text-amber-300">
                    {metrics.contextCapability}
                  </div>
                  <div className="text-xs text-slate-400">Relative Q·K rotation (RoPE)</div>
                </div>

                <div className="rounded-lg border border-slate-800 bg-slate-950/80 p-3 space-y-1">
                  <div className="text-xs text-slate-400">Norm Scans / Sub-layer</div>
                  <div className="text-sm font-bold text-sky-300">1 pass</div>
                  <div className="text-xs text-slate-400">RMS scale only (RMSNorm)</div>
                </div>

                <div className="rounded-lg border border-slate-800 bg-slate-950/80 p-3 space-y-1">
                  <div className="text-xs text-slate-400">FFN Structure</div>
                  <div className="text-sm font-bold text-pink-300">8× Capacity (25% Active)</div>
                  <div className="text-xs text-slate-400">Sparse SwiGLU MoE</div>
                </div>
              </div>
            </div>
          </div>

          {/* Verified Landmark Open-Weight LLM Comparison Table */}
          <div className="rounded-2xl border border-slate-800 bg-slate-950/85 p-4 space-y-3">
            <div className="flex items-center gap-1.5 text-xs font-bold text-white">
              <Layers className="h-3.5 w-3.5 text-sky-400" />
              <span>Landmark Open-Weight Architectures</span>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-left font-mono text-xs">
                <thead>
                  <tr className="border-b border-slate-800 text-xs uppercase text-slate-400">
                    <th className="py-2 pr-3">Model</th>
                    <th className="py-2 pr-3">Params (Active)</th>
                    <th className="py-2 pr-3">Position</th>
                    <th className="py-2 pr-3">Attention</th>
                    <th className="py-2 pr-3">Norm</th>
                    <th className="py-2 pr-3">FFN</th>
                    <th className="py-2">Context</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {comparisonModels.map((m) => {
                    const isGpt2 = m.id === 'gpt2-small';
                    return (
                      <tr
                        key={m.id}
                        className={isGpt2 ? 'bg-slate-900/50 text-slate-300' : 'text-slate-200'}
                      >
                        <td className="py-2 pr-3 font-bold text-white whitespace-nowrap">
                          {m.name}{' '}
                          <span className="text-xs font-normal text-slate-400">({m.year})</span>
                        </td>
                        <td className="py-2 pr-3 whitespace-nowrap">
                          {m.paramsTotal === m.paramsActive
                            ? m.paramsTotal
                            : `${m.paramsTotal} (${m.paramsActive})`}
                        </td>
                        <td className="py-2 pr-3 text-amber-300 whitespace-nowrap">
                          {m.positionEncoding}
                        </td>
                        <td className="py-2 pr-3 text-violet-300 whitespace-nowrap">
                          {m.attentionLabel}
                        </td>
                        <td className="py-2 pr-3 text-cyan-300 whitespace-nowrap">{m.normType}</td>
                        <td className="py-2 pr-3 text-pink-300 whitespace-nowrap">{m.ffnType}</td>
                        <td className="py-2 text-emerald-300 whitespace-nowrap">
                          {m.contextLabel}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

            <p className="border-t border-slate-800/80 pt-2.5 text-xs leading-relaxed text-slate-400">
              <strong className="text-slate-300">Frontier extensions beyond Parts I–V:</strong>{' '}
              <code className="font-mono text-amber-300/90">iRoPE / NoPE</code> interleaves
              position-free layers with RoPE for ultra-long contexts;{' '}
              <code className="font-mono text-violet-300/90">MLA</code> (Multi-Head Latent
              Attention) compresses KV caches into low-rank latent vectors;{' '}
              <code className="font-mono text-violet-300/90">DeltaNet</code> mixes linear
              state-space recurrence with GQA; and{' '}
              <code className="font-mono text-pink-300/90">GeGLU</code> swaps SwiGLU&apos;s SiLU
              gate for a GELU gate.
            </p>
          </div>
        </div>
      }
      references={MODERN_LLM_REFERENCES}
    />
  );
}
