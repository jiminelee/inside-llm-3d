import { useMemo, useState } from 'react';
import { AlertTriangle, Sliders } from 'lucide-react';
import { getChapterByRoute } from '../../app/curriculum';
import { ChapterLayout, ChapterReference } from '../../components/chapter/ChapterLayout';
import { MoePipelineDiagram } from '../../components/viz2d/MoePipelineDiagram';
import { Moe3DCanvas } from '../../components/viz3d/Moe3DCanvas';
import {
  computeMoeParams,
  computeSampleRouterLogits,
  MOE_SAMPLE_TOKENS,
  routeTokenTopK,
} from '../../engine/moe';

const MOE_REFERENCES: ChapterReference[] = [
  {
    title: 'Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer',
    authors: 'Noam Shazeer, Azalia Mirhoseini, Krzysztof Maziarz, et al.',
    year: '2017',
    url: 'https://arxiv.org/abs/1701.06538',
    note: 'Introduced sparse Top-K gating and load-balancing auxiliary losses.',
  },
  {
    title: 'Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity',
    authors: 'William Fedus, Barret Zoph, Noam Shazeer',
    year: '2022',
    url: 'https://arxiv.org/abs/2101.03961',
    note: 'Simplified routing to Top-1 expert per token and demonstrated massive scaling gains.',
  },
  {
    title: 'Mixtral of Experts',
    authors: 'Albert Q. Jiang, Alexandre Sablayrolles, Antoine Roux, et al.',
    year: '2024',
    url: 'https://arxiv.org/abs/2401.04088',
    note: 'Open-weight 8×7B MoE (46.7B total parameters, 12.9B active per token with Top-2 routing).',
  },
  {
    title: 'DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models',
    authors: 'Damai Dai, Chengqi Deng, Chenggang Zhao, et al.',
    year: '2024',
    url: 'https://arxiv.org/abs/2401.06066',
    note: 'Popularized fine-grained experts paired with always-active Shared Experts.',
  },
];

function formatParams(n: number): string {
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)}B`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)}M`;
  return `${(n / 1e3).toFixed(0)}K`;
}

export default function MoeChapter() {
  const chapter = getChapterByRoute('/part-4/moe')!;

  const [numExperts, setNumExperts] = useState(8);
  const [topK, setTopK] = useState(2);
  const [hasSharedExpert, setHasSharedExpert] = useState(false);
  const [selectedTokenIdx, setSelectedTokenIdx] = useState(1); // "python"

  const safeTopK = Math.min(topK, numExperts);

  const routings = useMemo(
    () =>
      MOE_SAMPLE_TOKENS.map((tok, idx) =>
        routeTokenTopK(idx, tok.label, computeSampleRouterLogits(idx, numExperts), safeTopK)
      ),
    [numExperts, safeTopK]
  );

  const activeRouting = routings[selectedTokenIdx] ?? routings[0];

  // Aggregate how many sample tokens route to each expert (Load Balancing visibility)
  const expertLoadCounts = useMemo(() => {
    const counts = Array.from({ length: numExperts }, () => 0);
    for (const r of routings) {
      for (const eIdx of r.selectedExperts) {
        if (eIdx >= 0 && eIdx < numExperts) counts[eIdx] += 1;
      }
    }
    return counts;
  }, [routings, numExperts]);
  const maxExpertLoad = Math.max(1, ...expertLoadCounts);
  const idealLoad = (routings.length * safeTopK) / numExperts;

  // Mixtral-scale per-layer SwiGLU FFN reference (d_model=4096, d_ff=14336)
  const paramBreakdown = useMemo(
    () =>
      computeMoeParams({
        dModel: 4096,
        dFfExpert: 14336,
        numExperts,
        topK: safeTopK,
        hasSharedExpert,
      }),
    [numExperts, safeTopK, hasSharedExpert]
  );

  const maxTotalScale = useMemo(
    () =>
      computeMoeParams({
        dModel: 4096,
        dFfExpert: 14336,
        numExperts: 16,
        topK: 4,
        hasSharedExpert: true,
      }).totalFfnParamsPerLayer,
    []
  );

  return (
    <ChapterLayout
      chapter={chapter}
      dataNote="Token routing uses a deterministic Algorithm Simulation to illustrate Top-K Softmax gating and load balancing. Parameter counts use exact Mixtral-scale SwiGLU FFN dimensions (d_model=4,096, d_ff=14,336 per expert)."
      /* ==================== SECTION 1: THE ORIGINAL DESIGN ==================== */
      originalDesign={
        <div className="max-w-3xl space-y-3 text-[15px] leading-7 text-slate-200">
          <p>
            In a standard <strong className="text-white">Dense Transformer</strong> (GPT-2, Llama
            3), every token in the sentence passes through the{' '}
            <strong className="text-pink-300">exact same Feed-Forward Network</strong>.
          </p>
          <p className="max-w-3xl text-[15px] leading-7 text-slate-200">
            Whether the token is a simple word like <code className="font-mono">&ldquo;the&rdquo;</code>{' '}
            or a specialized concept like <code className="font-mono">&ldquo;quantum&rdquo;</code>,{' '}
            <strong className="text-slate-200">100% of the FFN weights</strong> are loaded from
            memory and multiplied for every single token.
          </p>
        </div>
      }
      /* ==================== SECTION 2: THE PROBLEM ==================== */
      theProblem={
        <div className="rounded-2xl border border-rose-500/30 bg-rose-950/15 p-5 space-y-4">
          <div>
            <div className="text-base font-bold text-white">
              Model Capacity Is Locked Directly to Per-Token Compute
            </div>
            <p className="max-w-3xl text-sm leading-relaxed text-slate-300 mt-1.5">
              Scaling a dense LLM to hold more world knowledge creates an unavoidable compute wall:
            </p>
          </div>

          <div className="grid gap-4 md:grid-cols-3 text-sm">
            <div className="rounded-xl border border-rose-500/30 bg-slate-950/80 p-4 space-y-1.5">
              <div className="font-mono text-xs font-bold uppercase text-rose-300">
                Locked Scaling
              </div>
              <div className="font-bold text-white">10× Knowledge = 10× Compute</div>
              <p className="text-slate-300 leading-relaxed">
                Making a dense model 10× larger requires 10× more math (FLOPs) for every single
                token—even trivial punctuation or grammar words.
              </p>
            </div>

            <div className="rounded-xl border border-rose-500/30 bg-slate-950/80 p-4 space-y-1.5">
              <div className="font-mono text-xs font-bold uppercase text-rose-300">
                Training Cost Wall
              </div>
              <div className="font-bold text-white">Prohibitive Pretraining</div>
              <p className="text-slate-300 leading-relaxed">
                Training a 70B+ dense model over trillions of tokens demands orders of magnitude
                more GPU-hours than a sparse model with fewer active parameters.
              </p>
            </div>

            <div className="rounded-xl border border-rose-500/30 bg-slate-950/80 p-4 space-y-1.5">
              <div className="font-mono text-xs font-bold uppercase text-rose-300">
                No Specialization
              </div>
              <div className="font-bold text-white">One FFN Does Everything</div>
              <p className="text-slate-300 leading-relaxed">
                Code, math, multilingual text, and creative writing must all compete for capacity
                inside the exact same dense FFN matrices.
              </p>
            </div>
          </div>
        </div>
      }
      /* ==================== SECTION 3: THE INNOVATION ==================== */
      theInnovation={
        <div className="space-y-4">
          <p className="max-w-3xl text-[15px] leading-7 text-slate-200">
            <strong className="text-white">Mixture of Experts (MoE)</strong> replaces the single
            dense FFN with <code className="font-mono text-orange-300">E</code> parallel expert
            FFNs plus a tiny <strong className="text-amber-300">Router</strong>. For each token, the
            router scores all experts and activates only the{' '}
            <strong className="text-white">Top-K</strong>—decoupling{' '}
            <strong className="text-orange-300">total knowledge capacity</strong> from{' '}
            <strong className="text-emerald-300">per-token active FLOPs</strong>.
          </p>

          <MoePipelineDiagram />

          <div className="grid gap-4 md:grid-cols-3 text-sm">
            <div className="rounded-xl border border-emerald-500/30 bg-emerald-950/15 p-4 space-y-1.5">
              <div className="font-mono text-xs font-bold uppercase text-emerald-300">
                Total ≠ Active Params
              </div>
              <div className="font-bold text-white">Sparse Compute Scaling</div>
              <p className="text-slate-300 leading-relaxed">
                Hold 47B–671B total parameters for rich knowledge while activating only a small
                fraction (e.g., 13B or 37B) per token.
              </p>
            </div>

            <div className="rounded-xl border border-emerald-500/30 bg-emerald-950/15 p-4 space-y-1.5">
              <div className="font-mono text-xs font-bold uppercase text-emerald-300">
                Optional Shared Expert
              </div>
              <div className="font-bold text-white">Common + Specialized</div>
              <p className="text-slate-300 leading-relaxed">
                Architectures like DeepSeekMoE keep 1+ always-on Shared Experts for universal
                syntax while routed experts specialize cleanly.
              </p>
            </div>

            <div className="rounded-xl border border-amber-500/30 bg-amber-950/15 p-4 space-y-1.5">
              <div className="font-mono text-xs font-bold uppercase text-amber-300">
                System Reality Check
              </div>
              <div className="font-bold text-white">Sparse ≠ Always Faster</div>
              <p className="text-slate-300 leading-relaxed">
                Every expert still has to sit in GPU memory (VRAM), and shuffling tokens to
                different experts across GPUs (All-to-All communication) adds overhead—so fewer FLOPs
                don&apos;t translate 1:1 into faster latency.
              </p>
            </div>
          </div>
        </div>
      }
      /* ==================== SECTION 4: INTERACTIVE EXPERIMENT ==================== */
      interactiveExperiment={
        <div className="space-y-5">
          <div className="rounded-2xl border border-slate-800 bg-slate-950/85 p-4 space-y-4">
            {/* Controls Header */}
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800/80 pb-3">
              <span className="text-xs font-bold text-white flex items-center gap-1.5">
                <Sliders className="h-3.5 w-3.5 text-orange-400" />
                Sparse MoE Routing &amp; Load Balancing Lab
              </span>

              <div className="flex flex-wrap items-center gap-2 font-mono text-xs">
                <div className="flex items-center gap-1">
                  <span className="text-slate-400 text-[11px]">Experts:</span>
                  {[4, 8, 16].map((e) => (
                    <button
                      key={e}
                      type="button"
                      onClick={() => setNumExperts(e)}
                      className={`rounded border px-2 py-0.5 ${
                        numExperts === e
                          ? 'border-orange-400 bg-orange-500/20 text-white font-bold'
                          : 'border-slate-800 bg-slate-900 text-slate-400'
                      }`}
                    >
                      {e}
                    </button>
                  ))}
                </div>

                <div className="flex items-center gap-1">
                  <span className="text-slate-400 text-[11px]">Top-K:</span>
                  {[1, 2, 4].map((k) => (
                    <button
                      key={k}
                      type="button"
                      disabled={k > numExperts}
                      onClick={() => setTopK(k)}
                      className={`rounded border px-2 py-0.5 disabled:opacity-35 ${
                        safeTopK === k
                          ? 'border-amber-400 bg-amber-500/20 text-white font-bold'
                          : 'border-slate-800 bg-slate-900 text-slate-400'
                      }`}
                    >
                      K={k}
                    </button>
                  ))}
                </div>

                <button
                  type="button"
                  onClick={() => setHasSharedExpert((s) => !s)}
                  className={`rounded border px-2.5 py-0.5 text-[11px] transition-colors ${
                    hasSharedExpert
                      ? 'border-emerald-400 bg-emerald-500/20 text-emerald-200 font-bold'
                      : 'border-slate-800 bg-slate-900 text-slate-400 hover:text-slate-200'
                  }`}
                >
                  {hasSharedExpert ? 'Shared Expert: ON' : '+ Shared Expert'}
                </button>
              </div>
            </div>

            {/* Guided 1-line starter prompt */}
            <div className="rounded-xl border border-amber-500/30 bg-amber-950/15 px-3 py-2 text-xs leading-relaxed text-amber-100/90">
              <strong className="font-mono text-amber-300 mr-1.5">Try this first:</strong>
              Click different tokens below (like <code className="font-mono text-sky-300">python</code>{' '}
              vs. <code className="font-mono text-sky-300">quantum</code>), then toggle{' '}
              <strong className="text-white">Top-K</strong> or{' '}
              <strong className="text-emerald-300">+ Shared Expert</strong> to see how active
              compute stays a fraction of total weights.
            </div>

            {/* Token Picker */}
            <div className="flex flex-wrap items-center gap-1.5">
              <span className="text-xs font-mono text-slate-400 mr-1">Route Token:</span>
              {MOE_SAMPLE_TOKENS.map((tok, idx) => (
                <button
                  key={tok.label}
                  type="button"
                  onClick={() => setSelectedTokenIdx(idx)}
                  className={`rounded-md border px-2.5 py-1 font-mono text-xs transition-colors ${
                    idx === selectedTokenIdx
                      ? 'border-sky-400 bg-sky-500/25 text-white font-bold'
                      : 'border-slate-800 bg-slate-900 text-slate-300 hover:border-slate-700'
                  }`}
                >
                  {tok.label}
                </button>
              ))}
            </div>

            {/* 3D Routing Canvas */}
            <Moe3DCanvas
              routings={routings}
              numExperts={numExperts}
              selectedTokenIdx={selectedTokenIdx}
              hasSharedExpert={hasSharedExpert}
              onSelectToken={setSelectedTokenIdx}
            />

            {/* Featured Full-Width Total vs. Active Parameters Card */}
            <div className="rounded-2xl border border-indigo-500/40 bg-indigo-950/20 p-5 space-y-4 font-mono">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <div className="font-sans text-sm font-bold text-white">
                    Total vs. Active FFN Parameters (per Layer · Mixtral 4096D Scale)
                  </div>
                  <div className="font-sans text-xs text-slate-300 mt-0.5">
                    MoE scales knowledge capacity via Total Weights while keeping per-token compute
                    bounded to only Top-K Active Weights.
                  </div>
                </div>
                <div className="flex items-center gap-2">
                  <span className="rounded-xl border border-emerald-400/50 bg-emerald-950/50 px-3 py-1.5 text-sm font-bold text-emerald-300">
                    {(paramBreakdown.activeFraction * 100).toFixed(1)}% Active / Token
                  </span>
                </div>
              </div>

              <div className="grid gap-4 md:grid-cols-2">
                <div className="rounded-xl border border-orange-500/30 bg-slate-950/85 p-4 space-y-2">
                  <div className="flex items-baseline justify-between">
                    <span className="text-xs text-orange-300 font-semibold">
                      Total FFN Weights (Loaded in VRAM)
                    </span>
                    <span className="text-xl font-extrabold text-white">
                      {formatParams(paramBreakdown.totalFfnParamsPerLayer)}
                    </span>
                  </div>
                  <div className="h-4 w-full rounded-full bg-slate-900 overflow-hidden">
                    <div
                      className="h-full rounded-full bg-orange-400 transition-all duration-200"
                      style={{
                        width: `${Math.max(4, (paramBreakdown.totalFfnParamsPerLayer / maxTotalScale) * 100)}%`,
                      }}
                    />
                  </div>
                  <div className="text-xs text-slate-400">
                    {numExperts} routed experts{hasSharedExpert ? ' + 1 shared expert' : ''}
                  </div>
                </div>

                <div className="rounded-xl border border-emerald-500/35 bg-slate-950/85 p-4 space-y-2">
                  <div className="flex items-baseline justify-between">
                    <span className="text-xs text-emerald-300 font-semibold">
                      Active FFN Weights (Computed / Token)
                    </span>
                    <span className="text-xl font-extrabold text-emerald-300">
                      {formatParams(paramBreakdown.activeFfnParamsPerLayer)}
                    </span>
                  </div>
                  <div className="h-4 w-full rounded-full bg-slate-900 overflow-hidden">
                    <div
                      className="h-full rounded-full bg-emerald-400 transition-all duration-200"
                      style={{
                        width: `${Math.max(4, (paramBreakdown.activeFfnParamsPerLayer / maxTotalScale) * 100)}%`,
                      }}
                    />
                  </div>
                  <div className="text-xs text-slate-400">
                    Only Top-{safeTopK}
                    {hasSharedExpert ? ' + 1 shared' : ''} executed per token
                  </div>
                </div>
              </div>

              <div className="flex items-start gap-1.5 text-xs font-sans text-slate-300 leading-relaxed border-t border-slate-800/80 pt-3">
                <AlertTriangle className="h-3.5 w-3.5 shrink-0 text-amber-400 mt-0.5" />
                <span>
                  Fewer active calculations don&apos;t guarantee proportional speedups: all{' '}
                  <strong className="text-slate-200">
                    {formatParams(paramBreakdown.totalFfnParamsPerLayer)}
                  </strong>{' '}
                  weights must still live in GPU memory, and shuffling tokens to experts across GPUs
                  (All-to-All dispatch) adds communication overhead.
                </span>
              </div>
            </div>

            {/* Router Softmax Scores + Batch Expert Load Distribution */}
            <div className="grid gap-4 lg:grid-cols-2">
              <div className="rounded-xl border border-slate-800 bg-slate-950/85 p-4 space-y-2.5 font-mono text-xs">
                <div className="flex items-center justify-between">
                  <span className="font-sans text-xs font-bold text-white">
                    Router Softmax for &ldquo;{activeRouting.tokenLabel}&rdquo;
                  </span>
                  <span className="text-xs text-amber-300">
                    Selected: {activeRouting.selectedExperts.map((e) => `E${e}`).join(', ')}
                  </span>
                </div>

                <div className="grid gap-x-4 gap-y-1.5 sm:grid-cols-2">
                  {activeRouting.probs.map((p, eIdx) => {
                    const isPicked = activeRouting.selectedExperts.includes(eIdx);
                    return (
                      <div key={eIdx} className="flex items-center gap-2 text-xs">
                        <span
                          className={`w-7 ${
                            isPicked ? 'text-orange-300 font-bold' : 'text-slate-400'
                          }`}
                        >
                          E{eIdx}
                        </span>
                        <div className="flex-1 h-2.5 rounded-full bg-slate-900 overflow-hidden">
                          <div
                            className="h-full rounded-full transition-all duration-150"
                            style={{
                              width: `${Math.max(2, p * 100)}%`,
                              backgroundColor: isPicked ? '#fb923c' : '#334155',
                            }}
                          />
                        </div>
                        <span
                          className={`w-11 text-right ${isPicked ? 'text-white font-bold' : 'text-slate-400'}`}
                        >
                          {(p * 100).toFixed(1)}%
                        </span>
                      </div>
                    );
                  })}
                </div>
              </div>

              <div className="rounded-xl border border-slate-800 bg-slate-950/85 p-4 space-y-2.5 font-mono text-xs">
                <div className="flex items-center justify-between gap-2">
                  <span className="font-sans text-xs font-bold text-white">
                    Batch Expert Load ({routings.length} Tokens × Top-{safeTopK})
                  </span>
                  <span className="text-[11px] text-slate-400">
                    Ideal ≈ {idealLoad.toFixed(1)} tok/expert
                  </span>
                </div>

                <div className="grid gap-x-4 gap-y-1.5 sm:grid-cols-2">
                  {expertLoadCounts.map((count, eIdx) => {
                    const isHot = count > idealLoad * 1.4 && count >= 2;
                    const isIdle = count === 0;
                    return (
                      <div key={`load-${eIdx}`} className="flex items-center gap-2 text-xs">
                        <span
                          className={`w-7 ${
                            isHot
                              ? 'text-amber-300 font-bold'
                              : isIdle
                                ? 'text-slate-500'
                                : 'text-slate-300'
                          }`}
                        >
                          E{eIdx}
                        </span>
                        <div className="flex-1 h-2.5 rounded-full bg-slate-900 overflow-hidden">
                          <div
                            className="h-full rounded-full transition-all duration-150"
                            style={{
                              width: count === 0 ? '2%' : `${(count / maxExpertLoad) * 100}%`,
                              backgroundColor: isHot
                                ? '#fbbf24'
                                : isIdle
                                  ? '#1e293b'
                                  : '#38bdf8',
                            }}
                          />
                        </div>
                        <span
                          className={`w-10 text-right ${
                            isHot
                              ? 'text-amber-300 font-bold'
                              : isIdle
                                ? 'text-slate-500'
                                : 'text-slate-200'
                          }`}
                        >
                          {count} tok
                        </span>
                      </div>
                    );
                  })}
                </div>
              </div>
            </div>
          </div>
        </div>
      }
      references={MOE_REFERENCES}
    />
  );
}
