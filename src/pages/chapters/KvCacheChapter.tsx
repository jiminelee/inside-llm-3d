import { useEffect, useMemo, useState } from 'react';
import { CheckCircle2, Layers, Pause, Play, RotateCcw, SkipBack, SkipForward } from 'lucide-react';
import { getChapterByRoute } from '../../app/curriculum';
import { ChapterLayout, ChapterReference } from '../../components/chapter/ChapterLayout';
import { KvCachePipelineDiagram } from '../../components/viz2d/KvCachePipelineDiagram';
import { KvCache3DCanvas } from '../../components/viz3d/KvCache3DCanvas';
import { fetchPromptBundle } from '../../data/dataLoader';
import { simulateKvCacheGeneration, verifyKvCacheAttentionParity } from '../../engine/kvCache';
import { PromptBundle } from '../../types/transformer';

const KV_CACHE_REFERENCES: ChapterReference[] = [
  {
    title: 'Efficiently Scaling Transformer Inference',
    authors: 'Reiner Pope, Sholto Douglas, Aakanksha Chowdhery, et al.',
    year: '2023',
    url: 'https://arxiv.org/abs/2211.05102',
    note: 'Comprehensive analysis of KV cache memory, latency, and roofline trade-offs in LLM serving.',
  },
  {
    title: 'Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM)',
    authors: 'Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, et al.',
    year: '2023',
    url: 'https://arxiv.org/abs/2309.06180',
    note: 'Shows how paging eliminates KV cache fragmentation without altering model attention math.',
  },
];

function formatCount(n: number): string {
  if (n >= 1e6) return `${(n / 1e6).toFixed(2)}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)}K`;
  return String(Math.round(n));
}

export default function KvCacheChapter() {
  const chapter = getChapterByRoute('/part-5/kv-cache')!;

  const [gpt2Bundle, setGpt2Bundle] = useState<PromptBundle | null>(null);
  const [stepIdx, setStepIdx] = useState(0); // Start cleanly at Step 1 (Prefill)
  const [isPlaying, setIsPlaying] = useState(false);

  // Section 4b: Cumulative compute & KV memory scaling sliders
  const [promptLen, setPromptLen] = useState(512);
  const [genTokens, setGenTokens] = useState(512);

  useEffect(() => {
    let cancelled = false;
    fetchPromptBundle('fact-recall')
      .then((b) => {
        if (!cancelled) setGpt2Bundle(b);
      })
      .catch(() => {
        // Fallback handled gracefully with default tokens
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const totalSteps = gpt2Bundle?.steps.length ?? 5;
  const safeStepIdx = Math.min(stepIdx, totalSteps - 1);

  useEffect(() => {
    if (!isPlaying) return;
    const id = window.setInterval(() => {
      setStepIdx((prev) => {
        if (prev >= totalSteps - 1) {
          setIsPlaying(false);
          return prev;
        }
        return prev + 1;
      });
    }, 1400);
    return () => window.clearInterval(id);
  }, [isPlaying, totalSteps]);

  const currentStepData = gpt2Bundle?.steps[safeStepIdx] ?? null;
  const displayTokens = useMemo(() => {
    if (currentStepData) {
      return currentStepData.tokens.map((t) => t.visibleToken);
    }
    const base = ['The', 'Eiffel', 'Tower', 'is', 'in', 'the', 'city', 'of'];
    const gen = ['Paris', ',', 'France', '.'];
    return [...base, ...gen.slice(0, safeStepIdx)];
  }, [currentStepData, safeStepIdx]);

  // Real GPT-2 parity check on Layer 10 Head 0 Q/K/V slices
  const parityCheck = useMemo(() => {
    const layer = currentStepData?.layers[10];
    if (!layer) return null;
    return verifyKvCacheAttentionParity(layer.qSlice[0], layer.kSlice[0], layer.vSlice[0]);
  }, [currentStepData]);

  // Cumulative compute & KV cache memory (GPT-2 Small: 12L, 12H, d_head=64, FP16)
  const sim = useMemo(
    () =>
      simulateKvCacheGeneration({
        promptLen,
        genTokens,
        nLayers: 12,
        nKvHeads: 12,
        dHead: 64,
        bytesPerElem: 2,
      }),
    [promptLen, genTokens]
  );

  // Fixed max baseline (2048 prompt + 2048 generated) so both bars react visibly
  const maxScale = useMemo(
    () =>
      simulateKvCacheGeneration({
        promptLen: 2048,
        genTokens: 2048,
        nLayers: 12,
        nKvHeads: 12,
        dHead: 64,
        bytesPerElem: 2,
      }),
    []
  );

  return (
    <ChapterLayout
      chapter={chapter}
      dataNote="Step-by-step tokens and attention parity verification use real GPT-2 Small (124M) Q/K/V activations (Layer 10, Head 0). Cumulative FLOPs and KV cache memory projections use exact GPT-2 Small (12L, 12H, d_head=64, FP16) theoretical models."
      /* ==================== SECTION 1: THE ORIGINAL DESIGN ==================== */
      originalDesign={
        <div className="max-w-3xl space-y-3 text-[15px] leading-7 text-slate-200">
          <p>
            Autoregressive decoding generates text{' '}
            <strong className="text-white">one token at a time</strong>: append the newly
            predicted token to the prompt, run a forward pass, and predict the next token.
          </p>
          <p className="max-w-3xl text-[15px] leading-7 text-slate-200">
            In the naive (uncached) loop, every single step feeds the{' '}
            <strong className="text-slate-200">entire growing sequence</strong> back through every
            Transformer layer—recomputing <code className="font-mono">Q, K, V</code> for all
            previous tokens from scratch.
          </p>
        </div>
      }
      /* ==================== SECTION 2: THE PROBLEM ==================== */
      theProblem={
        <div className="rounded-2xl border border-rose-500/30 bg-rose-950/15 p-5 space-y-4">
          <div>
            <div className="text-base font-bold text-white">
              Massive Redundant Work on Every Generated Token
            </div>
            <p className="max-w-3xl text-sm leading-relaxed text-slate-300 mt-1.5">
              Because causal attention never lets past tokens see future tokens, a past token&apos;s
              Key (<code className="font-mono">K</code>) and Value (<code className="font-mono">V</code>)
              vectors <strong className="text-white">never change</strong> once computed—yet naive
              decoding throws them away every step:
            </p>
          </div>

          <div className="grid gap-4 md:grid-cols-3 text-sm">
            <div className="rounded-xl border border-rose-500/30 bg-slate-950/80 p-4 space-y-1.5">
              <div className="font-mono text-xs font-bold uppercase text-rose-300">
                O(N²) Total Work
              </div>
              <div className="font-bold text-white">Quadratic Generation Cost</div>
              <p className="text-slate-300 leading-relaxed">
                Generating 1,000 tokens recomputes the prefix 1,000 times—doing ~500,000+ redundant
                token passes instead of 1,000.
              </p>
            </div>

            <div className="rounded-xl border border-rose-500/30 bg-slate-950/80 p-4 space-y-1.5">
              <div className="font-mono text-xs font-bold uppercase text-rose-300">
                Identical Results
              </div>
              <div className="font-bold text-white">Zero New Information</div>
              <p className="text-slate-300 leading-relaxed">
                Recomputing <code className="font-mono">K[0..t−1]</code> and{' '}
                <code className="font-mono">V[0..t−1]</code> produces the exact same numbers over
                and over again.
              </p>
            </div>

            <div className="rounded-xl border border-rose-500/30 bg-slate-950/80 p-4 space-y-1.5">
              <div className="font-mono text-xs font-bold uppercase text-rose-300">
                Slowing Output
              </div>
              <div className="font-bold text-white">Latency Grows Every Word</div>
              <p className="text-slate-300 leading-relaxed">
                Without caching, each newly generated word takes noticeably longer than the previous
                one as the prompt grows.
              </p>
            </div>
          </div>
        </div>
      }
      /* ==================== SECTION 3: THE INNOVATION ==================== */
      theInnovation={
        <div className="space-y-4">
          <p className="max-w-3xl text-[15px] leading-7 text-slate-200">
            <strong className="text-white">KV Caching</strong> stores each token&apos;s{' '}
            <code className="font-mono text-cyan-300">K</code> and{' '}
            <code className="font-mono text-emerald-300">V</code> tensors in GPU memory as they are
            computed. On every subsequent decode step, the model computes{' '}
            <code className="font-mono text-amber-300">Q, K, V</code> for{' '}
            <strong className="text-white">only the single newest token</strong> and appends its K/V
            to the cache.
          </p>

          <KvCachePipelineDiagram />

          <div className="grid gap-4 md:grid-cols-3 text-sm">
            <div className="rounded-xl border border-emerald-500/30 bg-emerald-950/15 p-4 space-y-1.5">
              <div className="font-mono text-xs font-bold uppercase text-emerald-300">
                100% Lossless
              </div>
              <div className="font-bold text-white">Identical Output Scores</div>
              <p className="text-slate-300 leading-relaxed">
                KV Caching doesn&apos;t change a single weight or approximation—it produces the
                mathematically identical next-token probabilities (and works even on GPT-2).
              </p>
            </div>

            <div className="rounded-xl border border-emerald-500/30 bg-emerald-950/15 p-4 space-y-1.5">
              <div className="font-mono text-xs font-bold uppercase text-emerald-300">
                O(N²) → O(N) Work
              </div>
              <div className="font-bold text-white">Orders of Magnitude Less Math</div>
              <p className="text-slate-300 leading-relaxed">
                Each decode step computes Q, K, V for just 1 new token instead of the entire history,
                making long responses dramatically faster.
              </p>
            </div>

            <div className="rounded-xl border border-amber-500/30 bg-amber-950/15 p-4 space-y-1.5">
              <div className="font-mono text-xs font-bold uppercase text-amber-300">
                Memory Trade-off
              </div>
              <div className="font-bold text-white">Cache Grows Linearly</div>
              <p className="text-slate-300 leading-relaxed">
                We trade GPU VRAM for speed—which is directly why GQA (Chapter 3.1) and SWA
                (Chapter 2.2) were invented to shrink KV cache size!
              </p>
            </div>
          </div>
        </div>
      }
      /* ==================== SECTION 4: INTERACTIVE EXPERIMENT ==================== */
      interactiveExperiment={
        <div className="space-y-6">
          {/* Part A: Step-by-Step 3D Side-by-Side Comparison on GPT-2 Fact Recall */}
          <div className="rounded-2xl border border-slate-800 bg-slate-950/85 p-4 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800/80 pb-3">
              <div>
                <div className="text-xs font-bold text-white">
                  Autoregressive Step Explorer (GPT-2: &ldquo;The Eiffel Tower is located in the
                  city of…&rdquo;)
                </div>
                <div className="text-xs font-mono text-slate-400 mt-0.5">
                  Step {safeStepIdx + 1} / {totalSteps} · Sequence Length = {displayTokens.length}{' '}
                  tokens
                  {currentStepData && (
                    <>
                      {' '}
                      → Next:{' '}
                      <strong className="text-emerald-300">
                        {currentStepData.chosenToken.visibleToken}
                      </strong>
                    </>
                  )}
                </div>
              </div>

              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  onClick={() => {
                    setIsPlaying(false);
                    setStepIdx((s) => Math.max(0, s - 1));
                  }}
                  disabled={safeStepIdx <= 0}
                  className="flex h-8 w-8 items-center justify-center rounded-lg border border-slate-800 bg-slate-900 text-slate-200 disabled:opacity-40"
                  aria-label="Previous step"
                >
                  <SkipBack className="h-3.5 w-3.5" />
                </button>
                <button
                  type="button"
                  onClick={() => {
                    if (safeStepIdx >= totalSteps - 1) setStepIdx(0);
                    setIsPlaying((p) => !p);
                  }}
                  className="inline-flex h-8 items-center gap-1.5 rounded-lg bg-indigo-600 px-3 text-xs font-bold text-white hover:bg-indigo-500"
                >
                  {isPlaying ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
                  <span>{isPlaying ? 'Pause' : 'Play Steps'}</span>
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setIsPlaying(false);
                    setStepIdx((s) => Math.min(totalSteps - 1, s + 1));
                  }}
                  disabled={safeStepIdx >= totalSteps - 1}
                  className="flex h-8 w-8 items-center justify-center rounded-lg border border-slate-800 bg-slate-900 text-slate-200 disabled:opacity-40"
                  aria-label="Next step"
                >
                  <SkipForward className="h-3.5 w-3.5" />
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setIsPlaying(false);
                    setStepIdx(0);
                  }}
                  className="flex h-8 w-8 items-center justify-center rounded-lg border border-slate-800 bg-slate-900 text-slate-300"
                  aria-label="Reset steps"
                >
                  <RotateCcw className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>

            {/* Guided 1-line starter prompt */}
            <div className="rounded-xl border border-amber-500/30 bg-amber-950/15 px-3 py-2 text-xs leading-relaxed text-amber-100/90">
              <strong className="font-mono text-amber-300 mr-1.5">Try this first:</strong>
              Click <strong className="text-white">Play Steps</strong> (or Next Step) — watch the
              left side flash and recompute every past token from scratch while the right side
              freezes cached cyan K/V slots and computes only the single new amber token.
            </div>

            {/* Side-by-Side 3D Canvases */}
            <div className="grid gap-4 lg:grid-cols-2">
              <div className="rounded-xl border border-rose-500/30 bg-rose-950/10 p-3 space-y-2">
                <div className="flex justify-between font-mono text-xs">
                  <span className="text-rose-300 font-bold">Without KV Cache</span>
                  <span className="text-slate-400">All Q, K, V recomputed</span>
                </div>
                <KvCache3DCanvas
                  tokens={displayTokens}
                  mode="no-cache"
                  isPrefillStep={safeStepIdx === 0}
                  stepTrigger={safeStepIdx}
                />
              </div>

              <div className="rounded-xl border border-emerald-500/30 bg-emerald-950/10 p-3 space-y-2">
                <div className="flex justify-between font-mono text-xs">
                  <span className="text-emerald-300 font-bold">With KV Cache</span>
                  <span className="text-cyan-300">Reuse Cyan · Compute Amber</span>
                </div>
                <KvCache3DCanvas
                  tokens={displayTokens}
                  mode="with-cache"
                  isPrefillStep={safeStepIdx === 0}
                  stepTrigger={safeStepIdx}
                />
              </div>
            </div>

            {/* Live Parity Verification Strip */}
            {parityCheck && (
              <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-emerald-500/30 bg-emerald-950/15 px-3.5 py-2 text-xs">
                <div className="flex items-center gap-2 text-emerald-200 font-semibold">
                  <CheckCircle2 className="h-4 w-4 text-emerald-400" />
                  <span>GPT-2 Attention Output Parity Verified (Layer 10, Head 0)</span>
                </div>
                <span className="font-mono text-xs text-emerald-300">
                  Diff vs. uncached: {parityCheck.maxAbsDiff.toExponential(2)} (mathematically identical)
                </span>
              </div>
            )}
          </div>

          {/* Part B: Cumulative Compute Savings & KV Cache Growth Calculator */}
          <div className="rounded-2xl border border-indigo-500/30 bg-indigo-950/15 p-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <div className="flex items-center gap-1.5 text-sm font-bold text-white">
                  <Layers className="h-4 w-4 text-indigo-400" />
                  <span>Cumulative Token Projections &amp; KV Cache Memory (GPT-2 12L, FP16)</span>
                </div>
                <p className="text-xs text-slate-300 mt-0.5">
                  Drag Prompt Length and Generated Tokens to watch uncached compute explode while
                  cached compute stays linear—and KV cache memory grows with total tokens.
                </p>
              </div>
              <div className="rounded-xl border border-emerald-400/40 bg-emerald-950/40 px-3 py-1.5 text-right font-mono">
                <div className="text-xs text-emerald-300">Projection Savings</div>
                <div className="text-base font-bold text-white">
                  {sim.computeSpeedupRatio.toFixed(1)}× fewer passes
                </div>
              </div>
            </div>

            <div className="grid gap-4 sm:grid-cols-2">
              <label className="space-y-1.5 text-xs">
                <div className="flex justify-between font-mono">
                  <span className="text-slate-300">Initial Prompt Length</span>
                  <span className="font-bold text-white">{promptLen} tokens</span>
                </div>
                <input
                  type="range"
                  min={64}
                  max={2048}
                  step={64}
                  value={promptLen}
                  onChange={(e) => setPromptLen(Number(e.target.value))}
                  className="w-full accent-sky-400"
                />
              </label>

              <label className="space-y-1.5 text-xs">
                <div className="flex justify-between font-mono">
                  <span className="text-amber-300">Generated Tokens</span>
                  <span className="font-bold text-white">{genTokens} tokens</span>
                </div>
                <input
                  type="range"
                  min={32}
                  max={2048}
                  step={32}
                  value={genTokens}
                  onChange={(e) => setGenTokens(Number(e.target.value))}
                  className="w-full accent-amber-400"
                />
              </label>
            </div>

            {/* Fixed-Scale Visual Bars */}
            <div className="grid gap-4 sm:grid-cols-2 font-mono text-xs">
              <div className="rounded-xl border border-slate-800 bg-slate-950/85 p-4 space-y-3">
                <div className="flex items-center justify-between">
                  <span className="font-sans text-xs font-bold text-white">
                    Cumulative Token Projections
                  </span>
                  <span className="text-emerald-300 font-bold">
                    {sim.computeSpeedupRatio.toFixed(1)}× less
                  </span>
                </div>
                <div className="space-y-2">
                  <div className="space-y-1">
                    <div className="flex justify-between text-[11px]">
                      <span className="text-rose-300">Without KV Cache</span>
                      <span className="font-bold text-rose-200">
                        {formatCount(sim.totalTokensNoCache)}
                      </span>
                    </div>
                    <div className="h-3 w-full rounded-full bg-slate-900 overflow-hidden">
                      <div
                        className="h-full rounded-full bg-rose-500/80 transition-all duration-200"
                        style={{
                          width: `${Math.max(2, (sim.totalTokensNoCache / maxScale.totalTokensNoCache) * 100)}%`,
                        }}
                      />
                    </div>
                  </div>
                  <div className="space-y-1">
                    <div className="flex justify-between text-[11px]">
                      <span className="text-emerald-300">With KV Cache</span>
                      <span className="font-bold text-emerald-200">
                        {formatCount(sim.totalTokensWithCache)}
                      </span>
                    </div>
                    <div className="h-3 w-full rounded-full bg-slate-900 overflow-hidden">
                      <div
                        className="h-full rounded-full bg-emerald-400 transition-all duration-200"
                        style={{
                          width: `${Math.max(2, (sim.totalTokensWithCache / maxScale.totalTokensNoCache) * 100)}%`,
                        }}
                      />
                    </div>
                  </div>
                </div>
              </div>

              <div className="rounded-xl border border-slate-800 bg-slate-950/85 p-4 space-y-3 flex flex-col justify-center">
                <div className="flex items-center justify-between">
                  <span className="font-sans text-xs font-bold text-white">
                    KV Cache Memory Footprint
                  </span>
                  <span className="text-cyan-300 font-bold">
                    {sim.finalKvCacheMB.toFixed(1)} MB
                  </span>
                </div>
                <div className="h-3.5 w-full rounded-full bg-slate-900 overflow-hidden">
                  <div
                    className="h-full rounded-full bg-cyan-400 transition-all duration-200"
                    style={{
                      width: `${Math.max(3, (sim.finalKvCacheMB / maxScale.finalKvCacheMB) * 100)}%`,
                    }}
                  />
                </div>
                <div className="text-xs font-sans text-slate-400">
                  Stores K and V for all {(promptLen + genTokens - 1).toLocaleString()} tokens across
                  12 layers (GPT-2 Small FP16).
                </div>
              </div>
            </div>
          </div>
        </div>
      }
      references={KV_CACHE_REFERENCES}
    />
  );
}
