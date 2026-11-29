import { useEffect, useMemo, useState } from 'react';
import { Layers, Sliders } from 'lucide-react';
import { getChapterByRoute } from '../../app/curriculum';
import { RouteLink } from '../../app/router';
import { BeforeAfterCompare } from '../../components/chapter/BeforeAfterCompare';
import { ChapterLayout, ChapterReference } from '../../components/chapter/ChapterLayout';
import { SwaAttentionMatrix } from '../../components/viz2d/SwaAttentionMatrix';
import { SwaReceptiveFieldDiagram } from '../../components/viz2d/SwaReceptiveFieldDiagram';
import { Swa3DCanvas } from '../../components/viz3d/Swa3DCanvas';
import { fetchPromptBundle } from '../../data/dataLoader';
import {
  computeHybridKvCacheMB,
  computeSwaStats,
  recomputeWindowedAttentionWeights,
} from '../../engine/swa';
import { PromptBundle } from '../../types/transformer';

const SWA_REFERENCES: ChapterReference[] = [
  {
    title: 'Longformer: The Long-Document Transformer',
    authors: 'Iz Beltagy, Matthew E. Peters, Arman Cohan',
    year: '2020',
    url: 'https://arxiv.org/abs/2004.05150',
    note: 'Introduced sliding window + task-motivated global attention for O(N) sequence scaling.',
  },
  {
    title: 'Mistral 7B',
    authors: 'Albert Q. Jiang, Alexandre Sablayrolles, Arthur Mensch, et al.',
    year: '2023',
    url: 'https://arxiv.org/abs/2310.06825',
    note: 'Combined Sliding Window Attention (W=4096) with rolling KV cache and GQA.',
  },
  {
    title: 'Gemma 2: Improving Open Language Models at a Practical Size',
    authors: 'Gemma Team, Google DeepMind',
    year: '2024',
    url: 'https://arxiv.org/abs/2408.00118',
    note: 'Alternates local sliding-window attention (W=4096) and global attention (8192) every other layer.',
  },
  {
    title: 'Generating Long Sequences with Sparse Transformers',
    authors: 'Rewon Child, Scott Gray, Alec Radford, Ilya Sutskever',
    year: '2019',
    url: 'https://arxiv.org/abs/1904.10509',
    note: 'Early exploration of factorized local + strided sparse attention patterns.',
  },
];

function formatLargeCount(val: number): string {
  if (val >= 1e9) return `${(val / 1e9).toFixed(2)}B`;
  if (val >= 1e6) return `${(val / 1e6).toFixed(1)}M`;
  if (val >= 1e3) return `${(val / 1e3).toFixed(1)}K`;
  return String(Math.round(val));
}

export default function SwaChapter() {
  const chapter = getChapterByRoute('/part-2/swa')!;

  const [gpt2Bundle, setGpt2Bundle] = useState<PromptBundle | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);

  // Section 2: Full Attention quadratic scaling explorer (before introducing SWA)
  const [scaleSeqLen, setScaleSeqLen] = useState(32768);

  // Section 3: Multi-layer receptive field diagram (Pure SWA)
  const [diagWindow, setDiagWindow] = useState(3);
  const [diagLayers, setDiagLayers] = useState(3);

  // Section 4: Interactive experiment on real GPT-2 activations
  const [selectedLayer, setSelectedLayer] = useState(4);
  const [selectedHead, setSelectedHead] = useState(3);
  const [windowSize, setWindowSize] = useState(5);
  const [selectedQueryIdx, setSelectedQueryIdx] = useState(12); // " it" in pronoun-resolution
  const [expViewMode, setExpViewMode] = useState<'3d' | '2d'>('3d');

  // Section 4b: Sliding Window Compute & Rolling KV Cache Savings (32L, 32H, d_head=128, FP16)
  const [calcSeqLen, setCalcSeqLen] = useState(32768);
  const [calcWindow, setCalcWindow] = useState(4096);

  useEffect(() => {
    let cancelled = false;
    fetchPromptBundle('pronoun-resolution')
      .then((bundle) => {
        if (cancelled) return;
        setGpt2Bundle(bundle);
        const step0 = bundle.steps[0];
        if (step0) {
          setSelectedQueryIdx(step0.seqLen - 1);
        }
      })
      .catch((err) => {
        if (cancelled) return;
        setLoadError(err instanceof Error ? err.message : 'Failed to load GPT-2 attention data.');
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const step0 = gpt2Bundle?.steps[0] ?? null;
  const tokenLabels = useMemo(
    () => step0?.tokens.map((t) => t.visibleToken) ?? [],
    [step0]
  );

  const layerData = step0?.layers[selectedLayer] ?? null;
  const fullWeights = useMemo(
    () => layerData?.attnWeights[selectedHead] ?? [],
    [layerData, selectedHead]
  );
  const qkScaled = useMemo(
    () => layerData?.qkScaled[selectedHead] ?? [],
    [layerData, selectedHead]
  );

  const swaWeights = useMemo(
    () => (qkScaled.length ? recomputeWindowedAttentionWeights(qkScaled, windowSize) : []),
    [qkScaled, windowSize]
  );

  const promptSwaStats = useMemo(
    () => computeSwaStats(tokenLabels.length || 13, windowSize),
    [tokenLabels.length, windowSize]
  );

  const fullScalingStats = useMemo(() => {
    const cur = computeSwaStats(scaleSeqLen, scaleSeqLen);
    const gpt2Base = computeSwaStats(1024, 1024);
    const kv = computeHybridKvCacheMB({
      nLayers: 32,
      nKvHeads: 32,
      dHead: 128,
      seqLen: scaleSeqLen,
      windowSize: scaleSeqLen,
      globalLayerRatio: 1,
      bytesPerElem: 2,
    });
    return {
      fullCausalPairs: cur.fullCausalPairs,
      growthVs1k: cur.fullCausalPairs / gpt2Base.fullCausalPairs,
      fullKvMB: kv.fullKvMB,
    };
  }, [scaleSeqLen]);

  const swaCalcStats = useMemo(
    () => computeSwaStats(calcSeqLen, calcWindow),
    [calcSeqLen, calcWindow]
  );

  const maxScaleBaseline = useMemo(() => {
    const maxPairs = computeSwaStats(131072, 131072).fullCausalPairs;
    const maxKvMB = computeHybridKvCacheMB({
      nLayers: 32,
      nKvHeads: 32,
      dHead: 128,
      seqLen: 131072,
      windowSize: 131072,
      globalLayerRatio: 1,
      bytesPerElem: 2,
    }).fullKvMB;
    return { maxPairs, maxKvMB };
  }, []);

  const kvCalc = useMemo(
    () =>
      computeHybridKvCacheMB({
        nLayers: 32,
        nKvHeads: 32,
        dHead: 128,
        seqLen: calcSeqLen,
        windowSize: calcWindow,
        globalLayerRatio: 0,
        bytesPerElem: 2,
      }),
    [calcSeqLen, calcWindow]
  );

  if (loadError) {
    return (
      <div className="mx-auto max-w-3xl px-4 py-16">
        <div className="rounded-2xl border border-rose-500/50 bg-rose-950/40 p-6 text-rose-100">
          <div className="font-bold">Failed to load GPT-2 attention activations</div>
          <p className="mt-1 text-xs opacity-90">{loadError}</p>
        </div>
      </div>
    );
  }

  return (
    <ChapterLayout
      chapter={chapter}
      dataNote="Full causal attention weights come from real GPT-2 Small (124M) activations. Sliding Window weights are computed in-browser by applying a banded causal window mask to GPT-2's pre-mask QK scores and re-normalizing Softmax (mask simulation, not a model trained with SWA). Memory and FLOPs scaling use exact theoretical models."
      /* ==================== SECTION 1: THE ORIGINAL DESIGN ==================== */
      originalDesign={
        <div className="max-w-3xl space-y-3 text-[15px] leading-7 text-slate-200">
          <p>
            In standard <strong className="text-white">Full Causal Self-Attention</strong> (used in
            GPT-2), every token at position <code className="font-mono text-violet-300">q</code>{' '}
            computes an attention score against <strong className="text-white">every</strong>{' '}
            earlier token <code className="font-mono text-cyan-300">0 … q</code>.
          </p>
          <p className="max-w-3xl text-[15px] leading-7 text-slate-200">
            Future tokens (<code className="font-mono">k &gt; q</code>) are blocked so the model
            can&apos;t peek ahead, leaving a triangular grid of{' '}
            <code className="font-mono text-sky-300">N(N + 1) / 2</code> active token pairs at
            every layer.
          </p>
        </div>
      }
      /* ==================== SECTION 2: THE PROBLEM ==================== */
      theProblem={
        <div className="rounded-2xl border border-rose-500/30 bg-rose-950/15 p-5 space-y-5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <div className="text-base font-bold text-white">
                Quadratic O(N²) Attention Explosion at Long Contexts
              </div>
              <p className="text-xs text-slate-300 mt-0.5 leading-relaxed">
                Drag the sequence length <code className="font-mono">N</code> below. Every time you
                double the prompt length, Full Causal Attention computes{' '}
                <strong className="text-rose-200">4× as many token-to-token pairs</strong> and must
                keep every past token&apos;s Key/Value tensors stored in GPU memory so they
                don&apos;t have to be recomputed each step (the{' '}
                <RouteLink
                  to="/part-5/kv-cache"
                  className="text-cyan-300 underline decoration-cyan-400/50 underline-offset-2 hover:text-cyan-200"
                >
                  KV cache, covered in Chapter 5.1
                </RouteLink>
                ).
              </p>
            </div>
            <span className="rounded-full border border-rose-400/40 bg-rose-500/15 px-3 py-1 font-mono text-xs text-rose-200">
              {fullScalingStats.growthVs1k >= 10
                ? `${Math.round(fullScalingStats.growthVs1k).toLocaleString()}×`
                : `${fullScalingStats.growthVs1k.toFixed(1)}×`}{' '}
              more pairs than GPT-2 (1k)
            </span>
          </div>

          <label className="block space-y-1.5 text-xs">
            <div className="flex justify-between font-mono">
              <span className="text-slate-300">Sequence Length (N)</span>
              <span className="font-bold text-white">{scaleSeqLen.toLocaleString()} tokens</span>
            </div>
            <input
              type="range"
              min={1024}
              max={131072}
              step={1024}
              value={scaleSeqLen}
              onChange={(e) => setScaleSeqLen(Number(e.target.value))}
              className="w-full accent-rose-400"
            />
          </label>

          <div className="grid gap-3 sm:grid-cols-2 font-mono text-xs">
            <div className="rounded-xl border border-rose-500/30 bg-slate-950/80 p-3.5">
              <div className="text-xs text-slate-400">Full Causal Pairs · N(N+1)/2</div>
              <div className="mt-1 text-lg font-bold text-rose-300">
                {formatLargeCount(fullScalingStats.fullCausalPairs)}
              </div>
              <div className="mt-0.5 text-xs text-slate-400">per head per layer</div>
            </div>

            <div className="rounded-xl border border-rose-500/30 bg-slate-950/80 p-3.5">
              <div className="text-xs text-slate-400">Full MHA KV Cache (32L, FP16)</div>
              <div className="mt-1 text-lg font-bold text-sky-300">
                {fullScalingStats.fullKvMB >= 1024
                  ? `${(fullScalingStats.fullKvMB / 1024).toFixed(1)} GB`
                  : `${fullScalingStats.fullKvMB.toFixed(0)} MB`}
              </div>
              <div className="mt-0.5 text-xs text-slate-400">
                for a single sequence (batch = 1)
              </div>
            </div>
          </div>

          <div className="grid gap-4 md:grid-cols-3 text-sm">
            <div className="rounded-xl border border-rose-500/30 bg-slate-950/80 p-4 space-y-1.5">
              <div className="font-mono text-xs font-bold uppercase text-rose-300">
                O(N²) Compute
              </div>
              <div className="font-bold text-white">Quadratic Attention Cost</div>
              <p className="text-slate-300 leading-relaxed">
                Doubling sequence length quadruples the number of <code className="font-mono">Q·K</code>{' '}
                pairs computed per head per layer—making long prompts prohibitively slow.
              </p>
            </div>

            <div className="rounded-xl border border-rose-500/30 bg-slate-950/80 p-4 space-y-1.5">
              <div className="font-mono text-xs font-bold uppercase text-rose-300">
                Linear KV Growth
              </div>
              <div className="font-bold text-white">Unbounded Cache Memory</div>
              <p className="text-slate-300 leading-relaxed">
                Full causal attention must keep every past token&apos;s <code className="font-mono">K</code>{' '}
                and <code className="font-mono">V</code> vectors in GPU VRAM across the entire
                context length <code className="font-mono">N</code>.
              </p>
            </div>

            <div className="rounded-xl border border-rose-500/30 bg-slate-950/80 p-4 space-y-1.5">
              <div className="font-mono text-xs font-bold uppercase text-rose-300">
                Mostly Local Signal
              </div>
              <div className="font-bold text-white">Wasted Far-Range Work</div>
              <p className="text-slate-300 leading-relaxed">
                Many attention heads concentrate weight on nearby tokens, yet full attention still
                pays full quadratic cost even where distant scores are near zero.
              </p>
            </div>
          </div>
        </div>
      }
      /* ==================== SECTION 3: THE INNOVATION ==================== */
      theInnovation={
        <div className="space-y-4">
          <p className="max-w-3xl text-[15px] leading-7 text-slate-200">
            <strong className="text-white">Sliding Window Attention (SWA)</strong> limits each token
            to look only at the most recent <code className="font-mono text-amber-300">W</code>{' '}
            tokens within a single layer. Because each layer passes information forward to the next,
            a token at Layer <code className="font-mono">L</code> can still indirectly &ldquo;see&rdquo;
            context up to{' '}
            <code className="font-mono text-amber-300">1 + L · (W − 1)</code> tokens back (its
            multi-layer receptive field)—much like stacked layers in a CNN.
          </p>

          <div className="flex flex-wrap items-center gap-6 rounded-xl border border-slate-800 bg-slate-950/75 px-4 py-3 text-xs">
            <label className="flex items-center gap-2 font-mono">
              <span className="text-amber-300">Window W={diagWindow}</span>
              <input
                type="range"
                min={2}
                max={5}
                step={1}
                value={diagWindow}
                onChange={(e) => setDiagWindow(Number(e.target.value))}
                className="w-28 accent-amber-400"
              />
            </label>

            <label className="flex items-center gap-2 font-mono">
              <span className="text-indigo-300">Layer Depth L={diagLayers}</span>
              <input
                type="range"
                min={1}
                max={4}
                step={1}
                value={diagLayers}
                onChange={(e) => setDiagLayers(Number(e.target.value))}
                className="w-28 accent-indigo-400"
              />
            </label>
          </div>

          <SwaReceptiveFieldDiagram
            windowSize={diagWindow}
            numLayers={diagLayers}
            hybridMode={false}
            onSelectLayers={setDiagLayers}
          />

          <div className="grid gap-4 md:grid-cols-3 text-sm">
            <div className="rounded-xl border border-emerald-500/30 bg-emerald-950/15 p-4 space-y-1.5">
              <div className="font-mono text-xs font-bold uppercase text-emerald-300">
                O(N · W) Compute
              </div>
              <div className="font-bold text-white">Linear Context Scaling</div>
              <p className="text-slate-300 leading-relaxed">
                Capping each token to its last <code className="font-mono">W</code> neighbors turns
                quadratic work into linear work—unlocking huge savings whenever prompts grow much
                longer than the window (<code className="font-mono">N ≫ W</code>).
              </p>
            </div>

            <div className="rounded-xl border border-emerald-500/30 bg-emerald-950/15 p-4 space-y-1.5">
              <div className="font-mono text-xs font-bold uppercase text-emerald-300">
                Stacked Layers
              </div>
              <div className="font-bold text-white">Indirect Reach Grows with Depth</div>
              <p className="text-slate-300 leading-relaxed">
                Each layer hands information up to <code className="font-mono">W − 1</code> tokens
                forward, so an <code className="font-mono">L</code>-layer stack can still gather
                context from <code className="font-mono">1 + L · (W − 1)</code> tokens back.
              </p>
            </div>

            <div className="rounded-xl border border-amber-500/30 bg-amber-950/15 p-4 space-y-1.5">
              <div className="font-mono text-xs font-bold uppercase text-amber-300">
                Rolling KV Buffer
              </div>
              <div className="font-bold text-white">Local Cutoff Trade-Off</div>
              <p className="text-slate-300 leading-relaxed">
                A rolling buffer caps KV memory at <code className="font-mono">W</code> slots, but
                tokens can no longer jump directly to exact details far earlier—so models like Gemma
                2 mix in periodic global attention layers.
              </p>
            </div>
          </div>
        </div>
      }
      /* ==================== SECTION 4: INTERACTIVE EXPERIMENT ==================== */
      interactiveExperiment={
        <div className="space-y-6">
          {/* Part A: Real GPT-2 Attention Mask & Arc Comparison */}
          <div className="rounded-2xl border border-slate-800 bg-slate-950/85 p-4 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800/80 pb-3">
              <div className="flex flex-wrap items-center gap-2">
                <span className="text-xs font-bold text-white flex items-center gap-1.5">
                  <Sliders className="h-3.5 w-3.5 text-amber-400" />
                  Sliding Window Mask Lab (GPT-2 Prompt)
                </span>

                <select
                  aria-label="Select GPT-2 layer"
                  value={selectedLayer}
                  onChange={(e) => setSelectedLayer(Number(e.target.value))}
                  className="rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1 font-mono text-xs text-slate-200"
                >
                  {Array.from({ length: 12 }).map((_, l) => (
                    <option key={l} value={l}>
                      Layer {l}
                    </option>
                  ))}
                </select>

                <select
                  aria-label="Select GPT-2 head"
                  value={selectedHead}
                  onChange={(e) => setSelectedHead(Number(e.target.value))}
                  className="rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1 font-mono text-xs text-slate-200"
                >
                  {Array.from({ length: 12 }).map((_, h) => (
                    <option key={h} value={h}>
                      Head {h}
                    </option>
                  ))}
                </select>
              </div>

              <div className="inline-flex rounded-lg border border-slate-800 bg-slate-900 p-0.5 text-xs">
                <button
                  type="button"
                  onClick={() => setExpViewMode('3d')}
                  className={`rounded-md px-3 py-1 font-medium ${
                    expViewMode === '3d' ? 'bg-indigo-600 text-white' : 'text-slate-400'
                  }`}
                >
                  3D Rolling Window
                </button>
                <button
                  type="button"
                  onClick={() => setExpViewMode('2d')}
                  className={`rounded-md px-3 py-1 font-medium ${
                    expViewMode === '2d' ? 'bg-indigo-600 text-white' : 'text-slate-400'
                  }`}
                >
                  2D Attention Matrix
                </button>
              </div>
            </div>

            {/* Guided 1-line starter prompt */}
            <div className="rounded-xl border border-amber-500/30 bg-amber-950/15 px-3 py-2 text-xs leading-relaxed text-amber-100/90">
              <strong className="font-mono text-amber-300 mr-1.5">Try this first:</strong>
              Start with default <code className="font-mono text-white">Layer 4 · Head 3</code> and
              drag <strong className="text-white">Window Size (W)</strong> down toward{' '}
              <code className="font-mono text-amber-200">3–4</code> — watch how long-range attention
              arcs disappear once earlier tokens fall outside the local window.
            </div>

            {/* Query Token Picker (makes switching query tokens easy in both 3D and 2D views) */}
            {tokenLabels.length > 0 && (
              <div className="flex flex-wrap items-center gap-1.5">
                <span className="text-xs font-mono text-slate-400 mr-1">Query Token:</span>
                {tokenLabels.map((lbl, idx) => {
                  const isSel = idx === selectedQueryIdx;
                  return (
                    <button
                      key={`swa-qtok-${idx}`}
                      type="button"
                      onClick={() => setSelectedQueryIdx(idx)}
                      className={`rounded-md border px-2 py-0.5 font-mono text-xs transition-colors ${
                        isSel
                          ? 'border-violet-400 bg-violet-500/25 text-white font-bold'
                          : 'border-slate-800 bg-slate-900 text-slate-300 hover:border-slate-700'
                      }`}
                    >
                      <span className="text-[11px] opacity-60 mr-1">{idx}</span>
                      {lbl}
                    </button>
                  );
                })}
              </div>
            )}

            <div className="grid gap-4 sm:grid-cols-2 items-center">
              <label className="space-y-1.5 text-xs">
                <div className="flex justify-between font-mono">
                  <span className="text-amber-300">Window Size (W)</span>
                  <span className="font-bold text-white">
                    {windowSize} / {tokenLabels.length || 13} tokens
                  </span>
                </div>
                <input
                  type="range"
                  min={2}
                  max={Math.max(2, tokenLabels.length || 13)}
                  step={1}
                  value={windowSize}
                  onChange={(e) => setWindowSize(Number(e.target.value))}
                  className="w-full accent-amber-400"
                />
              </label>

              <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-800 bg-slate-900/70 px-3 py-2 font-mono text-xs">
                <span className="text-slate-400">
                  Valid Pairs:{' '}
                  <strong className="text-amber-300">{promptSwaStats.swaPairs}</strong> /{' '}
                  {promptSwaStats.fullCausalPairs}
                </span>
                <span className="text-emerald-300 font-bold">
                  −{promptSwaStats.computeSavingsPct.toFixed(1)}% pairs
                </span>
              </div>
            </div>

            {step0 && fullWeights.length > 0 && (
              <BeforeAfterCompare
                beforeLabel="Full Causal Attention"
                afterLabel={`Sliding Window Attention (W = ${windowSize})`}
                beforeContent={
                  expViewMode === '3d' ? (
                    <Swa3DCanvas
                      tokens={tokenLabels}
                      weights={fullWeights}
                      windowSize={tokenLabels.length}
                      mode="full"
                      selectedQueryIdx={selectedQueryIdx}
                      onSelectQuery={setSelectedQueryIdx}
                    />
                  ) : (
                    <SwaAttentionMatrix
                      tokens={tokenLabels}
                      windowSize={tokenLabels.length}
                      mode="full"
                      weights={fullWeights}
                      selectedQueryIdx={selectedQueryIdx}
                      onSelectQuery={setSelectedQueryIdx}
                    />
                  )
                }
                afterContent={
                  expViewMode === '3d' ? (
                    <Swa3DCanvas
                      tokens={tokenLabels}
                      weights={swaWeights}
                      windowSize={windowSize}
                      mode="sliding-window"
                      selectedQueryIdx={selectedQueryIdx}
                      onSelectQuery={setSelectedQueryIdx}
                    />
                  ) : (
                    <SwaAttentionMatrix
                      tokens={tokenLabels}
                      windowSize={windowSize}
                      mode="sliding-window"
                      weights={swaWeights}
                      selectedQueryIdx={selectedQueryIdx}
                      onSelectQuery={setSelectedQueryIdx}
                    />
                  )
                }
              />
            )}
          </div>

          {/* Part B: Long-Context Compute & Rolling KV Cache Savings */}
          <div className="rounded-2xl border border-indigo-500/30 bg-indigo-950/15 p-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <div className="flex items-center gap-1.5 text-sm font-bold text-white">
                  <Layers className="h-4 w-4 text-indigo-400" />
                  <span>Long-Context Savings: Full Attention vs. Sliding Window</span>
                </div>
                <p className="text-xs text-slate-300 mt-0.5">
                  Compare theoretical attention pairs and KV cache memory (keeping only the last W
                  tokens) on a 32-layer model (32 heads, d_head=128, FP16, batch=1).
                </p>
              </div>
              <div className="rounded-xl border border-emerald-400/40 bg-emerald-950/40 px-3 py-1.5 text-right font-mono">
                <div className="text-xs text-emerald-300">Attention Pair Reduction</div>
                <div className="text-base font-bold text-white">
                  −{swaCalcStats.computeSavingsPct.toFixed(1)}% pairs
                </div>
              </div>
            </div>

            <div className="grid gap-4 sm:grid-cols-2">
              <label className="space-y-1.5 text-xs">
                <div className="flex justify-between font-mono">
                  <span className="text-slate-300">Context Length (N)</span>
                  <span className="font-bold text-white">{(calcSeqLen / 1024).toFixed(0)}k tokens</span>
                </div>
                <input
                  type="range"
                  min={4096}
                  max={131072}
                  step={4096}
                  value={calcSeqLen}
                  onChange={(e) => {
                    const nextN = Number(e.target.value);
                    setCalcSeqLen(nextN);
                    if (calcWindow > nextN) setCalcWindow(nextN);
                  }}
                  className="w-full accent-sky-400"
                />
              </label>

              <label className="space-y-1.5 text-xs">
                <div className="flex justify-between font-mono">
                  <span className="text-amber-300">Sliding Window Size (W)</span>
                  <span className="font-bold text-white">
                    {(Math.min(calcWindow, calcSeqLen) / 1024).toFixed(0)}k tokens
                    {calcWindow >= calcSeqLen ? ' (= Full)' : ''}
                  </span>
                </div>
                <input
                  type="range"
                  min={1024}
                  max={Math.min(16384, calcSeqLen)}
                  step={1024}
                  value={Math.min(calcWindow, calcSeqLen)}
                  onChange={(e) => setCalcWindow(Number(e.target.value))}
                  className="w-full accent-amber-400"
                />
              </label>
            </div>

            <div className="grid gap-4 sm:grid-cols-2 font-mono text-xs">
              {/* Visual Bar Comparison 1: Attention Pairs */}
              <div className="rounded-xl border border-slate-800 bg-slate-950/85 p-4 space-y-3">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-[11px] font-bold text-white">Attention Pairs</span>
                  <span className="rounded-full bg-amber-500/15 border border-amber-400/40 px-2 py-0.5 text-xs font-bold text-amber-300">
                    {(swaCalcStats.fullCausalPairs / Math.max(1, swaCalcStats.swaPairs)).toFixed(1)}×
                    fewer
                  </span>
                </div>

                <div className="space-y-2">
                  <div className="space-y-1">
                    <div className="flex justify-between text-[11px]">
                      <span className="text-rose-300">Full Causal</span>
                      <span className="font-bold text-rose-200">
                        {formatLargeCount(swaCalcStats.fullCausalPairs)}
                      </span>
                    </div>
                    <div className="h-3 w-full overflow-hidden rounded-full bg-slate-900">
                      <div
                        className="h-full rounded-full bg-rose-500/80 transition-all duration-200"
                        style={{
                          width: `${Math.max(2, Math.min(100, (swaCalcStats.fullCausalPairs / maxScaleBaseline.maxPairs) * 100))}%`,
                        }}
                      />
                    </div>
                  </div>

                  <div className="space-y-1">
                    <div className="flex justify-between text-[11px]">
                      <span className="text-amber-300">Sliding Window</span>
                      <span className="font-bold text-amber-200">
                        {formatLargeCount(swaCalcStats.swaPairs)}
                      </span>
                    </div>
                    <div className="h-3 w-full overflow-hidden rounded-full bg-slate-900">
                      <div
                        className="h-full rounded-full bg-amber-400 transition-all duration-200"
                        style={{
                          width: `${Math.max(2, Math.min(100, (swaCalcStats.swaPairs / maxScaleBaseline.maxPairs) * 100))}%`,
                        }}
                      />
                    </div>
                  </div>
                </div>
              </div>

              {/* Visual Bar Comparison 2: Rolling KV Cache Memory */}
              <div className="rounded-xl border border-emerald-500/30 bg-slate-950/85 p-4 space-y-3">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-[11px] font-bold text-white">KV Cache Memory</span>
                  <span className="rounded-full bg-emerald-500/15 border border-emerald-400/40 px-2 py-0.5 text-xs font-bold text-emerald-300">
                    {(kvCalc.fullKvMB / Math.max(0.01, kvCalc.effectiveKvMB)).toFixed(1)}× smaller
                  </span>
                </div>

                <div className="space-y-2">
                  <div className="space-y-1">
                    <div className="flex justify-between text-[11px]">
                      <span className="text-rose-300">Full KV Cache</span>
                      <span className="font-bold text-rose-200">
                        {kvCalc.fullKvMB >= 1024
                          ? `${(kvCalc.fullKvMB / 1024).toFixed(2)} GB`
                          : `${kvCalc.fullKvMB.toFixed(0)} MB`}
                      </span>
                    </div>
                    <div className="h-3 w-full overflow-hidden rounded-full bg-slate-900">
                      <div
                        className="h-full rounded-full bg-rose-500/80 transition-all duration-200"
                        style={{
                          width: `${Math.max(2, Math.min(100, (kvCalc.fullKvMB / maxScaleBaseline.maxKvMB) * 100))}%`,
                        }}
                      />
                    </div>
                  </div>

                  <div className="space-y-1">
                    <div className="flex justify-between text-[11px]">
                      <span className="text-emerald-300">SWA KV Cache (Fixed to W)</span>
                      <span className="font-bold text-emerald-200">
                        {kvCalc.effectiveKvMB >= 1024
                          ? `${(kvCalc.effectiveKvMB / 1024).toFixed(2)} GB`
                          : `${kvCalc.effectiveKvMB.toFixed(0)} MB`}
                      </span>
                    </div>
                    <div className="h-3 w-full overflow-hidden rounded-full bg-slate-900">
                      <div
                        className="h-full rounded-full bg-emerald-400 transition-all duration-200"
                        style={{
                          width: `${Math.max(2, Math.min(100, (kvCalc.effectiveKvMB / maxScaleBaseline.maxKvMB) * 100))}%`,
                        }}
                      />
                    </div>
                  </div>
                </div>
              </div>
            </div>
          </div>
        </div>
      }
      references={SWA_REFERENCES}
    />
  );
}
