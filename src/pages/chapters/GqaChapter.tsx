import { useMemo, useState } from 'react';
import { ArrowUpRight, Info, Layers, Sliders } from 'lucide-react';
import { getChapterByRoute } from '../../app/curriculum';
import { RouteLink } from '../../app/router';
import { ChapterLayout, ChapterReference } from '../../components/chapter/ChapterLayout';
import { GqaHeadMappingDiagram } from '../../components/viz2d/GqaHeadMappingDiagram';
import { Gqa3DHeadCanvas } from '../../components/viz3d/Gqa3DHeadCanvas';
import {
  computeGqaCostMetrics,
  getAttentionVariantLabel,
  PrecisionType,
} from '../../engine/gqa';

const GQA_REFERENCES: ChapterReference[] = [
  {
    title: 'Fast Transformer Decoding: One Write-Head is All You Need (MQA)',
    authors: 'Noam Shazeer',
    year: '2019',
    url: 'https://arxiv.org/abs/1911.02150',
    note: 'Introduced Multi-Query Attention (1 shared KV head) to alleviate decode memory bandwidth bottlenecks.',
  },
  {
    title: 'GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints',
    authors: 'Joshua Ainslie, James Lee-Thorp, Michiel de Jong, Yury Zemlyanskiy, Federico Lebrón, Sumit Sanghai',
    year: '2023',
    url: 'https://arxiv.org/abs/2305.13245',
    note: 'Introduced Grouped-Query Attention and mean-pooling K/V heads for uptraining from MHA checkpoints.',
  },
  {
    title: 'The Llama 3 Herd of Models',
    authors: 'AI@Meta',
    year: '2024',
    url: 'https://arxiv.org/abs/2407.21783',
    note: 'Uses GQA across every model size (8B, 70B, 405B) with 8 KV heads.',
  },
];

const KV_HEAD_OPTIONS = [12, 6, 4, 3, 2, 1];

function formatMem(mb: number): string {
  if (mb >= 1024) return `${(mb / 1024).toFixed(2)} GB`;
  return `${mb.toFixed(1)} MB`;
}

function formatParams(count: number): string {
  if (count >= 1e6) return `${(count / 1e6).toFixed(2)}M`;
  if (count >= 1e3) return `${(count / 1e3).toFixed(0)}K`;
  return String(count);
}

export default function GqaChapter() {
  const chapter = getChapterByRoute('/part-3/gqa')!;

  // Section 2: MHA KV Cache memory problem explorer (before introducing GQA)
  const [probContext, setProbContext] = useState(32768);

  // Section 4: Interactive experiment state
  const [nKvHeads, setNKvHeads] = useState(4);
  const [selectedHead, setSelectedHead] = useState(3);

  // Section 4b: Memory & Bandwidth Calculator (GPT-2 12L, 12Q, d_head=64)
  const [calcContext, setCalcContext] = useState(32768);
  const [calcBatch, setCalcBatch] = useState(4);
  const [calcPrecision, setCalcPrecision] = useState<PrecisionType>('fp16');
  const [combineWithSwa, setCombineWithSwa] = useState(false);

  // Section 2 MHA-only cost (32L, 32H, d_head=128, FP16, single sequence)
  const probMhaMetrics = useMemo(
    () =>
      computeGqaCostMetrics({
        nLayers: 32,
        dModel: 4096,
        nQueryHeads: 32,
        nKvHeads: 32,
        dHead: 128,
        contextLength: probContext,
        batchSize: 1,
        precision: 'fp16',
      }),
    [probContext]
  );

  // Section 4b Cost comparison (GPT-2 12L, 12Q, d_head=64)
  const effectiveContextForKv = combineWithSwa ? Math.min(calcContext, 4096) : calcContext;
  const costMetrics = useMemo(
    () =>
      computeGqaCostMetrics({
        nLayers: 12,
        dModel: 768,
        nQueryHeads: 12,
        nKvHeads,
        dHead: 64,
        contextLength: effectiveContextForKv,
        batchSize: calcBatch,
        precision: calcPrecision,
      }),
    [nKvHeads, effectiveContextForKv, calcBatch, calcPrecision]
  );

  const mhaFullAtCalc = useMemo(
    () =>
      computeGqaCostMetrics({
        nLayers: 12,
        dModel: 768,
        nQueryHeads: 12,
        nKvHeads: 12,
        dHead: 64,
        contextLength: calcContext,
        batchSize: calcBatch,
        precision: calcPrecision,
      }),
    [calcContext, calcBatch, calcPrecision]
  );

  // Fixed max scale (128k context, batch 16, FP16, 12 KV heads) so both bars respond visibly
  const maxKvBarMB = useMemo(
    () =>
      computeGqaCostMetrics({
        nLayers: 12,
        dModel: 768,
        nQueryHeads: 12,
        nKvHeads: 12,
        dHead: 64,
        contextLength: 131072,
        batchSize: 16,
        precision: 'fp16',
      }).kvCacheMB,
    []
  );

  const variantLabel = getAttentionVariantLabel(12, nKvHeads);

  return (
    <ChapterLayout
      chapter={chapter}
      dataNote="Head-sharing topology and KV cache / projection parameter metrics use exact architectural cost models anchored to GPT-2 Small's 12 Query heads (d_model=768, d_head=64)."
      /* ==================== SECTION 1: THE ORIGINAL DESIGN ==================== */
      originalDesign={
        <div className="max-w-3xl space-y-3 text-[15px] leading-7 text-slate-200">
          <p>
            In standard <strong className="text-white">Multi-Head Attention (MHA)</strong>—used in
            GPT-2—every Query head owns its own dedicated Key head and Value head (a strict{' '}
            <code className="font-mono text-violet-300">1:1:1</code> ratio).
          </p>
          <p className="max-w-3xl text-[15px] leading-7 text-slate-200">
            In GPT-2 Small (<code className="font-mono">d_model = 768</code>), 12 Query heads
            require 12 separate Key heads and 12 separate Value heads—each of dimension{' '}
            <code className="font-mono">d_head = 64</code>—at every single layer.
          </p>
        </div>
      }
      /* ==================== SECTION 2: THE PROBLEM ==================== */
      theProblem={
        <div className="space-y-4">
          {/* Quick Primer: KV Cache (covered in depth in Chapter 5.1) */}
          <div className="rounded-xl border border-cyan-500/30 bg-cyan-950/15 px-4 py-3.5 text-sm leading-relaxed text-slate-200">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-1.5 font-mono text-xs font-bold uppercase tracking-wider text-cyan-300">
                <Info className="h-3.5 w-3.5 shrink-0" />
                <span>Quick Primer · What is the KV Cache?</span>
              </div>
              <RouteLink
                to="/part-5/kv-cache"
                className="inline-flex items-center gap-1 rounded-full border border-cyan-400/35 bg-cyan-500/10 px-2.5 py-0.5 font-mono text-xs font-medium text-cyan-200 transition-colors hover:border-cyan-300/60 hover:bg-cyan-500/20"
              >
                <span>Deep dive in Chapter 5.1</span>
                <ArrowUpRight className="h-3 w-3" />
              </RouteLink>
            </div>
            <p className="mt-1.5 text-slate-300">
              When generating text one token at a time, recomputing{' '}
              <code className="font-mono text-cyan-300">K</code> and{' '}
              <code className="font-mono text-emerald-300">V</code> for every previous token at
              every step would be prohibitively slow. Instead, LLMs save past tokens&apos; Key and
              Value tensors in GPU memory and reuse them—this stored table is called the{' '}
              <strong className="text-white">KV Cache</strong>. We&apos;ll explore how it works in
              detail in{' '}
              <RouteLink
                to="/part-5/kv-cache"
                className="text-cyan-300 underline decoration-cyan-400/50 underline-offset-2 hover:text-cyan-200"
              >
                Chapter 5.1
              </RouteLink>
              ; for now, all you need to know is that{' '}
              <strong className="text-white">
                every KV head adds to the memory stored and read on every decode step
              </strong>
              .
            </p>
          </div>

          <div className="rounded-2xl border border-rose-500/30 bg-rose-950/15 p-5 space-y-5">
            <div>
              <div className="text-base font-bold text-white">
                KV Cache Memory &amp; Decode Bandwidth Bottleneck
              </div>
              <p className="text-xs text-slate-300 mt-1 leading-relaxed">
                To generate <strong className="text-white">just one new token</strong>, the GPU must
                read the entire stored KV cache from memory. Because MHA keeps a separate K and V
                head for every Query head (e.g., 32L, 32 heads, d_head=128, FP16), watch how quickly
                the KV cache explodes for even a single sequence as context length grows:
              </p>
            </div>

          <label className="block space-y-1.5 text-xs">
            <div className="flex justify-between font-mono">
              <span className="text-slate-300">Context Length</span>
              <span className="font-bold text-white">{(probContext / 1024).toFixed(0)}k tokens</span>
            </div>
            <input
              type="range"
              min={1024}
              max={131072}
              step={1024}
              value={probContext}
              onChange={(e) => setProbContext(Number(e.target.value))}
              className="w-full accent-rose-400"
            />
          </label>

          <div className="grid gap-3 sm:grid-cols-2 font-mono text-xs">
            <div className="rounded-xl border border-rose-500/30 bg-slate-950/80 p-3.5">
              <div className="text-xs text-slate-400">Total MHA KV Cache in GPU VRAM</div>
              <div className="mt-1 text-lg font-bold text-rose-300">
                {formatMem(probMhaMetrics.kvCacheMB)}
              </div>
              <div className="mt-0.5 text-xs text-slate-400">
                single sequence (batch = 1) · on top of ~16 GB weights
              </div>
            </div>

            <div className="rounded-xl border border-rose-500/30 bg-slate-950/80 p-3.5">
              <div className="text-xs text-slate-400">
                KV Read Time / Token (@ 2 TB/s HBM)
              </div>
              <div className="mt-1 text-lg font-bold text-amber-300">
                {((probMhaMetrics.decodeKvReadMBPerToken / 1024 / 2000) * 1000).toFixed(2)} ms / token
              </div>
              <div className="mt-0.5 text-xs text-slate-400">
                streaming {formatMem(probMhaMetrics.decodeKvReadMBPerToken)} of K/V per step (excl. weights)
              </div>
            </div>
          </div>

          <div className="grid gap-4 md:grid-cols-3 text-sm">
            <div className="rounded-xl border border-rose-500/30 bg-slate-950/80 p-4 space-y-1.5">
              <div className="font-mono text-xs font-bold uppercase text-rose-300">
                1:1:1 Head Ratio
              </div>
              <div className="font-bold text-white">Redundant K/V Copies</div>
              <p className="text-slate-300 leading-relaxed">
                MHA stores a dedicated Key and Value head for every Query head, inflating the KV
                cache linearly with total head count.
              </p>
            </div>

            <div className="rounded-xl border border-rose-500/30 bg-slate-950/80 p-4 space-y-1.5">
              <div className="font-mono text-xs font-bold uppercase text-rose-300">
                Memory-Bound Decode
              </div>
              <div className="font-bold text-white">GPU Waits on Memory Reads</div>
              <p className="text-slate-300 leading-relaxed">
                Generating a single word requires streaming the entire KV cache out of GPU memory
                (HBM)—leaving the GPU&apos;s fast math units (Tensor Cores) mostly idle while
                waiting for data.
              </p>
            </div>

            <div className="rounded-xl border border-rose-500/30 bg-slate-950/80 p-4 space-y-1.5">
              <div className="font-mono text-xs font-bold uppercase text-rose-300">
                Batch Size Wall
              </div>
              <div className="font-bold text-white">Limited Serving Throughput</div>
              <p className="text-slate-300 leading-relaxed">
                Oversized per-request KV caches quickly fill GPU VRAM, capping how many concurrent
                users can share the same server.
              </p>
            </div>
          </div>
          </div>
        </div>
      }
      /* ==================== SECTION 3: THE INNOVATION ==================== */
      theInnovation={
        <div className="space-y-4">
          <p className="max-w-3xl text-[15px] leading-7 text-slate-200">
            <strong className="text-white">Multi-Query Attention (MQA)</strong> and{' '}
            <strong className="text-white">Grouped-Query Attention (GQA)</strong> keep{' '}
            <strong className="text-violet-300">all Query heads intact</strong>, but share fewer Key
            and Value heads across Query groups. GQA sits in the sweet spot between MHA&apos;s
            quality and MQA&apos;s maximum memory compression. Click a mode below to preview its
            head sharing:
          </p>

          <GqaHeadMappingDiagram activeKvHeads={nKvHeads} onSelectKvHeads={setNKvHeads} />

          <div className="grid gap-4 md:grid-cols-3 text-sm">
            <div className="rounded-xl border border-emerald-500/30 bg-emerald-950/15 p-4 space-y-1.5">
              <div className="font-mono text-xs font-bold uppercase text-emerald-300">
                All Query Heads Kept
              </div>
              <div className="font-bold text-white">Keep Diverse Attention Patterns</div>
              <p className="text-slate-300 leading-relaxed">
                Every Query head stays intact so the model can still look for many different
                relationships at once, while groups of Queries share a smaller set of Key/Value
                heads.
              </p>
            </div>

            <div className="rounded-xl border border-emerald-500/30 bg-emerald-950/15 p-4 space-y-1.5">
              <div className="font-mono text-xs font-bold uppercase text-emerald-300">
                Shared KV Heads (N_q / N_kv)
              </div>
              <div className="font-bold text-white">Dramatically Smaller KV Cache</div>
              <p className="text-slate-300 leading-relaxed">
                Sharing 8 KV heads across 32 Query heads (as in Llama 3) cuts both KV cache memory
                and per-token memory reads by <code className="font-mono">4×</code>.
              </p>
            </div>

            <div className="rounded-xl border border-amber-500/30 bg-amber-950/15 p-4 space-y-1.5">
              <div className="font-mono text-xs font-bold uppercase text-amber-300">
                MQA vs. GQA Trade-Off
              </div>
              <div className="font-bold text-white">Quality–Speed Sweet Spot</div>
              <p className="text-slate-300 leading-relaxed">
                One shared KV head (MQA) saves the most memory but can hurt quality; GQA recovers
                near-MHA quality and stacks cleanly with RoPE and SWA.
              </p>
            </div>
          </div>
        </div>
      }
      /* ==================== SECTION 4: INTERACTIVE EXPERIMENT ==================== */
      interactiveExperiment={
        <div className="space-y-6">
          {/* Part A: Single Interactive 3D Head-Sharing Canvas */}
          <div className="rounded-2xl border border-slate-800 bg-slate-950/85 p-4 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800/80 pb-3">
              <div className="flex flex-wrap items-center gap-2">
                <span className="text-xs font-bold text-white flex items-center gap-1.5">
                  <Sliders className="h-3.5 w-3.5 text-violet-400" />
                  3D Head Sharing (12 Query Heads Fixed)
                </span>

                <select
                  aria-label="Select Query head"
                  value={selectedHead}
                  onChange={(e) => setSelectedHead(Number(e.target.value))}
                  className="rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1 font-mono text-xs text-slate-200"
                >
                  {Array.from({ length: 12 }).map((_, h) => (
                    <option key={h} value={h}>
                      Inspect Q Head {h}
                    </option>
                  ))}
                </select>
              </div>

              <div className="rounded-lg border border-slate-800 bg-slate-900/75 px-3 py-1 font-mono text-xs text-slate-300">
                Active Mode:{' '}
                <strong className="text-cyan-300">
                  {variantLabel} (12Q / {nKvHeads}KV)
                </strong>{' '}
                · KV Compression:{' '}
                <strong className="text-emerald-300">{12 / nKvHeads}×</strong>
              </div>
            </div>

            {/* Guided 1-line starter prompt */}
            <div className="rounded-xl border border-amber-500/30 bg-amber-950/15 px-3 py-2 text-xs leading-relaxed text-amber-100/90">
              <strong className="font-mono text-amber-300 mr-1.5">Try this first:</strong>
              Step <strong className="text-white">KV Heads</strong> down from{' '}
              <code className="font-mono text-rose-300">12 (MHA)</code> →{' '}
              <code className="font-mono text-cyan-300">4 (GQA)</code> →{' '}
              <code className="font-mono text-emerald-300">1 (MQA)</code> — watch all 12 Query
              heads stay intact while the cyan KV cache blocks shrink by up to 12×.
            </div>

            {/* KV Head Count Picker */}
            <div className="flex flex-wrap items-center gap-1.5">
              <span className="text-xs font-mono text-cyan-300 mr-1">KV Heads:</span>
              {KV_HEAD_OPTIONS.map((kvh) => {
                const tag = getAttentionVariantLabel(12, kvh);
                const active = kvh === nKvHeads;
                return (
                  <button
                    key={kvh}
                    type="button"
                    onClick={() => setNKvHeads(kvh)}
                    className={`rounded-lg border px-2.5 py-1 font-mono text-xs transition-colors ${
                      active
                        ? 'border-cyan-400 bg-cyan-500/20 text-white font-bold'
                        : 'border-slate-800 bg-slate-900 text-slate-300 hover:border-slate-700'
                    }`}
                  >
                    {kvh} ({tag})
                  </button>
                );
              })}
            </div>

            <Gqa3DHeadCanvas
              nQueryHeads={12}
              nKvHeads={nKvHeads}
              selectedHead={selectedHead}
              onSelectHead={setSelectedHead}
            />
          </div>

          {/* Part B: KV Cache, Projection Params & SWA Composability Calculator */}
          <div className="rounded-2xl border border-indigo-500/30 bg-indigo-950/15 p-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <div className="flex items-center gap-1.5 text-sm font-bold text-white">
                  <Layers className="h-4 w-4 text-indigo-400" />
                  <span>KV Cache, Decode Bandwidth &amp; Projection Parameters (GPT-2 12L Scale)</span>
                </div>
                <p className="text-xs text-slate-300 mt-0.5">
                  Scaled to <strong className="text-slate-100">GPT-2 Small (12L, 12Q, d_head=64)</strong>{' '}
                  to match the 3D head diagram above (smaller than the 32L 8B-class example in
                  Section 02). Adjust context, batch size, precision, or combine with Sliding Window
                  (Chapter 2.2) to see how GQA and SWA multiply independently.
                </p>
              </div>
              <div className="rounded-xl border border-emerald-400/40 bg-emerald-950/40 px-3 py-1.5 text-right font-mono">
                <div className="text-xs text-emerald-300">KV Memory Reduction</div>
                <div className="text-base font-bold text-white">
                  {(mhaFullAtCalc.kvCacheMB / Math.max(0.001, costMetrics.kvCacheMB)).toFixed(1)}×
                  smaller
                </div>
              </div>
            </div>

            <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
              <label className="space-y-1.5 text-xs">
                <div className="flex justify-between font-mono">
                  <span className="text-slate-300">Context Length</span>
                  <span className="font-bold text-white">{(calcContext / 1024).toFixed(0)}k</span>
                </div>
                <input
                  type="range"
                  min={4096}
                  max={131072}
                  step={4096}
                  value={calcContext}
                  onChange={(e) => setCalcContext(Number(e.target.value))}
                  className="w-full accent-sky-400"
                />
              </label>

              <label className="space-y-1.5 text-xs">
                <div className="flex justify-between font-mono">
                  <span className="text-slate-300">Batch Size</span>
                  <span className="font-bold text-white">{calcBatch}</span>
                </div>
                <input
                  type="range"
                  min={1}
                  max={16}
                  step={1}
                  value={calcBatch}
                  onChange={(e) => setCalcBatch(Number(e.target.value))}
                  className="w-full accent-violet-400"
                />
              </label>

              <div className="space-y-1.5 text-xs">
                <div className="flex justify-between font-mono">
                  <span className="text-slate-300">Precision</span>
                  <span className="font-bold text-white uppercase">{calcPrecision}</span>
                </div>
                <div className="flex gap-1 font-mono text-xs">
                  {(['fp16', 'bf16', 'fp8'] as const).map((p) => (
                    <button
                      key={p}
                      type="button"
                      onClick={() => setCalcPrecision(p)}
                      className={`flex-1 rounded border py-1 uppercase ${
                        calcPrecision === p
                          ? 'border-indigo-400 bg-indigo-500/25 text-white font-bold'
                          : 'border-slate-800 bg-slate-900 text-slate-400'
                      }`}
                    >
                      {p}
                    </button>
                  ))}
                </div>
              </div>

              <div className="space-y-1.5 text-xs">
                <div className="flex justify-between font-mono">
                  <span className="text-amber-300">+ Sliding Window (2.2)</span>
                  <span className="font-bold text-white">{combineWithSwa ? 'W=4k' : 'Off'}</span>
                </div>
                <button
                  type="button"
                  onClick={() => setCombineWithSwa((v) => !v)}
                  className={`w-full rounded border py-1 font-mono text-xs transition-colors ${
                    combineWithSwa
                      ? 'border-amber-400 bg-amber-500/20 text-amber-200 font-bold'
                      : 'border-slate-800 bg-slate-900 text-slate-400 hover:text-slate-200'
                  }`}
                >
                  {combineWithSwa ? 'Combined with SWA (W=4k)' : 'Enable SWA (W=4k)'}
                </button>
              </div>
            </div>

            {/* Fixed-scale visual comparison bars */}
            <div className="grid gap-4 sm:grid-cols-2 font-mono text-xs">
              <div className="rounded-xl border border-slate-800 bg-slate-950/85 p-4 space-y-3">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-[11px] font-bold text-white">
                    KV Cache &amp; Decode Read / Token
                  </span>
                  <span className="rounded-full bg-emerald-500/15 border border-emerald-400/40 px-2 py-0.5 text-xs font-bold text-emerald-300">
                    {(mhaFullAtCalc.kvCacheMB / Math.max(0.001, costMetrics.kvCacheMB)).toFixed(1)}×
                    less
                  </span>
                </div>

                <div className="space-y-2">
                  <div className="space-y-1">
                    <div className="flex justify-between text-[11px]">
                      <span className="text-rose-300">MHA (12 KV)</span>
                      <span className="font-bold text-rose-200">
                        {formatMem(mhaFullAtCalc.kvCacheMB)}
                      </span>
                    </div>
                    <div className="h-3 w-full overflow-hidden rounded-full bg-slate-900">
                      <div
                        className="h-full rounded-full bg-rose-500/80 transition-all duration-200"
                        style={{
                          width: `${Math.max(2, Math.min(100, (mhaFullAtCalc.kvCacheMB / maxKvBarMB) * 100))}%`,
                        }}
                      />
                    </div>
                  </div>

                  <div className="space-y-1">
                    <div className="flex justify-between text-[11px]">
                      <span className="text-emerald-300">
                        {variantLabel} ({nKvHeads} KV{combineWithSwa ? ' + SWA' : ''})
                      </span>
                      <span className="font-bold text-emerald-200">
                        {formatMem(costMetrics.kvCacheMB)}
                      </span>
                    </div>
                    <div className="h-3 w-full overflow-hidden rounded-full bg-slate-900">
                      <div
                        className="h-full rounded-full bg-emerald-400 transition-all duration-200"
                        style={{
                          width: `${Math.max(2, Math.min(100, (costMetrics.kvCacheMB / maxKvBarMB) * 100))}%`,
                        }}
                      />
                    </div>
                  </div>
                </div>
              </div>

              <div className="rounded-xl border border-slate-800 bg-slate-950/85 p-4 space-y-3">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-[11px] font-bold text-white">
                    KV Projection Weights (W_K, W_V / Layer)
                  </span>
                  <span className="rounded-full bg-cyan-500/15 border border-cyan-400/40 px-2 py-0.5 text-xs font-bold text-cyan-300">
                    {costMetrics.kvReductionFactor}× fewer
                  </span>
                </div>

                <div className="space-y-2">
                  <div className="space-y-1">
                    <div className="flex justify-between text-[11px]">
                      <span className="text-rose-300">MHA (12 KV)</span>
                      <span className="font-bold text-rose-200">
                        {formatParams(costMetrics.mhaKvProjectionParamsPerLayer)} params
                      </span>
                    </div>
                    <div className="h-3 w-full overflow-hidden rounded-full bg-slate-900">
                      <div className="h-full w-full rounded-full bg-rose-500/80" />
                    </div>
                  </div>

                  <div className="space-y-1">
                    <div className="flex justify-between text-[11px]">
                      <span className="text-cyan-300">
                        {variantLabel} ({nKvHeads} KV)
                      </span>
                      <span className="font-bold text-cyan-200">
                        {formatParams(costMetrics.kvProjectionParamsPerLayer)} params
                      </span>
                    </div>
                    <div className="h-3 w-full overflow-hidden rounded-full bg-slate-900">
                      <div
                        className="h-full rounded-full bg-cyan-400 transition-all duration-200"
                        style={{
                          width: `${Math.max(4, (nKvHeads / 12) * 100)}%`,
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
      references={GQA_REFERENCES}
    />
  );
}
