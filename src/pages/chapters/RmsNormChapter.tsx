import { useEffect, useMemo, useState } from 'react';
import { Info, RotateCcw, Sliders } from 'lucide-react';
import { getChapterByRoute } from '../../app/curriculum';
import { RouteLink } from '../../app/router';
import { ChapterLayout, ChapterReference } from '../../components/chapter/ChapterLayout';
import { NormDistributionChart } from '../../components/viz2d/NormDistributionChart';
import { NormPipelineDiagram } from '../../components/viz2d/NormPipelineDiagram';
import { Norm3DComparisonCanvas } from '../../components/viz3d/Norm3DComparisonCanvas';
import { fetchPromptBundle } from '../../data/dataLoader';
import {
  applyLayerNorm,
  applyRmsNorm,
  computeVectorStats,
  perturbVector,
  vectorCosine,
} from '../../engine/norm';
import { PromptBundle } from '../../types/transformer';

const RMSNORM_REFERENCES: ChapterReference[] = [
  {
    title: 'Layer Normalization',
    authors: 'Jimmy Lei Ba, Jamie Ryan Kiros, Geoffrey E. Hinton',
    year: '2016',
    url: 'https://arxiv.org/abs/1607.06450',
    note: 'Introduced LayerNorm for stabilizing hidden-state distributions across features.',
  },
  {
    title: 'Root Mean Square Layer Normalization',
    authors: 'Biao Zhang, Rico Sennrich',
    year: '2019',
    url: 'https://arxiv.org/abs/1910.07467',
    note: 'Showed that re-scaling invariance—not re-centering—drives most of LayerNorm’s benefit, reducing overhead.',
  },
  {
    title: 'LLaMA: Open and Efficient Foundation Language Models',
    authors: 'Hugo Touvron, Thibaut Lavril, Gautier Izacard, et al.',
    year: '2023',
    url: 'https://arxiv.org/abs/2302.13971',
    note: 'Adopted Pre-RMSNorm across modern open-weight decoder Transformers.',
  },
];

export default function RmsNormChapter() {
  const chapter = getChapterByRoute('/part-4/rmsnorm')!;

  const [gpt2Bundle, setGpt2Bundle] = useState<PromptBundle | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);

  // Interactive experiment state
  const [selectedLayer, setSelectedLayer] = useState(6);
  const [selectedTokenIdx, setSelectedTokenIdx] = useState(4);
  const [meanShift, setMeanShift] = useState(0.0);
  const [scaleMult, setScaleMult] = useState(1.0);

  useEffect(() => {
    let cancelled = false;
    fetchPromptBundle('pronoun-resolution')
      .then((bundle) => {
        if (!cancelled) setGpt2Bundle(bundle);
      })
      .catch((err) => {
        if (!cancelled) {
          setLoadError(err instanceof Error ? err.message : 'Failed to load GPT-2 hidden states.');
        }
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const step0 = gpt2Bundle?.steps[0] ?? null;
  const safeTokIdx = step0 ? Math.min(selectedTokenIdx, step0.seqLen - 1) : 0;

  const baseHidden = useMemo(() => {
    const slice = step0?.layers[selectedLayer]?.residPostSlice[safeTokIdx];
    return slice ?? Array.from({ length: 24 }, (_, i) => Math.sin(i * 0.7) * 0.4);
  }, [step0, selectedLayer, safeTokIdx]);

  const perturbedVec = useMemo(
    () => perturbVector(baseHidden, meanShift, scaleMult),
    [baseHidden, meanShift, scaleMult]
  );

  const lnVec = useMemo(() => applyLayerNorm(perturbedVec), [perturbedVec]);
  const rmsVec = useMemo(() => applyRmsNorm(perturbedVec), [perturbedVec]);

  const rawStats = useMemo(() => computeVectorStats(perturbedVec), [perturbedVec]);
  const lnStats = useMemo(() => computeVectorStats(lnVec), [lnVec]);
  const rmsStats = useMemo(() => computeVectorStats(rmsVec), [rmsVec]);
  const lnRmsCosine = useMemo(() => vectorCosine(lnVec, rmsVec), [lnVec, rmsVec]);

  if (loadError) {
    return (
      <div className="mx-auto max-w-3xl px-4 py-16">
        <div className="rounded-2xl border border-rose-500/50 bg-rose-950/40 p-6 text-rose-100">
          <div className="font-bold">Failed to load GPT-2 hidden states</div>
          <p className="mt-1 text-xs opacity-90">{loadError}</p>
        </div>
      </div>
    );
  }

  return (
    <ChapterLayout
      chapter={chapter}
      dataNote="Input vectors are real GPT-2 Small (124M) residual-stream hidden states (24D slices per layer/token). LayerNorm and RMSNorm are computed live in TypeScript. Note: choosing LayerNorm vs. RMSNorm is primarily an efficiency/simplicity trade-off—do not attribute overall model quality differences solely to the norm type."
      introNote={
        <div className="rounded-2xl border border-amber-400/35 bg-amber-950/20 px-5 py-4 flex items-start gap-3.5">
          <Info className="h-5 w-5 shrink-0 text-amber-300 mt-0.5" />
          <div className="space-y-1.5 text-sm leading-relaxed text-slate-200">
            <div className="font-mono text-xs font-bold uppercase tracking-wider text-amber-300">
              Note · Optional Math Details
            </div>
            <p>
              Normalization math can feel dry or technical. If the details feel heavy,{' '}
              <strong className="text-white">
                don&apos;t worry—feel free to skip ahead to{' '}
                <RouteLink
                  to="/part-4/swiglu"
                  className="underline decoration-amber-400/70 underline-offset-2 text-amber-200 hover:text-white transition-colors"
                >
                  Chapter 4.2 (GELU vs. SwiGLU FFN)
                </RouteLink>
              </strong>
              . Everything that follows is easy to follow without memorizing these equations.
            </p>
            <p className="text-slate-300">
              All you really need to remember is one core takeaway:{' '}
              <strong className="text-white">
                RMSNorm is simply a faster, lighter version of GPT-2&apos;s LayerNorm—it removes an
                unnecessary step while keeping the model just as stable.
              </strong>
            </p>
          </div>
        </div>
      }
      /* ==================== SECTION 1: THE ORIGINAL DESIGN ==================== */
      originalDesign={
        <div className="max-w-3xl space-y-3 text-[15px] leading-7 text-slate-200">
          <p>
            As a token vector passes through dozens of layers, its numbers can easily blow up or
            shrink to near zero. To keep them in a healthy range,{' '}
            <strong className="text-white">GPT-2</strong> applies{' '}
            <strong className="text-sky-300">Layer Normalization (LayerNorm)</strong> before every
            Attention and FFN sub-layer.
          </p>
          <p className="max-w-3xl text-[15px] leading-7 text-slate-200">
            For each token&apos;s vector <code className="font-mono">x</code>, LayerNorm does two
            steps: <strong className="text-slate-200">centering</strong> it around zero (subtracting
            the mean <code className="font-mono">μ</code>) and{' '}
            <strong className="text-slate-200">rescaling</strong> its spread to 1 (dividing by
            standard deviation <code className="font-mono">σ</code>), then applying a learned scale{' '}
            <code className="font-mono">γ</code> and shift <code className="font-mono">β</code>.
          </p>
        </div>
      }
      /* ==================== SECTION 2: THE PROBLEM ==================== */
      theProblem={
        <div className="rounded-2xl border border-rose-500/30 bg-rose-950/15 p-5 space-y-4">
          <div>
            <div className="text-base font-bold text-white">
              Why LayerNorm Adds Unnecessary Overhead in Deep LLMs
            </div>
            <p className="max-w-3xl text-sm leading-relaxed text-slate-300 mt-1.5">
              Normalization is limited by GPU memory speed rather than math speed—and LayerNorm pays
              extra trips to memory at every block:
            </p>
          </div>

          <div className="grid gap-4 md:grid-cols-3 text-sm">
            <div className="rounded-xl border border-rose-500/30 bg-slate-950/80 p-4 space-y-1.5">
              <div className="font-mono text-xs font-bold uppercase text-rose-300">
                2 Scans per Vector
              </div>
              <div className="font-bold text-white">Wait for Mean Before Spread</div>
              <p className="text-slate-300 leading-relaxed">
                To compute spread (<code className="font-mono">σ²</code>), the GPU must first finish
                summing the mean (<code className="font-mono">μ</code>) across every dimension—two
                separate reductions instead of one.
              </p>
            </div>

            <div className="rounded-xl border border-rose-500/30 bg-slate-950/80 p-4 space-y-1.5">
              <div className="font-mono text-xs font-bold uppercase text-rose-300">
                2× Per Transformer Block
              </div>
              <div className="font-bold text-white">64–160 Calls per Token</div>
              <p className="text-slate-300 leading-relaxed">
                In a 32- to 80-layer LLM, LayerNorm runs twice per layer on every single token, so
                small per-call delays add up fast.
              </p>
            </div>

            <div className="rounded-xl border border-rose-500/30 bg-slate-950/80 p-4 space-y-1.5">
              <div className="font-mono text-xs font-bold uppercase text-rose-300">
                Mean Centering + Bias
              </div>
              <div className="font-bold text-white">Work That Barely Helps?</div>
              <p className="text-slate-300 leading-relaxed">
                Subtracting <code className="font-mono">μ</code> and adding learned bias{' '}
                <code className="font-mono">β</code> adds extra memory traffic—even though keeping
                the overall scale bounded does most of the stabilizing.
              </p>
            </div>
          </div>
        </div>
      }
      /* ==================== SECTION 3: THE INNOVATION ==================== */
      theInnovation={
        <div className="space-y-4">
          <p className="max-w-3xl text-[15px] leading-7 text-slate-200">
            <strong className="text-white">RMSNorm (Root Mean Square Layer Normalization)</strong>{' '}
            skips mean centering (<code className="font-mono text-rose-300">x − μ</code>) and the
            bias term (<code className="font-mono text-rose-300">+ β</code>) completely—just
            rescaling the vector by its overall magnitude (its Root Mean Square).
          </p>

          <NormPipelineDiagram />

          {/* 3 Crisp Concrete Benefits */}
          <div className="grid gap-4 md:grid-cols-3 text-sm">
            <div className="rounded-xl border border-emerald-500/30 bg-emerald-950/15 p-4 space-y-1.5">
              <div className="font-mono text-xs font-bold uppercase text-emerald-300">
                1 Scan Instead of 2
              </div>
              <div className="font-bold text-white">Half the GPU Reductions</div>
              <p className="text-slate-300 leading-relaxed">
                No waiting to compute mean <code className="font-mono">μ</code> first—the GPU just
                sums the squares in a single pass and rescales.
              </p>
            </div>

            <div className="rounded-xl border border-emerald-500/30 bg-emerald-950/15 p-4 space-y-1.5">
              <div className="font-mono text-xs font-bold uppercase text-emerald-300">
                No Bias Vector (β)
              </div>
              <div className="font-bold text-white">Simpler, Faster GPU Kernels</div>
              <p className="text-slate-300 leading-relaxed">
                Dropping mean subtraction and <code className="font-mono">β</code> reduces memory
                round-trips and makes it easier to fuse residual addition + normalization into one
                fast GPU op.
              </p>
            </div>

            <div className="rounded-xl border border-emerald-500/30 bg-emerald-950/15 p-4 space-y-1.5">
              <div className="font-mono text-xs font-bold uppercase text-emerald-300">
                Scale Invariance Kept
              </div>
              <div className="font-bold text-white">Same Stability, Less Work</div>
              <p className="text-slate-300 leading-relaxed">
                Still keeps vector magnitudes tightly controlled across 32–128 layers, giving real
                normalization speedups with matching model quality (Zhang &amp; Sennrich, 2019).
              </p>
            </div>
          </div>
        </div>
      }
      /* ==================== SECTION 4: INTERACTIVE EXPERIMENT ==================== */
      interactiveExperiment={
        <div className="space-y-5">
          <div className="rounded-2xl border border-slate-800 bg-slate-950/85 p-4 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800/80 pb-3">
              <div className="flex flex-wrap items-center gap-2">
                <span className="text-xs font-bold text-white flex items-center gap-1.5">
                  <Sliders className="h-3.5 w-3.5 text-emerald-400" />
                  Live Normalization Lab (Real GPT-2 Hidden States)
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
              </div>

              <div className="flex items-center gap-2">
                <span className="rounded-lg border border-slate-800 bg-slate-900/75 px-2.5 py-1 font-mono text-xs text-slate-300">
                  Cosine(LN, RMS):{' '}
                  <strong className="text-emerald-300">{lnRmsCosine.toFixed(4)}</strong>
                </span>
                <button
                  type="button"
                  onClick={() => {
                    setMeanShift(0);
                    setScaleMult(1);
                  }}
                  className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1 text-xs text-slate-300 hover:text-white"
                >
                  <RotateCcw className="h-3 w-3" />
                  <span>Reset</span>
                </button>
              </div>
            </div>

            {/* Token Picker */}
            {step0 && (
              <div className="flex flex-wrap items-center gap-1.5">
                <span className="text-xs font-mono text-slate-400 mr-1">GPT-2 Token:</span>
                {step0.tokens.map((tok, idx) => (
                  <button
                    key={`norm-tok-${idx}`}
                    type="button"
                    onClick={() => setSelectedTokenIdx(idx)}
                    className={`rounded-md border px-2 py-0.5 font-mono text-xs transition-colors ${
                      idx === safeTokIdx
                        ? 'border-emerald-400 bg-emerald-500/20 text-white font-bold'
                        : 'border-slate-800 bg-slate-900 text-slate-300 hover:border-slate-700'
                    }`}
                  >
                    {tok.visibleToken}
                  </button>
                ))}
              </div>
            )}

            {/* Interactive Perturbation Sliders */}
            <div className="grid gap-4 sm:grid-cols-2">
              <label className="space-y-1.5 text-xs">
                <div className="flex justify-between font-mono">
                  <span className="text-amber-300">Shift Input Mean (+Δμ)</span>
                  <span className="font-bold text-white">
                    {meanShift >= 0 ? `+${meanShift.toFixed(2)}` : meanShift.toFixed(2)}
                  </span>
                </div>
                <input
                  type="range"
                  min={-2.0}
                  max={2.0}
                  step={0.1}
                  value={meanShift}
                  onChange={(e) => setMeanShift(Number(e.target.value))}
                  className="w-full accent-amber-400"
                />
                <div className="text-xs text-slate-400">
                  Drag to see LayerNorm cancel the shift (μ stays 0) while RMSNorm keeps it!
                </div>
              </label>

              <label className="space-y-1.5 text-xs">
                <div className="flex justify-between font-mono">
                  <span className="text-sky-300">Scale Input Magnitude (×α)</span>
                  <span className="font-bold text-white">{scaleMult.toFixed(2)}×</span>
                </div>
                <input
                  type="range"
                  min={0.2}
                  max={3.0}
                  step={0.1}
                  value={scaleMult}
                  onChange={(e) => setScaleMult(Number(e.target.value))}
                  className="w-full accent-sky-400"
                />
                <div className="text-xs text-slate-400">
                  Both LayerNorm and RMSNorm are scale-invariant (outputs stay identical when Δμ=0).
                </div>
              </label>
            </div>

            {/* 3D Side-by-Side VectorPillar Comparison */}
            <Norm3DComparisonCanvas
              rawVec={perturbedVec}
              layerNormVec={lnVec}
              rmsNormVec={rmsVec}
              rawMean={rawStats.mean}
              lnMean={lnStats.mean}
              rmsMean={rmsStats.mean}
            />

            {/* 2D Distribution Histograms & Live Stats */}
            <NormDistributionChart
              rawVec={perturbedVec}
              lnVec={lnVec}
              rmsVec={rmsVec}
              rawStats={rawStats}
              lnStats={lnStats}
              rmsStats={rmsStats}
            />
          </div>
        </div>
      }
      references={RMSNORM_REFERENCES}
    />
  );
}
