import { useEffect, useMemo, useState } from 'react';
import { Info, RotateCw } from 'lucide-react';
import { getChapterByRoute } from '../../app/curriculum';
import { RouteLink } from '../../app/router';
import { BeforeAfterCompare } from '../../components/chapter/BeforeAfterCompare';
import { ChapterLayout, ChapterReference } from '../../components/chapter/ChapterLayout';
import { RopeDotProductChart } from '../../components/viz2d/RopeDotProductChart';
import { RopePipelineDiagram } from '../../components/viz2d/RopePipelineDiagram';
import { RopePlaneVisualizer } from '../../components/viz2d/RopePlaneVisualizer';
import {
  Gpt2Additive3DCanvas,
  RopeAttention3DCanvas,
} from '../../components/viz3d/Rope3DComparisonCanvas';
import { fetchPromptBundle } from '../../data/dataLoader';
import { fetchModernRopeBundle, ModernRopeBundle } from '../../data/ropeDataLoader';
import {
  applyRoPE,
  computeRelativeDotSweep,
  dotProduct,
} from '../../engine/rope';
import { PromptBundle } from '../../types/transformer';

const INNOVATION_STEP_NOTES = [
  'Pure Word Meaning: Unlike GPT-2, RoPE never adds E_pos to token embeddings—tokens enter Layer 0 carrying only their word meaning.',
  'Project Q, K, V: Inside each attention layer, each token vector is split into Query (Q), Key (K), and Value (V) vectors for every head.',
  'Rotate Q & K (Leave V Alone): Each 2D pair of numbers in Q and K is rotated by an angle tied to its position (m·θ_i and n·θ_i). V bypasses rotation completely.',
  'Relative Distance (m − n): Rotating two vectors preserves their lengths and makes their dot product depend only on the angle gap between them—pure relative distance (m − n), since R_mᵀ R_n = R_{n−m}.',
];

const ROPE_REFERENCES: ChapterReference[] = [
  {
    title: 'RoFormer: Enhanced Transformer with Rotary Position Embedding',
    authors: 'Jianlin Su, Yu Lu, Shengfeng Pan, Ahmed Murtadha, Bo Wen, Yunfeng Liu',
    year: '2021',
    url: 'https://arxiv.org/abs/2104.09864',
    note: 'Original paper introducing RoPE and proving relative position dependence in Q·K.',
  },
  {
    title: 'Language Models are Unsupervised Multitask Learners (GPT-2)',
    authors: 'Alec Radford, Jeffrey Wu, Rewon Child, David Luan, Dario Amodei, Ilya Sutskever',
    year: '2019',
    url: 'https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf',
    note: 'Baseline learned absolute positional embeddings (1,024-token context limit).',
  },
  {
    title: 'YaRN: Efficient Context Window Extension of Large Language Models',
    authors: 'Bowen Peng, Jeffrey Quesnelle, Honglu Fan, Enrico Shippole',
    year: '2023',
    url: 'https://arxiv.org/abs/2309.00071',
    note: 'Demonstrates why naive RoPE extrapolation fails and introduces frequency-band scaling.',
  },
  {
    title: 'Qwen2.5 Technical Report',
    authors: 'Qwen Team',
    year: '2024',
    url: 'https://arxiv.org/abs/2412.15115',
    note: 'Reference architecture for the real Qwen2.5-0.5B pre/post-RoPE activations used in this chapter.',
  },
];

const BASE_THETA_PRESETS = [
  { label: '10,000 (Classic)', value: 10_000 },
  { label: '500,000 (Llama 3)', value: 500_000 },
  { label: '1,000,000 (Qwen2.5)', value: 1_000_000 },
];

export default function RopeChapter() {
  const chapter = getChapterByRoute('/part-2/rope')!;

  const [gpt2Bundle, setGpt2Bundle] = useState<PromptBundle | null>(null);
  const [modernBundle, setModernBundle] = useState<ModernRopeBundle | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);

  // Section 2 interactive state
  const gpt2TokenIdx = 4;
  const posBlend = 1.0;
  const [testContextLen, setTestContextLen] = useState(1536);

  // Section 3 active stage in 2D pipeline diagram (default to step 2: RoPE on Q & K)
  const [diagramStep, setDiagramStep] = useState(2);

  // Section 4 interactive experiment state
  const [selectedLayerIdx, setSelectedLayerIdx] = useState(0);
  const [selectedHeadIdx, setSelectedHeadIdx] = useState(0);
  const [selectedTokenIdx, setSelectedTokenIdx] = useState(1); // " cat" at pos 1
  const [queryPos, setQueryPos] = useState(8); // " cat" at pos 8
  const [keyPos, setKeyPos] = useState(1); // " cat" at pos 1
  const [pairIndex, setPairIndex] = useState(0);
  const [baseTheta, setBaseTheta] = useState(10_000);

  // Play animation for Section 4 (sweeping Query position m)
  const [isSweeping, setIsSweeping] = useState(false);
  const [sweepSpeed, setSweepSpeed] = useState(1);

  useEffect(() => {
    let cancelled = false;
    Promise.all([
      fetchPromptBundle('pronoun-resolution'),
      fetchModernRopeBundle(),
    ])
      .then(([gpt2, modern]) => {
        if (cancelled) return;
        setGpt2Bundle(gpt2);
        setModernBundle(modern);
      })
      .catch((err) => {
        if (cancelled) return;
        setLoadError(err instanceof Error ? err.message : 'Failed to load chapter activations.');
      });
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    if (!isSweeping) return;
    const id = window.setInterval(() => {
      setQueryPos((prev) => (prev >= 20 ? 0 : prev + 1));
    }, Math.max(180, 700 / sweepSpeed));
    return () => window.clearInterval(id);
  }, [isSweeping, sweepSpeed]);

  const gpt2Step = gpt2Bundle?.steps[0] ?? null;
  const safeGpt2Idx = gpt2Step ? Math.min(gpt2TokenIdx, gpt2Step.seqLen - 1) : 0;
  const gpt2Tok = gpt2Step?.tokens[safeGpt2Idx];
  const gpt2Emb = gpt2Step?.embeddings[safeGpt2Idx];

  const activeLayer = modernBundle?.layers[selectedLayerIdx] ?? null;
  const activeHead = activeLayer?.heads[selectedHeadIdx] ?? null;
  const effectiveTheta = baseTheta;
  const pairing = modernBundle?.model.ropePairing ?? 'half-split';

  const qBase = useMemo(
    () => activeHead?.qBeforeRope[selectedTokenIdx] ?? Array(64).fill(0),
    [activeHead, selectedTokenIdx]
  );
  const kBase = useMemo(
    () => activeHead?.kBeforeRope[selectedTokenIdx] ?? Array(64).fill(0),
    [activeHead, selectedTokenIdx]
  );
  const vVec = useMemo(
    () => activeHead?.v[selectedTokenIdx] ?? Array(64).fill(0),
    [activeHead, selectedTokenIdx]
  );

  const qRot = useMemo(
    () => applyRoPE(qBase, queryPos, effectiveTheta, pairing),
    [qBase, queryPos, effectiveTheta, pairing]
  );
  const kRot = useMemo(
    () => applyRoPE(kBase, keyPos, effectiveTheta, pairing),
    [kBase, keyPos, effectiveTheta, pairing]
  );

  const dotSweep = useMemo(
    () => computeRelativeDotSweep(qBase, kBase, queryPos, 20, effectiveTheta, pairing),
    [qBase, kBase, queryPos, effectiveTheta, pairing]
  );

  const shiftProof = useMemo(() => {
    const shiftDelta = 16;
    const invSqrtD = 1 / Math.sqrt(qBase.length || 64);
    const orig = dotProduct(qRot, kRot) * invSqrtD;
    const shifted =
      dotProduct(
        applyRoPE(qBase, queryPos + shiftDelta, effectiveTheta, pairing),
        applyRoPE(kBase, keyPos + shiftDelta, effectiveTheta, pairing)
      ) * invSqrtD;
    return { shiftDelta, originalDot: orig, shiftedDot: shifted };
  }, [qBase, kBase, qRot, kRot, queryPos, keyPos, effectiveTheta, pairing]);

  if (loadError) {
    return (
      <div className="mx-auto max-w-3xl px-4 py-16">
        <div className="rounded-2xl border border-rose-500/50 bg-rose-950/40 p-6 text-rose-100">
          <div className="font-bold">Failed to load RoPE chapter activations</div>
          <p className="mt-1 text-xs opacity-90">{loadError}</p>
        </div>
      </div>
    );
  }

  return (
    <ChapterLayout
      chapter={chapter}
      dataNote="GPT-2 embeddings come from real GPT-2 Small (124M) activations. Pre-RoPE Q, K, and unrotated V vectors come from real Qwen2.5-0.5B activations; interactive position/θ overrides apply the exact RoPE rotation operator in TypeScript."
      introNote={
        <div className="rounded-2xl border border-amber-400/35 bg-amber-950/20 px-5 py-4 flex items-start gap-3.5">
          <Info className="h-5 w-5 shrink-0 text-amber-300 mt-0.5" />
          <div className="space-y-1.5 text-sm leading-relaxed text-slate-200">
            <div className="font-mono text-xs font-bold uppercase tracking-wider text-amber-300">
              Note · Most Math-Heavy Chapter
            </div>
            <p>
              This chapter is mathematically the toughest and most abstract part of the entire
              curriculum. If the rotation math starts feeling overwhelming,{' '}
              <strong className="text-white">
                don&apos;t give up—feel free to skip ahead to{' '}
                <RouteLink
                  to="/part-2/swa"
                  className="underline decoration-amber-400/70 underline-offset-2 text-amber-200 hover:text-white transition-colors"
                >
                  Chapter 2.2 (Sliding Window Attention)
                </RouteLink>
              </strong>
              . Everything that follows is much more intuitive and doesn&apos;t require mastering
              these equations.
            </p>
            <p className="text-slate-300">
              All you really need to remember is one core takeaway:{' '}
              <strong className="text-white">
                the absolute positional embeddings used in GPT-2 break down when inputs exceed their
                fixed pre-defined length, and RoPE was invented to solve that problem.
              </strong>
            </p>
          </div>
        </div>
      }
      /* ==================== SECTION 1: THE ORIGINAL DESIGN ==================== */
      originalDesign={
        <div className="max-w-3xl space-y-3 text-[15px] leading-7 text-slate-200">
          <p>
            On its own, Self-Attention has no built-in sense of word order—it sees a sentence as an
            unordered bag of tokens unless we inject position information. In{' '}
            <strong className="text-white">GPT-2 (2019)</strong>, the model learns a fixed 1,024-row
            lookup table (<code className="font-mono text-amber-300">W_pos</code>, 1,024 × 768) and{' '}
            <strong className="text-white">adds</strong> each slot&apos;s vector directly to the
            token embedding before Layer 0.
          </p>
          <p className="max-w-3xl text-[15px] leading-7 text-slate-200">
            For every slot <code className="font-mono">m</code> (from 0 to 1,023), the input
            entering the first Transformer block is simply{' '}
            <code className="font-mono text-slate-200">H₀[m] = E_tok + E_pos[m]</code>—blending word
            meaning and absolute slot number into a single vector from the very start.
          </p>
        </div>
      }
      /* ==================== SECTION 2: THE PROBLEM ==================== */
      theProblem={
        <div className="space-y-4">
          <div className="grid gap-4 lg:grid-cols-2">
            {/* Problem 1: Hard Context Ceiling */}
            <div className="rounded-2xl border border-rose-500/30 bg-rose-950/15 p-5 space-y-4">
              <div className="flex items-center justify-between gap-2">
                <div className="text-base font-bold text-white">
                  1. Hard Context Wall at 1,024 Tokens
                </div>
                <span className="rounded-full bg-rose-500/20 border border-rose-400/40 px-2 py-0.5 font-mono text-xs text-rose-200">
                  GPT-2 max_pos = 1024
                </span>
              </div>

              <p className="text-sm leading-relaxed text-slate-200">
                Because <code className="font-mono text-amber-300">W_pos</code> is a fixed learned
                matrix of 1,024 rows, GPT-2 literally has{' '}
                <strong className="text-white">no vector</strong> for position 1,024 or beyond. Drag
                the sequence length below to see where the table runs out:
              </p>

              <div className="space-y-2">
                <div className="flex justify-between font-mono text-xs">
                  <span className="text-slate-300">Requested Sequence Length</span>
                  <span
                    className={
                      testContextLen > 1024 ? 'text-rose-300 font-bold' : 'text-emerald-300 font-bold'
                    }
                  >
                    {testContextLen.toLocaleString()} tokens
                  </span>
                </div>
                <input
                  type="range"
                  min={256}
                  max={4096}
                  step={128}
                  value={testContextLen}
                  onChange={(e) => setTestContextLen(Number(e.target.value))}
                  className="w-full accent-rose-400"
                />
                {/* Visual Capacity Bar */}
                <div className="h-3 w-full overflow-hidden rounded-full bg-slate-900 border border-slate-800 flex">
                  <div
                    className="bg-emerald-500/75 h-full transition-all"
                    style={{ width: `${Math.min(100, (1024 / testContextLen) * 100)}%` }}
                  />
                  {testContextLen > 1024 && (
                    <div className="bg-rose-500/80 h-full flex-1" />
                  )}
                </div>
                <div className="flex justify-between text-xs font-mono text-slate-400">
                  <span>Covered by W_pos: {Math.min(testContextLen, 1024)}</span>
                  <span className={testContextLen > 1024 ? 'text-rose-300' : 'text-slate-400'}>
                    Undefined rows: {Math.max(0, testContextLen - 1024)}
                  </span>
                </div>
              </div>
            </div>

            {/* Problem 2: Absolute Position != Relative Distance */}
            <div className="rounded-2xl border border-slate-800 bg-slate-950/75 p-5 space-y-4">
              <div className="text-base font-bold text-white">
                2. Absolute Position ≠ Relative Distance
              </div>
              <p className="text-sm leading-relaxed text-slate-200">
                Whether the phrase <strong className="text-white">&ldquo;The cat sat&rdquo;</strong>{' '}
                appears at the very start of a prompt or 500 tokens later, the relationship between{' '}
                <code className="font-mono text-sky-300">&ldquo;sat&rdquo;</code> and{' '}
                <code className="font-mono text-sky-300">&ldquo;cat&rdquo;</code> is identical:{' '}
                <strong className="text-amber-300">1 token apart (Δ = 1)</strong>. Because GPT-2 adds
                a different learned vector <code className="font-mono text-amber-300">E_pos[m]</code>{' '}
                at every absolute index, it has to re-learn the same local patterns across different
                positions.
              </p>

              <div className="space-y-2.5 rounded-xl border border-slate-800 bg-slate-900/70 p-3.5 font-mono text-xs">
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-1.5">
                    <span className="rounded bg-slate-800 px-1.5 py-0.5 text-slate-300">pos 0: The</span>
                    <span className="rounded bg-emerald-500/15 border border-emerald-500/40 px-1.5 py-0.5 text-emerald-300">
                      pos 1: cat
                    </span>
                    <span className="rounded bg-violet-500/15 border border-violet-500/40 px-1.5 py-0.5 text-violet-300">
                      pos 2: sat
                    </span>
                  </div>
                  <span className="text-amber-300 font-bold">Δ = 2 − 1 = 1</span>
                </div>

                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-1.5">
                    <span className="rounded bg-slate-800 px-1.5 py-0.5 text-slate-300">pos 500: The</span>
                    <span className="rounded bg-emerald-500/15 border border-emerald-500/40 px-1.5 py-0.5 text-emerald-300">
                      pos 501: cat
                    </span>
                    <span className="rounded bg-violet-500/15 border border-violet-500/40 px-1.5 py-0.5 text-violet-300">
                      pos 502: sat
                    </span>
                  </div>
                  <span className="text-amber-300 font-bold">Δ = 502 − 501 = 1</span>
                </div>

                <div className="border-t border-slate-800 pt-2 text-xs font-sans text-slate-400">
                  Attention cares about <strong className="text-slate-200">relative offset (m − n)</strong>,
                  not whether a sentence starts at token #0 or token #500.
                </div>
              </div>
            </div>
          </div>

          {/* Problem 3: Additive Mixing (distinct from Problems 1 & 2 above) */}
          <div className="rounded-2xl border border-rose-500/30 bg-slate-950/80 p-4 flex flex-col sm:flex-row sm:items-center justify-between gap-3 text-sm">
            <div className="space-y-1">
              <div className="flex items-center gap-2">
                <span className="font-mono text-xs font-bold uppercase text-rose-300">
                  3. Additive Mixing
                </span>
                <span className="font-bold text-white">Meaning &amp; Position Blended Together</span>
              </div>
              <p className="text-slate-300 leading-relaxed">
                Adding <code className="font-mono">E_tok + E_pos</code> before Layer 0 mixes word
                meaning and slot number into the exact same vector—even inside Value (
                <code className="font-mono">V</code>) vectors, which shouldn&apos;t need position
                noise.
              </p>
            </div>
          </div>
        </div>
      }
      /* ==================== SECTION 3: THE INNOVATION ==================== */
      theInnovation={
        <div className="space-y-4">
          <p className="max-w-3xl text-[15px] leading-7 text-slate-200">
            <strong className="text-white">Rotary Position Embedding (RoPE)</strong> removes the
            input position table completely. Instead, inside each Attention layer, it pairs up the
            numbers in <code className="font-mono text-violet-300">Q</code> and{' '}
            <code className="font-mono text-cyan-300">K</code> into{' '}
            <code className="font-mono">d_head / 2</code> 2D clocks and rotates each pair by an
            angle proportional to the token&apos;s position (<code className="font-mono text-amber-300">m · θ_i</code>).
            Crucially, <strong className="text-emerald-300">V is NOT rotated</strong>.
          </p>

          {/* Interactive Visual Attention Pipeline Diagram */}
          <RopePipelineDiagram activeStep={diagramStep} onSelectStep={setDiagramStep} />
          <p className="text-sm leading-relaxed text-slate-300">
            <span className="font-mono text-amber-300 mr-1.5">Click any block above:</span>
            {INNOVATION_STEP_NOTES[diagramStep]}
          </p>

          <div className="grid gap-4 md:grid-cols-3 text-sm">
            <div className="rounded-xl border border-emerald-500/30 bg-emerald-950/15 p-4 space-y-1.5">
              <div className="font-mono text-xs font-bold uppercase text-emerald-300">
                Angle Gap = Distance
              </div>
              <div className="font-bold text-white">Pure Relative Attention Score</div>
              <p className="text-slate-300 leading-relaxed">
                Rotating <code className="font-mono">Q</code> by <code className="font-mono">m·θ_i</code>{' '}
                and <code className="font-mono">K</code> by <code className="font-mono">n·θ_i</code>{' '}
                means their dot product <code className="font-mono">Q_m · K_n</code> depends only
                on how far apart they are (<code className="font-mono">m − n</code>).
              </p>
            </div>

            <div className="rounded-xl border border-emerald-500/30 bg-emerald-950/15 p-4 space-y-1.5">
              <div className="font-mono text-xs font-bold uppercase text-emerald-300">
                Value Untouched
              </div>
              <div className="font-bold text-white">Pure Word Meaning in V</div>
              <p className="text-slate-300 leading-relaxed">
                Position is encoded only in <code className="font-mono">Q</code> and{' '}
                <code className="font-mono">K</code> where tokens match—leaving token embeddings and{' '}
                <code className="font-mono">V</code> vectors focused purely on meaning.
              </p>
            </div>

            <div className="rounded-xl border border-amber-500/30 bg-amber-950/15 p-4 space-y-1.5">
              <div className="font-mono text-xs font-bold uppercase text-amber-300">
                Context Extension
              </div>
              <div className="font-bold text-white">Still Needs Scaling Past Train Length</div>
              <p className="text-slate-300 leading-relaxed">
                RoPE removes the hard lookup wall, yet unseen rotation angles still degrade beyond
                training length—requiring larger base <code className="font-mono">θ</code> or YaRN
                scaling.
              </p>
            </div>
          </div>
        </div>
      }
      /* ==================== SECTION 4: INTERACTIVE EXPERIMENT ==================== */
      interactiveExperiment={
        <div className="space-y-5">
          {/* Interactive Controls Deck */}
          <div className="rounded-2xl border border-slate-800 bg-slate-950/85 p-4 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800/80 pb-3">
              <div className="flex flex-wrap items-center gap-2">
                <span className="text-xs font-bold text-white flex items-center gap-1.5">
                  <RotateCw className="h-3.5 w-3.5 text-amber-400" />
                  RoPE Interactive Lab
                </span>

                {modernBundle && (
                  <>
                    <select
                      aria-label="Select Qwen2.5 layer"
                      value={selectedLayerIdx}
                      onChange={(e) => setSelectedLayerIdx(Number(e.target.value))}
                      className="rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1 font-mono text-xs text-slate-200"
                    >
                      {modernBundle.layers.map((l, idx) => (
                        <option key={l.layer} value={idx}>
                          Layer {l.layer} / {modernBundle.model.nLayers - 1}
                        </option>
                      ))}
                    </select>

                    <select
                      aria-label="Select Qwen2.5 head"
                      value={selectedHeadIdx}
                      onChange={(e) => setSelectedHeadIdx(Number(e.target.value))}
                      className="rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1 font-mono text-xs text-slate-200"
                    >
                      {activeLayer?.heads.map((h, idx) => (
                        <option key={h.qHead} value={idx}>
                          Head {h.qHead}
                        </option>
                      ))}
                    </select>
                  </>
                )}
              </div>

              {/* Playback controls for sweeping m */}
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => setIsSweeping((s) => !s)}
                  title="Automatically step Query position (m) from 0 to 20 to watch Q rotate"
                  className="rounded-lg bg-indigo-600 px-3 py-1 text-xs font-bold text-white hover:bg-indigo-500 transition-colors"
                >
                  {isSweeping ? 'Pause' : 'Animate Position (m)'}
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setIsSweeping(false);
                    setQueryPos(8);
                    setKeyPos(1);
                    setPairIndex(0);
                    setBaseTheta(10_000);
                  }}
                  className="rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1 text-xs text-slate-300 hover:text-white"
                >
                  Reset
                </button>
                <div className="hidden sm:flex items-center gap-1 font-mono text-xs">
                  {[0.5, 1, 2].map((sp) => (
                    <button
                      key={sp}
                      type="button"
                      onClick={() => setSweepSpeed(sp)}
                      className={`rounded px-1.5 py-0.5 border ${
                        sweepSpeed === sp
                          ? 'border-indigo-400 bg-indigo-500/20 text-indigo-200'
                          : 'border-slate-800 text-slate-400'
                      }`}
                    >
                      {sp}x
                    </button>
                  ))}
                </div>
              </div>
            </div>

            {/* Guided 1-line starter prompt for first-time learners */}
            <div className="rounded-xl border border-amber-500/30 bg-amber-950/15 px-3 py-2 text-xs leading-relaxed text-amber-100/90">
              <strong className="font-mono text-amber-300 mr-1.5">Try this first:</strong>
              Click <strong className="text-white">Animate Position (m)</strong> or drag{' '}
              <code className="font-mono text-violet-300">m</code> and{' '}
              <code className="font-mono text-cyan-300">n</code> together by the same amount — watch
              the vectors spin while the <code className="font-mono text-emerald-300">Q·K</code>{' '}
              dot product stays locked whenever <code className="font-mono">m − n</code> is unchanged.
            </div>

            {/* Token Picker from Qwen2.5 prompt (highlighting repeated " cat") */}
            {modernBundle && (
              <div className="flex flex-wrap items-center gap-1.5">
                <span className="text-xs font-mono text-slate-400 mr-1">
                  Qwen2.5 Token (Base Q/K/V):
                </span>
                {modernBundle.tokens.map((tok, idx) => {
                  const isRepeatedCat = tok.text === ' cat';
                  const isSel = idx === selectedTokenIdx;
                  return (
                    <button
                      key={`qwen-tok-${idx}`}
                      type="button"
                      onClick={() => setSelectedTokenIdx(idx)}
                      className={`rounded-md border px-2 py-0.5 font-mono text-xs transition-colors ${
                        isSel
                          ? 'border-violet-400 bg-violet-500/25 text-white font-bold'
                          : isRepeatedCat
                            ? 'border-amber-500/45 bg-amber-950/30 text-amber-200 hover:border-amber-400'
                            : 'border-slate-800 bg-slate-900 text-slate-300 hover:border-slate-700'
                      }`}
                    >
                      <span className="text-[11px] opacity-60 mr-1">{idx}</span>
                      {tok.visibleToken}
                    </button>
                  );
                })}
                <span className="text-xs text-amber-300/90 ml-1">
                  (Picks the base Q/K vector rotated by m &amp; n below — notice &ldquo;␣cat&rdquo; at pos 1 &amp; pos 8)
                </span>
              </div>
            )}

            {/* Sliders Grid */}
            <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
              <label className="space-y-1.5 text-xs">
                <div className="flex justify-between font-mono">
                  <span className="text-violet-300">Query Position (m)</span>
                  <span className="font-bold text-white">{queryPos}</span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={20}
                  step={1}
                  value={queryPos}
                  onChange={(e) => {
                    setIsSweeping(false);
                    setQueryPos(Number(e.target.value));
                  }}
                  className="w-full accent-violet-400"
                />
              </label>

              <label className="space-y-1.5 text-xs">
                <div className="flex justify-between font-mono">
                  <span className="text-cyan-300">Key Position (n)</span>
                  <span className="font-bold text-white">{keyPos}</span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={20}
                  step={1}
                  value={keyPos}
                  onChange={(e) => setKeyPos(Number(e.target.value))}
                  className="w-full accent-cyan-400"
                />
              </label>

              <label
                className="space-y-1.5 text-xs"
                title="RoPE splits the 64D head vector into 32 independent 2D rotary planes (Pair 0 = fastest, Pair 31 = slowest)"
              >
                <div className="flex justify-between font-mono">
                  <span className="text-amber-300">2D Plane Pair (64D→32)</span>
                  <span className="font-bold text-white">
                    #{pairIndex}
                  </span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={Math.max(0, qBase.length / 2 - 1)}
                  step={1}
                  value={pairIndex}
                  onChange={(e) => setPairIndex(Number(e.target.value))}
                  className="w-full accent-amber-400"
                />
              </label>

              <div className="space-y-1.5 text-xs">
                <div className="flex justify-between font-mono">
                  <span className="text-slate-300">Rotary Base (θ)</span>
                  <span className="font-bold text-white">{effectiveTheta.toLocaleString()}</span>
                </div>
                <div className="flex flex-wrap gap-1">
                  {BASE_THETA_PRESETS.map((p) => (
                    <button
                      key={p.value}
                      type="button"
                      onClick={() => {
                        setBaseTheta(p.value);
                      }}
                      className={`rounded-md border px-2 py-0.5 font-mono text-xs ${
                        effectiveTheta === p.value
                          ? 'border-indigo-400 bg-indigo-500/25 text-white font-bold'
                          : 'border-slate-800 bg-slate-900 text-slate-400 hover:text-slate-200'
                      }`}
                    >
                      {p.value >= 1_000_000 ? '1M' : p.value >= 1000 ? `${p.value / 1000}k` : p.value}
                    </button>
                  ))}
                </div>
              </div>
            </div>
          </div>

          {/* 3D Before vs After Comparison */}
          <BeforeAfterCompare
            beforeLabel="GPT-2 Additive PE (Static Reference · Slot #4)"
            afterLabel="RoPE in Attention (Live · Q, K Rotated · V Unrotated)"
            beforeContent={
              gpt2Tok && gpt2Emb ? (
                <Gpt2Additive3DCanvas
                  tokenLabel={gpt2Tok.visibleToken}
                  positionIndex={safeGpt2Idx}
                  wordSlice={gpt2Emb.wordSlice}
                  posSlice={gpt2Emb.posSlice}
                  posBlend={posBlend}
                  showAttentionZone
                />
              ) : (
                <div className="h-[340px] flex items-center justify-center text-xs text-slate-400">
                  Loading GPT-2…
                </div>
              )
            }
            afterContent={
              <RopeAttention3DCanvas
                qRot={qRot}
                kRot={kRot}
                vVec={vVec}
                qBase={qBase}
                queryPos={queryPos}
                keyPos={keyPos}
              />
            }
          />

          {/* 2D Subspace Rotation Plane + Multi-Frequency Clocks */}
          <RopePlaneVisualizer
            qBase={qBase}
            kBase={kBase}
            queryPos={queryPos}
            keyPos={keyPos}
            pairIndex={pairIndex}
            baseTheta={effectiveTheta}
            pairing={pairing}
            onSelectPair={setPairIndex}
          />

          {/* Relative Dot Product Sweep Chart */}
          <RopeDotProductChart
            points={dotSweep}
            queryPos={queryPos}
            selectedKeyPos={keyPos}
            shiftProof={shiftProof}
            onSelectKeyPos={setKeyPos}
          />
        </div>
      }
      references={ROPE_REFERENCES}
    />
  );
}
