import { useMemo, useState } from 'react';
import { AlertTriangle, Dices, Sliders } from 'lucide-react';
import { getChapterByRoute } from '../../app/curriculum';
import { ChapterLayout, ChapterReference } from '../../components/chapter/ChapterLayout';
import { SpeculativePipelineDiagram } from '../../components/viz2d/SpeculativePipelineDiagram';
import {
  Speculative3DCanvas,
  SpeculativeAnimState,
} from '../../components/viz3d/Speculative3DCanvas';
import {
  computeExpectedSpeculativeSpeedup,
  simulateSpeculativeRound,
} from '../../engine/speculative';

const SPECULATIVE_REFERENCES: ChapterReference[] = [
  {
    title: 'Fast Inference from Transformers via Speculative Decoding',
    authors: 'Yaniv Leviathan, Matan Kalman, Yossi Matias',
    year: '2023',
    url: 'https://arxiv.org/abs/2211.17192',
    note: 'Introduced lossless speculative decoding with rejection sampling and expected speedup analysis.',
  },
  {
    title: 'Accelerating Large Language Model Decoding with Speculative Sampling',
    authors: 'Charlie Chen, Sebastian Borgeaud, Geoffrey Irving, Jean-Baptiste Lespiau, Laurent Sifre, John Jumper',
    year: '2023',
    url: 'https://arxiv.org/abs/2302.01318',
    note: 'Independent formulation demonstrating exact preservation of the target model output distribution.',
  },
];

export default function SpeculativeChapter() {
  const chapter = getChapterByRoute('/part-5/speculative')!;

  const [gamma, setGamma] = useState(4);
  const [alpha, setAlpha] = useState(0.75);
  const [seed, setSeed] = useState(17);
  const [animState, setAnimState] = useState<SpeculativeAnimState>({
    phase: 'drafting',
    draftedCount: 0,
  });

  const draftCostRatio = 0.08; // Typical tiny Draft model (~12x faster than Target)

  const round = useMemo(
    () =>
      simulateSpeculativeRound({
        gamma,
        acceptanceRate: alpha,
        mode: 'rejection-sampling',
        seed,
      }),
    [gamma, alpha, seed]
  );

  const expected = useMemo(
    () =>
      computeExpectedSpeculativeSpeedup({
        gamma,
        alpha,
        draftCostRatio,
      }),
    [gamma, alpha, draftCostRatio]
  );

  return (
    <ChapterLayout
      chapter={chapter}
      dataNote="Draft-and-verify rounds execute the exact rejection-sampling speculative decoding algorithm in TypeScript (Leviathan et al., 2023). Expected speedup uses the closed-form cost model with a 12× faster draft model (c = 0.08)."
      /* ==================== SECTION 1: THE ORIGINAL DESIGN ==================== */
      originalDesign={
        <div className="max-w-3xl space-y-3 text-[15px] leading-7 text-slate-200">
          <p>
            In standard autoregressive decoding, generating <code className="font-mono">K</code>{' '}
            tokens requires running the massive <strong className="text-white">Target Model</strong>{' '}
            (e.g., 70B parameters) sequentially <code className="font-mono">K</code> separate times.
          </p>
          <p className="max-w-3xl text-[15px] leading-7 text-slate-200">
            Every single forward pass streams the entire model&apos;s weights from GPU memory just
            to produce <strong className="text-slate-200">1 token</strong>—even when the next word
            is obvious (like <code className="font-mono">&ldquo;the&rdquo;</code> or{' '}
            <code className="font-mono">&ldquo;of&rdquo;</code>).
          </p>
        </div>
      }
      /* ==================== SECTION 2: THE PROBLEM ==================== */
      theProblem={
        <div className="rounded-2xl border border-rose-500/30 bg-rose-950/15 p-5 space-y-4">
          <div>
            <div className="text-base font-bold text-white">
              Sequential 1-Token Verification Wastes Parallel GPU Capacity
            </div>
            <p className="max-w-3xl text-sm leading-relaxed text-slate-300 mt-1.5">
              Because decoding is bottlenecked by loading model weights from GPU memory, checking 5
              tokens in parallel takes nearly the{' '}
              <strong className="text-white">exact same wall-clock time</strong> as checking 1—yet
              standard decoding can only generate one token at a time:
            </p>
          </div>

          <div className="grid gap-4 md:grid-cols-3 text-sm">
            <div className="rounded-xl border border-rose-500/30 bg-slate-950/80 p-4 space-y-1.5">
              <div className="font-mono text-xs font-bold uppercase text-rose-300">
                Strict Dependency
              </div>
              <div className="font-bold text-white">Must Wait for Token t</div>
              <p className="text-slate-300 leading-relaxed">
                Standard decoding cannot start computing token <code className="font-mono">t+1</code>{' '}
                until the huge Target model finishes emitting token <code className="font-mono">t</code>.
              </p>
            </div>

            <div className="rounded-xl border border-rose-500/30 bg-slate-950/80 p-4 space-y-1.5">
              <div className="font-mono text-xs font-bold uppercase text-rose-300">
                Overkill on Easy Words
              </div>
              <div className="font-bold text-white">70B Weights for &ldquo;the&rdquo;</div>
              <p className="text-slate-300 leading-relaxed">
                Most generated tokens are predictable boilerplate or local grammar that a tiny 1B
                model can guess just as accurately.
              </p>
            </div>

            <div className="rounded-xl border border-rose-500/30 bg-slate-950/80 p-4 space-y-1.5">
              <div className="font-mono text-xs font-bold uppercase text-rose-300">
                Idle Tensor Cores
              </div>
              <div className="font-bold text-white">Free Parallelism Unused</div>
              <p className="text-slate-300 leading-relaxed">
                Once the 70B weights are loaded into GPU cache, evaluating 4–6 tokens in parallel
                costs almost no extra time—but standard decoding only feeds 1.
              </p>
            </div>
          </div>
        </div>
      }
      /* ==================== SECTION 3: THE INNOVATION ==================== */
      theInnovation={
        <div className="space-y-4">
          <p className="max-w-3xl text-[15px] leading-7 text-slate-200">
            <strong className="text-white">Speculative Decoding</strong> pairs a tiny, fast{' '}
            <strong className="text-sky-300">Draft Model</strong> with the large{' '}
            <strong className="text-violet-300">Target Model</strong>. The draft model quickly
            guesses <code className="font-mono">γ</code> tokens ahead; then the target model
            verifies all <code className="font-mono">γ</code> tokens in{' '}
            <strong className="text-white">one single parallel forward pass</strong>.
          </p>

          <SpeculativePipelineDiagram />

          <div className="grid gap-4 md:grid-cols-3 text-sm">
            <div className="rounded-xl border border-emerald-500/30 bg-emerald-950/15 p-4 space-y-1.5">
              <div className="font-mono text-xs font-bold uppercase text-emerald-300">
                100% Lossless Quality
              </div>
              <div className="font-bold text-white">Exact Target Distribution</div>
              <p className="text-slate-300 leading-relaxed">
                We keep any guess the Target likes as much or more, and otherwise accept with
                probability <code className="font-mono">p/q</code> (rejection sampling)—preserving
                the exact same output distribution as running the Target model alone.
              </p>
            </div>

            <div className="rounded-xl border border-emerald-500/30 bg-emerald-950/15 p-4 space-y-1.5">
              <div className="font-mono text-xs font-bold uppercase text-emerald-300">
                Always Forward Progress
              </div>
              <div className="font-bold text-white">1 to γ+1 Tokens / Pass</div>
              <p className="text-slate-300 leading-relaxed">
                Even if every draft guess is rejected, the Target pass still emits 1 valid token. If
                all <code className="font-mono">γ</code> are accepted, you get{' '}
                <code className="font-mono">γ + 1</code> tokens!
              </p>
            </div>

            <div className="rounded-xl border border-amber-500/30 bg-amber-950/15 p-4 space-y-1.5">
              <div className="font-mono text-xs font-bold uppercase text-amber-300">
                Draft Cost Matters
              </div>
              <div className="font-bold text-white">Pass Reduction ≠ Speedup</div>
              <p className="text-slate-300 leading-relaxed">
                Real wall-clock speedup must also pay for running the small Draft model{' '}
                <code className="font-mono">γ</code> times (<code className="font-mono">E[tok] / (γ·c + 1)</code>),
                so both draft speed and acceptance rate matter.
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
                <Sliders className="h-3.5 w-3.5 text-emerald-400" />
                Speculative Verification &amp; Speedup Lab
              </span>

              <button
                type="button"
                onClick={() => setSeed((s) => s + 13)}
                className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3 py-1.5 text-xs font-bold text-white hover:bg-emerald-500 transition-colors"
              >
                <Dices className="h-3.5 w-3.5" />
                <span>New Round</span>
              </button>
            </div>

            {/* Guided 1-line starter prompt */}
            <div className="rounded-xl border border-amber-500/30 bg-amber-950/15 px-3 py-2 text-xs leading-relaxed text-amber-100/90">
              <strong className="font-mono text-amber-300 mr-1.5">Try this first:</strong>
              Click <strong className="text-white">New Round</strong> to watch the 3-phase cycle
              (Draft → 1-Pass Parallel Verify → Verdict), then lower{' '}
              <strong className="text-emerald-300">Acceptance Rate (α)</strong> toward 40% to see
              when Draft overhead cancels out the speedup.
            </div>

            {/* Sliders */}
            <div className="grid gap-4 sm:grid-cols-2">
              <label className="space-y-1.5 text-xs">
                <div className="flex justify-between font-mono">
                  <span className="text-sky-300">Draft Tokens (γ)</span>
                  <span className="font-bold text-white">{gamma}</span>
                </div>
                <input
                  type="range"
                  min={2}
                  max={6}
                  step={1}
                  value={gamma}
                  onChange={(e) => setGamma(Number(e.target.value))}
                  className="w-full accent-sky-400"
                />
              </label>

              <label className="space-y-1.5 text-xs">
                <div className="flex justify-between font-mono">
                  <span className="text-emerald-300">Acceptance Rate (α)</span>
                  <span className="font-bold text-white">{Math.round(alpha * 100)}%</span>
                </div>
                <input
                  type="range"
                  min={0.3}
                  max={0.95}
                  step={0.05}
                  value={alpha}
                  onChange={(e) => setAlpha(Number(e.target.value))}
                  className="w-full accent-emerald-400"
                />
              </label>
            </div>

            {/* 3D Parallel Verification View */}
            <Speculative3DCanvas round={round} onAnimStateChange={setAnimState} />

            {/* Token-by-Token Verification Strip (Synced with 3D Animation Phase) */}
            <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-4 font-mono text-xs">
              {round.draftTokens.map((dt) => {
                const isSpawned = dt.index < animState.draftedCount;
                const isVerifying = animState.phase === 'verifying';
                const isVerdict = animState.phase === 'verdict';

                const cardStyle = !isSpawned
                  ? 'border-slate-800/70 bg-slate-900/30 opacity-40'
                  : !isVerdict
                    ? isVerifying
                      ? 'border-violet-400/50 bg-violet-950/25'
                      : 'border-sky-400/45 bg-sky-950/20'
                    : dt.status === 'accepted'
                      ? 'border-emerald-500/40 bg-emerald-950/20'
                      : dt.status === 'rejected'
                        ? 'border-rose-500/45 bg-rose-950/20'
                        : 'border-slate-800 bg-slate-900/50 opacity-60';

                const badgeStyle = !isSpawned
                  ? 'text-slate-400'
                  : !isVerdict
                    ? isVerifying
                      ? 'text-violet-300'
                      : 'text-sky-300'
                    : dt.status === 'accepted'
                      ? 'text-emerald-300'
                      : dt.status === 'rejected'
                        ? 'text-rose-300'
                        : 'text-slate-400';

                const badgeLabel = !isSpawned
                  ? 'Pending'
                  : !isVerdict
                    ? isVerifying
                      ? 'Verifying…'
                      : 'Drafted'
                    : dt.status === 'accepted'
                      ? '✓ Accept'
                      : dt.status === 'rejected'
                        ? '✕ Reject'
                        : '⊘ Discard';

                return (
                  <div
                    key={dt.index}
                    className={`rounded-xl border p-2.5 space-y-1 transition-all duration-200 ${cardStyle}`}
                  >
                    <div className="flex items-center justify-between">
                      <span
                        className={`font-bold ${
                          isVerdict && dt.status !== 'accepted'
                            ? 'text-slate-400 line-through'
                            : 'text-white'
                        }`}
                      >
                        d{dt.index + 1}: &ldquo;{isSpawned ? dt.draftToken.trim() : '…'}&rdquo;
                      </span>
                      <span className={`text-xs font-bold uppercase ${badgeStyle}`}>
                        {badgeLabel}
                      </span>
                    </div>
                    <div className="text-xs text-slate-400">
                      {isVerdict
                        ? `Draft ${Math.round(dt.draftProbQ * 100)}% · Target ${Math.round(dt.targetProbP * 100)}%${
                            dt.status !== 'discarded'
                              ? ` · Keep ${Math.round(dt.acceptProb * 100)}%`
                              : ''
                          }`
                        : isVerifying
                          ? 'Target scoring in parallel…'
                          : isSpawned
                            ? `Draft confidence ${Math.round(dt.draftProbQ * 100)}%`
                            : 'Waiting for Draft model…'}
                    </div>
                  </div>
                );
              })}

              {/* Target Bonus / Correction Token */}
              <div
                className={`rounded-xl border p-2.5 space-y-1 transition-all duration-200 ${
                  animState.phase === 'verdict'
                    ? 'border-amber-400/50 bg-amber-950/25'
                    : 'border-slate-800/70 bg-slate-900/30 opacity-40'
                }`}
              >
                <div className="flex items-center justify-between">
                  <span className="font-bold text-amber-200">
                    ★ &ldquo;{animState.phase === 'verdict' ? round.emittedTargetToken.trim() : '…'}&rdquo;
                  </span>
                  <span className="text-xs font-bold uppercase text-amber-300">
                    {animState.phase === 'verdict'
                      ? round.firstRejectIdx === null
                        ? '+1 Bonus'
                        : `Replaces d${round.firstRejectIdx + 1}`
                      : 'Target'}
                  </span>
                </div>
                <div className="text-xs text-amber-200/80">
                  {animState.phase === 'verdict'
                    ? `Guaranteed Target output (${round.totalTokensEmitted} total emitted)`
                    : 'Emitted after Target verification'}
                </div>
              </div>
            </div>

            {/* Final Emitted Sequence Strip */}
            <div className="flex flex-wrap items-center gap-1.5 rounded-xl border border-slate-800 bg-slate-900/70 px-3.5 py-2.5 font-mono text-xs">
              <span className="text-slate-400 mr-1">Final Emitted Sequence:</span>
              {animState.phase === 'verdict' ? (
                <>
                  {round.draftTokens
                    .filter((dt) => dt.status === 'accepted')
                    .map((dt) => (
                      <span
                        key={`emit-${dt.index}`}
                        className="rounded-md border border-emerald-500/45 bg-emerald-950/40 px-2 py-0.5 text-emerald-200 font-bold"
                      >
                        {dt.draftToken.trim()}
                      </span>
                    ))}
                  <span className="rounded-md border border-amber-400/55 bg-amber-950/45 px-2 py-0.5 text-amber-200 font-bold">
                    ★ {round.emittedTargetToken.trim()}
                  </span>
                  {round.firstRejectIdx !== null && (
                    <span className="ml-auto text-xs text-rose-300/90">
                      d{round.firstRejectIdx + 1}
                      {round.firstRejectIdx < round.draftTokens.length - 1
                        ? `–d${round.draftTokens.length}`
                        : ''}{' '}
                      dropped &amp; unused
                    </span>
                  )}
                </>
              ) : (
                <span className="text-slate-400 italic">Waiting for Target Model verdict…</span>
              )}
            </div>

            {/* Pass Reduction vs. Wall-Clock Speedup Comparison */}
            <div className="rounded-xl border border-indigo-500/35 bg-indigo-950/20 p-4 space-y-3 font-mono text-xs">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="font-sans text-xs font-bold text-white">
                  Target Pass Reduction vs. Actual Wall-Clock Speedup
                </span>
                <span
                  className={`rounded-full border px-2.5 py-0.5 text-[11px] font-bold ${
                    expected.wallClockSpeedup >= 1
                      ? 'border-emerald-400/50 bg-emerald-950/50 text-emerald-300'
                      : 'border-rose-400/50 bg-rose-950/50 text-rose-300'
                  }`}
                >
                  Real Speedup: {expected.wallClockSpeedup.toFixed(2)}×
                </span>
              </div>

              <div className="grid gap-3 sm:grid-cols-2">
                <div className="space-y-1">
                  <div className="flex justify-between text-[11px]">
                    <span className="text-sky-300">Target Forward Pass Reduction</span>
                    <span className="font-bold text-white">
                      {expected.targetPassReduction.toFixed(2)}× fewer passes
                    </span>
                  </div>
                  <div className="h-3 w-full rounded-full bg-slate-900 overflow-hidden">
                    <div
                      className="h-full rounded-full bg-sky-400 transition-all duration-200"
                      style={{
                        width: `${Math.min(100, (expected.targetPassReduction / 7) * 100)}%`,
                      }}
                    />
                  </div>
                </div>

                <div className="space-y-1">
                  <div className="flex justify-between text-[11px]">
                    <span className="text-emerald-300">Actual Wall-Clock Speedup (w/ Draft Cost)</span>
                    <span className="font-bold text-emerald-200">
                      {expected.wallClockSpeedup.toFixed(2)}× faster
                    </span>
                  </div>
                  <div className="h-3 w-full rounded-full bg-slate-900 overflow-hidden">
                    <div
                      className={`h-full rounded-full transition-all duration-200 ${
                        expected.wallClockSpeedup >= 1 ? 'bg-emerald-400' : 'bg-rose-400'
                      }`}
                      style={{
                        width: `${Math.min(100, (expected.wallClockSpeedup / 7) * 100)}%`,
                      }}
                    />
                  </div>
                </div>
              </div>

              <div className="flex items-start gap-1.5 text-xs font-sans text-slate-300 leading-relaxed">
                <AlertTriangle className="h-3.5 w-3.5 shrink-0 text-amber-400 mt-0.5" />
                <span>
                  Wall-clock speedup accounts for the small Draft model overhead (~8% of a Target
                  pass per drafted token). If Acceptance Rate <code className="font-mono">α</code>{' '}
                  is too low, real latency speedup shrinks even though Target passes decreased.
                </span>
              </div>
            </div>
          </div>
        </div>
      }
      references={SPECULATIVE_REFERENCES}
    />
  );
}
