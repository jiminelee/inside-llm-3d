import { useMemo, useState } from 'react';
import {
  ArrowRight,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  ChevronUp,
  Dices,
  FlaskConical,
  Pause,
  Play,
  RotateCcw,
  Scissors,
  ShieldAlert,
} from 'lucide-react';
import { getAdjacentChapters } from '../app/curriculum';
import { RouteLink } from '../app/router';
import { computeInteractiveSampling, drawSampleCandidate } from '../data/dataLoader';
import { STAGE_META_MAP, STAGE_ORDER } from '../scene/layout';
import { StageId } from '../types/transformer';
import { useVisualizerStore } from '../store/useVisualizerStore';

interface StageConceptSummary {
  headline: string;
  shapeFlow: string;
  summary: string;
}

const CONCEPT_MAP: Record<StageId, StageConceptSummary> = {
  overview: {
    headline: 'Think of a Transformer as an assembly line for token vectors',
    shapeFlow: 'Raw Text → Token IDs [N] → Vectors [N×768] → 12 Blocks → Next-Word Probs',
    summary:
      'Every token travels down its own track (the residual stream), pulling in context from neighboring words during Self-Attention and retrieving learned associations inside the FFN until the final position predicts what comes next.',
  },
  tokenizer: {
    headline: "Models don't read text—they chop it into numbered subword pieces",
    shapeFlow: 'Words → BPE Subword Tiles [N] → Vocabulary IDs (0 – 50,256)',
    summary:
      "Common words like 'tiny' stay intact as a single token, while compounds and contractions split into reusable pieces ('grasshopper' → 3 pieces, 'birdhouse' → 2, \"couldn't\" → 2). The ␣ marker shows that a leading space is baked right into the token.",
  },
  'word-embedding': {
    headline: 'Each token ID looks up a 768-dimensional meaning vector',
    shapeFlow: 'Token IDs [N] ──(Row Lookup in W_E)──▶ Word Vectors E_word [N × 768]',
    summary:
      'Token IDs are just arbitrary row numbers. Pulling that row out of GPT-2’s 50,257 × 768 embedding matrix (W_E) turns each ID into a rich semantic vector where related words cluster together in 3D space.',
  },
  'pos-embedding': {
    headline: 'Stamping word order onto every token slot',
    shapeFlow: 'E_word [N×768] + E_pos [N×768] = Initial State x₀ [N×768]',
    summary:
      'Because a Transformer processes every token in parallel, it has no built-in sense of order. Adding a unique positional vector (E_pos) for slot 0, 1, 2… lets it tell "dog bites man" apart from "man bites dog." (Modern LLMs typically use rotary methods like RoPE inside Attention instead—we show GPT-2’s classic additive lookup here for educational clarity.)',
  },
  'self-attention': {
    headline: 'Tokens broadcast Queries and Keys to route relevant context',
    shapeFlow: 'x [N×768] → Q, K, V [12 Heads × N × 64] → Weighted Value Mix',
    summary:
      "Each token splits into a Query (what I'm looking for), a Key (what I offer), and a Value (the info I pass along). Pronouns like 'it' lock onto earlier nouns—while a Causal Mask blocks peeking at future words.",
  },
  ffn: {
    headline: 'Expand 4× to untangle features in 3,072D, then compress back to 768D',
    shapeFlow: '768D Input ──(×4 Expand)──▶ 3,072D Workspace ──(÷4 Compress)──▶ 768D + Residual',
    summary:
      'Why blow a 768D vector up to 3,072D only to shrink it right back down? Complex patterns are much easier to separate in a 4× wider space—and compressing back to 768D lets the update plug cleanly back into the 768D residual highway.',
  },
  'logits-softmax': {
    headline: 'Scoring all 50,257 vocabulary words and turning scores into probabilities',
    shapeFlow: 'Final Vector h_last [768] × W_U^T → Raw Logits → Softmax Probs (%)',
    summary:
      'The last token’s polished 768D vector is compared against every word in GPT-2’s vocabulary to produce raw scores (Logits). Softmax (e^z) makes them positive, amplifies small leads, and makes everything add up to 100%.',
  },
  sampling: {
    headline: 'Tuning creativity vs. precision with Temperature, Top-K, and Top-P',
    shapeFlow: 'Logits / T → Top-K & Top-P Cutoff → Normalized Probs → Roll the Dice!',
    summary:
      'Always picking #1 is safe but repetitive. Lower Temperature makes the #1 tower dominate; higher Temperature flattens the field so surprising words get a shot, while Top-K and Top-P prune unlikely tail candidates.',
  },
  autoregressive: {
    headline: 'Append the winning token to the prompt—and run the whole loop again!',
    shapeFlow: '① Pick Output Token ──(Return Arc)──▶ ② Append to Input ──▶ ③ Re-run 01–07',
    summary:
      'GPT writes whole paragraphs one token at a time. The token chosen in Step 07 arcs back to join the end of the prompt in Step 01, and the extended sequence flows through Steps 01–07 again to predict the next token.',
  },
};

export function UnifiedSidePanel() {
  const [detailsOpen, setDetailsOpen] = useState(true);
  const panelCollapsed = useVisualizerStore((s) => s.panelCollapsed);
  const setPanelCollapsed = useVisualizerStore((s) => s.setPanelCollapsed);
  const mobileSheetSnap = useVisualizerStore((s) => s.mobileSheetSnap);
  const setMobileSheetSnap = useVisualizerStore((s) => s.setMobileSheetSnap);
  const mobileHudHidden = useVisualizerStore((s) => s.mobileHudHidden);

  const activeStage = useVisualizerStore((s) => s.activeStage);
  const setActiveStage = useVisualizerStore((s) => s.setActiveStage);
  const prevStage = useVisualizerStore((s) => s.prevStage);
  const nextStage = useVisualizerStore((s) => s.nextStage);
  const promptBundle = useVisualizerStore((s) => s.promptBundle);
  const stepIndex = useVisualizerStore((s) => s.stepIndex);
  const selectedTokenIndex = useVisualizerStore((s) => s.selectedTokenIndex);
  const setSelectedTokenIndex = useVisualizerStore((s) => s.setSelectedTokenIndex);
  const selectedLayer = useVisualizerStore((s) => s.selectedLayer);
  const setSelectedLayer = useVisualizerStore((s) => s.setSelectedLayer);
  const selectedHead = useVisualizerStore((s) => s.selectedHead);
  const setSelectedHead = useVisualizerStore((s) => s.setSelectedHead);
  const selectedHeadPresetId = useVisualizerStore((s) => s.selectedHeadPresetId);
  const jumpToHead = useVisualizerStore((s) => s.jumpToHead);
  const showCausalMask = useVisualizerStore((s) => s.showCausalMask);
  const setShowCausalMask = useVisualizerStore((s) => s.setShowCausalMask);
  const posBlend = useVisualizerStore((s) => s.posBlend);
  const setPosBlend = useVisualizerStore((s) => s.setPosBlend);
  const replayFfnCycle = useVisualizerStore((s) => s.replayFfnCycle);
  const ffnResidualBlend = useVisualizerStore((s) => s.ffnResidualBlend);
  const setFfnResidualBlend = useVisualizerStore((s) => s.setFfnResidualBlend);
  const logitsViewMode = useVisualizerStore((s) => s.logitsViewMode);
  const setLogitsViewMode = useVisualizerStore((s) => s.setLogitsViewMode);
  const temperature = useVisualizerStore((s) => s.temperature);
  const setTemperature = useVisualizerStore((s) => s.setTemperature);
  const topK = useVisualizerStore((s) => s.topK);
  const setTopK = useVisualizerStore((s) => s.setTopK);
  const topP = useVisualizerStore((s) => s.topP);
  const setTopP = useVisualizerStore((s) => s.setTopP);
  const sampledTokenId = useVisualizerStore((s) => s.sampledTokenId);
  const isRouletteSpinning = useVisualizerStore((s) => s.isRouletteSpinning);
  const triggerSampleSpin = useVisualizerStore((s) => s.triggerSampleSpin);
  const startRouletteSpin = useVisualizerStore((s) => s.startRouletteSpin);
  const replayTokenizerSplit = useVisualizerStore((s) => s.replayTokenizerSplit);
  const replayEmbeddingLookup = useVisualizerStore((s) => s.replayEmbeddingLookup);
  const replayLogitsEntrance = useVisualizerStore((s) => s.replayLogitsEntrance);
  const nextGenerationStep = useVisualizerStore((s) => s.nextGenerationStep);
  const isAutoLooping = useVisualizerStore((s) => s.isAutoLooping);
  const setIsAutoLooping = useVisualizerStore((s) => s.setIsAutoLooping);
  const arAnim = useVisualizerStore((s) => s.arAnim);
  const arSpeed = useVisualizerStore((s) => s.arSpeed);
  const setArSpeed = useVisualizerStore((s) => s.setArSpeed);

  const step = promptBundle?.steps[stepIndex];

  const computedCandidates = useMemo(() => {
    if (!step) return [];
    return computeInteractiveSampling(
      step.topCandidates.slice(0, 24),
      temperature,
      topK,
      topP,
      step.topCandidatesProbMass
    );
  }, [step, temperature, topK, topP]);

  const splitSubwordTokens = useMemo(() => {
    if (!step) return [];
    return step.tokens.filter((t, i) => {
      const nextIsCont = i + 1 < step.tokens.length && !step.tokens[i + 1].hasLeadingSpace;
      const selfIsCont = i > 0 && !t.hasLeadingSpace;
      return nextIsCont || selfIsCont;
    });
  }, [step]);

  if (!step) return null;

  const meta = STAGE_META_MAP[activeStage];
  const curStageIdx = STAGE_ORDER.indexOf(activeStage);
  const prevMeta = STAGE_META_MAP[STAGE_ORDER[(curStageIdx - 1 + STAGE_ORDER.length) % STAGE_ORDER.length]];
  const nextMeta = STAGE_META_MAP[STAGE_ORDER[(curStageIdx + 1) % STAGE_ORDER.length]];
  const concept = CONCEPT_MAP[activeStage];
  const safeTokIdx = Math.min(selectedTokenIndex, step.seqLen - 1);
  const curTok = step.tokens[safeTokIdx];
  const curEmb = step.embeddings[safeTokIdx];
  const curLayer = step.layers[selectedLayer] ?? step.layers[0];
  const curFfn = curLayer.ffnTokens[safeTokIdx];

  const mobileHeightClass =
    mobileSheetSnap === 'minimized'
      ? 'max-h-[54px]'
      : mobileSheetSnap === 'controls'
        ? 'max-h-[38vh]'
        : 'max-h-[72vh]';

  const cycleMobileSnap = () => {
    if (mobileSheetSnap === 'minimized') setMobileSheetSnap('controls');
    else if (mobileSheetSnap === 'controls') setMobileSheetSnap('full');
    else setMobileSheetSnap('minimized');
  };

  return (
    <aside
      className={`pointer-events-auto w-full lg:w-[372px] lg:max-w-[calc(100vw-24px)] rounded-t-2xl lg:rounded-2xl bg-slate-950/92 lg:bg-slate-950/88 border-t lg:border border-slate-800/95 shadow-2xl backdrop-blur-xl flex flex-col ${mobileHeightClass} lg:max-h-full overflow-hidden transition-[max-height] duration-200 ${
        mobileHudHidden ? 'hidden lg:flex' : 'flex'
      }`}
    >
      {/* ==================== MOBILE BOTTOM-SHEET GRAB HANDLE & 3-SNAP HEADER (< 1024px) ==================== */}
      <div className="lg:hidden shrink-0 bg-slate-900/90 border-b border-slate-800 px-3 pt-1.5 pb-2">
        <button
          onClick={cycleMobileSnap}
          className="w-full flex justify-center pb-1"
          aria-label="Cycle bottom sheet height"
        >
          <span className="h-1 w-10 rounded-full bg-slate-600/90" />
        </button>

        <div className="flex items-center justify-between gap-2">
          <button onClick={cycleMobileSnap} className="flex items-center gap-2 min-w-0 text-left">
            <span
              className="shrink-0 rounded-md px-1.5 py-0.5 font-mono text-[11px] font-bold text-slate-950"
              style={{ backgroundColor: meta.accentHex }}
            >
              {meta.stepNum}
            </span>
            <div className="truncate">
              <div className="text-xs font-bold text-white truncate">{meta.shortLabel}</div>
            </div>
          </button>

          {/* 3-Snap Segmented Switcher: Min / Controls / Details */}
          <div className="shrink-0 flex items-center gap-0.5 rounded-lg bg-slate-950 p-0.5 border border-slate-800 text-[10.5px] font-semibold">
            {(
              [
                { id: 'minimized', label: 'Hide' },
                { id: 'controls', label: 'Controls' },
                { id: 'full', label: 'Explain' },
              ] as const
            ).map((tab) => (
              <button
                key={tab.id}
                onClick={() => setMobileSheetSnap(tab.id)}
                className={`rounded-md px-2 py-0.5 transition-colors ${
                  mobileSheetSnap === tab.id
                    ? 'bg-indigo-600 text-white font-bold'
                    : 'text-slate-400 active:text-slate-200'
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* ==================== DESKTOP UNIFIED HEADER (lg: >= 1024px — 100% UNCHANGED!) ==================== */}
      <button
        onClick={() => setPanelCollapsed(!panelCollapsed)}
        className="hidden lg:flex shrink-0 w-full items-center justify-between px-4 py-2.5 bg-slate-900/80 hover:bg-slate-900 transition-colors border-b border-slate-800"
      >
        <div className="flex items-center gap-2.5 min-w-0">
          <span
            className="shrink-0 rounded-lg px-2 py-0.5 font-mono text-xs font-bold text-slate-950"
            style={{ backgroundColor: meta.accentHex }}
          >
            {meta.stepNum}
          </span>
          <div className="text-left truncate">
            <div className="text-xs font-bold text-white truncate">{meta.label}</div>
            <div className="text-[10px] font-mono text-slate-400 truncate">
              Inspecting slot #{safeTokIdx}: &lsquo;{curTok.visibleToken}&rsquo; (ID {curTok.tokenId})
            </div>
          </div>
        </div>
        {panelCollapsed ? (
          <ChevronDown className="h-4 w-4 text-slate-400 shrink-0" />
        ) : (
          <ChevronUp className="h-4 w-4 text-slate-400 shrink-0" />
        )}
      </button>

      <div
        className={`flex-1 overflow-y-auto p-3 lg:p-3.5 space-y-3 text-xs ${
          mobileSheetSnap === 'minimized' ? 'hidden' : 'block'
        } ${panelCollapsed ? 'lg:hidden' : 'lg:block'}`}
      >
          {/* Mobile 'controls' snap shows a ultra-concise 1-line summary; 'full' & desktop show full Concept card! */}
          {mobileSheetSnap === 'controls' && (
            <div className="lg:hidden rounded-lg bg-slate-900/70 border border-slate-800 px-2.5 py-1.5 text-[11px] font-medium text-slate-200 leading-snug">
              {concept.headline}
            </div>
          )}

          {/* SECTION 1: Compact Concept Summary (Always on Desktop, or in Mobile 'Explain' full mode) */}
          <section
            className={`space-y-2 rounded-xl bg-slate-900/55 border border-slate-800/80 p-3 ${
              mobileSheetSnap === 'full' ? 'block' : 'hidden lg:block'
            }`}
          >
            <div className="font-bold text-white text-sm leading-snug">
              {concept.headline}
            </div>
            <div className="rounded bg-slate-950/90 border border-slate-800/90 px-2.5 py-1.5 font-mono text-[11px] leading-snug text-sky-300">
              {concept.shapeFlow}
            </div>
            <p className="text-[13px] text-slate-200 leading-relaxed">{concept.summary}</p>
            {promptBundle && activeStage === 'overview' && (
              <p className="text-xs leading-relaxed text-emerald-300 pt-1.5 border-t border-slate-800/80">
                <span className="font-bold">What to watch: </span>
                {promptBundle.learningGoal}
              </p>
            )}
          </section>

          {/* SECTION 2: HERO INTERACTIVE LAB (Prominent & Action-First!) */}
          <section className="rounded-2xl bg-gradient-to-b from-amber-500/14 via-indigo-950/55 to-slate-900/90 border-2 border-amber-400/70 p-3 shadow-lg shadow-amber-950/20 space-y-2.5">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-1.5">
                <span className="flex h-5 w-5 items-center justify-center rounded-md bg-amber-400 text-slate-950">
                  <FlaskConical className="h-3.5 w-3.5 stroke-[2.5]" />
                </span>
                <span className="text-xs font-extrabold tracking-tight text-amber-300 uppercase">
                  Try It Yourself
                </span>
              </div>
              <span className="rounded-full bg-amber-400/20 px-2 py-0.5 text-[10.5px] font-bold text-amber-200">
                Live in 3D
              </span>
            </div>

            {/* --- STAGE: OVERVIEW --- */}
            {activeStage === 'overview' && (
              <div className="space-y-2.5">
                <p className="text-xs text-amber-100/95 leading-relaxed">
                  Step into Stage 01 for a guided tour, or switch attention heads right here from the bird&rsquo;s-eye view!
                </p>
                <button
                  onClick={() => setActiveStage('tokenizer')}
                  className="w-full flex items-center justify-center gap-1.5 rounded-xl bg-amber-400 hover:bg-amber-300 py-2 text-xs font-extrabold text-slate-950 shadow transition-colors"
                >
                  <span>Start Step-by-Step Tour (Stage 01)</span>
                  <ChevronRight className="h-4 w-4" />
                </button>
                <div className="space-y-1 pt-1">
                  <div className="text-[10px] font-semibold text-violet-200">
                    Preview Notable Attention Heads:
                  </div>
                  {step.notableHeads.map((nh) => {
                    const isPicked =
                      selectedHeadPresetId !== null
                        ? selectedHeadPresetId === nh.id
                        : nh.layer === selectedLayer && nh.head === selectedHead;
                    return (
                      <button
                        key={nh.id}
                        onClick={() => jumpToHead(nh.layer, nh.head, nh.fromIdx, nh.id)}
                        className={`w-full text-left rounded-lg px-2.5 py-1.5 border text-[11px] transition-all ${
                          isPicked
                            ? 'bg-violet-500/30 border-violet-300 text-white font-semibold'
                            : 'bg-slate-950/70 hover:bg-slate-900 border-slate-800 text-slate-300'
                        }`}
                      >
                        {nh.label}
                      </button>
                    );
                  })}
                </div>
              </div>
            )}

            {/* --- STAGE 01: TOKENIZER --- */}
            {activeStage === 'tokenizer' && (
              <div className="space-y-2.5">
                <p className="text-[11px] text-amber-100/90 leading-snug">
                  Replay the BPE slicing animation, then click multi-piece words to inspect how GPT-2 splits them up.
                </p>
                <button
                  onClick={() => replayTokenizerSplit()}
                  className="w-full flex items-center justify-center gap-1.5 rounded-xl bg-sky-400 hover:bg-sky-300 py-2 text-xs font-extrabold text-slate-950 shadow transition-colors"
                >
                  <Scissors className="h-3.5 w-3.5" />
                  <span>Replay Word → Subword Split</span>
                </button>

                {splitSubwordTokens.length > 0 && (
                  <div>
                    <div className="text-[10px] font-semibold text-fuchsia-200 mb-1">
                      ✂️ Inspect Split Subword Pieces:
                    </div>
                    <div className="flex flex-wrap gap-1">
                      {splitSubwordTokens.map((t) => (
                        <button
                          key={t.index}
                          onClick={() => setSelectedTokenIndex(t.index)}
                          className={`rounded-lg px-2 py-1 font-mono text-[11px] border transition-all ${
                            t.index === safeTokIdx
                              ? 'bg-fuchsia-500/35 border-fuchsia-300 text-white font-bold'
                              : 'bg-slate-950/80 hover:bg-slate-900 border-fuchsia-500/40 text-fuchsia-200'
                          }`}
                        >
                          {t.visibleToken}
                        </button>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            )}

            {/* --- STAGE 02: WORD EMBEDDING --- */}
            {activeStage === 'word-embedding' && (
              <div className="space-y-2.5">
                <p className="text-[11px] text-amber-100/90 leading-snug">
                  Click different tokens below to watch their row peel out of W_E and see which words cluster nearby in 3D!
                </p>
                <div className="flex flex-wrap gap-1">
                  {step.tokens.map((t, idx) => (
                    <button
                      key={`${t.index}-${t.tokenId}`}
                      onClick={() => setSelectedTokenIndex(idx)}
                      className={`rounded-lg px-2 py-1 font-mono text-[11px] border transition-all ${
                        idx === safeTokIdx
                          ? 'bg-emerald-400 text-slate-950 border-emerald-300 font-extrabold shadow'
                          : 'bg-slate-950/80 hover:bg-slate-900 border-slate-700 text-slate-200'
                      }`}
                    >
                      {t.visibleToken}
                    </button>
                  ))}
                </div>
                <button
                  onClick={() => replayEmbeddingLookup()}
                  className="w-full flex items-center justify-center gap-1.5 rounded-xl bg-emerald-500/25 hover:bg-emerald-500/35 border border-emerald-400/60 py-1.5 text-[11px] font-bold text-emerald-200 transition-colors"
                >
                  <RotateCcw className="h-3.5 w-3.5" />
                  <span>Replay Row #{curTok.tokenId} Lookup Animation</span>
                </button>
              </div>
            )}

            {/* --- STAGE 03: POSITIONAL EMBEDDING --- */}
            {activeStage === 'pos-embedding' && (
              <div className="space-y-2.5">
                <div className="rounded-xl bg-slate-950/75 border border-slate-800 p-2 space-y-1 text-[10.5px] leading-snug">
                  <div className="flex items-center gap-1.5 text-emerald-200">
                    <span className="font-mono font-bold">① E_word</span>
                    <span className="text-slate-400">—</span>
                    <span>Carried straight over from Step 02 unchanged</span>
                  </div>
                  <div className="flex items-center gap-1.5 text-amber-200">
                    <span className="font-mono font-bold">② E_pos</span>
                    <span className="text-slate-400">—</span>
                    <span>Newly looked up in W_P from slot #{safeTokIdx}</span>
                  </div>
                  <div className="flex items-center gap-1.5 text-sky-200">
                    <span className="font-mono font-bold">③ Output x₀</span>
                    <span className="text-slate-400">—</span>
                    <span>Element-wise sum (E_word + E_pos) sent to Step 04</span>
                  </div>
                </div>

                {/* Compact Live 16-Channel Vector Sum Equation */}
                {curEmb && (
                  <div className="flex items-center justify-between gap-1 rounded-xl bg-slate-950/90 border border-slate-800 px-2 py-1.5">
                    <div className="flex-1 text-center">
                      <div className="text-[10.5px] font-mono text-emerald-300 mb-0.5">① E_word</div>
                      <div className="flex items-center gap-[1.5px] h-6 bg-slate-900 rounded px-1">
                        {curEmb.wordSlice.slice(0, 14).map((v, i) => (
                          <div
                            key={i}
                            className="flex-1 bg-emerald-400 rounded-[1px]"
                            style={{
                              height: `${Math.min(100, Math.max(12, Math.abs(v) * 260))}%`,
                              opacity: v >= 0 ? 0.95 : 0.45,
                            }}
                          />
                        ))}
                      </div>
                    </div>
                    <span className="font-mono text-xs font-extrabold text-amber-300">+</span>
                    <div className="flex-1 text-center">
                      <div className="text-[10.5px] font-mono text-amber-300 mb-0.5">
                        ② {Math.round(posBlend * 100)}% E_pos
                      </div>
                      <div className="flex items-center gap-[1.5px] h-6 bg-slate-900 rounded px-1">
                        {curEmb.posSlice.slice(0, 14).map((v, i) => (
                          <div
                            key={i}
                            className="flex-1 bg-amber-400 rounded-[1px]"
                            style={{
                              height: `${Math.min(100, Math.max(8, Math.abs(v) * 480))}%`,
                              opacity: Math.max(0.08, posBlend),
                            }}
                          />
                        ))}
                      </div>
                    </div>
                    <span className="font-mono text-xs font-extrabold text-sky-300">=</span>
                    <div className="flex-1 text-center">
                      <div className="text-[10.5px] font-mono font-bold text-sky-300 mb-0.5">③ Final x₀</div>
                      <div className="flex items-center gap-[1.5px] h-6 bg-slate-900 rounded px-1 ring-1 ring-sky-400/50">
                        {curEmb.wordSlice.slice(0, 14).map((w, i) => {
                          const v = w + posBlend * (curEmb.posSlice[i] ?? 0);
                          const diff = Math.abs(v - w);
                          return (
                            <div
                              key={i}
                              className="flex-1 rounded-[1px]"
                              style={{
                                height: `${Math.min(100, Math.max(12, Math.abs(v) * 260))}%`,
                                backgroundColor: diff > 0.025 ? '#fbbf24' : '#38bdf8',
                              }}
                            />
                          );
                        })}
                      </div>
                    </div>
                  </div>
                )}
                <div>
                  <div className="flex justify-between text-[11px] mb-1">
                    <span className="font-semibold text-amber-200">Positional Signal (E_pos) Mix</span>
                    <span className="font-mono text-amber-300 font-bold">
                      {Math.round(posBlend * 100)}%
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={1}
                    step={0.02}
                    value={posBlend}
                    onChange={(e) => setPosBlend(parseFloat(e.target.value))}
                    className="w-full accent-amber-400 cursor-pointer"
                  />
                  <div className="grid grid-cols-2 gap-1.5 mt-1.5">
                    <button
                      onClick={() => setPosBlend(0)}
                      className={`rounded-lg py-1.5 text-[11px] font-bold border transition-all ${
                        posBlend < 0.05
                          ? 'bg-emerald-400 text-slate-950 border-emerald-300 shadow'
                          : 'bg-slate-950/80 border-slate-700 text-slate-300 hover:bg-slate-900'
                      }`}
                    >
                      0% (Word Meaning Only)
                    </button>
                    <button
                      onClick={() => setPosBlend(1)}
                      className={`rounded-lg py-1.5 text-[11px] font-bold border transition-all ${
                        posBlend > 0.95
                          ? 'bg-amber-400 text-slate-950 border-amber-300 shadow'
                          : 'bg-slate-950/80 border-slate-700 text-slate-300 hover:bg-slate-900'
                      }`}
                    >
                      100% (Word + Position)
                    </button>
                  </div>
                </div>

                {/* Modern LLM RoPE vs. Classic GPT-2 Educational Note */}
                <div className="rounded-xl bg-indigo-950/55 border border-indigo-400/35 px-2.5 py-2 text-[10.5px] text-indigo-100/95 leading-snug">
                  <span className="font-bold text-indigo-300">💡 Modern LLM Note:</span> Today&rsquo;s frontier LLMs
                  (such as Llama, Gemma, Qwen, and Mistral) replace fixed input position tables with relative techniques
                  like <span className="font-semibold text-white">RoPE (Rotary Position Embeddings)</span> applied
                  directly to Q and K inside Attention. We visualize GPT-2&rsquo;s classic additive{' '}
                  <code className="text-amber-300">E_pos</code> here for educational purposes because it makes position
                  injection concrete and intuitive.
                </div>
              </div>
            )}

            {/* --- STAGE 04: SELF-ATTENTION --- */}
            {activeStage === 'self-attention' && (
              <div className="space-y-2.5">
                <div className="space-y-1.5">
                  <div className="text-[11px] font-bold text-violet-200">
                    ① Compare 3 Distinct Attention Head Behaviors:
                  </div>
                  {step.notableHeads.map((nh) => {
                    const isPicked =
                      selectedHeadPresetId !== null
                        ? selectedHeadPresetId === nh.id
                        : nh.layer === selectedLayer && nh.head === selectedHead;
                    return (
                      <button
                        key={nh.id}
                        onClick={() => jumpToHead(nh.layer, nh.head, nh.fromIdx, nh.id)}
                        className={`w-full text-left rounded-xl p-2 border transition-all ${
                          isPicked
                            ? 'bg-violet-500/35 border-violet-300 text-white shadow'
                            : 'bg-slate-950/75 hover:bg-slate-900 border-slate-800 text-slate-300'
                        }`}
                      >
                        <div className="font-bold text-[11px] text-violet-200">{nh.label}</div>
                        <div className="text-[10px] text-slate-300/90 mt-0.5 leading-snug">
                          {nh.desc}
                        </div>
                      </button>
                    );
                  })}
                </div>

                <div className="pt-1.5 border-t border-slate-800/80 space-y-1.5">
                  <div className="text-[11px] font-bold text-rose-200">
                    ② Test the Future-Token Blocker (Causal Mask):
                  </div>
                  <button
                    onClick={() => {
                      if (safeTokIdx >= step.seqLen - 1) {
                        setSelectedTokenIndex(Math.floor(step.seqLen / 2));
                      }
                      setShowCausalMask(!showCausalMask);
                    }}
                    className={`w-full flex items-center justify-between rounded-xl px-3 py-2 border text-xs font-bold transition-all ${
                      showCausalMask
                        ? 'bg-slate-950/85 hover:bg-slate-900 border-slate-700 text-slate-100'
                        : 'bg-rose-500/30 border-rose-400 text-rose-100 shadow'
                    }`}
                  >
                    <span className="flex items-center gap-1.5">
                      <ShieldAlert className="h-4 w-4 text-rose-400" />
                      <span>Causal Mask</span>
                    </span>
                    <span
                      className={`rounded px-2 py-0.5 font-mono text-[10px] ${
                        showCausalMask
                          ? 'bg-emerald-500/25 text-emerald-300'
                          : 'bg-rose-500 text-white'
                      }`}
                    >
                      {showCausalMask ? 'ON (Future Blocked)' : 'OFF (Future Leak!)'}
                    </span>
                  </button>
                </div>
              </div>
            )}

            {/* --- STAGE 05: FFN / MLP --- */}
            {activeStage === 'ffn' && curFfn && (
              <div className="space-y-2.5">
                {/* Experiment 1: 4x Expansion -> Compression Cycle */}
                <div className="space-y-1.5">
                  <div className="text-[11px] font-bold text-pink-200">
                    ① Watch 768D Expand 4× (3,072D) &amp; Compress Back:
                  </div>
                  <p className="text-[10.5px] text-amber-100/90 leading-snug">
                    Click tokens below or replay the pulse to watch the short <code className="text-sky-300">768D</code> input fan up into the tall <code className="text-pink-300">3,072D</code> tower and squeeze back to <code className="text-cyan-300">768D</code>!
                  </p>
                  <button
                    onClick={() => replayFfnCycle()}
                    className="w-full flex items-center justify-center gap-1.5 rounded-xl bg-pink-400 hover:bg-pink-300 py-2 text-xs font-extrabold text-slate-950 shadow transition-colors"
                  >
                    <RotateCcw className="h-3.5 w-3.5" />
                    <span>Replay 768D → 3,072D → 768D Pulse</span>
                  </button>
                </div>

                {/* Experiment 2: Residual */}
                <div className="pt-1.5 border-t border-slate-800/80">
                  <div className="flex justify-between text-[11px] mb-1">
                    <span className="font-bold text-emerald-200">
                      ② Add Compressed 768D Back onto Residual (⊕)
                    </span>
                    <span className="font-mono text-emerald-300 font-bold">
                      +{Math.round(ffnResidualBlend * 100)}%
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={1}
                    step={0.05}
                    value={ffnResidualBlend}
                    onChange={(e) => setFfnResidualBlend(parseFloat(e.target.value))}
                    className="w-full accent-emerald-400 cursor-pointer"
                  />
                </div>

                {/* Experiment 3: Layer Evolution */}
                <div className="pt-1.5 border-t border-slate-800/80">
                  <div className="text-[11px] font-bold text-cyan-200 mb-1">
                    ③ Watch the #1 Prediction Sharpen Across Layers:
                  </div>
                  <div className="grid grid-cols-2 gap-1.5">
                    {[
                      { l: 1, label: 'Early L1 (Grammar)' },
                      { l: 5, label: 'Mid L5 (Context)' },
                      { l: 9, label: 'Late L9 (Narrowing)' },
                      { l: 11, label: 'Final L11 (Answer)' },
                    ].map(({ l, label }) => {
                      const top1 = step.layers[l]?.logitLensTop[0];
                      if (!top1) return null;
                      const isCur = l === selectedLayer;
                      return (
                        <button
                          key={l}
                          onClick={() => setSelectedLayer(l)}
                          className={`rounded-lg p-1.5 text-left border transition-all ${
                            isCur
                              ? 'bg-pink-500/35 border-pink-300 text-white shadow'
                              : 'bg-slate-950/80 hover:bg-slate-900 border-slate-800 text-slate-300'
                          }`}
                        >
                          <div className="text-[10.5px] text-slate-400">{label}</div>
                          <div className="flex items-baseline justify-between font-mono mt-0.5">
                            <span className="text-xs font-bold text-cyan-200">
                              &lsquo;{top1.visibleToken}&rsquo;
                            </span>
                            <span className="text-[10px] text-emerald-300">
                              {(top1.prob * 100).toFixed(0)}%
                            </span>
                          </div>
                        </button>
                      );
                    })}
                  </div>
                </div>
              </div>
            )}

            {/* --- STAGE 06: LOGITS + SOFTMAX --- */}
            {activeStage === 'logits-softmax' && (
              <div className="space-y-2.5">
                <p className="text-[11px] text-amber-100/90 leading-snug">
                  Flip between flat-looking raw Logits and Softmax probabilities to see how e^z amplifies small score leads!
                </p>
                <div className="grid grid-cols-2 gap-1.5">
                  <button
                    onClick={() => setLogitsViewMode('logits')}
                    className={`rounded-xl py-2 text-xs font-extrabold border transition-all ${
                      logitsViewMode === 'logits'
                        ? 'bg-sky-400 text-slate-950 border-sky-200 shadow'
                        : 'bg-slate-950/80 border-slate-700 text-slate-300 hover:bg-slate-900'
                    }`}
                  >
                    ① Raw Logit Scores
                  </button>
                  <button
                    onClick={() => setLogitsViewMode('softmax')}
                    className={`rounded-xl py-2 text-xs font-extrabold border transition-all ${
                      logitsViewMode === 'softmax'
                        ? 'bg-cyan-400 text-slate-950 border-cyan-200 shadow'
                        : 'bg-slate-950/80 border-slate-700 text-slate-300 hover:bg-slate-900'
                    }`}
                  >
                    ② Softmax Probs (%)
                  </button>
                </div>

                <button
                  onClick={() => replayLogitsEntrance()}
                  className="w-full flex items-center justify-center gap-1.5 rounded-xl bg-cyan-500/20 hover:bg-cyan-500/30 border border-cyan-400/55 py-1.5 text-[11px] font-bold text-cyan-200 transition-colors"
                >
                  <RotateCcw className="h-3.5 w-3.5" />
                  <span>Replay Candidate Scoring Animation</span>
                </button>

                {step.topCandidates.length >= 2 && (
                  <div className="rounded-xl bg-slate-950/80 border border-cyan-500/30 p-2 text-[11px] text-slate-300 leading-snug">
                    #1 <code className="text-white">{step.topCandidates[0].visibleToken}</code> leads #2{' '}
                    <code className="text-white">{step.topCandidates[1].visibleToken}</code> by just{' '}
                    <span className="text-amber-300 font-mono font-bold">
                      +{(step.topCandidates[0].rawLogit - step.topCandidates[1].rawLogit).toFixed(2)} pts
                    </span>
                    , yet exponentiation (<code className="text-cyan-200">e^z</code>) widens that gap to{' '}
                    <span className="text-cyan-300 font-mono font-bold">
                      {(step.topCandidates[0].baseProb * 100).toFixed(1)}% vs.{' '}
                      {(step.topCandidates[1].baseProb * 100).toFixed(1)}%
                    </span>
                    !
                  </div>
                )}
              </div>
            )}

            {/* --- STAGE 07: SAMPLING --- */}
            {activeStage === 'sampling' && (
              <div className="space-y-2.5">
                {/* Temperature */}
                <div>
                  <div className="flex justify-between text-[11px] mb-1">
                    <span className="text-slate-100 font-bold">① Temperature (T)</span>
                    <span className="font-mono text-cyan-300 font-bold">{temperature.toFixed(2)}</span>
                  </div>
                  <input
                    type="range"
                    min={0.1}
                    max={2.2}
                    step={0.05}
                    value={temperature}
                    onChange={(e) => setTemperature(parseFloat(e.target.value))}
                    className="w-full accent-cyan-400 cursor-pointer"
                  />
                  <div className="grid grid-cols-3 gap-1 mt-1">
                    {[
                      { label: 'Focused 0.2', val: 0.2 },
                      { label: 'Default 1.0', val: 1.0 },
                      { label: 'Wild 1.6', val: 1.6 },
                    ].map((preset) => (
                      <button
                        key={preset.val}
                        onClick={() => setTemperature(preset.val)}
                        className="rounded-md bg-slate-950/85 hover:bg-slate-800 border border-slate-700 py-1 text-[10px] font-semibold text-slate-200"
                      >
                        {preset.label}
                      </button>
                    ))}
                  </div>
                </div>

                {/* Top-K & Top-P */}
                <div className="grid grid-cols-2 gap-2 pt-1.5 border-t border-slate-800/80">
                  <div>
                    <div className="flex justify-between text-[10px] mb-0.5">
                      <span className="text-slate-200 font-bold">② Top-K</span>
                      <span className="font-mono text-orange-300">Top {topK}</span>
                    </div>
                    <input
                      type="range"
                      min={1}
                      max={20}
                      step={1}
                      value={topK}
                      onChange={(e) => setTopK(parseInt(e.target.value, 10))}
                      className="w-full accent-orange-400 cursor-pointer"
                    />
                  </div>
                  <div>
                    <div className="flex justify-between text-[10px] mb-0.5">
                      <span className="text-slate-200 font-bold">③ Top-P</span>
                      <span className="font-mono text-orange-300">{(topP * 100).toFixed(0)}%</span>
                    </div>
                    <input
                      type="range"
                      min={0.1}
                      max={1.0}
                      step={0.05}
                      value={topP}
                      onChange={(e) => setTopP(parseFloat(e.target.value))}
                      className="w-full accent-orange-400 cursor-pointer"
                    />
                  </div>
                </div>

                <button
                  onClick={() => {
                    const visiblePool = computedCandidates.slice(0, 14);
                    const drawn = drawSampleCandidate(visiblePool);
                    if (drawn) startRouletteSpin(drawn.tokenId);
                  }}
                  disabled={isRouletteSpinning}
                  className={`w-full flex items-center justify-center gap-2 rounded-xl py-2 text-xs font-extrabold text-slate-950 shadow-lg transition-all ${
                    isRouletteSpinning
                      ? 'bg-amber-300 cursor-wait'
                      : 'bg-gradient-to-r from-orange-400 to-amber-400 hover:from-orange-300 hover:to-amber-300'
                  }`}
                >
                  <Dices className={`h-4 w-4 ${isRouletteSpinning ? 'animate-spin' : ''}`} />
                  <span>
                    {isRouletteSpinning
                      ? 'Spinning Probability Roulette…'
                      : 'Roll the Dice & Sample a Token!'}
                  </span>
                </button>

                {/* Sampled Winner Readout Pill */}
                {!isRouletteSpinning && sampledTokenId !== null && (
                  (() => {
                    const picked = computedCandidates.find((c) => c.tokenId === sampledTokenId);
                    if (!picked) return null;
                    return (
                      <div className="rounded-xl bg-orange-950/60 border border-orange-400/50 px-2.5 py-1.5 flex items-center justify-between text-[11px]">
                        <span className="text-orange-200">
                          🎯 Roulette landed on{' '}
                          <code className="font-bold text-white">&lsquo;{picked.visibleToken}&rsquo;</code>
                        </span>
                        <span className="font-mono font-bold text-orange-300">
                          {(picked.finalProb * 100).toFixed(1)}% chance
                        </span>
                      </div>
                    );
                  })()
                )}
              </div>
            )}

            {/* --- STAGE 08: AUTOREGRESSIVE --- */}
            {activeStage === 'autoregressive' && promptBundle && (
              <div className="space-y-2.5">
                <p className="text-[11px] text-amber-100/90 leading-snug">
                  Run the 3-phase autoregressive cycle: ① Pick output → ② Fly back to prompt → ③ Forward pass!
                </p>

                <div className="grid grid-cols-2 gap-1.5">
                  <button
                    onClick={() => nextGenerationStep()}
                    disabled={Boolean(arAnim?.active)}
                    className={`rounded-xl py-2 px-2 text-xs font-extrabold shadow transition-colors ${
                      arAnim?.active
                        ? 'bg-emerald-800/60 text-emerald-200 cursor-wait'
                        : 'bg-emerald-400 hover:bg-emerald-300 text-slate-950'
                    }`}
                  >
                    {arAnim?.active
                      ? 'Animating…'
                      : stepIndex >= promptBundle.steps.length - 1
                        ? '↺ Reset to Step #1'
                        : '▶ +1 Token Step'}
                  </button>

                  <button
                    onClick={() => setIsAutoLooping(!isAutoLooping)}
                    className={`flex items-center justify-center gap-1 rounded-xl py-2 px-2 text-xs font-extrabold border transition-all ${
                      isAutoLooping
                        ? 'bg-amber-400 text-slate-950 border-amber-200'
                        : 'bg-slate-950/85 hover:bg-slate-900 border-slate-700 text-slate-100'
                    }`}
                  >
                    {isAutoLooping ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
                    <span>{isAutoLooping ? 'Pause Loop' : 'Auto-Complete'}</span>
                  </button>
                </div>

                <div className="grid grid-cols-2 gap-1.5">
                  <button
                    onClick={() => setArSpeed(0.55)}
                    className={`rounded-lg py-1 text-[10.5px] font-bold border transition-all ${
                      arSpeed < 0.8
                        ? 'bg-emerald-500/30 border-emerald-300 text-emerald-100'
                        : 'bg-slate-950/75 border-slate-800 text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    🐢 Slow-Mo (0.5x)
                  </button>
                  <button
                    onClick={() => setArSpeed(1.0)}
                    className={`rounded-lg py-1 text-[10.5px] font-bold border transition-all ${
                      arSpeed >= 0.8
                        ? 'bg-emerald-500/30 border-emerald-300 text-emerald-100'
                        : 'bg-slate-950/75 border-slate-800 text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    ⚡ Normal (1.0x)
                  </button>
                </div>

                {/* Part I -> Part II Bridge CTA */}
                <RouteLink
                  to="/part-2/rope"
                  className="mt-1 flex items-center justify-between gap-2 rounded-xl border border-indigo-400/45 bg-indigo-950/50 hover:bg-indigo-900/55 px-3 py-2 text-left transition-colors"
                >
                  <div>
                    <div className="text-[10px] font-mono text-indigo-300 font-bold">
                      Part I Complete · Ready for Modern LLMs?
                    </div>
                    <div className="text-[11px] font-bold text-white">
                      Next: 2.1 Breaking GPT-2&apos;s 1,024-Token Wall (RoPE)
                    </div>
                  </div>
                  <ArrowRight className="h-3.5 w-3.5 shrink-0 text-indigo-300" />
                </RouteLink>
              </div>
            )}

            {/* Built-in Prev / Next Stage Navigation Footer right inside Try It Yourself */}
            <div className="pt-2.5 mt-1 border-t border-amber-400/25 flex items-center gap-2">
              <button
                onClick={prevStage}
                className="flex-1 flex items-center justify-center gap-1 rounded-xl bg-slate-950/85 hover:bg-slate-900 border border-slate-700/90 py-1.5 px-2 text-[11px] font-semibold text-slate-200 transition-colors"
                title={`Go back to ${prevMeta.label}`}
              >
                <ChevronLeft className="h-3.5 w-3.5 shrink-0 text-slate-400" />
                <span className="truncate">{prevMeta.shortLabel}</span>
              </button>

              <button
                onClick={nextStage}
                className={`flex-[1.35] flex items-center justify-center gap-1 rounded-xl py-1.5 px-2.5 text-[11px] font-extrabold shadow-md transition-colors ${
                  activeStage === 'autoregressive'
                    ? 'bg-slate-800 hover:bg-slate-700 border border-slate-700 text-slate-200'
                    : 'bg-indigo-500 hover:bg-indigo-400 text-white'
                }`}
                title={
                  activeStage === 'autoregressive'
                    ? 'Loop back to Pipeline Overview'
                    : `Advance to ${nextMeta.label}`
                }
              >
                {activeStage === 'autoregressive' ? (
                  <>
                    <RotateCcw className="h-3 w-3 shrink-0" />
                    <span className="truncate">Back to Overview</span>
                  </>
                ) : (
                  <>
                    <span className="truncate">Next: {nextMeta.shortLabel}</span>
                    <ChevronRight className="h-3.5 w-3.5 shrink-0" />
                  </>
                )}
              </button>
            </div>
          </section>

          {/* SECTION 3: Secondary Detailed Data Inspector (Always on Desktop, or in Mobile 'Explain' full mode) */}
          <section
            className={`rounded-xl bg-slate-900/60 border border-slate-800/80 overflow-hidden ${
              mobileSheetSnap === 'full' ? 'block' : 'hidden lg:block'
            }`}
          >
            <button
              onClick={() => setDetailsOpen(!detailsOpen)}
              className="w-full flex items-center justify-between px-3 py-2 text-[11px] font-semibold text-slate-300 hover:bg-slate-800/60 transition-colors"
            >
              <span>📊 Tensor Readout & Details</span>
              {detailsOpen ? (
                <ChevronUp className="h-3.5 w-3.5 text-slate-400" />
              ) : (
                <ChevronDown className="h-3.5 w-3.5 text-slate-400" />
              )}
            </button>

            {detailsOpen && (
              <div className="px-3 pb-3 pt-1 space-y-2 border-t border-slate-800/70">
                {/* Tokenizer / Overview: Token ID Table */}
                {(activeStage === 'tokenizer' || activeStage === 'overview') && (
                  <div className="max-h-40 overflow-y-auto rounded-lg border border-slate-800 divide-y divide-slate-800/70">
                    {step.tokens.map((t, idx) => (
                      <button
                        key={`${t.index}-${t.tokenId}`}
                        onClick={() => setSelectedTokenIndex(idx)}
                        className={`w-full flex items-center justify-between px-2.5 py-1 text-left font-mono text-[10.5px] ${
                          idx === safeTokIdx
                            ? 'bg-sky-500/20 text-sky-100 font-bold'
                            : 'bg-slate-950/40 hover:bg-slate-900 text-slate-300'
                        }`}
                      >
                        <span>
                          #{idx} {t.visibleToken}
                        </span>
                        <span className="text-sky-300">ID {t.tokenId}</span>
                      </button>
                    ))}
                  </div>
                )}

                {/* Embedding Neighbors */}
                {(activeStage === 'word-embedding' || activeStage === 'pos-embedding') && curEmb && (
                  <div className="space-y-1">
                    <div className="text-[10px] text-slate-400">
                      Closest vocab words to &lsquo;{curTok.visibleToken}&rsquo; (cosine sim):
                    </div>
                    {curEmb.neighbors.slice(0, 5).map((nb) => (
                      <div
                        key={nb.tokenId}
                        className="flex items-center justify-between rounded bg-slate-950/60 px-2 py-1 font-mono text-[10.5px]"
                      >
                        <span className="text-slate-200">{nb.word}</span>
                        <span className="text-emerald-300">{(nb.similarity * 100).toFixed(1)}%</span>
                      </div>
                    ))}
                  </div>
                )}

                {/* Attention Manual Layer/Head Selectors */}
                {activeStage === 'self-attention' && (
                  <div className="grid grid-cols-2 gap-2">
                    <div>
                      <label className="text-[10px] text-slate-400 block mb-0.5">
                        Layer (0–11)
                      </label>
                      <select
                        value={selectedLayer}
                        onChange={(e) => setSelectedLayer(Number(e.target.value))}
                        className="w-full rounded-lg bg-slate-950 border border-slate-700 px-2 py-1 font-mono text-xs text-white"
                      >
                        {Array.from({ length: 12 }, (_, i) => (
                          <option key={i} value={i}>
                            Layer {i}
                          </option>
                        ))}
                      </select>
                    </div>
                    <div>
                      <label className="text-[10px] text-slate-400 block mb-0.5">
                        Attention Head (0–11)
                      </label>
                      <select
                        value={selectedHead}
                        onChange={(e) => setSelectedHead(Number(e.target.value))}
                        className="w-full rounded-lg bg-slate-950 border border-slate-700 px-2 py-1 font-mono text-xs text-white"
                      >
                        {Array.from({ length: 12 }, (_, i) => (
                          <option key={i} value={i}>
                            Head {i}
                          </option>
                        ))}
                      </select>
                    </div>
                  </div>
                )}

                {/* FFN Norms */}
                {activeStage === 'ffn' && (
                  <div className="grid grid-cols-3 gap-1.5 text-center font-mono">
                    <div className="rounded bg-slate-950/70 p-1.5 border border-slate-800">
                      <div className="text-[10.5px] text-slate-400">Input Norm</div>
                      <div className="text-[11px] font-bold text-slate-200">
                        {curLayer.residPreNorms[safeTokIdx]?.toFixed(1)}
                      </div>
                    </div>
                    <div className="rounded bg-slate-950/70 p-1.5 border border-slate-800">
                      <div className="text-[10.5px] text-slate-400">+FFN Delta</div>
                      <div className="text-[11px] font-bold text-pink-300">
                        +{curLayer.ffnOutNorms[safeTokIdx]?.toFixed(1)}
                      </div>
                    </div>
                    <div className="rounded bg-slate-950/70 p-1.5 border border-slate-800">
                      <div className="text-[10.5px] text-slate-400">Output Norm</div>
                      <div className="text-[11px] font-bold text-emerald-300">
                        {curLayer.residPostNorms[safeTokIdx]?.toFixed(1)}
                      </div>
                    </div>
                  </div>
                )}

                {/* Logits / Sampling Candidate List */}
                {(activeStage === 'logits-softmax' || activeStage === 'sampling') && (
                  <div className="space-y-1 max-h-36 overflow-y-auto">
                    {computedCandidates.slice(0, 8).map((c) => {
                      const isPicked = (sampledTokenId ?? step.chosenToken.tokenId) === c.tokenId;
                      return (
                        <div
                          key={c.tokenId}
                          onClick={() => triggerSampleSpin(c.tokenId)}
                          className={`cursor-pointer flex items-center justify-between rounded px-2 py-1 font-mono text-[10.5px] ${
                            isPicked
                              ? 'bg-orange-500/20 border border-orange-400/60 text-orange-100'
                              : !c.isKept && activeStage === 'sampling'
                                ? 'text-slate-400/75 line-through'
                                : 'bg-slate-950/60 text-slate-200'
                          }`}
                        >
                          <span>
                            #{c.rank} &lsquo;{c.visibleToken}&rsquo;
                          </span>
                          <span className="text-cyan-300">
                            {activeStage === 'logits-softmax' && logitsViewMode === 'logits'
                              ? `${c.rawLogit.toFixed(2)} pts`
                              : activeStage === 'logits-softmax'
                                ? `${(c.baseProb * 100).toFixed(1)}%`
                                : c.isKept
                                  ? `${(c.finalProb * 100).toFixed(1)}%`
                                  : 'CUT'}
                          </span>
                        </div>
                      );
                    })}
                  </div>
                )}

                {/* Autoregressive Timeline */}
                {activeStage === 'autoregressive' && promptBundle && (
                  <div className="space-y-1 max-h-36 overflow-y-auto">
                    {promptBundle.steps.map((s, idx) => (
                      <div
                        key={s.stepIndex}
                        className={`rounded-lg px-2 py-1.5 border text-[10.5px] font-mono ${
                          idx === stepIndex
                            ? 'bg-emerald-500/20 border-emerald-400 text-white'
                            : 'bg-slate-950/60 border-slate-800 text-slate-400'
                        }`}
                      >
                        <div className="flex justify-between">
                          <span>Step #{idx + 1}</span>
                          <span className="text-emerald-300 font-bold">
                            +{s.chosenToken.visibleToken}
                          </span>
                        </div>
                        <div className="truncate text-slate-300 mt-0.5">{s.chosenToken.nextText}</div>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}
          </section>

          {/* Mobile Next Chapter link */}
          {(() => {
            const { next: nextChapter } = getAdjacentChapters('/part-1/gpt2');
            if (!nextChapter) return null;
            return (
              <div className="pt-2 border-t border-slate-800/80 lg:hidden">
                <RouteLink
                  to={nextChapter.route}
                  className="flex items-center justify-between gap-2 rounded-xl border border-slate-800 bg-slate-900/85 px-3 py-2.5 text-xs hover:border-indigo-400/50 transition-colors"
                >
                  <div>
                    <div className="text-[10px] font-mono text-slate-400">Next Chapter →</div>
                    <div className="font-bold text-white">
                      {nextChapter.number} · {nextChapter.title}
                    </div>
                  </div>
                  <ArrowRight className="h-4 w-4 shrink-0 text-indigo-300" />
                </RouteLink>
              </div>
            );
          })()}
        </div>
    </aside>
  );
}
