import { useState } from 'react';
import {
  Play,
  Pause,
  RotateCcw,
  ChevronLeft,
  ChevronRight,
  Maximize2,
  Minimize2,
  Move,
  Rotate3d,
  Focus,
  Monitor,
  X,
  Compass,
} from 'lucide-react';
import { RouteLink } from '../app/router';
import { STAGE_META_MAP, STAGE_ORDER } from '../scene/layout';
import { StageId } from '../types/transformer';
import { useVisualizerStore } from '../store/useVisualizerStore';
import { StageStepper } from './StageStepper';

const GITHUB_REPO_URL = 'https://github.com/jiminelee/inside-llm-3d';
const FAVICON_SRC = `${import.meta.env.BASE_URL}favicon.svg`;

function GitHubMark({ className = 'h-3.5 w-3.5' }: { className?: string }) {
  return (
    <svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true" className={className}>
      <path
        fillRule="evenodd"
        clipRule="evenodd"
        d="M12 2C6.477 2 2 6.484 2 12.017c0 4.425 2.865 8.18 6.839 9.504.5.092.682-.217.682-.483 0-.237-.008-.868-.013-1.703-2.782.605-3.369-1.343-3.369-1.343-.454-1.158-1.11-1.466-1.11-1.466-.908-.62.069-.608.069-.608 1.003.07 1.53 1.032 1.53 1.032.892 1.53 2.341 1.088 2.91.832.092-.647.35-1.088.636-1.338-2.22-.253-4.555-1.113-4.555-4.951 0-1.093.39-1.988 1.029-2.688-.103-.253-.446-1.272.098-2.65 0 0 .84-.27 2.75 1.026A9.564 9.564 0 0112 6.844c.85.004 1.705.115 2.504.337 1.909-1.296 2.747-1.027 2.747-1.027.546 1.379.202 2.398.1 2.651.64.7 1.028 1.595 1.028 2.688 0 3.848-2.339 4.695-4.566 4.943.359.309.678.92.678 1.855 0 1.338-.012 2.419-.012 2.747 0 .268.18.58.688.482A10.019 10.019 0 0022 12.017C22 6.484 17.522 2 12 2z"
      />
    </svg>
  );
}

export function TopPromptBar() {
  const [desktopHintDismissed, setDesktopHintDismissed] = useState(false);
  const manifest = useVisualizerStore((s) => s.manifest);
  const promptBundle = useVisualizerStore((s) => s.promptBundle);
  const selectedPromptId = useVisualizerStore((s) => s.selectedPromptId);
  const selectPrompt = useVisualizerStore((s) => s.selectPrompt);
  const stepIndex = useVisualizerStore((s) => s.stepIndex);
  const setStepIndex = useVisualizerStore((s) => s.setStepIndex);
  const nextGenerationStep = useVisualizerStore((s) => s.nextGenerationStep);
  const selectedTokenIndex = useVisualizerStore((s) => s.selectedTokenIndex);
  const setSelectedTokenIndex = useVisualizerStore((s) => s.setSelectedTokenIndex);
  const isAutoLooping = useVisualizerStore((s) => s.isAutoLooping);
  const setIsAutoLooping = useVisualizerStore((s) => s.setIsAutoLooping);

  const activeStage = useVisualizerStore((s) => s.activeStage);
  const setActiveStage = useVisualizerStore((s) => s.setActiveStage);
  const prevStage = useVisualizerStore((s) => s.prevStage);
  const nextStage = useVisualizerStore((s) => s.nextStage);

  const mobileFocusSelectedToken = useVisualizerStore((s) => s.mobileFocusSelectedToken);
  const setMobileFocusSelectedToken = useVisualizerStore((s) => s.setMobileFocusSelectedToken);
  const mobileOneFingerMode = useVisualizerStore((s) => s.mobileOneFingerMode);
  const setMobileOneFingerMode = useVisualizerStore((s) => s.setMobileOneFingerMode);
  const mobileHudHidden = useVisualizerStore((s) => s.mobileHudHidden);
  const setMobileHudHidden = useVisualizerStore((s) => s.setMobileHudHidden);
  const mobileTokensExpanded = useVisualizerStore((s) => s.mobileTokensExpanded);
  const setMobileTokensExpanded = useVisualizerStore((s) => s.setMobileTokensExpanded);

  const step = promptBundle?.steps[stepIndex];
  const safeTokIdx = step ? Math.min(selectedTokenIndex, step.seqLen - 1) : 0;
  const activeTok = step?.tokens[safeTokIdx];
  const isWideTokenStage =
    activeStage === 'tokenizer' ||
    activeStage === 'word-embedding' ||
    activeStage === 'pos-embedding' ||
    activeStage === 'self-attention';

  return (
    <>
      {/* ==================== DESKTOP HEADER (lg: >= 1024px — 100% UNCHANGED!) ==================== */}
      <header className="hidden lg:block pointer-events-auto relative z-20 mx-3 mt-3 rounded-2xl bg-slate-950/80 border border-slate-800/90 px-4 py-2.5 shadow-2xl backdrop-blur-xl">
        <div className="flex flex-wrap items-center justify-between gap-3">
          {/* Left: Model Context Badge & Preset Selector */}
          <div className="flex flex-wrap items-center gap-2.5">
            <div className="flex items-center gap-2 pr-2.5 border-r border-slate-800">
              <img
                src={FAVICON_SRC}
                alt="Inside LLM 3D"
                className="h-6 w-6 rounded-md"
              />
              <div>
                <div className="text-[11px] font-bold tracking-tight text-white leading-none">
                  GPT-2 Small
                </div>
                <p className="text-[10px] font-mono text-slate-400 mt-0.5">
                  12L×12H · d=768
                </p>
              </div>
            </div>

            {/* Preset Prompt Pills */}
            <div className="flex flex-wrap items-center gap-1.5">
              <span className="text-[11px] text-slate-400 mr-0.5">Prompt:</span>
              {manifest?.prompts.map((p) => {
                const active = p.id === selectedPromptId;
                return (
                  <button
                    key={p.id}
                    onClick={() => selectPrompt(p.id)}
                    className={`rounded-lg px-2.5 py-1 text-xs font-medium transition-all ${
                      active
                        ? 'bg-indigo-600 text-white shadow-md shadow-indigo-950/60 ring-1 ring-indigo-400'
                        : 'bg-slate-900/90 text-slate-300 hover:bg-slate-800 border border-slate-800'
                    }`}
                  >
                    {p.title}
                  </button>
                );
              })}
            </div>
          </div>

          {/* Right: Autoregressive Generation Step Controls */}
          {promptBundle && (
            <div className="flex items-center gap-2">
              <div className="flex items-center gap-1 rounded-xl bg-slate-900/90 border border-slate-800 px-2 py-1">
                <span className="text-[11px] text-slate-400 mr-1">Gen Step:</span>
                {promptBundle.steps.map((s, idx) => (
                  <button
                    key={s.stepIndex}
                    onClick={() => setStepIndex(idx)}
                    className={`h-6 min-w-[24px] rounded-md px-1.5 font-mono text-[11px] transition-all ${
                      idx === stepIndex
                        ? 'bg-emerald-500/30 text-emerald-200 border border-emerald-400/60 font-bold'
                        : 'text-slate-400 hover:bg-slate-800 hover:text-slate-200'
                    }`}
                    title={`Step ${idx + 1}: +${s.chosenToken.visibleToken}`}
                  >
                    #{idx + 1}
                  </button>
                ))}
              </div>

              <button
                onClick={() => nextGenerationStep()}
                className="flex items-center gap-1 rounded-xl bg-emerald-600/90 hover:bg-emerald-500 px-3 py-1.5 text-xs font-semibold text-white shadow transition-colors"
                title="Append the newly predicted token to the prompt and advance one step"
              >
                <span>+1 Token</span>
                <ChevronRight className="h-3.5 w-3.5" />
              </button>

              <button
                onClick={() => setIsAutoLooping(!isAutoLooping)}
                className={`flex items-center gap-1.5 rounded-xl px-3 py-1.5 text-xs font-semibold border transition-all ${
                  isAutoLooping
                    ? 'bg-amber-500/25 border-amber-400 text-amber-200'
                    : 'bg-slate-900 hover:bg-slate-800 border-slate-700 text-slate-200'
                }`}
              >
                {isAutoLooping ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
                <span>{isAutoLooping ? 'Pause' : 'Auto-Generate'}</span>
              </button>

              {stepIndex > 0 && (
                <button
                  onClick={() => setStepIndex(0)}
                  className="rounded-xl bg-slate-900 hover:bg-slate-800 border border-slate-800 p-1.5 text-slate-400 hover:text-slate-200"
                  title="Reset to Step #1"
                >
                  <RotateCcw className="h-3.5 w-3.5" />
                </button>
              )}
            </div>
          )}
        </div>

        {/* Bottom Row: Interactive Token Sequence Strip */}
        {step && (
          <div className="mt-2 pt-2 border-t border-slate-800/80 flex items-center gap-1.5 overflow-x-auto pb-0.5">
            <span className="text-[10px] font-semibold uppercase tracking-wider text-slate-400 shrink-0 mr-1">
              Input Sequence ({step.seqLen} tokens · click to inspect):
            </span>
            {step.tokens.map((tok, idx) => {
              const isSel = idx === selectedTokenIndex;
              return (
                <button
                  key={`${tok.index}-${tok.tokenId}`}
                  onClick={() => setSelectedTokenIndex(idx)}
                  className={`shrink-0 rounded-md px-2 py-0.5 font-mono text-xs transition-all flex items-center gap-1 ${
                    isSel
                      ? 'bg-sky-500/30 text-sky-100 border border-sky-400 ring-1 ring-sky-400/50 font-bold'
                      : tok.isGenerated
                        ? 'bg-emerald-950/70 text-emerald-200 border border-emerald-600/40 hover:bg-emerald-900/70'
                        : 'bg-slate-900/90 text-slate-300 border border-slate-800 hover:bg-slate-800'
                  }`}
                >
                  <span className="text-[10px] text-slate-400">{idx}</span>
                  <span>{tok.visibleToken}</span>
                </button>
              );
            })}

            {/* Next Predicted Token Preview Chip */}
            <div className="shrink-0 flex items-center gap-1 pl-1 text-emerald-300">
              <span className="text-xs">→</span>
              <button
                onClick={() => nextGenerationStep()}
                className="rounded-md bg-emerald-500/20 hover:bg-emerald-500/30 border border-dashed border-emerald-400/70 px-2 py-0.5 font-mono text-xs font-bold text-emerald-200 transition-colors"
                title="Click to append this predicted token to the prompt"
              >
                +{step.chosenToken.visibleToken} ({(step.chosenToken.baseProb * 100).toFixed(1)}%)
              </button>
            </div>
          </div>
        )}

        {/* Stage Navigation Bar directly underneath Input Sequence! */}
        <StageStepper />
      </header>

      {/* ==================== MOBILE COMPACT HEADER (< 1024px ONLY) ==================== */}
      {mobileHudHidden ? (
        <div className="lg:hidden pointer-events-auto relative z-20 mx-2.5 mt-2.5 flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5 rounded-full bg-slate-950/85 border border-slate-800 px-3 py-1.5 backdrop-blur-md shadow-lg">
            <button
              onClick={prevStage}
              className="p-0.5 text-slate-300 active:text-white"
              aria-label="Previous stage"
            >
              <ChevronLeft className="h-4 w-4" />
            </button>
            <span className="font-mono text-[11px] font-bold text-indigo-300">
              {STAGE_META_MAP[activeStage].stepNum} · {STAGE_META_MAP[activeStage].shortLabel}
            </span>
            <button
              onClick={nextStage}
              className="p-0.5 text-slate-300 active:text-white"
              aria-label="Next stage"
            >
              <ChevronRight className="h-4 w-4" />
            </button>
          </div>

          <button
            onClick={() => setMobileHudHidden(false)}
            className="flex items-center gap-1.5 rounded-full bg-indigo-600/95 border border-indigo-400 px-3 py-1.5 text-xs font-bold text-white shadow-lg"
          >
            <Minimize2 className="h-3.5 w-3.5" />
            <span>Show Controls</span>
          </button>
        </div>
      ) : (
        <header className="lg:hidden pointer-events-auto relative z-20 mx-2 mt-2 rounded-2xl bg-slate-950/88 border border-slate-800/90 px-2.5 py-2 shadow-2xl backdrop-blur-xl space-y-1.5">
          {/* Mobile Row 1: Brand Icon + GitHub Link + Prompt Dropdown + Token Toggle + +1 / Auto / Fullscreen */}
          <div className="flex items-center gap-1.5">
            <RouteLink
              to="/"
              title="Back to Evolution Map"
              aria-label="Back to Evolution Map"
              className="flex h-7 w-7 shrink-0 items-center justify-center rounded-lg bg-indigo-500/20 border border-indigo-400/40 text-indigo-300 active:bg-indigo-500/35"
            >
              <Compass className="h-3.5 w-3.5" />
            </RouteLink>

            <a
              href={GITHUB_REPO_URL}
              target="_blank"
              rel="noopener noreferrer"
              title="View source on GitHub"
              aria-label="Open GitHub repository in a new tab"
              className="flex h-7 w-7 shrink-0 items-center justify-center rounded-lg bg-slate-900 border border-slate-700 text-slate-300 active:text-white hover:text-white transition-colors"
            >
              <GitHubMark className="h-3.5 w-3.5" />
            </a>

            <select
              value={selectedPromptId}
              onChange={(e) => selectPrompt(e.target.value)}
              aria-label="Select prompt preset"
              className="flex-1 min-w-0 rounded-lg bg-slate-900 border border-slate-700/90 px-2 py-1 text-xs font-semibold text-white truncate"
            >
              {manifest?.prompts.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.title}
                </option>
              ))}
            </select>

            {step && activeTok && (
              <button
                onClick={() => setMobileTokensExpanded(!mobileTokensExpanded)}
                className={`shrink-0 rounded-lg px-2 py-1 font-mono text-[11px] border transition-colors ${
                  mobileTokensExpanded
                    ? 'bg-sky-500/30 border-sky-400 text-sky-100 font-bold'
                    : 'bg-slate-900 border-slate-700 text-sky-200'
                }`}
                title="Toggle token selector strip"
              >
                #{safeTokIdx} {activeTok.visibleToken} ▾
              </button>
            )}

            <button
              onClick={() => nextGenerationStep()}
              className="shrink-0 rounded-lg bg-emerald-600 active:bg-emerald-500 px-2 py-1 text-[11px] font-bold text-white shadow"
              title="Generate +1 Token"
            >
              +1
            </button>

            <button
              onClick={() => setIsAutoLooping(!isAutoLooping)}
              className={`shrink-0 flex h-7 w-7 items-center justify-center rounded-lg border ${
                isAutoLooping
                  ? 'bg-amber-500/30 border-amber-400 text-amber-200'
                  : 'bg-slate-900 border-slate-700 text-slate-200'
              }`}
              title={isAutoLooping ? 'Pause auto-generation' : 'Auto-generate'}
            >
              {isAutoLooping ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
            </button>

            <button
              onClick={() => setMobileHudHidden(true)}
              className="shrink-0 flex h-7 w-7 items-center justify-center rounded-lg bg-slate-900 border border-slate-700 text-slate-300 active:text-white"
              title="Fullscreen 3D (hide panels)"
            >
              <Maximize2 className="h-3.5 w-3.5" />
            </button>
          </div>

          {/* Mobile Expandable Token Strip (toggled by tapping the active token chip!) */}
          {mobileTokensExpanded && step && (
            <div className="flex items-center gap-1 overflow-x-auto py-1 border-t border-slate-800/80">
              {step.tokens.map((tok, idx) => {
                const isSel = idx === safeTokIdx;
                return (
                  <button
                    key={`mob-tok-${tok.index}-${tok.tokenId}`}
                    onClick={() => setSelectedTokenIndex(idx)}
                    className={`shrink-0 rounded-md px-2 py-1 font-mono text-[11px] flex items-center gap-1 border ${
                      isSel
                        ? 'bg-sky-500/35 border-sky-400 text-white font-bold'
                        : tok.isGenerated
                          ? 'bg-emerald-950/70 border-emerald-600/40 text-emerald-200'
                          : 'bg-slate-900 border-slate-800 text-slate-300'
                    }`}
                  >
                    <span className="text-[10px] text-slate-400">{idx}</span>
                    <span>{tok.visibleToken}</span>
                  </button>
                );
              })}
              {stepIndex > 0 && (
                <button
                  onClick={() => setStepIndex(0)}
                  className="shrink-0 rounded-md bg-slate-900 border border-slate-700 px-2 py-1 text-[10px] text-slate-300"
                >
                  ↺ Step #1
                </button>
              )}
            </div>
          )}

          {/* Mobile Row 2: Prev / Stage Selector Dropdown / Next + Touch Gesture & Zoom Chips */}
          <div className="flex items-center gap-1.5 pt-1 border-t border-slate-800/80">
            <button
              onClick={prevStage}
              className="shrink-0 flex h-7 w-7 items-center justify-center rounded-lg bg-slate-900 border border-slate-700 text-slate-200 active:bg-slate-800"
              aria-label="Previous Stage"
            >
              <ChevronLeft className="h-4 w-4" />
            </button>

            <select
              value={activeStage}
              onChange={(e) => setActiveStage(e.target.value as StageId)}
              aria-label="Select pipeline stage"
              className="flex-1 min-w-0 rounded-lg bg-indigo-950/75 border border-indigo-500/60 px-2 py-1 text-xs font-bold text-indigo-100 truncate"
            >
              {STAGE_ORDER.map((stageId) => {
                const m = STAGE_META_MAP[stageId];
                return (
                  <option key={stageId} value={stageId}>
                    {m.stepNum} · {m.label}
                  </option>
                );
              })}
            </select>

            <button
              onClick={nextStage}
              className="shrink-0 flex h-7 w-7 items-center justify-center rounded-lg bg-slate-900 border border-slate-700 text-slate-200 active:bg-slate-800"
              aria-label="Next Stage"
            >
              <ChevronRight className="h-4 w-4" />
            </button>

            {/* 1-Finger Drag Mode Toggle (Orbit vs. Pan) */}
            <button
              onClick={() =>
                setMobileOneFingerMode(mobileOneFingerMode === 'orbit' ? 'pan' : 'orbit')
              }
              className="shrink-0 flex items-center gap-1 rounded-lg bg-slate-900 border border-slate-700 px-2 py-1 text-[10.5px] font-semibold text-slate-200"
              title="Switch 1-finger touch drag between 3D Orbit and Pan"
            >
              {mobileOneFingerMode === 'orbit' ? (
                <>
                  <Rotate3d className="h-3 w-3 text-indigo-300" />
                  <span>Orbit</span>
                </>
              ) : (
                <>
                  <Move className="h-3 w-3 text-sky-300" />
                  <span>Pan</span>
                </>
              )}
            </button>

            {/* Token Neighborhood Zoom vs. Fit Entire Sequence on wide stages */}
            {isWideTokenStage && (
              <button
                onClick={() => setMobileFocusSelectedToken(!mobileFocusSelectedToken)}
                className={`shrink-0 flex items-center gap-1 rounded-lg border px-2 py-1 text-[10.5px] font-semibold ${
                  mobileFocusSelectedToken
                    ? 'bg-sky-500/25 border-sky-400/70 text-sky-200'
                    : 'bg-slate-900 border-slate-700 text-slate-300'
                }`}
                title="Toggle between zooming onto the active token or fitting all tokens"
              >
                <Focus className="h-3 w-3" />
                <span>{mobileFocusSelectedToken ? 'Token' : 'All'}</span>
              </button>
            )}
          </div>
        </header>
      )}

      {/* Subtle corner badge on mobile recommending a desktop screen */}
      {!desktopHintDismissed && !mobileHudHidden && (
        <div className="lg:hidden relative z-20 mx-2.5 mt-1.5 flex justify-end pointer-events-none">
          <div className="pointer-events-auto inline-flex items-center gap-1.5 rounded-full bg-slate-950/85 border border-indigo-400/35 px-2.5 py-1 text-[10.5px] text-indigo-100/90 shadow-lg backdrop-blur-md">
            <Monitor className="h-3 w-3 shrink-0 text-indigo-300" />
            <span>Best viewed on a larger desktop screen</span>
            <button
              onClick={() => setDesktopHintDismissed(true)}
              className="ml-0.5 rounded-full p-0.5 text-slate-400 hover:text-white active:text-white"
              aria-label="Dismiss desktop recommendation"
            >
              <X className="h-3 w-3" />
            </button>
          </div>
        </div>
      )}
    </>
  );
}
