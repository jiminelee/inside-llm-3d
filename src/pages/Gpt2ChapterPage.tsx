import { useEffect } from 'react';
import { ArrowRight } from 'lucide-react';
import { getAdjacentChapters } from '../app/curriculum';
import { RouteLink } from '../app/router';
import { VisualizerCanvas } from '../scene/VisualizerCanvas';
import { TopPromptBar } from '../ui/TopPromptBar';
import { UnifiedSidePanel } from '../ui/UnifiedSidePanel';
import { useVisualizerStore } from '../store/useVisualizerStore';

/**
 * Part I: The Origin — Inside GPT-2 (Full 8-Stage 3D Interactive Pipeline).
 * Preserves 100% of the original GPT-2 Small (124M) visualizer experience.
 */
export function Gpt2ChapterPage() {
  const { next: nextChapter } = getAdjacentChapters('/part-1/gpt2');
  const initialize = useVisualizerStore((s) => s.initialize);
  const manifest = useVisualizerStore((s) => s.manifest);
  const isLoading = useVisualizerStore((s) => s.isLoading);
  const error = useVisualizerStore((s) => s.error);
  const isAutoLooping = useVisualizerStore((s) => s.isAutoLooping);
  const setIsAutoLooping = useVisualizerStore((s) => s.setIsAutoLooping);
  const arAnim = useVisualizerStore((s) => s.arAnim);
  const promptBundle = useVisualizerStore((s) => s.promptBundle);
  const stepIndex = useVisualizerStore((s) => s.stepIndex);
  const nextGenerationStep = useVisualizerStore((s) => s.nextGenerationStep);
  const nextStage = useVisualizerStore((s) => s.nextStage);
  const prevStage = useVisualizerStore((s) => s.prevStage);

  useEffect(() => {
    if (!manifest) {
      initialize();
    }
  }, [initialize, manifest]);

  // Auto-loop waits until each 3-phase animation finishes + a 0.9s breathing pause
  useEffect(() => {
    if (!isAutoLooping) return;
    if (arAnim?.active) return;

    if (promptBundle && stepIndex >= promptBundle.steps.length - 1) {
      const doneTimer = window.setTimeout(() => setIsAutoLooping(false), 800);
      return () => window.clearTimeout(doneTimer);
    }

    const timer = window.setTimeout(() => {
      nextGenerationStep();
    }, 900);
    return () => window.clearTimeout(timer);
  }, [isAutoLooping, arAnim?.active, promptBundle, stepIndex, nextGenerationStep, setIsAutoLooping]);

  // Keyboard navigation (Left / Right arrows for stages)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) return;
      if (e.key === 'ArrowRight') nextStage();
      if (e.key === 'ArrowLeft') prevStage();
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [nextStage, prevStage]);

  return (
    <div className="relative w-full h-full overflow-hidden flex flex-col justify-between pointer-events-none select-none">
      {/* Fullscreen Interactive Three.js Scene */}
      <VisualizerCanvas />

      {/* Top Sentence & Autoregressive Timeline Bar */}
      <TopPromptBar />

      {/* Desktop: Single Left Dock | Mobile: Bottom Sheet Dock */}
      <main className="relative z-10 flex-1 flex items-end lg:items-start justify-center lg:justify-start px-0 pb-0 lg:px-3 lg:py-3 overflow-hidden pointer-events-none">
        <UnifiedSidePanel />
      </main>

      {/* Bottom-right Next Chapter Button (Desktop) */}
      {nextChapter && (
        <div className="pointer-events-auto absolute bottom-4 right-4 z-20 hidden lg:block">
          <RouteLink
            to={nextChapter.route}
            className="group flex flex-col items-end rounded-xl border border-slate-700/80 bg-slate-950/85 px-4 py-2.5 text-right shadow-2xl backdrop-blur-md hover:border-indigo-400/60 hover:bg-slate-900/95 transition-colors"
          >
            <div className="text-[10.5px] font-mono text-slate-400">Next Chapter →</div>
            <div className="mt-0.5 inline-flex items-center gap-1.5 text-xs font-bold text-white group-hover:text-indigo-200 transition-colors">
              <span>
                {nextChapter.number} · {nextChapter.title}
              </span>
              <ArrowRight className="h-3.5 w-3.5 transition-transform group-hover:translate-x-0.5" />
            </div>
          </RouteLink>
        </div>
      )}

      {/* Loading / Error Overlays */}
      {isLoading && (
        <div className="pointer-events-auto absolute inset-0 z-50 flex items-center justify-center bg-slate-950/75 backdrop-blur-sm">
          <div className="rounded-2xl bg-slate-900 border border-indigo-500/40 px-6 py-4 text-center shadow-2xl">
            <div className="mx-auto mb-2 h-6 w-6 animate-spin rounded-full border-2 border-indigo-400 border-t-transparent" />
            <div className="text-sm font-semibold text-white">
              Loading precomputed GPT-2 activations…
            </div>
          </div>
        </div>
      )}

      {error && (
        <div className="pointer-events-auto absolute inset-0 z-50 flex items-center justify-center bg-slate-950/85">
          <div className="max-w-md rounded-2xl bg-rose-950/90 border border-rose-500 p-6 text-center text-rose-100">
            <div className="text-base font-bold mb-1">Failed to Load Data</div>
            <div className="text-xs opacity-90">{error}</div>
          </div>
        </div>
      )}
    </div>
  );
}
