import { ChevronLeft, ChevronRight } from 'lucide-react';
import { STAGE_META_MAP, STAGE_ORDER } from '../scene/layout';
import { useVisualizerStore } from '../store/useVisualizerStore';

export function StageStepper() {
  const activeStage = useVisualizerStore((s) => s.activeStage);
  const setActiveStage = useVisualizerStore((s) => s.setActiveStage);
  const prevStage = useVisualizerStore((s) => s.prevStage);
  const nextStage = useVisualizerStore((s) => s.nextStage);

  return (
    <div className="mt-2 pt-2 border-t border-slate-800/80 flex items-center justify-between gap-2">
      <div className="flex items-center gap-1.5 overflow-x-auto pb-0.5">
        <span className="text-[10px] font-semibold uppercase tracking-wider text-slate-400 shrink-0 mr-0.5">
          Stage:
        </span>

        <button
          onClick={prevStage}
          className="shrink-0 flex items-center justify-center h-7 w-7 rounded-lg bg-slate-900 hover:bg-slate-800 border border-slate-800 hover:border-slate-600 text-slate-300 hover:text-white transition-colors"
          title="Previous Stage (←)"
        >
          <ChevronLeft className="h-3.5 w-3.5" />
        </button>

        <div className="flex items-center gap-1">
          {STAGE_ORDER.map((stageId) => {
            const meta = STAGE_META_MAP[stageId];
            const isActive = activeStage === stageId;
            return (
              <button
                key={stageId}
                onClick={() => setActiveStage(stageId)}
                className={`shrink-0 flex items-center gap-1.5 rounded-lg px-2.5 py-1 text-xs transition-all ${
                  isActive
                    ? 'bg-indigo-600 text-white font-semibold shadow-md ring-1 ring-indigo-400'
                    : 'bg-slate-900/80 hover:bg-slate-800 text-slate-300 border border-slate-800/80 hover:border-slate-700'
                }`}
              >
                <span
                  className={`rounded px-1 py-0.2 font-mono text-[10px] ${
                    isActive ? 'bg-white/20 text-white' : 'bg-slate-800 text-slate-400'
                  }`}
                >
                  {meta.stepNum}
                </span>
                <span className="whitespace-nowrap">{meta.shortLabel}</span>
              </button>
            );
          })}
        </div>

        <button
          onClick={nextStage}
          className="shrink-0 flex items-center justify-center h-7 w-7 rounded-lg bg-slate-900 hover:bg-slate-800 border border-slate-800 hover:border-slate-600 text-slate-300 hover:text-white transition-colors"
          title="Next Stage (→)"
        >
          <ChevronRight className="h-3.5 w-3.5" />
        </button>
      </div>

      <div className="hidden xl:block shrink-0 text-[10px] text-slate-400 font-mono">
        Left-Drag: Pan · Right-Drag: Orbit · Scroll: Zoom · ←/→: Stage
      </div>
    </div>
  );
}
