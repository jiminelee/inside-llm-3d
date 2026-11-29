import { ReactNode, useState } from 'react';

export type CompareViewMode = 'side-by-side' | 'before' | 'after';

interface BeforeAfterCompareProps {
  beforeLabel: string;
  afterLabel: string;
  beforeContent: ReactNode;
  afterContent: ReactNode;
  defaultMode?: CompareViewMode;
}

export function BeforeAfterCompare({
  beforeLabel,
  afterLabel,
  beforeContent,
  afterContent,
  defaultMode = 'side-by-side',
}: BeforeAfterCompareProps) {
  const [mode, setMode] = useState<CompareViewMode>(defaultMode);

  return (
    <div className="space-y-3">
      <div className="inline-flex rounded-xl border border-slate-800 bg-slate-950 p-1 text-xs sm:text-sm">
        {(
          [
            { id: 'side-by-side', label: 'Side-by-Side' },
            { id: 'before', label: `Before: ${beforeLabel}` },
            { id: 'after', label: `After: ${afterLabel}` },
          ] as const
        ).map((tab) => (
          <button
            key={tab.id}
            type="button"
            onClick={() => setMode(tab.id)}
            className={`rounded-lg px-3 py-1.5 font-medium transition-colors ${
              mode === tab.id
                ? 'bg-indigo-600 text-white shadow'
                : 'text-slate-300 hover:text-white'
            }`}
          >
            {tab.label}
          </button>
        ))}
      </div>

      <div
        className={`grid gap-4 ${
          mode === 'side-by-side' ? 'grid-cols-1 lg:grid-cols-2' : 'grid-cols-1'
        }`}
      >
        {(mode === 'side-by-side' || mode === 'before') && (
          <div className="rounded-2xl border border-slate-800 bg-slate-950/75 p-5 space-y-3">
            <div className="text-xs font-mono uppercase tracking-wider text-slate-300">
              Before · {beforeLabel}
            </div>
            {beforeContent}
          </div>
        )}
        {(mode === 'side-by-side' || mode === 'after') && (
          <div className="rounded-2xl border border-emerald-500/30 bg-emerald-950/10 p-5 space-y-3">
            <div className="text-xs font-mono uppercase tracking-wider text-emerald-300">
              After · {afterLabel}
            </div>
            {afterContent}
          </div>
        )}
      </div>
    </div>
  );
}
