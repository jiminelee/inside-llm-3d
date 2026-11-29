/**
 * 2D visual step-by-step comparison for Section 3 (The Innovation):
 * Without KV Cache (recomputing every past token on every decode step)
 * vs. With KV Cache (reusing cached K/V blocks and computing only 1 new token per step).
 */
export function KvCachePipelineDiagram() {
  const steps = [
    { step: 1, total: 4, label: 'Step 1 (Prefill)' },
    { step: 2, total: 5, label: 'Step 2 (+1 tok)' },
    { step: 3, total: 6, label: 'Step 3 (+1 tok)' },
    { step: 4, total: 7, label: 'Step 4 (+1 tok)' },
  ];

  return (
    <div className="grid gap-4 lg:grid-cols-2">
      {/* Left: Without KV Cache */}
      <div className="rounded-2xl border border-rose-500/30 bg-rose-950/10 p-4 space-y-3">
        <div className="flex items-center justify-between text-xs font-mono">
          <span className="font-bold text-rose-300">WITHOUT KV CACHE</span>
          <span className="text-rose-200/80">22 token K/V projections</span>
        </div>

        <div className="space-y-2">
          {steps.map((s) => (
            <div key={`nc-${s.step}`} className="flex items-center gap-2 text-[10.5px] font-mono">
              <span className="w-24 shrink-0 text-slate-400">{s.label}</span>
              <div className="flex flex-wrap gap-1">
                {Array.from({ length: s.total }).map((_, i) => (
                  <span
                    key={i}
                    className="rounded border border-rose-400/50 bg-rose-500/25 px-2 py-0.5 text-rose-200 font-bold"
                  >
                    t{i}
                  </span>
                ))}
              </div>
            </div>
          ))}
        </div>

        <div className="text-[11px] text-slate-400 border-t border-slate-800/80 pt-2">
          Every red block is <strong className="text-rose-300">recomputed from scratch</strong> on
          every single step.
        </div>
      </div>

      {/* Right: With KV Cache */}
      <div className="rounded-2xl border border-emerald-500/30 bg-emerald-950/10 p-4 space-y-3">
        <div className="flex items-center justify-between text-xs font-mono">
          <span className="font-bold text-emerald-300">WITH KV CACHE</span>
          <span className="text-emerald-200/90">7 token K/V projections</span>
        </div>

        <div className="space-y-2">
          {steps.map((s) => (
            <div key={`wc-${s.step}`} className="flex items-center gap-2 text-[10.5px] font-mono">
              <span className="w-24 shrink-0 text-slate-400">{s.label}</span>
              <div className="flex flex-wrap gap-1">
                {Array.from({ length: s.total }).map((_, i) => {
                  const isCached = s.step > 1 && i < s.total - 1;
                  return (
                    <span
                      key={i}
                      className={`rounded border px-2 py-0.5 font-bold ${
                        isCached
                          ? 'border-cyan-400/40 bg-cyan-500/15 text-cyan-300'
                          : 'border-amber-400/60 bg-amber-500/25 text-amber-200'
                      }`}
                    >
                      t{i}
                    </span>
                  );
                })}
              </div>
            </div>
          ))}
        </div>

        <div className="text-[11px] text-slate-400 border-t border-slate-800/80 pt-2">
          <span className="text-cyan-300 font-semibold">Cyan = Reused from KV Cache</span> ·{' '}
          <span className="text-amber-300 font-semibold">Amber = Newly Computed (1 token)</span>
        </div>
      </div>
    </div>
  );
}
