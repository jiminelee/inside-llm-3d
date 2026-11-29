import { buildHistogram, VectorStats } from '../../engine/norm';

interface HistogramCardProps {
  title: string;
  accentColor: string;
  values: number[];
  stats: VectorStats;
  rangeMin: number;
  rangeMax: number;
}

function HistogramCard({
  title,
  accentColor,
  values,
  stats,
  rangeMin,
  rangeMax,
}: HistogramCardProps) {
  const bins = buildHistogram(values, 15, rangeMin, rangeMax);
  const zeroPct = Math.max(0, Math.min(100, ((0 - rangeMin) / (rangeMax - rangeMin)) * 100));
  const meanPct = Math.max(
    0,
    Math.min(100, ((stats.mean - rangeMin) / (rangeMax - rangeMin)) * 100)
  );

  return (
    <div className="rounded-xl border border-slate-800 bg-slate-950/80 p-3.5 space-y-2.5">
      <div className="flex items-center justify-between gap-2">
        <span className="text-xs font-bold text-white">{title}</span>
        <span className="font-mono text-[10.5px] text-slate-400">
          RMS = <strong style={{ color: accentColor }}>{stats.rms.toFixed(3)}</strong>
        </span>
      </div>

      {/* Histogram bars */}
      <div className="relative h-24 w-full flex items-end gap-[2px] border-b border-slate-800 pt-2">
        {/* Zero reference line */}
        <div
          className="pointer-events-none absolute top-0 bottom-0 w-px border-l border-dashed border-slate-600"
          style={{ left: `${zeroPct}%` }}
        />
        {/* Mean marker line */}
        <div
          className="pointer-events-none absolute top-0 bottom-0 w-0.5"
          style={{ left: `${meanPct}%`, backgroundColor: accentColor, opacity: 0.85 }}
          title={`Mean μ = ${stats.mean.toFixed(3)}`}
        />

        {bins.map((b, i) => (
          <div key={i} className="flex-1 flex flex-col justify-end h-full">
            <div
              className="w-full rounded-t-[2px] transition-all duration-150"
              style={{
                height: `${Math.max(b.count > 0 ? 8 : 0, b.ratio * 92)}%`,
                backgroundColor: accentColor,
                opacity: 0.72,
              }}
              title={`[${b.center.toFixed(2)}]: ${b.count} dims`}
            />
          </div>
        ))}
      </div>

      <div className="grid grid-cols-3 gap-1.5 text-center font-mono text-[10.5px]">
        <div className="rounded bg-slate-900/90 py-1 border border-slate-800">
          <div className="text-slate-300 text-[11px]">Mean (μ)</div>
          <div className="text-slate-200 font-bold">{stats.mean.toFixed(3)}</div>
        </div>
        <div className="rounded bg-slate-900/90 py-1 border border-slate-800">
          <div className="text-slate-300 text-[11px]">Var (σ²)</div>
          <div className="text-slate-200 font-bold">{stats.variance.toFixed(3)}</div>
        </div>
        <div className="rounded bg-slate-900/90 py-1 border border-slate-800">
          <div className="text-slate-300 text-[11px]">RMS</div>
          <div className="font-bold" style={{ color: accentColor }}>
            {stats.rms.toFixed(3)}
          </div>
        </div>
      </div>
    </div>
  );
}

interface NormDistributionChartProps {
  rawVec: number[];
  lnVec: number[];
  rmsVec: number[];
  rawStats: VectorStats;
  lnStats: VectorStats;
  rmsStats: VectorStats;
}

export function NormDistributionChart({
  rawVec,
  lnVec,
  rmsVec,
  rawStats,
  lnStats,
  rmsStats,
}: NormDistributionChartProps) {
  const maxAbsRaw = Math.max(3, Math.abs(rawStats.min), Math.abs(rawStats.max));
  return (
    <div className="grid gap-3 md:grid-cols-3">
      <HistogramCard
        title="1. Raw Input (x)"
        accentColor="#fbbf24"
        values={rawVec}
        stats={rawStats}
        rangeMin={-maxAbsRaw}
        rangeMax={maxAbsRaw}
      />
      <HistogramCard
        title="2. LayerNorm (Centered)"
        accentColor="#38bdf8"
        values={lnVec}
        stats={lnStats}
        rangeMin={-3}
        rangeMax={3}
      />
      <HistogramCard
        title="3. RMSNorm (No Centering)"
        accentColor="#34d399"
        values={rmsVec}
        stats={rmsStats}
        rangeMin={-3}
        rangeMax={3}
      />
    </div>
  );
}
