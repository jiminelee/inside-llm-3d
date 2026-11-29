import { DATA_SOURCE_LABELS, DataSourceMode } from '../../app/curriculum';

interface DataSourceBadgeProps {
  modes: DataSourceMode[];
  note?: string;
}

/**
 * Transparently labels whether a visualization uses Real Model Activations,
 * Architecture Simulation, Algorithm Simulation, or Theoretical Analysis.
 */
export function DataSourceBadge({ modes, note }: DataSourceBadgeProps) {
  return (
    <div className="rounded-xl border border-slate-800/90 bg-slate-950/75 px-3.5 py-2.5 space-y-1.5">
      <div className="flex flex-wrap items-center gap-2">
        <span className="text-[10.5px] font-mono uppercase tracking-wider text-slate-400">
          Data Provenance:
        </span>
        {modes.map((mode) => {
          const info = DATA_SOURCE_LABELS[mode];
          return (
            <span
              key={mode}
              title={info.description}
              className={`rounded-md border px-2 py-0.5 text-[11px] font-mono font-medium ${info.badgeClass}`}
            >
              {info.label}
            </span>
          );
        })}
      </div>
      {note && <p className="text-xs leading-relaxed text-slate-400">{note}</p>}
    </div>
  );
}
