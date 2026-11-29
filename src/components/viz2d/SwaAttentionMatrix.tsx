import { isAllowedInWindow } from '../../engine/swa';

interface SwaAttentionMatrixProps {
  tokens: string[];
  windowSize: number;
  mode: 'full' | 'sliding-window';
  /** Optional real attention weights [N][N] (0..1); if omitted, renders binary mask cells */
  weights?: number[][];
  selectedQueryIdx: number;
  onSelectQuery: (idx: number) => void;
  title?: string;
  subtitle?: string;
}

/**
 * 2D Attention Matrix / Mask Heatmap contrasting Full Causal Attention (lower triangle)
 * with Sliding Window Attention (diagonal band of width W).
 */
export function SwaAttentionMatrix({
  tokens,
  windowSize,
  mode,
  weights,
  selectedQueryIdx,
  onSelectQuery,
  title,
  subtitle,
}: SwaAttentionMatrixProps) {
  const n = tokens.length;
  const effectiveW = mode === 'full' ? n : Math.max(1, windowSize);
  const safeQ = Math.min(selectedQueryIdx, Math.max(0, n - 1));

  return (
    <div className="rounded-xl border border-slate-800 bg-slate-950/80 p-3.5 space-y-3">
      {(title || subtitle) && (
        <div>
          {title && <div className="text-xs font-bold text-white">{title}</div>}
          {subtitle && <div className="text-[11px] text-slate-400 mt-0.5">{subtitle}</div>}
        </div>
      )}

      <div className="overflow-x-auto">
        <div
          className="inline-grid gap-[2px] font-mono text-[10.5px]"
          style={{
            gridTemplateColumns: `minmax(54px, auto) repeat(${n}, minmax(20px, 1fr))`,
          }}
        >
          {/* Top-left corner */}
          <div className="flex items-end justify-end pr-1.5 pb-1 text-[10.5px] text-slate-400">
            Q \ K
          </div>

          {/* Column (Key) headers */}
          {tokens.map((tok, kIdx) => {
            const inActiveRowWindow = isAllowedInWindow(safeQ, kIdx, effectiveW);
            return (
              <div
                key={`col-${kIdx}`}
                title={`Key #${kIdx}: ${tok}`}
                className={`px-0.5 pb-1 text-center truncate ${
                  inActiveRowWindow ? 'text-cyan-300 font-bold' : 'text-slate-400'
                }`}
              >
                {n <= 12 ? tok.slice(0, 4) : kIdx}
              </div>
            );
          })}

          {/* Rows (Queries) */}
          {tokens.map((qTok, qIdx) => {
            const isSelectedRow = qIdx === safeQ;
            return (
              <div key={`row-wrap-${qIdx}`} className="contents">
                {/* Row Header */}
                <button
                  type="button"
                  onClick={() => onSelectQuery(qIdx)}
                  className={`pr-1.5 text-right truncate rounded-l transition-colors ${
                    isSelectedRow
                      ? 'text-violet-300 font-bold bg-violet-500/15'
                      : 'text-slate-400 hover:text-white'
                  }`}
                  title={`Click to inspect Query #${qIdx}: ${qTok}`}
                >
                  {qIdx}:{qTok.slice(0, 5)}
                </button>

                {/* Matrix Cells */}
                {tokens.map((_, kIdx) => {
                  const isFuture = kIdx > qIdx;
                  const allowed = isAllowedInWindow(qIdx, kIdx, effectiveW);
                  const clippedByWindow = !isFuture && !allowed;
                  const w = weights?.[qIdx]?.[kIdx] ?? (allowed ? 0.65 : 0);

                  let bgStyle: string;
                  if (isFuture) {
                    bgStyle = 'rgba(15, 23, 42, 0.35)';
                  } else if (clippedByWindow) {
                    bgStyle = isSelectedRow
                      ? 'rgba(251, 113, 133, 0.22)'
                      : 'rgba(15, 23, 42, 0.72)';
                  } else if (weights) {
                    // Intensity proportional to real Softmax weight
                    const alpha = Math.min(1, 0.14 + Math.sqrt(w) * 0.86);
                    bgStyle =
                      mode === 'sliding-window'
                        ? `rgba(251, 191, 36, ${alpha.toFixed(2)})`
                        : `rgba(56, 189, 248, ${alpha.toFixed(2)})`;
                  } else {
                    bgStyle =
                      mode === 'sliding-window'
                        ? isSelectedRow
                          ? 'rgba(251, 191, 36, 0.85)'
                          : 'rgba(251, 191, 36, 0.45)'
                        : isSelectedRow
                          ? 'rgba(56, 189, 248, 0.85)'
                          : 'rgba(56, 189, 248, 0.42)';
                  }

                  return (
                    <button
                      key={`cell-${qIdx}-${kIdx}`}
                      type="button"
                      onClick={() => onSelectQuery(qIdx)}
                      title={
                        isFuture
                          ? `Future masked (q=${qIdx}, k=${kIdx})`
                          : clippedByWindow
                            ? `Outside window W=${effectiveW} (distance ${qIdx - kIdx})`
                            : weights
                              ? `q=${qIdx} → k=${kIdx}: ${(w * 100).toFixed(1)}%`
                              : `Allowed (distance ${qIdx - kIdx})`
                      }
                      style={{ backgroundColor: bgStyle }}
                      className={`h-5 sm:h-6 rounded-[3px] border transition-all ${
                        isSelectedRow && allowed
                          ? 'border-white/50'
                          : clippedByWindow && isSelectedRow
                            ? 'border-rose-500/40'
                            : 'border-slate-900/60'
                      }`}
                    />
                  );
                })}
              </div>
            );
          })}
        </div>
      </div>

      {/* Compact Legend */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-t border-slate-800/80 pt-2 text-[10.5px] font-mono text-slate-400">
        <div className="flex flex-wrap items-center gap-3">
          <span className="inline-flex items-center gap-1.5">
            <span
              className={`h-2.5 w-2.5 rounded-[2px] ${
                mode === 'sliding-window' ? 'bg-amber-400' : 'bg-sky-400'
              }`}
            />
            Active Attention
          </span>
          {mode === 'sliding-window' && (
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-[2px] bg-rose-400/30 border border-rose-500/50" />
              Clipped by Window (W={effectiveW})
            </span>
          )}
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-[2px] bg-slate-900 border border-slate-800" />
            Causal Future Mask
          </span>
        </div>
        <span>
          Row #{safeQ} attends to{' '}
          <strong className="text-white">{Math.min(safeQ + 1, effectiveW)}</strong> /{' '}
          {safeQ + 1} past tokens
        </span>
      </div>
    </div>
  );
}
