import { RelativeDotPoint } from '../../engine/rope';
import { CONCEPT_COLORS } from '../viz3d/colorTokens';

interface RopeDotProductChartProps {
  points: RelativeDotPoint[];
  queryPos: number;
  selectedKeyPos: number;
  shiftProof: {
    shiftDelta: number;
    originalDot: number;
    shiftedDot: number;
  };
  onSelectKeyPos: (keyPos: number) => void;
}

/**
 * Interactive SVG chart showing how (R_m q) · (R_n k) / sqrt(d_head) varies
 * with relative distance (m - n), plus live proof of shift invariance.
 */
export function RopeDotProductChart({
  points,
  queryPos,
  selectedKeyPos,
  shiftProof,
  onSelectKeyPos,
}: RopeDotProductChartProps) {
  if (!points.length) return null;

  const width = 560;
  const height = 185;
  const padL = 44;
  const padR = 16;
  const padT = 18;
  const padB = 30;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const vals = points.map((p) => p.scaledDot);
  const minVal = Math.min(...vals, -0.5);
  const maxVal = Math.max(...vals, 0.5);
  const span = Math.max(maxVal - minVal, 0.25);

  const xOf = (idx: number) =>
    padL + (points.length <= 1 ? plotW / 2 : (idx / (points.length - 1)) * plotW);
  const yOf = (val: number) => padT + ((maxVal - val) / span) * plotH;

  const zeroY = yOf(0);
  const pathD = points
    .map((p, i) => `${i === 0 ? 'M' : 'L'} ${xOf(i).toFixed(1)} ${yOf(p.scaledDot).toFixed(1)}`)
    .join(' ');

  const selectedPoint = points[selectedKeyPos] ?? points[0];

  return (
    <div className="rounded-xl border border-slate-800 bg-slate-950/80 p-4 space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <div className="text-xs font-bold text-white">
            Attention Score by Relative Distance (m − n)
          </div>
          <div className="text-[11px] text-slate-400">
            Click any point to move Key (n). Current distance Δ = m − n ={' '}
            <span className="font-mono font-bold text-amber-300">
              {queryPos - selectedKeyPos >= 0 ? `+${queryPos - selectedKeyPos}` : queryPos - selectedKeyPos}
            </span>
          </div>
        </div>

        <div className="rounded-lg border border-emerald-500/35 bg-emerald-950/25 px-3 py-1.5 font-mono text-[10.5px] text-emerald-200">
          <div>
            Shift both tokens by +{shiftProof.shiftDelta} → identical score:
          </div>
          <div>
            ({queryPos}, {selectedKeyPos}) = <strong>{shiftProof.originalDot.toFixed(4)}</strong>{' '}
            === ({queryPos + shiftProof.shiftDelta}, {selectedKeyPos + shiftProof.shiftDelta}) ={' '}
            <strong>{shiftProof.shiftedDot.toFixed(4)}</strong>
          </div>
        </div>
      </div>

      <svg viewBox={`0 0 ${width} ${height}`} className="w-full h-auto">
        {/* Zero line */}
        {zeroY >= padT && zeroY <= padT + plotH && (
          <line
            x1={padL}
            y1={zeroY}
            x2={width - padR}
            y2={zeroY}
            stroke="#334155"
            strokeDasharray="4 4"
            strokeWidth="1"
          />
        )}

        {/* Y-axis ticks */}
        <text x={padL - 6} y={padT + 4} textAnchor="end" fill="#94a3b8" fontSize="9.5" fontFamily="monospace">
          {maxVal.toFixed(2)}
        </text>
        <text x={padL - 6} y={padT + plotH} textAnchor="end" fill="#94a3b8" fontSize="9.5" fontFamily="monospace">
          {minVal.toFixed(2)}
        </text>

        {/* Curve */}
        <path d={pathD} fill="none" stroke={CONCEPT_COLORS.token} strokeWidth="2.4" />

        {/* Points */}
        {points.map((pt, idx) => {
          const cx = xOf(idx);
          const cy = yOf(pt.scaledDot);
          const isKey = idx === selectedKeyPos;
          const isQuery = idx === queryPos;
          return (
            <g
              key={pt.keyPos}
              onClick={() => onSelectKeyPos(idx)}
              className="cursor-pointer"
            >
              {isQuery && (
                <line
                  x1={cx}
                  y1={padT}
                  x2={cx}
                  y2={padT + plotH}
                  stroke={CONCEPT_COLORS.query}
                  strokeOpacity="0.45"
                  strokeDasharray="2 2"
                />
              )}
              <circle
                cx={cx}
                cy={cy}
                r={isKey ? 6 : 3.5}
                fill={isKey ? CONCEPT_COLORS.positional : isQuery ? CONCEPT_COLORS.query : CONCEPT_COLORS.key}
                stroke="#060913"
                strokeWidth="1.5"
              />
              {points.length <= 24 || idx % 4 === 0 ? (
                <text
                  x={cx}
                  y={height - 10}
                  textAnchor="middle"
                  fill={isKey ? '#fbbf24' : pt.relativeOffset === 0 ? '#a78bfa' : '#94a3b8'}
                  fontSize="9"
                  fontFamily="monospace"
                >
                  {pt.relativeOffset > 0 ? `+${pt.relativeOffset}` : `${pt.relativeOffset}`}
                </text>
              ) : null}
            </g>
          );
        })}
      </svg>

      {selectedPoint && (
        <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono text-slate-400 border-t border-slate-800/80 pt-2">
          <span>
            Query pos m=<strong className="text-violet-300">{queryPos}</strong> · Key pos n=
            <strong className="text-cyan-300">{selectedKeyPos}</strong> · Relative offset (m−n)=
            <strong className="text-amber-300">{selectedPoint.relativeOffset}</strong>
          </span>
          <span>
            Scaled Logit ={' '}
            <strong className="text-sky-300">{selectedPoint.scaledDot.toFixed(4)}</strong>
          </span>
        </div>
      )}
    </div>
  );
}
