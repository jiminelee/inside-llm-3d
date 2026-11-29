import {
  computeInverseFrequencies,
  computeRotationAngle,
  extractPair,
  rotate2D,
  RopePairing,
} from '../../engine/rope';
import { CONCEPT_COLORS } from '../viz3d/colorTokens';

interface RopePlaneVisualizerProps {
  qBase: number[];
  kBase: number[];
  queryPos: number;
  keyPos: number;
  pairIndex: number;
  baseTheta: number;
  pairing: RopePairing;
  onSelectPair: (pairIndex: number) => void;
}

function formatDeg(rad: number): string {
  const deg = ((rad * 180) / Math.PI) % 360;
  return `${deg.toFixed(1)}°`;
}

/**
 * 2D plane rotation diagram for a selected dimension pair (x_i, y_i)
 * plus a multi-frequency clock bank showing fast vs. slow rotary subspaces.
 */
export function RopePlaneVisualizer({
  qBase,
  kBase,
  queryPos,
  keyPos,
  pairIndex,
  baseTheta,
  pairing,
  onSelectPair,
}: RopePlaneVisualizerProps) {
  const dHead = qBase.length || 64;
  const half = Math.floor(dHead / 2);

  const [qx0, qy0] = extractPair(qBase, pairIndex, pairing);
  const [kx0, ky0] = extractPair(kBase, pairIndex, pairing);

  const angleQ = computeRotationAngle(queryPos, pairIndex, dHead, baseTheta);
  const angleK = computeRotationAngle(keyPos, pairIndex, dHead, baseTheta);
  const [qx1, qy1] = rotate2D(qx0, qy0, angleQ);
  const [kx1, ky1] = rotate2D(kx0, ky0, angleK);

  const qMag = Math.hypot(qx0, qy0);
  const kMag = Math.hypot(kx0, ky0);
  const scaleMax = Math.max(qMag, kMag, 0.5) * 1.18;

  const cx = 140;
  const cy = 140;
  const r = 104;
  const toSvg = (x: number, y: number): [number, number] => [
    cx + (x / scaleMax) * r,
    cy - (y / scaleMax) * r,
  ];

  const [q0x, q0y] = toSvg(qx0, qy0);
  const [q1x, q1y] = toSvg(qx1, qy1);
  const [k0x, k0y] = toSvg(kx0, ky0);
  const [k1x, k1y] = toSvg(kx1, ky1);

  const freqs = computeInverseFrequencies(dHead, baseTheta);
  const clockIndices = [0, 2, 5, 10, 15, 20, 25, half - 1].filter(
    (idx, pos, arr) => idx < half && arr.indexOf(idx) === pos
  );

  const pairDot = qx1 * kx1 + qy1 * ky1;
  const pairLabel =
    pairing === 'half-split' ? `(d${pairIndex}, d${pairIndex + half})` : `(d${pairIndex * 2}, d${pairIndex * 2 + 1})`;

  return (
    <div className="grid gap-4 lg:grid-cols-12">
      {/* Left: Active 2D Subspace Rotation Plane */}
      <div className="lg:col-span-6 rounded-xl border border-slate-800 bg-slate-950/80 p-4 space-y-3">
        <div className="flex items-center justify-between gap-2">
          <div>
            <div className="text-xs font-bold text-white">
              2D Rotation Pair #{pairIndex}{' '}
              <span className="font-mono text-slate-400">{pairLabel}</span>
            </div>
            <div className="text-[11px] font-mono text-slate-400">
              θ_{pairIndex} = {freqs[pairIndex]?.toExponential(2)} rad/pos
            </div>
          </div>
          <div className="rounded-lg border border-amber-400/35 bg-amber-500/10 px-2.5 py-1 text-right font-mono text-[11px] text-amber-200">
            Δangle = {formatDeg(angleQ - angleK)}
          </div>
        </div>

        <div className="flex justify-center">
          <svg viewBox="0 0 280 280" className="h-[240px] w-[240px] sm:h-[260px] sm:w-[260px]">
            {/* Reference Circles & Axes */}
            <circle cx={cx} cy={cy} r={r} fill="none" stroke="#1e293b" strokeWidth="1" />
            <circle cx={cx} cy={cy} r={r * 0.5} fill="none" stroke="#1e293b" strokeDasharray="3 3" strokeWidth="1" />
            <line x1={cx - r - 10} y1={cy} x2={cx + r + 10} y2={cy} stroke="#334155" strokeWidth="1" />
            <line x1={cx} y1={cy - r - 10} x2={cx} y2={cy + r + 10} stroke="#334155" strokeWidth="1" />

            {/* Unrotated Q (dashed) */}
            <line
              x1={cx}
              y1={cy}
              x2={q0x}
              y2={q0y}
              stroke={CONCEPT_COLORS.query}
              strokeOpacity="0.4"
              strokeDasharray="4 3"
              strokeWidth="2"
            />
            {/* Rotated Q (solid) */}
            <line
              x1={cx}
              y1={cy}
              x2={q1x}
              y2={q1y}
              stroke={CONCEPT_COLORS.query}
              strokeWidth="3"
              strokeLinecap="round"
            />
            <circle cx={q1x} cy={q1y} r="4.5" fill={CONCEPT_COLORS.query} />

            {/* Unrotated K (dashed) */}
            <line
              x1={cx}
              y1={cy}
              x2={k0x}
              y2={k0y}
              stroke={CONCEPT_COLORS.key}
              strokeOpacity="0.4"
              strokeDasharray="4 3"
              strokeWidth="2"
            />
            {/* Rotated K (solid) */}
            <line
              x1={cx}
              y1={cy}
              x2={k1x}
              y2={k1y}
              stroke={CONCEPT_COLORS.key}
              strokeWidth="3"
              strokeLinecap="round"
            />
            <circle cx={k1x} cy={k1y} r="4.5" fill={CONCEPT_COLORS.key} />

            {/* Origin */}
            <circle cx={cx} cy={cy} r="3" fill="#e2e8f0" />

            {/* Labels */}
            <text x={q1x + 7} y={q1y - 4} fill={CONCEPT_COLORS.query} fontSize="10.5" fontFamily="monospace" fontWeight="bold">
              Q(m={queryPos})
            </text>
            <text x={k1x + 7} y={k1y + 12} fill={CONCEPT_COLORS.key} fontSize="10.5" fontFamily="monospace" fontWeight="bold">
              K(n={keyPos})
            </text>
          </svg>
        </div>

        <div className="grid grid-cols-3 gap-2 text-center font-mono text-[11px]">
          <div className="rounded-lg bg-slate-900/90 p-2 border border-slate-800">
            <div className="text-slate-400">Q rot (m·θ)</div>
            <div className="text-violet-300 font-bold">{formatDeg(angleQ)}</div>
          </div>
          <div className="rounded-lg bg-slate-900/90 p-2 border border-slate-800">
            <div className="text-slate-400">K rot (n·θ)</div>
            <div className="text-cyan-300 font-bold">{formatDeg(angleK)}</div>
          </div>
          <div className="rounded-lg bg-slate-900/90 p-2 border border-slate-800">
            <div className="text-slate-400">Pair Dot</div>
            <div className="text-emerald-300 font-bold">{pairDot.toFixed(3)}</div>
          </div>
        </div>
      </div>

      {/* Right: Multi-Frequency Rotary Clocks */}
      <div className="lg:col-span-6 rounded-xl border border-slate-800 bg-slate-950/80 p-4 space-y-3">
        <div>
          <div className="text-xs font-bold text-white">
            Multi-Frequency Rotation Clocks (Fast → Slow Pairs)
          </div>
          <p className="text-[11px] text-slate-400 mt-0.5">
            Click any clock to inspect its 2D pair. Early pairs spin quickly (local token order);
            late pairs rotate slowly (long-range position).
          </p>
        </div>

        <div className="grid grid-cols-4 gap-2.5">
          {clockIndices.map((idx) => {
            const aQ = computeRotationAngle(queryPos, idx, dHead, baseTheta);
            const aK = computeRotationAngle(keyPos, idx, dHead, baseTheta);
            const isActive = idx === pairIndex;
            const c = 28;
            const rad = 21;
            const qx = c + Math.cos(aQ) * rad;
            const qy = c - Math.sin(aQ) * rad;
            const kx = c + Math.cos(aK) * rad;
            const ky = c - Math.sin(aK) * rad;
            const wavelength = (2 * Math.PI) / freqs[idx];

            return (
              <button
                key={idx}
                type="button"
                onClick={() => onSelectPair(idx)}
                className={`rounded-xl border p-2 text-center transition-all ${
                  isActive
                    ? 'border-indigo-400 bg-indigo-950/40 shadow-md shadow-indigo-950/50'
                    : 'border-slate-800 bg-slate-900/60 hover:border-slate-700'
                }`}
              >
                <div className="font-mono text-[10px] text-slate-300 font-semibold">Pair {idx}</div>
                <svg viewBox="0 0 56 56" className="mx-auto my-1 h-12 w-12">
                  <circle cx={c} cy={c} r={rad} fill="none" stroke="#334155" strokeWidth="1.2" />
                  <line x1={c} y1={c} x2={qx} y2={qy} stroke={CONCEPT_COLORS.query} strokeWidth="2.2" strokeLinecap="round" />
                  <line x1={c} y1={c} x2={kx} y2={ky} stroke={CONCEPT_COLORS.key} strokeWidth="2.2" strokeLinecap="round" />
                  <circle cx={c} cy={c} r="2" fill="#e2e8f0" />
                </svg>
                <div className="font-mono text-[11px] text-slate-300 truncate" title={`Wavelength: ${wavelength.toFixed(1)} tokens`}>
                  λ={wavelength >= 1000 ? `${(wavelength / 1000).toFixed(0)}k` : wavelength.toFixed(0)}t
                </div>
              </button>
            );
          })}
        </div>

        <div className="rounded-lg border border-slate-800/90 bg-slate-900/60 p-2.5 text-[11px] leading-relaxed text-slate-400">
          <span className="font-semibold text-slate-200">Base θ = {baseTheta.toLocaleString()}: </span>
          Increasing base θ slows down higher pairs, expanding their wavelength λ (tokens per full
          360° turn). Modern long-context LLMs often raise base θ from 10,000 to 500,000 or
          1,000,000—combined with continued long-context training or scaling (e.g., YaRN).
        </div>
      </div>
    </div>
  );
}
