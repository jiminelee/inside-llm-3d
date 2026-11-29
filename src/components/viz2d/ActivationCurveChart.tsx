import { gelu, relu, silu, swigluChannel } from '../../engine/ffn';

interface ActivationCurveChartProps {
  probeX: number;
  probeUp: number;
  onChangeX: (x: number) => void;
  onChangeUp: (up: number) => void;
}

function MeterBar({
  label,
  value,
  maxAbs = 6,
  color,
}: {
  label: string;
  value: number;
  maxAbs?: number;
  color: string;
}) {
  const clamped = Math.max(-maxAbs, Math.min(maxAbs, value));
  const pct = (Math.abs(clamped) / maxAbs) * 50;
  const isPos = clamped >= 0;

  return (
    <div className="space-y-1 font-mono text-[11px]">
      <div className="flex justify-between">
        <span className="text-slate-300">{label}</span>
        <span className="font-bold" style={{ color }}>
          {value >= 0 ? `+${value.toFixed(2)}` : value.toFixed(2)}
        </span>
      </div>
      <div className="relative h-2.5 w-full overflow-hidden rounded-full bg-slate-900 border border-slate-800">
        {/* Center zero line */}
        <div className="absolute top-0 bottom-0 left-1/2 w-px bg-slate-600" />
        <div
          className="absolute top-0 bottom-0 rounded-full transition-all duration-100"
          style={{
            left: isPos ? '50%' : `${50 - pct}%`,
            width: `${Math.max(1.5, pct)}%`,
            backgroundColor: color,
          }}
        />
      </div>
    </div>
  );
}

/**
 * Interactive GELU vs. SiLU activation curve + live SwiGLU multiplicative gating curve.
 * Dragging either Gate (x) or Up Projection Value immediately reshapes the amber SwiGLU curve & bars.
 */
export function ActivationCurveChart({
  probeX,
  probeUp,
  onChangeX,
  onChangeUp,
}: ActivationCurveChartProps) {
  const width = 520;
  const height = 225;
  const padL = 42;
  const padR = 16;
  const padT = 16;
  const padB = 28;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const xMin = -4;
  const xMax = 4;
  const yMin = -4.2;
  const yMax = 5.2;

  const sx = (x: number) => padL + ((x - xMin) / (xMax - xMin)) * plotW;
  const sy = (y: number) => padT + ((yMax - y) / (yMax - yMin)) * plotH;

  const buildPath = (fn: (v: number) => number) => {
    const steps = 80;
    let d = '';
    for (let i = 0; i <= steps; i++) {
      const x = xMin + (i / steps) * (xMax - xMin);
      const y = Math.max(yMin, Math.min(yMax, fn(x)));
      d += `${i === 0 ? 'M' : 'L'} ${sx(x).toFixed(1)} ${sy(y).toFixed(1)} `;
    }
    return d;
  };

  const geluVal = gelu(probeX);
  const siluVal = silu(probeX);
  const gatedVal = swigluChannel(probeX, probeUp);
  const clampedGatedY = Math.max(yMin, Math.min(yMax, gatedVal));

  return (
    <div className="rounded-xl border border-slate-800 bg-slate-950/80 p-4 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <div className="text-xs font-bold text-white">
            GELU vs. SiLU Activation &amp; Live SwiGLU Curve
          </div>
          <div className="text-[11px] text-slate-400">
            Drag the <code className="font-mono text-orange-300">Gate (x)</code> switch or{' '}
            <code className="font-mono text-pink-300">Up Value</code> signal to see how the amber{' '}
            <code className="font-mono text-amber-300">SiLU(x) × Up</code> curve adapts in real time.
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-3 font-mono text-[10.5px]">
          <span className="inline-flex items-center gap-1 text-amber-300 font-bold">
            <span className="h-2.5 w-2.5 rounded-full bg-amber-400" /> SwiGLU (SiLU×Up)
          </span>
          <span className="inline-flex items-center gap-1 text-pink-300">
            <span className="h-2 w-2 rounded-full bg-pink-400" /> GELU
          </span>
          <span className="inline-flex items-center gap-1 text-orange-300">
            <span className="h-2 w-2 rounded-full bg-orange-400" /> SiLU
          </span>
          <span className="inline-flex items-center gap-1 text-slate-400">
            <span className="h-2 w-2 rounded-full bg-slate-500" /> ReLU
          </span>
        </div>
      </div>

      <div className="grid gap-4 lg:grid-cols-12 items-center">
        <div className="lg:col-span-7">
          <svg viewBox={`0 0 ${width} ${height}`} className="w-full h-auto">
            {/* Axes */}
            <line x1={padL} y1={sy(0)} x2={width - padR} y2={sy(0)} stroke="#475569" strokeWidth="1.2" />
            <line x1={sx(0)} y1={padT} x2={sx(0)} y2={padT + plotH} stroke="#475569" strokeWidth="1.2" />

            {/* Reference curves */}
            <path d={buildPath(relu)} fill="none" stroke="#64748b" strokeDasharray="4 4" strokeWidth="1.2" />
            <path d={buildPath(gelu)} fill="none" stroke="#f472b6" strokeOpacity="0.75" strokeWidth="2" />
            <path d={buildPath(silu)} fill="none" stroke="#fb923c" strokeOpacity="0.85" strokeWidth="2" />

            {/* Live SwiGLU Gated Curve (responds immediately to Up Value!) */}
            <path
              d={buildPath((x) => swigluChannel(x, probeUp))}
              fill="none"
              stroke="#fbbf24"
              strokeWidth="3"
            />

            {/* Probe vertical line */}
            <line
              x1={sx(probeX)}
              y1={padT}
              x2={sx(probeX)}
              y2={padT + plotH}
              stroke="#fbbf24"
              strokeDasharray="3 3"
              strokeWidth="1.2"
            />
            <circle cx={sx(probeX)} cy={sy(geluVal)} r="4" fill="#f472b6" stroke="#060913" strokeWidth="1.2" />
            <circle cx={sx(probeX)} cy={sy(siluVal)} r="4" fill="#fb923c" stroke="#060913" strokeWidth="1.2" />
            <circle cx={sx(probeX)} cy={sy(clampedGatedY)} r="6" fill="#fbbf24" stroke="#ffffff" strokeWidth="1.8" />

            {/* Ticks */}
            {[-4, -2, 0, 2, 4].map((t) => (
              <text key={t} x={sx(t)} y={height - 8} textAnchor="middle" fill="#94a3b8" fontSize="9.5" fontFamily="monospace">
                {t}
              </text>
            ))}
            {[4, 0, -4].map((yt) => (
              <text key={yt} x={padL - 6} y={sy(yt) + 3} textAnchor="end" fill="#94a3b8" fontSize="9" fontFamily="monospace">
                {yt}
              </text>
            ))}
          </svg>
        </div>

        <div className="lg:col-span-5 space-y-3.5">
          <label className="block space-y-1 text-xs">
            <div className="flex justify-between font-mono">
              <span className="text-orange-300">Gate Input (x)</span>
              <span className="font-bold text-white">{probeX.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min={-4}
              max={4}
              step={0.1}
              value={probeX}
              onChange={(e) => onChangeX(Number(e.target.value))}
              className="w-full accent-orange-400"
            />
          </label>

          <label className="block space-y-1 text-xs">
            <div className="flex justify-between font-mono">
              <span className="text-pink-300">Up Projection Value</span>
              <span className="font-bold text-white">{probeUp.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min={-2}
              max={2}
              step={0.1}
              value={probeUp}
              onChange={(e) => onChangeUp(Number(e.target.value))}
              className="w-full accent-pink-400"
            />
          </label>

          {/* Bidirectional visual meter bars */}
          <div className="space-y-2.5 rounded-xl border border-slate-800 bg-slate-950/90 p-3">
            <MeterBar label="GELU(x)" value={geluVal} maxAbs={5} color="#f472b6" />
            <MeterBar label="SiLU(x)" value={siluVal} maxAbs={5} color="#fb923c" />
            <MeterBar label="SwiGLU = SiLU(x) × Up" value={gatedVal} maxAbs={6} color="#fbbf24" />
          </div>
        </div>
      </div>
    </div>
  );
}
