import { buildHeadMapping } from '../../engine/gqa';
import { CONCEPT_COLORS } from '../viz3d/colorTokens';

interface GqaHeadMappingDiagramProps {
  activeKvHeads: number;
  onSelectKvHeads: (kvHeads: number) => void;
}

const MODES = [
  { label: 'MHA', kvHeads: 12, sub: '12 Q · 12 KV (1:1)', badge: 'Baseline (GPT-2)' },
  { label: 'GQA', kvHeads: 4, sub: '12 Q · 4 KV (3:1)', badge: 'Sweet Spot (Llama 3)' },
  { label: 'MQA', kvHeads: 1, sub: '12 Q · 1 KV (12:1)', badge: 'Max Memory Savings' },
];

function MiniHeadGraph({ nQ, nKv, highlight }: { nQ: number; nKv: number; highlight: boolean }) {
  const mapping = buildHeadMapping(nQ, nKv);
  const w = 240;
  const h = 112;
  const qX = (i: number) => 16 + (i / (nQ - 1)) * (w - 32);
  const kvX = (g: number) =>
    nKv === 1 ? w / 2 : 24 + (g / (nKv - 1)) * (w - 48);

  return (
    <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-auto select-none">
      {/* Connections Q -> K */}
      {mapping.map((m) => (
        <line
          key={`l-${m.qHead}`}
          x1={qX(m.qHead)}
          y1={26}
          x2={kvX(m.kvHead)}
          y2={68}
          stroke={highlight ? CONCEPT_COLORS.query : '#475569'}
          strokeOpacity={highlight ? 0.65 : 0.4}
          strokeWidth={highlight ? 1.5 : 1.1}
        />
      ))}

      {/* Query Heads (always 12) */}
      {Array.from({ length: nQ }).map((_, i) => (
        <rect
          key={`q-${i}`}
          x={qX(i) - 5}
          y={14}
          width={10}
          height={14}
          rx={2.5}
          fill={CONCEPT_COLORS.query}
        />
      ))}

      {/* Key & Value Heads (nKv pairs) */}
      {Array.from({ length: nKv }).map((_, g) => {
        const x = kvX(g);
        const boxW = nKv === 1 ? 36 : nKv <= 4 ? 22 : 10;
        return (
          <g key={`kv-${g}`}>
            <rect
              x={x - boxW / 2}
              y={66}
              width={boxW}
              height={14}
              rx={3}
              fill={CONCEPT_COLORS.key}
            />
            <rect
              x={x - boxW / 2}
              y={84}
              width={boxW}
              height={14}
              rx={3}
              fill={CONCEPT_COLORS.value}
            />
          </g>
        );
      })}

      {/* Row labels */}
      <text x="4" y="10" fill="#a78bfa" fontSize="8.5" fontFamily="monospace">
        Q (12)
      </text>
      <text x="4" y="108" fill="#22d3ee" fontSize="8.5" fontFamily="monospace">
        K &amp; V ({nKv})
      </text>
    </svg>
  );
}

/**
 * Clean 3-panel visual comparison of MHA vs. GQA vs. MQA for Section 3 (The Innovation).
 */
export function GqaHeadMappingDiagram({
  activeKvHeads,
  onSelectKvHeads,
}: GqaHeadMappingDiagramProps) {
  return (
    <div className="grid gap-3 md:grid-cols-3">
      {MODES.map((m) => {
        const isActive =
          (m.kvHeads === 12 && activeKvHeads === 12) ||
          (m.kvHeads === 1 && activeKvHeads === 1) ||
          (m.kvHeads === 4 && activeKvHeads > 1 && activeKvHeads < 12);

        return (
          <button
            key={m.label}
            type="button"
            onClick={() => onSelectKvHeads(m.kvHeads)}
            className={`rounded-2xl border p-4 text-left transition-all ${
              isActive
                ? 'border-indigo-400 bg-indigo-950/35 shadow-lg shadow-indigo-950/50'
                : 'border-slate-800 bg-slate-950/75 hover:border-slate-700'
            }`}
          >
            <div className="flex items-center justify-between gap-2">
              <span className="text-sm font-extrabold text-white">{m.label}</span>
              <span className="rounded-full border border-slate-700 bg-slate-900 px-2 py-0.5 font-mono text-[10px] text-slate-300">
                {m.badge}
              </span>
            </div>
            <div className="mt-0.5 font-mono text-[11px] text-slate-400">{m.sub}</div>

            <div className="mt-3">
              <MiniHeadGraph nQ={12} nKv={m.kvHeads} highlight={isActive} />
            </div>
          </button>
        );
      })}
    </div>
  );
}
