import { CONCEPT_COLORS } from '../viz3d/colorTokens';

interface RopePipelineDiagramProps {
  activeStep: number; // 0: Input, 1: QKV Proj, 2: RoPE on Q/K (V bypass), 3: Relative Q·K & Output
  onSelectStep: (step: number) => void;
}

/**
 * Visual architecture flow diagram illustrating WHERE RoPE is applied:
 * Not at the input embedding, but inside Self-Attention right after Q and K projections,
 * while V bypasses rotation completely.
 */
export function RopePipelineDiagram({ activeStep, onSelectStep }: RopePipelineDiagramProps) {
  const isStep = (s: number) => activeStep === s;
  const passed = (s: number) => activeStep >= s;

  return (
    <div className="rounded-2xl border border-slate-800 bg-slate-950/85 p-4 sm:p-5 space-y-4">
      {/* Top Contrast Strip: GPT-2 vs RoPE placement */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800/80 pb-3 text-[11px] font-mono">
        <div className="flex items-center gap-2">
          <span className="rounded bg-slate-800 px-2 py-0.5 text-slate-400">GPT-2</span>
          <span className="text-slate-400">
            E_tok <span className="text-amber-400">+ E_pos</span> → Layer 0 → Q, K, V
          </span>
        </div>
        <div className="flex items-center gap-2">
          <span className="rounded bg-emerald-500/20 border border-emerald-400/40 px-2 py-0.5 text-emerald-300 font-bold">
            RoPE
          </span>
          <span className="text-slate-200">
            E_tok (pure) → Q, K, V → <span className="text-amber-300 font-bold">Rotate Q &amp; K</span> → Attention
          </span>
        </div>
      </div>

      {/* Interactive SVG Pipeline Diagram */}
      <div className="w-full overflow-x-auto">
        <svg
          viewBox="0 0 860 300"
          className="w-full min-w-[660px] h-auto select-none"
          role="img"
          aria-label="RoPE attention pipeline diagram showing rotation applied after Q and K projection while V bypasses rotation"
        >
          <defs>
            <marker
              id="arrow-muted"
              viewBox="0 0 10 10"
              refX="8"
              refY="5"
              markerWidth="6"
              markerHeight="6"
              orient="auto-start-reverse"
            >
              <path d="M 0 1 L 10 5 L 0 9 z" fill="#475569" />
            </marker>
            <marker
              id="arrow-active"
              viewBox="0 0 10 10"
              refX="8"
              refY="5"
              markerWidth="6"
              markerHeight="6"
              orient="auto-start-reverse"
            >
              <path d="M 0 1 L 10 5 L 0 9 z" fill="#38bdf8" />
            </marker>
            <marker
              id="arrow-amber"
              viewBox="0 0 10 10"
              refX="8"
              refY="5"
              markerWidth="6"
              markerHeight="6"
              orient="auto-start-reverse"
            >
              <path d="M 0 1 L 10 5 L 0 9 z" fill="#fbbf24" />
            </marker>
            <marker
              id="arrow-emerald"
              viewBox="0 0 10 10"
              refX="8"
              refY="5"
              markerWidth="6"
              markerHeight="6"
              orient="auto-start-reverse"
            >
              <path d="M 0 1 L 10 5 L 0 9 z" fill="#34d399" />
            </marker>
          </defs>

          {/* Self-Attention Container Frame */}
          <rect
            x="175"
            y="14"
            width="670"
            height="272"
            rx="16"
            fill="#0b1120"
            stroke={passed(1) ? '#334155' : '#1e293b'}
            strokeWidth="1.5"
            strokeDasharray="6 4"
          />
          <text
            x="194"
            y="35"
            fill="#64748b"
            fontSize="10.5"
            fontFamily="monospace"
            fontWeight="bold"
          >
            INSIDE SELF-ATTENTION LAYER (EACH BLOCK)
          </text>

          {/* ===== STEP 0: Pure Token Embedding ===== */}
          <g onClick={() => onSelectStep(0)} className="cursor-pointer">
            <rect
              x="16"
              y="108"
              width="126"
              height="84"
              rx="12"
              fill={isStep(0) ? '#0f2938' : '#0f172a'}
              stroke={isStep(0) ? CONCEPT_COLORS.token : '#334155'}
              strokeWidth={isStep(0) ? 2.5 : 1.5}
            />
            <text x="79" y="132" textAnchor="middle" fill="#38bdf8" fontSize="10" fontFamily="monospace" fontWeight="bold">
              STEP 1 · INPUT
            </text>
            <text x="79" y="153" textAnchor="middle" fill="#f8fafc" fontSize="12.5" fontWeight="bold">
              Token Emb
            </text>
            <text x="79" y="171" textAnchor="middle" fill="#94a3b8" fontSize="10" fontFamily="monospace">
              h = E_tok(x)
            </text>
            {/* No E_pos pill */}
            <rect x="26" y="202" width="106" height="22" rx="11" fill="#1e1b2e" stroke="#fb7185" strokeOpacity="0.45" />
            <text x="79" y="217" textAnchor="middle" fill="#fda4af" fontSize="9.5" fontFamily="monospace">
              ✕ No E_pos here
            </text>
          </g>

          {/* Fan-out Arrows: Input -> Q, K, V */}
          <path
            d="M 142 150 C 175 150, 178 76, 212 76"
            fill="none"
            stroke={passed(1) ? CONCEPT_COLORS.query : '#475569'}
            strokeWidth={isStep(1) ? 2.5 : 1.8}
            markerEnd={passed(1) ? 'url(#arrow-active)' : 'url(#arrow-muted)'}
          />
          <path
            d="M 142 150 L 212 150"
            fill="none"
            stroke={passed(1) ? CONCEPT_COLORS.key : '#475569'}
            strokeWidth={isStep(1) ? 2.5 : 1.8}
            markerEnd={passed(1) ? 'url(#arrow-active)' : 'url(#arrow-muted)'}
          />
          <path
            d="M 142 150 C 175 150, 178 232, 212 232"
            fill="none"
            stroke={passed(1) ? CONCEPT_COLORS.value : '#475569'}
            strokeWidth={isStep(1) ? 2.5 : 1.8}
            markerEnd={passed(1) ? 'url(#arrow-emerald)' : 'url(#arrow-muted)'}
          />

          {/* ===== STEP 1: Linear Projections (Q, K, V) ===== */}
          <g onClick={() => onSelectStep(1)} className="cursor-pointer">
            {/* Q Projection */}
            <rect
              x="216"
              y="50"
              width="126"
              height="52"
              rx="10"
              fill={isStep(1) ? '#1f1638' : '#0f172a'}
              stroke={isStep(1) ? CONCEPT_COLORS.query : '#4c1d95'}
              strokeWidth={isStep(1) ? 2.5 : 1.5}
            />
            <text x="279" y="72" textAnchor="middle" fill={CONCEPT_COLORS.query} fontSize="11.5" fontWeight="bold">
              Q Projection
            </text>
            <text x="279" y="90" textAnchor="middle" fill="#cbd5e1" fontSize="10" fontFamily="monospace">
              q = W_Q · h
            </text>

            {/* K Projection */}
            <rect
              x="216"
              y="124"
              width="126"
              height="52"
              rx="10"
              fill={isStep(1) ? '#0c2734' : '#0f172a'}
              stroke={isStep(1) ? CONCEPT_COLORS.key : '#155e75'}
              strokeWidth={isStep(1) ? 2.5 : 1.5}
            />
            <text x="279" y="146" textAnchor="middle" fill={CONCEPT_COLORS.key} fontSize="11.5" fontWeight="bold">
              K Projection
            </text>
            <text x="279" y="164" textAnchor="middle" fill="#cbd5e1" fontSize="10" fontFamily="monospace">
              k = W_K · h
            </text>

            {/* V Projection */}
            <rect
              x="216"
              y="206"
              width="126"
              height="52"
              rx="10"
              fill={isStep(1) ? '#0a2922' : '#0f172a'}
              stroke={isStep(1) ? CONCEPT_COLORS.value : '#065f46'}
              strokeWidth={isStep(1) ? 2.5 : 1.5}
            />
            <text x="279" y="228" textAnchor="middle" fill={CONCEPT_COLORS.value} fontSize="11.5" fontWeight="bold">
              V Projection
            </text>
            <text x="279" y="246" textAnchor="middle" fill="#cbd5e1" fontSize="10" fontFamily="monospace">
              v = W_V · h
            </text>
          </g>

          {/* Arrows: Q -> RoPE(m), K -> RoPE(n) */}
          <line
            x1="342"
            y1="76"
            x2="394"
            y2="76"
            stroke={passed(2) ? CONCEPT_COLORS.positional : '#475569'}
            strokeWidth={isStep(2) ? 2.6 : 1.8}
            markerEnd={passed(2) ? 'url(#arrow-amber)' : 'url(#arrow-muted)'}
          />
          <line
            x1="342"
            y1="150"
            x2="394"
            y2="150"
            stroke={passed(2) ? CONCEPT_COLORS.positional : '#475569'}
            strokeWidth={isStep(2) ? 2.6 : 1.8}
            markerEnd={passed(2) ? 'url(#arrow-amber)' : 'url(#arrow-muted)'}
          />

          {/* ===== STEP 2: RoPE Applied ONLY to Q and K (V Bypasses!) ===== */}
          <g onClick={() => onSelectStep(2)} className="cursor-pointer">
            {/* Highlight Box around RoPE Zone */}
            <rect
              x="388"
              y="42"
              width="168"
              height="144"
              rx="14"
              fill={isStep(2) ? 'rgba(251, 191, 36, 0.12)' : 'rgba(251, 191, 36, 0.04)'}
              stroke={CONCEPT_COLORS.positional}
              strokeOpacity={isStep(2) ? 0.95 : 0.45}
              strokeWidth={isStep(2) ? 2.2 : 1.2}
            />

            {/* RoPE(m) on Q */}
            <rect
              x="398"
              y="52"
              width="148"
              height="48"
              rx="10"
              fill="#1c1917"
              stroke={CONCEPT_COLORS.positional}
              strokeWidth={isStep(2) ? 2 : 1.2}
            />
            <text x="472" y="72" textAnchor="middle" fill="#fde68a" fontSize="11.5" fontWeight="bold">
              ↻ Rotate Q by m·θ
            </text>
            <text x="472" y="89" textAnchor="middle" fill="#fbbf24" fontSize="9.8" fontFamily="monospace">
              q̃_m = R(m) · q
            </text>

            {/* RoPE(n) on K */}
            <rect
              x="398"
              y="126"
              width="148"
              height="48"
              rx="10"
              fill="#1c1917"
              stroke={CONCEPT_COLORS.positional}
              strokeWidth={isStep(2) ? 2 : 1.2}
            />
            <text x="472" y="146" textAnchor="middle" fill="#fde68a" fontSize="11.5" fontWeight="bold">
              ↻ Rotate K by n·θ
            </text>
            <text x="472" y="163" textAnchor="middle" fill="#fbbf24" fontSize="9.8" fontFamily="monospace">
              k̃_n = R(n) · k
            </text>

            {/* V Bypass Track (straight through, NO RoPE!) */}
            <line
              x1="342"
              y1="232"
              x2="704"
              y2="232"
              stroke={CONCEPT_COLORS.value}
              strokeWidth={isStep(2) ? 2.5 : 1.8}
              strokeDasharray="6 4"
              markerEnd="url(#arrow-emerald)"
            />
            <rect
              x="408"
              y="218"
              width="136"
              height="26"
              rx="13"
              fill="#052e22"
              stroke={CONCEPT_COLORS.value}
              strokeWidth={isStep(2) ? 1.8 : 1.2}
            />
            <text x="476" y="235" textAnchor="middle" fill="#6ee7b7" fontSize="10" fontFamily="monospace" fontWeight="bold">
              V Bypass (No RoPE)
            </text>
          </g>

          {/* Arrows: Rotated Q & K -> Dot Product */}
          <path
            d="M 546 76 C 574 76, 574 102, 598 102"
            fill="none"
            stroke={passed(3) ? CONCEPT_COLORS.query : '#475569'}
            strokeWidth={isStep(3) ? 2.5 : 1.8}
            markerEnd={passed(3) ? 'url(#arrow-active)' : 'url(#arrow-muted)'}
          />
          <path
            d="M 546 150 C 574 150, 574 126, 598 126"
            fill="none"
            stroke={passed(3) ? CONCEPT_COLORS.key : '#475569'}
            strokeWidth={isStep(3) ? 2.5 : 1.8}
            markerEnd={passed(3) ? 'url(#arrow-active)' : 'url(#arrow-muted)'}
          />

          {/* ===== STEP 3: Relative Dot Product & Attention Output ===== */}
          <g onClick={() => onSelectStep(3)} className="cursor-pointer">
            <rect
              x="602"
              y="70"
              width="148"
              height="86"
              rx="12"
              fill={isStep(3) ? '#1e1b4b' : '#0f172a'}
              stroke={isStep(3) ? '#818cf8' : '#334155'}
              strokeWidth={isStep(3) ? 2.5 : 1.5}
            />
            <text x="676" y="92" textAnchor="middle" fill="#a5b4fc" fontSize="10" fontFamily="monospace" fontWeight="bold">
              STEP 4 · SCORE
            </text>
            <text x="676" y="113" textAnchor="middle" fill="#ffffff" fontSize="12" fontWeight="bold">
              Softmax(q̃ · k̃ / √d)
            </text>
            <rect x="616" y="124" width="120" height="22" rx="6" fill="#0f172a" stroke="#fbbf24" strokeOpacity="0.45" />
            <text x="676" y="139" textAnchor="middle" fill="#fde68a" fontSize="9.8" fontFamily="monospace">
              Depends on (m − n)
            </text>

            {/* Weighted Sum with V -> Output */}
            <path
              d="M 750 113 C 772 113, 772 192, 772 204"
              fill="none"
              stroke={passed(3) ? '#818cf8' : '#475569'}
              strokeWidth={isStep(3) ? 2.4 : 1.6}
              markerEnd={passed(3) ? 'url(#arrow-active)' : 'url(#arrow-muted)'}
            />

            <rect
              x="710"
              y="208"
              width="124"
              height="48"
              rx="10"
              fill={isStep(3) ? '#052e22' : '#0f172a'}
              stroke={isStep(3) ? CONCEPT_COLORS.residual : '#334155'}
              strokeWidth={isStep(3) ? 2.2 : 1.5}
            />
            <text x="772" y="229" textAnchor="middle" fill="#86efac" fontSize="11" fontWeight="bold">
              Attention Out
            </text>
            <text x="772" y="245" textAnchor="middle" fill="#94a3b8" fontSize="9.5" fontFamily="monospace">
              Weights × V
            </text>
          </g>
        </svg>
      </div>
    </div>
  );
}
