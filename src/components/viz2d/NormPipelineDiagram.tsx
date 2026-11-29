/**
 * Clean 2D pipeline comparison for Section 3 (The Innovation):
 * LayerNorm (2 reductions: mean centering + variance scaling)
 * vs. RMSNorm (1 reduction: pure RMS scaling, skipping mean subtraction & bias beta).
 */
export function NormPipelineDiagram() {
  return (
    <div className="rounded-2xl border border-slate-800 bg-slate-950/85 p-4 sm:p-5 overflow-x-auto">
      <svg
        viewBox="0 0 820 210"
        className="w-full min-w-[620px] h-auto select-none"
        role="img"
        aria-label="Pipeline diagram comparing LayerNorm and RMSNorm steps"
      >
        <defs>
          <marker id="n-arr-slate" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="#64748b" />
          </marker>
          <marker id="n-arr-em" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="#34d399" />
          </marker>
        </defs>

        {/* ===== TOP ROW: LayerNorm ===== */}
        <text x="12" y="24" fill="#94a3b8" fontSize="10.5" fontFamily="monospace" fontWeight="bold">
          LAYERNORM (GPT-2 · 2 Scans: Subtract Mean + Scale by Spread)
        </text>

        <rect x="12" y="36" width="84" height="46" rx="9" fill="#0f172a" stroke="#334155" strokeWidth="1.5" />
        <text x="54" y="63" textAnchor="middle" fill="#e2e8f0" fontSize="11" fontFamily="monospace">Input x</text>

        <line x1="96" y1="59" x2="128" y2="59" stroke="#64748b" strokeWidth="1.6" markerEnd="url(#n-arr-slate)" />

        {/* Mean Centering Box (highlighted in rose as what RMSNorm removes) */}
        <rect x="132" y="36" width="154" height="46" rx="9" fill="#29121a" stroke="#fb7185" strokeOpacity="0.6" strokeWidth="1.5" />
        <text x="209" y="55" textAnchor="middle" fill="#fda4af" fontSize="10.5" fontWeight="bold">1. Mean Centering</text>
        <text x="209" y="72" textAnchor="middle" fill="#fecdd3" fontSize="9.5" fontFamily="monospace">x̂ = x − μ</text>

        <line x1="286" y1="59" x2="318" y2="59" stroke="#64748b" strokeWidth="1.6" markerEnd="url(#n-arr-slate)" />

        <rect x="322" y="36" width="160" height="46" rx="9" fill="#0f172a" stroke="#475569" strokeWidth="1.5" />
        <text x="402" y="55" textAnchor="middle" fill="#cbd5e1" fontSize="10.5" fontWeight="bold">2. Variance Scale</text>
        <text x="402" y="72" textAnchor="middle" fill="#94a3b8" fontSize="9.5" fontFamily="monospace">x̂ / √(σ² + ε)</text>

        <line x1="482" y1="59" x2="514" y2="59" stroke="#64748b" strokeWidth="1.6" markerEnd="url(#n-arr-slate)" />

        <rect x="518" y="36" width="150" height="46" rx="9" fill="#0f172a" stroke="#475569" strokeWidth="1.5" />
        <text x="593" y="55" textAnchor="middle" fill="#cbd5e1" fontSize="10.5" fontWeight="bold">3. Gain + Bias</text>
        <text x="593" y="72" textAnchor="middle" fill="#94a3b8" fontSize="9.5" fontFamily="monospace">y = γ · norm + β</text>

        <line x1="668" y1="59" x2="700" y2="59" stroke="#64748b" strokeWidth="1.6" markerEnd="url(#n-arr-slate)" />

        <rect x="704" y="36" width="100" height="46" rx="9" fill="#0f172a" stroke="#38bdf8" strokeWidth="1.5" />
        <text x="754" y="63" textAnchor="middle" fill="#7dd3fc" fontSize="11" fontFamily="monospace" fontWeight="bold">LN(x)</text>

        {/* ===== BOTTOM ROW: RMSNorm ===== */}
        <text x="12" y="128" fill="#34d399" fontSize="10.5" fontFamily="monospace" fontWeight="bold">
          RMSNORM (Modern LLMs · 1 Scan: Scale by Magnitude Only)
        </text>

        <rect x="12" y="140" width="84" height="46" rx="9" fill="#0f172a" stroke="#34d399" strokeWidth="1.6" />
        <text x="54" y="167" textAnchor="middle" fill="#e2e8f0" fontSize="11" fontFamily="monospace">Input x</text>

        {/* Bypass directly over skipped Mean Centering */}
        <line x1="96" y1="163" x2="318" y2="163" stroke="#34d399" strokeWidth="2" strokeDasharray="6 4" markerEnd="url(#n-arr-em)" />
        <rect x="140" y="149" width="138" height="28" rx="14" fill="#052e22" stroke="#34d399" strokeOpacity="0.6" />
        <text x="209" y="167" textAnchor="middle" fill="#6ee7b7" fontSize="9.8" fontFamily="monospace" fontWeight="bold">
          ✕ Skip Mean (μ)
        </text>

        <rect x="322" y="140" width="160" height="46" rx="9" fill="#06281e" stroke="#34d399" strokeWidth="2" />
        <text x="402" y="159" textAnchor="middle" fill="#6ee7b7" fontSize="10.5" fontWeight="bold">1. RMS Scale Only</text>
        <text x="402" y="176" textAnchor="middle" fill="#a7f3d0" fontSize="9.5" fontFamily="monospace">x / √(mean(x²) + ε)</text>

        <line x1="482" y1="163" x2="514" y2="163" stroke="#34d399" strokeWidth="2" markerEnd="url(#n-arr-em)" />

        <rect x="518" y="140" width="150" height="46" rx="9" fill="#06281e" stroke="#34d399" strokeWidth="1.6" />
        <text x="593" y="159" textAnchor="middle" fill="#6ee7b7" fontSize="10.5" fontWeight="bold">2. Gain Only (No β)</text>
        <text x="593" y="176" textAnchor="middle" fill="#a7f3d0" fontSize="9.5" fontFamily="monospace">y = γ · norm</text>

        <line x1="668" y1="163" x2="700" y2="163" stroke="#34d399" strokeWidth="2" markerEnd="url(#n-arr-em)" />

        <rect x="704" y="140" width="100" height="46" rx="9" fill="#06281e" stroke="#34d399" strokeWidth="2" />
        <text x="754" y="167" textAnchor="middle" fill="#6ee7b7" fontSize="11" fontFamily="monospace" fontWeight="bold">RMS(x)</text>
      </svg>
    </div>
  );
}
