/**
 * 2D architecture diagram for Section 3 (The Innovation):
 * Dense FFN (100% weights active per token) vs. Sparse Mixture of Experts (Top-K routing).
 */
export function MoePipelineDiagram() {
  return (
    <div className="rounded-2xl border border-slate-800 bg-slate-950/85 p-4 sm:p-5 overflow-x-auto">
      <svg
        viewBox="0 0 820 250"
        className="w-full min-w-[620px] h-auto select-none"
        role="img"
        aria-label="Diagram comparing Dense FFN and Mixture of Experts Top-K routing"
      >
        <defs>
          <marker id="moe-arr-slate" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="#64748b" />
          </marker>
          <marker id="moe-arr-org" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="#fb923c" />
          </marker>
          <marker id="moe-arr-em" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="#34d399" />
          </marker>
        </defs>

        {/* ===== TOP: Dense FFN ===== */}
        <text x="12" y="22" fill="#94a3b8" fontSize="10.5" fontFamily="monospace" fontWeight="bold">
          DENSE FFN (Every Token Activates 100% of FFN Parameters)
        </text>
        <rect x="12" y="34" width="96" height="40" rx="8" fill="#0f172a" stroke="#38bdf8" strokeWidth="1.4" />
        <text x="60" y="58" textAnchor="middle" fill="#7dd3fc" fontSize="10.5" fontFamily="monospace">Token x</text>

        <line x1="108" y1="54" x2="180" y2="54" stroke="#64748b" strokeWidth="1.6" markerEnd="url(#moe-arr-slate)" />

        <rect x="184" y="34" width="440" height="40" rx="8" fill="#2a1226" stroke="#f472b6" strokeWidth="1.5" />
        <text x="404" y="58" textAnchor="middle" fill="#fbcfe8" fontSize="11" fontWeight="bold">
          Single Large Dense FFN (All Weights Active for Every Token)
        </text>

        <line x1="624" y1="54" x2="696" y2="54" stroke="#64748b" strokeWidth="1.6" markerEnd="url(#moe-arr-slate)" />

        <rect x="700" y="34" width="104" height="40" rx="8" fill="#0f172a" stroke="#475569" strokeWidth="1.4" />
        <text x="752" y="58" textAnchor="middle" fill="#e2e8f0" fontSize="10.5" fontFamily="monospace">Output y</text>

        {/* ===== BOTTOM: Sparse MoE ===== */}
        <text x="12" y="112" fill="#fb923c" fontSize="10.5" fontFamily="monospace" fontWeight="bold">
          SPARSE MIXTURE OF EXPERTS (Router Picks Top-K Experts per Token)
        </text>

        <rect x="12" y="160" width="96" height="42" rx="8" fill="#0f172a" stroke="#38bdf8" strokeWidth="1.6" />
        <text x="60" y="185" textAnchor="middle" fill="#7dd3fc" fontSize="10.5" fontFamily="monospace">Token x</text>

        <line x1="108" y1="181" x2="152" y2="181" stroke="#fb923c" strokeWidth="1.8" markerEnd="url(#moe-arr-org)" />

        {/* Router */}
        <rect x="156" y="152" width="120" height="58" rx="10" fill="#291d0b" stroke="#fbbf24" strokeWidth="1.8" />
        <text x="216" y="176" textAnchor="middle" fill="#fde68a" fontSize="11" fontWeight="bold">Router Gate</text>
        <text x="216" y="195" textAnchor="middle" fill="#fbbf24" fontSize="9.5" fontFamily="monospace">Top-K Softmax</text>

        {/* Fan out to 4 visual experts (2 active, 2 idle) */}
        <path d="M 276 170 C 310 170, 315 138, 356 138" fill="none" stroke="#fb923c" strokeWidth="2.2" markerEnd="url(#moe-arr-org)" />
        <path d="M 276 178 C 310 178, 315 172, 356 172" fill="none" stroke="#334155" strokeWidth="1.2" strokeDasharray="4 4" />
        <path d="M 276 186 C 310 186, 315 204, 356 204" fill="none" stroke="#fb923c" strokeWidth="2.2" markerEnd="url(#moe-arr-org)" />
        <path d="M 276 194 C 310 194, 315 234, 356 234" fill="none" stroke="#334155" strokeWidth="1.2" strokeDasharray="4 4" />

        {/* Expert Boxes */}
        <rect x="360" y="124" width="144" height="26" rx="6" fill="#2b170b" stroke="#fb923c" strokeWidth="1.8" />
        <text x="432" y="141" textAnchor="middle" fill="#fed7aa" fontSize="10" fontFamily="monospace" fontWeight="bold">Expert 1 · ACTIVE</text>

        <rect x="360" y="158" width="144" height="24" rx="6" fill="#0f172a" stroke="#1e293b" strokeWidth="1.2" />
        <text x="432" y="174" textAnchor="middle" fill="#475569" fontSize="9.5" fontFamily="monospace">Expert 2 · idle</text>

        <rect x="360" y="190" width="144" height="26" rx="6" fill="#2b170b" stroke="#fb923c" strokeWidth="1.8" />
        <text x="432" y="207" textAnchor="middle" fill="#fed7aa" fontSize="10" fontFamily="monospace" fontWeight="bold">Expert 3 · ACTIVE</text>

        <rect x="360" y="222" width="144" height="24" rx="6" fill="#0f172a" stroke="#1e293b" strokeWidth="1.2" />
        <text x="432" y="238" textAnchor="middle" fill="#475569" fontSize="9.5" fontFamily="monospace">Expert 4..E · idle</text>

        {/* Merge active experts into Weighted Sum */}
        <path d="M 504 138 C 542 138, 545 174, 574 178" fill="none" stroke="#34d399" strokeWidth="2" />
        <path d="M 504 204 C 542 204, 545 188, 574 185" fill="none" stroke="#34d399" strokeWidth="2" />

        <rect x="578" y="156" width="96" height="50" rx="10" fill="#06281e" stroke="#34d399" strokeWidth="1.6" />
        <text x="626" y="177" textAnchor="middle" fill="#a7f3d0" fontSize="10.5" fontWeight="bold">Weighted Sum</text>
        <text x="626" y="195" textAnchor="middle" fill="#6ee7b7" fontSize="9.5" fontFamily="monospace">Σ w_i E_i(x)</text>

        <line x1="674" y1="181" x2="696" y2="181" stroke="#34d399" strokeWidth="2" markerEnd="url(#moe-arr-em)" />

        <rect x="700" y="160" width="104" height="42" rx="8" fill="#06281e" stroke="#34d399" strokeWidth="1.8" />
        <text x="752" y="185" textAnchor="middle" fill="#6ee7b7" fontSize="10.5" fontFamily="monospace" fontWeight="bold">Output y</text>
      </svg>
    </div>
  );
}
