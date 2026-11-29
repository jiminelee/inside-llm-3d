/**
 * 2D visual flow for Section 3 (The Innovation):
 * Draft Model proposes γ tokens -> Target Model verifies all γ in 1 parallel pass
 * -> Accept valid prefix, discard after first reject, emit 1 guaranteed Target token.
 */
export function SpeculativePipelineDiagram() {
  return (
    <div className="rounded-2xl border border-slate-800 bg-slate-950/85 p-4 sm:p-5 overflow-x-auto">
      <svg
        viewBox="0 0 820 215"
        className="w-full min-w-[620px] h-auto select-none"
        role="img"
        aria-label="Speculative decoding 3-step pipeline diagram"
      >
        <defs>
          <marker id="sp-arr-sky" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="#38bdf8" />
          </marker>
          <marker id="sp-arr-vio" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="#a78bfa" />
          </marker>
          <marker id="sp-arr-em" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="#34d399" />
          </marker>
        </defs>

        {/* Step 1: Draft Model */}
        <rect x="12" y="34" width="160" height="148" rx="12" fill="#0c2436" stroke="#38bdf8" strokeWidth="1.6" />
        <text x="92" y="58" textAnchor="middle" fill="#7dd3fc" fontSize="10" fontFamily="monospace" fontWeight="bold">
          1. FAST DRAFT MODEL
        </text>
        <text x="92" y="76" textAnchor="middle" fill="#e2e8f0" fontSize="11" fontWeight="bold">
          Guess γ = 4 tokens
        </text>
        {['d₁: quick', 'd₂: brown', 'd₃: cat', 'd₄: ran'].map((lbl, idx) => (
          <g key={lbl}>
            <rect x="30" y={88 + idx * 21} width="124" height="17" rx="4" fill="#0f172a" stroke="#38bdf8" strokeOpacity="0.45" />
            <text x="92" y={100 + idx * 21} textAnchor="middle" fill="#bae6fd" fontSize="9.5" fontFamily="monospace">
              {lbl}
            </text>
          </g>
        ))}

        <line x1="172" y1="108" x2="216" y2="108" stroke="#38bdf8" strokeWidth="2" markerEnd="url(#sp-arr-sky)" />

        {/* Step 2: Target Model Parallel Verification */}
        <rect x="220" y="24" width="232" height="168" rx="12" fill="#1e1538" stroke="#a78bfa" strokeWidth="1.8" />
        <text x="336" y="48" textAnchor="middle" fill="#c4b5fd" fontSize="10" fontFamily="monospace" fontWeight="bold">
          2. LARGE TARGET MODEL (1 PASS)
        </text>
        <text x="336" y="66" textAnchor="middle" fill="#ffffff" fontSize="11.5" fontWeight="bold">
          Verify all 4 tokens in parallel
        </text>

        <rect x="240" y="80" width="192" height="22" rx="5" fill="#06281e" stroke="#34d399" />
        <text x="336" y="95" textAnchor="middle" fill="#6ee7b7" fontSize="10" fontFamily="monospace" fontWeight="bold">
          ✓ d₁: quick → Accepted
        </text>

        <rect x="240" y="106" width="192" height="22" rx="5" fill="#06281e" stroke="#34d399" />
        <text x="336" y="121" textAnchor="middle" fill="#6ee7b7" fontSize="10" fontFamily="monospace" fontWeight="bold">
          ✓ d₂: brown → Accepted
        </text>

        <rect x="240" y="132" width="192" height="22" rx="5" fill="#2d1019" stroke="#fb7185" />
        <text x="336" y="147" textAnchor="middle" fill="#fda4af" fontSize="10" fontFamily="monospace" fontWeight="bold">
          ✕ d₃: cat → Reject (Target: fox)
        </text>

        <rect x="240" y="158" width="192" height="22" rx="5" fill="#0f172a" stroke="#334155" strokeDasharray="3 3" />
        <text x="336" y="173" textAnchor="middle" fill="#64748b" fontSize="10" fontFamily="monospace">
          ⊘ d₄: ran → Discarded
        </text>

        <line x1="452" y1="108" x2="496" y2="108" stroke="#34d399" strokeWidth="2" markerEnd="url(#sp-arr-em)" />

        {/* Step 3: Final Emitted Tokens */}
        <rect x="500" y="34" width="308" height="148" rx="12" fill="#06281e" stroke="#34d399" strokeWidth="1.6" />
        <text x="654" y="58" textAnchor="middle" fill="#6ee7b7" fontSize="10" fontFamily="monospace" fontWeight="bold">
          3. EMITTED IN 1 TARGET PASS
        </text>
        <text x="654" y="78" textAnchor="middle" fill="#ffffff" fontSize="11.5" fontWeight="bold">
          3 Tokens Output (2 Accepted + 1 Target)
        </text>

        <g transform="translate(522, 98)">
          <rect x="0" y="0" width="80" height="32" rx="7" fill="#059669" />
          <text x="40" y="20" textAnchor="middle" fill="#ffffff" fontSize="11" fontFamily="monospace" fontWeight="bold">quick</text>

          <rect x="92" y="0" width="80" height="32" rx="7" fill="#059669" />
          <text x="132" y="20" textAnchor="middle" fill="#ffffff" fontSize="11" fontFamily="monospace" fontWeight="bold">brown</text>

          <rect x="184" y="0" width="80" height="32" rx="7" fill="#d97706" />
          <text x="224" y="20" textAnchor="middle" fill="#ffffff" fontSize="11" fontFamily="monospace" fontWeight="bold">★ fox</text>
        </g>

        <text x="654" y="158" textAnchor="middle" fill="#a7f3d0" fontSize="9.8" fontFamily="monospace">
          Exact same distribution as Target Model alone!
        </text>
      </svg>
    </div>
  );
}
