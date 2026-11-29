/**
 * 2D architecture comparison for Section 3 (The Innovation):
 * Standard 2-matrix GELU FFN vs. 3-matrix Gated SwiGLU FFN.
 */
export function SwiGluPipelineDiagram() {
  return (
    <div className="rounded-2xl border border-slate-800 bg-slate-950/85 p-4 sm:p-5 overflow-x-auto">
      <svg
        viewBox="0 0 820 260"
        className="w-full min-w-[620px] h-auto select-none"
        role="img"
        aria-label="Architecture diagram comparing 2-matrix GELU FFN and 3-matrix SwiGLU FFN"
      >
        <defs>
          <marker id="ffn-arr-pink" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="#f472b6" />
          </marker>
          <marker id="ffn-arr-org" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="#fb923c" />
          </marker>
          <marker id="ffn-arr-em" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="#34d399" />
          </marker>
        </defs>

        {/* ===== TOP: Standard GELU FFN (2 Matrices) ===== */}
        <text x="12" y="22" fill="#f472b6" fontSize="10.5" fontFamily="monospace" fontWeight="bold">
          STANDARD GELU FFN (GPT-2 · 2 Weight Matrices: W_up, W_down)
        </text>

        <rect x="12" y="34" width="84" height="44" rx="9" fill="#0f172a" stroke="#334155" strokeWidth="1.5" />
        <text x="54" y="60" textAnchor="middle" fill="#e2e8f0" fontSize="11" fontFamily="monospace">x (d)</text>

        <line x1="96" y1="56" x2="152" y2="56" stroke="#f472b6" strokeWidth="1.8" markerEnd="url(#ffn-arr-pink)" />

        <rect x="156" y="34" width="150" height="44" rx="9" fill="#2a1226" stroke="#f472b6" strokeWidth="1.5" />
        <text x="231" y="53" textAnchor="middle" fill="#fbcfe8" fontSize="11" fontWeight="bold">Up Projection</text>
        <text x="231" y="69" textAnchor="middle" fill="#f9a8d4" fontSize="9.5" fontFamily="monospace">W_up (d → 4d)</text>

        <line x1="306" y1="56" x2="362" y2="56" stroke="#f472b6" strokeWidth="1.8" markerEnd="url(#ffn-arr-pink)" />

        <rect x="366" y="34" width="110" height="44" rx="9" fill="#1e1b2e" stroke="#f472b6" strokeWidth="1.5" />
        <text x="421" y="60" textAnchor="middle" fill="#f472b6" fontSize="11.5" fontFamily="monospace" fontWeight="bold">GELU(·)</text>

        <line x1="476" y1="56" x2="544" y2="56" stroke="#f472b6" strokeWidth="1.8" markerEnd="url(#ffn-arr-pink)" />

        <rect x="548" y="34" width="150" height="44" rx="9" fill="#2a1226" stroke="#f472b6" strokeWidth="1.5" />
        <text x="623" y="53" textAnchor="middle" fill="#fbcfe8" fontSize="11" fontWeight="bold">Down Projection</text>
        <text x="623" y="69" textAnchor="middle" fill="#f9a8d4" fontSize="9.5" fontFamily="monospace">W_down (4d → d)</text>

        <line x1="698" y1="56" x2="736" y2="56" stroke="#f472b6" strokeWidth="1.8" markerEnd="url(#ffn-arr-pink)" />

        <rect x="740" y="34" width="68" height="44" rx="9" fill="#0f172a" stroke="#475569" strokeWidth="1.5" />
        <text x="774" y="60" textAnchor="middle" fill="#e2e8f0" fontSize="11" fontFamily="monospace">y (d)</text>

        {/* ===== BOTTOM: SwiGLU FFN (3 Matrices + Element-wise Gate) ===== */}
        <text x="12" y="118" fill="#fb923c" fontSize="10.5" fontFamily="monospace" fontWeight="bold">
          SWIGLU FFN (Llama / Qwen / Mistral · 3 Weight Matrices: W_gate, W_up, W_down)
        </text>

        <rect x="12" y="166" width="84" height="44" rx="9" fill="#0f172a" stroke="#fb923c" strokeWidth="1.6" />
        <text x="54" y="192" textAnchor="middle" fill="#e2e8f0" fontSize="11" fontFamily="monospace">x (d)</text>

        {/* Split to Gate (top) and Up (bottom) */}
        <path d="M 96 188 C 124 188, 126 154, 152 154" fill="none" stroke="#fb923c" strokeWidth="1.8" markerEnd="url(#ffn-arr-org)" />
        <path d="M 96 188 C 124 188, 126 222, 152 222" fill="none" stroke="#f472b6" strokeWidth="1.8" markerEnd="url(#ffn-arr-pink)" />

        {/* Gate Branch */}
        <rect x="156" y="132" width="150" height="44" rx="9" fill="#2b170b" stroke="#fb923c" strokeWidth="1.6" />
        <text x="231" y="151" textAnchor="middle" fill="#fed7aa" fontSize="11" fontWeight="bold">Gate Projection</text>
        <text x="231" y="167" textAnchor="middle" fill="#fdba74" fontSize="9.5" fontFamily="monospace">W_gate (d → 8/3 d)</text>

        <line x1="306" y1="154" x2="344" y2="154" stroke="#fb923c" strokeWidth="1.8" markerEnd="url(#ffn-arr-org)" />

        <rect x="348" y="132" width="94" height="44" rx="9" fill="#2b170b" stroke="#fb923c" strokeWidth="1.8" />
        <text x="395" y="158" textAnchor="middle" fill="#fb923c" fontSize="11.5" fontFamily="monospace" fontWeight="bold">SiLU(·)</text>

        {/* Up Branch (no activation!) */}
        <rect x="156" y="200" width="150" height="44" rx="9" fill="#2a1226" stroke="#f472b6" strokeWidth="1.5" />
        <text x="231" y="219" textAnchor="middle" fill="#fbcfe8" fontSize="11" fontWeight="bold">Up Projection</text>
        <text x="231" y="235" textAnchor="middle" fill="#f9a8d4" fontSize="9.5" fontFamily="monospace">W_up (d → 8/3 d)</text>

        {/* Merge at Element-wise Multiply Circle */}
        <path d="M 442 154 C 468 154, 470 176, 484 182" fill="none" stroke="#fb923c" strokeWidth="1.8" />
        <path d="M 306 222 C 420 222, 466 206, 484 196" fill="none" stroke="#f472b6" strokeWidth="1.8" />

        <circle cx="498" cy="188" r="18" fill="#1c1917" stroke="#fbbf24" strokeWidth="2.2" />
        <text x="498" y="194" textAnchor="middle" fill="#fde68a" fontSize="18" fontWeight="bold">⊙</text>
        <text x="498" y="220" textAnchor="middle" fill="#fbbf24" fontSize="9" fontFamily="monospace">Gate × Up</text>

        <line x1="516" y1="188" x2="544" y2="188" stroke="#34d399" strokeWidth="2" markerEnd="url(#ffn-arr-em)" />

        <rect x="548" y="166" width="150" height="44" rx="9" fill="#06281e" stroke="#34d399" strokeWidth="1.6" />
        <text x="623" y="185" textAnchor="middle" fill="#a7f3d0" fontSize="11" fontWeight="bold">Down Projection</text>
        <text x="623" y="201" textAnchor="middle" fill="#6ee7b7" fontSize="9.5" fontFamily="monospace">W_down (8/3 d → d)</text>

        <line x1="698" y1="188" x2="736" y2="188" stroke="#34d399" strokeWidth="2" markerEnd="url(#ffn-arr-em)" />

        <rect x="740" y="166" width="68" height="44" rx="9" fill="#06281e" stroke="#34d399" strokeWidth="1.8" />
        <text x="774" y="192" textAnchor="middle" fill="#6ee7b7" fontSize="11" fontFamily="monospace" fontWeight="bold">y (d)</text>
      </svg>
    </div>
  );
}
