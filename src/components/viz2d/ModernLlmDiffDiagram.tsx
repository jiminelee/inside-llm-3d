import { ArrowRight } from 'lucide-react';
import { toHashHref } from '../../app/router';

/**
 * Side-by-side architectural blueprint comparing GPT-2 (2019) vs. Modern LLM (2024+)
 * with direct chapter links for every upgraded component.
 */
export function ModernLlmDiffDiagram() {
  const rows = [
    {
      stage: '1. Position Encoding',
      gpt2: 'Learned Absolute Table (+ E_pos at Input)',
      modern: 'RoPE — Rotates Q & K Inside Attention',
      chapterRoute: '/part-2/rope',
      chapterTag: 'Ch 2.1',
      accent: 'amber',
    },
    {
      stage: '2. Normalization',
      gpt2: 'Pre-LayerNorm (Mean μ + Variance σ + Bias β)',
      modern: 'Pre-RMSNorm (RMS Scale Only, No μ/β)',
      chapterRoute: '/part-4/rmsnorm',
      chapterTag: 'Ch 4.1',
      accent: 'sky',
    },
    {
      stage: '3. Attention Heads',
      gpt2: 'Full MHA (1:1:1 Q/K/V Heads, Full Mask)',
      modern: 'GQA Shared KV Heads (+ Optional SWA)',
      chapterRoute: '/part-3/gqa',
      chapterTag: 'Ch 3.1 / 2.2',
      accent: 'violet',
    },
    {
      stage: '4. Feed-Forward (MLP)',
      gpt2: '2-Matrix Dense GELU FFN',
      modern: '3-Matrix Gated SwiGLU (+ Optional Sparse MoE)',
      chapterRoute: '/part-4/swiglu',
      chapterTag: 'Ch 4.2 / 4.3',
      accent: 'pink',
    },
    {
      stage: '5. Inference Engine',
      gpt2: 'Naive 1-Token Autoregressive Decode',
      modern: 'KV Cache + Speculative Parallel Verification',
      chapterRoute: '/part-5/kv-cache',
      chapterTag: 'Ch 5.1 / 5.2',
      accent: 'emerald',
    },
  ] as const;

  return (
    <div className="rounded-2xl border border-slate-800 bg-slate-950/85 p-4 space-y-2.5">
      <div className="grid grid-cols-12 gap-2 px-2 text-[10.5px] font-mono uppercase tracking-wider text-slate-400">
        <div className="col-span-3">Component</div>
        <div className="col-span-4 text-slate-400">GPT-2 Baseline</div>
        <div className="col-span-5 text-emerald-300">Modern LLM Standard</div>
      </div>

      <div className="space-y-2">
        {rows.map((r) => (
          <div
            key={r.stage}
            className="grid grid-cols-1 md:grid-cols-12 gap-2 items-center rounded-xl border border-slate-800/90 bg-slate-900/60 px-3 py-2.5 text-xs"
          >
            <div className="md:col-span-3 font-mono font-bold text-slate-200">{r.stage}</div>

            <div className="md:col-span-4 rounded-lg border border-slate-800 bg-slate-950/80 px-2.5 py-1.5 text-slate-400">
              {r.gpt2}
            </div>

            <div className="md:col-span-5 flex items-center justify-between gap-2 rounded-lg border border-emerald-500/35 bg-emerald-950/20 px-2.5 py-1.5">
              <span className="font-medium text-emerald-200 flex items-center gap-1.5">
                <ArrowRight className="h-3.5 w-3.5 shrink-0 text-emerald-400 hidden md:inline" />
                <span>{r.modern}</span>
              </span>
              <a
                href={toHashHref(r.chapterRoute)}
                className="shrink-0 rounded-md border border-slate-700 bg-slate-900 px-2 py-0.5 font-mono text-[10px] text-slate-300 hover:border-emerald-400/60 hover:text-white transition-colors"
              >
                {r.chapterTag}
              </a>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
