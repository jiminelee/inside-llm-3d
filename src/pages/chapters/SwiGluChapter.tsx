import { useState } from 'react';
import { Info } from 'lucide-react';
import { getChapterByRoute } from '../../app/curriculum';
import { RouteLink } from '../../app/router';
import { ChapterLayout, ChapterReference } from '../../components/chapter/ChapterLayout';
import { ActivationCurveChart } from '../../components/viz2d/ActivationCurveChart';
import { SwiGluPipelineDiagram } from '../../components/viz2d/SwiGluPipelineDiagram';
import { SwiGlu3DCanvas } from '../../components/viz3d/SwiGlu3DCanvas';
import { matchedSwiGluDim } from '../../engine/ffn';

const SWIGLU_REFERENCES: ChapterReference[] = [
  {
    title: 'GLU Variants Improve Transformer',
    authors: 'Noam Shazeer',
    year: '2020',
    url: 'https://arxiv.org/abs/2002.05202',
    note: 'Introduced SwiGLU and demonstrated consistent perplexity gains over GELU/ReLU FFNs at matched parameter budgets.',
  },
  {
    title: 'Gaussian Error Linear Units (GELUs)',
    authors: 'Dan Hendrycks, Kevin Gimpel',
    year: '2016',
    url: 'https://arxiv.org/abs/1606.08415',
    note: 'Baseline smooth nonlinearity adopted by GPT-2 and BERT.',
  },
  {
    title: 'LLaMA: Open and Efficient Foundation Language Models',
    authors: 'Hugo Touvron, Thibaut Lavril, Gautier Izacard, et al.',
    year: '2023',
    url: 'https://arxiv.org/abs/2302.13971',
    note: 'Standardized SwiGLU with ~8/3 d_model intermediate dimension across modern decoder LLMs.',
  },
];

export default function SwiGluChapter() {
  const chapter = getChapterByRoute('/part-4/swiglu')!;

  const [probeX, setProbeX] = useState(1.2);
  const [probeUp, setProbeUp] = useState(1.0);

  const dModel = 768;
  const geluDim = 3072; // 4 * d_model
  const swigluDim = matchedSwiGluDim(dModel, 64); // 2048 (8/3 * d_model, equal param budget)

  return (
    <ChapterLayout
      chapter={chapter}
      dataNote="Activation curves (GELU, SiLU, SwiGLU) and FFN dimensions are exact mathematical models anchored to GPT-2 Small (d_model=768, GELU d_ff=3,072 vs. parameter-matched SwiGLU d_ff=2,048)."
      introNote={
        <div className="rounded-2xl border border-amber-400/35 bg-amber-950/20 px-5 py-4 flex items-start gap-3.5">
          <Info className="h-5 w-5 shrink-0 text-amber-300 mt-0.5" />
          <div className="space-y-1.5 text-sm leading-relaxed text-slate-200">
            <div className="font-mono text-xs font-bold uppercase tracking-wider text-amber-300">
              Note · Optional Math Details
            </div>
            <p>
              Activation functions and matrix math can feel technical. If the details feel heavy,{' '}
              <strong className="text-white">
                don&apos;t worry—feel free to skip ahead to{' '}
                <RouteLink
                  to="/part-4/moe"
                  className="underline decoration-amber-400/70 underline-offset-2 text-amber-200 hover:text-white transition-colors"
                >
                  Chapter 4.3 (Dense FFN vs. Mixture of Experts)
                </RouteLink>
              </strong>
              . You won&apos;t need these formulas to follow the rest of the curriculum.
            </p>
            <p className="text-slate-300">
              All you really need to remember is one core takeaway:{' '}
              <strong className="text-white">
                SwiGLU is a smarter upgrade to GPT-2&apos;s GELU layer—it lets the model better
                filter what matters, giving higher quality at the exact same model size.
              </strong>
            </p>
          </div>
        </div>
      }
      /* ==================== SECTION 1: THE ORIGINAL DESIGN ==================== */
      originalDesign={
        <div className="max-w-3xl space-y-3 text-[15px] leading-7 text-slate-200">
          <p>
            After Self-Attention mixes context across tokens, each token passes independently
            through a <strong className="text-white">Feed-Forward Network (FFN / MLP)</strong>—which
            holds roughly <strong className="text-pink-300">two-thirds of a Transformer&apos;s parameters</strong>.
          </p>
          <p className="max-w-3xl text-[15px] leading-7 text-slate-200">
            In GPT-2 Small, this classic 2-matrix FFN expands each <code className="font-mono">768D</code>{' '}
            vector <strong className="text-slate-200">4×</strong> into a wider{' '}
            <code className="font-mono text-pink-300">3,072D</code> workspace, passes each number
            through <code className="font-mono">GELU</code>, and compresses it back down to{' '}
            <code className="font-mono">768D</code>.
          </p>
        </div>
      }
      /* ==================== SECTION 2: THE PROBLEM ==================== */
      theProblem={
        <div className="rounded-2xl border border-rose-500/30 bg-rose-950/15 p-5 space-y-4">
          <div>
            <div className="text-base font-bold text-white">
              Why a Single Activation Curve Leaves Performance on the Table
            </div>
            <p className="max-w-3xl text-sm leading-relaxed text-slate-300 mt-1.5">
              Most of an LLM&apos;s stored knowledge lives inside these FFN layers, yet the classic
              2-matrix design has clear limits:
            </p>
          </div>

          <div className="grid gap-4 md:grid-cols-3 text-sm">
            <div className="rounded-xl border border-rose-500/30 bg-slate-950/80 p-4 space-y-1.5">
              <div className="font-mono text-xs font-bold uppercase text-rose-300">
                No Learned Valve
              </div>
              <div className="font-bold text-white">One Fixed Curve per Neuron</div>
              <p className="text-slate-300 leading-relaxed">
                Each hidden neuron only passes through a single curve <code className="font-mono">GELU(z)</code>—it
                has no separate &ldquo;dimmer switch&rdquo; to dynamically boost or silence a feature
                based on context.
              </p>
            </div>

            <div className="rounded-xl border border-rose-500/30 bg-slate-950/80 p-4 space-y-1.5">
              <div className="font-mono text-xs font-bold uppercase text-rose-300">
                Less Value per Weight
              </div>
              <div className="font-bold text-white">Trails Gated FFNs at Equal Size</div>
              <p className="text-slate-300 leading-relaxed">
                With the exact same parameter count and compute budget, plain ReLU/GELU FFNs
                consistently score worse on language-modeling accuracy (perplexity) than gated
                designs.
              </p>
            </div>

            <div className="rounded-xl border border-rose-500/30 bg-slate-950/80 p-4 space-y-1.5">
              <div className="font-mono text-xs font-bold uppercase text-rose-300">
                Overloaded Job
              </div>
              <div className="font-bold text-white">One Weight Does Two Jobs</div>
              <p className="text-slate-300 leading-relaxed">
                Without a separate gate branch, a single matrix has to simultaneously decide
                <em> whether</em> a feature should fire and compute <em>how strong</em> its signal
                should be.
              </p>
            </div>
          </div>
        </div>
      }
      /* ==================== SECTION 3: THE INNOVATION ==================== */
      theInnovation={
        <div className="space-y-4">
          <p className="max-w-3xl text-[15px] leading-7 text-slate-200">
            <strong className="text-white">SwiGLU (Swish-Gated Linear Unit)</strong> splits the
            expansion into two parallel branches: a <strong className="text-orange-300">Gate</strong>{' '}
            (passed through <code className="font-mono">SiLU</code>) that acts like a dimmer switch,
            and a linear <strong className="text-pink-300">Up</strong> branch carrying the actual
            values. Multiplying them element-wise (<code className="font-mono text-amber-300">⊙</code>)
            lets the model selectively amplify or shut off every hidden feature.
          </p>

          <SwiGluPipelineDiagram />

          <div className="grid gap-4 md:grid-cols-3 text-sm">
            <div className="rounded-xl border border-emerald-500/30 bg-emerald-950/15 p-4 space-y-1.5">
              <div className="font-mono text-xs font-bold uppercase text-emerald-300">
                Dynamic Gating (⊙)
              </div>
              <div className="font-bold text-white">Separate Switch &amp; Signal</div>
              <p className="text-slate-300 leading-relaxed">
                <code className="font-mono">W_gate</code> acts as a learned valve deciding{' '}
                <em>which</em> neurons open, while <code className="font-mono">W_up</code> carries{' '}
                <em>what</em> value flows through.
              </p>
            </div>

            <div className="rounded-xl border border-emerald-500/30 bg-emerald-950/15 p-4 space-y-1.5">
              <div className="font-mono text-xs font-bold uppercase text-emerald-300">
                Matched Budget (8/3 d)
              </div>
              <div className="font-bold text-white">Same Parameters, Higher Quality</div>
              <p className="text-slate-300 leading-relaxed">
                Because SwiGLU uses 3 matrices instead of 2, modern LLMs narrow{' '}
                <code className="font-mono">d_ff</code> from <code className="font-mono">4d</code>{' '}
                to <code className="font-mono">≈ 8/3 d</code> so the total parameter count stays the
                same.
              </p>
            </div>

            <div className="rounded-xl border border-emerald-500/30 bg-emerald-950/15 p-4 space-y-1.5">
              <div className="font-mono text-xs font-bold uppercase text-emerald-300">
                Proven Across Scales
              </div>
              <div className="font-bold text-white">The Modern LLM Default</div>
              <p className="text-slate-300 leading-relaxed">
                Head-to-head experiments (Shazeer, 2020) showed SwiGLU reliably improves prediction
                quality at every model size—making it the standard FFN in Llama, Qwen, and Mistral.
              </p>
            </div>
          </div>
        </div>
      }
      /* ==================== SECTION 4: INTERACTIVE EXPERIMENT ==================== */
      interactiveExperiment={
        <div className="space-y-5">
          {/* Guided 1-line starter prompt */}
          <div className="rounded-xl border border-amber-500/30 bg-amber-950/15 px-3.5 py-2.5 text-xs leading-relaxed text-amber-100/90">
            <strong className="font-mono text-amber-300 mr-1.5">Try this first:</strong>
            Drag the <strong className="text-white">Gate Input (x)</strong> slider below from{' '}
            <code className="font-mono text-rose-300">−2.0</code> to{' '}
            <code className="font-mono text-emerald-300">+2.0</code> — watch both the 3D{' '}
            <code className="font-mono text-orange-300">SiLU</code> gate valve &amp; output pillar{' '}
            <code className="font-mono text-emerald-300">y</code> and the 2D activation curves
            respond live together.
          </div>

          {/* Side-by-Side 3D GELU vs. SwiGLU Comparison */}
          <div className="grid gap-4 lg:grid-cols-2">
            <div className="rounded-2xl border border-slate-800 bg-slate-950/75 p-3.5 space-y-2">
              <div className="flex items-center justify-between text-xs font-mono">
                <span className="text-pink-300 font-bold">Before · GELU FFN (2 Matrices)</span>
                <span className="text-slate-400">d_ff = {geluDim.toLocaleString()} (4d)</span>
              </div>
              <SwiGlu3DCanvas
                mode="gelu"
                dModel={dModel}
                intermediateDim={geluDim}
                probeX={probeX}
                probeUp={probeUp}
              />
            </div>

            <div className="rounded-2xl border border-orange-500/30 bg-orange-950/10 p-3.5 space-y-2">
              <div className="flex items-center justify-between text-xs font-mono">
                <span className="text-orange-300 font-bold">After · SwiGLU FFN (3 Matrices)</span>
                <span className="text-emerald-300">
                  d_ff = {swigluDim.toLocaleString()} (8/3 d · same params)
                </span>
              </div>
              <SwiGlu3DCanvas
                mode="swiglu"
                dModel={dModel}
                intermediateDim={swigluDim}
                probeX={probeX}
                probeUp={probeUp}
              />
            </div>
          </div>

          {/* Interactive GELU vs SiLU & Live SwiGLU Curve */}
          <ActivationCurveChart
            probeX={probeX}
            probeUp={probeUp}
            onChangeX={setProbeX}
            onChangeUp={setProbeUp}
          />
        </div>
      }
      references={SWIGLU_REFERENCES}
    />
  );
}
