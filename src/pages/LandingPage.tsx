import { useEffect, useRef, useState } from 'react';
import {
  ArrowRight,
  BookOpen,
  Check,
  Compass,
  Copy,
  Linkedin,
  Monitor,
} from 'lucide-react';
import { CURRICULUM_PARTS } from '../app/curriculum';
import { RouteLink } from '../app/router';
import { HeroEvolutionPreview } from '../components/viz3d/HeroEvolutionPreview';

export function LandingPage() {
  const [copied, setCopied] = useState(false);
  const copyTimerRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (copyTimerRef.current !== null) {
        window.clearTimeout(copyTimerRef.current);
      }
    };
  }, []);

  const handleCopyLink = async () => {
    try {
      await navigator.clipboard.writeText(window.location.href);
      setCopied(true);
      if (copyTimerRef.current !== null) {
        window.clearTimeout(copyTimerRef.current);
      }
      copyTimerRef.current = window.setTimeout(() => {
        setCopied(false);
      }, 2000);
    } catch {
      // Clipboard API unavailable (e.g. non-secure context)
    }
  };

  const scrollToMap = () => {
    const el = document.getElementById('evolution-map');
    el?.scrollIntoView({ behavior: 'smooth', block: 'start' });
  };

  return (
    <div className="min-h-screen bg-[#060913] text-slate-100">
      {/* ==================== HERO SECTION ==================== */}
      <section className="relative overflow-hidden border-b border-slate-800/80">
        <div
          className="pointer-events-none absolute inset-0 opacity-50"
          style={{
            background:
              'radial-gradient(ellipse 70% 55% at 50% 0%, rgba(99,102,241,0.18) 0%, rgba(6,9,19,0) 75%)',
          }}
        />

        <div className="relative mx-auto max-w-7xl px-4 pt-6 pb-10 sm:px-6 lg:pb-12">
          {/* Desktop Recommendation Banner (mobile & tablet only) */}
          <div className="mb-6 flex flex-col gap-2.5 rounded-xl border border-amber-400/30 bg-amber-500/10 px-3.5 py-3 text-xs text-amber-100 sm:flex-row sm:items-center sm:justify-between lg:hidden">
            <div className="flex items-start gap-2.5 sm:items-center">
              <Monitor
                className="mt-0.5 h-4 w-4 shrink-0 text-amber-300 sm:mt-0"
                aria-hidden="true"
              />
              <p className="leading-relaxed text-amber-100/95">
                <span className="font-semibold text-amber-200">
                  Best viewed on a laptop or desktop.
                </span>{' '}
                Interactive 3D scenes and side-by-side comparisons work best on larger screens.
              </p>
            </div>
            <button
              type="button"
              onClick={handleCopyLink}
              className="inline-flex shrink-0 items-center justify-center gap-1.5 self-start rounded-lg border border-amber-400/30 bg-amber-500/15 px-2.5 py-1.5 text-xs font-semibold text-amber-200 transition-colors hover:bg-amber-500/25 sm:self-auto"
            >
              {copied ? (
                <>
                  <Check className="h-3.5 w-3.5 text-emerald-300" />
                  <span className="text-emerald-200">Copied</span>
                </>
              ) : (
                <>
                  <Copy className="h-3.5 w-3.5" />
                  <span>Copy link</span>
                </>
              )}
            </button>
          </div>

          <div className="grid items-center gap-10 lg:grid-cols-12">
            {/* Left Copy */}
            <div className="lg:col-span-6 space-y-6">
              <div className="inline-flex items-center gap-2 rounded-full border border-indigo-400/30 bg-indigo-500/10 px-3 py-1 text-xs font-mono text-indigo-300">
                <span>From GPT-2 to Modern LLMs</span>
              </div>

              <div className="space-y-2.5">
                <h1 className="text-4xl font-extrabold tracking-tight text-white sm:text-5xl">
                  Inside LLM 3D
                </h1>
                <p className="text-xl font-semibold text-indigo-300 sm:text-2xl">
                  The Evolution of Large Language Models
                </p>
                <p className="text-base font-medium text-slate-300">
                  See what changed. Understand why.
                </p>
              </div>

              <blockquote className="border-l-2 border-indigo-400/70 pl-4 text-base leading-relaxed text-slate-200 sm:text-lg">
                Don&apos;t just learn how LLMs work. Discover how and why they evolved—through real
                model activations, side-by-side interactive experiments, and zero-backend 3D
                visualizations.
              </blockquote>

              {/* CTAs */}
              <div className="flex flex-wrap items-center gap-3 pt-1">
                <RouteLink
                  to="/part-1/gpt2"
                  className="inline-flex items-center gap-2 rounded-xl bg-indigo-600 px-5 py-3 text-sm font-bold text-white shadow-lg shadow-indigo-950/60 hover:bg-indigo-500 transition-all"
                >
                  <span>Start with GPT-2</span>
                  <ArrowRight className="h-4 w-4" />
                </RouteLink>

                <button
                  type="button"
                  onClick={scrollToMap}
                  className="inline-flex items-center gap-2 rounded-xl border border-slate-700 bg-slate-900/90 px-5 py-3 text-sm font-semibold text-slate-200 hover:bg-slate-800 hover:text-white transition-colors"
                >
                  <Compass className="h-4 w-4 text-sky-400" />
                  <span>Explore the Evolution</span>
                </button>
              </div>

              {/* 4 Pillar Highlights */}
              <div className="grid grid-cols-2 gap-3 pt-2 sm:grid-cols-4">
                <div className="rounded-xl border border-slate-800/90 bg-slate-950/70 p-3.5">
                  <div className="text-sm font-bold text-emerald-300">Real Activations</div>
                  <div className="mt-1 text-xs leading-snug text-slate-300">
                    GPT-2 Small (124M) &amp; modern models
                  </div>
                </div>
                <div className="rounded-xl border border-slate-800/90 bg-slate-950/70 p-3.5">
                  <div className="text-sm font-bold text-sky-300">Before vs. After</div>
                  <div className="mt-1 text-xs leading-snug text-slate-300">
                    Live parameter &amp; memory diffs
                  </div>
                </div>
                <div className="rounded-xl border border-slate-800/90 bg-slate-950/70 p-3.5">
                  <div className="text-sm font-bold text-violet-300">6 Structured Parts</div>
                  <div className="mt-1 text-xs leading-snug text-slate-300">
                    Architecture &amp; inference evolution
                  </div>
                </div>
                <div className="rounded-xl border border-slate-800/90 bg-slate-950/70 p-3.5">
                  <div className="text-sm font-bold text-amber-300">100% Client-Side</div>
                  <div className="mt-1 text-xs leading-snug text-slate-300">
                    Static web app, zero API cost
                  </div>
                </div>
              </div>
            </div>

            {/* Right 3D Hero Preview */}
            <div className="lg:col-span-6">
              <HeroEvolutionPreview />
            </div>
          </div>
        </div>
      </section>

      {/* ==================== EVOLUTION MAP (PARTS I - VI) ==================== */}
      <section id="evolution-map" className="mx-auto max-w-7xl px-4 py-12 sm:px-6 lg:py-16">
        <div className="mb-10 flex flex-col gap-2 sm:flex-row sm:items-end sm:justify-between">
          <div>
            <div className="text-xs font-mono uppercase tracking-wider text-indigo-400">
              Interactive Curriculum
            </div>
            <h2 className="mt-1 text-2xl font-extrabold tracking-tight text-white sm:text-3xl">
              The Evolution Map
            </h2>
            <p className="mt-1.5 text-sm leading-relaxed text-slate-300 sm:text-base">
              Follow the journey from GPT-2&apos;s 2019 baseline to modern production architectures.
            </p>
          </div>
        </div>

        {/* Connected Timeline of Parts */}
        <div className="relative space-y-8">
          {/* Vertical Spine on desktop */}
          <div
            className="pointer-events-none absolute left-5 top-6 bottom-6 hidden w-px bg-gradient-to-b from-indigo-500/70 via-violet-500/40 to-emerald-500/60 lg:block"
            aria-hidden="true"
          />

          {CURRICULUM_PARTS.map((part, partIdx) => (
            <div key={part.id} className="relative lg:pl-14">
              {/* Spine Node */}
              <div
                className="hidden lg:flex absolute left-1.5 top-5 h-7 w-7 items-center justify-center rounded-full border bg-[#060913] text-[11px] font-mono font-bold shadow-lg"
                style={{ borderColor: part.accentHex, color: part.accentHex }}
              >
                {partIdx + 1}
              </div>

              <div className="rounded-2xl border border-slate-800/90 bg-slate-950/65 p-5 sm:p-6 shadow-xl">
                {/* Part Header */}
                <div className="mb-5 flex flex-col gap-2 border-b border-slate-800/80 pb-4 sm:flex-row sm:items-center sm:justify-between">
                  <div>
                    <div className="flex items-center gap-2">
                      <span
                        className="rounded-md px-2 py-0.5 text-[11px] font-mono font-bold uppercase"
                        style={{
                          backgroundColor: `${part.accentHex}20`,
                          color: part.accentHex,
                        }}
                      >
                        {part.roman}
                      </span>
                      <h3 className="text-lg font-bold text-white sm:text-xl">{part.title}</h3>
                    </div>
                    <p className="mt-1.5 text-sm font-medium text-slate-300 sm:text-base">
                      Core Question:{' '}
                      <span className="text-white italic">&ldquo;{part.coreQuestion}&rdquo;</span>
                    </p>
                  </div>
                  <p className="max-w-md text-sm leading-relaxed text-slate-300">{part.summary}</p>
                </div>

                {/* Chapters Grid */}
                <div
                  className={`grid gap-4 ${
                    part.chapters.length === 1
                      ? 'grid-cols-1'
                      : part.chapters.length === 2
                        ? 'grid-cols-1 md:grid-cols-2'
                        : 'grid-cols-1 md:grid-cols-3'
                  }`}
                >
                  {part.chapters.map((chapter) => (
                    <RouteLink
                      key={chapter.id}
                      to={chapter.route}
                      className="group flex flex-col justify-between rounded-xl border border-indigo-500/45 bg-indigo-950/25 p-4 shadow-lg shadow-indigo-950/30 transition-all hover:border-indigo-400 hover:bg-indigo-950/40"
                    >
                      <div className="space-y-3">
                        {/* Top Row: Number */}
                        <div className="flex items-center justify-between gap-2">
                          <span className="font-mono text-xs font-semibold text-slate-400">
                            Chapter {chapter.number}
                          </span>
                        </div>

                        {/* Title */}
                        <h4 className="text-lg font-bold text-white group-hover:text-indigo-200 transition-colors">
                          {chapter.title}
                        </h4>

                        {/* Problem -> Solution */}
                        <div className="space-y-2 text-sm leading-relaxed">
                          <p className="text-slate-300">
                            <span className="font-semibold text-rose-300">Limitation: </span>
                            {chapter.problemSummary}
                          </p>
                          <p className="text-slate-200">
                            <span className="font-semibold text-emerald-300">Evolution: </span>
                            {chapter.solutionSummary}
                          </p>
                        </div>
                      </div>

                      {/* Footer Metadata */}
                      <div className="mt-4 border-t border-slate-800/80 pt-3">
                        <div className="flex items-center justify-between gap-2 text-xs">
                          <span className="text-slate-300 truncate">
                            {chapter.relationshipNote}
                          </span>
                          <span className="shrink-0 inline-flex items-center gap-1 font-semibold text-indigo-300 group-hover:translate-x-0.5 transition-transform">
                            Launch 3D
                            <ArrowRight className="h-3.5 w-3.5" />
                          </span>
                        </div>
                      </div>
                    </RouteLink>
                  ))}
                </div>
              </div>
            </div>
          ))}
        </div>
      </section>

      {/* ==================== FOOTER ==================== */}
      <footer className="border-t border-slate-800/80 bg-slate-950/60">
        <div className="mx-auto flex max-w-7xl items-center justify-center gap-6 px-4 py-6 text-sm text-slate-300 sm:px-6">
          <a
            href="https://jiminelee.github.io/blog/"
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-1.5 text-slate-300 transition-colors hover:text-indigo-300"
          >
            <BookOpen className="h-4 w-4" />
            <span>Blog</span>
          </a>
          <a
            href="https://www.linkedin.com/in/jiminlee-ai/"
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-1.5 text-slate-300 transition-colors hover:text-indigo-300"
          >
            <Linkedin className="h-4 w-4" />
            <span>LinkedIn</span>
          </a>
        </div>
      </footer>
    </div>
  );
}
