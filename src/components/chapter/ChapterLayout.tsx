import { ReactNode } from 'react';
import { ArrowLeft, ArrowRight, BookOpen, Compass, ExternalLink } from 'lucide-react';
import { ChapterMeta, getAdjacentChapters, getPartById } from '../../app/curriculum';
import { RouteLink } from '../../app/router';
import { DataSourceBadge } from './DataSourceBadge';

export interface ChapterReference {
  title: string;
  authors: string;
  year: string;
  url: string;
  note?: string;
}

export interface ChapterSectionsProps {
  chapter: ChapterMeta;
  dataNote?: string;
  introNote?: ReactNode;
  originalDesign: ReactNode;
  theProblem: ReactNode;
  theInnovation: ReactNode;
  interactiveExperiment: ReactNode;
  references: ChapterReference[];
}

const SECTION_ANCHORS = [
  { id: 'original-design', num: '01', label: 'The Original Design' },
  { id: 'the-problem', num: '02', label: 'The Problem' },
  { id: 'the-innovation', num: '03', label: 'The Innovation' },
  { id: 'interactive-experiment', num: '04', label: 'Interactive Experiment' },
  { id: 'references', num: '05', label: 'References' },
  { id: 'continue', num: '06', label: 'Continue' },
];

function SectionBlock({
  id,
  num,
  title,
  accentClass = 'text-indigo-400',
  children,
}: {
  id: string;
  num: string;
  title: string;
  accentClass?: string;
  children: ReactNode;
}) {
  return (
    <section id={id} className="scroll-mt-24 space-y-5">
      <div className="flex items-baseline gap-3 border-b border-slate-800/80 pb-3">
        <span className={`font-mono text-xs font-bold tracking-wide ${accentClass}`}>Section {num}</span>
        <h2 className="text-xl font-bold tracking-tight text-white sm:text-2xl">{title}</h2>
      </div>
      <div>{children}</div>
    </section>
  );
}

/**
 * Standardized 6-Section UX shell shared across all Evolution chapters (Parts II–VI).
 */
export function ChapterLayout({
  chapter,
  dataNote,
  introNote,
  originalDesign,
  theProblem,
  theInnovation,
  interactiveExperiment,
  references,
}: ChapterSectionsProps) {
  const part = getPartById(chapter.partId);
  const { prev, next } = getAdjacentChapters(chapter.route);

  return (
    <div className="mx-auto max-w-6xl px-4 py-10 sm:px-6 space-y-12">
      {/* Header */}
      <div className="space-y-4">
        <RouteLink
          to="/"
          className="inline-flex items-center gap-1.5 text-sm font-medium text-slate-300 hover:text-white transition-colors"
        >
          <ArrowLeft className="h-4 w-4" />
          <span>Evolution Map</span>
        </RouteLink>

        <div className="space-y-2.5">
          {part && (
            <div className="flex flex-wrap items-center gap-2 text-xs font-mono">
              <span
                className="rounded-md px-2.5 py-0.5 font-bold uppercase"
                style={{
                  backgroundColor: `${part.accentHex}20`,
                  color: part.accentHex,
                }}
              >
                {part.roman} · Chapter {chapter.number}
              </span>
              <span className="text-slate-300">{part.title}</span>
            </div>
          )}

          <h1 className="text-3xl font-extrabold tracking-tight text-white sm:text-4xl">
            {chapter.title}
          </h1>
          {part && (
            <p className="max-w-3xl text-base leading-relaxed text-slate-300">
              Core Question: <span className="italic text-white">&ldquo;{part.coreQuestion}&rdquo;</span>
            </p>
          )}
        </div>

        {/* Quick Section Jump Pills */}
        <nav
          aria-label="Chapter sections"
          className="flex flex-wrap gap-2 pt-1"
        >
          {SECTION_ANCHORS.map((sec) => (
            <a
              key={sec.id}
              href={`#${sec.id}`}
              onClick={(e) => {
                e.preventDefault();
                document.getElementById(sec.id)?.scrollIntoView({ behavior: 'smooth' });
              }}
              className="rounded-lg border border-slate-800 bg-slate-900/75 px-3 py-1.5 text-xs font-mono text-slate-200 hover:border-indigo-400/50 hover:text-white transition-colors"
            >
              {sec.num} · {sec.label}
            </a>
          ))}
        </nav>

        {/* Data Provenance Transparency Badge */}
        <DataSourceBadge modes={chapter.dataModes} note={dataNote} />
      </div>

      {/* Optional Chapter Intro Note (before Section 01) */}
      {introNote}

      {/* Sections 1–6 */}
      <SectionBlock id="original-design" num="01" title="The Original Design">
        {originalDesign}
      </SectionBlock>

      <SectionBlock id="the-problem" num="02" title="The Problem" accentClass="text-rose-400">
        {theProblem}
      </SectionBlock>

      <SectionBlock id="the-innovation" num="03" title="The Innovation" accentClass="text-emerald-400">
        {theInnovation}
      </SectionBlock>

      <SectionBlock
        id="interactive-experiment"
        num="04"
        title="Interactive Experiment"
        accentClass="text-sky-400"
      >
        {interactiveExperiment}
      </SectionBlock>

      <SectionBlock id="references" num="05" title="References" accentClass="text-slate-300">
        <ul className="space-y-3">
          {references.map((ref) => (
            <li
              key={ref.url}
              className="rounded-xl border border-slate-800 bg-slate-950/75 p-4 text-sm leading-relaxed"
            >
              <a
                href={ref.url}
                target="_blank"
                rel="noopener noreferrer"
                className="group inline-flex items-center gap-1.5 text-[15px] font-semibold text-indigo-300 hover:text-indigo-200"
              >
                <BookOpen className="h-4 w-4 shrink-0" />
                <span>{ref.title}</span>
                <ExternalLink className="h-3.5 w-3.5 opacity-60 group-hover:opacity-100" />
              </a>
              <div className="mt-1.5 text-sm leading-relaxed text-slate-300">
                {ref.authors} ({ref.year}){ref.note ? ` — ${ref.note}` : ''}
              </div>
            </li>
          ))}
        </ul>
      </SectionBlock>

      {/* Section 6: Continue the Journey */}
      <SectionBlock id="continue" num="06" title="Continue the Journey" accentClass="text-emerald-400">
        <div className="grid gap-3.5 sm:grid-cols-2">
          {prev ? (
            <RouteLink
              to={prev.route}
              className="rounded-xl border border-slate-800 bg-slate-950/75 p-4 hover:border-indigo-400/50 transition-colors"
            >
              <div className="text-xs font-mono text-slate-400">← Previous Chapter</div>
              <div className="mt-1.5 text-base font-bold text-white">
                {prev.number} · {prev.title}
              </div>
            </RouteLink>
          ) : (
            <div />
          )}

          {next ? (
            <RouteLink
              to={next.route}
              className="rounded-xl border border-slate-800 bg-slate-950/75 p-4 text-right hover:border-indigo-400/50 transition-colors"
            >
              <div className="text-xs font-mono text-slate-400">Next Chapter →</div>
              <div className="mt-1.5 inline-flex items-center gap-1.5 text-base font-bold text-white">
                <span>
                  {next.number} · {next.title}
                </span>
                <ArrowRight className="h-4 w-4" />
              </div>
            </RouteLink>
          ) : (
            <RouteLink
              to="/"
              className="rounded-xl border border-emerald-500/40 bg-emerald-950/20 p-4 text-right hover:border-emerald-400/70 hover:bg-emerald-950/35 transition-colors"
            >
              <div className="text-xs font-mono text-emerald-300">Curriculum Complete ✓</div>
              <div className="mt-1.5 inline-flex items-center gap-1.5 text-base font-bold text-white">
                <Compass className="h-4 w-4 text-emerald-300" />
                <span>Back to Evolution Map</span>
              </div>
            </RouteLink>
          )}
        </div>
      </SectionBlock>
    </div>
  );
}
