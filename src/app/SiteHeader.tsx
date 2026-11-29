import { useState } from 'react';
import { ChevronDown, ChevronRight, Menu, X, ArrowUpRight } from 'lucide-react';
import { CURRICULUM_PARTS, getChapterByRoute, getPartById } from './curriculum';
import { RouteLink } from './router';

const FAVICON_SRC = `${import.meta.env.BASE_URL}favicon.svg`;

const GITHUB_REPO_URL = 'https://github.com/jiminelee/inside-llm-3d';

function GitHubMark({ className = 'h-4 w-4' }: { className?: string }) {
  return (
    <svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true" className={className}>
      <path
        fillRule="evenodd"
        clipRule="evenodd"
        d="M12 2C6.477 2 2 6.484 2 12.017c0 4.425 2.865 8.18 6.839 9.504.5.092.682-.217.682-.483 0-.237-.008-.868-.013-1.703-2.782.605-3.369-1.343-3.369-1.343-.454-1.158-1.11-1.466-1.11-1.466-.908-.62.069-.608.069-.608 1.003.07 1.53 1.032 1.53 1.032.892 1.53 2.341 1.088 2.91.832.092-.647.35-1.088.636-1.338-2.22-.253-4.555-1.113-4.555-4.951 0-1.093.39-1.988 1.029-2.688-.103-.253-.446-1.272.098-2.65 0 0 .84-.27 2.75 1.026A9.564 9.564 0 0112 6.844c.85.004 1.705.115 2.504.337 1.909-1.296 2.747-1.027 2.747-1.027.546 1.379.202 2.398.1 2.651.64.7 1.028 1.595 1.028 2.688 0 3.848-2.339 4.695-4.566 4.943.359.309.678.92.678 1.855 0 1.338-.012 2.419-.012 2.747 0 .268.18.58.688.482A10.019 10.019 0 0022 12.017C22 6.484 17.522 2 12 2z"
      />
    </svg>
  );
}

interface SiteHeaderProps {
  currentRoute: string;
  compact?: boolean;
}

export function SiteHeader({ currentRoute, compact = false }: SiteHeaderProps) {
  const [menuOpen, setMenuOpen] = useState(false);
  const [mobileOpen, setMobileOpen] = useState(false);

  const activeChapter = getChapterByRoute(currentRoute);
  const activePart = activeChapter ? getPartById(activeChapter.partId) : undefined;

  return (
    <header className="sticky top-0 z-40 shrink-0 border-b border-slate-800/80 bg-[#060913]/92 backdrop-blur-xl">
      <div
        className={`mx-auto flex items-center justify-between px-4 sm:px-6 ${
          compact ? 'max-w-none py-2' : 'max-w-7xl py-3'
        }`}
      >
        {/* Left: Brand + Current Location Breadcrumb */}
        <div className="flex items-center gap-2.5 min-w-0">
          <RouteLink
            to="/"
            onClick={() => {
              setMenuOpen(false);
              setMobileOpen(false);
            }}
            className="flex items-center gap-2.5 group shrink-0"
          >
            <img
              src={FAVICON_SRC}
              alt="Inside LLM 3D logo"
              className="h-8 w-8 rounded-xl shadow-md shadow-indigo-950/60 group-hover:scale-105 transition-transform"
            />
            <div>
              <div className="text-sm font-bold tracking-tight text-white leading-none">
                Inside LLM 3D
              </div>
              <div className="text-[11px] font-mono text-slate-300 mt-0.5 hidden sm:block">
                From GPT-2 to Modern LLMs
              </div>
            </div>
          </RouteLink>

          {activeChapter && activePart && (
            <div className="hidden sm:flex items-center gap-1.5 pl-2 border-l border-slate-800 min-w-0">
              <ChevronRight className="h-3.5 w-3.5 shrink-0 text-slate-400" />
              <span
                className="shrink-0 rounded-md px-1.5 py-0.5 text-[11px] font-mono font-bold uppercase"
                style={{
                  backgroundColor: `${activePart.accentHex}20`,
                  color: activePart.accentHex,
                }}
              >
                {activePart.roman}
              </span>
              <span className="text-xs font-semibold text-slate-100 truncate">
                {activeChapter.shortTitle}
              </span>
            </div>
          )}
        </div>

        {/* Desktop Nav */}
        <nav className="hidden md:flex items-center gap-2">
          <RouteLink
            to="/"
            className={`rounded-lg px-3 py-1.5 text-sm font-medium transition-colors ${
              currentRoute === '/'
                ? 'bg-slate-800/90 text-white'
                : 'text-slate-200 hover:text-white hover:bg-slate-900'
            }`}
          >
            Evolution Map
          </RouteLink>

          {/* Curriculum Dropdown */}
          <div className="relative">
            <button
              type="button"
              onClick={() => setMenuOpen((o) => !o)}
              className="flex items-center gap-1 rounded-lg px-3 py-1.5 text-sm font-medium text-slate-200 hover:text-white hover:bg-slate-900 transition-colors"
              aria-expanded={menuOpen}
            >
              <span>Chapters</span>
              <ChevronDown
                className={`h-3.5 w-3.5 transition-transform ${menuOpen ? 'rotate-180' : ''}`}
              />
            </button>

            {menuOpen && (
              <>
                <div
                  className="fixed inset-0 z-30"
                  onClick={() => setMenuOpen(false)}
                  aria-hidden="true"
                />
                <div className="absolute right-0 mt-2 z-40 w-[360px] max-h-[75vh] overflow-y-auto rounded-2xl border border-slate-800 bg-slate-950/95 p-3 shadow-2xl backdrop-blur-xl space-y-3">
                  {CURRICULUM_PARTS.map((part) => (
                    <div key={part.id} className="space-y-1">
                      <div className="px-2 text-[11px] font-mono uppercase tracking-wider text-slate-300">
                        {part.roman} · {part.title}
                      </div>
                      {part.chapters.map((chapter) => {
                        const isActive = currentRoute === chapter.route;
                        return (
                          <RouteLink
                            key={chapter.id}
                            to={chapter.route}
                            onClick={() => setMenuOpen(false)}
                            className={`flex items-center justify-between gap-2 rounded-lg px-2.5 py-2 text-sm transition-colors ${
                              isActive
                                ? 'bg-indigo-600/25 text-white border border-indigo-400/40'
                                : 'text-slate-200 hover:bg-slate-900 hover:text-white'
                            }`}
                          >
                            <div className="min-w-0">
                              <span className="font-mono text-xs text-slate-400 mr-1.5">
                                {chapter.number}
                              </span>
                              <span className="font-medium truncate">{chapter.shortTitle}</span>
                            </div>
                          </RouteLink>
                        );
                      })}
                    </div>
                  ))}
                </div>
              </>
            )}
          </div>

          <a
            href={GITHUB_REPO_URL}
            target="_blank"
            rel="noopener noreferrer"
            className="ml-1 inline-flex items-center gap-1.5 rounded-lg border border-slate-800 bg-slate-900/80 px-2.5 py-1.5 text-sm text-slate-200 hover:text-white hover:border-slate-700 transition-colors"
            title="View source on GitHub"
          >
            <GitHubMark className="h-4 w-4" />
            <span className="hidden lg:inline">GitHub</span>
            <ArrowUpRight className="h-3.5 w-3.5 opacity-60" />
          </a>
        </nav>

        {/* Mobile menu button */}
        <button
          type="button"
          onClick={() => setMobileOpen((o) => !o)}
          className="md:hidden flex h-9 w-9 items-center justify-center rounded-lg border border-slate-800 bg-slate-900 text-slate-200"
          aria-label="Toggle navigation menu"
        >
          {mobileOpen ? <X className="h-4 w-4" /> : <Menu className="h-4 w-4" />}
        </button>
      </div>

      {/* Mobile Drawer */}
      {mobileOpen && (
        <div className="md:hidden border-t border-slate-800 bg-slate-950/95 px-4 py-4 max-h-[75vh] overflow-y-auto space-y-4">
          <RouteLink
            to="/"
            onClick={() => setMobileOpen(false)}
            className="block rounded-lg bg-slate-900 border border-slate-800 px-3 py-2.5 text-center text-sm font-semibold text-white"
          >
            Evolution Map
          </RouteLink>

          {CURRICULUM_PARTS.map((part) => (
            <div key={part.id} className="space-y-1.5">
              <div className="text-[11px] font-mono uppercase tracking-wider text-slate-300">
                {part.roman} · {part.title}
              </div>
              {part.chapters.map((chapter) => {
                const isActive = currentRoute === chapter.route;
                return (
                  <RouteLink
                    key={chapter.id}
                    to={chapter.route}
                    onClick={() => setMobileOpen(false)}
                    className={`flex items-center justify-between rounded-lg border px-3 py-2.5 text-sm transition-colors ${
                      isActive
                        ? 'border-indigo-400/50 bg-indigo-600/25 text-white font-semibold'
                        : 'border-slate-800/80 bg-slate-900/60 text-slate-100 hover:bg-slate-900'
                    }`}
                  >
                    <span>
                      <span className="font-mono text-xs text-slate-400 mr-1.5">
                        {chapter.number}
                      </span>
                      {chapter.shortTitle}
                    </span>
                  </RouteLink>
                );
              })}
            </div>
          ))}

          <a
            href={GITHUB_REPO_URL}
            target="_blank"
            rel="noopener noreferrer"
            onClick={() => setMobileOpen(false)}
            className="flex items-center justify-center gap-2 rounded-lg border border-slate-800 bg-slate-900/80 px-3 py-2.5 text-sm font-medium text-slate-200 hover:text-white"
          >
            <GitHubMark className="h-4 w-4" />
            <span>View Source on GitHub</span>
            <ArrowUpRight className="h-3.5 w-3.5 opacity-70" />
          </a>
        </div>
      )}
    </header>
  );
}
