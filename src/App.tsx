import { lazy, Suspense, type ComponentType, type LazyExoticComponent } from 'react';
import { useHashRoute } from './app/router';
import { SiteHeader } from './app/SiteHeader';
import { ErrorBoundary } from './components/ErrorBoundary';
import { LandingPage } from './pages/LandingPage';

const Gpt2ChapterPage = lazy(() =>
  import('./pages/Gpt2ChapterPage').then((m) => ({ default: m.Gpt2ChapterPage }))
);
const RopeChapter = lazy(() => import('./pages/chapters/RopeChapter'));
const SwaChapter = lazy(() => import('./pages/chapters/SwaChapter'));
const GqaChapter = lazy(() => import('./pages/chapters/GqaChapter'));
const RmsNormChapter = lazy(() => import('./pages/chapters/RmsNormChapter'));
const SwiGluChapter = lazy(() => import('./pages/chapters/SwiGluChapter'));
const MoeChapter = lazy(() => import('./pages/chapters/MoeChapter'));
const KvCacheChapter = lazy(() => import('./pages/chapters/KvCacheChapter'));
const SpeculativeChapter = lazy(() => import('./pages/chapters/SpeculativeChapter'));
const ModernLlmChapter = lazy(() => import('./pages/chapters/ModernLlmChapter'));

const CHAPTER_ROUTES: Record<string, LazyExoticComponent<ComponentType>> = {
  '/part-2/rope': RopeChapter,
  '/part-2/swa': SwaChapter,
  '/part-3/gqa': GqaChapter,
  '/part-4/rmsnorm': RmsNormChapter,
  '/part-4/swiglu': SwiGluChapter,
  '/part-4/moe': MoeChapter,
  '/part-5/kv-cache': KvCacheChapter,
  '/part-5/speculative': SpeculativeChapter,
  '/part-6/modern-llm': ModernLlmChapter,
};

function ChapterLoadingFallback() {
  return (
    <div className="flex min-h-[60vh] items-center justify-center">
      <div className="rounded-2xl border border-indigo-500/30 bg-slate-950/80 px-6 py-4 text-center">
        <div className="mx-auto mb-2 h-6 w-6 animate-spin rounded-full border-2 border-indigo-400 border-t-transparent" />
        <div className="text-xs font-mono text-slate-300">Loading interactive chapter…</div>
      </div>
    </div>
  );
}

export function App() {
  const route = useHashRoute();

  // Part I: Fullscreen 3D GPT-2 Interactive Visualizer with persistent top navigation
  if (route === '/part-1/gpt2') {
    return (
      <div className="h-[100dvh] w-screen overflow-hidden flex flex-col bg-[#060913] text-slate-100">
        <SiteHeader currentRoute={route} compact />
        <div className="relative flex-1 min-h-0 overflow-hidden">
          <ErrorBoundary resetKey={route}>
            <Suspense fallback={<ChapterLoadingFallback />}>
              <Gpt2ChapterPage />
            </Suspense>
          </ErrorBoundary>
        </div>
      </div>
    );
  }

  // Evolution Chapters (Parts II–VI, lazy-loaded)
  const ChapterComponent = CHAPTER_ROUTES[route];
  if (ChapterComponent) {
    return (
      <div className="min-h-screen bg-[#060913] text-slate-100">
        <SiteHeader currentRoute={route} />
        <ErrorBoundary resetKey={route}>
          <Suspense fallback={<ChapterLoadingFallback />}>
            <ChapterComponent />
          </Suspense>
        </ErrorBoundary>
      </div>
    );
  }

  // Default: Landing Page & Evolution Map
  return (
    <div className="min-h-screen bg-[#060913] text-slate-100">
      <SiteHeader currentRoute="/" />
      <ErrorBoundary resetKey="/">
        <LandingPage />
      </ErrorBoundary>
    </div>
  );
}
