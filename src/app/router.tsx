import { useEffect, useState, type AnchorHTMLAttributes } from 'react';
import { getChapterByRoute } from './curriculum';

export const DEFAULT_TITLE = 'Inside LLM 3D — The Evolution of Large Language Models';
export const DEFAULT_DESCRIPTION =
  'From GPT-2 to Modern LLMs. Explore real model activations and interactive 3D visualizations to discover how and why Large Language Models evolved.';

export function normalizeRoute(rawHash: string): string {
  const stripped = rawHash.replace(/^#/, '').split('?')[0].trim();
  if (!stripped || stripped === '/') return '/';
  const withLeadingSlash = stripped.startsWith('/') ? stripped : `/${stripped}`;
  return withLeadingSlash.length > 1 ? withLeadingSlash.replace(/\/+$/, '') : '/';
}

export function getCurrentHashRoute(): string {
  if (typeof window === 'undefined') return '/';
  return normalizeRoute(window.location.hash);
}

export function navigateTo(route: string): void {
  const normalized = normalizeRoute(route);
  const targetHash = normalized === '/' ? '#/' : `#${normalized}`;
  if (window.location.hash !== targetHash) {
    window.location.hash = targetHash;
  } else {
    window.dispatchEvent(new HashChangeEvent('hashchange'));
  }
}

export function toHashHref(route: string): string {
  const normalized = normalizeRoute(route);
  return normalized === '/' ? '#/' : `#${normalized}`;
}

export function useHashRoute(): string {
  const [route, setRoute] = useState<string>(() => getCurrentHashRoute());

  useEffect(() => {
    const onHashChange = () => {
      const next = getCurrentHashRoute();
      setRoute(next);
      window.scrollTo({ top: 0, behavior: 'instant' as ScrollBehavior });
    };
    window.addEventListener('hashchange', onHashChange);
    return () => window.removeEventListener('hashchange', onHashChange);
  }, []);

  // Update per-route document title & meta description for sharing and browser history
  useEffect(() => {
    const chapter = getChapterByRoute(route);
    const title = chapter ? chapter.seoTitle : DEFAULT_TITLE;
    const description = chapter ? chapter.seoDescription : DEFAULT_DESCRIPTION;

    document.title = title;

    let metaDesc = document.querySelector<HTMLMetaElement>('meta[name="description"]');
    if (!metaDesc) {
      metaDesc = document.createElement('meta');
      metaDesc.name = 'description';
      document.head.appendChild(metaDesc);
    }
    metaDesc.content = description;
  }, [route]);

  return route;
}

interface RouteLinkProps extends Omit<AnchorHTMLAttributes<HTMLAnchorElement>, 'href'> {
  to: string;
}

export function RouteLink({ to, onClick, ...rest }: RouteLinkProps) {
  return (
    <a
      href={toHashHref(to)}
      onClick={(e) => {
        onClick?.(e);
        if (
          e.defaultPrevented ||
          e.metaKey ||
          e.ctrlKey ||
          e.shiftKey ||
          e.altKey ||
          e.button !== 0
        ) {
          return;
        }
        e.preventDefault();
        navigateTo(to);
      }}
      {...rest}
    />
  );
}
