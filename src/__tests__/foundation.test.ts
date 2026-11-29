import { describe, expect, it } from 'vitest';
import {
  ALL_CHAPTERS,
  CURRICULUM_PARTS,
  getAdjacentChapters,
  getChapterByRoute,
} from '../app/curriculum';
import { normalizeRoute, toHashHref } from '../app/router';
import { computeInteractiveSampling } from '../data/dataLoader';

describe('Hash router normalization', () => {
  it('normalizes empty, root, and trailing-slash hashes', () => {
    expect(normalizeRoute('')).toBe('/');
    expect(normalizeRoute('#')).toBe('/');
    expect(normalizeRoute('#/')).toBe('/');
    expect(normalizeRoute('#/part-1/gpt2/')).toBe('/part-1/gpt2');
    expect(normalizeRoute('#/part-2/rope?foo=bar')).toBe('/part-2/rope');
    expect(normalizeRoute('part-3/gqa')).toBe('/part-3/gqa');
  });

  it('produces valid GitHub Pages hash links', () => {
    expect(toHashHref('/')).toBe('#/');
    expect(toHashHref('/part-1/gpt2')).toBe('#/part-1/gpt2');
    expect(toHashHref('/part-2/rope/')).toBe('#/part-2/rope');
  });
});

describe('Curriculum integrity', () => {
  it('contains all 6 Parts with unique chapter IDs and routes', () => {
    expect(CURRICULUM_PARTS).toHaveLength(6);

    const ids = new Set(ALL_CHAPTERS.map((c) => c.id));
    const routes = new Set(ALL_CHAPTERS.map((c) => c.route));
    expect(ids.size).toBe(ALL_CHAPTERS.length);
    expect(routes.size).toBe(ALL_CHAPTERS.length);
  });

  it('resolves Part I GPT-2 as available and links adjacent chapters cleanly', () => {
    const gpt2 = getChapterByRoute('/part-1/gpt2');
    expect(gpt2?.status).toBe('available');

    const { prev, next } = getAdjacentChapters('/part-1/gpt2');
    expect(prev).toBeNull();
    expect(next?.id).toBe('rope');
  });
});

describe('GPT-2 interactive sampling calculation', () => {
  it('normalizes kept probabilities to 1.0 under Top-K and Top-P filtering', () => {
    const mockCandidates = [
      {
        rank: 1,
        tokenId: 10,
        rawToken: ' Paris',
        displayToken: ' Paris',
        visibleToken: '␣Paris',
        hasLeadingSpace: true,
        rawLogit: 12.0,
        relativeLogit: 0,
        baseProb: 0.7,
      },
      {
        rank: 2,
        tokenId: 11,
        rawToken: ' France',
        displayToken: ' France',
        visibleToken: '␣France',
        hasLeadingSpace: true,
        rawLogit: 10.5,
        relativeLogit: -1.5,
        baseProb: 0.16,
      },
      {
        rank: 3,
        tokenId: 12,
        rawToken: ' London',
        displayToken: ' London',
        visibleToken: '␣London',
        hasLeadingSpace: true,
        rawLogit: 9.0,
        relativeLogit: -3.0,
        baseProb: 0.04,
      },
    ];

    const result = computeInteractiveSampling(mockCandidates, 1.0, 2, 0.99);
    expect(result[0].isKept).toBe(true);
    expect(result[1].isKept).toBe(true);
    expect(result[2].isKept).toBe(false);

    const probSum = result.reduce((acc, c) => acc + c.finalProb, 0);
    expect(probSum).toBeCloseTo(1.0, 6);
  });
});
