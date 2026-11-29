/**
 * Unified visual design tokens for Inside LLM 3D.
 * Ensures Q, K, V, activations, weights, caches, and masks use identical
 * colors across every Part and Chapter.
 */
export const CONCEPT_COLORS = {
  // Core tensor semantics
  token: '#38bdf8',        // Sky-400
  embedding: '#34d399',    // Emerald-400
  positional: '#fbbf24',   // Amber-400
  query: '#a78bfa',        // Violet-400
  key: '#22d3ee',          // Cyan-400
  value: '#34d399',        // Emerald-400
  attention: '#818cf8',    // Indigo-400
  ffn: '#f472b6',          // Pink-400
  gate: '#fb923c',         // Orange-400
  residual: '#4ade80',     // Green-400
  kvCache: '#22d3ee',      // Cyan-400
  weight: '#94a3b8',       // Slate-400

  // Polarity & status
  positive: '#22d3ee',     // Cyan-400
  negative: '#fb7185',     // Rose-400
  accepted: '#4ade80',     // Green-400
  rejected: '#fb7185',     // Rose-400
  masked: '#334155',       // Slate-700

  // Surface backgrounds
  canvasBg: '#060913',
  gridCell: '#0f172a',
  gridSection: '#1e293b',
} as const;
