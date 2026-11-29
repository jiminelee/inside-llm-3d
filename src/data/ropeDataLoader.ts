import { RopePairing } from '../engine/rope';

export interface ModernRopeToken {
  index: number;
  tokenId: number;
  text: string;
  visibleToken: string;
}

export interface ModernRopeHeadData {
  qHead: number;
  kvHead: number;
  qBeforeRope: number[][]; // [seqLen][dHead]
  qAfterRope: number[][];
  kBeforeRope: number[][];
  kAfterRope: number[][];
  v: number[][];
}

export interface ModernRopeLayerData {
  layer: number;
  heads: ModernRopeHeadData[];
}

export interface ModernRopeBundle {
  model: {
    name: string;
    dModel: number;
    nLayers: number;
    nQueryHeads: number;
    nKvHeads: number;
    dHead: number;
    ropeTheta: number;
    ropePairing: RopePairing;
  };
  prompt: string;
  seqLen: number;
  tokens: ModernRopeToken[];
  layers: ModernRopeLayerData[];
}

let cachedBundle: ModernRopeBundle | null = null;

const BASE_URL = import.meta.env.BASE_URL;

export async function fetchModernRopeBundle(): Promise<ModernRopeBundle> {
  if (cachedBundle) return cachedBundle;
  const res = await fetch(`${BASE_URL}data/modern/qwen25-rope.json`);
  if (!res.ok) {
    throw new Error(`Failed to load Qwen2.5-0.5B RoPE activations (HTTP ${res.status})`);
  }
  const data: ModernRopeBundle = await res.json();
  cachedBundle = data;
  return data;
}
