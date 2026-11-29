import { useMemo, useRef, useState } from 'react';
import { Canvas, useFrame } from '@react-three/fiber';
import { Grid, Html, Line } from '@react-three/drei';
import * as THREE from 'three';
import { VectorPillar } from '../../scene/shared/VectorPillar';
import { ChapterOrbitControls } from './ChapterOrbitControls';
import { CONCEPT_COLORS } from './colorTokens';

type FocusTier = 'all' | 'pos' | 'norm' | 'attn' | 'ffn' | 'infer';

const TIER_META: Record<
  FocusTier,
  { tab: string; badge: string; caption: string; accent: string }
> = {
  all: {
    tab: 'All',
    badge: 'Ch 6 Blueprint',
    caption: 'GPT-2 (2019) → Modern LLM (Ch 6) · RoPE, RMSNorm, GQA+SWA, SwiGLU MoE, KV+Spec',
    accent: '#34d399',
  },
  pos: {
    tab: '1. Pos',
    badge: 'Pos',
    caption: 'Ch 2.1 · Abs PE (added at input) → RoPE (rotates Q/K phases by relative offset)',
    accent: CONCEPT_COLORS.positional,
  },
  norm: {
    tab: '2. Norm',
    badge: 'Norm',
    caption: 'Ch 4.1 · LayerNorm (2-pass μ + σ + β) → RMSNorm (1-pass RMS scale only)',
    accent: CONCEPT_COLORS.token,
  },
  attn: {
    tab: '3. Attn',
    badge: 'Attn',
    caption: 'Ch 2.2 / 3.1 · Full MHA (6 Q → 6 KV) → GQA (6 Q → 2 shared KV) + Sliding Window',
    accent: CONCEPT_COLORS.key,
  },
  ffn: {
    tab: '4. MoE',
    badge: 'MoE',
    caption: 'Ch 4.2 / 4.3 · Dense GELU → Sparse SwiGLU MoE (Router → Top-2 gated experts)',
    accent: CONCEPT_COLORS.ffn,
  },
  infer: {
    tab: '5. Decode',
    badge: 'Decode',
    caption: 'Ch 5.1 / 5.2 · 1-Token Naive Loop → KV Cache + Speculative Parallel Verification',
    accent: CONCEPT_COLORS.residual,
  },
};

const TIER_Y = {
  pos: 0.08,
  norm: 1.08,
  attn: 1.88,
  ffn: 2.94,
  infer: 4.12,
} as const;

function TierShelf({
  y,
  width,
  depth,
  isModern,
  dimmed,
}: {
  y: number;
  width: number;
  depth: number;
  isModern: boolean;
  dimmed: boolean;
}) {
  return (
    <mesh position={[0, y, 0]}>
      <boxGeometry args={[width, 0.04, depth]} />
      <meshStandardMaterial
        color={isModern ? '#0f2938' : '#1b1d36'}
        emissive={isModern ? '#10b981' : '#6366f1'}
        emissiveIntensity={dimmed ? 0.03 : 0.12}
        roughness={0.45}
        metalness={0.3}
        transparent
        opacity={dimmed ? 0.3 : 0.8}
      />
    </mesh>
  );
}

function ArchitectureStack({
  xOffset,
  variant,
  focusTier,
  onSelectTier,
}: {
  xOffset: number;
  variant: 'gpt2' | 'modern';
  focusTier: FocusTier;
  onSelectTier: (tier: FocusTier) => void;
}) {
  const ropeRingOuterRef = useRef<THREE.Group>(null);
  const ropeRingInnerRef = useRef<THREE.Mesh>(null);
  const rmsRingRef = useRef<THREE.Mesh>(null);
  const routerGlowRef = useRef<THREE.MeshStandardMaterial>(null);
  const specPulseRef = useRef<THREE.Group>(null);

  const sampleVecA = useMemo(
    () => [0.28, -0.19, 0.31, -0.08, 0.24, -0.27, 0.14, 0.29],
    []
  );
  const sampleVecB = useMemo(
    () => [-0.15, 0.29, -0.24, 0.21, 0.16, -0.3, 0.25, -0.11],
    []
  );

  const isModern = variant === 'modern';
  const posActive = focusTier === 'all' || focusTier === 'pos';
  const normActive = focusTier === 'all' || focusTier === 'norm';
  const attnActive = focusTier === 'all' || focusTier === 'attn';
  const ffnActive = focusTier === 'all' || focusTier === 'ffn';
  const inferActive = focusTier === 'all' || focusTier === 'infer';

  useFrame(({ clock }) => {
    const t = clock.getElapsedTime();
    if (ropeRingOuterRef.current) {
      ropeRingOuterRef.current.rotation.y = t * (posActive ? 0.95 : 0.25);
    }
    if (ropeRingInnerRef.current) {
      ropeRingInnerRef.current.rotation.z = -t * (posActive ? 0.65 : 0.2);
    }
    if (rmsRingRef.current) {
      rmsRingRef.current.rotation.z = t * (normActive ? 0.5 : 0.12);
    }
    if (routerGlowRef.current) {
      routerGlowRef.current.emissiveIntensity = ffnActive
        ? 0.55 + Math.sin(t * 2.6) * 0.25
        : 0.08;
    }
    if (specPulseRef.current) {
      specPulseRef.current.position.y = 0.26 + Math.sin(t * 2.8) * 0.045;
    }
  });

  const qCount = 6;
  const kvCount = isModern ? 2 : 6;
  const qX = (i: number) => (i - (qCount - 1) / 2) * 0.28;
  const kvX = (g: number) => (isModern ? (g === 0 ? -0.44 : 0.44) : qX(g));

  // 4 MoE experts (indices 1 & 2 active Top-2, indices 0 & 3 sleeping)
  const expertX = [-0.66, -0.22, 0.22, 0.66];
  const activeExperts = new Set([1, 2]);

  const toggleTier = (tier: Exclude<FocusTier, 'all'>) => {
    onSelectTier(focusTier === tier ? 'all' : tier);
  };

  return (
    <group position={[xOffset, 0, 0]}>
      {/* Base Platform */}
      <mesh position={[0, -0.04, 0]}>
        <boxGeometry args={[2.2, 0.12, 1.48]} />
        <meshStandardMaterial
          color={isModern ? '#0d2534' : '#181b34'}
          roughness={0.4}
          metalness={0.35}
        />
      </mesh>
      <mesh position={[0, 0.025, 0.72]}>
        <boxGeometry args={[2.04, 0.03, 0.04]} />
        <meshStandardMaterial
          color={isModern ? '#34d399' : '#818cf8'}
          emissive={isModern ? '#34d399' : '#818cf8'}
          emissiveIntensity={0.65}
        />
      </mesh>

      {/* Top Architecture Header */}
      <Html position={[0, 5.18, 0]} center>
        <div
          className={`pointer-events-none select-none whitespace-nowrap rounded-md border px-2 py-0.5 text-[10px] font-mono font-bold tracking-tight shadow-md backdrop-blur-sm ${
            isModern
              ? 'border-emerald-400/50 bg-emerald-950/90 text-emerald-200'
              : 'border-indigo-400/50 bg-indigo-950/90 text-indigo-200'
          }`}
        >
          {isModern ? 'Modern LLM (Ch 6)' : 'GPT-2 (2019)'}
        </div>
      </Html>

      {/* ==================== TIER 1: POSITIONAL ENCODING (Abs PE vs RoPE) ==================== */}
      <group
        position={[0, TIER_Y.pos, 0]}
        onClick={(e) => {
          e.stopPropagation();
          toggleTier('pos');
        }}
      >
        <VectorPillar
          values={sampleVecA}
          position={[0, 0.04, 0]}
          height={0.68}
          width={0.26}
          depth={0.22}
          positiveColor={isModern ? CONCEPT_COLORS.embedding : CONCEPT_COLORS.attention}
          negativeColor={CONCEPT_COLORS.negative}
          dimFactor={posActive ? 1 : 0.25}
        />

        {isModern ? (
          /* RoPE: Dual rotating amber phase rings + orbiting phase dot */
          <group position={[0, 0.42, 0]}>
            <group ref={ropeRingOuterRef} rotation={[Math.PI / 7, 0, 0]}>
              <mesh rotation={[Math.PI / 2, 0, 0]}>
                <torusGeometry args={[0.48, 0.035, 14, 48]} />
                <meshStandardMaterial
                  color={CONCEPT_COLORS.positional}
                  emissive={CONCEPT_COLORS.positional}
                  emissiveIntensity={posActive ? 0.55 : 0.08}
                  transparent
                  opacity={posActive ? 1 : 0.25}
                />
              </mesh>
              <mesh position={[0.48, 0, 0]}>
                <sphereGeometry args={[0.07, 14, 14]} />
                <meshStandardMaterial
                  color="#fef08a"
                  emissive={CONCEPT_COLORS.positional}
                  emissiveIntensity={posActive ? 0.9 : 0.15}
                  transparent
                  opacity={posActive ? 1 : 0.25}
                />
              </mesh>
            </group>
            <mesh ref={ropeRingInnerRef} rotation={[Math.PI / 2.6, 0.3, 0]}>
              <torusGeometry args={[0.35, 0.024, 12, 40]} />
              <meshStandardMaterial
                color="#fcd34d"
                emissive={CONCEPT_COLORS.positional}
                emissiveIntensity={posActive ? 0.35 : 0.05}
                transparent
                opacity={posActive ? 0.85 : 0.2}
              />
            </mesh>
          </group>
        ) : (
          /* GPT-2 Abs PE: Static additive block stacked directly on embedding */
          <group position={[0, 0.8, 0]}>
            <mesh>
              <boxGeometry args={[0.88, 0.17, 0.44]} />
              <meshStandardMaterial
                color={CONCEPT_COLORS.positional}
                emissive={CONCEPT_COLORS.positional}
                emissiveIntensity={posActive ? 0.24 : 0.04}
                roughness={0.32}
                transparent
                opacity={posActive ? 1 : 0.25}
              />
            </mesh>
            <Line
              points={[
                new THREE.Vector3(0, -0.15, 0),
                new THREE.Vector3(0, -0.05, 0),
              ]}
              color={posActive ? CONCEPT_COLORS.positional : '#334155'}
              lineWidth={2}
            />
          </group>
        )}
      </group>

      {/* ==================== TIER 2: NORMALIZATION (LayerNorm vs RMSNorm) ==================== */}
      <TierShelf
        y={TIER_Y.norm - 0.08}
        width={2.04}
        depth={1.34}
        isModern={isModern}
        dimmed={!normActive}
      />

      <group
        position={[0, TIER_Y.norm, 0]}
        onClick={(e) => {
          e.stopPropagation();
          toggleTier('norm');
        }}
      >
        {isModern ? (
          /* RMSNorm: Single streamlined 1-pass cyan/emerald RMS ring */
          <group position={[0, 0.28, 0]}>
            <mesh ref={rmsRingRef} rotation={[Math.PI / 2, 0, 0]}>
              <torusGeometry args={[0.56, 0.055, 14, 48]} />
              <meshStandardMaterial
                color={CONCEPT_COLORS.token}
                emissive="#10b981"
                emissiveIntensity={normActive ? 0.55 : 0.06}
                roughness={0.25}
                transparent
                opacity={normActive ? 1 : 0.25}
              />
            </mesh>
            <mesh>
              <cylinderGeometry args={[0.38, 0.38, 0.09, 24]} />
              <meshStandardMaterial
                color="#0ea5e9"
                emissive="#38bdf8"
                emissiveIntensity={normActive ? 0.35 : 0.04}
                roughness={0.3}
                transparent
                opacity={normActive ? 0.85 : 0.2}
              />
            </mesh>
          </group>
        ) : (
          /* LayerNorm: 2 stacked slabs (Pass 1: Mean μ + Pass 2: Var σ & Bias β) */
          <group position={[0, 0.14, 0]}>
            {/* Pass 1: Mean μ slab */}
            <mesh position={[0, 0.02, 0]}>
              <boxGeometry args={[1.18, 0.12, 0.52]} />
              <meshStandardMaterial
                color="#64748b"
                emissive="#38bdf8"
                emissiveIntensity={normActive ? 0.22 : 0.03}
                roughness={0.35}
                transparent
                opacity={normActive ? 0.95 : 0.25}
              />
            </mesh>
            {/* Vertical sync dependency struts */}
            <mesh position={[-0.36, 0.17, 0]}>
              <cylinderGeometry args={[0.022, 0.022, 0.2, 8]} />
              <meshStandardMaterial
                color="#fb7185"
                emissive="#fb7185"
                emissiveIntensity={normActive ? 0.55 : 0.05}
                transparent
                opacity={normActive ? 0.9 : 0.2}
              />
            </mesh>
            <mesh position={[0.36, 0.17, 0]}>
              <cylinderGeometry args={[0.022, 0.022, 0.2, 8]} />
              <meshStandardMaterial
                color="#fb7185"
                emissive="#fb7185"
                emissiveIntensity={normActive ? 0.55 : 0.05}
                transparent
                opacity={normActive ? 0.9 : 0.2}
              />
            </mesh>
            {/* Pass 2: Variance σ + Bias β slab */}
            <mesh position={[0, 0.31, 0]}>
              <boxGeometry args={[1.18, 0.12, 0.52]} />
              <meshStandardMaterial
                color="#475569"
                emissive="#818cf8"
                emissiveIntensity={normActive ? 0.25 : 0.03}
                roughness={0.35}
                transparent
                opacity={normActive ? 0.95 : 0.25}
              />
            </mesh>
          </group>
        )}
      </group>

      {/* ==================== TIER 3: ATTENTION (Full MHA vs GQA + SWA) ==================== */}
      <TierShelf
        y={TIER_Y.attn - 0.08}
        width={2.04}
        depth={1.34}
        isModern={isModern}
        dimmed={!attnActive}
      />

      <group
        position={[0, TIER_Y.attn, 0]}
        onClick={(e) => {
          e.stopPropagation();
          toggleTier('attn');
        }}
      >
        {/* Top Row: 6 Query Heads (both architectures) */}
        {Array.from({ length: qCount }).map((_, i) => {
          const x = qX(i);
          const targetKvIdx = isModern ? Math.floor(i / 3) : i;
          const targetKvX = kvX(targetKvIdx);

          return (
            <group key={`q-${i}`}>
              <mesh position={[x, 0.66, -0.26]}>
                <boxGeometry args={[0.16, 0.3, 0.22]} />
                <meshStandardMaterial
                  color={CONCEPT_COLORS.query}
                  emissive={CONCEPT_COLORS.query}
                  emissiveIntensity={attnActive ? 0.3 : 0.04}
                  roughness={0.28}
                  transparent
                  opacity={attnActive ? 1 : 0.25}
                />
              </mesh>

              {/* Q -> KV routing lines (1:1 parallel for MHA vs 3:1 converging for GQA) */}
              <Line
                points={[
                  new THREE.Vector3(x, 0.5, -0.22),
                  new THREE.Vector3(targetKvX, 0.3, 0.22),
                ]}
                color={
                  attnActive
                    ? isModern
                      ? CONCEPT_COLORS.key
                      : '#818cf8'
                    : '#1e293b'
                }
                lineWidth={attnActive ? (isModern ? 1.9 : 1.3) : 0.8}
              />
            </group>
          );
        })}

        {/* Bottom Row: 6 separate KV blocks (MHA) vs 2 shared KV blocks (GQA) + SWA window rail */}
        {Array.from({ length: kvCount }).map((_, g) => {
          const x = kvX(g);
          const width = isModern ? 0.64 : 0.16;

          return (
            <mesh key={`kv-${g}`} position={[x, 0.17, 0.26]}>
              <boxGeometry args={[width, 0.28, 0.26]} />
              <meshStandardMaterial
                color={CONCEPT_COLORS.key}
                emissive={CONCEPT_COLORS.key}
                emissiveIntensity={attnActive ? (isModern ? 0.42 : 0.2) : 0.03}
                roughness={0.25}
                transparent
                opacity={attnActive ? 1 : 0.25}
              />
            </mesh>
          );
        })}

        {/* SWA local-window indicator bar on Modern LLM */}
        {isModern && (
          <mesh position={[0, 0.04, 0.5]}>
            <boxGeometry args={[1.1, 0.045, 0.08]} />
            <meshStandardMaterial
              color={CONCEPT_COLORS.positional}
              emissive={CONCEPT_COLORS.positional}
              emissiveIntensity={attnActive ? 0.65 : 0.06}
              transparent
              opacity={attnActive ? 0.95 : 0.2}
            />
          </mesh>
        )}
      </group>

      {/* ==================== TIER 4: FFN (Dense GELU vs Sparse SwiGLU MoE) ==================== */}
      <TierShelf
        y={TIER_Y.ffn - 0.08}
        width={2.04}
        depth={1.34}
        isModern={isModern}
        dimmed={!ffnActive}
      />

      <group
        position={[0, TIER_Y.ffn, 0]}
        onClick={(e) => {
          e.stopPropagation();
          toggleTier('ffn');
        }}
      >
        {isModern ? (
          /* Sparse SwiGLU MoE: Router prism dispatching to Top-2 active SwiGLU experts (2 active + 2 dimmed) */
          <group>
            {/* Router prism at bottom center */}
            <mesh position={[0, 0.14, 0.26]} rotation={[0, Math.PI / 4, 0]}>
              <octahedronGeometry args={[0.14, 0]} />
              <meshStandardMaterial
                ref={routerGlowRef}
                color={CONCEPT_COLORS.positional}
                emissive={CONCEPT_COLORS.gate}
                emissiveIntensity={0.55}
                roughness={0.25}
                transparent
                opacity={ffnActive ? 1 : 0.25}
              />
            </mesh>

            {/* 4 Parallel Experts (Top-2 active with dual Pink Up + Orange Gate SwiGLU twin bars) */}
            {expertX.map((ex, idx) => {
              const isSelectedExpert = activeExperts.has(idx);
              return (
                <group key={`exp-${idx}`} position={[ex, 0.56, -0.1]}>
                  {/* Routing line from router */}
                  <Line
                    points={[
                      new THREE.Vector3(-ex, -0.42, 0.36),
                      new THREE.Vector3(0, -0.22, 0),
                    ]}
                    color={
                      ffnActive
                        ? isSelectedExpert
                          ? CONCEPT_COLORS.gate
                          : '#334155'
                        : '#1e293b'
                    }
                    lineWidth={isSelectedExpert && ffnActive ? 1.8 : 0.8}
                  />

                  {isSelectedExpert ? (
                    /* Active SwiGLU Expert: Dual Up (pink) + Gate (orange) + Merge cap */
                    <group>
                      <mesh position={[-0.075, 0.04, 0]}>
                        <boxGeometry args={[0.11, 0.48, 0.24]} />
                        <meshStandardMaterial
                          color={CONCEPT_COLORS.ffn}
                          emissive={CONCEPT_COLORS.ffn}
                          emissiveIntensity={ffnActive ? 0.45 : 0.05}
                          roughness={0.25}
                          transparent
                          opacity={ffnActive ? 1 : 0.25}
                        />
                      </mesh>
                      <mesh position={[0.075, 0.04, 0]}>
                        <boxGeometry args={[0.11, 0.48, 0.24]} />
                        <meshStandardMaterial
                          color={CONCEPT_COLORS.gate}
                          emissive={CONCEPT_COLORS.gate}
                          emissiveIntensity={ffnActive ? 0.5 : 0.05}
                          roughness={0.25}
                          transparent
                          opacity={ffnActive ? 1 : 0.25}
                        />
                      </mesh>
                      <mesh position={[0, 0.33, 0]}>
                        <boxGeometry args={[0.28, 0.08, 0.28]} />
                        <meshStandardMaterial
                          color="#f472b6"
                          emissive="#fb923c"
                          emissiveIntensity={ffnActive ? 0.55 : 0.05}
                          transparent
                          opacity={ffnActive ? 1 : 0.25}
                        />
                      </mesh>
                    </group>
                  ) : (
                    /* Inactive/Sleeping Expert */
                    <mesh position={[0, 0.04, 0]}>
                      <boxGeometry args={[0.24, 0.46, 0.22]} />
                      <meshStandardMaterial
                        color="#1e293b"
                        roughness={0.5}
                        transparent
                        opacity={ffnActive ? 0.42 : 0.14}
                      />
                    </mesh>
                  )}
                </group>
              );
            })}
          </group>
        ) : (
          /* GPT-2 Dense GELU: Single monolithic dense FFN pillar */
          <group>
            <VectorPillar
              values={sampleVecB}
              position={[0, 0.04, 0]}
              height={0.74}
              width={0.34}
              depth={0.24}
              positiveColor={CONCEPT_COLORS.ffn}
              negativeColor={CONCEPT_COLORS.negative}
              dimFactor={ffnActive ? 1 : 0.25}
            />
            <mesh position={[0, 0.86, 0]}>
              <boxGeometry args={[0.66, 0.12, 0.3]} />
              <meshStandardMaterial
                color={CONCEPT_COLORS.ffn}
                emissive={CONCEPT_COLORS.ffn}
                emissiveIntensity={ffnActive ? 0.24 : 0.04}
                roughness={0.35}
                transparent
                opacity={ffnActive ? 1 : 0.25}
              />
            </mesh>
          </group>
        )}
      </group>

      {/* ==================== TIER 5: INFERENCE (1-Token Loop vs KV Cache + Speculative) ==================== */}
      <TierShelf
        y={TIER_Y.infer - 0.08}
        width={2.04}
        depth={1.34}
        isModern={isModern}
        dimmed={!inferActive}
      />

      <group
        position={[0, TIER_Y.infer, 0]}
        onClick={(e) => {
          e.stopPropagation();
          toggleTier('infer');
        }}
      >
        {isModern ? (
          /* KV Cache Bank (left) + 3 Parallel Speculative Draft/Verified Tokens (right) */
          <group>
            {/* Stacked KV Cache slices */}
            {[0, 1, 2].map((row) => (
              <mesh key={`kvc-${row}`} position={[-0.56, 0.12 + row * 0.16, 0]}>
                <boxGeometry args={[0.52, 0.1, 0.42]} />
                <meshStandardMaterial
                  color={CONCEPT_COLORS.kvCache}
                  emissive={CONCEPT_COLORS.kvCache}
                  emissiveIntensity={inferActive ? 0.38 : 0.04}
                  roughness={0.25}
                  transparent
                  opacity={inferActive ? 0.92 : 0.22}
                />
              </mesh>
            ))}

            {/* 3 Parallel Speculative Tokens verified in 1 pass */}
            <group ref={specPulseRef} position={[0.36, 0.26, 0]}>
              {[-0.3, 0, 0.3].map((dx, i) => (
                <mesh key={`spec-${i}`} position={[dx, 0, 0]}>
                  <boxGeometry args={[0.2, 0.26, 0.24]} />
                  <meshStandardMaterial
                    color={CONCEPT_COLORS.accepted}
                    emissive={CONCEPT_COLORS.accepted}
                    emissiveIntensity={inferActive ? 0.55 : 0.05}
                    roughness={0.22}
                    transparent
                    opacity={inferActive ? 1 : 0.25}
                  />
                </mesh>
              ))}
              {/* Parallel verification bar tying all 3 draft tokens together */}
              <mesh position={[0, 0.22, 0]}>
                <boxGeometry args={[0.88, 0.055, 0.12]} />
                <meshStandardMaterial
                  color="#bbf7d0"
                  emissive={CONCEPT_COLORS.accepted}
                  emissiveIntensity={inferActive ? 0.8 : 0.08}
                  transparent
                  opacity={inferActive ? 0.95 : 0.2}
                />
              </mesh>
            </group>
          </group>
        ) : (
          /* GPT-2 Naive 1-Token Autoregressive Step */
          <group position={[0, 0.26, 0]}>
            <mesh>
              <boxGeometry args={[0.28, 0.28, 0.28]} />
              <meshStandardMaterial
                color={CONCEPT_COLORS.attention}
                emissive={CONCEPT_COLORS.attention}
                emissiveIntensity={inferActive ? 0.3 : 0.04}
                roughness={0.3}
                transparent
                opacity={inferActive ? 0.95 : 0.25}
              />
            </mesh>
            {/* Ghosted recomputed past slots */}
            {[-0.52, -0.28].map((dx, i) => (
              <mesh key={`recomp-${i}`} position={[dx, -0.04, 0]}>
                <boxGeometry args={[0.16, 0.18, 0.2]} />
                <meshStandardMaterial
                  color="#334155"
                  roughness={0.5}
                  transparent
                  opacity={inferActive ? 0.45 : 0.15}
                />
              </mesh>
            ))}
          </group>
        )}
      </group>
    </group>
  );
}

function CenterEvolutionArrow({
  y,
  label,
  accent,
  active,
  onClick,
}: {
  y: number;
  label: string;
  accent: string;
  active: boolean;
  onClick: () => void;
}) {
  return (
    <group position={[0, y, 0]}>
      <mesh position={[-0.08, 0, 0]} rotation={[0, 0, -Math.PI / 2]}>
        <cylinderGeometry args={[0.02, 0.02, 0.64, 10]} />
        <meshStandardMaterial
          color={active ? accent : '#334155'}
          emissive={active ? accent : '#000000'}
          emissiveIntensity={active ? 0.65 : 0}
          transparent
          opacity={active ? 1 : 0.35}
        />
      </mesh>
      <mesh position={[0.29, 0, 0]} rotation={[0, 0, -Math.PI / 2]}>
        <coneGeometry args={[0.078, 0.19, 14]} />
        <meshStandardMaterial
          color={active ? accent : '#334155'}
          emissive={active ? accent : '#000000'}
          emissiveIntensity={active ? 0.65 : 0}
          transparent
          opacity={active ? 1 : 0.35}
        />
      </mesh>
      <Html position={[0, 0.24, 0]} center>
        <button
          type="button"
          onClick={onClick}
          className={`whitespace-nowrap rounded px-1.5 py-0.5 text-[9px] font-mono font-semibold tracking-tight transition-colors ${
            active
              ? 'border border-slate-600/80 bg-slate-900/90 text-slate-200 hover:border-slate-400'
              : 'border border-slate-800/70 bg-slate-950/75 text-slate-500 hover:text-slate-300'
          }`}
        >
          {label}
        </button>
      </Html>
    </group>
  );
}

/**
 * Interactive 3D comparison preview for the Landing Page Hero section.
 * Compares a GPT-2 (2019) Transformer against the full Chapter 6 Modern LLM blueprint
 * vertically across Position (RoPE), Normalization (RMSNorm), Attention (GQA + SWA),
 * FFN (SwiGLU + Sparse MoE), and Inference (KV Cache + Speculative Decoding).
 */
export function HeroEvolutionPreview() {
  const [focusTier, setFocusTier] = useState<FocusTier>('all');
  const activeMeta = TIER_META[focusTier];

  return (
    <div className="relative h-[400px] sm:h-[460px] w-full overflow-hidden rounded-2xl border border-slate-800/90 bg-[#060913] shadow-2xl">
      <Canvas camera={{ position: [1.0, 3.1, 10.8], fov: 36, near: 0.1, far: 100 }} dpr={[1, 2]}>
        <color attach="background" args={[CONCEPT_COLORS.canvasBg]} />
        <fog attach="fog" args={[CONCEPT_COLORS.canvasBg, 16, 38]} />

        <ambientLight intensity={0.85} />
        <directionalLight position={[6, 12, 8]} intensity={1.3} color="#f8fafc" />
        <pointLight position={[-5, 6, 4]} intensity={0.9} color="#818cf8" />
        <pointLight position={[5, 6, 4]} intensity={0.9} color="#34d399" />

        <Grid
          position={[0, -0.11, 0]}
          args={[24, 24]}
          cellSize={0.75}
          cellThickness={0.45}
          cellColor="#0f172a"
          sectionSize={3}
          sectionThickness={0.9}
          sectionColor="#1e293b"
          fadeDistance={18}
          fadeStrength={1.2}
        />

        <ArchitectureStack
          xOffset={-1.82}
          variant="gpt2"
          focusTier={focusTier}
          onSelectTier={setFocusTier}
        />
        <ArchitectureStack
          xOffset={1.82}
          variant="modern"
          focusTier={focusTier}
          onSelectTier={setFocusTier}
        />

        {/* Center Tier Evolution Arrows (All 5 Chapter 6 Blueprint Stages) */}
        <CenterEvolutionArrow
          y={TIER_Y.pos + 0.44}
          label="Pos"
          accent={CONCEPT_COLORS.positional}
          active={focusTier === 'all' || focusTier === 'pos'}
          onClick={() => setFocusTier((cur) => (cur === 'pos' ? 'all' : 'pos'))}
        />
        <CenterEvolutionArrow
          y={TIER_Y.norm + 0.28}
          label="Norm"
          accent={CONCEPT_COLORS.token}
          active={focusTier === 'all' || focusTier === 'norm'}
          onClick={() => setFocusTier((cur) => (cur === 'norm' ? 'all' : 'norm'))}
        />
        <CenterEvolutionArrow
          y={TIER_Y.attn + 0.42}
          label="Attn"
          accent={CONCEPT_COLORS.key}
          active={focusTier === 'all' || focusTier === 'attn'}
          onClick={() => setFocusTier((cur) => (cur === 'attn' ? 'all' : 'attn'))}
        />
        <CenterEvolutionArrow
          y={TIER_Y.ffn + 0.52}
          label="MoE"
          accent={CONCEPT_COLORS.ffn}
          active={focusTier === 'all' || focusTier === 'ffn'}
          onClick={() => setFocusTier((cur) => (cur === 'ffn' ? 'all' : 'ffn'))}
        />
        <CenterEvolutionArrow
          y={TIER_Y.infer + 0.3}
          label="Decode"
          accent={CONCEPT_COLORS.residual}
          active={focusTier === 'all' || focusTier === 'infer'}
          onClick={() => setFocusTier((cur) => (cur === 'infer' ? 'all' : 'infer'))}
        />

        <ChapterOrbitControls
          target={[0, 2.55, 0]}
          fitBounds={{ width: 6.3, height: 6.25, elevation: 0.14, azimuth: 0.14, padding: 1.15 }}
          autoRotate={false}
          minPolarAngle={Math.PI / 4.2}
          maxPolarAngle={Math.PI / 2.05}
        />
      </Canvas>

      {/* Top Interactive Layer Focus Bar */}
      <div className="absolute inset-x-0 top-0 flex items-center justify-between gap-2 bg-gradient-to-b from-[#060913]/95 via-[#060913]/75 to-transparent px-3 pt-2.5 pb-4">
        <div className="flex flex-wrap items-center gap-1">
          {(['all', 'pos', 'norm', 'attn', 'ffn', 'infer'] as FocusTier[]).map((tier) => {
            const isSelected = focusTier === tier;
            return (
              <button
                key={tier}
                type="button"
                onClick={() => setFocusTier(tier)}
                className={`rounded-md border px-2 py-0.5 text-[10px] font-mono font-semibold transition-all ${
                  isSelected
                    ? 'border-sky-400/60 bg-sky-500/20 text-sky-200 shadow-sm'
                    : 'border-slate-800 bg-slate-950/80 text-slate-400 hover:border-slate-700 hover:text-slate-200'
                }`}
              >
                {TIER_META[tier].tab}
              </button>
            );
          })}
        </div>
        <span className="hidden xl:inline text-[10px] font-mono text-slate-500">
          Right-drag: Rotate · Scroll: Zoom
        </span>
      </div>

      {/* Bottom Caption & Compact Legend */}
      <div className="pointer-events-none absolute inset-x-0 bottom-0 space-y-1.5 bg-gradient-to-t from-[#060913] via-[#060913]/92 to-transparent px-3.5 pt-5 pb-2.5">
        <div className="flex items-center gap-2 text-[11px] font-medium text-slate-200">
          <span
            className="h-2 w-2 shrink-0 rounded-full"
            style={{ backgroundColor: activeMeta.accent }}
          />
          <span className="truncate">{activeMeta.caption}</span>
        </div>
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[10px] font-mono text-slate-400">
          <span className="inline-flex items-center gap-1">
            <span className="h-1.5 w-1.5 rounded-full bg-[#fbbf24]" /> RoPE / SWA
          </span>
          <span className="inline-flex items-center gap-1">
            <span className="h-1.5 w-1.5 rounded-full bg-[#38bdf8]" /> RMSNorm
          </span>
          <span className="inline-flex items-center gap-1">
            <span className="h-1.5 w-1.5 rounded-full bg-[#a78bfa]" /> Q
          </span>
          <span className="inline-flex items-center gap-1">
            <span className="h-1.5 w-1.5 rounded-full bg-[#22d3ee]" /> GQA / KV Cache
          </span>
          <span className="inline-flex items-center gap-1">
            <span className="h-1.5 w-1.5 rounded-full bg-[#f472b6]" /> SwiGLU
          </span>
          <span className="inline-flex items-center gap-1">
            <span className="h-1.5 w-1.5 rounded-full bg-[#fb923c]" /> MoE Gate
          </span>
          <span className="inline-flex items-center gap-1">
            <span className="h-1.5 w-1.5 rounded-full bg-[#4ade80]" /> Spec Decode
          </span>
        </div>
      </div>
    </div>
  );
}
