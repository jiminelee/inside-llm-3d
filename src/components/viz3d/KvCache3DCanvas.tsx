import { useEffect, useRef } from 'react';
import { Canvas, useFrame } from '@react-three/fiber';
import { Edges, Grid, Html, Line } from '@react-three/drei';
import * as THREE from 'three';
import { CanvasControlHint, ChapterOrbitControls } from './ChapterOrbitControls';
import { CONCEPT_COLORS } from './colorTokens';

interface KvCache3DCanvasProps {
  tokens: string[];
  mode: 'no-cache' | 'with-cache';
  isPrefillStep: boolean;
  stepTrigger: number; // increments each time the decode step changes to fire a compute pulse
}

function AnimatedTokenColumn({
  x,
  tok,
  idx,
  n,
  xNewest,
  mode,
  isCached,
  isNew,
  stepTrigger,
}: {
  x: number;
  tok: string;
  idx: number;
  n: number;
  xNewest: number;
  mode: 'no-cache' | 'with-cache';
  isCached: boolean;
  isNew: boolean;
  stepTrigger: number;
}) {
  const groupRef = useRef<THREE.Group>(null);
  const pulseRef = useRef(1.0);

  // Fire a crisp compute-pulse animation on every step change for tokens that are ACTUALLY computed
  useEffect(() => {
    if (!isCached) {
      pulseRef.current = 1.0;
    }
  }, [stepTrigger, isCached, n]);

  useFrame((_, delta) => {
    const g = groupRef.current;
    if (!g) return;

    if (isCached) {
      // Cached tokens stay completely STILL / FROZEN inside the cyan vault!
      g.position.y = 0;
      g.scale.y = 1;
      return;
    }

    if (pulseRef.current > 0.001) {
      pulseRef.current = Math.max(0, pulseRef.current - Math.min(delta, 0.05) * 1.65);
    }
    // Staggered wave across recomputed tokens so the user sees ALL tokens recomputing!
    const phase = Math.max(0, Math.min(1, pulseRef.current * 1.4 - (idx / Math.max(1, n)) * 0.35));
    const lift = Math.sin(phase * Math.PI) * 0.42;
    g.position.y = lift;
    g.scale.y = 1 + lift * 0.35;
  });

  const kvColor =
    mode === 'no-cache'
      ? '#fb7185'
      : isCached
        ? '#0e7490'
        : CONCEPT_COLORS.positional;

  const kvEmissive =
    mode === 'no-cache'
      ? '#e11d48'
      : isCached
        ? '#083344'
        : '#f59e0b';

  return (
    <group position={[x, 0, 0]}>
      <group ref={groupRef}>
        {/* Q block (back row: computed for ALL tokens in no-cache/prefill, ONLY newest token in cached decode) */}
        {!isCached && (
          <mesh position={[0, 0.55, -0.85]}>
            <boxGeometry args={[0.42, 0.85, 0.36]} />
            <meshStandardMaterial
              color={mode === 'no-cache' ? '#fb7185' : CONCEPT_COLORS.query}
              emissive={mode === 'no-cache' ? '#e11d48' : CONCEPT_COLORS.query}
              emissiveIntensity={0.5}
              roughness={0.28}
            />
          </mesh>
        )}

        {/* K block (middle row) */}
        <mesh position={[0, 0.45, 0.1]}>
          <boxGeometry args={[0.46, 0.72, 0.4]} />
          <meshStandardMaterial
            color={kvColor}
            emissive={kvEmissive}
            emissiveIntensity={isCached ? 0.18 : 0.52}
            roughness={isCached ? 0.55 : 0.25}
          />
          {isCached && <Edges color="#22d3ee" threshold={15} />}
        </mesh>

        {/* V block (front row) */}
        <mesh position={[0, 0.45, 0.82]}>
          <boxGeometry args={[0.46, 0.72, 0.4]} />
          <meshStandardMaterial
            color={isCached ? '#0f766e' : kvColor}
            emissive={kvEmissive}
            emissiveIntensity={isCached ? 0.16 : 0.48}
            roughness={isCached ? 0.55 : 0.25}
          />
          {isCached && <Edges color="#34d399" threshold={15} />}
        </mesh>
      </group>

      {/* Attention read beam from newest Q to frozen cached K */}
      {mode === 'with-cache' && isCached && (
        <Line
          points={[
            new THREE.Vector3(xNewest - x, 0.7, -0.7),
            new THREE.Vector3(0, 0.72, 0.1),
          ]}
          color="#67e8f9"
          lineWidth={1.3}
          transparent
          opacity={0.5}
        />
      )}

      {/* Token label */}
      <Html position={[0, -0.22, 1.28]} center>
        <div
          className={`pointer-events-none whitespace-nowrap font-mono text-[9px] ${
            isNew
              ? 'text-amber-300 font-bold'
              : isCached
                ? 'text-cyan-300/80'
                : 'text-rose-300'
          }`}
        >
          {tok.slice(0, 6)}
        </div>
      </Html>
    </group>
  );
}

/**
 * 3D Tensor Reuse vs. Recomputation Visualizer:
 * - No-Cache: Every step triggers a glowing red recompute wave lifting ALL N tokens!
 * - With-Cache: Prior tokens sit FROZEN inside a Cyan Glass Cache Vault,
 *   while ONLY the 1 newest token on the right pulses and snaps in!
 */
export function KvCache3DCanvas({
  tokens,
  mode,
  isPrefillStep,
  stepTrigger,
}: KvCache3DCanvasProps) {
  const n = tokens.length;
  const spacing = 0.78;
  const xOf = (i: number) => (i - (n - 1) / 2) * spacing;
  const sceneWidth = Math.max(5.5, n * spacing + 1.2);
  const newestIdx = n - 1;
  const xNewest = xOf(newestIdx);

  return (
    <div className="relative h-[320px] w-full overflow-hidden rounded-xl border border-slate-800 bg-[#060913]">
      <Canvas camera={{ position: [3.2, 4.2, 9.6], fov: 38 }} dpr={[1, 2]}>
        <color attach="background" args={[CONCEPT_COLORS.canvasBg]} />
        <ambientLight intensity={0.85} />
        <directionalLight position={[6, 12, 8]} intensity={1.25} />
        <pointLight
          position={[0, 4, 4]}
          intensity={0.95}
          color={mode === 'with-cache' ? CONCEPT_COLORS.kvCache : CONCEPT_COLORS.negative}
        />

        <Grid
          position={[0, -0.15, 0]}
          args={[24, 24]}
          cellSize={0.78}
          cellThickness={0.45}
          cellColor="#0f172a"
          sectionSize={3.12}
          sectionThickness={0.9}
          sectionColor="#1e293b"
          fadeDistance={18}
        />

        {/* Red Compute Platform spanning ALL N tokens in No-Cache mode */}
        {mode === 'no-cache' && (
          <mesh position={[0, -0.09, 0]}>
            <boxGeometry args={[n * spacing + 0.14, 0.08, 2.25]} />
            <meshStandardMaterial
              color="#4c0519"
              emissive="#e11d48"
              emissiveIntensity={0.35}
            />
          </mesh>
        )}

        {/* Frozen Cyan Glass Vault enclosing cached K/V tokens in With-Cache decode steps */}
        {mode === 'with-cache' && !isPrefillStep && n > 1 && (
          <mesh position={[(xOf(0) + xOf(n - 2)) / 2, 0.42, 0.46]}>
            <boxGeometry args={[(n - 1) * spacing + 0.16, 1.05, 1.48]} />
            <meshStandardMaterial
              color="#06b6d4"
              transparent
              opacity={0.12}
              depthWrite={false}
            />
            <Edges color="#22d3ee" threshold={15} />
          </mesh>
        )}

        {/* Amber spotlight pedestal under ONLY the 1 new token in With-Cache decode steps */}
        {mode === 'with-cache' && !isPrefillStep && (
          <mesh position={[xNewest, -0.09, 0]}>
            <boxGeometry args={[0.74, 0.08, 2.25]} />
            <meshStandardMaterial
              color="#451a03"
              emissive="#f59e0b"
              emissiveIntensity={0.45}
            />
          </mesh>
        )}

        {/* Per-token columns */}
        {tokens.map((tok, idx) => {
          const isCached = mode === 'with-cache' && !isPrefillStep && idx < newestIdx;
          return (
            <AnimatedTokenColumn
              key={`kv-tok-${idx}`}
              x={xOf(idx)}
              tok={tok}
              idx={idx}
              n={n}
              xNewest={xNewest}
              mode={mode}
              isCached={isCached}
              isNew={idx === newestIdx}
              stepTrigger={stepTrigger}
            />
          );
        })}

        <ChapterOrbitControls
          target={[0, 0.5, 0.1]}
          fitBounds={{
            width: sceneWidth,
            height: 3.6,
            elevation: 0.58,
            azimuth: 0.35,
            padding: 1.15,
          }}
        />
      </Canvas>

      {/* Clean Corner Status Overlay (never overlaps 3D models) */}
      <div className="pointer-events-none absolute top-2.5 left-2.5 flex flex-wrap items-center gap-1.5 text-[10px] font-mono">
        {mode === 'no-cache' ? (
          <span className="rounded-md border border-rose-500/55 bg-rose-950/90 px-2 py-0.5 text-rose-200 font-bold">
            ↻ Recomputing ALL {n} tokens
          </span>
        ) : isPrefillStep ? (
          <span className="rounded-md border border-amber-500/55 bg-amber-950/90 px-2 py-0.5 text-amber-200 font-bold">
            ⚡ Prefill: computing &amp; caching {n} tokens
          </span>
        ) : (
          <>
            <span className="rounded-md border border-cyan-500/55 bg-cyan-950/90 px-2 py-0.5 text-cyan-200 font-bold">
              ❄ Frozen Cache: {n - 1} reused
            </span>
            <span className="rounded-md border border-amber-500/55 bg-amber-950/90 px-2 py-0.5 text-amber-200 font-bold">
              ⚡ +1 new computed
            </span>
          </>
        )}
      </div>
      <CanvasControlHint />
    </div>
  );
}
