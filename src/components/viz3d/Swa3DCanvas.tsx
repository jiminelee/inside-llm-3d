import { useMemo } from 'react';
import { Canvas } from '@react-three/fiber';
import { Grid, Html, Line } from '@react-three/drei';
import * as THREE from 'three';
import { isAllowedInWindow } from '../../engine/swa';
import { CanvasControlHint, ChapterOrbitControls } from './ChapterOrbitControls';
import { CONCEPT_COLORS } from './colorTokens';

interface Swa3DCanvasProps {
  tokens: string[];
  weights: number[][]; // [N][N]
  windowSize: number;
  mode: 'full' | 'sliding-window';
  selectedQueryIdx: number;
  onSelectQuery: (idx: number) => void;
}

/**
 * 3D Attention Arc & Rolling Window visualization:
 * Shows all tokens along X, real attention arcs from selected Query token `q` to past tokens,
 * and (in SWA mode) a glowing amber 3D Sliding Window frame around [q - W + 1 .. q].
 */
export function Swa3DCanvas({
  tokens,
  weights,
  windowSize,
  mode,
  selectedQueryIdx,
  onSelectQuery,
}: Swa3DCanvasProps) {
  const n = tokens.length;
  const safeQ = Math.min(selectedQueryIdx, Math.max(0, n - 1));
  const effectiveW = mode === 'full' ? n : Math.max(1, windowSize);
  const spacing = 0.76;
  const xOf = (idx: number) => (idx - (n - 1) / 2) * spacing;

  const winStart = Math.max(0, safeQ - effectiveW + 1);
  const winEnd = safeQ;
  const winCenterX = (xOf(winStart) + xOf(winEnd)) / 2;
  const winWidth = (winEnd - winStart + 1) * spacing + 0.12;

  const arcs = useMemo(() => {
    const row = weights[safeQ] ?? [];
    const list: Array<{
      kIdx: number;
      weight: number;
      points: THREE.Vector3[];
    }> = [];

    for (let k = 0; k <= safeQ; k++) {
      if (!isAllowedInWindow(safeQ, k, effectiveW)) continue;
      const w = row[k] ?? 0;
      if (w < 0.015 && k !== safeQ) continue;
      const x1 = xOf(safeQ);
      const x2 = xOf(k);
      const dist = Math.abs(x1 - x2);
      const peakY = 0.75 + Math.min(2.2, dist * 0.36 + w * 0.9);
      const curve = new THREE.QuadraticBezierCurve3(
        new THREE.Vector3(x1, 0.48, 0),
        new THREE.Vector3((x1 + x2) / 2, peakY, 0),
        new THREE.Vector3(x2, 0.48, 0)
      );
      list.push({ kIdx: k, weight: w, points: curve.getPoints(20) });
    }
    return list;
  }, [weights, safeQ, effectiveW, n]);

  const totalWidth = Math.max(4, n * spacing + 0.8);

  return (
    <div className="relative h-[300px] w-full overflow-hidden rounded-xl border border-slate-800 bg-[#060913]">
      <Canvas camera={{ position: [0, 2.8, 11.0], fov: 38 }} dpr={[1, 2]}>
        <color attach="background" args={[CONCEPT_COLORS.canvasBg]} />
        <ambientLight intensity={0.85} />
        <directionalLight position={[6, 12, 8]} intensity={1.2} />
        <pointLight
          position={[0, 4, 4]}
          intensity={0.9}
          color={mode === 'sliding-window' ? CONCEPT_COLORS.positional : CONCEPT_COLORS.token}
        />

        <Grid
          position={[0, -0.15, 0]}
          args={[24, 24]}
          cellSize={0.85}
          cellThickness={0.45}
          cellColor="#0f172a"
          sectionSize={3.4}
          sectionThickness={0.9}
          sectionColor="#1e293b"
          fadeDistance={18}
        />

        {/* Sliding Window 3D Frame (SWA mode only) */}
        {mode === 'sliding-window' && (
          <group position={[winCenterX, 0.22, 0]}>
            <mesh position={[0, -0.26, 0]}>
              <boxGeometry args={[winWidth, 0.07, 1.05]} />
              <meshStandardMaterial
                color="#3b2608"
                emissive={CONCEPT_COLORS.positional}
                emissiveIntensity={0.28}
              />
            </mesh>
            <mesh position={[0, 0.25, 0]}>
              <boxGeometry args={[winWidth, 0.95, 0.95]} />
              <meshStandardMaterial
                color={CONCEPT_COLORS.positional}
                transparent
                opacity={0.09}
                depthWrite={false}
              />
            </mesh>
            <Html position={[0, -0.45, 0.65]} center>
              <div className="pointer-events-none whitespace-nowrap rounded-full border border-amber-400/55 bg-amber-950/95 px-2.5 py-0.5 text-[9.5px] font-mono font-bold text-amber-200">
                Active Window (W = {effectiveW})
              </div>
            </Html>
          </group>
        )}

        {/* Token Blocks along X */}
        {tokens.map((tok, idx) => {
          const x = xOf(idx);
          const isQuery = idx === safeQ;
          const isFuture = idx > safeQ;
          const allowed = isAllowedInWindow(safeQ, idx, effectiveW);
          const clipped = !isFuture && !allowed;
          const weight = weights[safeQ]?.[idx] ?? 0;

          const color = isQuery
            ? CONCEPT_COLORS.query
            : allowed
              ? mode === 'sliding-window'
                ? CONCEPT_COLORS.positional
                : CONCEPT_COLORS.key
              : clipped
                ? '#4c1d2c'
                : '#1e293b';

          const barHeight = isQuery ? 0.62 : allowed ? 0.34 + weight * 0.9 : 0.22;

          return (
            <group
              key={`swa-tok-${idx}`}
              position={[x, 0, 0]}
              onClick={(e) => {
                e.stopPropagation();
                onSelectQuery(idx);
              }}
            >
              <mesh position={[0, barHeight / 2, 0]}>
                <boxGeometry args={[0.48, barHeight, 0.44]} />
                <meshStandardMaterial
                  color={color}
                  emissive={isQuery ? CONCEPT_COLORS.query : allowed ? color : '#000000'}
                  emissiveIntensity={isQuery ? 0.35 : allowed ? 0.15 + weight * 0.45 : 0}
                  roughness={0.32}
                />
              </mesh>
              <Html position={[0, -0.22, 0.42]} center>
                <div
                  className={`pointer-events-none whitespace-nowrap font-mono text-[9px] ${
                    isQuery
                      ? 'text-violet-300 font-bold'
                      : allowed
                        ? 'text-slate-200'
                        : clipped
                          ? 'text-rose-400/75 line-through'
                          : 'text-slate-600'
                  }`}
                >
                  {tok.slice(0, 6)}
                </div>
              </Html>
            </group>
          );
        })}

        {/* Attention Arcs */}
        {arcs.map((arc) => (
          <Line
            key={`arc-${arc.kIdx}`}
            points={arc.points}
            color={mode === 'sliding-window' ? CONCEPT_COLORS.positional : CONCEPT_COLORS.token}
            lineWidth={1.2 + arc.weight * 4.5}
            transparent
            opacity={Math.min(1, 0.25 + arc.weight * 1.4)}
          />
        ))}

        <ChapterOrbitControls
          target={[0, 1.05, 0]}
          fitBounds={{ width: totalWidth, height: 3.6, elevation: 0.2, padding: 1.05 }}
        />
      </Canvas>
      <CanvasControlHint />
    </div>
  );
}
