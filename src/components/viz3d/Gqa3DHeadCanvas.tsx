import { useMemo } from 'react';
import { Canvas } from '@react-three/fiber';
import { Grid, Html, Line } from '@react-three/drei';
import * as THREE from 'three';
import { buildHeadMapping, getAttentionVariantLabel } from '../../engine/gqa';
import { CanvasControlHint, ChapterOrbitControls } from './ChapterOrbitControls';
import { CONCEPT_COLORS } from './colorTokens';

interface Gqa3DHeadCanvasProps {
  nQueryHeads: number;
  nKvHeads: number;
  selectedHead: number;
  onSelectHead: (head: number) => void;
}

/**
 * 3D Tensor & Head-Sharing visualization:
 * - Back row: All 12 Query heads (never reduced)
 * - Middle row: nKvHeads Key blocks (shared across Query groups)
 * - Front row: nKvHeads Value blocks (shared across Query groups)
 * Uses standardized ChapterOrbitControls with auto-fit framing.
 */
export function Gqa3DHeadCanvas({
  nQueryHeads,
  nKvHeads,
  selectedHead,
  onSelectHead,
}: Gqa3DHeadCanvasProps) {
  const mapping = useMemo(
    () => buildHeadMapping(nQueryHeads, nKvHeads),
    [nQueryHeads, nKvHeads]
  );
  const variant = getAttentionVariantLabel(nQueryHeads, nKvHeads);
  const selectedKvGroup = mapping[selectedHead]?.kvHead ?? 0;

  const qSpacing = 0.72;
  const qX = (i: number) => (i - (nQueryHeads - 1) / 2) * qSpacing;
  const kvX = (g: number) => {
    const members = mapping.filter((m) => m.kvHead === g).map((m) => m.qHead);
    if (!members.length) return 0;
    const sum = members.reduce((acc, h) => acc + qX(h), 0);
    return sum / members.length;
  };

  const kvBoxWidth = nKvHeads === 1 ? 2.4 : nKvHeads <= 3 ? 1.35 : nKvHeads <= 6 ? 0.85 : 0.44;
  const totalWidth = nQueryHeads * qSpacing + 1.2;

  return (
    <div className="relative h-[380px] w-full overflow-hidden rounded-xl border border-slate-800 bg-[#060913]">
      <Canvas camera={{ position: [0, 3.2, 10.5], fov: 38 }} dpr={[1, 2]}>
        <color attach="background" args={[CONCEPT_COLORS.canvasBg]} />
        <ambientLight intensity={0.85} />
        <directionalLight position={[6, 12, 8]} intensity={1.25} />
        <pointLight position={[-5, 4, 4]} intensity={0.8} color={CONCEPT_COLORS.query} />
        <pointLight position={[5, 4, 4]} intensity={0.8} color={CONCEPT_COLORS.key} />

        <Grid
          position={[0, -0.15, 0]}
          args={[24, 24]}
          cellSize={0.75}
          cellThickness={0.45}
          cellColor="#0f172a"
          sectionSize={3}
          sectionThickness={0.9}
          sectionColor="#1e293b"
          fadeDistance={18}
        />

        {/* Back Row: 12 Query Heads */}
        {mapping.map((m) => {
          const x = qX(m.qHead);
          const isSel = m.qHead === selectedHead;
          const inSelGroup = m.kvHead === selectedKvGroup;
          const targetKvX = kvX(m.kvHead);

          return (
            <group key={`q-node-${m.qHead}`}>
              <mesh
                position={[x, 1.45, -1.1]}
                onClick={(e) => {
                  e.stopPropagation();
                  onSelectHead(m.qHead);
                }}
              >
                <boxGeometry args={[0.42, isSel ? 1.1 : 0.88, 0.42]} />
                <meshStandardMaterial
                  color={CONCEPT_COLORS.query}
                  emissive={isSel ? CONCEPT_COLORS.query : inSelGroup ? '#6366f1' : '#000000'}
                  emissiveIntensity={isSel ? 0.5 : inSelGroup ? 0.2 : 0}
                  roughness={0.28}
                />
              </mesh>

              {/* Connection line Q -> K */}
              <Line
                points={[
                  new THREE.Vector3(x, 1.0, -1.1),
                  new THREE.Vector3(targetKvX, 0.85, 0.05),
                ]}
                color={isSel ? '#fbbf24' : inSelGroup ? CONCEPT_COLORS.query : '#334155'}
                lineWidth={isSel ? 2.6 : inSelGroup ? 1.6 : 1}
              />
            </group>
          );
        })}

        {/* Middle Row: Key Heads (nKvHeads) & Front Row: Value Heads (nKvHeads) */}
        {Array.from({ length: nKvHeads }).map((_, g) => {
          const x = kvX(g);
          const isSelGroup = g === selectedKvGroup;

          return (
            <group key={`kv-group-${g}`}>
              {/* K block */}
              <mesh position={[x, 0.55, 0.05]}>
                <boxGeometry args={[kvBoxWidth, 0.78, 0.48]} />
                <meshStandardMaterial
                  color={CONCEPT_COLORS.key}
                  emissive={isSelGroup ? CONCEPT_COLORS.key : '#000000'}
                  emissiveIntensity={isSelGroup ? 0.35 : 0}
                  roughness={0.28}
                />
              </mesh>

              {/* Link K -> V */}
              <Line
                points={[
                  new THREE.Vector3(x, 0.55, 0.3),
                  new THREE.Vector3(x, 0.55, 0.85),
                ]}
                color={isSelGroup ? CONCEPT_COLORS.value : '#334155'}
                lineWidth={isSelGroup ? 2 : 1}
              />

              {/* V block */}
              <mesh position={[x, 0.55, 1.1]}>
                <boxGeometry args={[kvBoxWidth, 0.78, 0.48]} />
                <meshStandardMaterial
                  color={CONCEPT_COLORS.value}
                  emissive={isSelGroup ? CONCEPT_COLORS.value : '#000000'}
                  emissiveIntensity={isSelGroup ? 0.35 : 0}
                  roughness={0.28}
                />
              </mesh>

              {isSelGroup && (
                <Html position={[x, 1.28, 0.55]} center>
                  <div className="pointer-events-none whitespace-nowrap rounded-full border border-amber-400/60 bg-amber-950/95 px-2 py-0.5 text-[9.5px] font-mono font-bold text-amber-200 shadow">
                    KV #{g} ({nQueryHeads / nKvHeads}Q→1KV)
                  </div>
                </Html>
              )}
            </group>
          );
        })}

        <ChapterOrbitControls
          target={[0, 0.85, 0]}
          fitBounds={{ width: totalWidth + 0.8, height: 4.1, elevation: 0.68, padding: 1.12 }}
        />
      </Canvas>

      {/* Crisp Overlay Badges (never clipped by 3D frustum edges) */}
      <div className="pointer-events-none absolute top-2.5 left-2.5 flex flex-wrap items-center gap-1.5">
        <span className="rounded-md border border-violet-500/45 bg-slate-950/88 px-2 py-0.5 text-[10px] font-mono text-violet-300 backdrop-blur-sm">
          Back: {nQueryHeads} Q Heads (Fixed)
        </span>
        <span className="rounded-md border border-cyan-500/45 bg-slate-950/88 px-2 py-0.5 text-[10px] font-mono text-cyan-300 backdrop-blur-sm">
          Front: {nKvHeads} K &amp; {nKvHeads} V ({variant})
        </span>
      </div>
      <CanvasControlHint />
    </div>
  );
}
