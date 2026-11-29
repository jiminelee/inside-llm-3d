import { Canvas } from '@react-three/fiber';
import { Edges, Grid, Html, Line } from '@react-three/drei';
import * as THREE from 'three';
import { TokenRoutingResult } from '../../engine/moe';
import { CanvasControlHint, ChapterOrbitControls } from './ChapterOrbitControls';
import { CONCEPT_COLORS } from './colorTokens';

interface Moe3DCanvasProps {
  routings: TokenRoutingResult[];
  numExperts: number;
  selectedTokenIdx: number;
  hasSharedExpert: boolean;
  onSelectToken: (idx: number) => void;
}

/**
 * 3D Sparse MoE Routing Visualizer:
 * - Front row: Prompt tokens (clickable)
 * - Middle: Amber Router Gate
 * - Back row: Expert FFN towers (Top-K active experts glow orange; idle experts stay dimmed) + optional Shared Expert
 */
export function Moe3DCanvas({
  routings,
  numExperts,
  selectedTokenIdx,
  hasSharedExpert,
  onSelectToken,
}: Moe3DCanvasProps) {
  const activeRouting = routings[selectedTokenIdx] ?? routings[0];
  const nTokens = routings.length;
  const totalBackSlots = numExperts + (hasSharedExpert ? 1 : 0);

  const tokSpacing = 0.92;
  const tokX = (i: number) => (i - (nTokens - 1) / 2) * tokSpacing;

  const expSpacing = totalBackSlots > 10 ? 0.56 : totalBackSlots > 6 ? 0.82 : 1.25;
  const expX = (i: number) => (i - (totalBackSlots - 1) / 2) * expSpacing;

  const sceneWidth = Math.max(nTokens * tokSpacing, totalBackSlots * expSpacing) + 1.4;
  const selTokX = tokX(selectedTokenIdx);

  return (
    <div className="relative h-[370px] w-full overflow-hidden rounded-xl border border-slate-800 bg-[#060913]">
      <Canvas camera={{ position: [0, 4.6, 10.2], fov: 38 }} dpr={[1, 2]}>
        <color attach="background" args={[CONCEPT_COLORS.canvasBg]} />
        <ambientLight intensity={0.85} />
        <directionalLight position={[6, 12, 8]} intensity={1.25} />
        <pointLight position={[0, 5, 3]} intensity={0.9} color={CONCEPT_COLORS.gate} />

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

        {/* Front Row: Tokens */}
        {routings.map((r, idx) => {
          const x = tokX(idx);
          const isSel = idx === selectedTokenIdx;
          return (
            <group
              key={`moe-tok-${idx}`}
              position={[x, 0, 1.55]}
              onClick={(e) => {
                e.stopPropagation();
                onSelectToken(idx);
              }}
            >
              <mesh position={[0, isSel ? 0.42 : 0.28, 0]}>
                <boxGeometry args={[0.56, isSel ? 0.84 : 0.56, 0.44]} />
                <meshStandardMaterial
                  color={isSel ? CONCEPT_COLORS.token : '#7c93b5'}
                  emissive={isSel ? CONCEPT_COLORS.token : '#334155'}
                  emissiveIntensity={isSel ? 0.45 : 0.45}
                  roughness={0.35}
                />
                {!isSel && <Edges color="#cbd5e1" threshold={15} />}
              </mesh>
              <Html position={[0, -0.22, 0.42]} center>
                <div
                  className={`pointer-events-none whitespace-nowrap font-mono text-[9.5px] ${
                    isSel ? 'text-sky-300 font-bold' : 'text-slate-300'
                  }`}
                >
                  {r.tokenLabel}
                </div>
              </Html>
            </group>
          );
        })}

        {/* Middle: Router Gate Bar */}
        <group position={[0, 0.4, 0.15]}>
          <mesh>
            <boxGeometry args={[Math.min(sceneWidth - 1.2, 6.2), 0.34, 0.44]} />
            <meshStandardMaterial
              color="#3b2608"
              emissive={CONCEPT_COLORS.positional}
              emissiveIntensity={0.35}
              roughness={0.3}
            />
          </mesh>
          <Html position={[0, 0.42, 0]} center>
            <div className="pointer-events-none whitespace-nowrap rounded-full border border-amber-400/55 bg-amber-950/95 px-2.5 py-0.5 text-[9.5px] font-mono font-bold text-amber-200">
              Router Gate (Top-{activeRouting?.selectedExperts.length ?? 2})
            </div>
          </Html>
        </group>

        {/* Line: Selected Token -> Router */}
        <Line
          points={[
            new THREE.Vector3(selTokX, 0.5, 1.3),
            new THREE.Vector3(selTokX * 0.45, 0.45, 0.35),
          ]}
          color={CONCEPT_COLORS.token}
          lineWidth={2.8}
        />

        {/* Back Row: Expert FFN Towers */}
        {Array.from({ length: numExperts }).map((_, eIdx) => {
          const x = expX(eIdx);
          const rankIdx = activeRouting?.selectedExperts.indexOf(eIdx) ?? -1;
          const isActive = rankIdx !== -1;
          const weight = isActive ? activeRouting.renormalizedWeights[rankIdx] : 0;
          const towerH = isActive ? 1.25 + weight * 1.15 : 0.72;
          const boxW = totalBackSlots > 10 ? 0.36 : 0.52;

          return (
            <group key={`exp-${eIdx}`}>
              <mesh position={[x, towerH / 2, -1.45]}>
                <boxGeometry args={[boxW, towerH, 0.48]} />
                <meshStandardMaterial
                  color={isActive ? CONCEPT_COLORS.gate : '#64748b'}
                  emissive={isActive ? CONCEPT_COLORS.gate : '#334155'}
                  emissiveIntensity={isActive ? 0.45 : 0.45}
                  roughness={0.35}
                />
                {!isActive && <Edges color="#94a3b8" threshold={15} />}
              </mesh>

              {isActive ? (
                <>
                  <Line
                    points={[
                      new THREE.Vector3(selTokX * 0.45, 0.45, -0.05),
                      new THREE.Vector3(x, towerH * 0.65, -1.2),
                    ]}
                    color={CONCEPT_COLORS.gate}
                    lineWidth={1.6 + weight * 3.2}
                  />
                  {/* Converge active expert output into Weighted Sum (back) */}
                  <Line
                    points={[
                      new THREE.Vector3(x, towerH * 0.65, -1.7),
                      new THREE.Vector3(0, 0.9, -2.75),
                    ]}
                    color={CONCEPT_COLORS.residual}
                    lineWidth={1.6 + weight * 3.0}
                  />
                  <Html position={[x, towerH + 0.3, -1.45]} center>
                    <div className="pointer-events-none whitespace-nowrap rounded border border-orange-400/60 bg-orange-950/95 px-1.5 py-0.5 text-[9.5px] font-mono font-bold text-orange-200">
                      E{eIdx} ({Math.round(weight * 100)}%)
                    </div>
                  </Html>
                </>
              ) : (
                numExperts <= 8 && (
                  <Html position={[x, towerH + 0.22, -1.45]} center>
                    <div className="pointer-events-none whitespace-nowrap font-mono text-[9px] text-slate-400">
                      E{eIdx}
                    </div>
                  </Html>
                )
              )}
            </group>
          );
        })}

        {/* Optional Shared Expert (Always Active for every token) */}
        {hasSharedExpert && (
          <group>
            <mesh position={[expX(numExperts), 0.9, -1.45]}>
              <boxGeometry args={[totalBackSlots > 10 ? 0.42 : 0.58, 1.8, 0.52]} />
              <meshStandardMaterial
                color={CONCEPT_COLORS.residual}
                emissive={CONCEPT_COLORS.residual}
                emissiveIntensity={0.35}
                roughness={0.28}
              />
            </mesh>
            <Line
              points={[
                new THREE.Vector3(selTokX * 0.45, 0.45, -0.05),
                new THREE.Vector3(expX(numExperts), 1.1, -1.2),
              ]}
              color={CONCEPT_COLORS.residual}
              lineWidth={2.2}
            />
            <Line
              points={[
                new THREE.Vector3(expX(numExperts), 1.1, -1.7),
                new THREE.Vector3(0, 0.9, -2.75),
              ]}
              color={CONCEPT_COLORS.residual}
              lineWidth={2.2}
            />
            <Html position={[expX(numExperts), 2.1, -1.45]} center>
              <div className="pointer-events-none whitespace-nowrap rounded border border-emerald-400/60 bg-emerald-950/95 px-1.5 py-0.5 text-[9.5px] font-mono font-bold text-emerald-200">
                Shared (Always On)
              </div>
            </Html>
          </group>
        )}

        {/* Final Stage (Far Back): Weighted Sum -> Output y */}
        <group position={[0, 0.9, -2.9]}>
          <mesh>
            <boxGeometry args={[1.35, 0.72, 0.56]} />
            <meshStandardMaterial
              color={CONCEPT_COLORS.residual}
              emissive={CONCEPT_COLORS.residual}
              emissiveIntensity={0.4}
              roughness={0.25}
            />
          </mesh>
          <Html position={[0, 0.65, 0]} center>
            <div className="pointer-events-none whitespace-nowrap rounded-full border border-emerald-400/65 bg-emerald-950/95 px-2.5 py-0.5 text-[9.5px] font-mono font-bold text-emerald-200 shadow">
              Σ Weighted Sum → Output y
            </div>
          </Html>
        </group>

        <ChapterOrbitControls
          target={[0, 0.75, -0.55]}
          fitBounds={{
            width: sceneWidth + 1.2,
            height: 5.2,
            elevation: 0.72,
            azimuth: 0.52,
            padding: 1.15,
          }}
        />
      </Canvas>

      {/* Top-Left Legend */}
      <div className="pointer-events-none absolute top-2.5 left-2.5 flex flex-wrap items-center gap-1.5 text-[10px] font-mono">
        <span className="rounded-md border border-orange-500/45 bg-slate-950/88 px-2 py-0.5 text-orange-300">
          Active: {activeRouting?.selectedExperts.length ?? 2}
          {hasSharedExpert ? ' + 1 Shared' : ''} / {numExperts}
          {hasSharedExpert ? '+1' : ''} Experts
        </span>
        <span className="rounded-md border border-slate-700 bg-slate-950/88 px-2 py-0.5 text-slate-400">
          Click any token to trace routing
        </span>
      </div>
      <CanvasControlHint />
    </div>
  );
}
