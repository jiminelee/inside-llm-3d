import { Canvas } from '@react-three/fiber';
import { Grid, Html, Line } from '@react-three/drei';
import * as THREE from 'three';
import { gelu, silu } from '../../engine/ffn';
import { CanvasControlHint, ChapterOrbitControls } from './ChapterOrbitControls';
import { CONCEPT_COLORS } from './colorTokens';

interface SwiGlu3DCanvasProps {
  mode: 'gelu' | 'swiglu';
  dModel: number;
  intermediateDim: number;
  probeX?: number;
  probeUp?: number;
}

/**
 * Single spacious 3D FFN architecture view:
 * - GELU mode: Input (d) -> tall single Up slab (d_ff) -> Down -> Output (d)
 * - SwiGLU mode: Input (d) -> dual parallel Gate (SiLU) & Up slabs -> Element-wise Multiply (⊙) -> Down -> Output (d)
 */
export function SwiGlu3DCanvas({
  mode,
  dModel,
  intermediateDim,
  probeX = 1.2,
  probeUp = 1.0,
}: SwiGlu3DCanvasProps) {
  const ratio = Math.max(1.2, Math.min(4.5, intermediateDim / Math.max(1, dModel)));
  const slabH = 0.85 + ratio * 0.42; // scales smoothly with intermediateDim

  const geluVal = gelu(probeX);
  const siluVal = silu(probeX);
  const swigluVal = siluVal * probeUp;

  const clamp01 = (v: number) => Math.max(0, Math.min(1, v));
  const geluIntensity = 0.08 + clamp01(Math.abs(geluVal) / 2.5) * 0.65;
  const gateIntensity = 0.06 + clamp01(Math.abs(siluVal) / 2.5) * 0.7;
  const upIntensity = 0.06 + clamp01(Math.abs(probeUp) / 2.0) * 0.55;
  const mulIntensity = 0.1 + clamp01(Math.abs(swigluVal) / 3.5) * 0.8;
  const mulRadius = 0.28 + clamp01(Math.abs(swigluVal) / 3.5) * 0.12;

  const activeOutVal = mode === 'gelu' ? geluVal : swigluVal;
  const outHeight = 0.55 + clamp01(Math.abs(activeOutVal) / 3.5) * 1.35;
  const outEmissive = 0.08 + clamp01(Math.abs(activeOutVal) / 3.5) * 0.55;

  return (
    <div className="relative h-[340px] w-full overflow-hidden rounded-xl border border-slate-800 bg-[#060913]">
      <Canvas camera={{ position: [0, 2.4, 9.2], fov: 38 }} dpr={[1, 2]}>
        <color attach="background" args={[CONCEPT_COLORS.canvasBg]} />
        <ambientLight intensity={0.85} />
        <directionalLight position={[6, 12, 8]} intensity={1.25} />
        <pointLight position={[-4, 4, 4]} intensity={0.85} color={CONCEPT_COLORS.ffn} />
        <pointLight position={[4, 4, 4]} intensity={0.85} color={CONCEPT_COLORS.gate} />

        <Grid
          position={[0, -0.15, 0]}
          args={[22, 22]}
          cellSize={0.75}
          cellThickness={0.45}
          cellColor="#0f172a"
          sectionSize={3}
          sectionThickness={0.9}
          sectionColor="#1e293b"
          fadeDistance={18}
        />

        {/* Input Token Vector (x) */}
        <group position={[-2.9, 0, 0]}>
          <mesh position={[0, 0.7, 0]}>
            <boxGeometry args={[0.45, 1.4, 0.45]} />
            <meshStandardMaterial color={CONCEPT_COLORS.token} roughness={0.3} />
          </mesh>
          <Html position={[0, 1.65, 0]} center>
            <div className="pointer-events-none whitespace-nowrap rounded border border-sky-500/45 bg-slate-950/90 px-1.5 py-0.5 text-[9.5px] font-mono text-sky-300">
              x ({dModel}D)
            </div>
          </Html>
        </group>

        {mode === 'gelu' ? (
          <>
            {/* Connection x -> Up */}
            <Line
              points={[new THREE.Vector3(-2.6, 0.7, 0), new THREE.Vector3(-0.35, slabH / 2, 0)]}
              color={CONCEPT_COLORS.ffn}
              lineWidth={2.2}
            />

            {/* Single Tall Expansion Slab (Up + GELU) */}
            <group position={[0, 0, 0]}>
              <mesh position={[0, slabH / 2, 0]}>
                <boxGeometry args={[0.7, slabH, 0.7]} />
                <meshStandardMaterial
                  color={CONCEPT_COLORS.ffn}
                  emissive={CONCEPT_COLORS.ffn}
                  emissiveIntensity={geluIntensity}
                  roughness={0.28}
                />
              </mesh>
              <Html position={[0, slabH + 0.3, 0]} center>
                <div className="pointer-events-none whitespace-nowrap rounded border border-pink-500/55 bg-slate-950/90 px-2 py-0.5 text-[9.5px] font-mono text-pink-200">
                  GELU({probeX.toFixed(1)}) = {geluVal.toFixed(2)} · {intermediateDim}D
                </div>
              </Html>
            </group>

            {/* Connection Up -> Output */}
            <Line
              points={[new THREE.Vector3(0.35, slabH / 2, 0), new THREE.Vector3(2.6, 0.7, 0)]}
              color={CONCEPT_COLORS.residual}
              lineWidth={2.2}
            />
          </>
        ) : (
          <>
            {/* Split lines x -> Gate (back) & Up (front) */}
            <Line
              points={[new THREE.Vector3(-2.6, 0.7, 0), new THREE.Vector3(-0.85, slabH / 2, -0.75)]}
              color={CONCEPT_COLORS.gate}
              lineWidth={2.2}
            />
            <Line
              points={[new THREE.Vector3(-2.6, 0.7, 0), new THREE.Vector3(-0.85, slabH / 2, 0.75)]}
              color={CONCEPT_COLORS.ffn}
              lineWidth={2.2}
            />

            {/* Gate Slab (SiLU) */}
            <group position={[-0.5, 0, -0.75]}>
              <mesh position={[0, slabH / 2, 0]}>
                <boxGeometry args={[0.62, slabH, 0.56]} />
                <meshStandardMaterial
                  color={CONCEPT_COLORS.gate}
                  emissive={CONCEPT_COLORS.gate}
                  emissiveIntensity={gateIntensity}
                  roughness={0.28}
                />
              </mesh>
              <Html position={[0, slabH + 0.28, 0]} center>
                <div className="pointer-events-none whitespace-nowrap rounded border border-orange-500/55 bg-slate-950/90 px-1.5 py-0.5 text-[9.5px] font-mono text-orange-200">
                  SiLU({probeX.toFixed(1)}) = {siluVal.toFixed(2)}
                </div>
              </Html>
            </group>

            {/* Up Slab */}
            <group position={[-0.5, 0, 0.75]}>
              <mesh position={[0, slabH / 2, 0]}>
                <boxGeometry args={[0.62, slabH, 0.56]} />
                <meshStandardMaterial
                  color={CONCEPT_COLORS.ffn}
                  emissive={CONCEPT_COLORS.ffn}
                  emissiveIntensity={upIntensity}
                  roughness={0.28}
                />
              </mesh>
              <Html position={[0, slabH + 0.28, 0]} center>
                <div className="pointer-events-none whitespace-nowrap rounded border border-pink-500/55 bg-slate-950/90 px-1.5 py-0.5 text-[9.5px] font-mono text-pink-200">
                  Up = {probeUp.toFixed(2)} · {intermediateDim}D
                </div>
              </Html>
            </group>

            {/* Converge into Element-wise Multiply Sphere (⊙) */}
            <Line
              points={[new THREE.Vector3(-0.15, slabH / 2, -0.75), new THREE.Vector3(1.05, 1.0, 0)]}
              color={CONCEPT_COLORS.gate}
              lineWidth={2}
            />
            <Line
              points={[new THREE.Vector3(-0.15, slabH / 2, 0.75), new THREE.Vector3(1.05, 1.0, 0)]}
              color={CONCEPT_COLORS.ffn}
              lineWidth={2}
            />

            <group position={[1.15, 1.0, 0]}>
              <mesh>
                <sphereGeometry args={[mulRadius, 24, 24]} />
                <meshStandardMaterial
                  color={CONCEPT_COLORS.positional}
                  emissive={CONCEPT_COLORS.positional}
                  emissiveIntensity={mulIntensity}
                  roughness={0.2}
                />
              </mesh>
              <Html position={[0, 0.6, 0]} center>
                <div className="pointer-events-none whitespace-nowrap rounded-full border border-amber-400/60 bg-amber-950/95 px-2 py-0.5 text-[9.5px] font-mono font-bold text-amber-200">
                  ⊙ = {swigluVal.toFixed(2)}
                </div>
              </Html>
            </group>

            <Line
              points={[new THREE.Vector3(1.48, 1.0, 0), new THREE.Vector3(2.6, 0.7, 0)]}
              color={CONCEPT_COLORS.residual}
              lineWidth={2.2}
            />
          </>
        )}

        {/* Output Vector (y) */}
        <group position={[2.9, 0, 0]}>
          <mesh position={[0, outHeight / 2, 0]}>
            <boxGeometry args={[0.45, outHeight, 0.45]} />
            <meshStandardMaterial
              color={activeOutVal >= 0 ? CONCEPT_COLORS.residual : CONCEPT_COLORS.negative}
              emissive={activeOutVal >= 0 ? CONCEPT_COLORS.residual : CONCEPT_COLORS.negative}
              emissiveIntensity={outEmissive}
              roughness={0.3}
            />
          </mesh>
          <Html position={[0, outHeight + 0.28, 0]} center>
            <div className="pointer-events-none whitespace-nowrap rounded border border-emerald-500/45 bg-slate-950/90 px-1.5 py-0.5 text-[9.5px] font-mono text-emerald-300">
              y = {activeOutVal.toFixed(2)} ({dModel}D)
            </div>
          </Html>
        </group>

        <ChapterOrbitControls
          target={[0, 1.15, 0]}
          fitBounds={{ width: 7.4, height: Math.max(3.6, slabH + 1.0), elevation: 0.32, padding: 1.12 }}
        />
      </Canvas>

      {/* Crisp Top-Left Badge */}
      <div className="pointer-events-none absolute top-2.5 left-2.5 flex items-center gap-1.5 text-[10px] font-mono">
        <span className="rounded-md border border-slate-700 bg-slate-950/88 px-2 py-0.5 text-slate-200">
          {mode === 'gelu'
            ? `GELU FFN · 2 Matrices (W_up, W_down)`
            : `SwiGLU FFN · 3 Matrices (W_gate, W_up, W_down)`}
        </span>
      </div>
      <CanvasControlHint />
    </div>
  );
}
