import { useMemo } from 'react';
import { Canvas } from '@react-three/fiber';
import { Grid, Html, Line } from '@react-three/drei';
import * as THREE from 'three';
import { VectorPillar } from '../../scene/shared/VectorPillar';
import { CanvasControlHint, ChapterOrbitControls } from './ChapterOrbitControls';
import { CONCEPT_COLORS } from './colorTokens';

function FlowArrow3D({
  fromX,
  toX,
  y = 0.95,
  color = '#38bdf8',
}: {
  fromX: number;
  toX: number;
  y?: number;
  color?: string;
}) {
  const length = Math.max(0.2, toX - fromX - 0.22);
  const midX = fromX + length / 2;
  return (
    <group>
      <mesh position={[midX, y, 0]} rotation={[0, 0, -Math.PI / 2]}>
        <cylinderGeometry args={[0.032, 0.032, length, 12]} />
        <meshStandardMaterial color={color} emissive={color} emissiveIntensity={0.45} />
      </mesh>
      <mesh position={[toX - 0.1, y, 0]} rotation={[0, 0, -Math.PI / 2]}>
        <coneGeometry args={[0.11, 0.24, 16]} />
        <meshStandardMaterial color={color} emissive={color} emissiveIntensity={0.45} />
      </mesh>
    </group>
  );
}

interface Gpt2Additive3DProps {
  tokenLabel: string;
  positionIndex: number;
  wordSlice: number[];
  posSlice: number[];
  posBlend: number;
  /** When true (Section 04), shows the Input Embedding -> Self-Attention two-zone architectural flow */
  showAttentionZone?: boolean;
}

/**
 * 3D visualization of GPT-2's Learned Absolute Position Embedding.
 * In two-zone mode, shows E_tok + E_pos happening in the Input Zone BEFORE entering Self-Attention.
 */
export function Gpt2Additive3DCanvas({
  tokenLabel,
  positionIndex,
  wordSlice,
  posSlice,
  posBlend,
  showAttentionZone = false,
}: Gpt2Additive3DProps) {
  const blended = useMemo(
    () => wordSlice.map((w, i) => w + posBlend * (posSlice[i] ?? 0)),
    [wordSlice, posSlice, posBlend]
  );

  if (!showAttentionZone) {
    return (
      <div className="relative h-[310px] w-full overflow-hidden rounded-xl border border-slate-800 bg-[#060913]">
        <Canvas camera={{ position: [0, 2.2, 8.2], fov: 38 }} dpr={[1, 2]}>
          <color attach="background" args={[CONCEPT_COLORS.canvasBg]} />
          <ambientLight intensity={0.85} />
          <directionalLight position={[6, 10, 8]} intensity={1.2} />
          <pointLight position={[-5, 4, 4]} intensity={0.8} color={CONCEPT_COLORS.embedding} />
          <pointLight position={[5, 4, 4]} intensity={0.8} color={CONCEPT_COLORS.positional} />

          <Grid
            position={[0, -0.15, 0]}
            args={[20, 20]}
            cellSize={0.75}
            cellThickness={0.45}
            cellColor="#0f172a"
            sectionSize={3}
            sectionThickness={0.9}
            sectionColor="#1e293b"
            fadeDistance={16}
          />

          <group position={[-2.1, 0, 0]}>
            <VectorPillar
              values={wordSlice.slice(0, 24)}
              height={2.2}
              width={0.44}
              maxAbs={0.32}
              positiveColor={CONCEPT_COLORS.embedding}
              negativeColor={CONCEPT_COLORS.negative}
            />
            <Html position={[0, 2.6, 0]} center>
              <div className="pointer-events-none whitespace-nowrap rounded-md border border-emerald-500/40 bg-slate-950/90 px-2 py-0.5 text-[10px] font-mono text-emerald-300">
                E_tok(&ldquo;{tokenLabel}&rdquo;)
              </div>
            </Html>
          </group>

          <Html position={[-1.05, 1.1, 0]} center>
            <div className="pointer-events-none text-lg font-bold text-slate-400">+</div>
          </Html>

          <group position={[0, 0, 0]}>
            <VectorPillar
              values={posSlice.slice(0, 24)}
              height={2.2}
              width={0.44}
              maxAbs={0.32}
              positiveColor={CONCEPT_COLORS.positional}
              negativeColor={CONCEPT_COLORS.negative}
              allowTransparency
              opacity={0.18 + posBlend * 0.82}
            />
            <Html position={[0, 2.6, 0]} center>
              <div className="pointer-events-none whitespace-nowrap rounded-md border border-amber-500/40 bg-slate-950/90 px-2 py-0.5 text-[10px] font-mono text-amber-300">
                E_pos[{positionIndex}] ({Math.round(posBlend * 100)}%)
              </div>
            </Html>
          </group>

          <Html position={[1.05, 1.1, 0]} center>
            <div className="pointer-events-none text-lg font-bold text-slate-400">=</div>
          </Html>

          <group position={[2.1, 0, 0]}>
            <VectorPillar
              values={blended.slice(0, 24)}
              height={2.2}
              width={0.44}
              maxAbs={0.35}
              positiveColor={CONCEPT_COLORS.token}
              negativeColor={CONCEPT_COLORS.negative}
              isSelected
            />
            <Html position={[0, 2.6, 0]} center>
              <div className="pointer-events-none whitespace-nowrap rounded-md border border-sky-500/40 bg-slate-950/90 px-2 py-0.5 text-[10px] font-mono text-sky-300">
                H₀ (Additive Input)
              </div>
            </Html>
          </group>

          <ChapterOrbitControls
            target={[0, 1.25, 0]}
            fitBounds={{ width: 6.2, height: 3.4, elevation: 0.16, padding: 1.06 }}
          />
        </Canvas>
        <CanvasControlHint />
      </div>
    );
  }

  return (
    <div className="relative h-[340px] w-full overflow-hidden rounded-xl border border-slate-800 bg-[#060913]">
      <Canvas camera={{ position: [0, 2.65, 9.9], fov: 38 }} dpr={[1, 2]}>
        <color attach="background" args={[CONCEPT_COLORS.canvasBg]} />
        <ambientLight intensity={0.85} />
        <directionalLight position={[6, 12, 8]} intensity={1.25} />
        <pointLight position={[-4, 4, 4]} intensity={0.85} color={CONCEPT_COLORS.positional} />
        <pointLight position={[4, 4, 4]} intensity={0.7} color={CONCEPT_COLORS.attention} />

        <Grid
          position={[0, -0.18, 0]}
          args={[24, 24]}
          cellSize={0.75}
          cellThickness={0.45}
          cellColor="#0f172a"
          sectionSize={3}
          sectionThickness={0.9}
          sectionColor="#1e293b"
          fadeDistance={18}
        />

        {/* ===== ZONE 1: INPUT EMBEDDING (Highlighted — Position Added Here) ===== */}
        <mesh position={[-1.4, -0.12, 0]}>
          <boxGeometry args={[3.75, 0.08, 2.0]} />
          <meshStandardMaterial
            color="#292112"
            emissive="#fbbf24"
            emissiveIntensity={0.14}
            roughness={0.5}
          />
        </mesh>
        <Html position={[-1.4, -0.32, 1.05]} center>
          <div className="pointer-events-none whitespace-nowrap rounded-full border border-amber-400/50 bg-amber-950/90 px-2.5 py-0.5 text-[9.5px] font-mono font-bold text-amber-200">
            1. INPUT EMBEDDING (Pos Added Here)
          </div>
        </Html>

        {/* E_tok */}
        <group position={[-2.7, 0, 0]}>
          <VectorPillar
            values={wordSlice.slice(0, 20)}
            height={1.9}
            width={0.36}
            depth={0.28}
            maxAbs={0.32}
            positiveColor={CONCEPT_COLORS.embedding}
            negativeColor={CONCEPT_COLORS.negative}
          />
          <Html position={[0, 2.25, 0]} center>
            <div className="pointer-events-none whitespace-nowrap rounded border border-emerald-500/40 bg-slate-950/90 px-1.5 py-0.5 text-[9.5px] font-mono text-emerald-300">
              E_tok
            </div>
          </Html>
        </group>

        <Html position={[-2.05, 0.95, 0]} center>
          <div className="pointer-events-none text-sm font-bold text-amber-300">+</div>
        </Html>

        {/* E_pos */}
        <group position={[-1.4, 0, 0]}>
          <VectorPillar
            values={posSlice.slice(0, 20)}
            height={1.9}
            width={0.36}
            depth={0.28}
            maxAbs={0.32}
            positiveColor={CONCEPT_COLORS.positional}
            negativeColor={CONCEPT_COLORS.negative}
            allowTransparency
            opacity={0.2 + posBlend * 0.8}
          />
          <Html position={[0, 2.25, 0]} center>
            <div className="pointer-events-none whitespace-nowrap rounded border border-amber-500/50 bg-slate-950/90 px-1.5 py-0.5 text-[9.5px] font-mono text-amber-300">
              E_pos[{positionIndex}]
            </div>
          </Html>
        </group>

        <Html position={[-0.75, 0.95, 0]} center>
          <div className="pointer-events-none text-sm font-bold text-slate-400">=</div>
        </Html>

        {/* H_0 */}
        <group position={[-0.1, 0, 0]}>
          <VectorPillar
            values={blended.slice(0, 20)}
            height={1.9}
            width={0.36}
            depth={0.28}
            maxAbs={0.35}
            positiveColor={CONCEPT_COLORS.token}
            negativeColor={CONCEPT_COLORS.negative}
            isSelected
          />
          <Html position={[0, 2.25, 0]} center>
            <div className="pointer-events-none whitespace-nowrap rounded border border-sky-500/50 bg-slate-950/90 px-1.5 py-0.5 text-[9.5px] font-mono text-sky-300">
              H₀
            </div>
          </Html>
        </group>

        {/* Flow Arrow: Input -> Attention */}
        <FlowArrow3D fromX={0.48} toX={1.25} y={0.95} color="#38bdf8" />

        {/* ===== ZONE 2: SELF-ATTENTION (Muted Glass Box — Pos Already Baked In) ===== */}
        <group position={[2.35, 0, 0]}>
          <mesh position={[0, -0.12, 0]}>
            <boxGeometry args={[2.1, 0.08, 2.0]} />
            <meshStandardMaterial color="#111827" roughness={0.6} />
          </mesh>
          {/* Translucent Attention Box */}
          <mesh position={[0, 1.05, 0]}>
            <boxGeometry args={[2.0, 2.2, 1.75]} />
            <meshStandardMaterial
              color="#1e293b"
              transparent
              opacity={0.16}
              depthWrite={false}
            />
          </mesh>
          {/* Compact Q, K, V blocks inside Attention */}
          <mesh position={[-0.52, 0.72, 0]}>
            <boxGeometry args={[0.28, 1.25, 0.28]} />
            <meshStandardMaterial color={CONCEPT_COLORS.query} roughness={0.35} />
          </mesh>
          <mesh position={[0, 0.72, 0]}>
            <boxGeometry args={[0.28, 1.25, 0.28]} />
            <meshStandardMaterial color={CONCEPT_COLORS.key} roughness={0.35} />
          </mesh>
          <mesh position={[0.52, 0.72, 0]}>
            <boxGeometry args={[0.28, 1.25, 0.28]} />
            <meshStandardMaterial color={CONCEPT_COLORS.value} roughness={0.35} />
          </mesh>

          <Html position={[0, 2.35, 0]} center>
            <div className="pointer-events-none whitespace-nowrap rounded border border-slate-700 bg-slate-950/90 px-2 py-0.5 text-[9.5px] font-mono text-slate-300">
              Q · K · V (Pos already mixed)
            </div>
          </Html>
          <Html position={[0, -0.32, 1.05]} center>
            <div className="pointer-events-none whitespace-nowrap rounded-full border border-slate-700 bg-slate-950/90 px-2.5 py-0.5 text-[9.5px] font-mono text-slate-400">
              2. SELF-ATTENTION
            </div>
          </Html>
        </group>

        <ChapterOrbitControls
          target={[0, 1.25, 0]}
          fitBounds={{ width: 7.4, height: 3.6, elevation: 0.18, padding: 1.06 }}
        />
      </Canvas>
      <CanvasControlHint />
    </div>
  );
}

interface RopeAttention3DProps {
  qRot: number[];
  kRot: number[];
  vVec: number[];
  qBase: number[];
  queryPos: number;
  keyPos: number;
}

/**
 * 3D two-zone visualization of RoPE:
 * Zone 1 (Input): Pure E_tok (No E_pos) -> Arrow ->
 * Zone 2 (Inside Self-Attention): Q and K rotated by amber rotary rings (R_m, R_n)
 * connected by a relative-distance arc (m - n), while V bypasses rotation cleanly.
 */
export function RopeAttention3DCanvas({
  qRot,
  kRot,
  vVec,
  qBase,
  queryPos,
  keyPos,
}: RopeAttention3DProps) {
  const maxAbs = useMemo(() => {
    const all = [...qRot.slice(0, 20), ...kRot.slice(0, 20), ...vVec.slice(0, 20)];
    const peak = all.reduce((m, v) => Math.max(m, Math.abs(v)), 0.5);
    return Math.max(0.5, peak * 0.9);
  }, [qRot, kRot, vVec]);

  // 3D arc connecting Rotated Q (x=-0.1) and Rotated K (x=1.2)
  const qkArcPoints = useMemo(() => {
    const curve = new THREE.QuadraticBezierCurve3(
      new THREE.Vector3(-0.1, 2.05, 0),
      new THREE.Vector3(0.55, 2.85, 0),
      new THREE.Vector3(1.2, 2.05, 0)
    );
    return curve.getPoints(24);
  }, []);

  return (
    <div className="relative h-[340px] w-full overflow-hidden rounded-xl border border-slate-800 bg-[#060913]">
      <Canvas camera={{ position: [0, 2.65, 9.9], fov: 38 }} dpr={[1, 2]}>
        <color attach="background" args={[CONCEPT_COLORS.canvasBg]} />
        <ambientLight intensity={0.85} />
        <directionalLight position={[6, 12, 8]} intensity={1.25} />
        <pointLight position={[-4, 4, 4]} intensity={0.7} color={CONCEPT_COLORS.embedding} />
        <pointLight position={[2, 4, 4]} intensity={0.95} color={CONCEPT_COLORS.positional} />

        <Grid
          position={[0, -0.18, 0]}
          args={[24, 24]}
          cellSize={0.75}
          cellThickness={0.45}
          cellColor="#0f172a"
          sectionSize={3}
          sectionThickness={0.9}
          sectionColor="#1e293b"
          fadeDistance={18}
        />

        {/* ===== ZONE 1: INPUT EMBEDDING (Pure Token — No E_pos) ===== */}
        <group position={[-2.65, 0, 0]}>
          <mesh position={[0, -0.12, 0]}>
            <boxGeometry args={[1.45, 0.08, 2.0]} />
            <meshStandardMaterial color="#0f172a" roughness={0.6} />
          </mesh>
          <VectorPillar
            values={qBase.slice(0, 20)}
            height={1.85}
            width={0.36}
            depth={0.28}
            maxAbs={maxAbs}
            positiveColor={CONCEPT_COLORS.embedding}
            negativeColor={CONCEPT_COLORS.negative}
          />
          <Html position={[0, 2.25, 0]} center>
            <div className="pointer-events-none whitespace-nowrap rounded border border-emerald-500/40 bg-slate-950/90 px-1.5 py-0.5 text-[9.5px] font-mono text-emerald-300">
              Pure E_tok
            </div>
          </Html>
          <Html position={[0, -0.32, 1.05]} center>
            <div className="pointer-events-none whitespace-nowrap rounded-full border border-slate-700 bg-slate-950/90 px-2 py-0.5 text-[9.5px] font-mono text-slate-400">
              1. INPUT (No E_pos)
            </div>
          </Html>
        </group>

        {/* Flow Arrow: Pure Input -> Self-Attention */}
        <FlowArrow3D fromX={-1.85} toX={-1.08} y={0.95} color="#34d399" />

        {/* ===== ZONE 2: INSIDE SELF-ATTENTION (Highlighted — RoPE on Q & K only) ===== */}
        <group position={[1.15, 0, 0]}>
          <mesh position={[0, -0.12, 0]}>
            <boxGeometry args={[4.25, 0.08, 2.1]} />
            <meshStandardMaterial
              color="#191632"
              emissive="#818cf8"
              emissiveIntensity={0.14}
              roughness={0.5}
            />
          </mesh>
          {/* Translucent Self-Attention Enclosure */}
          <mesh position={[0, 1.1, 0]}>
            <boxGeometry args={[4.15, 2.35, 1.9]} />
            <meshStandardMaterial
              color="#4f46e5"
              transparent
              opacity={0.1}
              depthWrite={false}
            />
          </mesh>
          <Html position={[0, -0.32, 1.1]} center>
            <div className="pointer-events-none whitespace-nowrap rounded-full border border-amber-400/55 bg-indigo-950/90 px-2.5 py-0.5 text-[9.5px] font-mono font-bold text-amber-200">
              2. INSIDE SELF-ATTENTION (RoPE after Q, K Proj)
            </div>
          </Html>
        </group>

        {/* Rotated Q inside Attention */}
        <group position={[-0.1, 0, 0]}>
          <mesh position={[0, 0.95, 0]} rotation={[Math.PI / 2, 0, queryPos * 0.4]}>
            <torusGeometry args={[0.54, 0.032, 12, 40]} />
            <meshStandardMaterial
              color={CONCEPT_COLORS.positional}
              emissive={CONCEPT_COLORS.positional}
              emissiveIntensity={0.45}
            />
          </mesh>
          <VectorPillar
            values={qRot.slice(0, 20)}
            height={1.9}
            width={0.36}
            depth={0.28}
            maxAbs={maxAbs}
            positiveColor={CONCEPT_COLORS.query}
            negativeColor={CONCEPT_COLORS.negative}
            isSelected
          />
          <Html position={[0, 2.22, 0]} center>
            <div className="pointer-events-none whitespace-nowrap rounded border border-violet-500/60 bg-slate-950/90 px-1.5 py-0.5 text-[9.5px] font-mono text-violet-300">
              ↻ R(m={queryPos})·Q
            </div>
          </Html>
        </group>

        {/* Rotated K inside Attention */}
        <group position={[1.2, 0, 0]}>
          <mesh position={[0, 0.95, 0]} rotation={[Math.PI / 2, 0, keyPos * 0.4]}>
            <torusGeometry args={[0.54, 0.032, 12, 40]} />
            <meshStandardMaterial
              color={CONCEPT_COLORS.positional}
              emissive={CONCEPT_COLORS.positional}
              emissiveIntensity={0.45}
            />
          </mesh>
          <VectorPillar
            values={kRot.slice(0, 20)}
            height={1.9}
            width={0.36}
            depth={0.28}
            maxAbs={maxAbs}
            positiveColor={CONCEPT_COLORS.key}
            negativeColor={CONCEPT_COLORS.negative}
            isSelected
          />
          <Html position={[0, 2.22, 0]} center>
            <div className="pointer-events-none whitespace-nowrap rounded border border-cyan-500/60 bg-slate-950/90 px-1.5 py-0.5 text-[9.5px] font-mono text-cyan-300">
              ↻ R(n={keyPos})·K
            </div>
          </Html>
        </group>

        {/* Relative Distance Arc between Q and K */}
        <Line points={qkArcPoints} color={CONCEPT_COLORS.positional} lineWidth={2} />
        <Html position={[0.55, 2.72, 0]} center>
          <div className="pointer-events-none whitespace-nowrap rounded-full border border-amber-400/60 bg-amber-950/95 px-2 py-0.5 text-[9.5px] font-mono font-bold text-amber-200 shadow">
            Δ = m−n = {queryPos - keyPos}
          </div>
        </Html>

        {/* Unrotated V inside Attention (No Ring!) */}
        <group position={[2.55, 0, 0]}>
          <VectorPillar
            values={vVec.slice(0, 20)}
            height={1.9}
            width={0.36}
            depth={0.28}
            maxAbs={maxAbs}
            positiveColor={CONCEPT_COLORS.value}
            negativeColor={CONCEPT_COLORS.negative}
          />
          <Html position={[0, 2.22, 0]} center>
            <div className="pointer-events-none whitespace-nowrap rounded border border-emerald-500/50 bg-emerald-950/90 px-1.5 py-0.5 text-[9.5px] font-mono text-emerald-300">
              V (No RoPE)
            </div>
          </Html>
        </group>

        <ChapterOrbitControls
          target={[0, 1.25, 0]}
          fitBounds={{ width: 7.4, height: 3.6, elevation: 0.18, padding: 1.06 }}
        />
      </Canvas>
      <CanvasControlHint />
    </div>
  );
}
