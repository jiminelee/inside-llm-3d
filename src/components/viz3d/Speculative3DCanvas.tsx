import { useEffect, useRef, useState } from 'react';
import { Canvas, useFrame } from '@react-three/fiber';
import { Edges, Grid, Html, Line } from '@react-three/drei';
import { Play } from 'lucide-react';
import * as THREE from 'three';
import { SpeculativeRoundResult } from '../../engine/speculative';
import { CanvasControlHint, ChapterOrbitControls } from './ChapterOrbitControls';
import { CONCEPT_COLORS } from './colorTokens';

export type SpeculativeAnimPhase = 'drafting' | 'verifying' | 'verdict';

export interface SpeculativeAnimState {
  phase: SpeculativeAnimPhase;
  draftedCount: number;
}

interface Speculative3DCanvasProps {
  round: SpeculativeRoundResult;
  onAnimStateChange?: (state: SpeculativeAnimState) => void;
}

const DRAFT_STEP_SEC = 0.32;
const DRAFT_SETTLE_SEC = 0.25;
const VERIFY_SEC = 0.85;

function easeOutCubic(t: number): number {
  const c = Math.max(0, Math.min(1, t));
  return 1 - Math.pow(1 - c, 3);
}

interface AnimatedSceneProps {
  round: SpeculativeRoundResult;
  animKey: number;
  onAnimStateChange: (state: SpeculativeAnimState) => void;
}

function SpeculativeAnimatedScene({ round, animKey, onAnimStateChange }: AnimatedSceneProps) {
  const gamma = round.draftTokens.length;
  const totalSlots = gamma + 1;
  const spacing = 1.05;
  const xOf = (i: number) => (i - (totalSlots - 1) / 2) * spacing;
  const sceneWidth = Math.max(6.2, totalSlots * spacing + 1.4);
  const targetSlotIdx = round.firstRejectIdx === null ? gamma : round.firstRejectIdx;

  const draftDuration = gamma * DRAFT_STEP_SEC + DRAFT_SETTLE_SEC;
  const verifyEnd = draftDuration + VERIFY_SEC;

  const elapsedRef = useRef(0);
  const lastReportedRef = useRef<string>('');

  const draftModelMatRef = useRef<THREE.MeshStandardMaterial>(null);
  const targetModelMatRef = useRef<THREE.MeshStandardMaterial>(null);
  const scanWaveRef = useRef<THREE.Mesh>(null);
  const scanWaveMatRef = useRef<THREE.MeshBasicMaterial>(null);
  const tokenGroupRefs = useRef<(THREE.Group | null)[]>([]);
  const bonusGroupRef = useRef<THREE.Group>(null);

  const [renderPhase, setRenderPhase] = useState<SpeculativeAnimState>({
    phase: 'drafting',
    draftedCount: 0,
  });

  useEffect(() => {
    elapsedRef.current = 0;
    lastReportedRef.current = '';
    if (bonusGroupRef.current) bonusGroupRef.current.visible = false;
    if (scanWaveRef.current) scanWaveRef.current.visible = false;
    for (const grp of tokenGroupRefs.current) {
      if (grp) grp.visible = false;
    }
    const initial: SpeculativeAnimState = { phase: 'drafting', draftedCount: 0 };
    setRenderPhase(initial);
    onAnimStateChange(initial);
  }, [round, animKey, onAnimStateChange]);

  useFrame((_, delta) => {
    const dt = Math.min(delta, 0.05);
    elapsedRef.current += dt;
    const t = elapsedRef.current;

    // Determine discrete phase + how many draft tokens have spawned
    let phase: SpeculativeAnimPhase = 'drafting';
    let draftedCount = gamma;
    if (t < draftDuration) {
      phase = 'drafting';
      draftedCount = Math.min(gamma, Math.floor(t / DRAFT_STEP_SEC) + 1);
    } else if (t < verifyEnd) {
      phase = 'verifying';
      draftedCount = gamma;
    } else {
      phase = 'verdict';
      draftedCount = gamma;
    }

    const stateKey = `${phase}-${draftedCount}`;
    if (stateKey !== lastReportedRef.current) {
      lastReportedRef.current = stateKey;
      const nextState: SpeculativeAnimState = { phase, draftedCount };
      setRenderPhase(nextState);
      onAnimStateChange(nextState);
    }

    // 1. Pulse Draft Model during Phase 1 (Drafting)
    if (draftModelMatRef.current) {
      if (phase === 'drafting') {
        const stepProgress = (t % DRAFT_STEP_SEC) / DRAFT_STEP_SEC;
        draftModelMatRef.current.emissiveIntensity = 0.45 + Math.sin(stepProgress * Math.PI) * 0.75;
      } else {
        draftModelMatRef.current.emissiveIntensity = 0.25;
      }
    }

    // 2. Pulse Target Model & Sweep Parallel Verification Wave during Phase 2
    if (targetModelMatRef.current) {
      if (phase === 'verifying') {
        const vp = (t - draftDuration) / VERIFY_SEC;
        targetModelMatRef.current.emissiveIntensity = 0.4 + Math.sin(vp * Math.PI) * 0.9;
      } else if (phase === 'verdict') {
        const after = Math.max(0, 1 - (t - verifyEnd) / 0.5);
        targetModelMatRef.current.emissiveIntensity = 0.32 + after * 0.4;
      } else {
        targetModelMatRef.current.emissiveIntensity = 0.2;
      }
    }

    if (scanWaveRef.current && scanWaveMatRef.current) {
      if (phase === 'verifying') {
        const vp = Math.max(0, Math.min(1, (t - draftDuration) / VERIFY_SEC));
        const eased = easeOutCubic(vp);
        scanWaveRef.current.visible = true;
        // Sweep from Target Model (z = -1.5) across the token row (z = 0.45)
        scanWaveRef.current.position.z = -1.5 + eased * 1.95;
        scanWaveMatRef.current.opacity = Math.sin(vp * Math.PI) * 0.42;
      } else {
        scanWaveRef.current.visible = false;
      }
    }

    // 3. Animate each Draft Token:
    //    - Phase 1-2: slide from Draft Model (z = 1.45) onto main sequence rail (z = 0)
    //    - Phase 3: rejected & discarded tokens physically drop & tilt off the rail
    for (let i = 0; i < gamma; i++) {
      const grp = tokenGroupRefs.current[i];
      if (!grp) continue;
      const spawnTime = i * DRAFT_STEP_SEC;
      const status = round.draftTokens[i].status;
      if (t < spawnTime) {
        grp.visible = false;
      } else if (t < verifyEnd) {
        grp.visible = true;
        const p = easeOutCubic((t - spawnTime) / 0.28);
        grp.position.set(xOf(i), (1 - p) * 0.25, (1 - p) * 1.45);
        grp.rotation.set(0, 0, 0);
        const s = 0.35 + p * 0.65;
        grp.scale.set(s, s, s);
      } else {
        grp.visible = true;
        if (status === 'accepted') {
          grp.position.set(xOf(i), 0, 0);
          grp.rotation.set(0, 0, 0);
          grp.scale.set(1, 1, 1);
        } else {
          // Physically knock rejected & discarded tokens off the main sequence rail
          const drop = easeOutCubic((t - verifyEnd) / 0.42);
          grp.position.set(xOf(i), -0.22 * drop, 0.78 * drop);
          grp.rotation.set(0.32 * drop, 0, (status === 'rejected' ? -0.14 : 0.08) * drop);
          const s = 1 - 0.24 * drop;
          grp.scale.set(s, s, s);
        }
      }
    }

    // 4. Animate Bonus / Corrected Target Token sliding directly into targetSlotIdx on the main rail
    if (bonusGroupRef.current) {
      if (t < verifyEnd) {
        bonusGroupRef.current.visible = false;
      } else {
        bonusGroupRef.current.visible = true;
        const bp = easeOutCubic((t - verifyEnd) / 0.4);
        bonusGroupRef.current.position.set(
          xOf(targetSlotIdx),
          (1 - bp) * 0.45,
          (1 - bp) * -1.45
        );
        const s = 0.35 + bp * 0.65;
        bonusGroupRef.current.scale.set(s, s, s);
      }
    }
  });

  const isVerifying = renderPhase.phase === 'verifying';
  const isVerdict = renderPhase.phase === 'verdict';

  return (
    <>
      <color attach="background" args={[CONCEPT_COLORS.canvasBg]} />
      <ambientLight intensity={0.85} />
      <directionalLight position={[6, 12, 8]} intensity={1.25} />
      <pointLight position={[-4, 4, 4]} intensity={0.85} color={CONCEPT_COLORS.token} />
      <pointLight position={[4, 4, -2]} intensity={0.85} color={CONCEPT_COLORS.query} />

      <Grid
        position={[0, -0.15, 0]}
        args={[24, 24]}
        cellSize={0.8}
        cellThickness={0.45}
        cellColor="#0f172a"
        sectionSize={3.2}
        sectionThickness={0.9}
        sectionColor="#1e293b"
        fadeDistance={18}
      />

      {/* Front: Compact Fast Draft Model */}
      <mesh position={[0, 0.34, 1.8]}>
        <boxGeometry args={[2.2, 0.68, 0.56]} />
        <meshStandardMaterial
          ref={draftModelMatRef}
          color={CONCEPT_COLORS.token}
          emissive="#0284c7"
          emissiveIntensity={0.35}
          roughness={0.3}
        />
        <Edges color="#bae6fd" threshold={15} />
      </mesh>

      {/* Back: Massive Target Model Wall (1 Parallel Pass) */}
      <mesh position={[0, 1.0, -1.8]}>
        <boxGeometry args={[Math.min(sceneWidth - 0.8, 7.2), 2.0, 0.6]} />
        <meshStandardMaterial
          ref={targetModelMatRef}
          color={CONCEPT_COLORS.query}
          emissive="#5b21b6"
          emissiveIntensity={0.32}
          roughness={0.3}
        />
        <Edges color="#ddd6fe" threshold={15} />
      </mesh>

      {/* Parallel Target Verification Scanner Wave (Phase 2) */}
      <mesh ref={scanWaveRef} position={[0, 0.85, -1.5]} visible={false}>
        <boxGeometry args={[Math.min(sceneWidth - 0.5, 7.5), 1.75, 0.12]} />
        <meshBasicMaterial
          ref={scanWaveMatRef}
          color="#a78bfa"
          transparent
          opacity={0.35}
          depthWrite={false}
        />
      </mesh>

      {/* Middle Row: γ Draft Token Blocks */}
      {round.draftTokens.map((dt, idx) => {
        const x = xOf(idx);
        const isSpawned = idx < renderPhase.draftedCount;

        // Before Verdict: show neutral Sky-Blue "Draft Candidate"
        const color = !isVerdict
          ? isVerifying
            ? '#a78bfa'
            : CONCEPT_COLORS.token
          : dt.status === 'accepted'
            ? CONCEPT_COLORS.accepted
            : dt.status === 'rejected'
              ? CONCEPT_COLORS.rejected
              : '#64748b';

        const emissive = !isVerdict
          ? isVerifying
            ? '#7c3aed'
            : '#0284c7'
          : dt.status === 'accepted'
            ? '#059669'
            : dt.status === 'rejected'
              ? '#e11d48'
              : '#334155';

        const isDropped = isVerdict && dt.status !== 'accepted';
        const h = isDropped ? 0.56 : 0.82;

        return (
          <group key={`sp-tok-${idx}`}>
            <group
              ref={(el) => {
                tokenGroupRefs.current[idx] = el;
              }}
              position={[x, 0, 0]}
              visible={false}
            >
              <mesh position={[0, h / 2, 0]}>
                <boxGeometry args={[0.64, h, 0.52]} />
                <meshStandardMaterial
                  color={color}
                  emissive={emissive}
                  emissiveIntensity={isDropped ? 0.2 : 0.48}
                  roughness={0.3}
                  transparent={isDropped}
                  opacity={isDropped ? 0.28 : 1}
                />
                {(!isVerdict || isDropped) && (
                  <Edges
                    color={
                      !isVerdict
                        ? isVerifying
                          ? '#ddd6fe'
                          : '#bae6fd'
                        : dt.status === 'rejected'
                          ? '#fb7185'
                          : '#94a3b8'
                    }
                    threshold={15}
                  />
                )}
              </mesh>

              {isSpawned && (
                <Html position={[0, -0.22, 0.42]} center>
                  <div
                    className={`pointer-events-none whitespace-nowrap font-mono text-[9.5px] ${
                      !isVerdict
                        ? isVerifying
                          ? 'text-violet-200 font-bold'
                          : 'text-sky-200 font-bold'
                        : dt.status === 'accepted'
                          ? 'text-emerald-300 font-bold'
                          : dt.status === 'rejected'
                            ? 'text-rose-400/90 line-through'
                            : 'text-slate-500 line-through'
                    }`}
                  >
                    {isVerdict && dt.status === 'rejected' ? '✕ ' : ''}
                    {isVerdict && dt.status === 'discarded' ? '⊘ ' : ''}
                    {dt.draftToken.trim()}
                  </div>
                </Html>
              )}
            </group>

            {/* Draft Model -> Token beam (hidden once dropped in Phase 3) */}
            {isSpawned && !isDropped && (
              <Line
                points={[
                  new THREE.Vector3(x * 0.35, 0.45, 1.5),
                  new THREE.Vector3(x, 0.45, 0.28),
                ]}
                color={CONCEPT_COLORS.token}
                lineWidth={renderPhase.phase === 'drafting' && idx === renderPhase.draftedCount - 1 ? 2.4 : 1.3}
                transparent
                opacity={0.65}
              />
            )}

            {/* Token -> Target parallel verification beam (only kept for accepted tokens in Phase 3) */}
            {(isVerifying || (isVerdict && !isDropped)) && (
              <Line
                points={[
                  new THREE.Vector3(x, h * 0.75, -0.28),
                  new THREE.Vector3(x, 1.0, -1.5),
                ]}
                color={isVerifying ? '#c4b5fd' : color}
                lineWidth={isVerifying ? 2.6 : 2.2}
                transparent
                opacity={isVerifying ? 0.95 : 0.85}
              />
            )}
          </group>
        );
      })}

      {/* Final Emitted Sequence Rail (connects only kept tokens + Target token in Phase 3) */}
      {isVerdict && (
        <Line
          points={[
            new THREE.Vector3(xOf(0) - 0.38, 0.05, 0),
            new THREE.Vector3(xOf(targetSlotIdx) + 0.38, 0.05, 0),
          ]}
          color="#34d399"
          lineWidth={3.2}
          transparent
          opacity={0.85}
        />
      )}

      {/* Bonus / Corrected Target Token Block (replaces first rejected slot or appends at end) */}
      <group ref={bonusGroupRef} position={[xOf(targetSlotIdx), 0, 0]} visible={false}>
        <mesh position={[0, 0.52, 0]}>
          <boxGeometry args={[0.68, 1.04, 0.56]} />
          <meshStandardMaterial
            color={CONCEPT_COLORS.positional}
            emissive="#d97706"
            emissiveIntensity={0.55}
            roughness={0.25}
          />
        </mesh>
        {isVerdict && (
          <Html position={[0, -0.22, 0.42]} center>
            <div className="pointer-events-none whitespace-nowrap font-mono text-[9.5px] font-bold text-amber-300">
              ★ {round.emittedTargetToken.trim()}
            </div>
          </Html>
        )}
      </group>
      {isVerdict && (
        <Line
          points={[
            new THREE.Vector3(xOf(targetSlotIdx), 0.85, -0.3),
            new THREE.Vector3(xOf(targetSlotIdx), 1.05, -1.5),
          ]}
          color={CONCEPT_COLORS.positional}
          lineWidth={2.6}
        />
      )}

      <ChapterOrbitControls
        target={[0, 0.75, 0]}
        fitBounds={{
          width: sceneWidth + 0.8,
          height: 4.1,
          elevation: 0.58,
          azimuth: 0.42,
          padding: 1.15,
        }}
      />
    </>
  );
}

/**
 * 3D Speculative Parallel Verification Visualizer with 3-Phase Animation:
 * 1. Drafting: Front Draft Model generates γ candidate tokens one-by-one (sky blue)
 * 2. Parallel Verify: Back Target Model sweeps all γ tokens in 1 single parallel pass (violet wave)
 * 3. Verdict: Accepted (emerald), Rejected (rose), Discarded (slate) + Amber Target bonus/correction token
 */
export function Speculative3DCanvas({ round, onAnimStateChange }: Speculative3DCanvasProps) {
  const [animKey, setAnimKey] = useState(0);
  const [animState, setAnimState] = useState<SpeculativeAnimState>({
    phase: 'drafting',
    draftedCount: 0,
  });

  const handleStateChange = useRef((next: SpeculativeAnimState) => {
    setAnimState(next);
  });

  useEffect(() => {
    handleStateChange.current = (next: SpeculativeAnimState) => {
      setAnimState(next);
      onAnimStateChange?.(next);
    };
  }, [onAnimStateChange]);

  const stableCallback = useRef((next: SpeculativeAnimState) => {
    handleStateChange.current(next);
  }).current;

  const gamma = round.draftTokens.length;

  return (
    <div className="relative h-[340px] w-full overflow-hidden rounded-xl border border-slate-800 bg-[#060913]">
      <Canvas camera={{ position: [2.8, 4.4, 9.6], fov: 38 }} dpr={[1, 2]}>
        <SpeculativeAnimatedScene
          round={round}
          animKey={animKey}
          onAnimStateChange={stableCallback}
        />
      </Canvas>

      {/* Clean Top-Left Live Phase + Model Legend */}
      <div className="pointer-events-none absolute top-2.5 left-2.5 flex flex-wrap items-center gap-1.5 text-[10px] font-mono">
        {animState.phase === 'drafting' && (
          <span className="rounded-md border border-sky-400/60 bg-sky-950/90 px-2 py-0.5 text-sky-200 font-bold">
            1/3 · Drafting Token {Math.max(1, animState.draftedCount)}/{gamma} (Sequential)
          </span>
        )}
        {animState.phase === 'verifying' && (
          <span className="rounded-md border border-violet-400/65 bg-violet-950/90 px-2 py-0.5 text-violet-200 font-bold">
            2/3 · Target Model Verifying All {gamma} Tokens in 1 Parallel Pass…
          </span>
        )}
        {animState.phase === 'verdict' && (
          <span className="rounded-md border border-emerald-500/55 bg-emerald-950/90 px-2 py-0.5 text-emerald-300 font-bold">
            3/3 · Verdict: {round.totalTokensEmitted} Tokens Emitted (1 Target Pass)
          </span>
        )}

        <span className="rounded-md border border-sky-500/35 bg-slate-950/85 px-2 py-0.5 text-sky-300">
          Front: Draft
        </span>
        <span className="rounded-md border border-violet-500/35 bg-slate-950/85 px-2 py-0.5 text-violet-300">
          Back: Target
        </span>
      </div>

      {/* Top-Right Replay Button */}
      <button
        type="button"
        onClick={() => setAnimKey((k) => k + 1)}
        className="absolute top-2.5 right-2.5 inline-flex items-center gap-1 rounded-md border border-slate-700/80 bg-slate-950/90 px-2.5 py-1 font-mono text-[10.5px] font-bold text-slate-200 hover:border-sky-400/60 hover:text-white transition-colors"
      >
        <Play className="h-3 w-3 text-sky-400" />
        <span>Replay</span>
      </button>
      <CanvasControlHint />
    </div>
  );
}
