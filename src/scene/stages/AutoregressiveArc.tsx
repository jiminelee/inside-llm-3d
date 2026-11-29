import { useMemo, useRef } from 'react';
import { useFrame } from '@react-three/fiber';
import { Html, QuadraticBezierLine } from '@react-three/drei';
import * as THREE from 'three';
import { GenerationStepData } from '../../types/transformer';
import { getTokenX, STAGE_Z } from '../layout';
import { useVisualizerStore } from '../../store/useVisualizerStore';

interface AutoregressiveArcProps {
  step: GenerationStepData;
}

export function AutoregressiveArc({ step }: AutoregressiveArcProps) {
  const activeStage = useVisualizerStore((s) => s.activeStage);
  const promptBundle = useVisualizerStore((s) => s.promptBundle);
  const stepIndex = useVisualizerStore((s) => s.stepIndex);
  const arAnim = useVisualizerStore((s) => s.arAnim);
  const advanceArAnim = useVisualizerStore((s) => s.advanceArAnim);
  const nextGenerationStep = useVisualizerStore((s) => s.nextGenerationStep);

  const orbRef = useRef<THREE.Group>(null);
  const waveRef = useRef<THREE.Group>(null);
  const shockwaveRef = useRef<THREE.Mesh>(null);

  const isAutoregStage = activeStage === 'autoregressive';
  const isFinalStep = promptBundle ? stepIndex >= promptBundle.steps.length - 1 : false;

  // Determine landing X slot: during 'sampling'/'returning', target slot is step.seqLen;
  // once stepCommitted (phase === 'forwarding'), the newly added token sits at step.seqLen - 1!
  const landingTokenIdx = arAnim?.stepCommitted ? step.seqLen - 1 : step.seqLen;
  const landingTotalLen = arAnim?.stepCommitted ? step.seqLen : step.seqLen + 1;

  const startPos = useMemo(
    () => new THREE.Vector3(0, 2.2, STAGE_Z.logitsSampling + 1.8),
    []
  );
  const endX = useMemo(
    () => getTokenX(landingTokenIdx, landingTotalLen),
    [landingTokenIdx, landingTotalLen]
  );
  const midPos = useMemo(
    () => new THREE.Vector3(endX * 0.35 + 3.2, 8.4, 0.5),
    [endX]
  );
  const endPos = useMemo(
    () => new THREE.Vector3(endX, 1.72, STAGE_Z.tokenizer),
    [endX]
  );

  const curve = useMemo(
    () => new THREE.QuadraticBezierCurve3(startPos, midPos, endPos),
    [startPos, midPos, endPos]
  );

  useFrame((_, delta) => {
    if (arAnim?.active) {
      advanceArAnim(delta);
    }

    const latestAnim = useVisualizerStore.getState().arAnim;
    const orb = orbRef.current;
    const wave = waveRef.current;
    const shock = shockwaveRef.current;

    if (latestAnim?.active) {
      const p = latestAnim.progress;
      if (orb) {
        orb.visible = p < 0.72;
        if (p < 0.24) {
          // Phase 1 ('sampling'): Rise up with excitement at Step 07 (Z = +26)!
          const sub = p / 0.24;
          orb.position.set(startPos.x, 1.4 + sub * 1.4, startPos.z);
          const pulse = 1 + Math.sin(sub * Math.PI * 3) * 0.22;
          orb.scale.setScalar(pulse);
        } else if (p < 0.68) {
          // Phase 2 ('returning'): Smoothly fly along the overhead Bezier arc from Z=+26 -> Z=-25!
          const sub = (p - 0.24) / (0.68 - 0.24);
          const ease = sub < 0.5 ? 4 * sub * sub * sub : 1 - Math.pow(-2 * sub + 2, 3) / 2;
          curve.getPoint(ease, orb.position);
          orb.scale.setScalar(1.25);
        } else {
          orb.position.copy(endPos);
          orb.scale.setScalar(1.0);
        }
      }

      // Landing shockwave ring right as token docks at Step 01 (0.66 -> 0.82)
      if (shock) {
        if (p >= 0.66 && p <= 0.86) {
          shock.visible = true;
          const sProg = (p - 0.66) / 0.2;
          shock.scale.setScalar(0.6 + sProg * 3.2);
          (shock.material as THREE.MeshBasicMaterial).opacity = (1 - sProg) * 0.9;
        } else {
          shock.visible = false;
        }
      }

      // Phase 3 ('forwarding', 0.68 -> 1.0): Sweep glowing forward wave bar from Z=-25 -> Z=+26!
      if (wave) {
        if (p >= 0.68) {
          wave.visible = true;
          const fSub = (p - 0.68) / 0.32;
          const easeF = 1 - Math.pow(1 - fSub, 2);
          wave.position.z = THREE.MathUtils.lerp(STAGE_Z.tokenizer, STAGE_Z.logitsSampling, easeF);
        } else {
          wave.visible = false;
        }
      }
    } else {
      // Idle state: keep anchor steady (no bouncing green ball!)
      if (orb) {
        orb.visible = isAutoregStage;
        orb.position.copy(startPos);
        orb.scale.setScalar(1.0);
      }
      if (wave) wave.visible = false;
      if (shock) shock.visible = false;
    }
  });

  const activeTokenText = arAnim?.active ? arAnim.tokenLabel : step.chosenToken.visibleToken;

  return (
    <group>
      {/* Sweeping Overhead Return Sky-Arc from Step 07 (Z=+26) back to Step 01 (Z=-25) */}
      <QuadraticBezierLine
        start={[startPos.x, startPos.y, startPos.z]}
        mid={[midPos.x, midPos.y, midPos.z]}
        end={[endPos.x, endPos.y, endPos.z]}
        color={arAnim?.phase === 'returning' ? '#34d399' : isAutoregStage ? '#4ade80' : '#334155'}
        lineWidth={arAnim?.phase === 'returning' ? 4.5 : isAutoregStage ? 2.8 : 1.4}
        dashed
        dashSize={0.7}
        gapSize={0.35}
        transparent
        opacity={arAnim?.active || isAutoregStage ? 0.92 : 0.38}
      />

      {/* Mid-arc directional label in Autoregressive stage — Crisp native font size (no distanceFactor shrinking!) */}
      {isAutoregStage && !arAnim?.active && (
        <Html position={[3.2, 6.2, 4.5]} center zIndexRange={[13, 0]}>
          <div className="pointer-events-none whitespace-nowrap rounded-full bg-slate-950/95 border border-emerald-400/70 px-3.5 py-1 text-xs font-bold text-emerald-200 shadow-xl">
            ⤴ Autoregressive Return Loop (Step 07 → Step 01)
          </div>
        </Html>
      )}

      {/* LIVE 3-PHASE NARRATOR BANNER DURING ANIMATION — Crisp native font size */}
      {arAnim?.active && (
        <Html position={[3.2, 6.4, 4.5]} center zIndexRange={[16, 0]}>
          <div className="pointer-events-none rounded-2xl bg-slate-950/95 border-2 border-emerald-400 px-4 py-2 text-center shadow-2xl whitespace-nowrap">
            <div className="flex items-center justify-center gap-1.5 text-[11px] font-bold mb-1">
              <span
                className={`rounded-full px-2 py-0.5 ${
                  arAnim.phase === 'sampling'
                    ? 'bg-amber-500 text-slate-950'
                    : 'bg-slate-800 text-slate-400'
                }`}
              >
                ① Pick Output Token
              </span>
              <span className="text-slate-500">→</span>
              <span
                className={`rounded-full px-2 py-0.5 ${
                  arAnim.phase === 'returning'
                    ? 'bg-emerald-400 text-slate-950'
                    : 'bg-slate-800 text-slate-400'
                }`}
              >
                ② Append to Prompt
              </span>
              <span className="text-slate-500">→</span>
              <span
                className={`rounded-full px-2 py-0.5 ${
                  arAnim.phase === 'forwarding'
                    ? 'bg-cyan-400 text-slate-950'
                    : 'bg-slate-800 text-slate-400'
                }`}
              >
                ③ Forward Pass (01→07)!
              </span>
            </div>
            <div className="text-xs font-mono font-bold text-white">
              {arAnim.phase === 'sampling' &&
                `Step 07 sampled '${arAnim.tokenLabel}' (${(arAnim.tokenProb * 100).toFixed(1)}%) as the next token!`}
              {arAnim.phase === 'returning' &&
                `Flying '${arAnim.tokenLabel}' back to the end of the input sequence in Step 01…`}
              {arAnim.phase === 'forwarding' &&
                `Running the extended prompt through Steps 01–07 to predict the token after '${arAnim.tokenLabel}'!`}
            </div>
          </div>
        </Html>
      )}

      {/* Travelling Next-Token Capsule Orb (sphere shown ONLY during active flight animation!) */}
      <group ref={orbRef}>
        {arAnim?.active && (
          <mesh>
            <sphereGeometry args={[0.48, 24, 24]} />
            <meshBasicMaterial color={arAnim.phase === 'sampling' ? '#fbbf24' : '#4ade80'} />
          </mesh>
        )}

        {(isAutoregStage || arAnim?.active) && (
          <Html position={[0, -1.35, 1.8]} center zIndexRange={[14, 0]}>
            <button
              onClick={() => nextGenerationStep()}
              className="cursor-pointer whitespace-nowrap rounded-full bg-emerald-950/95 hover:bg-emerald-900 border-2 border-emerald-400 px-3 py-1 font-mono text-xs font-bold text-emerald-100 shadow-xl"
            >
              {arAnim?.active
                ? `🚀 Sending '${activeTokenText}'`
                : isFinalStep
                  ? `↺ Reset to Step #1`
                  : `Ready: '${activeTokenText}' (Click for +1 Token ▶)`}
            </button>
          </Html>
        )}
      </group>

      {/* Landing Shockwave Ring at Step 01 when token docks */}
      <mesh
        ref={shockwaveRef}
        position={[endPos.x, 0.2, STAGE_Z.tokenizer]}
        rotation={[-Math.PI / 2, 0, 0]}
        visible={false}
      >
        <ringGeometry args={[0.5, 0.95, 32]} />
        <meshBasicMaterial color="#4ade80" transparent opacity={0.85} side={THREE.DoubleSide} />
      </mesh>

      {/* Phase 3 Forward Computation Wavefront Bar sweeping from Step 01 (-25) -> Step 07 (+26) */}
      <group ref={waveRef} position={[0, 0.35, STAGE_Z.tokenizer]} visible={false}>
        <mesh>
          <boxGeometry args={[22, 0.45, 0.85]} />
          <meshBasicMaterial color="#22d3ee" transparent opacity={0.55} />
        </mesh>
        <pointLight intensity={3.5} distance={14} color="#22d3ee" />
      </group>

      {/* Destination Slot Marker at Step 01 (Z = -25) */}
      <group position={[endPos.x, endPos.y, endPos.z]}>
        <mesh
          onClick={(e) => {
            e.stopPropagation();
            nextGenerationStep();
          }}
        >
          <boxGeometry args={[1.32, 0.78, 0.36]} />
          <meshBasicMaterial
            color="#4ade80"
            transparent
            opacity={arAnim?.phase === 'returning' ? 0.55 : 0.22}
          />
        </mesh>

        {isAutoregStage && !arAnim?.active && !isFinalStep && (
          <Html position={[0, -1.25, 0]} center zIndexRange={[13, 0]}>
            <div className="pointer-events-none whitespace-nowrap rounded-lg bg-slate-950/95 border border-emerald-400/75 px-2.5 py-1 font-mono text-xs font-bold text-emerald-200 shadow-xl">
              🏁 Step 01 · Next Slot #{step.seqLen}
            </div>
          </Html>
        )}
      </group>
    </group>
  );
}
