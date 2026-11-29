import { useEffect, useMemo, useRef } from 'react';
import { useFrame, useThree } from '@react-three/fiber';
import { Html, Line } from '@react-three/drei';
import * as THREE from 'three';
import { computeInteractiveSampling } from '../../data/dataLoader';
import { GenerationStepData } from '../../types/transformer';
import { STAGE_Z } from '../layout';
import { VectorPillar } from '../shared/VectorPillar';
import { useVisualizerStore } from '../../store/useVisualizerStore';

interface LogitsSamplingStageProps {
  step: GenerationStepData;
}

const DISPLAY_COUNT = 14;
const BEAM_ORIGIN = new THREE.Vector3(0, 1.1, -1.9);
const UP_AXIS = new THREE.Vector3(0, 1, 0);
const tempTip = new THREE.Vector3();
const tempMid = new THREE.Vector3();
const tempDir = new THREE.Vector3();
const tempQuat = new THREE.Quaternion();

export function LogitsSamplingStage({ step }: LogitsSamplingStageProps) {
  const activeStage = useVisualizerStore((s) => s.activeStage);
  const setActiveStage = useVisualizerStore((s) => s.setActiveStage);
  const logitsViewMode = useVisualizerStore((s) => s.logitsViewMode);
  const temperature = useVisualizerStore((s) => s.temperature);
  const topK = useVisualizerStore((s) => s.topK);
  const topP = useVisualizerStore((s) => s.topP);
  const sampledTokenId = useVisualizerStore((s) => s.sampledTokenId);
  const isRouletteSpinning = useVisualizerStore((s) => s.isRouletteSpinning);
  const rouletteTargetId = useVisualizerStore((s) => s.rouletteTargetId);
  const samplingSpinCounter = useVisualizerStore((s) => s.samplingSpinCounter);
  const triggerSampleSpin = useVisualizerStore((s) => s.triggerSampleSpin);
  const finishRouletteSpin = useVisualizerStore((s) => s.finishRouletteSpin);
  const logitsAnimTrigger = useVisualizerStore((s) => s.logitsAnimTrigger);
  const isNarrowPhone = useThree((s) => s.size.width < 768);

  const isFocused = activeStage === 'logits-softmax' || activeStage === 'sampling';
  const isOverviewLike = activeStage === 'overview' || activeStage === 'autoregressive';
  // Step 06 shows pure T=1.0 Softmax; Step 07 applies interactive Temperature, Top-K, and Top-P!
  const effectiveTemp = activeStage === 'logits-softmax' ? 1.0 : temperature;

  const barsGroupRef = useRef<THREE.Group>(null);
  const pulsesGroupRef = useRef<THREE.Group>(null);
  const rouletteBeamRef = useRef<THREE.Mesh>(null);
  const rouletteTipOrbRef = useRef<THREE.Mesh>(null);
  const rouletteRingRef = useRef<THREE.Mesh>(null);
  const landingBurstRef = useRef<THREE.Mesh>(null);

  const entranceProgressRef = useRef(1);
  const rouletteAnimRef = useRef<{
    active: boolean;
    elapsed: number;
    duration: number;
    targetId: number;
    burstTimer: number;
  }>({
    active: false,
    elapsed: 0,
    duration: 1.75,
    targetId: step.chosenToken.tokenId,
    burstTimer: 0,
  });

  const z = STAGE_Z.logitsSampling;

  const candidatePositions = useMemo(() => {
    const radius = 4.75;
    return Array.from({ length: DISPLAY_COUNT }, (_, idx) => {
      const spreadAngle = (idx / (DISPLAY_COUNT - 1) - 0.5) * Math.PI * 0.72;
      return {
        bx: Math.sin(spreadAngle) * radius,
        bz: Math.cos(spreadAngle) * radius - 1.75,
        angle: spreadAngle,
      };
    });
  }, []);

  // Trigger staggered scoring & bar-rise animation whenever entering Step 06, replaying, or advancing generation step!
  useEffect(() => {
    if (activeStage === 'logits-softmax') {
      entranceProgressRef.current = -0.22;
      const grp = barsGroupRef.current;
      if (grp) {
        grp.children.forEach((barWrapper) => {
          const mesh = barWrapper.children[0] as THREE.Mesh | undefined;
          if (mesh) {
            mesh.scale.y = 0.02;
            mesh.position.y = 0.11;
          }
        });
      }
    }
  }, [activeStage, logitsAnimTrigger, step.stepIndex]);

  const computed = useMemo(() => {
    return computeInteractiveSampling(
      step.topCandidates.slice(0, 24),
      effectiveTemp,
      topK,
      topP,
      step.topCandidatesProbMass
    ).slice(0, DISPLAY_COUNT);
  }, [step.topCandidates, step.topCandidatesProbMass, effectiveTemp, topK, topP]);

  const computedRef = useRef(computed);
  computedRef.current = computed;
  const activeWinnerId = sampledTokenId ?? step.chosenToken.tokenId;
  const activeWinnerRef = useRef(activeWinnerId);
  activeWinnerRef.current = activeWinnerId;

  // Auto-play the 3D orange roulette sweep upon entering Stage 07 ('sampling') or advancing generation step!
  useEffect(() => {
    if (activeStage === 'sampling') {
      const keptCount = computedRef.current.filter((c) => c.isKept).length;
      rouletteAnimRef.current = {
        active: true,
        elapsed: -0.26, // brief lead-in while camera settles into Stage 07
        duration: keptCount <= 1 ? 0.55 : 1.75,
        targetId: activeWinnerRef.current,
        burstTimer: 0,
      };
    } else {
      rouletteAnimRef.current.active = false;
    }
  }, [activeStage, step.stepIndex]);

  // Also launch roulette sweep immediately whenever "Roll the Dice" (startRouletteSpin) fires!
  useEffect(() => {
    if (isRouletteSpinning && rouletteTargetId !== null) {
      const keptCount = computedRef.current.filter((c) => c.isKept).length;
      rouletteAnimRef.current = {
        active: true,
        elapsed: 0,
        duration: keptCount <= 1 ? 0.55 : 1.78,
        targetId: rouletteTargetId,
        burstTimer: 0,
      };
    }
  }, [isRouletteSpinning, rouletteTargetId, samplingSpinCounter]);

  // Target heights for smooth 60fps morphing
  const effectiveViewMode = activeStage === 'sampling' ? 'softmax' : logitsViewMode;
  const targetHeights = useMemo(() => {
    if (effectiveViewMode === 'logits') {
      return computed.map((c) => Math.max(0.25, c.relativeLogit * 0.36));
    }
    return computed.map((c) => {
      const p = activeStage === 'logits-softmax' ? c.baseProb : c.finalProb;
      return Math.max(0.12, p * 5.2);
    });
  }, [computed, effectiveViewMode, activeStage]);

  // Probability-weighted roulette wheel intervals over kept candidates (high-prob tokens own wider sectors!)
  const rouletteIntervals = useMemo(() => {
    const kept = computed
      .map((c, idx) => ({ idx, tokenId: c.tokenId, prob: c.finalProb, isKept: c.isKept }))
      .filter((item) => item.isKept && item.prob > 0);

    if (kept.length === 0) {
      return [{ idx: 0, tokenId: computed[0]?.tokenId ?? 0, start: 0, end: 1, center: 0.5 }];
    }

    // Blend true probability with a small floor (prob^0.75) so dominant tokens clearly hold the beam longer
    // while smaller kept candidates are still visibly swept across!
    const weights = kept.map((k) => Math.pow(k.prob, 0.75) + 0.03);
    const totalW = weights.reduce((a, b) => a + b, 0) || 1;

    let acc = 0;
    return kept.map((k, i) => {
      const span = weights[i] / totalW;
      const start = acc;
      const end = i === kept.length - 1 ? 1.0 : acc + span;
      acc = end;
      return {
        idx: k.idx,
        tokenId: k.tokenId,
        start,
        end,
        center: (start + end) * 0.5,
      };
    });
  }, [computed]);

  const isRouletteActiveRef = useRef(false);

  useFrame((_, delta) => {
    const dt = Math.min(delta, 0.05);
    const grp = barsGroupRef.current;
    const pulses = pulsesGroupRef.current;

    // 1. Step 06 Entrance Scoring & Bar-Rise Choreography
    if (entranceProgressRef.current < 1) {
      entranceProgressRef.current = Math.min(1, entranceProgressRef.current + dt * 0.52);
      const p = entranceProgressRef.current;

      if (p < 0) {
        if (pulses) pulses.visible = false;
        return;
      }

      if (pulses) {
        pulses.visible = p < 0.45;
        pulses.children.forEach((orb, idx) => {
          const pos = candidatePositions[idx];
          if (!pos) return;
          const delay = idx * 0.015;
          const u = Math.max(0, Math.min(1, (p - delay) / 0.28));
          const ease = u * u * (3 - 2 * u);
          orb.visible = p >= delay && u < 1;
          orb.position.set(
            THREE.MathUtils.lerp(0, pos.bx, ease),
            THREE.MathUtils.lerp(1.1, 0.18, ease),
            THREE.MathUtils.lerp(-1.9, pos.bz, ease)
          );
        });
      }

      if (grp) {
        grp.children.forEach((barWrapper, idx) => {
          const mesh = barWrapper.children[0] as THREE.Mesh | undefined;
          if (!mesh) return;
          const targetH = targetHeights[idx] ?? 0.2;
          const startAt = 0.18 + idx * 0.035;
          const dur = 0.36;
          const u = Math.max(0, Math.min(1, (p - startAt) / dur));
          const smoothRise = 1 - Math.pow(1 - u, 3);
          const nextH = Math.max(0.02, targetH * smoothRise);
          mesh.scale.y = nextH;
          mesh.position.y = nextH * 0.5 + 0.1;
        });
      }
      return;
    }

    if (pulses) pulses.visible = false;

    // 2. Step 07 Orange Roulette Sweep Calculation
    const rAnim = rouletteAnimRef.current;
    let pointerIdx = Math.max(
      0,
      computed.findIndex((c) => c.tokenId === activeWinnerId)
    );
    let pointerTipX = candidatePositions[pointerIdx]?.bx ?? 0;
    let pointerTipZ = candidatePositions[pointerIdx]?.bz ?? 2.8;

    if (rAnim.active) {
      isRouletteActiveRef.current = true;
      rAnim.elapsed += dt;
      const clampedElapsed = Math.max(0, rAnim.elapsed);
      const rawT = Math.min(1, clampedElapsed / rAnim.duration);
      // Roulette wheel friction deceleration: fast back-and-forth sweeps slowing down smoothly onto the winner!
      const ease = 1 - Math.pow(1 - rawT, 3.4);

      const winSector =
        rouletteIntervals.find((s) => s.tokenId === rAnim.targetId) ?? rouletteIntervals[0];
      const targetU = winSector?.center ?? 0.5;

      // 4 back-and-forth passes (0->1->0->1->0->targetU) so the orange line sweeps smoothly without teleport jumps!
      const totalTravel = rouletteIntervals.length <= 1 ? targetU : 4.0 + targetU;
      const d = ease * totalTravel;
      const pass = Math.floor(d);
      const frac = d - pass;
      const wheelU = pass % 2 === 0 ? frac : 1 - frac;

      // Find which probability-weighted sector `wheelU` currently falls inside
      let activeSectorIdx = 0;
      for (let s = 0; s < rouletteIntervals.length; s++) {
        if (wheelU <= rouletteIntervals[s].end || s === rouletteIntervals.length - 1) {
          activeSectorIdx = s;
          break;
        }
      }
      const curSector = rouletteIntervals[activeSectorIdx];
      pointerIdx = curSector.idx;

      // Smoothly glide the orange line tip across the semi-circle arc between adjacent kept candidates!
      const sectorLocalT =
        (wheelU - curSector.start) / Math.max(0.0001, curSector.end - curSector.start);
      const prevIdx = rouletteIntervals[Math.max(0, activeSectorIdx - 1)].idx;
      const nextIdx =
        rouletteIntervals[Math.min(rouletteIntervals.length - 1, activeSectorIdx + 1)].idx;

      let interpAngle = candidatePositions[pointerIdx]?.angle ?? 0;
      const curAngle = candidatePositions[pointerIdx]?.angle ?? 0;
      if (sectorLocalT < 0.5 && activeSectorIdx > 0) {
        const leftMidAngle = ((candidatePositions[prevIdx]?.angle ?? curAngle) + curAngle) * 0.5;
        interpAngle = THREE.MathUtils.lerp(leftMidAngle, curAngle, sectorLocalT / 0.5);
      } else if (sectorLocalT >= 0.5 && activeSectorIdx < rouletteIntervals.length - 1) {
        const rightMidAngle = ((candidatePositions[nextIdx]?.angle ?? curAngle) + curAngle) * 0.5;
        interpAngle = THREE.MathUtils.lerp(curAngle, rightMidAngle, (sectorLocalT - 0.5) / 0.5);
      }
      // Lock tightly onto exact winner center in final 8% of spin
      if (rawT > 0.92) {
        const lockBlend = (rawT - 0.92) / 0.08;
        const winAngle = candidatePositions[winSector.idx]?.angle ?? interpAngle;
        interpAngle = THREE.MathUtils.lerp(interpAngle, winAngle, lockBlend);
        pointerIdx = winSector.idx;
      }

      pointerTipX = Math.sin(interpAngle) * 4.75;
      pointerTipZ = Math.cos(interpAngle) * 4.75 - 1.75;

      if (rawT >= 1) {
        rAnim.active = false;
        isRouletteActiveRef.current = false;
        rAnim.burstTimer = 0.001;
        if (useVisualizerStore.getState().isRouletteSpinning) {
          finishRouletteSpin(rAnim.targetId);
        }
      }
    } else if (rAnim.burstTimer > 0) {
      rAnim.burstTimer = Math.min(1, rAnim.burstTimer + dt * 2.2);
      if (rAnim.burstTimer >= 1) {
        rAnim.burstTimer = 0;
      }
    }

    // Update 3D Orange Roulette Laser Beam + Tip Ring + Landing Shockwave!
    const showRouletteVisual = activeStage === 'sampling' || rAnim.active;
    const beam = rouletteBeamRef.current;
    const tipOrb = rouletteTipOrbRef.current;
    const tipRing = rouletteRingRef.current;
    const burst = landingBurstRef.current;

    if (beam && tipOrb && tipRing) {
      beam.visible = showRouletteVisual;
      tipOrb.visible = showRouletteVisual;
      tipRing.visible = showRouletteVisual;

      if (showRouletteVisual) {
        tempTip.set(pointerTipX, 0.22, pointerTipZ);
        tempDir.subVectors(tempTip, BEAM_ORIGIN);
        const len = tempDir.length();
        tempMid.addVectors(BEAM_ORIGIN, tempTip).multiplyScalar(0.5);

        beam.position.copy(tempMid);
        tempQuat.setFromUnitVectors(UP_AXIS, tempDir.normalize());
        beam.quaternion.copy(tempQuat);
        const beamRadius = rAnim.active ? 1.45 : 1.0;
        beam.scale.set(beamRadius, len, beamRadius);

        tipOrb.position.set(pointerTipX, 0.24, pointerTipZ);
        tipOrb.scale.setScalar(rAnim.active ? 1.35 : 1.0);

        tipRing.position.set(pointerTipX, 0.06, pointerTipZ);
        tipRing.scale.setScalar(rAnim.active ? 1.18 : 1.0);
      }
    }

    if (burst) {
      if (rAnim.burstTimer > 0 && showRouletteVisual) {
        burst.visible = true;
        burst.position.set(pointerTipX, 0.08, pointerTipZ);
        const b = rAnim.burstTimer;
        burst.scale.setScalar(0.8 + b * 2.6);
        (burst.material as THREE.MeshBasicMaterial).opacity = (1 - b) * 0.9;
      } else {
        burst.visible = false;
      }
    }

    // 3. Smoothly morph bar heights + live orange highlight on whichever bar the roulette beam is currently touching!
    if (!grp) return;
    const alpha = 1 - Math.exp(-6.5 * dt);
    grp.children.forEach((barWrapper, idx) => {
      const mesh = barWrapper.children[0] as THREE.Mesh | undefined;
      if (!mesh) return;
      const mat = mesh.material as THREE.MeshStandardMaterial;
      const cand = computed[idx];
      const dimmed = activeStage === 'sampling' && cand && !cand.isKept;

      const isSweptNow = rAnim.active && idx === pointerIdx && !dimmed;
      const isSettledWinner = !rAnim.active && cand?.tokenId === activeWinnerId && !dimmed;

      const targetH = (targetHeights[idx] ?? 0.2) * (isSweptNow ? 1.08 : 1.0);
      const curH = mesh.scale.y;
      const nextH = THREE.MathUtils.lerp(curH, targetH, isSweptNow ? 0.45 : alpha);
      mesh.scale.y = nextH;
      mesh.position.y = nextH * 0.5 + 0.1;

      const xzScale = isSweptNow ? 1.16 : isSettledWinner && activeStage === 'sampling' ? 1.08 : 1.0;
      mesh.scale.x = THREE.MathUtils.lerp(mesh.scale.x, xzScale, 0.35);
      mesh.scale.z = THREE.MathUtils.lerp(mesh.scale.z, xzScale, 0.35);

      if (mat && !dimmed) {
        if (isSweptNow) {
          mat.color.set('#fb923c');
          mat.emissive.set('#f97316');
          mat.emissiveIntensity = 0.95;
        } else if (isSettledWinner) {
          mat.color.set('#fb923c');
          mat.emissive.set('#ea580c');
          mat.emissiveIntensity = 0.65;
        } else {
          mat.color.set(effectiveViewMode === 'logits' ? '#38bdf8' : '#22d3ee');
          mat.emissive.set('#000000');
          mat.emissiveIntensity = 0;
        }
      }
    });
  });

  return (
    <group position={[0, 0, z]}>
      {/* Amphitheater Platform */}
      <mesh position={[0, -0.08, 0.5]}>
        <cylinderGeometry args={[6.1, 6.4, 0.16, 48]} />
        <meshStandardMaterial color="#0b192c" roughness={0.55} metalness={0.35} />
      </mesh>

      {/* Stage Header */}
      {(isFocused || activeStage === 'overview') && (
        <Html
          position={activeStage === 'overview' ? [5.8, 2.35, 0] : [0, 5.4, -2.0]}
          center
          zIndexRange={[12, 0]}
        >
          <div
            onClick={() => setActiveStage('sampling')}
            className="cursor-pointer flex flex-col items-center gap-1 whitespace-nowrap group"
          >
            <span className="max-w-[92vw] truncate rounded-full bg-slate-950/92 group-hover:bg-cyan-950 border border-cyan-400/65 px-3 py-1 text-[11px] font-bold tracking-wide text-cyan-200 shadow-lg transition-colors">
              {isOverviewLike
                ? '06–07 · Logits & Sampling'
                : activeStage === 'sampling'
                  ? `STEP 07 · Sampling (T=${temperature.toFixed(2)} · Top-K=${topK} · Top-P=${topP.toFixed(2)})`
                  : `STEP 06–07 · Unembedding → ${logitsViewMode === 'logits' ? 'Raw Logit Scores' : 'Softmax Probabilities'}`}
            </span>
            {isFocused && !isNarrowPhone && (
              <span className="text-xs text-slate-300 bg-slate-900/90 px-2.5 py-0.5 rounded-md border border-slate-700/60">
                {activeStage === 'sampling'
                  ? 'Roll the dice to spin the orange probability pointer—taller towers own wider slices of the wheel!'
                  : 'The final 768D hidden vector is scored against all 50,257 vocabulary tokens to rank next-word candidates'}
              </span>
            )}
          </div>
        </Html>
      )}

      {/* Final LayerNorm Hidden Vector at Center-Back */}
      <group position={[0, 0, -1.9]}>
        <VectorPillar
          values={step.finalHiddenSlice}
          position={[0, 0.15, 0]}
          height={2.2}
          width={0.44}
          depth={0.44}
          maxAbs={2.2}
          positiveColor="#22d3ee"
          negativeColor="#f472b6"
          isSelected
        />
        {isFocused && (
          <Html position={[0, 2.65, 0]} center distanceFactor={14} zIndexRange={[8, 0]}>
            <div className="pointer-events-none whitespace-nowrap rounded bg-cyan-950/90 border border-cyan-500/40 px-2 py-0.5 font-mono text-[10px] text-cyan-200">
              ln_f(h_last) [768D]
            </div>
          </Html>
        )}
      </group>

      {/* 3D Sweeping Orange Roulette Pointer Beam + Tip Target Ring + Landing Shockwave */}
      <mesh ref={rouletteBeamRef} visible={false}>
        <cylinderGeometry args={[0.045, 0.045, 1, 12]} />
        <meshBasicMaterial color="#fb923c" />
      </mesh>
      <mesh ref={rouletteTipOrbRef} visible={false}>
        <sphereGeometry args={[0.14, 16, 16]} />
        <meshBasicMaterial color="#fdba74" />
      </mesh>
      <mesh ref={rouletteRingRef} rotation={[-Math.PI / 2, 0, 0]} visible={false}>
        <ringGeometry args={[0.42, 0.56, 28]} />
        <meshBasicMaterial color="#fb923c" side={THREE.DoubleSide} />
      </mesh>
      <mesh ref={landingBurstRef} rotation={[-Math.PI / 2, 0, 0]} visible={false}>
        <ringGeometry args={[0.45, 0.68, 32]} />
        <meshBasicMaterial color="#fdba74" transparent opacity={0.85} side={THREE.DoubleSide} />
      </mesh>

      {/* Scoring Fan-Out Energy Beads (shoot from ln_f(h_last) to each candidate slot when entering Step 06!) */}
      <group ref={pulsesGroupRef} visible={false}>
        {candidatePositions.map((_, idx) => (
          <mesh key={`score-pulse-${idx}`}>
            <sphereGeometry args={[idx === 0 ? 0.14 : 0.1, 14, 14]} />
            <meshBasicMaterial color={idx === 0 ? '#fb923c' : '#22d3ee'} />
          </mesh>
        ))}
      </group>

      {/* Semi-circle of Top Candidate Towers */}
      <group ref={barsGroupRef}>
        {computed.map((cand, idx) => {
          const { bx, bz } = candidatePositions[idx] ?? { bx: 0, bz: 0 };

          const isWinner = !isRouletteSpinning && cand.tokenId === activeWinnerId;
          const isActualNext = cand.tokenId === step.chosenToken.tokenId;
          const dimmed = activeStage === 'sampling' && !cand.isKept;

          const barColor = dimmed
            ? '#1e293b'
            : isWinner
              ? '#fb923c'
              : effectiveViewMode === 'logits'
                ? '#38bdf8'
                : '#22d3ee';

          const shownProb = activeStage === 'logits-softmax' ? cand.baseProb : cand.finalProb;

          return (
            <group key={cand.tokenId} position={[bx, 0, bz]}>
              {/* Animated 3D Bar Mesh (children[0] scaled & highlighted by useFrame) */}
              <mesh
                position={[0, 0.5, 0]}
                onClick={(e) => {
                  e.stopPropagation();
                  triggerSampleSpin(cand.tokenId);
                }}
                onPointerOver={() => {
                  document.body.style.cursor = 'pointer';
                }}
                onPointerOut={() => {
                  document.body.style.cursor = 'auto';
                }}
              >
                <boxGeometry args={[0.56, 1, 0.56]} />
                <meshStandardMaterial
                  color={barColor}
                  emissive={isWinner && !dimmed ? '#ea580c' : '#000000'}
                  emissiveIntensity={isWinner && !dimmed ? 0.65 : 0}
                  roughness={0.25}
                  metalness={0.3}
                  transparent={dimmed}
                  opacity={dimmed ? 0.32 : 0.96}
                />
              </mesh>

              {/* Background projection ray from h_last to candidate tower */}
              <Line
                points={[
                  [-bx, 1.1, -1.9 - bz],
                  [0, 0.15, 0],
                ]}
                color={
                  isWinner && activeStage !== 'sampling'
                    ? '#fb923c'
                    : dimmed
                      ? '#1e293b'
                      : '#164e63'
                }
                lineWidth={isWinner && activeStage !== 'sampling' ? 2.2 : 0.9}
                transparent
                opacity={dimmed ? 0.2 : 0.55}
              />

              {/* Candidate Label & Score/Probability Pill */}
              {isFocused && (
                <Html
                  position={[0, -0.25, 0.55]}
                  center
                  distanceFactor={18}
                  zIndexRange={[8, 0]}
                >
                  <div
                    onClick={() => triggerSampleSpin(cand.tokenId)}
                    className={`cursor-pointer rounded-md px-1.5 py-0.5 text-center transition-all whitespace-nowrap ${
                      isWinner
                        ? 'bg-orange-500/30 border border-orange-400 text-orange-100 scale-105 font-bold shadow-lg'
                        : dimmed
                          ? 'bg-slate-950/60 text-slate-600 line-through border border-slate-800/50'
                          : 'bg-slate-900/85 text-slate-200 border border-slate-700/60 hover:border-cyan-400/60'
                    }`}
                  >
                    <div className="font-mono text-[10px]">{cand.visibleToken}</div>
                    <div className="font-mono text-[9px] text-cyan-300">
                      {effectiveViewMode === 'logits'
                        ? `${cand.rawLogit.toFixed(1)}`
                        : dimmed
                          ? 'CUT'
                          : `${(shownProb * 100).toFixed(1)}%`}
                    </div>
                    {isActualNext && (
                      <div className="text-[8px] text-emerald-300 font-semibold">★ Picked</div>
                    )}
                  </div>
                </Html>
              )}

              {/* Crisp Native-Size Winner Callout in Overview Mode */}
              {activeStage === 'overview' && isActualNext && (
                <Html position={[0, -0.55, 0.9]} center zIndexRange={[12, 0]}>
                  <div
                    onClick={() => setActiveStage('sampling')}
                    className="cursor-pointer rounded-full bg-orange-950/95 hover:bg-orange-900 border border-orange-400/80 px-2.5 py-1 font-mono text-[11px] font-bold text-orange-100 whitespace-nowrap shadow-lg"
                  >
                    ★ Next: &lsquo;{cand.visibleToken}&rsquo; ({(cand.baseProb * 100).toFixed(1)}%)
                  </div>
                </Html>
              )}
            </group>
          );
        })}
      </group>
    </group>
  );
}
