import { useEffect, useMemo, useRef } from 'react';
import { useFrame, useThree } from '@react-three/fiber';
import { Html, Line, QuadraticBezierLine } from '@react-three/drei';
import * as THREE from 'three';
import { GenerationStepData } from '../../types/transformer';
import { getTokenX, STAGE_Z } from '../layout';
import { VectorPillar } from '../shared/VectorPillar';
import { useVisualizerStore } from '../../store/useVisualizerStore';

interface FFNStageProps {
  step: GenerationStepData;
}

const Z_IN = -1.55;
const Z_MID = 0.0;
const Z_OUT = 1.55;

const H_SHORT = 1.25; // 768D compact height
const H_TALL = 3.65; // 3,072D (4x expanded!) dramatic height

export function FFNStage({ step }: FFNStageProps) {
  const activeStage = useVisualizerStore((s) => s.activeStage);
  const setActiveStage = useVisualizerStore((s) => s.setActiveStage);
  const selectedTokenIndex = useVisualizerStore((s) => s.selectedTokenIndex);
  const setSelectedTokenIndex = useVisualizerStore((s) => s.setSelectedTokenIndex);
  const selectedLayer = useVisualizerStore((s) => s.selectedLayer);
  const setSelectedLayer = useVisualizerStore((s) => s.setSelectedLayer);
  const ffnAnimTrigger = useVisualizerStore((s) => s.ffnAnimTrigger);
  const ffnResidualBlend = useVisualizerStore((s) => s.ffnResidualBlend);
  const isNarrowPhone = useThree((s) => s.size.width < 768);

  const isFocused = activeStage === 'ffn';
  const isOverviewLike = activeStage === 'overview' || activeStage === 'autoregressive';
  const isPastStage = !isFocused && !isOverviewLike;
  const z = STAGE_Z.ffn;
  const safeTokenIdx = Math.min(selectedTokenIndex, step.seqLen - 1);
  const layerData = step.layers[selectedLayer] ?? step.layers[11];
  const lastTokenX = getTokenX(step.seqLen - 1, step.seqLen);
  const selectedX = getTokenX(safeTokenIdx, step.seqLen);

  // Reconstruct x_mid (768D input to FFN) and blended output (x_mid + ffnResidualBlend * ffnDelta)
  const { inputSlices, blendedOutputSlices } = useMemo(() => {
    const ins: number[][] = [];
    const outs: number[][] = [];
    step.tokens.forEach((_, idx) => {
      const post = layerData.residPostSlice[idx] ?? [];
      const delta = layerData.ffnTokens[idx]?.ffnDeltaSlice ?? [];
      const xIn = post.map((pVal, cIdx) => pVal - (delta[cIdx] ?? 0));
      const xOut = xIn.map((inVal, cIdx) => inVal + ffnResidualBlend * (delta[cIdx] ?? 0) * 1.45);
      ins.push(xIn);
      outs.push(xOut);
    });
    return { inputSlices: ins, blendedOutputSlices: outs };
  }, [step.tokens, layerData, ffnResidualBlend]);

  // Animated Morphing Pulse Bar showing a 768D vector stretching 4x to 3,072D and shrinking back to 768D!
  const morphPulseRef = useRef<THREE.Group>(null);
  const animTimerRef = useRef(0);

  useEffect(() => {
    animTimerRef.current = -0.15;
  }, [isFocused, ffnAnimTrigger, safeTokenIdx, selectedLayer, step.stepIndex]);

  useFrame((_, delta) => {
    const pulse = morphPulseRef.current;
    if (!pulse || !isFocused) return;

    // Loop smoothly with gentle envelope at start & end so the pulse never snaps back abruptly!
    animTimerRef.current += Math.min(delta, 0.05) * 0.38;
    if (animTimerRef.current > 1.3) {
      animTimerRef.current = 0;
    }
    const raw = animTimerRef.current;
    if (raw < 0) {
      pulse.visible = false;
      return;
    }
    const t = Math.min(1, raw);

    let zCurr = Z_IN;
    let scaleY = 1.0;

    if (t < 0.5) {
      const sub = t / 0.5;
      const ease = sub * sub * (3 - 2 * sub);
      zCurr = THREE.MathUtils.lerp(Z_IN, Z_MID, ease);
      scaleY = THREE.MathUtils.lerp(1.0, H_TALL / H_SHORT, ease);
    } else {
      const sub = (t - 0.5) / 0.5;
      const ease = sub * sub * (3 - 2 * sub);
      zCurr = THREE.MathUtils.lerp(Z_MID, Z_OUT, ease);
      scaleY = THREE.MathUtils.lerp(H_TALL / H_SHORT, 1.0, ease);
    }

    const envIn = Math.min(1, raw / 0.12);
    const envOut = raw > 1.02 ? Math.max(0, 1 - (raw - 1.02) / 0.26) : 1;
    const env = envIn * envOut;

    pulse.visible = env > 0.02;
    pulse.position.set(selectedX, 0.16, zCurr);
    pulse.scale.set(1.08 * env, Math.max(0.05, scaleY), 1.08 * env);
  });

  const selFfn = layerData.ffnTokens[safeTokenIdx];
  const selTok = step.tokens[safeTokenIdx];

  const milestoneLayers = [
    { layer: 1, tag: 'Early L1 (Grammar)' },
    { layer: 5, tag: 'Mid L5 (Context)' },
    { layer: 9, tag: 'Late L9 (Narrowing)' },
    { layer: 11, tag: 'Final L11 (Answer)' },
  ];

  return (
    <group position={[0, 0, z]}>
      {/* Platform (Solid opaque in past stages — zero alpha blur!) */}
      <mesh position={[0, -0.08, 0]}>
        <boxGeometry args={[Math.max(15, step.seqLen * 1.65 + 3.0), 0.14, 4.6]} />
        <meshStandardMaterial
          color={isPastStage ? '#120b17' : '#1d0f24'}
          roughness={0.65}
          metalness={0.25}
        />
      </mesh>

      {/* Stage Banner */}
      {(isFocused || activeStage === 'overview') && (
        <Html
          position={
            isOverviewLike
              ? [Math.min(-6.2, getTokenX(0, step.seqLen) - 1.2), 3.1, 0]
              : [selectedX, 5.85, -0.8]
          }
          center
          zIndexRange={[12, 0]}
        >
          <div
            onClick={() => setActiveStage('ffn')}
            className="cursor-pointer flex flex-col items-center gap-0.5 whitespace-nowrap group"
          >
            <span className="max-w-[92vw] truncate rounded-full bg-slate-950/92 group-hover:bg-pink-950 border border-pink-400/65 px-3 py-1 text-[11px] font-bold tracking-wide text-pink-200 shadow-lg transition-colors">
              {isOverviewLike
                ? '05 · FFN / MLP (4× Expand)'
                : isNarrowPhone
                  ? 'STEP 05 · FFN (768D → 3,072D → 768D)'
                  : 'STEP 05 · Feed-Forward Network (768D → 3,072D Expand → 768D Compress + Residual)'}
            </span>
          </div>
        </Html>
      )}

      {/* ABOVE SELECTED TOKEN: Expand -> Compress Architecture Strip + Layer Prediction Evolution */}
      {isFocused && selFfn && selTok && (
        <Html position={[selectedX, 4.75, -0.3]} center distanceFactor={13.5} zIndexRange={[10, 0]}>
          <div className="rounded-2xl bg-slate-950/95 border border-pink-500/50 px-4 py-2.5 shadow-2xl backdrop-blur-md space-y-2">
            {/* Top row: Clear visual schematic of 768 -> 3,072 (4x) -> 768 */}
            <div className="flex items-center justify-center gap-2 text-[11px] font-mono whitespace-nowrap">
              <div className="rounded-lg bg-sky-500/20 border border-sky-400/50 px-2.5 py-1 text-sky-200">
                <span className="font-bold">768D</span> Input
              </div>
              <span className="text-pink-300 font-bold">── ×4 Expand ──▶</span>
              <div className="rounded-lg bg-pink-500/30 border-2 border-pink-400 px-3 py-1 text-pink-100 font-extrabold shadow">
                3,072D Hidden Workspace
              </div>
              <span className="text-cyan-300 font-bold">── ÷4 Compress ──▶</span>
              <div className="rounded-lg bg-emerald-500/20 border border-emerald-400/50 px-2.5 py-1 text-emerald-200">
                <span className="font-bold">768D</span> + Residual
              </div>
            </div>

            {/* Bottom row: Layer-by-Layer Prediction Evolution */}
            <div className="pt-1.5 border-t border-slate-800/90 flex items-center justify-center gap-1.5">
              <span className="text-[10px] font-semibold text-slate-300 mr-1 whitespace-nowrap">
                🧠 Top Guess by Layer:
              </span>
              {milestoneLayers.map(({ layer, tag }) => {
                const top1 = step.layers[layer]?.logitLensTop[0];
                if (!top1) return null;
                const isCur = layer === selectedLayer;
                return (
                  <button
                    key={layer}
                    onClick={() => setSelectedLayer(layer)}
                    className={`flex items-center gap-1.5 rounded-lg px-2 py-1 text-left transition-all border whitespace-nowrap ${
                      isCur
                        ? 'bg-pink-500/30 border-pink-400 text-white shadow'
                        : 'bg-slate-900/85 hover:bg-slate-800 border-slate-800 text-slate-300'
                    }`}
                  >
                    <span className="text-[9px] text-slate-400">{tag}</span>
                    <span className="font-mono text-[11px] font-bold text-cyan-200">
                      &lsquo;{top1.visibleToken}&rsquo;
                    </span>
                    <span className="font-mono text-[9px] text-emerald-300">
                      {(top1.prob * 100).toFixed(0)}%
                    </span>
                  </button>
                );
              })}
            </div>
          </div>
        </Html>
      )}

      {/* Animated Morphing Vector Pulse (stretches 1x -> 2.9x -> 1x along Z for the selected token!) */}
      {isFocused && selFfn && (
        <group ref={morphPulseRef} position={[selectedX, 0.16, Z_IN]}>
          <mesh position={[0, H_SHORT * 0.5, 0]}>
            <cylinderGeometry args={[0.34, 0.34, H_SHORT, 24, 1, true]} />
            <meshBasicMaterial
              color="#f472b6"
              transparent
              opacity={0.48}
              side={THREE.DoubleSide}
            />
          </mesh>
        </group>
      )}

      {/* Per-Token Independent 3-Stage Diamond FFN Lanes (768D -> 3,072D -> 768D) */}
      {step.tokens.map((tok, idx) => {
        const x = getTokenX(idx, step.seqLen);
        const isSelected = idx === safeTokenIdx;
        const isLast = idx === step.seqLen - 1;
        const ffnTok = layerData.ffnTokens[idx];
        // ONLY dim/shrink unselected neighbor tokens while actively inside Stage 05 ('ffn')!
        // Once moving to later stages or overview, render ALL tokens uniformly!
        // Unselected neighbor tokens in Stage 05 stay SOLID and clearly visible (dimFactor = 0.54)
        // so you see all parallel token lanes clearly while the selected token pops at 100%!
        const ghostNeighbor = isFocused && !isSelected;
        const pillarDim = isPastStage ? 0.44 : ghostNeighbor ? 0.54 : 1.0;

        const inWidth = isFocused ? (isSelected ? 0.4 : 0.32) : 0.34;
        const midHeight = isFocused ? (isSelected ? H_TALL : H_TALL * 0.82) : H_TALL * 0.85;
        const midWidth = isFocused ? (isSelected ? 0.56 : 0.38) : 0.42;
        const outWidth = isFocused ? (isSelected ? 0.42 : 0.32) : 0.35;

        return (
          <group key={`ffn-tok-${idx}`} position={[x, 0, 0]}>
            {/* Individual Token Lane Floor Strip */}
            <mesh position={[0, -0.01, 0]}>
              <boxGeometry args={[1.14, 0.04, 3.8]} />
              <meshStandardMaterial
                color={
                  isPastStage
                    ? '#1b1121'
                    : !isFocused || isSelected
                      ? '#3b1736'
                      : '#1e1629'
                }
                roughness={0.55}
              />
            </mesh>

            {/* 1. ENTRY PILLAR: Compact 768D Input */}
            <VectorPillar
              values={inputSlices[idx] ?? []}
              position={[0, 0.15, Z_IN]}
              height={H_SHORT}
              width={inWidth}
              depth={0.28}
              maxAbs={3.0}
              positiveColor="#60a5fa"
              negativeColor="#818cf8"
              isSelected={isFocused ? isSelected : false}
              dimFactor={pillarDim}
              onClick={() => setSelectedTokenIndex(idx)}
            />

            {/* 2. MIDDLE TOWER: 4x Expanded 3,072D Hidden Layer */}
            {ffnTok && (
              <VectorPillar
                values={ffnTok.postGeluSample}
                position={[0, 0.15, Z_MID]}
                height={midHeight}
                width={midWidth}
                depth={0.34}
                maxAbs={1.2}
                positiveColor="#f472b6"
                negativeColor="#475569"
                isSelected={isFocused ? isSelected : false}
                dimFactor={pillarDim}
                onClick={() => setSelectedTokenIndex(idx)}
              />
            )}

            {/* 3. EXIT PILLAR: Compressed back to 768D + Residual */}
            <VectorPillar
              values={blendedOutputSlices[idx] ?? []}
              position={[0, 0.15, Z_OUT]}
              height={H_SHORT}
              width={outWidth}
              depth={0.28}
              maxAbs={3.2}
              positiveColor={ffnResidualBlend > 0.3 ? '#22d3ee' : '#4ade80'}
              negativeColor="#fb7185"
              isSelected={isFocused ? isSelected : false}
              dimFactor={pillarDim}
              onClick={() => setSelectedTokenIndex(idx)}
            />

            {/* Diverging Expansion Fan Lines (768D -> 3,072D) & Converging Compression Fan Lines (3,072D -> 768D) */}
            {isFocused && isSelected ? (
              <>
                <Line
                  points={[
                    [0, 0.15 + H_SHORT, Z_IN],
                    [0, 0.15 + H_TALL, Z_MID],
                    [0, 0.15 + H_SHORT, Z_OUT],
                  ]}
                  color="#f472b6"
                  lineWidth={2.8}
                />
                <Line
                  points={[
                    [0, 0.15 + H_SHORT * 0.5, Z_IN],
                    [0, 0.15 + H_TALL * 0.62, Z_MID],
                    [0, 0.15 + H_SHORT * 0.5, Z_OUT],
                  ]}
                  color="#f9a8d4"
                  lineWidth={1.6}
                  dashed
                  dashSize={0.2}
                  gapSize={0.12}
                />
              </>
            ) : (
              <Line
                points={[
                  [0, 0.15 + H_SHORT, Z_IN],
                  [0, 0.15 + midHeight, Z_MID],
                  [0, 0.15 + H_SHORT, Z_OUT],
                ]}
                color={isPastStage ? '#5c2345' : ghostNeighbor ? '#9d174d' : '#db2777'}
                lineWidth={1.4}
                transparent
                opacity={isPastStage ? 0.5 : ghostNeighbor ? 0.52 : 0.65}
              />
            )}

            {/* Side Green Residual Bypass Arch */}
            <QuadraticBezierLine
              start={[0, 0.75, Z_IN - 0.15]}
              mid={[isFocused && isSelected ? 0.78 : 0.48, 0.9, Z_MID]}
              end={[0, 0.75, Z_OUT + 0.1]}
              color={isPastStage ? '#1f4d36' : ghostNeighbor ? '#22c55e' : '#4ade80'}
              lineWidth={isFocused && isSelected ? 3.0 : 1.5}
              transparent
              opacity={isPastStage ? 0.5 : isFocused ? (isSelected ? 0.95 : 0.45) : 0.65}
            />

            {/* Clear 3-Stage Dimension Badges right on the Selected Token's Diamond */}
            {isFocused && isSelected && (
              <>
                <Html position={[0, H_SHORT + 0.42, Z_IN]} center distanceFactor={16} zIndexRange={[9, 0]}>
                  <div className="pointer-events-none whitespace-nowrap rounded-md bg-sky-950/95 border border-sky-400/70 px-2 py-0.5 font-mono text-[10px] font-bold text-sky-200 shadow">
                    768D In
                  </div>
                </Html>
                <Html position={[0, H_TALL + 0.48, Z_MID]} center distanceFactor={16} zIndexRange={[9, 0]}>
                  <div className="pointer-events-none whitespace-nowrap rounded-full bg-pink-500 px-2.5 py-0.5 font-mono text-[10.5px] font-extrabold text-slate-950 shadow-lg">
                    3,072D (4× Expand!)
                  </div>
                </Html>
                <Html position={[0, H_SHORT + 0.42, Z_OUT]} center distanceFactor={16} zIndexRange={[9, 0]}>
                  <div className="pointer-events-none whitespace-nowrap rounded-md bg-cyan-950/95 border border-cyan-400/70 px-2 py-0.5 font-mono text-[10px] font-bold text-cyan-200 shadow">
                    768D Out
                  </div>
                </Html>
                <Html position={[0.85, 0.9, Z_MID]} center distanceFactor={16} zIndexRange={[8, 0]}>
                  <div className="pointer-events-none whitespace-nowrap rounded-full bg-emerald-950/95 border border-emerald-400/70 px-2 py-0.5 font-mono text-[9.5px] text-emerald-200 shadow">
                    ⊕ Residual Bypass
                  </div>
                </Html>
              </>
            )}

            {/* Token Label at Front (Clearly readable on neighbors too, clickable to switch!) */}
            {isFocused && (
              <Html position={[0, -0.2, Z_OUT + 0.55]} center distanceFactor={16} zIndexRange={[8, 0]}>
                <span
                  onClick={() => setSelectedTokenIndex(idx)}
                  className={`cursor-pointer rounded px-1.5 py-0.5 font-mono text-[10px] whitespace-nowrap transition-opacity ${
                    isSelected
                      ? 'bg-pink-500/35 text-white border border-pink-400 font-extrabold shadow'
                      : 'bg-slate-900/80 text-slate-300 opacity-80 hover:opacity-100'
                  }`}
                >
                  {tok.visibleToken}
                </span>
              </Html>
            )}

            {/* Forward projection to Unembedding / Logits — shown ONLY when Stage 06+ is visible! */}
            {!isFocused &&
              (isLast ? (
                <Line
                  points={[
                    [0, 0.25, Z_OUT + 0.1],
                    [-lastTokenX, 0.25, STAGE_Z.logitsSampling - z - 1.9],
                  ]}
                  color="#22d3ee"
                  lineWidth={isPastStage ? 2.0 : 3.2}
                  transparent
                  opacity={isPastStage ? 0.52 : 1}
                />
              ) : (
                <Line
                  points={[
                    [0, 0.05, Z_OUT + 0.1],
                    [0, 0.05, 1.8],
                  ]}
                  color="#1e293b"
                  lineWidth={1}
                  transparent
                  opacity={isPastStage ? 0.42 : 1}
                />
              ))}
          </group>
        );
      })}
    </group>
  );
}
