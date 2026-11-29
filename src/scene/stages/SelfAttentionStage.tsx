import { useMemo, useRef } from 'react';
import { useFrame, useThree } from '@react-three/fiber';
import { Html, Line, QuadraticBezierLine } from '@react-three/drei';
import * as THREE from 'three';
import { GenerationStepData } from '../../types/transformer';
import { getTokenX, STAGE_Z } from '../layout';
import { VectorPillar } from '../shared/VectorPillar';
import { useVisualizerStore } from '../../store/useVisualizerStore';

interface SelfAttentionStageProps {
  step: GenerationStepData;
}

export function SelfAttentionStage({ step }: SelfAttentionStageProps) {
  const activeStage = useVisualizerStore((s) => s.activeStage);
  const setActiveStage = useVisualizerStore((s) => s.setActiveStage);
  const selectedTokenIndex = useVisualizerStore((s) => s.selectedTokenIndex);
  const setSelectedTokenIndex = useVisualizerStore((s) => s.setSelectedTokenIndex);
  const selectedLayer = useVisualizerStore((s) => s.selectedLayer);
  const selectedHead = useVisualizerStore((s) => s.selectedHead);
  const setSelectedLayer = useVisualizerStore((s) => s.setSelectedLayer);
  const showCausalMask = useVisualizerStore((s) => s.showCausalMask);
  const isNarrowPhone = useThree((s) => s.size.width < 768);

  const isFocused = activeStage === 'self-attention';
  const isOverviewLike = activeStage === 'overview' || activeStage === 'autoregressive';
  const isPastStage = !isFocused && !isOverviewLike;
  const stageDim = isPastStage ? 0.44 : 1.0;

  const pulseGroupRef = useRef<THREE.Group>(null);

  const z = STAGE_Z.selfAttention;
  const safeTokenIdx = Math.min(selectedTokenIndex, step.seqLen - 1);
  const layerData = step.layers[selectedLayer] ?? step.layers[0];
  const headWeights = layerData.attnWeights[selectedHead] ?? layerData.attnWeights[0];
  const headQkRaw = layerData.qkScaled[selectedHead] ?? layerData.qkScaled[0];

  // Calculate active row weights (either real causal masked weights, or counterfactual unmasked softmax when showCausalMask=false!)
  const activeRowWeights = useMemo(() => {
    if (showCausalMask) {
      return headWeights[safeTokenIdx] ?? [];
    }
    const rawScores = headQkRaw[safeTokenIdx] ?? [];
    const maxS = Math.max(...rawScores, -1e9);
    const exps = rawScores.map((s) => Math.exp(s - maxS));
    const sum = exps.reduce((a, b) => a + b, 0) || 1;
    return exps.map((e) => e / sum);
  }, [showCausalMask, headWeights, headQkRaw, safeTokenIdx]);

  // Animate value particles flowing along attention arcs from source K/V -> target Q (all Q, K, V sit side-by-side at z = 0!)
  const arcCurves = useMemo(() => {
    const dstX = getTokenX(safeTokenIdx, step.seqLen) - 0.38; // Lands directly on target token's Q pillar!
    return step.tokens
      .map((_, srcIdx) => {
        const w = activeRowWeights[srcIdx] ?? 0;
        const isFuture = srcIdx > safeTokenIdx;
        if (showCausalMask && isFuture) return null;
        if (w < 0.03) return null;

        const srcX = getTokenX(srcIdx, step.seqLen) + 0.19; // Launches from source token's K/V pair!
        const dist = Math.abs(dstX - srcX);
        const midX = (srcX + dstX) * 0.5;
        const peakY = 2.25 + Math.min(4.6, dist * 0.28) + w * 1.25;
        const curve = new THREE.QuadraticBezierCurve3(
          new THREE.Vector3(srcX, 1.78, 0),
          new THREE.Vector3(midX, peakY, 0),
          new THREE.Vector3(dstX, 1.78, 0)
        );
        return { srcIdx, weight: w, isFuture, curve, midX, peakY };
      })
      .filter((item): item is NonNullable<typeof item> => item !== null);
  }, [step.tokens, step.seqLen, safeTokenIdx, activeRowWeights, showCausalMask]);

  useFrame(({ clock }) => {
    const grp = pulseGroupRef.current;
    if (!grp) return;
    const tBase = clock.getElapsedTime() * 0.55;
    grp.children.forEach((child, i) => {
      const arc = arcCurves[i];
      if (!arc) return;
      const t = (tBase + i * 0.21) % 1;
      arc.curve.getPoint(t, child.position);
    });
  });

  return (
    <group position={[0, 0, z]}>
      {/* Platform (Solid opaque in past stages — zero alpha blur!) */}
      <mesh position={[0, -0.08, 0]}>
        <boxGeometry args={[Math.max(15, step.seqLen * 1.65 + 3.0), 0.14, 3.2]} />
        <meshStandardMaterial
          color={isPastStage ? '#0c0a18' : '#130f29'}
          roughness={0.65}
          metalness={0.25}
        />
      </mesh>

      {/* Stage Banner */}
      {(isFocused || activeStage === 'overview') && (
        <Html
          position={
            isOverviewLike
              ? [Math.max(6.2, getTokenX(step.seqLen - 1, step.seqLen) + 1.2), 2.35, 0]
              : [0, 5.4, -1.6]
          }
          center
          zIndexRange={[12, 0]}
        >
          <div
            onClick={() => setActiveStage('self-attention')}
            className="cursor-pointer flex flex-col items-center gap-1 whitespace-nowrap group"
          >
            <span className="max-w-[92vw] truncate rounded-full bg-slate-950/92 group-hover:bg-violet-950 border border-violet-400/65 px-3 py-1 text-[11px] font-bold tracking-wide text-violet-200 shadow-lg transition-colors">
              {isOverviewLike
                ? `04 · Self-Attention (L${selectedLayer}·H${selectedHead})`
                : isNarrowPhone
                  ? `STEP 04 · Self-Attention (L${selectedLayer}·H${selectedHead})`
                  : `STEP 04 · Masked Multi-Head Self-Attention (Layer ${selectedLayer} · Head ${selectedHead})`}
            </span>
            {isFocused && !isNarrowPhone && (
              <span className="text-xs text-slate-300 bg-slate-900/90 px-2.5 py-0.5 rounded-md border border-slate-700/60">
                The active token&rsquo;s <span className="text-sky-300 font-semibold">Query</span> matches earlier{' '}
                <span className="text-emerald-300 font-semibold">Keys</span> to pull in{' '}
                <span className="text-amber-300 font-semibold">Value</span> context
              </span>
            )}
          </div>
        </Html>
      )}

      {/* 12-Layer Stack Tower on the Left */}
      <group position={[getTokenX(0, step.seqLen) - 2.75, 0.2, 0]}>
        {isFocused && (
          <Html position={[0, 3.65, 0]} center distanceFactor={15} zIndexRange={[5, 0]}>
            <div className="pointer-events-none whitespace-nowrap rounded bg-violet-950/90 border border-violet-500/40 px-2 py-0.5 text-[10px] font-mono text-violet-200">
              12 Layers Stack
            </div>
          </Html>
        )}
        {step.layers.map((l) => {
          const isCur = l.layer === selectedLayer;
          return (
            <mesh
              key={l.layer}
              position={[0, l.layer * 0.27 + 0.15, 0]}
              onClick={(e) => {
                e.stopPropagation();
                setSelectedLayer(l.layer);
              }}
              onPointerOver={() => {
                document.body.style.cursor = 'pointer';
              }}
              onPointerOut={() => {
                document.body.style.cursor = 'auto';
              }}
            >
              <boxGeometry args={[isCur ? 1.15 : 0.85, 0.19, isCur ? 1.15 : 0.85]} />
              <meshStandardMaterial
                color={isPastStage ? (isCur ? '#4c3b78' : '#1d1c3d') : isCur ? '#a78bfa' : '#312e81'}
                emissive={isCur ? '#7c3aed' : '#000000'}
                emissiveIntensity={isPastStage ? 0 : isCur ? 0.8 : 0}
                roughness={isPastStage ? 0.55 : 0.3}
              />
            </mesh>
          );
        })}
      </group>

      {/* Side-by-Side [Q | K | V] Tri-Pillar Row per Token (all aligned cleanly along X at z = 0!) */}
      {step.tokens.map((tok, idx) => {
        const x = getTokenX(idx, step.seqLen);
        const isTarget = idx === safeTokenIdx;
        const isFutureMasked = showCausalMask && idx > safeTokenIdx;
        const attnW = activeRowWeights[idx] ?? 0;

        const qVec = layerData.qSlice[selectedHead]?.[idx] ?? [];
        const kVec = layerData.kSlice[selectedHead]?.[idx] ?? [];
        const vVec = layerData.vSlice[selectedHead]?.[idx] ?? [];

        return (
          <group key={`attn-tok-${idx}`} position={[x, 0, 0]}>
            {/* Subtle Token Base Pad */}
            <mesh position={[0, 0.04, 0]}>
              <boxGeometry args={[1.22, 0.08, 0.54]} />
              <meshStandardMaterial
                color={isPastStage ? '#141226' : isTarget ? '#2e1f5e' : '#1b1638'}
                roughness={0.6}
              />
            </mesh>

            {/* Q (Left, Sky), K (Center, Emerald), V (Right, Amber) — Side by Side! */}
            <VectorPillar
              values={qVec}
              position={[-0.38, 0.16, 0]}
              height={1.55}
              width={0.19}
              depth={0.22}
              maxAbs={1.6}
              positiveColor="#38bdf8"
              negativeColor="#0284c7"
              isSelected={isTarget}
              isDimmed={!isTarget && activeStage === 'self-attention'}
              dimFactor={stageDim}
              onClick={() => setSelectedTokenIndex(idx)}
            />
            <VectorPillar
              values={kVec}
              position={[0, 0.16, 0]}
              height={1.55}
              width={0.19}
              depth={0.22}
              maxAbs={1.6}
              positiveColor="#34d399"
              negativeColor="#059669"
              isSelected={attnW > 0.15}
              isDimmed={isFutureMasked}
              dimFactor={stageDim}
              onClick={() => setSelectedTokenIndex(idx)}
            />
            <VectorPillar
              values={vVec}
              position={[0.38, 0.16, 0]}
              height={1.55}
              width={0.19}
              depth={0.22}
              maxAbs={1.2}
              positiveColor="#fbbf24"
              negativeColor="#d97706"
              isSelected={attnW > 0.15}
              isDimmed={isFutureMasked}
              dimFactor={stageDim}
              onClick={() => setSelectedTokenIndex(idx)}
            />

            {/* Crisp Side-by-Side Q · K · V Badges on the Active Token */}
            {isFocused && isTarget && (
              <Html position={[0, 1.98, 0]} center distanceFactor={18} zIndexRange={[9, 0]}>
                <div className="pointer-events-none flex items-center gap-1.5 rounded-md bg-slate-950/95 border border-slate-700 px-1.5 py-0.5 font-mono text-[9.5px] font-extrabold whitespace-nowrap shadow-lg">
                  <span className="text-sky-300">Q</span>
                  <span className="text-slate-600">│</span>
                  <span className="text-emerald-300">K</span>
                  <span className="text-slate-600">│</span>
                  <span className="text-amber-300">V</span>
                </div>
              </Html>
            )}

            {/* Token Label & Attention Weight Pill */}
            {isFocused && (
              <Html position={[0, -0.22, 0.62]} center distanceFactor={17} zIndexRange={[8, 0]}>
                <div
                  onClick={() => setSelectedTokenIndex(idx)}
                  className={`cursor-pointer rounded px-1.5 py-0.5 font-mono text-[10px] whitespace-nowrap transition-all ${
                    isTarget
                      ? 'bg-sky-500/35 text-sky-100 border border-sky-400 font-bold scale-105'
                      : isFutureMasked
                        ? 'bg-rose-950/60 text-rose-300/60 line-through border border-rose-800/40'
                        : attnW >= 0.12
                          ? 'bg-violet-500/30 text-violet-100 border border-violet-400/60'
                          : 'bg-slate-900/75 text-slate-400'
                  }`}
                >
                  {tok.visibleToken}
                </div>
              </Html>
            )}

            {/* Percentage badge above strongly attended source tokens */}
            {isFocused && !isFutureMasked && !isTarget && attnW >= 0.08 && (
              <Html position={[0.19, 2.08, 0]} center distanceFactor={17} zIndexRange={[8, 0]}>
                <div className="pointer-events-none rounded-full bg-violet-950/90 border border-violet-400/60 px-1.5 py-0.5 font-mono text-[10px] font-bold text-violet-200 whitespace-nowrap shadow">
                  {(attnW * 100).toFixed(1)}%
                </div>
              </Html>
            )}

            {/* Residual Stream Track to FFN (shown only when Stage 05+ is mounted) */}
            {!isFocused && (
              <Line
                points={[
                  [0, 0.05, 0],
                  [0, 0.05, STAGE_Z.ffn - z],
                ]}
                color={isTarget ? '#f472b6' : '#1e293b'}
                lineWidth={isTarget ? 2.5 : 1.1}
                transparent={isPastStage}
                opacity={isPastStage ? 0.4 : 1}
              />
            )}
          </group>
        );
      })}

      {/* Causal Mask Translucent Laser Wall (Visible when user inspects a non-final token!) */}
      {!isPastStage && safeTokenIdx < step.seqLen - 1 && showCausalMask && (
        <group position={[getTokenX(safeTokenIdx, step.seqLen) + 0.78, 1.55, 0]}>
          <mesh>
            <boxGeometry args={[0.06, 3.1, 3.6]} />
            <meshStandardMaterial
              color="#f43f5e"
              emissive="#e11d48"
              emissiveIntensity={0.7}
              transparent
              opacity={0.42}
            />
          </mesh>
          {isFocused && (
            <Html position={[0, 1.75, 0]} center distanceFactor={14} zIndexRange={[10, 0]}>
              <div className="pointer-events-none whitespace-nowrap rounded bg-rose-950/95 border border-rose-500/60 px-2 py-0.5 text-[10px] font-semibold text-rose-200">
                🔒 Causal Mask (Future Tokens Blocked: −∞)
              </div>
            </Html>
          )}
        </group>
      )}

      {/* 3D Bezier Attention Light Arcs */}
      {arcCurves.map((arc) => {
        const start = arc.curve.v0;
        const mid = arc.curve.v1;
        const end = arc.curve.v2;
        const color = arc.isFuture ? '#fb7185' : arc.weight > 0.25 ? '#c084fc' : '#38bdf8';
        return (
          <QuadraticBezierLine
            key={`arc-${arc.srcIdx}`}
            start={[start.x, start.y, start.z]}
            mid={[mid.x, mid.y, mid.z]}
            end={[end.x, end.y, end.z]}
            color={color}
            lineWidth={1.2 + arc.weight * 6.5}
            transparent
            opacity={isPastStage ? 0.35 : Math.min(0.98, 0.28 + arc.weight * 0.85)}
            dashed={arc.isFuture}
            dashSize={0.25}
            gapSize={0.15}
          />
        );
      })}

      {/* Flowing Value Energy Particles along the Attention Arcs (hidden when stage is in past background) */}
      <group ref={pulseGroupRef} visible={!isPastStage}>
        {arcCurves.map((arc) => (
          <mesh key={`pulse-${arc.srcIdx}`}>
            <sphereGeometry args={[0.06 + arc.weight * 0.11, 12, 12]} />
            <meshBasicMaterial color={arc.isFuture ? '#fda4af' : '#fde047'} />
          </mesh>
        ))}
      </group>
    </group>
  );
}
