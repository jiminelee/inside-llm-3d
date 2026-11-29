import { useEffect, useLayoutEffect, useMemo, useRef } from 'react';
import { useFrame, useThree } from '@react-three/fiber';
import { Html, Line, RoundedBox } from '@react-three/drei';
import * as THREE from 'three';
import { GenerationStepData } from '../../types/transformer';
import { getTokenX, STAGE_META_MAP, STAGE_Z } from '../layout';
import { StageRevealGroup } from '../shared/StageRevealGroup';
import { VectorPillar } from '../shared/VectorPillar';
import { useVisualizerStore } from '../../store/useVisualizerStore';

interface EmbeddingStageProps {
  step: GenerationStepData;
}

const MATRIX_POS: [number, number, number] = [-2.35, 3.95, -0.95];
const HOLO_POS: [number, number, number] = [3.25, 3.95, -0.75];
const PILLAR_H = 1.85;

const matTempObj = new THREE.Object3D();
const matTempCol = new THREE.Color();
const matPosCol = new THREE.Color('#34d399');
const matNegCol = new THREE.Color('#fb7185');
const matBaseCol = new THREE.Color('#0f172a');

/**
 * True WebGL 3D Embedding Matrix Slab (5 visible rows x 32 channels = 160 3D cells)
 * so the flying 3D vector row peels out genuinely IN FRONT OF the matrix in Z-depth,
 * never occluded by a flat HTML overlay!
 */
function EmbeddingMatrixSlab3D({
  tokenId,
  tokenLabel,
  wordSlice,
}: {
  tokenId: number;
  tokenLabel: string;
  wordSlice: number[];
}) {
  const cellsRef = useRef<THREE.InstancedMesh>(null);
  const cols = wordSlice.length || 32;
  const rowOffsets = [-2, -1, 0, 1, 2];
  const totalCells = rowOffsets.length * cols;

  useLayoutEffect(() => {
    const mesh = cellsRef.current;
    if (!mesh) return;

    const totalWidth = 2.65;
    const cellW = (totalWidth / cols) * 0.8;
    let idx = 0;

    for (let r = 0; r < rowOffsets.length; r++) {
      const off = rowOffsets[r];
      const isActive = off === 0;
      const rowId = Math.max(0, Math.min(50256, tokenId + off));
      // Top-to-bottom Y: off=-2 at top (+0.48), off=0 at center (0), off=+2 at bottom (-0.48)
      const y = -off * 0.24;
      const z = isActive ? 0.08 : 0.03;
      const cellH = isActive ? 0.17 : 0.125;

      for (let c = 0; c < cols; c++) {
        const x = -totalWidth * 0.5 + (c / (cols - 1 || 1)) * totalWidth;
        const val = isActive
          ? (wordSlice[c] ?? 0)
          : Math.sin(rowId * 0.37 + c * 1.13) * 0.22;
        const norm = Math.max(-1, Math.min(1, val / 0.32));
        const mag = Math.abs(norm);

        matTempObj.position.set(x, y, z);
        matTempObj.scale.set(cellW, cellH, isActive ? 0.09 + mag * 0.08 : 0.04);
        matTempObj.updateMatrix();
        mesh.setMatrixAt(idx, matTempObj.matrix);

        if (norm >= 0) {
          matTempCol.copy(matBaseCol).lerp(matPosCol, 0.3 + mag * 0.7);
        } else {
          matTempCol.copy(matBaseCol).lerp(matNegCol, 0.3 + mag * 0.7);
        }
        if (!isActive) {
          matTempCol.multiplyScalar(0.32);
        } else {
          matTempCol.offsetHSL(0, 0.05, 0.08);
        }
        mesh.setColorAt(idx, matTempCol);
        idx++;
      }
    }

    mesh.instanceMatrix.needsUpdate = true;
    if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
  }, [tokenId, wordSlice, cols]);

  return (
    <group position={MATRIX_POS}>
      {/* Sleek 3D Matrix Backing Tablet (Bottom sits at Y = 4.2 - 0.70 = 3.50, well above Y = 2.00 pillar tops!) */}
      <RoundedBox args={[3.05, 1.38, 0.08]} radius={0.06} smoothness={3} position={[0, 0, -0.02]}>
        <meshStandardMaterial color="#05131d" roughness={0.45} metalness={0.35} />
      </RoundedBox>

      {/* Glowing 3D Rails Framing Active Center Row (off = 0) */}
      <mesh position={[0, 0.115, 0.06]}>
        <boxGeometry args={[2.82, 0.02, 0.06]} />
        <meshBasicMaterial color="#34d399" />
      </mesh>
      <mesh position={[0, -0.115, 0.06]}>
        <boxGeometry args={[2.82, 0.02, 0.06]} />
        <meshBasicMaterial color="#34d399" />
      </mesh>

      {/* 160 Real 3D Matrix Cells */}
      <instancedMesh ref={cellsRef} args={[undefined, undefined, totalCells]}>
        <boxGeometry args={[1, 1, 1]} />
        <meshStandardMaterial roughness={0.28} metalness={0.18} toneMapped={false} />
      </instancedMesh>

      {/* Header Pill strictly ABOVE the 3D slab (never covers the flying vector!) */}
      <Html position={[0, 0.92, 0]} center distanceFactor={16.5} zIndexRange={[8, 0]}>
        <div className="pointer-events-none whitespace-nowrap rounded-xl bg-slate-950/95 border border-emerald-400/60 px-3 py-1 text-center shadow-xl">
          <span className="text-[11px] font-extrabold text-emerald-300">
            📚 Embedding Matrix W_E
          </span>{' '}
          <span className="font-mono text-[10px] text-slate-300">[50,257 × 768]</span>
        </div>
      </Html>

      {/* Active Row Index Callout strictly to the LEFT of the 3D slab */}
      <Html position={[-2.15, 0, 0.08]} center distanceFactor={16} zIndexRange={[8, 0]}>
        <div className="pointer-events-none whitespace-nowrap rounded-lg bg-emerald-500 px-2 py-0.5 font-mono text-[10px] font-extrabold text-slate-950 shadow-lg">
          Row #{tokenId} ({tokenLabel}) →
        </div>
      </Html>
    </group>
  );
}

export function EmbeddingStage({ step }: EmbeddingStageProps) {
  const activeStage = useVisualizerStore((s) => s.activeStage);
  const setActiveStage = useVisualizerStore((s) => s.setActiveStage);
  const selectedTokenIndex = useVisualizerStore((s) => s.selectedTokenIndex);
  const setSelectedTokenIndex = useVisualizerStore((s) => s.setSelectedTokenIndex);
  const setHoveredTokenIndex = useVisualizerStore((s) => s.setHoveredTokenIndex);
  const posBlend = useVisualizerStore((s) => s.posBlend);
  const embeddingLookupAnim = useVisualizerStore((s) => s.embeddingLookupAnim);
  const isNarrowPhone = useThree((s) => s.size.width < 768);

  const isWordFocused = activeStage === 'word-embedding';
  const isPosFocused = activeStage === 'pos-embedding';
  const isOverviewLike = activeStage === 'overview' || activeStage === 'autoregressive';
  const isWordPast = !isWordFocused && !isOverviewLike;
  const isPosPast = !isPosFocused && !isOverviewLike;
  const wordDim = isWordPast ? 0.44 : 1.0;
  const posDim = isPosPast ? 0.44 : 1.0;
  const showPosGroup = isOverviewLike || STAGE_Z.posEmbedding <= STAGE_META_MAP[activeStage].zPos;

  const zWord = STAGE_Z.wordEmbedding;
  const zPos = STAGE_Z.posEmbedding;
  const safeSelIdx = Math.min(selectedTokenIndex, step.seqLen - 1);
  const selectedEmb = step.embeddings[safeSelIdx];
  const selectedTok = step.tokens[safeSelIdx];
  const selectedX = getTokenX(safeSelIdx, step.seqLen);

  // Flying Row-to-Pillar animation ref + 3D Semantic Space slow turntable ref
  const flyingRowRef = useRef<THREE.Group>(null);
  const holoSpinRef = useRef<THREE.Group>(null);
  const lookupAnimRef = useRef(0);

  // Step 03: Choreographed 3-beat fusion pulses (① Step 02 -> E_word & Encoder -> E_pos, ② -> ⊕ Adder, ③ -> Final x_0)
  const wordCarryOrbRef = useRef<THREE.Mesh>(null);
  const posDropOrbRef = useRef<THREE.Mesh>(null);
  const sumOutOrbRef = useRef<THREE.Mesh>(null);
  const adderRingRef = useRef<THREE.Mesh>(null);
  const posFlowTimerRef = useRef(0);

  useEffect(() => {
    if (isWordFocused) {
      lookupAnimRef.current = -0.06;
    }
  }, [isWordFocused, embeddingLookupAnim, safeSelIdx, step.stepIndex]);

  useEffect(() => {
    if (isPosFocused) {
      posFlowTimerRef.current = 0;
    }
  }, [isPosFocused, safeSelIdx, step.stepIndex]);

  useFrame((_, delta) => {
    const dt = Math.min(delta, 0.05);
    // Gentle 3D rotation on the Semantic Space galaxy so depth parallax is immediately clear!
    if (holoSpinRef.current && isWordFocused) {
      holoSpinRef.current.rotation.y += dt * 0.36;
    }

    // Crisp ~1.1s lookup flight from Embedding Matrix W_E down into the token slot!
    const speed = isWordFocused ? 0.88 : 1.05;
    lookupAnimRef.current += dt * speed;
    if (isWordFocused) {
      if (lookupAnimRef.current > 1.36) {
        lookupAnimRef.current = 0;
      }
    } else {
      lookupAnimRef.current = Math.min(1.0, lookupAnimRef.current);
    }

    const rawL = lookupAnimRef.current;
    const t = THREE.MathUtils.clamp(rawL, 0, 1);
    const ease = 1 - Math.pow(1 - t, 3);

    const flyer = flyingRowRef.current;
    if (flyer) {
      const sx = MATRIX_POS[0] - PILLAR_H * 0.5;
      const sy = MATRIX_POS[1];
      const sz = MATRIX_POS[2] + 0.22;

      const ex = selectedX;
      const ey = 0.15;
      const ez = 0;

      flyer.position.x = THREE.MathUtils.lerp(sx, ex, ease);
      flyer.position.y = THREE.MathUtils.lerp(sy, ey, ease);
      flyer.position.z = THREE.MathUtils.lerp(sz, ez, ease) + Math.sin(ease * Math.PI) * 0.75;
      flyer.rotation.z = THREE.MathUtils.lerp(-Math.PI / 2, 0, ease);

      const envIn = rawL < 0 ? 0 : Math.min(1, rawL / 0.1);
      const envOut = rawL > 1.14 ? Math.max(0, 1 - (rawL - 1.14) / 0.22) : 1;
      const env = envIn * envOut;
      flyer.visible = env > 0.02;
      flyer.scale.setScalar(Math.max(0.02, env));
    }

    // Step 03 3-beat fusion choreography on the selected token (crisp ~1.4s cycle!)
    if (isPosFocused) {
      posFlowTimerRef.current = (posFlowTimerRef.current + dt * 0.72) % 1.0;
      const p = posFlowTimerRef.current;

      const wOrb = wordCarryOrbRef.current;
      const pOrb = posDropOrbRef.current;
      const sOrb = sumOutOrbRef.current;
      const ring = adderRingRef.current;

      const zFromStep02 = zWord - zPos; // negative Z offset back to Step 02
      const zInputs = -0.88;
      const zAdder = 0.05;
      const zOut = 0.98;

      if (p < 0.44) {
        // Beat 1: E_word glides forward from Step 02 AND E_pos drops down from Position Encoder W_P!
        const u = p / 0.44;
        const e = 1 - Math.pow(1 - u, 2.5);
        if (wOrb) {
          wOrb.visible = true;
          wOrb.position.set(
            THREE.MathUtils.lerp(selectedX, selectedX - 0.36, e),
            THREE.MathUtils.lerp(0.95, 1.05, e),
            THREE.MathUtils.lerp(zFromStep02 + 0.25, zInputs, e)
          );
          wOrb.scale.setScalar(1.0);
        }
        if (pOrb) {
          pOrb.visible = posBlend > 0.03;
          pOrb.position.set(
            selectedX + 0.36,
            THREE.MathUtils.lerp(3.75, 1.05, e),
            zInputs
          );
          pOrb.scale.setScalar(0.6 + 0.45 * posBlend);
        }
        if (sOrb) sOrb.visible = false;
        if (ring) ring.scale.setScalar(1.0);
      } else if (p < 0.72) {
        // Beat 2: Left E_word + Right E_pos converge inward into the ⊕ Adder Sphere!
        const u = (p - 0.44) / 0.28;
        const e = u * u * (3 - 2 * u);
        if (wOrb) {
          wOrb.visible = true;
          wOrb.position.set(
            THREE.MathUtils.lerp(selectedX - 0.36, selectedX, e),
            1.05,
            THREE.MathUtils.lerp(zInputs, zAdder, e)
          );
          wOrb.scale.setScalar(1.0 - 0.25 * e);
        }
        if (pOrb) {
          pOrb.visible = posBlend > 0.03;
          pOrb.position.set(
            THREE.MathUtils.lerp(selectedX + 0.36, selectedX, e),
            1.05,
            THREE.MathUtils.lerp(zInputs, zAdder, e)
          );
          pOrb.scale.setScalar((0.6 + 0.45 * posBlend) * (1.0 - 0.25 * e));
        }
        if (sOrb) sOrb.visible = false;
        if (ring) ring.scale.setScalar(1.0 + Math.sin(u * Math.PI) * 0.42);
      } else {
        // Beat 3: Merged x_0 = E_word + E_pos shoots forward from ⊕ Adder into Front Output Pillar!
        const u = (p - 0.72) / 0.28;
        const e = 1 - Math.pow(1 - u, 2.5);
        if (wOrb) wOrb.visible = false;
        if (pOrb) pOrb.visible = false;
        if (sOrb) {
          sOrb.visible = true;
          sOrb.position.set(
            selectedX,
            1.05,
            THREE.MathUtils.lerp(zAdder, zOut, e)
          );
          sOrb.scale.setScalar(1.22 - 0.22 * e);
        }
        if (ring) ring.scale.setScalar(1.0 + (1 - u) * 0.35);
      }
    }
  });

  // Step 03: Visual blended slices (amplify positional wave contrast slightly so channel flips & shifts are unmistakable!)
  const visualBlendedSlices = useMemo(() => {
    return step.embeddings.map((emb) =>
      emb.wordSlice.map((w, cIdx) => {
        const p = emb.posSlice[cIdx] ?? 0;
        const boost = emb.index === 0 ? 1.0 : 2.6;
        return w + posBlend * p * boost;
      })
    );
  }, [step.embeddings, posBlend]);

  return (
    <group>
      {/* ==================== STEP 02: WORD EMBEDDING ==================== */}
      <group position={[0, 0, zWord]}>
        <mesh position={[0, -0.08, 0]}>
          <boxGeometry args={[Math.max(14, step.seqLen * 1.65 + 2.4), 0.12, 3.0]} />
          <meshStandardMaterial
            color={isWordPast ? '#08111b' : '#091826'}
            roughness={0.65}
            metalness={0.25}
          />
        </mesh>

        {/* Stage 02 Banner */}
        {(isWordFocused || activeStage === 'overview') && (
          <Html
            position={
              isOverviewLike
                ? [Math.max(6.2, getTokenX(step.seqLen - 1, step.seqLen) + 1.2), 2.35, 0]
                : [0, 6.05, -0.8]
            }
            center
            zIndexRange={[12, 0]}
          >
            <div
              onClick={() => setActiveStage('word-embedding')}
              className="cursor-pointer flex flex-col items-center gap-0.5 whitespace-nowrap group"
            >
              <span className="max-w-[92vw] truncate rounded-full bg-slate-950/92 group-hover:bg-emerald-950 border border-emerald-400/65 px-3 py-1 text-[11px] font-bold tracking-wide text-emerald-200 shadow-lg transition-colors">
                {isOverviewLike
                  ? '02 · Word Embedding'
                  : isNarrowPhone
                    ? 'STEP 02 · Word Embedding (ID → 768D)'
                    : 'STEP 02 · Word Embedding Lookup (Token ID → 768D Vector)'}
              </span>
            </div>
          </Html>
        )}

        {/* LEFT-CENTER HERO: True 3D WebGL Embedding Matrix Slab W_E [50,257 x 768] */}
        {isWordFocused && selectedTok && selectedEmb && (
          <EmbeddingMatrixSlab3D
            tokenId={selectedTok.tokenId}
            tokenLabel={selectedTok.visibleToken}
            wordSlice={selectedEmb.wordSlice}
          />
        )}

        {/* Animated Flying Vector Row peeling forward (+Z) & rotating 90° upright into the Standing Pillar */}
        {isWordFocused && selectedEmb && (
          <group ref={flyingRowRef}>
            <VectorPillar
              values={selectedEmb.wordSlice}
              position={[0, 0, 0]}
              height={PILLAR_H}
              width={0.44}
              depth={0.34}
              positiveColor="#6ee7b7"
              negativeColor="#fda4af"
              isSelected
            />
          </group>
        )}

        {/* RIGHT-CENTER HERO: Rotating 3D PCA Semantic Neighborhood Globe */}
        {isWordFocused && selectedEmb && selectedTok && (
          <group position={HOLO_POS}>
            {/* Dark translucent celestial globe backdrop (Bottom sits at 4.2 - 1.55 = 2.65, cleanly above Y = 2.00 pillars!) */}
            <mesh>
              <sphereGeometry args={[1.55, 32, 32]} />
              <meshBasicMaterial color="#041019" transparent opacity={0.84} depthWrite={false} />
            </mesh>

            {/* Subtle orbital equator & meridian rings */}
            <mesh rotation={[Math.PI / 2, 0, 0]}>
              <ringGeometry args={[1.5, 1.55, 48]} />
              <meshBasicMaterial color="#10b981" transparent opacity={0.38} side={THREE.DoubleSide} />
            </mesh>
            <mesh rotation={[0.35, 0.4, 0]}>
              <ringGeometry args={[1.08, 1.11, 48]} />
              <meshBasicMaterial color="#38bdf8" transparent opacity={0.22} side={THREE.DoubleSide} />
            </mesh>

            {/* Prominent Header Above Globe */}
            <Html position={[0, 1.88, 0]} center distanceFactor={16.5} zIndexRange={[10, 0]}>
              <div className="pointer-events-none whitespace-nowrap rounded-xl bg-slate-950/95 border-2 border-emerald-400/65 px-3 py-1 text-center shadow-2xl">
                <div className="text-[11px] font-extrabold text-emerald-300">
                  🌌 3D Semantic Neighborhood (PCA)
                </div>
                <div className="text-[10px] text-slate-200">
                  Words closest in meaning to{' '}
                  <span className="font-mono font-bold text-emerald-200">
                    &lsquo;{selectedTok.displayToken.trim() || selectedTok.visibleToken}&rsquo;
                  </span>
                </div>
              </div>
            </Html>

            {/* Slowly rotating 3D star cluster (gives true 3D depth parallax!) */}
            <group ref={holoSpinRef}>
              <Line points={[[-1.4, 0, 0], [1.4, 0, 0]]} color="#10b981" lineWidth={1} transparent opacity={0.28} />
              <Line points={[[0, -1.3, 0], [0, 1.3, 0]]} color="#10b981" lineWidth={1} transparent opacity={0.28} />
              <Line points={[[0, 0, -1.4], [0, 0, 1.4]]} color="#10b981" lineWidth={1} transparent opacity={0.28} />

              {/* Selected token glowing center star + label */}
              <mesh position={[0, 0, 0]}>
                <sphereGeometry args={[0.19, 20, 20]} />
                <meshBasicMaterial color="#34d399" />
              </mesh>
              <Html position={[0, -0.32, 0]} center distanceFactor={16} zIndexRange={[11, 0]}>
                <div className="pointer-events-none whitespace-nowrap rounded-full bg-emerald-400 px-2 py-0.5 font-mono text-[10px] font-extrabold text-slate-950 shadow-lg">
                  ★ {selectedTok.displayToken.trim() || selectedTok.visibleToken}
                </div>
              </Html>

              {/* Nearest GPT-2 vocab neighbors spread comfortably in 3D */}
              {selectedEmb.neighbors.map((nb, nIdx) => {
                const dx = Math.max(-1.1, Math.min(1.1, (nb.pca3d[0] - selectedEmb.pcaWord3d[0]) * 1.4));
                const dy = Math.max(-0.95, Math.min(0.95, (nb.pca3d[1] - selectedEmb.pcaWord3d[1]) * 1.4));
                const dz = Math.max(-1.1, Math.min(1.1, (nb.pca3d[2] - selectedEmb.pcaWord3d[2]) * 1.4));
                const angle = (nIdx / selectedEmb.neighbors.length) * Math.PI * 2;
                const px = dx * 0.45 + Math.cos(angle) * 1.02;
                const py = dy * 0.4 + ((nIdx % 3) - 1) * 0.52;
                const pz = dz * 0.45 + Math.sin(angle) * 1.02;

                return (
                  <group key={nb.tokenId} position={[px, py, pz]}>
                    <Line
                      points={[
                        [-px, -py, -pz],
                        [0, 0, 0],
                      ]}
                      color="#34d399"
                      lineWidth={1.6}
                      transparent
                      opacity={0.65}
                    />
                    <mesh>
                      <sphereGeometry args={[0.105, 16, 16]} />
                      <meshBasicMaterial color="#a7f3d0" />
                    </mesh>
                    <Html position={[0, 0.24, 0]} center distanceFactor={16} zIndexRange={[9, 0]}>
                      <div className="pointer-events-none whitespace-nowrap rounded-md bg-slate-950/95 px-2 py-0.5 text-[10px] font-mono text-white border border-emerald-400/50 shadow-md">
                        <span className="font-semibold">{nb.word}</span>{' '}
                        <span className="text-emerald-300 font-bold">
                          {(nb.similarity * 100).toFixed(0)}%
                        </span>
                      </div>
                    </Html>
                  </group>
                );
              })}
            </group>
          </group>
        )}

        {/* Standing Word Embedding Pillars for All Sequence Tokens */}
        {step.embeddings.map((emb, idx) => {
          const x = getTokenX(idx, step.seqLen);
          const isSelected = idx === safeSelIdx;
          const tok = step.tokens[idx];

          return (
            <group key={`wemb-${idx}`}>
              <VectorPillar
                values={emb.wordSlice}
                position={[x, 0.15, 0]}
                height={PILLAR_H}
                positiveColor="#34d399"
                negativeColor="#fb7185"
                isSelected={isSelected}
                dimFactor={wordDim}
                onClick={() => setSelectedTokenIndex(idx)}
                onPointerOver={() => setHoveredTokenIndex(idx)}
                onPointerOut={() => setHoveredTokenIndex(null)}
              />

              {isWordFocused && (!isNarrowPhone || Math.abs(idx - safeSelIdx) <= 2) && (
                <Html position={[x, -0.22, 0.55]} center distanceFactor={14} zIndexRange={[5, 0]}>
                  <span
                    onClick={() => setSelectedTokenIndex(idx)}
                    className={`cursor-pointer rounded px-1.5 py-0.5 font-mono text-[10px] whitespace-nowrap ${
                      isSelected
                        ? 'bg-emerald-500/30 text-emerald-200 border border-emerald-400/60 font-bold'
                        : 'bg-slate-900/75 text-slate-300'
                    }`}
                  >
                    {tok.visibleToken}{' '}
                    <span className="text-emerald-400/80 text-[9px]">#{tok.tokenId}</span>
                  </span>
                </Html>
              )}

              {showPosGroup && (
                <Line
                  points={[
                    [x, 0.26, 0.12],
                    [x - 0.36, 0.28, zPos - zWord - 0.88],
                  ]}
                  color={isSelected ? '#34d399' : isPosFocused ? '#10b981' : '#1e293b'}
                  lineWidth={isSelected ? 3.2 : isPosFocused ? 1.7 : 1.1}
                  dashed={isPosFocused && isSelected}
                  dashSize={0.28}
                  gapSize={0.14}
                  transparent={isWordPast && !isPosFocused}
                  opacity={isPosFocused ? (isSelected ? 0.95 : 0.52) : isWordPast ? 0.4 : 1}
                />
              )}
            </group>
          );
        })}
      </group>

      {/* ==================== STEP 03: POSITIONAL EMBEDDING ==================== */}
      <StageRevealGroup visible={showPosGroup}>
      <group position={[0, 0, zPos]}>
        <mesh position={[0, -0.08, 0.08]}>
          <boxGeometry args={[Math.max(14, step.seqLen * 1.65 + 2.6), 0.12, 4.1]} />
          <meshStandardMaterial
            color={isPosPast ? '#100e18' : '#191624'}
            roughness={0.65}
            metalness={0.25}
          />
        </mesh>

        {(isPosFocused || activeStage === 'overview') && (
          <Html
            position={
              isOverviewLike
                ? [Math.min(-6.2, getTokenX(0, step.seqLen) - 1.2), 2.85, 0]
                : [0, 6.25, -1.0]
            }
            center
            zIndexRange={[12, 0]}
          >
            <div
              onClick={() => setActiveStage('pos-embedding')}
              className="cursor-pointer flex flex-col items-center gap-0.5 whitespace-nowrap group"
            >
              <span className="max-w-[92vw] truncate rounded-full bg-slate-950/92 group-hover:bg-amber-950 border border-amber-400/65 px-3 py-1 text-[11px] font-bold tracking-wide text-amber-200 shadow-lg transition-colors">
                {isOverviewLike
                  ? '03 · Positional Embedding'
                  : isNarrowPhone
                    ? `STEP 03 · Pos Emb (x₀ = E_word + ${Math.round(posBlend * 100)}% E_pos)`
                    : `STEP 03 · Positional Embedding (x₀ = Step 02 E_word + ${Math.round(posBlend * 100)}% New E_pos)`}
              </span>
            </div>
          </Html>
        )}

        {/* OVERHEAD 3D POSITION ENCODER BAR W_P (Clean standalone lookup slab — overlapping wave curve removed!) */}
        <group position={[0, 4.02, -0.88]}>
          <RoundedBox
            args={[Math.max(12.5, step.seqLen * 1.55 + 1.4), 0.36, 0.34]}
            radius={0.08}
            smoothness={3}
          >
            <meshStandardMaterial
              color={isPosPast ? '#1b160d' : '#291d09'}
              emissive="#d97706"
              emissiveIntensity={isPosPast ? 0 : 0.18 + posBlend * 0.35}
              roughness={0.4}
              metalness={0.3}
              transparent={!isPosPast && posBlend < 0.99}
              opacity={isPosPast ? 1 : Math.max(0.22, posBlend)}
            />
          </RoundedBox>

          {isPosFocused && (
            <Html position={[selectedX >= 0 ? -7.2 : 7.2, 0.02, 0.28]} center zIndexRange={[11, 0]}>
              <div
                className="pointer-events-none whitespace-nowrap rounded-lg bg-amber-950/95 border border-amber-400/70 px-2.5 py-0.5 text-[10.5px] font-bold text-amber-200 shadow-lg transition-opacity"
                style={{ opacity: 0.4 + posBlend * 0.6 }}
              >
                📐 Position Table W_P (Slot #0, #1… → E_pos)
              </div>
            </Html>
          )}
        </group>

        {/* Animated 3-Beat Fusion Orbs on the Active Token (Step 02 -> E_word + W_P -> E_pos -> ⊕ -> Final x_0) */}
        {isPosFocused && (
          <>
            <mesh ref={wordCarryOrbRef}>
              <sphereGeometry args={[0.13, 16, 16]} />
              <meshBasicMaterial color="#34d399" />
            </mesh>
            <mesh ref={posDropOrbRef}>
              <sphereGeometry args={[0.13, 16, 16]} />
              <meshBasicMaterial color="#fbbf24" />
            </mesh>
            <mesh ref={sumOutOrbRef} visible={false}>
              <sphereGeometry args={[0.16, 18, 18]} />
              <meshBasicMaterial color="#38bdf8" />
            </mesh>
          </>
        )}

        {step.embeddings.map((emb, idx) => {
          const x = getTokenX(idx, step.seqLen);
          const isSelected = idx === safeSelIdx;
          const blendedPosColor = posBlend < 0.25 ? '#34d399' : posBlend < 0.7 ? '#2dd4bf' : '#38bdf8';
          const posPillarOpacity = 0.03 + posBlend * 0.97;

          const zInputs = -0.88;
          const zAdder = 0.05;
          const zOut = 0.98;

          return (
            <group key={`pemb-${idx}`}>
              {/* BACK INPUT STEP: Holds Side-by-Side [Left: E_word from Step 02 | Right: New E_pos from W_P] */}
              <mesh position={[x, 0.12, zInputs]}>
                <boxGeometry args={[1.18, 0.24, 0.58]} />
                <meshStandardMaterial
                  color={isPosPast ? '#151320' : '#221c33'}
                  roughness={0.6}
                />
              </mesh>

              {/* ① LEFT INPUT PILLAR: Word Embedding E_word (Arrives unchanged from Step 02!) */}
              <VectorPillar
                values={emb.wordSlice}
                position={[x - 0.36, 0.3, zInputs]}
                height={1.62}
                width={0.22}
                depth={0.21}
                positiveColor="#34d399"
                negativeColor="#fb7185"
                isSelected={isSelected}
                dimFactor={posDim}
                onClick={() => setSelectedTokenIndex(idx)}
              />

              {/* Slot Emitter Node on Overhead Position Encoder Bar + Vertical Generation Beam */}
              <mesh position={[x + 0.36, 4.02, zInputs]}>
                <boxGeometry args={[isSelected ? 0.34 : 0.22, 0.44, 0.42]} />
                <meshStandardMaterial
                  color={isPosPast ? '#422c11' : isSelected ? '#fbbf24' : '#b45309'}
                  emissive="#f59e0b"
                  emissiveIntensity={isPosPast ? 0 : isSelected ? 0.75 * posBlend : 0.25 * posBlend}
                  transparent={!isPosPast && posBlend < 0.99}
                  opacity={isPosPast ? 1 : Math.max(0.18, posBlend)}
                />
              </mesh>
              <Line
                points={[
                  [x + 0.36, 3.78, zInputs],
                  [x + 0.36, 1.96, zInputs],
                ]}
                color={isPosPast ? '#57411d' : '#fbbf24'}
                lineWidth={isSelected && !isPosPast ? 2.8 : 1.2}
                dashed={isSelected && !isPosPast}
                dashSize={0.18}
                gapSize={0.1}
                transparent={!isPosPast}
                opacity={isPosPast ? 1 : 0.05 + posBlend * 0.9}
              />

              {/* ② RIGHT INPUT PILLAR: Newly Computed Positional Embedding E_pos (Opacity = posBlend in Step 03!) */}
              <VectorPillar
                values={emb.posSlice}
                position={[x + 0.36, 0.3, zInputs]}
                height={1.62}
                width={0.22}
                depth={0.21}
                maxAbs={idx === 0 ? 0.35 : 0.11}
                positiveColor="#fbbf24"
                negativeColor="#c084fc"
                isSelected={isSelected}
                dimFactor={posDim}
                allowTransparency={!isPosPast}
                opacity={posPillarOpacity}
                onClick={() => setSelectedTokenIndex(idx)}
              />

              {/* MIDDLE ELEMENT-WISE ADDER NODE (⊕): Merges Left E_word + Right E_pos! */}
              <Line
                points={[
                  [x - 0.36, 1.05, zInputs],
                  [x, 1.05, zAdder],
                ]}
                color={isPosPast ? '#1a473a' : '#34d399'}
                lineWidth={isSelected && !isPosPast ? 2.8 : 1.3}
              />
              <Line
                points={[
                  [x + 0.36, 1.05, zInputs],
                  [x, 1.05, zAdder],
                ]}
                color={isPosPast ? '#57411d' : '#fbbf24'}
                lineWidth={isSelected && !isPosPast ? 2.8 : 1.3}
                transparent={!isPosPast}
                opacity={isPosPast ? 1 : 0.05 + posBlend * (isSelected ? 0.92 : 0.65)}
              />

              <group position={[x, 1.05, zAdder]}>
                <mesh>
                  <sphereGeometry args={[isSelected && !isPosPast ? 0.17 : 0.105, 18, 18]} />
                  <meshStandardMaterial
                    color={isPosPast ? '#1e3a52' : isSelected ? '#f8fafc' : '#38bdf8'}
                    emissive={isSelected ? '#38bdf8' : '#0284c7'}
                    emissiveIntensity={isPosPast ? 0 : isSelected ? 0.85 : 0.35}
                  />
                </mesh>
                {isPosFocused && isSelected && (
                  <mesh ref={adderRingRef} rotation={[-Math.PI / 3, 0, 0]}>
                    <ringGeometry args={[0.21, 0.27, 24]} />
                    <meshBasicMaterial color="#38bdf8" side={THREE.DoubleSide} />
                  </mesh>
                )}
              </group>

              {/* Output Stream from ⊕ Adder forward into Final Step 03 Output Pillar x_0 */}
              <Line
                points={[
                  [x, 1.05, zAdder],
                  [x, 1.05, zOut],
                ]}
                color={isPosPast ? '#1e3a52' : '#38bdf8'}
                lineWidth={isSelected && !isPosPast ? 3.2 : 1.5}
              />

              {/* ③ FRONT OUTPUT PEDESTAL & PILLAR: Step 03 Final Combined Output x_0 = E_word + E_pos */}
              <mesh position={[x, 0.08, zOut]}>
                <cylinderGeometry args={[0.42, 0.48, 0.16, 24]} />
                <meshStandardMaterial
                  color={isPosPast ? '#0d1d2e' : isSelected ? '#0c4a6e' : '#0f2942'}
                  emissive="#0284c7"
                  emissiveIntensity={isPosPast ? 0 : isSelected ? 0.55 : 0.2}
                  roughness={0.45}
                />
              </mesh>

              <VectorPillar
                values={visualBlendedSlices[idx]}
                position={[x, 0.2, zOut]}
                height={1.95}
                width={0.33}
                depth={0.27}
                positiveColor={blendedPosColor}
                negativeColor="#fb923c"
                isSelected={isSelected}
                dimFactor={posDim}
                onClick={() => setSelectedTokenIndex(idx)}
                onPointerOver={() => setHoveredTokenIndex(idx)}
                onPointerOut={() => setHoveredTokenIndex(null)}
              />

              {/* Clear 3-Part Causal Callout Badges on the Selected Token (6-tier waterfall -> zero overlap!) */}
              {isPosFocused && isSelected && (
                <>
                  <Html position={[x - 1.45, 1.48, zInputs]} center zIndexRange={[11, 0]}>
                    <span className="pointer-events-none rounded-md bg-emerald-950/95 border border-emerald-400/85 px-2 py-0.5 font-mono text-[10.5px] font-bold text-emerald-200 whitespace-nowrap shadow-lg">
                      ① E_word (From 02 →)
                    </span>
                  </Html>
                  <Html position={[x + 0.55, 2.78, zInputs]} center zIndexRange={[11, 0]}>
                    <span
                      className="pointer-events-none rounded-md bg-amber-950/95 border border-amber-400/85 px-2 py-0.5 font-mono text-[10.5px] font-bold text-amber-200 whitespace-nowrap shadow-lg transition-opacity"
                      style={{ opacity: 0.35 + posBlend * 0.65 }}
                    >
                      ↓ ② New E_pos ({Math.round(posBlend * 100)}%)
                    </span>
                  </Html>
                  <Html position={[x + 0.42, 0.92, zAdder + 0.1]} center zIndexRange={[12, 0]}>
                    <span className="pointer-events-none rounded-full bg-slate-950 border-2 border-sky-400 px-1.5 py-0.2 font-mono text-[11px] font-extrabold text-sky-200 shadow-xl">
                      +
                    </span>
                  </Html>
                  <Html position={[x, -0.68, zOut + 0.38]} center zIndexRange={[12, 0]}>
                    <span className="pointer-events-none rounded-md bg-sky-950/95 border-2 border-sky-400 px-2.5 py-0.5 font-mono text-[10.5px] font-extrabold text-sky-100 whitespace-nowrap shadow-xl">
                      ③ Final x₀ = E_word + E_pos (pos #{idx})
                    </span>
                  </Html>
                </>
              )}

              {isPosFocused && !isSelected && (!isNarrowPhone || Math.abs(idx - safeSelIdx) <= 2) && (
                <Html position={[x, -0.24, zOut + 0.42]} center distanceFactor={18} zIndexRange={[5, 0]}>
                  <span
                    onClick={() => setSelectedTokenIndex(idx)}
                    className="cursor-pointer rounded px-1.5 py-0.5 font-mono text-[10px] whitespace-nowrap bg-slate-900/85 hover:bg-slate-800 text-amber-200/85"
                  >
                    pos #{idx} · {step.tokens[idx]?.visibleToken}
                  </span>
                </Html>
              )}

              {/* Residual Stream Highway forward from Step 03 Output x_0 to Self-Attention */}
              {!isPosFocused && (
                <Line
                  points={[
                    [x, 0.08, zOut],
                    [x, 0.05, STAGE_Z.selfAttention - zPos],
                  ]}
                  color={isSelected ? '#a78bfa' : '#1e293b'}
                  lineWidth={isSelected ? 2.5 : 1.1}
                  transparent={isPosPast}
                  opacity={isPosPast ? 0.4 : 1}
                />
              )}
            </group>
          );
        })}
      </group>
      </StageRevealGroup>
    </group>
  );
}
