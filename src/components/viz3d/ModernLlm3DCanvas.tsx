import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { Canvas, useFrame, useThree } from '@react-three/fiber';
import {
  Grid,
  Html,
  Line,
  OrbitControls,
  QuadraticBezierLine,
  RoundedBox,
  Stars,
} from '@react-three/drei';
import * as THREE from 'three';
import type { OrbitControls as OrbitControlsImpl } from 'three-stdlib';
import { ModernBlockSpec } from '../../engine/modernLlm';
import { StageRevealGroup } from '../../scene/shared/StageRevealGroup';
import { VectorPillar } from '../../scene/shared/VectorPillar';
import {
  buildModernWordGroups,
  FINAL_RMS_SLICE,
  getModernAttnWeights,
  getModernTokenX,
  MODERN_CANDIDATES,
  MODERN_STAGE_LIST,
  MODERN_STAGE_MAP,
  MODERN_STAGE_Z,
  MODERN_TOKENS,
  ModernStageId,
  MOE_EXPERT_SLICES,
  SHARED_GQA_KV,
} from './modernSceneData';

interface ModernLlm3DCanvasProps {
  spec: ModernBlockSpec;
}

const matTempObj = new THREE.Object3D();
const matTempCol = new THREE.Color();
const matPosCol = new THREE.Color('#34d399');
const matNegCol = new THREE.Color('#fb7185');
const matBaseCol = new THREE.Color('#0f172a');

interface StageBoundsSpec {
  dir: [number, number, number];
  xMin: number;
  xMax: number;
  yMin: number;
  yMax: number;
  zMin: number;
  zMax: number;
}

const WORLD_UP = new THREE.Vector3(0, 1, 0);

function getModernStageBounds(stage: ModernStageId): StageBoundsSpec {
  const seqLen = MODERN_TOKENS.length;
  const tokLeft = getModernTokenX(0, seqLen);
  const tokRight = getModernTokenX(seqLen - 1, seqLen);

  switch (stage) {
    case 'overview':
      return {
        dir: [39.5, 26.5, 34.5],
        xMin: Math.min(-8.2, tokLeft - 3.6),
        xMax: Math.max(8.2, tokRight + 3.2),
        yMin: -0.6,
        yMax: 5.8,
        zMin: MODERN_STAGE_Z.tokenizer - 1.8,
        zMax: MODERN_STAGE_Z.logitsSampling + 6.8,
      };
    case 'tokenizer': {
      const z = MODERN_STAGE_Z.tokenizer;
      return {
        dir: [0, 3.1, 11.5],
        xMin: Math.min(-7.4, tokLeft - 1.35),
        xMax: Math.max(7.4, tokRight + 1.35),
        yMin: -0.45,
        yMax: 5.05,
        zMin: z - 1.5,
        zMax: z + 1.5,
      };
    }
    case 'word-embedding': {
      const z = MODERN_STAGE_Z.wordEmbedding;
      return {
        dir: [0, 2.9, 11.6],
        xMin: Math.min(-7.6, tokLeft - 1.25),
        xMax: Math.max(7.8, tokRight + 1.25),
        yMin: -0.55,
        yMax: 5.65,
        zMin: z - 1.6,
        zMax: z + 1.2,
      };
    }
    case 'rms-norm': {
      const z = MODERN_STAGE_Z.rmsNormGate;
      return {
        dir: [2.8, 3.8, 11.5],
        xMin: Math.min(-7.6, tokLeft - 1.3),
        xMax: Math.max(7.6, tokRight + 1.3),
        yMin: -0.55,
        yMax: 5.2,
        zMin: z - 1.5,
        zMax: z + 1.5,
      };
    }
    case 'self-attention': {
      const z = MODERN_STAGE_Z.selfAttention;
      return {
        dir: [0, 4.2, 12.0],
        xMin: Math.min(-7.8, tokLeft - 3.6),
        xMax: Math.max(7.6, tokRight + 1.25),
        yMin: -0.65,
        yMax: 5.85,
        zMin: z - 1.8,
        zMax: z + 1.6,
      };
    }
    case 'moe-ffn': {
      const z = MODERN_STAGE_Z.moeFfn;
      return {
        dir: [8.8, 5.0, 11.2],
        xMin: -7.4,
        xMax: 7.4,
        yMin: -0.65,
        yMax: 6.1,
        zMin: z - 2.4,
        zMax: z + 2.4,
      };
    }
    case 'logits-sampling': {
      const z = MODERN_STAGE_Z.logitsSampling;
      return {
        dir: [0, 3.9, 11.5],
        xMin: -6.8,
        xMax: 6.8,
        yMin: -0.85,
        yMax: 5.8,
        zMin: z - 2.5,
        zMax: z + 4.2,
      };
    }
    case 'speculative-loop':
      return {
        dir: [42.5, 25.5, 29.5],
        xMin: Math.min(-8.2, tokLeft - 3.6),
        xMax: Math.max(8.6, tokRight + 3.8),
        yMin: -0.8,
        yMax: 8.4,
        zMin: MODERN_STAGE_Z.tokenizer - 1.8,
        zMax: MODERN_STAGE_Z.logitsSampling + 6.8,
      };
  }
}

function solveModernFraming(
  spec: StageBoundsSpec,
  viewportW: number,
  viewportH: number,
  fovDeg: number,
  outPos: THREE.Vector3,
  outTarget: THREE.Vector3
) {
  const W = Math.max(320, viewportW);
  const H = Math.max(420, viewportH);

  // Reserve clean safe margins for top Active Token bar (66px) and bottom Stage Dock (66px)
  const leftPx = 24;
  const rightPx = 24;
  const topPx = 68;
  const bottomPx = 68;

  const ndcLeft = -1 + (2 * leftPx) / W;
  const ndcRight = 1 - (2 * rightPx) / W;
  const ndcBottom = -1 + (2 * bottomPx) / H;
  const ndcTop = 1 - (2 * topPx) / H;

  const cx = (ndcLeft + ndcRight) * 0.5;
  const cy = (ndcBottom + ndcTop) * 0.5;
  const hx = Math.max(0.2, (ndcRight - ndcLeft) * 0.5 * 0.92);
  const hy = Math.max(0.2, (ndcTop - ndcBottom) * 0.5 * 0.92);

  const tanY = Math.tan(THREE.MathUtils.degToRad(fovDeg * 0.5));
  const tanX = tanY * (W / H);

  const unitDir = new THREE.Vector3(...spec.dir).normalize();
  const forward = unitDir.clone().negate();
  const right = new THREE.Vector3().crossVectors(forward, WORLD_UP).normalize();
  const camUp = new THREE.Vector3().crossVectors(right, forward).normalize();

  const center = new THREE.Vector3(
    (spec.xMin + spec.xMax) * 0.5,
    (spec.yMin + spec.yMax) * 0.5,
    (spec.zMin + spec.zMax) * 0.5
  );

  const xs = [spec.xMin, spec.xMax];
  const ys = [spec.yMin, spec.yMax];
  const zs = [spec.zMin, spec.zMax];
  const relCorners: Array<{ x: number; y: number; z: number }> = [];
  const delta = new THREE.Vector3();

  for (const px of xs) {
    for (const py of ys) {
      for (const pz of zs) {
        delta.set(px - center.x, py - center.y, pz - center.z);
        relCorners.push({
          x: delta.dot(right),
          y: delta.dot(camUp),
          z: delta.dot(unitDir),
        });
      }
    }
  }

  let D = 8;
  for (const p of relCorners) {
    const reqDx = p.z + Math.abs(p.x + cx * p.z * tanX) / (hx * tanX);
    const reqDy = p.z + Math.abs(p.y + cy * p.z * tanY) / (hy * tanY);
    D = Math.max(D, reqDx, reqDy);
  }

  let ux = -cx * D * tanX;
  let uy = -cy * D * tanY;

  for (let iter = 0; iter < 6; iter++) {
    let minNx = Infinity;
    let maxNx = -Infinity;
    let minNy = Infinity;
    let maxNy = -Infinity;

    for (const p of relCorners) {
      const depth = Math.max(1, D - p.z);
      const nx = (p.x - ux) / (depth * tanX);
      const ny = (p.y - uy) / (depth * tanY);
      if (nx < minNx) minNx = nx;
      if (nx > maxNx) maxNx = nx;
      if (ny < minNy) minNy = ny;
      if (ny > maxNy) maxNy = ny;
    }

    const midNx = (minNx + maxNx) * 0.5;
    const midNy = (minNy + maxNy) * 0.5;
    ux += (midNx - cx) * D * tanX;
    uy += (midNy - cy) * D * tanY;

    minNx = Infinity;
    maxNx = -Infinity;
    minNy = Infinity;
    maxNy = -Infinity;
    for (const p of relCorners) {
      const depth = Math.max(1, D - p.z);
      const nx = (p.x - ux) / (depth * tanX);
      const ny = (p.y - uy) / (depth * tanY);
      if (nx < minNx) minNx = nx;
      if (nx > maxNx) maxNx = nx;
      if (ny < minNy) minNy = ny;
      if (ny > maxNy) maxNy = ny;
    }
    const scaleX = (maxNx - minNx) / (2 * hx);
    const scaleY = (maxNy - minNy) / (2 * hy);
    const neededScale = Math.max(scaleX, scaleY);
    if (
      Math.abs(neededScale - 1) < 0.003 &&
      Math.abs(midNx - cx) < 0.005 &&
      Math.abs(midNy - cy) < 0.005
    ) {
      break;
    }
    D *= neededScale;
    ux *= neededScale;
    uy *= neededScale;
  }

  outTarget.copy(center).addScaledVector(right, ux).addScaledVector(camUp, uy);
  outPos.copy(outTarget).addScaledVector(unitDir, D);
}

/**
 * Exact Part I CameraRig behavior with sub-frustum viewport solver:
 * smooth exponential glide on stage switch, full OrbitControls freedom.
 */
function ModernCameraRig({ activeStage }: { activeStage: ModernStageId }) {
  const controlsRef = useRef<OrbitControlsImpl | null>(null);
  const { camera, size } = useThree();
  const desiredPos = useRef(new THREE.Vector3());
  const desiredTarget = useRef(new THREE.Vector3());
  const animatingRef = useRef(true);

  useEffect(() => {
    const bounds = getModernStageBounds(activeStage);
    const fov = camera instanceof THREE.PerspectiveCamera ? camera.fov : 44;
    solveModernFraming(bounds, size.width, size.height, fov, desiredPos.current, desiredTarget.current);
    animatingRef.current = true;
  }, [activeStage, size.width, size.height, camera]);

  useFrame((_, delta) => {
    if (!animatingRef.current || !controlsRef.current) return;
    const alpha = 1 - Math.exp(-4.6 * Math.min(delta, 0.05));
    camera.position.lerp(desiredPos.current, alpha);
    controlsRef.current.target.lerp(desiredTarget.current, alpha);
    controlsRef.current.update();

    if (
      camera.position.distanceTo(desiredPos.current) < 0.08 &&
      controlsRef.current.target.distanceTo(desiredTarget.current) < 0.08
    ) {
      animatingRef.current = false;
    }
  });

  return (
    <OrbitControls
      ref={controlsRef}
      makeDefault
      enableDamping
      dampingFactor={0.08}
      minDistance={5}
      maxDistance={95}
      maxPolarAngle={Math.PI / 2 - 0.03}
      mouseButtons={{
        LEFT: THREE.MOUSE.PAN,
        MIDDLE: THREE.MOUSE.DOLLY,
        RIGHT: THREE.MOUSE.ROTATE,
      }}
      onStart={() => {
        animatingRef.current = false;
      }}
    />
  );
}

/**
 * Exact Part I True WebGL 160-Cell 3D Embedding Matrix Slab (5 rows x 32 channels)
 */
function ModernEmbeddingSlab3D({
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
      const rowId = Math.max(0, tokenId + off);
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
    <group position={[-2.45, 3.95, -0.95]}>
      <RoundedBox args={[3.05, 1.38, 0.08]} radius={0.06} smoothness={3} position={[0, 0, -0.02]}>
        <meshStandardMaterial color="#05131d" roughness={0.45} metalness={0.35} />
      </RoundedBox>
      <mesh position={[0, 0.115, 0.06]}>
        <boxGeometry args={[2.82, 0.02, 0.06]} />
        <meshBasicMaterial color="#34d399" />
      </mesh>
      <mesh position={[0, -0.115, 0.06]}>
        <boxGeometry args={[2.82, 0.02, 0.06]} />
        <meshBasicMaterial color="#34d399" />
      </mesh>
      <instancedMesh ref={cellsRef} args={[undefined, undefined, totalCells]}>
        <boxGeometry args={[1, 1, 1]} />
        <meshStandardMaterial roughness={0.28} metalness={0.18} toneMapped={false} />
      </instancedMesh>
      <Html position={[0, 0.96, 0]} center zIndexRange={[8, 0]}>
        <div className="pointer-events-none whitespace-nowrap rounded-xl bg-slate-950/95 border border-emerald-400/60 px-2.5 py-0.5 text-center shadow-xl">
          <span className="text-[10.5px] font-extrabold text-emerald-300">📚 Token Matrix W_E</span>{' '}
          <span className="font-mono text-[9.5px] text-slate-300">[151,936 × d_model]</span>
        </div>
      </Html>
      <Html position={[-2.25, 0, 0.08]} center zIndexRange={[8, 0]}>
        <div className="pointer-events-none whitespace-nowrap rounded-lg bg-emerald-500 px-2 py-0.5 font-mono text-[9.5px] font-extrabold text-slate-950 shadow-lg">
          Row #{tokenId} ({tokenLabel}) →
        </div>
      </Html>
    </group>
  );
}

/** Spinning golden 3D RoPE rotary halo around Q and shared K VectorPillars */
function RopeRotaryRing({
  position,
  dimmed,
}: {
  position: [number, number, number];
  dimmed?: boolean;
}) {
  const ref = useRef<THREE.Mesh>(null);
  useFrame((_, delta) => {
    if (ref.current) {
      ref.current.rotation.z += Math.min(delta, 0.05) * 1.65;
    }
  });
  return (
    <mesh ref={ref} position={position} rotation={[Math.PI / 2, 0, 0]}>
      <torusGeometry args={[0.26, 0.028, 10, 28]} />
      <meshStandardMaterial
        color={dimmed ? '#473616' : '#fbbf24'}
        emissive={dimmed ? '#000000' : '#d97706'}
        emissiveIntensity={dimmed ? 0 : 0.85}
        roughness={0.25}
      />
    </mesh>
  );
}

/* ============================================================================
 * STAGE 01: BPE SUBWORD TOKENIZER (Exact Part I Style)
 * ========================================================================== */
function ModernTokenizerStage({
  activeStage,
  setActiveStage,
  selectedIdx,
  setSelectedIdx,
}: {
  activeStage: ModernStageId;
  setActiveStage: (s: ModernStageId) => void;
  selectedIdx: number;
  setSelectedIdx: (i: number) => void;
}) {
  const isFocused = activeStage === 'tokenizer';
  const isOverviewLike = activeStage === 'overview' || activeStage === 'speculative-loop';
  const isPastStage = !isFocused && !isOverviewLike;
  const seqLen = MODERN_TOKENS.length;
  const { wordGroups, tokenToGroup } = useMemo(() => buildModernWordGroups(MODERN_TOKENS), []);

  return (
    <group position={[0, 0, MODERN_STAGE_Z.tokenizer]}>
      <mesh position={[0, -0.08, 0]}>
        <boxGeometry args={[Math.max(15, seqLen * 1.65 + 2.6), 0.12, 3.0]} />
        <meshStandardMaterial
          color={isPastStage ? '#090e1c' : '#0b1329'}
          roughness={0.65}
          metalness={0.25}
        />
      </mesh>

      {(isFocused || activeStage === 'overview') && (
        <Html
          position={
            activeStage === 'overview'
              ? [Math.min(-6.4, getModernTokenX(0, seqLen) - 1.3), 2.85, 0]
              : [0, 4.55, -0.8]
          }
          center
          zIndexRange={[12, 0]}
        >
          <div
            onClick={() => setActiveStage('tokenizer')}
            className="cursor-pointer flex flex-col items-center gap-1 whitespace-nowrap group"
          >
            <span className="rounded-full bg-slate-950/92 group-hover:bg-sky-950 border border-sky-400/65 px-3 py-1 text-[11px] font-bold tracking-wide text-sky-200 shadow-lg transition-colors">
              {isOverviewLike
                ? '01 · BPE Tokenizer (151K+ Vocab)'
                : 'STEP 01 · Modern Byte-Level BPE Tokenizer (151K–256K Vocab)'}
            </span>
          </div>
        </Html>
      )}

      {/* Tier 1: Unsplit Word Blocks */}
      {wordGroups.map((wg) => {
        const containsSelected = wg.tokenIndices.includes(selectedIdx);
        return (
          <group key={`wg-${wg.wordIndex}`} position={[wg.centerX, 3.35, -0.35]}>
            <RoundedBox args={[wg.widthX, 0.56, 0.24]} radius={0.08} smoothness={3}>
              <meshStandardMaterial
                color={
                  isPastStage
                    ? wg.isMultiSubword
                      ? '#22152e'
                      : '#121b33'
                    : wg.isMultiSubword
                      ? '#3b1d4a'
                      : '#172554'
                }
                emissive={wg.isMultiSubword ? '#9333ea' : containsSelected ? '#0284c7' : '#000000'}
                emissiveIntensity={isPastStage ? 0 : wg.isMultiSubword ? 0.45 : containsSelected ? 0.35 : 0}
                roughness={isPastStage ? 0.6 : 0.35}
                metalness={0.2}
              />
            </RoundedBox>
            {isFocused && (
              <Html position={[0, 0, 0.16]} center zIndexRange={[10, 0]}>
                <div
                  onClick={() => setSelectedIdx(wg.tokenIndices[0])}
                  className={`cursor-pointer rounded-md px-1.5 py-0.5 text-center whitespace-nowrap border ${
                    wg.isMultiSubword
                      ? 'bg-fuchsia-950/90 border-fuchsia-400/70 text-fuchsia-100 shadow-md'
                      : 'bg-slate-900/85 border-slate-700/80 text-slate-200'
                  }`}
                >
                  <span className="font-mono text-[10px] font-semibold">{wg.rawWordText}</span>
                  {wg.isMultiSubword && (
                    <span className="ml-1 rounded bg-amber-500/30 px-1 text-[8.5px] font-bold text-amber-200">
                      ✂️ {wg.tokenIndices.length}-way
                    </span>
                  )}
                </div>
              </Html>
            )}
          </group>
        );
      })}

      {/* Tier 2: Subword Tiles + Leading Space Blocks + Tier 3: Token ID Plaques */}
      {MODERN_TOKENS.map((tok, idx) => {
        const x = getModernTokenX(idx, seqLen);
        const isSelected = idx === selectedIdx;
        const parentWord = tokenToGroup.get(idx);
        const tileColor = tok.isGenerated
          ? isSelected
            ? '#10b981'
            : '#065f46'
          : parentWord?.isMultiSubword
            ? isSelected
              ? '#c026d3'
              : '#581c87'
            : isSelected
              ? '#0284c7'
              : '#1e293b';

        return (
          <group key={`tok-${idx}`} position={[x, 0, 0]}>
            <group
              position={[0, isSelected ? 1.86 : 1.72, 0]}
              onClick={(e) => {
                e.stopPropagation();
                setSelectedIdx(idx);
              }}
            >
              {tok.hasLeadingSpace && (
                <mesh position={[-0.54, 0, 0.04]}>
                  <boxGeometry args={[0.22, 0.68, 0.34]} />
                  <meshStandardMaterial
                    color={isPastStage ? '#143852' : '#0ea5e9'}
                    emissive="#0284c7"
                    emissiveIntensity={isPastStage ? 0 : 0.6}
                    roughness={isPastStage ? 0.55 : 0.25}
                  />
                </mesh>
              )}
              <RoundedBox args={[1.28, 0.72, 0.32]} radius={0.08} smoothness={4}>
                <meshStandardMaterial
                  color={
                    isPastStage
                      ? parentWord?.isMultiSubword
                        ? '#2b193d'
                        : '#162033'
                      : tileColor
                  }
                  emissive={isSelected ? '#0284c7' : '#000000'}
                  emissiveIntensity={isPastStage ? 0 : isSelected ? 0.55 : 0}
                  roughness={isPastStage ? 0.55 : 0.25}
                  metalness={0.25}
                />
              </RoundedBox>
              {isFocused && (
                <Html position={[0, 0, 0.2]} center zIndexRange={[10, 0]}>
                  <div
                    onClick={() => setSelectedIdx(idx)}
                    className={`cursor-pointer rounded-md px-1.5 py-0.5 font-mono text-[10px] font-bold text-white whitespace-nowrap ${
                      isSelected ? 'ring-1 ring-sky-300 bg-slate-950/92' : 'bg-slate-950/80'
                    }`}
                  >
                    {tok.visibleToken}
                  </div>
                </Html>
              )}
            </group>

            <Line
              points={[
                [(parentWord ? parentWord.centerX : x) - x, 3.05, -0.35],
                [0, 1.72, 0],
                [0, 0.55, 0.3],
              ]}
              color={
                isPastStage
                  ? '#1e293b'
                  : parentWord?.isMultiSubword
                    ? '#e879f9'
                    : isSelected
                      ? '#38bdf8'
                      : '#334155'
              }
              lineWidth={isSelected && !isPastStage ? 2.4 : 1.2}
            />

            <mesh
              position={[0, 0.45, 0.3]}
              onClick={(e) => {
                e.stopPropagation();
                setSelectedIdx(idx);
              }}
            >
              <boxGeometry args={[1.18, 0.42, 0.28]} />
              <meshStandardMaterial
                color={isPastStage ? '#111a2b' : isSelected ? '#0369a1' : '#0f172a'}
                roughness={0.45}
                metalness={0.3}
              />
            </mesh>

            {isFocused && (
              <Html position={[0, 0.45, 0.48]} center zIndexRange={[8, 0]}>
                <div className="pointer-events-none rounded bg-slate-950/85 border border-slate-700/70 px-1.5 py-0.5 font-mono text-[9px] text-slate-300 whitespace-nowrap">
                  #{tok.tokenId}
                </div>
              </Html>
            )}
          </group>
        );
      })}
    </group>
  );
}

/* ============================================================================
 * STAGE 02 & 03: TOKEN EMBEDDING (NO W_pos!) + PRE-RMSNORM
 * ========================================================================== */
function ModernEmbeddingAndNormStage({
  activeStage,
  setActiveStage,
  selectedIdx,
  setSelectedIdx,
}: {
  activeStage: ModernStageId;
  setActiveStage: (s: ModernStageId) => void;
  selectedIdx: number;
  setSelectedIdx: (i: number) => void;
}) {
  const isWordFocused = activeStage === 'word-embedding';
  const isNormFocused = activeStage === 'rms-norm';
  const isOverviewLike = activeStage === 'overview' || activeStage === 'speculative-loop';
  const isWordPast = !isWordFocused && !isOverviewLike && MODERN_STAGE_MAP[activeStage].zPos > MODERN_STAGE_Z.wordEmbedding;
  const isNormPast = !isNormFocused && !isOverviewLike && MODERN_STAGE_MAP[activeStage].zPos > MODERN_STAGE_Z.rmsNormGate;
  const showNormGroup = isOverviewLike || MODERN_STAGE_Z.rmsNormGate <= MODERN_STAGE_MAP[activeStage].zPos;

  const seqLen = MODERN_TOKENS.length;
  const selectedTok = MODERN_TOKENS[selectedIdx];
  const selectedX = getModernTokenX(selectedIdx, seqLen);

  // Flying Row-to-Pillar animation (exact Part I EmbeddingStage choreography)
  const flyingRowRef = useRef<THREE.Group>(null);
  const lookupAnimRef = useRef(0);

  useEffect(() => {
    if (isWordFocused) {
      lookupAnimRef.current = -0.06;
    }
  }, [isWordFocused, selectedIdx]);

  useFrame((_, delta) => {
    const dt = Math.min(delta, 0.05);
    const speed = isWordFocused ? 0.88 : 1.05;
    lookupAnimRef.current += dt * speed;
    if (isWordFocused) {
      if (lookupAnimRef.current > 1.36) lookupAnimRef.current = 0;
    } else {
      lookupAnimRef.current = Math.min(1.0, lookupAnimRef.current);
    }

    const rawL = lookupAnimRef.current;
    const t = THREE.MathUtils.clamp(rawL, 0, 1);
    const ease = 1 - Math.pow(1 - t, 3);
    const flyer = flyingRowRef.current;
    if (flyer) {
      flyer.position.x = THREE.MathUtils.lerp(-2.45 - 0.92, selectedX, ease);
      flyer.position.y = THREE.MathUtils.lerp(3.95, 0.15, ease);
      flyer.position.z = THREE.MathUtils.lerp(-0.73, 0, ease) + Math.sin(ease * Math.PI) * 0.75;
      flyer.rotation.z = THREE.MathUtils.lerp(-Math.PI / 2, 0, ease);
      const envIn = rawL < 0 ? 0 : Math.min(1, rawL / 0.1);
      const envOut = rawL > 1.14 ? Math.max(0, 1 - (rawL - 1.14) / 0.22) : 1;
      const env = envIn * envOut;
      flyer.visible = isWordFocused && env > 0.02;
      flyer.scale.setScalar(Math.max(0.02, env));
    }
  });

  return (
    <>
      {/* STEP 02: TOKEN EMBEDDING LOOKUP */}
      <group position={[0, 0, MODERN_STAGE_Z.wordEmbedding]}>
        <mesh position={[0, -0.08, 0]}>
          <boxGeometry args={[Math.max(15, seqLen * 1.65 + 2.6), 0.12, 2.8]} />
          <meshStandardMaterial
            color={isWordPast ? '#08131a' : '#091a24'}
            roughness={0.65}
            metalness={0.25}
          />
        </mesh>

        {(isWordFocused || activeStage === 'overview') && (
          <Html
            position={
              activeStage === 'overview'
                ? [Math.max(6.4, getModernTokenX(seqLen - 1, seqLen) + 1.3), 2.55, 0]
                : [0, 5.15, -0.8]
            }
            center
            zIndexRange={[12, 0]}
          >
            <div
              onClick={() => setActiveStage('word-embedding')}
              className="cursor-pointer flex flex-col items-center gap-1 whitespace-nowrap group"
            >
              <span className="rounded-full bg-slate-950/92 group-hover:bg-emerald-950 border border-emerald-400/65 px-3 py-1 text-[11px] font-bold tracking-wide text-emerald-200 shadow-lg transition-colors">
                {isOverviewLike
                  ? '02 · Token Emb (No +W_pos)'
                  : 'STEP 02 · Token Embedding Lookup (No Additive W_pos Table!)'}
              </span>
            </div>
          </Html>
        )}

        {isWordFocused && (
          <>
            <ModernEmbeddingSlab3D
              tokenId={selectedTok.tokenId}
              tokenLabel={selectedTok.visibleToken}
              wordSlice={selectedTok.embSlice}
            />
            <group ref={flyingRowRef}>
              <VectorPillar
                values={selectedTok.embSlice}
                height={1.85}
                width={0.38}
                depth={0.3}
                positiveColor="#34d399"
                negativeColor="#fb7185"
                isSelected
              />
            </group>
            {/* Explicit Ghosted Callout showing W_pos was eliminated */}
            <Html position={[3.15, 3.85, -0.75]} center zIndexRange={[8, 0]}>
              <div className="pointer-events-none rounded-xl bg-slate-950/95 border border-amber-400/55 px-3 py-1.5 text-left shadow-xl max-w-[215px]">
                <div className="font-mono text-[10px] font-extrabold text-amber-300">
                  ✕ Learned W_pos Eliminated
                </div>
                <div className="mt-0.5 text-[9.5px] text-slate-300 leading-snug">
                  Pure token embeddings enter the stream; position is injected via{' '}
                  <span className="text-amber-200 font-semibold">RoPE</span> inside Attention.
                </div>
              </div>
            </Html>
          </>
        )}

        {MODERN_TOKENS.map((tok, idx) => {
          const x = getModernTokenX(idx, seqLen);
          const isSel = idx === selectedIdx;
          return (
            <group key={`emb-p-${idx}`} position={[x, 0, 0]}>
              <VectorPillar
                values={tok.embSlice}
                position={[0, 0.15, 0]}
                height={1.85}
                width={0.4}
                depth={0.32}
                positiveColor="#34d399"
                negativeColor="#fb7185"
                isSelected={isSel}
                dimFactor={isWordPast ? 0.44 : 1.0}
                onClick={() => setSelectedIdx(idx)}
              />
              {/* Residual highway rail forward to Pre-RMSNorm */}
              <Line
                points={[
                  [0, 0.12, 0.25],
                  [0, 0.12, MODERN_STAGE_Z.rmsNormGate - MODERN_STAGE_Z.wordEmbedding - 0.25],
                ]}
                color={isSel && !isWordPast ? '#34d399' : '#1e293b'}
                lineWidth={isSel && !isWordPast ? 2.0 : 1.1}
              />
            </group>
          );
        })}
      </group>

      {/* STEP 03: PRE-RMSNORM GATE (Replaces GPT-2's Pos Emb slot at Z = -4.1!) */}
      <StageRevealGroup visible={showNormGroup}>
        <group position={[0, 0, MODERN_STAGE_Z.rmsNormGate]}>
          <mesh position={[0, -0.08, 0]}>
            <boxGeometry args={[Math.max(15, seqLen * 1.65 + 2.6), 0.12, 2.6]} />
            <meshStandardMaterial
              color={isNormPast ? '#08121d' : '#0a1c2e'}
              roughness={0.65}
              metalness={0.25}
            />
          </mesh>

          {(isNormFocused || activeStage === 'overview') && (
            <Html
              position={
                activeStage === 'overview'
                  ? [Math.min(-6.4, getModernTokenX(0, seqLen) - 1.3), 2.5, 0]
                  : [0, 4.75, -0.8]
              }
              center
              zIndexRange={[12, 0]}
            >
              <div
                onClick={() => setActiveStage('rms-norm')}
                className="cursor-pointer flex flex-col items-center gap-1 whitespace-nowrap group"
              >
                <span className="rounded-full bg-slate-950/92 group-hover:bg-cyan-950 border border-cyan-400/65 px-3 py-1 text-[11px] font-bold tracking-wide text-cyan-200 shadow-lg transition-colors">
                  {isOverviewLike
                    ? '03 · Pre-RMSNorm'
                    : 'STEP 03 · Pre-RMSNorm (x / RMS(x) · γ — Single-Pass Scaling, No μ Shift)'}
                </span>
              </div>
            </Html>
          )}

          {/* Sleek Crystalline RMSNorm Scaling Frame spanning all token lanes */}
          <RoundedBox
            args={[seqLen * 1.58 + 1.0, 2.25, 0.12]}
            radius={0.06}
            smoothness={3}
            position={[0, 1.15, 0]}
          >
            <meshStandardMaterial
              color={isNormPast ? '#0c2433' : '#0e7490'}
              emissive={isNormPast ? '#000000' : '#06b6d4'}
              emissiveIntensity={isNormPast ? 0 : 0.35}
              transparent
              opacity={isNormPast ? 0.22 : 0.28}
              roughness={0.2}
            />
          </RoundedBox>

          {MODERN_TOKENS.map((tok, idx) => {
            const x = getModernTokenX(idx, seqLen);
            const isSel = idx === selectedIdx;
            return (
              <group key={`rms-p-${idx}`} position={[x, 0, 0]}>
                <VectorPillar
                  values={tok.rms1Slice}
                  position={[0, 0.15, 0]}
                  height={1.8}
                  width={0.38}
                  depth={0.3}
                  positiveColor="#22d3ee"
                  negativeColor="#818cf8"
                  isSelected={isSel}
                  dimFactor={isNormPast ? 0.44 : 1.0}
                  onClick={() => setSelectedIdx(idx)}
                />
                <Line
                  points={[
                    [0, 0.12, 0.25],
                    [0, 0.12, MODERN_STAGE_Z.selfAttention - MODERN_STAGE_Z.rmsNormGate - 0.55],
                  ]}
                  color={isSel && !isNormPast ? '#22d3ee' : '#1e293b'}
                  lineWidth={isSel && !isNormPast ? 2.0 : 1.1}
                />
              </group>
            );
          })}
        </group>
      </StageRevealGroup>
    </>
  );
}

/* ============================================================================
 * STAGE 04: ROPE + GROUPED-QUERY ATTENTION (GQA) + KV CACHE
 * ========================================================================== */
function ModernAttentionStage({
  activeStage,
  setActiveStage,
  selectedIdx,
  setSelectedIdx,
  selectedLayer,
  setSelectedLayer,
}: {
  activeStage: ModernStageId;
  setActiveStage: (s: ModernStageId) => void;
  selectedIdx: number;
  setSelectedIdx: (i: number) => void;
  selectedLayer: number;
  setSelectedLayer: (l: number) => void;
}) {
  const isFocused = activeStage === 'self-attention';
  const isOverviewLike = activeStage === 'overview' || activeStage === 'speculative-loop';
  const isPastStage = !isFocused && !isOverviewLike;
  const stageDim = isPastStage ? 0.44 : 1.0;
  const seqLen = MODERN_TOKENS.length;

  const pulseGroupRef = useRef<THREE.Group>(null);
  const attnWeights = useMemo(
    () => getModernAttnWeights(selectedIdx, selectedLayer),
    [selectedIdx, selectedLayer]
  );

  // Shared GQA KV group X centers (3 shared KV clusters serving 9 Query tokens -> 3:1 GQA!)
  const kvGroupX = (g: number) => getModernTokenX(g * 3 + 1, seqLen);

  // Build QuadraticBezierLine attention curves from shared GQA KV clusters -> active Query pillar!
  const arcCurves = useMemo(() => {
    const dstX = getModernTokenX(selectedIdx, seqLen);
    return MODERN_TOKENS.map((tok, srcIdx) => {
      if (srcIdx > selectedIdx) return null;
      const w = attnWeights[srcIdx] ?? 0;
      if (w < 0.04) return null;
      const srcKvX = kvGroupX(tok.gqaGroup);
      const dist = Math.abs(dstX - srcKvX) + Math.abs(selectedIdx - srcIdx) * 0.35;
      const midX = (srcKvX + dstX) * 0.5;
      const peakY = 2.35 + Math.min(4.2, dist * 0.28) + w * 1.4;
      const curve = new THREE.QuadraticBezierCurve3(
        new THREE.Vector3(srcKvX, 1.82, 0.65),
        new THREE.Vector3(midX, peakY, 0),
        new THREE.Vector3(dstX, 1.82, -0.55)
      );
      return { srcIdx, weight: w, curve, srcKvX, midX, peakY };
    }).filter((item): item is NonNullable<typeof item> => item !== null);
  }, [selectedIdx, seqLen, attnWeights]);

  useFrame(({ clock }) => {
    const grp = pulseGroupRef.current;
    if (!grp) return;
    const tBase = clock.getElapsedTime() * 0.58;
    grp.children.forEach((child, i) => {
      const arc = arcCurves[i];
      if (!arc) return;
      const t = (tBase + i * 0.23) % 1;
      arc.curve.getPoint(t, child.position);
    });
  });

  return (
    <group position={[0, 0, MODERN_STAGE_Z.selfAttention]}>
      {/* Stage Platform */}
      <mesh position={[0, -0.08, 0]}>
        <boxGeometry args={[Math.max(15, seqLen * 1.65 + 3.0), 0.14, 3.8]} />
        <meshStandardMaterial
          color={isPastStage ? '#0c0a18' : '#130f29'}
          roughness={0.65}
          metalness={0.25}
        />
      </mesh>

      {/* Stage Pill Banner */}
      {(isFocused || activeStage === 'overview') && (
        <Html
          position={
            isOverviewLike
              ? [Math.max(6.4, getModernTokenX(seqLen - 1, seqLen) + 1.3), 2.55, 0]
              : [0, 5.45, -1.6]
          }
          center
          zIndexRange={[12, 0]}
        >
          <div
            onClick={() => setActiveStage('self-attention')}
            className="cursor-pointer flex flex-col items-center gap-1 whitespace-nowrap group"
          >
            <span className="rounded-full bg-slate-950/92 group-hover:bg-violet-950 border border-violet-400/65 px-3 py-1 text-[11px] font-bold tracking-wide text-violet-200 shadow-lg transition-colors">
              {isOverviewLike
                ? `04 · RoPE + GQA + KV Cache (L${selectedLayer})`
                : `STEP 04 · RoPE Rotary Q/K + Grouped-Query Attention (3:1 Shared KV Cache · Layer ${selectedLayer})`}
            </span>
          </div>
        </Html>
      )}

      {/* Left-Side Deep Layer Stack Tower (16 visible representative blocks, exact Part I style) */}
      <group position={[getModernTokenX(0, seqLen) - 2.75, 0.2, 0]}>
        {isFocused && (
          <Html position={[0, 4.4, 0]} center zIndexRange={[5, 0]}>
            <div className="pointer-events-none whitespace-nowrap rounded bg-violet-950/90 border border-violet-500/40 px-2 py-0.5 text-[9.5px] font-mono text-violet-200">
              Deep Layer Stack
            </div>
          </Html>
        )}
        {Array.from({ length: 16 }, (_, l) => {
          const isCur = l === selectedLayer;
          return (
            <mesh
              key={`layer-${l}`}
              position={[0, l * 0.25 + 0.15, 0]}
              onClick={(e) => {
                e.stopPropagation();
                setSelectedLayer(l);
              }}
            >
              <boxGeometry args={[isCur ? 1.15 : 0.85, 0.17, isCur ? 1.15 : 0.85]} />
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

      {/* FRONT ROW (Z = -0.55): All 9 Query Heads (Sky VectorPillars + Spinning Golden RoPE Rings) */}
      {MODERN_TOKENS.map((tok, idx) => {
        const x = getModernTokenX(idx, seqLen);
        const isTarget = idx === selectedIdx;
        const gqaX = kvGroupX(tok.gqaGroup);
        return (
          <group key={`q-tok-${idx}`} position={[x, 0, -0.55]}>
            <VectorPillar
              values={tok.qSlice}
              position={[0, 0.16, 0]}
              height={1.58}
              width={0.26}
              depth={0.24}
              maxAbs={1.5}
              positiveColor="#38bdf8"
              negativeColor="#0284c7"
              isSelected={isTarget}
              isDimmed={isFocused && !isTarget}
              dimFactor={stageDim}
              onClick={() => setSelectedIdx(idx)}
            />
            <RopeRotaryRing position={[0, 1.86, 0]} dimmed={isPastStage} />

            {/* Subtle GQA group floor trace connecting each of the 3 Queries to its shared KV cluster */}
            <Line
              points={[
                [0, 0.06, 0.18],
                [gqaX - x, 0.06, 1.2],
              ]}
              color={isPastStage ? '#1e1b4b' : isTarget ? '#38bdf8' : '#312e81'}
              lineWidth={isTarget && !isPastStage ? 2.0 : 1.1}
            />

            {isFocused && isTarget && (
              <Html position={[0, 2.35, 0]} center zIndexRange={[9, 0]}>
                <div className="pointer-events-none rounded-md bg-slate-950/95 border border-amber-400/60 px-2 py-0.5 font-mono text-[9.5px] font-extrabold text-amber-200 whitespace-nowrap shadow-lg">
                  RoPE(Q_{idx}) → Group #{tok.gqaGroup + 1}
                </div>
              </Html>
            )}
          </group>
        );
      })}

      {/* BACK ROW (Z = +0.65): 3 Shared GQA [K | V] VectorPillar Clusters inside KV Cache Vaults */}
      {SHARED_GQA_KV.map((kv) => {
        const gx = kvGroupX(kv.group);
        const activeGroup = MODERN_TOKENS[selectedIdx].gqaGroup === kv.group;
        return (
          <group key={`gqa-kv-${kv.group}`} position={[gx, 0, 0.65]}>
            {/* KV Cache Vault Pedestal Base */}
            <RoundedBox
              args={[2.35, 0.12, 0.92]}
              radius={0.04}
              smoothness={2}
              position={[0, 0.04, 0]}
            >
              <meshStandardMaterial
                color={isPastStage ? '#0b1924' : activeGroup ? '#0e3a4c' : '#0f2336'}
                emissive={activeGroup && !isPastStage ? '#0891b2' : '#000000'}
                emissiveIntensity={activeGroup && !isPastStage ? 0.45 : 0}
                roughness={0.45}
              />
            </RoundedBox>

            {/* Shared Key Pillar (Emerald) + RoPE Ring */}
            <VectorPillar
              values={kv.kSlice}
              position={[-0.36, 0.16, 0]}
              height={1.58}
              width={0.28}
              depth={0.26}
              maxAbs={1.5}
              positiveColor="#34d399"
              negativeColor="#059669"
              isSelected={activeGroup}
              dimFactor={stageDim}
            />
            <RopeRotaryRing position={[-0.36, 1.86, 0]} dimmed={isPastStage} />

            {/* Shared Value Pillar (Amber — Unrotated!) */}
            <VectorPillar
              values={kv.vSlice}
              position={[0.36, 0.16, 0]}
              height={1.58}
              width={0.28}
              depth={0.26}
              maxAbs={1.2}
              positiveColor="#fbbf24"
              negativeColor="#d97706"
              isSelected={activeGroup}
              dimFactor={stageDim}
            />

            {isFocused && (
              <Html position={[0, -0.22, 0.62]} center zIndexRange={[8, 0]}>
                <div className="pointer-events-none rounded-md bg-slate-950/92 border border-cyan-500/45 px-2 py-0.5 font-mono text-[9.5px] text-cyan-200 whitespace-nowrap shadow">
                  Shared KV #{kv.group + 1} (Cached)
                </div>
              </Html>
            )}
          </group>
        );
      })}

      {/* 3D QuadraticBezier Attention Arcs + Flowing Value Orbs (Exact Part I SelfAttentionStage!) */}
      {arcCurves.map((arc, i) => (
        <QuadraticBezierLine
          key={`attn-arc-${i}`}
          start={[arc.srcKvX, 1.82, 0.65]}
          mid={[arc.midX, arc.peakY, 0]}
          end={[getModernTokenX(selectedIdx, seqLen), 1.82, -0.55]}
          color={isPastStage ? '#3b2d66' : arc.weight > 0.22 ? '#c084fc' : '#818cf8'}
          lineWidth={isPastStage ? 1.2 : 1.4 + arc.weight * 5.2}
          transparent
          opacity={isPastStage ? 0.35 : 0.45 + Math.min(0.5, arc.weight * 1.1)}
        />
      ))}

      <group ref={pulseGroupRef} visible={!isPastStage}>
        {arcCurves.map((arc, i) => (
          <mesh key={`attn-orb-${i}`}>
            <sphereGeometry args={[0.08 + arc.weight * 0.08, 12, 12]} />
            <meshBasicMaterial color="#fbbf24" />
          </mesh>
        ))}
      </group>
    </group>
  );
}

/* ============================================================================
 * STAGE 05: SPARSE SWIGLU MIXTURE-OF-EXPERTS (Exact Part I FFNStage Fidelity!)
 * ========================================================================== */
function ModernMoeFfnStage({
  activeStage,
  setActiveStage,
  selectedIdx,
  setSelectedIdx,
}: {
  activeStage: ModernStageId;
  setActiveStage: (s: ModernStageId) => void;
  selectedIdx: number;
  setSelectedIdx: (i: number) => void;
}) {
  const isFocused = activeStage === 'moe-ffn';
  const isOverviewLike = activeStage === 'overview' || activeStage === 'speculative-loop';
  const isPastStage = !isFocused && !isOverviewLike;

  const Z_IN = -1.75;
  const Z_MID = 0.0;
  const Z_OUT = 1.75;
  const H_SHORT = 1.25;
  const H_TALL = 3.65;

  const seqLen = MODERN_TOKENS.length;
  const selectedTok = MODERN_TOKENS[selectedIdx];
  const selectedX = getModernTokenX(selectedIdx, seqLen);
  const activeExpertSet = new Set<number>(selectedTok.topExperts);

  // 8 Expert X positions spanning the exact width of the platform
  const getExpertX = (eIdx: number) => (eIdx - 3.5) * 1.72;

  // Flowing router energy orbs along the Top-2 active expert arcs
  const routeOrbsRef = useRef<THREE.Group>(null);
  const routeCurves = useMemo(() => {
    return selectedTok.topExperts.map((eIdx, rank) => {
      const ex = getExpertX(eIdx);
      const inCurve = new THREE.QuadraticBezierCurve3(
        new THREE.Vector3(selectedX, 1.35, Z_IN),
        new THREE.Vector3((selectedX + ex) * 0.5, 2.65 + rank * 0.35, Z_IN * 0.5),
        new THREE.Vector3(ex, 2.2, Z_MID)
      );
      const outCurve = new THREE.QuadraticBezierCurve3(
        new THREE.Vector3(ex, 2.2, Z_MID),
        new THREE.Vector3((selectedX + ex) * 0.5, 2.65 + rank * 0.35, Z_OUT * 0.5),
        new THREE.Vector3(selectedX, 1.35, Z_OUT)
      );
      return { eIdx, ex, weight: selectedTok.expertWeights[rank], inCurve, outCurve };
    });
  }, [selectedTok, selectedX]);

  useFrame(({ clock }) => {
    const grp = routeOrbsRef.current;
    if (!grp) return;
    const t = (clock.getElapsedTime() * 0.55) % 1;
    routeCurves.forEach((rc, idx) => {
      const orb = grp.children[idx];
      if (!orb) return;
      if (t < 0.5) {
        rc.inCurve.getPoint(t * 2, orb.position);
      } else {
        rc.outCurve.getPoint((t - 0.5) * 2, orb.position);
      }
    });
  });

  return (
    <group position={[0, 0, MODERN_STAGE_Z.moeFfn]}>
      {/* Platform (Exact Part I FFNStage proportions & palette) */}
      <mesh position={[0, -0.08, 0]}>
        <boxGeometry args={[Math.max(15.6, seqLen * 1.65 + 3.0), 0.14, 4.9]} />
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
              ? [Math.min(-6.4, getModernTokenX(0, seqLen) - 1.3), 3.1, 0]
              : [0, 5.85, -0.8]
          }
          center
          zIndexRange={[12, 0]}
        >
          <div
            onClick={() => setActiveStage('moe-ffn')}
            className="cursor-pointer flex flex-col items-center gap-0.5 whitespace-nowrap group"
          >
            <span className="rounded-full bg-slate-950/92 group-hover:bg-pink-950 border border-pink-400/65 px-3 py-1 text-[11px] font-bold tracking-wide text-pink-200 shadow-lg transition-colors">
              {isOverviewLike
                ? '05 · Sparse SwiGLU MoE (Top-2 / 8)'
                : 'STEP 05 · Sparse SwiGLU Mixture-of-Experts (Top-2 Router · 25% Active Compute + Residual)'}
            </span>
          </div>
        </Html>
      )}

      {/* Focused Architecture Callout Strip */}
      {isFocused && (
        <Html position={[0, 4.75, -0.3]} center zIndexRange={[10, 0]}>
          <div className="rounded-xl bg-slate-950/95 border border-pink-500/50 px-3 py-1.5 shadow-2xl backdrop-blur-md">
            <div className="flex items-center justify-center gap-1.5 text-[10px] font-mono whitespace-nowrap">
              <span className="rounded bg-sky-500/20 border border-sky-400/50 px-2 py-0.5 text-sky-200 font-bold">
                &lsquo;{selectedTok.visibleToken}&rsquo;
              </span>
              <span className="text-amber-300 font-bold">→ Top-2 →</span>
              <span className="rounded bg-pink-500/30 border border-pink-400 px-2 py-0.5 text-pink-100 font-bold">
                E{selectedTok.topExperts[0] + 1} ({Math.round(selectedTok.expertWeights[0] * 100)}%) + E{selectedTok.topExperts[1] + 1} ({Math.round(selectedTok.expertWeights[1] * 100)}%)
              </span>
              <span className="text-emerald-300 font-bold">→ 6 Idle</span>
            </div>
          </div>
        </Html>
      )}

      {/* ROW 1 (Z_IN) & ROW 3 (Z_OUT): Per-Token Input/Output VectorPillars + Residual Bypass Arcs */}
      {MODERN_TOKENS.map((tok, idx) => {
        const x = getModernTokenX(idx, seqLen);
        const isSel = idx === selectedIdx;
        const ghostNeighbor = isFocused && !isSel;
        const pillarDim = isPastStage ? 0.44 : ghostNeighbor ? 0.54 : 1.0;

        return (
          <group key={`moe-lane-${idx}`} position={[x, 0, 0]}>
            {/* Token Lane Floor Strip */}
            <mesh position={[0, -0.01, 0]}>
              <boxGeometry args={[1.08, 0.04, 4.1]} />
              <meshStandardMaterial
                color={isPastStage ? '#1b1121' : !isFocused || isSel ? '#3b1736' : '#1e1629'}
                roughness={0.7}
              />
            </mesh>

            {/* Input VectorPillar (Pre-RMSNorm -> Router) */}
            <VectorPillar
              values={tok.ffnInSlice}
              position={[0, 0.16, Z_IN]}
              height={H_SHORT}
              width={0.34}
              depth={0.26}
              positiveColor="#38bdf8"
              negativeColor="#818cf8"
              isSelected={isSel}
              dimFactor={pillarDim}
              onClick={() => setSelectedIdx(idx)}
            />

            {/* Output VectorPillar (Weighted Expert Sum + Residual) */}
            <VectorPillar
              values={tok.ffnOutSlice}
              position={[0, 0.16, Z_OUT]}
              height={H_SHORT}
              width={0.34}
              depth={0.26}
              positiveColor="#34d399"
              negativeColor="#22d3ee"
              isSelected={isSel}
              dimFactor={pillarDim}
              onClick={() => setSelectedIdx(idx)}
            />

            {/* Residual Stream Bypass Arc arching over each token lane (Exact Part I FFNStage!) */}
            <QuadraticBezierLine
              start={[0, H_SHORT + 0.22, Z_IN]}
              mid={[0, H_TALL + 0.55, 0]}
              end={[0, H_SHORT + 0.22, Z_OUT]}
              color={isPastStage ? '#334155' : isSel ? '#34d399' : '#475569'}
              lineWidth={isSel && !isPastStage ? 2.4 : 1.2}
              dashed
              dashSize={0.28}
              gapSize={0.18}
              transparent
              opacity={isPastStage ? 0.3 : isSel ? 0.9 : 0.45}
            />
          </group>
        );
      })}

      {/* ROW 2 (Z_MID = 0): 8 Tall SwiGLU Expert Dual-VectorPillar Towers (Gate ⊙ Up) */}
      {MOE_EXPERT_SLICES.map((exp) => {
        const ex = getExpertX(exp.expertIdx);
        const isActive = activeExpertSet.has(exp.expertIdx);
        // Active Top-2 experts blaze at 100%; idle 6 experts stay solid matte-dimmed (0.34)!
        const expDim = isPastStage ? 0.36 : isActive ? 1.0 : 0.34;
        const towerH = isActive ? H_TALL : H_TALL * 0.78;

        return (
          <group key={`expert-${exp.expertIdx}`} position={[ex, 0, Z_MID]}>
            {/* SwiGLU Gate Pillar (Amber SiLU Gate) */}
            <VectorPillar
              values={exp.gateSlice}
              position={[-0.22, 0.16, 0]}
              height={towerH}
              width={isActive ? 0.32 : 0.24}
              depth={0.28}
              positiveColor="#fbbf24"
              negativeColor="#d97706"
              isSelected={isActive}
              dimFactor={expDim}
            />
            {/* SwiGLU Up Pillar (Pink Linear Up) */}
            <VectorPillar
              values={exp.upSlice}
              position={[0.22, 0.16, 0]}
              height={towerH}
              width={isActive ? 0.32 : 0.24}
              depth={0.28}
              positiveColor="#f472b6"
              negativeColor="#db2777"
              isSelected={isActive}
              dimFactor={expDim}
            />

            {isFocused && (
              <Html position={[0, -0.22, 0.55]} center zIndexRange={[8, 0]}>
                <div
                  className={`pointer-events-none rounded px-1.5 py-0.5 font-mono text-[9px] whitespace-nowrap border ${
                    isActive
                      ? 'bg-pink-950/95 border-pink-400 text-pink-100 font-bold shadow'
                      : 'bg-slate-950/80 border-slate-800 text-slate-500'
                  }`}
                >
                  E{exp.expertIdx + 1} {isActive ? '★' : ''}
                </div>
              </Html>
            )}
          </group>
        );
      })}

      {/* Active Top-2 Routing & Combine QuadraticBezier Arcs + Flowing Orbs */}
      {routeCurves.map((rc, i) => (
        <group key={`route-arc-${i}`}>
          <QuadraticBezierLine
            start={[selectedX, 1.35, Z_IN]}
            mid={[(selectedX + rc.ex) * 0.5, 2.65 + i * 0.35, Z_IN * 0.5]}
            end={[rc.ex, 2.2, Z_MID]}
            color={isPastStage ? '#4a2545' : '#fbbf24'}
            lineWidth={isPastStage ? 1.3 : 2.8}
          />
          <QuadraticBezierLine
            start={[rc.ex, 2.2, Z_MID]}
            mid={[(selectedX + rc.ex) * 0.5, 2.65 + i * 0.35, Z_OUT * 0.5]}
            end={[selectedX, 1.35, Z_OUT]}
            color={isPastStage ? '#4a2545' : '#f472b6'}
            lineWidth={isPastStage ? 1.3 : 2.8}
          />
        </group>
      ))}

      <group ref={routeOrbsRef} visible={!isPastStage}>
        {routeCurves.map((_, i) => (
          <mesh key={`route-orb-${i}`}>
            <sphereGeometry args={[0.13, 14, 14]} />
            <meshBasicMaterial color="#fde047" />
          </mesh>
        ))}
      </group>
    </group>
  );
}

/* ============================================================================
 * STAGE 06 & 07: CIRCULAR AMPHITHEATER LOGITS/SAMPLING + SPECULATIVE SKY-ARC
 * (Exact Part I LogitsSamplingStage + AutoregressiveArc!)
 * ========================================================================== */
function ModernOutputAndSpeculativeStage({
  activeStage,
  setActiveStage,
  specAnimTrigger,
  onTriggerSpecLoop,
}: {
  activeStage: ModernStageId;
  setActiveStage: (s: ModernStageId) => void;
  specAnimTrigger: number;
  onTriggerSpecLoop: () => void;
}) {
  const isLogitsFocused = activeStage === 'logits-sampling';
  const isSpecFocused = activeStage === 'speculative-loop';
  const isOverviewLike = activeStage === 'overview' || isSpecFocused;

  const candidatePositions = useMemo(() => {
    const radius = 4.75;
    const count = MODERN_CANDIDATES.length;
    return Array.from({ length: count }, (_, idx) => {
      const spreadAngle = (idx / (count - 1) - 0.5) * Math.PI * 0.72;
      return {
        bx: Math.sin(spreadAngle) * radius,
        bz: Math.cos(spreadAngle) * radius - 1.75,
      };
    });
  }, []);

  // Speculative 3-Phase Return Loop Choreography (exact Part I AutoregressiveArc + 3 parallel tokens!)
  const specAnimRef = useRef<{ active: boolean; progress: number }>({
    active: false,
    progress: 0,
  });
  const orbsGroupRef = useRef<THREE.Group>(null);
  const waveRef = useRef<THREE.Group>(null);
  const shockRef = useRef<THREE.Mesh>(null);
  const [livePhase, setLivePhase] = useState<'idle' | 'verifying' | 'returning' | 'forwarding'>(
    'idle'
  );
  const lastPhaseRef = useRef<'idle' | 'verifying' | 'returning' | 'forwarding'>('idle');

  const seqLen = MODERN_TOKENS.length;
  const startPos = useMemo(
    () => new THREE.Vector3(0, 2.2, MODERN_STAGE_Z.logitsSampling + 1.8),
    []
  );
  const endX = useMemo(() => getModernTokenX(seqLen - 1, seqLen) + 1.45, [seqLen]);
  const midPos = useMemo(() => new THREE.Vector3(endX * 0.35 + 3.2, 8.4, 0.5), [endX]);
  const endPos = useMemo(
    () => new THREE.Vector3(endX, 1.72, MODERN_STAGE_Z.tokenizer),
    [endX]
  );
  const returnCurve = useMemo(
    () => new THREE.QuadraticBezierCurve3(startPos, midPos, endPos),
    [startPos, midPos, endPos]
  );

  useEffect(() => {
    if (specAnimTrigger > 0) {
      specAnimRef.current = { active: true, progress: 0 };
    }
  }, [specAnimTrigger]);

  useFrame((_, delta) => {
    const dt = Math.min(delta, 0.05);
    const anim = specAnimRef.current;
    const orbs = orbsGroupRef.current;
    const wave = waveRef.current;
    const shock = shockRef.current;

    if (!anim.active) {
      if (lastPhaseRef.current !== 'idle') {
        lastPhaseRef.current = 'idle';
        setLivePhase('idle');
      }
      if (orbs) orbs.visible = false;
      if (wave) wave.visible = false;
      if (shock) shock.visible = false;
      return;
    }

    anim.progress += dt * 0.24;
    if (anim.progress >= 1) {
      anim.active = false;
      return;
    }

    const p = anim.progress;
    const nextPhase =
      p < 0.25 ? 'verifying' : p < 0.7 ? 'returning' : 'forwarding';
    if (nextPhase !== lastPhaseRef.current) {
      lastPhaseRef.current = nextPhase;
      setLivePhase(nextPhase);
    }

    // 3 Speculative Verified Tokens (2 emerald accepted + 1 amber bonus) flying together along Return Arc!
    if (orbs) {
      orbs.visible = p < 0.72;
      orbs.children.forEach((child, k) => {
        if (p < 0.25) {
          const sub = p / 0.25;
          child.position.set(
            startPos.x + (k - 1) * 0.85,
            1.4 + sub * 1.35,
            startPos.z
          );
          child.scale.setScalar(1 + Math.sin(sub * Math.PI * 3) * 0.2);
        } else {
          const rawSub = (p - 0.25 - k * 0.035) / (0.68 - 0.25);
          const cl = Math.max(0, Math.min(1, rawSub));
          const ease = cl < 0.5 ? 4 * cl * cl * cl : 1 - Math.pow(-2 * cl + 2, 3) / 2;
          returnCurve.getPoint(ease, child.position);
          child.scale.setScalar(1.18);
        }
      });
    }

    if (shock) {
      if (p >= 0.66 && p <= 0.86) {
        shock.visible = true;
        const sProg = (p - 0.66) / 0.2;
        shock.scale.setScalar(0.6 + sProg * 3.4);
        (shock.material as THREE.MeshBasicMaterial).opacity = (1 - sProg) * 0.9;
      } else {
        shock.visible = false;
      }
    }

    // Phase 3: Parallel 1-Pass Target Verification Wavefront sweeping Z = -14.5 -> +16.2!
    if (wave) {
      if (p >= 0.68) {
        wave.visible = true;
        const fSub = (p - 0.68) / 0.32;
        const easeF = 1 - Math.pow(1 - fSub, 2);
        wave.position.z = THREE.MathUtils.lerp(
          MODERN_STAGE_Z.tokenizer,
          MODERN_STAGE_Z.logitsSampling,
          easeF
        );
      } else {
        wave.visible = false;
      }
    }
  });

  return (
    <>
      {/* STEP 06: CIRCULAR AMPHITHEATER LOGITS & SOFTMAX */}
      <group position={[0, 0, MODERN_STAGE_Z.logitsSampling]}>
        <mesh position={[0, -0.08, 0.5]}>
          <cylinderGeometry args={[6.1, 6.4, 0.16, 48]} />
          <meshStandardMaterial color="#0b192c" roughness={0.55} metalness={0.35} />
        </mesh>

        {(isLogitsFocused || activeStage === 'overview') && (
          <Html
            position={activeStage === 'overview' ? [6.0, 2.35, 0] : [0, 5.4, -2.0]}
            center
            zIndexRange={[12, 0]}
          >
            <div
              onClick={() => setActiveStage('logits-sampling')}
              className="cursor-pointer flex flex-col items-center gap-1 whitespace-nowrap group"
            >
              <span className="rounded-full bg-slate-950/92 group-hover:bg-cyan-950 border border-cyan-400/65 px-3 py-1 text-[11px] font-bold tracking-wide text-cyan-200 shadow-lg transition-colors">
                {isOverviewLike
                  ? '06 · RMSNorm_f, Logits & Softmax'
                  : 'STEP 06 · Final RMSNorm → 151K+ Vocabulary Logits & Softmax'}
              </span>
            </div>
          </Html>
        )}

        {/* Final RMSNorm Hidden Vector at Center-Back */}
        <group position={[0, 0, -1.9]}>
          <VectorPillar
            values={FINAL_RMS_SLICE}
            position={[0, 0.15, 0]}
            height={2.2}
            width={0.44}
            depth={0.44}
            maxAbs={2.2}
            positiveColor="#22d3ee"
            negativeColor="#f472b6"
            isSelected
          />
          {isLogitsFocused && (
            <Html position={[0, 2.65, 0]} center zIndexRange={[8, 0]}>
              <div className="pointer-events-none whitespace-nowrap rounded bg-cyan-950/90 border border-cyan-500/40 px-2 py-0.5 font-mono text-[9.5px] text-cyan-200">
                rms_f(h_last) [d_model]
              </div>
            </Html>
          )}
        </group>

        {/* Semicircle of 14 Candidate Towers (Exact Part I Amphitheater!) */}
        {MODERN_CANDIDATES.map((cand, idx) => {
          const { bx, bz } = candidatePositions[idx];
          const isWinner = idx === 0;
          const h = Math.max(0.18, cand.prob * 7.8);

          return (
            <group key={cand.tokenId} position={[bx, 0, bz]}>
              <mesh position={[0, h * 0.5 + 0.1, 0]}>
                <boxGeometry args={[0.56, h, 0.56]} />
                <meshStandardMaterial
                  color={isWinner ? '#fb923c' : '#22d3ee'}
                  emissive={isWinner ? '#ea580c' : '#000000'}
                  emissiveIntensity={isWinner ? 0.68 : 0}
                  roughness={0.25}
                  metalness={0.3}
                />
              </mesh>

              {/* Projection ray from rms_f(h_last) to candidate tower */}
              <Line
                points={[
                  [-bx, 1.1, -1.9 - bz],
                  [0, 0.15, 0],
                ]}
                color={isWinner ? '#fb923c' : '#164e63'}
                lineWidth={isWinner ? 2.2 : 0.9}
                transparent
                opacity={0.58}
              />

              {isLogitsFocused && (
                <Html
                  position={[0, idx % 2 === 0 ? -0.22 : -0.62, 0.55]}
                  center
                  zIndexRange={[8, 0]}
                >
                  <div
                    className={`pointer-events-none rounded px-1.5 py-0.5 text-center whitespace-nowrap ${
                      isWinner
                        ? 'bg-orange-500/30 border border-orange-400 text-orange-100 font-bold shadow'
                        : 'bg-slate-900/90 text-slate-200 border border-slate-700/60'
                    }`}
                  >
                    <div className="font-mono text-[9.5px] leading-tight">{cand.visibleToken}</div>
                    <div className="font-mono text-[8.5px] text-cyan-300 leading-tight">
                      {(cand.prob * 100).toFixed(1)}%
                    </div>
                  </div>
                </Html>
              )}

              {activeStage === 'overview' && isWinner && (
                <Html position={[0, -0.55, 0.9]} center zIndexRange={[12, 0]}>
                  <div
                    onClick={() => setActiveStage('speculative-loop')}
                    className="cursor-pointer rounded-full bg-orange-950/95 hover:bg-orange-900 border border-orange-400/80 px-2.5 py-1 font-mono text-[11px] font-bold text-orange-100 whitespace-nowrap shadow-lg"
                  >
                    ★ Verified Burst: &lsquo;␣with ␣sparse ␣MoE&rsquo; (+3 Tokens / 1 Pass)
                  </div>
                </Html>
              )}
            </group>
          );
        })}
      </group>

      {/* STEP 07: SWEEPING OVERHEAD SPECULATIVE / AUTOREGRESSIVE RETURN SKY-ARC */}
      <QuadraticBezierLine
        start={[startPos.x, startPos.y, startPos.z]}
        mid={[midPos.x, midPos.y, midPos.z]}
        end={[endPos.x, endPos.y, endPos.z]}
        color={livePhase === 'returning' ? '#34d399' : isSpecFocused ? '#4ade80' : '#334155'}
        lineWidth={livePhase === 'returning' ? 4.5 : isSpecFocused ? 3.0 : 1.6}
        dashed
        dashSize={0.7}
        gapSize={0.35}
        transparent
        opacity={livePhase !== 'idle' || isSpecFocused ? 0.92 : 0.45}
      />

      {isSpecFocused && livePhase === 'idle' && (
        <Html position={[3.2, 6.2, 4.5]} center zIndexRange={[13, 0]}>
          <button
            type="button"
            onClick={onTriggerSpecLoop}
            className="cursor-pointer whitespace-nowrap rounded-full bg-emerald-950/95 hover:bg-emerald-900 border-2 border-emerald-400 px-4 py-1.5 text-xs font-bold text-emerald-100 shadow-xl"
          >
            🚀 Click to Launch Speculative Parallel Burst (+3 Verified Tokens ▶)
          </button>
        </Html>
      )}

      {livePhase !== 'idle' && (
        <Html position={[3.2, 6.4, 4.5]} center zIndexRange={[16, 0]}>
          <div className="pointer-events-none rounded-2xl bg-slate-950/95 border-2 border-emerald-400 px-4 py-2 text-center shadow-2xl whitespace-nowrap">
            <div className="flex items-center justify-center gap-1.5 text-[11px] font-bold">
              <span
                className={`rounded-full px-2 py-0.5 ${
                  livePhase === 'verifying' ? 'bg-amber-500 text-slate-950' : 'bg-slate-800 text-slate-400'
                }`}
              >
                ① Parallel Verify (+3 Tokens)
              </span>
              <span className="text-slate-500">→</span>
              <span
                className={`rounded-full px-2 py-0.5 ${
                  livePhase === 'returning' ? 'bg-emerald-400 text-slate-950' : 'bg-slate-800 text-slate-400'
                }`}
              >
                ② Append Burst to KV Cache
              </span>
              <span className="text-slate-500">→</span>
              <span
                className={`rounded-full px-2 py-0.5 ${
                  livePhase === 'forwarding' ? 'bg-cyan-400 text-slate-950' : 'bg-slate-800 text-slate-400'
                }`}
              >
                ③ 1-Pass Target Sweep!
              </span>
            </div>
          </div>
        </Html>
      )}

      {/* 3 Speculative Token Orbs (2 Emerald Accepted Drafts + 1 Amber Bonus Token) */}
      <group ref={orbsGroupRef} visible={false}>
        <mesh>
          <sphereGeometry args={[0.42, 20, 20]} />
          <meshBasicMaterial color="#34d399" />
        </mesh>
        <mesh>
          <sphereGeometry args={[0.42, 20, 20]} />
          <meshBasicMaterial color="#34d399" />
        </mesh>
        <mesh>
          <sphereGeometry args={[0.46, 20, 20]} />
          <meshBasicMaterial color="#fbbf24" />
        </mesh>
      </group>

      {/* Landing Shockwave Ring at Step 01 */}
      <mesh
        ref={shockRef}
        position={[endPos.x, 0.2, MODERN_STAGE_Z.tokenizer]}
        rotation={[-Math.PI / 2, 0, 0]}
        visible={false}
      >
        <ringGeometry args={[0.5, 0.95, 32]} />
        <meshBasicMaterial color="#4ade80" transparent opacity={0.85} side={THREE.DoubleSide} />
      </mesh>

      {/* Phase 3 Sweeping Cyan Forward Wavefront Bar (Exact Part I AutoregressiveArc!) */}
      <group ref={waveRef} position={[0, 0.35, MODERN_STAGE_Z.tokenizer]} visible={false}>
        <mesh>
          <boxGeometry args={[20, 0.45, 0.85]} />
          <meshBasicMaterial color="#22d3ee" transparent opacity={0.55} />
        </mesh>
        <pointLight intensity={3.5} distance={14} color="#22d3ee" />
      </group>
    </>
  );
}

const MODERN_STAGE_NOTES: Record<ModernStageId, { gpt2: string; modern: string }> = {
  overview: {
    gpt2: 'Abs PE + LayerNorm + MHA + Dense GELU + 1-token loop',
    modern: 'RoPE + RMSNorm + GQA + Sparse SwiGLU MoE + KV Cache & Speculative Decoding',
  },
  tokenizer: {
    gpt2: '50,257-token BPE vocabulary',
    modern: '151K–256K vocabulary packs code, math, and multilingual text into fewer tokens',
  },
  'word-embedding': {
    gpt2: 'Adds fixed 1,024-slot W_pos directly onto E_word at Layer 0',
    modern: 'Pure word embeddings only — position is injected later via RoPE inside Attention',
  },
  'rms-norm': {
    gpt2: '2-pass LayerNorm (mean centering μ + variance σ + learned bias β)',
    modern: '1-pass Pre-RMSNorm rescales by vector magnitude only — same stability, less memory work',
  },
  'self-attention': {
    gpt2: '1:1 MHA with full causal mask & separate K/V per Query head',
    modern: 'RoPE rotates Q/K for relative distance; GQA shares fewer K/V heads to slash KV cache',
  },
  'moe-ffn': {
    gpt2: 'Single dense 2-matrix GELU FFN — 100% of weights run on every token',
    modern: 'Router dispatches each token to Top-2 of 8 SwiGLU experts (high capacity, low active FLOPs)',
  },
  'logits-sampling': {
    gpt2: 'Final LayerNorm → unembedding matrix → 1 next token sampled',
    modern: 'Final RMSNorm → large-vocab logits, ready for parallel speculative verification',
  },
  'speculative-loop': {
    gpt2: 'Recomputes full prefix one token at a time',
    modern: 'Frozen KV Cache + Draft model proposes γ tokens verified in 1 parallel Target pass (+3 tokens)',
  },
};

/* ============================================================================
 * ROOT PART-I-STYLE MODERN LLM 3D CANVAS
 * ========================================================================== */
export function ModernLlm3DCanvas({ spec: _spec }: ModernLlm3DCanvasProps) {
  const [activeStage, setActiveStage] = useState<ModernStageId>('overview');
  const [selectedTokenIdx, setSelectedTokenIdx] = useState<number>(6);
  const [selectedLayer, setSelectedLayer] = useState<number>(11);
  const [specAnimTrigger, setSpecAnimTrigger] = useState<number>(0);

  const isOverviewLike = activeStage === 'overview' || activeStage === 'speculative-loop';
  const maxVisibleZ = isOverviewLike ? Infinity : MODERN_STAGE_MAP[activeStage].zPos;

  const triggerSpeculativeBurst = () => {
    setActiveStage('speculative-loop');
    setSpecAnimTrigger((n) => n + 1);
  };

  const stageMeta = MODERN_STAGE_MAP[activeStage];
  const stageNote = MODERN_STAGE_NOTES[activeStage];

  return (
    <div className="w-full overflow-hidden rounded-2xl border border-slate-800 bg-[#060913]">
      <div className="relative h-[460px] sm:h-[640px] w-full overflow-hidden">
        {/* Exact Part I VisualizerCanvas Camera, Fog, Lighting, Stars, and 130x130 Grid */}
        <Canvas
        camera={{
          position: MODERN_STAGE_MAP.overview.cameraPos,
          fov: 44,
          near: 0.1,
          far: 320,
        }}
        dpr={[1, 2]}
      >
        <color attach="background" args={['#060913']} />
        <fog attach="fog" args={['#060913', 115, 255]} />

        <ambientLight intensity={0.75} />
        <directionalLight position={[14, 24, 16]} intensity={1.25} color="#f8fafc" />
        <pointLight position={[-12, 10, -18]} intensity={0.9} color="#38bdf8" />
        <pointLight position={[12, 10, 18]} intensity={0.9} color="#c084fc" />

        <Stars radius={120} depth={45} count={1400} factor={2.6} saturation={0.2} fade speed={0.4} />
        <Grid
          position={[0, -0.16, 0]}
          args={[130, 130]}
          cellSize={1.5}
          cellThickness={0.5}
          cellColor="#0f172a"
          sectionSize={7.5}
          sectionThickness={1}
          sectionColor="#1e293b"
          fadeDistance={115}
          fadeStrength={1.2}
        />

        <group>
          <ModernTokenizerStage
            activeStage={activeStage}
            setActiveStage={setActiveStage}
            selectedIdx={selectedTokenIdx}
            setSelectedIdx={setSelectedTokenIdx}
          />

          <StageRevealGroup visible={MODERN_STAGE_Z.wordEmbedding <= maxVisibleZ}>
            <ModernEmbeddingAndNormStage
              activeStage={activeStage}
              setActiveStage={setActiveStage}
              selectedIdx={selectedTokenIdx}
              setSelectedIdx={setSelectedTokenIdx}
            />
          </StageRevealGroup>

          <StageRevealGroup visible={MODERN_STAGE_Z.selfAttention <= maxVisibleZ}>
            <ModernAttentionStage
              activeStage={activeStage}
              setActiveStage={setActiveStage}
              selectedIdx={selectedTokenIdx}
              setSelectedIdx={setSelectedTokenIdx}
              selectedLayer={selectedLayer}
              setSelectedLayer={setSelectedLayer}
            />
          </StageRevealGroup>

          <StageRevealGroup visible={MODERN_STAGE_Z.moeFfn <= maxVisibleZ}>
            <ModernMoeFfnStage
              activeStage={activeStage}
              setActiveStage={setActiveStage}
              selectedIdx={selectedTokenIdx}
              setSelectedIdx={setSelectedTokenIdx}
            />
          </StageRevealGroup>

          <StageRevealGroup visible={MODERN_STAGE_Z.logitsSampling <= maxVisibleZ}>
            <ModernOutputAndSpeculativeStage
              activeStage={activeStage}
              setActiveStage={setActiveStage}
              specAnimTrigger={specAnimTrigger}
              onTriggerSpecLoop={triggerSpeculativeBurst}
            />
          </StageRevealGroup>
        </group>

        <ModernCameraRig activeStage={activeStage} />
      </Canvas>

      {/* Top Interactive Token Bar (Matching Part I TopPromptBar feel) */}
      <div className="absolute top-3 left-3 right-3 z-20 flex flex-wrap items-center justify-between gap-2 pointer-events-none">
        <div className="pointer-events-auto flex flex-wrap items-center gap-1 rounded-xl border border-slate-800/90 bg-slate-950/90 px-2.5 py-1.5 backdrop-blur-md">
          <span className="text-[10px] font-mono text-slate-400 mr-1">Active Token:</span>
          {MODERN_TOKENS.map((tok, i) => {
            const active = i === selectedTokenIdx;
            return (
              <button
                key={`top-tok-${i}`}
                type="button"
                onClick={() => setSelectedTokenIdx(i)}
                className={`rounded-md border px-2 py-0.5 font-mono text-[11px] transition-colors ${
                  active
                    ? 'border-sky-400 bg-sky-500/25 text-white font-bold shadow'
                    : 'border-slate-800 bg-slate-900/80 text-slate-300 hover:border-slate-700'
                }`}
              >
                {tok.visibleToken}
              </button>
            );
          })}
        </div>

        <button
          type="button"
          onClick={triggerSpeculativeBurst}
          className="pointer-events-auto rounded-xl border border-emerald-400/65 bg-emerald-950/90 hover:bg-emerald-900 px-3 py-1.5 font-mono text-[11px] font-bold text-emerald-200 shadow-lg transition-colors"
        >
          🚀 Run Speculative Burst (+3 Tokens)
        </button>
      </div>

      {/* Desktop / Tablet (sm+) Floating Bottom Stack inside 3D Viewport */}
      <div className="pointer-events-none absolute inset-x-3 bottom-3 z-20 hidden sm:flex flex-col gap-2">
        <div className="flex items-end justify-between gap-2">
          {/* Stage Diff Explanation Pill */}
          <div className="max-w-md rounded-xl border border-slate-800/90 bg-slate-950/90 px-3 py-2 backdrop-blur-md shadow-xl">
            <div className="flex items-center gap-1.5 font-mono text-[10.5px] font-bold text-white">
              <span
                className="rounded px-1.5 py-0.2 text-[9.5px] text-slate-950 font-extrabold"
                style={{ backgroundColor: stageMeta.accentHex }}
              >
                {stageMeta.stepNum}
              </span>
              <span className="truncate">{stageMeta.shortLabel} · What Changed</span>
            </div>
            <div className="mt-1 space-y-0.5 text-[11px] leading-snug">
              <div className="text-slate-400">
                <span className="font-mono text-rose-300/90">GPT-2:</span> {stageNote.gpt2}
              </div>
              <div className="text-slate-100">
                <span className="font-mono text-emerald-300">Modern:</span> {stageNote.modern}
              </div>
            </div>
          </div>

          {/* Subtle 3D Camera Control Hint (Desktop) */}
          <div className="select-none hidden lg:block shrink-0 rounded-md border border-slate-800/80 bg-slate-950/75 px-2 py-0.5 font-mono text-[10px] text-slate-400 backdrop-blur-sm">
            Left-Drag: Pan · Right-Drag: Orbit · Scroll: Zoom
          </div>
        </div>

        {/* Bottom Stage Navigation Dock */}
        <div className="flex justify-center">
          <div className="pointer-events-auto flex flex-wrap items-center justify-center gap-1 rounded-2xl border border-slate-800/90 bg-slate-950/92 p-1.5 backdrop-blur-md shadow-2xl">
            {MODERN_STAGE_LIST.map((st) => {
              const active = activeStage === st.id;
              return (
                <button
                  key={st.id}
                  type="button"
                  onClick={() => setActiveStage(st.id)}
                  className={`shrink-0 flex items-center gap-1.5 rounded-xl px-2.5 py-1 font-mono text-[11px] transition-all whitespace-nowrap ${
                    active
                      ? 'bg-indigo-600 text-white font-bold shadow-md'
                      : 'text-slate-300 hover:bg-slate-800/90 hover:text-white'
                  }`}
                >
                  <span
                    className="text-[9.5px] font-extrabold"
                    style={{ color: active ? '#e0e7ff' : st.accentHex }}
                  >
                    {st.stepNum}
                  </span>
                  <span>{st.shortLabel}</span>
                </button>
              );
            })}
          </div>
        </div>
      </div>
      </div>

      {/* Mobile (< sm) Dedicated Bottom Panel below 3D Canvas — guarantees zero overlap */}
      <div className="sm:hidden border-t border-slate-800/90 bg-slate-950/95 p-3 space-y-2.5">
        {/* Stage Diff Explanation Box */}
        <div className="rounded-xl border border-slate-800/90 bg-slate-900/70 px-3 py-2.5">
          <div className="flex items-center gap-1.5 font-mono text-[11px] font-bold text-white">
            <span
              className="rounded px-1.5 py-0.5 text-[10px] text-slate-950 font-extrabold"
              style={{ backgroundColor: stageMeta.accentHex }}
            >
              {stageMeta.stepNum}
            </span>
            <span className="truncate">{stageMeta.shortLabel} · What Changed</span>
          </div>
          <div className="mt-1.5 space-y-1 text-xs leading-snug">
            <div className="text-slate-400">
              <span className="font-mono text-rose-300/90">GPT-2:</span> {stageNote.gpt2}
            </div>
            <div className="text-slate-100">
              <span className="font-mono text-emerald-300">Modern:</span> {stageNote.modern}
            </div>
          </div>
        </div>

        {/* Stage Navigation Buttons */}
        <div className="flex flex-wrap items-center gap-1.5">
          {MODERN_STAGE_LIST.map((st) => {
            const active = activeStage === st.id;
            return (
              <button
                key={`mob-${st.id}`}
                type="button"
                onClick={() => setActiveStage(st.id)}
                className={`flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 font-mono text-[11px] transition-all whitespace-nowrap ${
                  active
                    ? 'border-indigo-400/70 bg-indigo-600 text-white font-bold shadow'
                    : 'border-slate-800 bg-slate-900/90 text-slate-300 active:bg-slate-800'
                }`}
              >
                <span
                  className="text-[10px] font-extrabold"
                  style={{ color: active ? '#e0e7ff' : st.accentHex }}
                >
                  {st.stepNum}
                </span>
                <span>{st.shortLabel}</span>
              </button>
            );
          })}
        </div>
      </div>
    </div>
  );
}
