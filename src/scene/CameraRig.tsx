import { useEffect, useRef } from 'react';
import { useFrame, useThree } from '@react-three/fiber';
import { OrbitControls } from '@react-three/drei';
import * as THREE from 'three';
import type { OrbitControls as OrbitControlsImpl } from 'three-stdlib';
import { StageId } from '../types/transformer';
import { getTokenX, STAGE_META_MAP, STAGE_Z } from './layout';
import { MobileSheetSnap, useVisualizerStore } from '../store/useVisualizerStore';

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

function getStageBoundsSpec(
  stage: StageId,
  seqLen: number,
  selectedTokenX: number,
  useMobileTokenZoom: boolean,
  isPortraitMobile: boolean
): StageBoundsSpec {
  const tokLeft = getTokenX(0, seqLen);
  const tokRight = getTokenX(Math.max(0, seqLen - 1), seqLen);
  const nextLandingRight = getTokenX(seqLen, seqLen + 1);

  switch (stage) {
    case 'overview':
      return {
        // On portrait mobile (W < H), align the long Z pipeline along the tall vertical screen axis so it renders ~2x larger!
        dir: isPortraitMobile ? [16.0, 33.0, 34.0] : [39.5, 26.5, 34.5],
        xMin: Math.min(-8.2, tokLeft - (isPortraitMobile ? 2.6 : 4.2)),
        xMax: Math.max(8.2, nextLandingRight + (isPortraitMobile ? 2.2 : 3.2)),
        yMin: -0.6,
        yMax: 5.8,
        zMin: STAGE_Z.tokenizer - 1.8,
        zMax: STAGE_Z.logitsSampling + 7.0,
      };

    case 'tokenizer': {
      const z = STAGE_Z.tokenizer;
      if (useMobileTokenZoom) {
        return {
          dir: [0, 3.1, 11.5],
          xMin: selectedTokenX - 3.6,
          xMax: selectedTokenX + 3.6,
          yMin: -0.35,
          yMax: 5.05,
          zMin: z - 1.5,
          zMax: z + 1.5,
        };
      }
      return {
        dir: [0, 3.1, 11.5],
        xMin: Math.min(-7.2, tokLeft - 1.25),
        xMax: Math.max(7.2, tokRight + 1.25),
        yMin: -0.35,
        yMax: 5.15,
        zMin: z - 1.5,
        zMax: z + 1.5,
      };
    }

    case 'word-embedding': {
      const z = STAGE_Z.wordEmbedding;
      if (useMobileTokenZoom) {
        return {
          dir: [0, 2.9, 11.6],
          xMin: Math.min(-4.6, selectedTokenX - 3.4),
          xMax: Math.max(4.6, selectedTokenX + 3.4),
          yMin: -0.65,
          yMax: 6.45,
          zMin: z - 1.6,
          zMax: z + 1.2,
        };
      }
      return {
        dir: [0, 2.9, 11.6],
        xMin: Math.min(-7.6, tokLeft - 1.15),
        xMax: Math.max(8.2, tokRight + 1.15),
        yMin: -0.65,
        yMax: 6.5,
        zMin: z - 1.6,
        zMax: z + 1.2,
      };
    }

    case 'pos-embedding': {
      const z = STAGE_Z.posEmbedding;
      if (useMobileTokenZoom) {
        return {
          dir: [3.2, 4.6, 11.6],
          xMin: selectedTokenX - 3.8,
          xMax: selectedTokenX + 3.8,
          yMin: -1.0,
          yMax: 6.5,
          zMin: z - 2.2,
          zMax: z + 1.85,
        };
      }
      return {
        dir: [3.6, 4.7, 11.6],
        xMin: Math.min(-7.8, tokLeft - 2.2),
        xMax: Math.max(7.8, tokRight + 2.2),
        yMin: -1.05,
        yMax: 6.7,
        zMin: z - 2.2,
        zMax: z + 1.85,
      };
    }

    case 'self-attention': {
      const z = STAGE_Z.selfAttention;
      if (useMobileTokenZoom) {
        return {
          dir: [0, 4.1, 12.0],
          xMin: selectedTokenX - 4.2,
          xMax: selectedTokenX + 4.2,
          yMin: -0.65,
          yMax: 5.95,
          zMin: z - 1.8,
          zMax: z + 1.5,
        };
      }
      return {
        dir: [0, 4.2, 12.0],
        xMin: Math.min(-7.6, tokLeft - 3.85),
        xMax: Math.max(7.6, tokRight + 1.15),
        yMin: -0.65,
        yMax: 6.1,
        zMin: z - 1.8,
        zMax: z + 1.5,
      };
    }

    case 'ffn': {
      const z = STAGE_Z.ffn;
      return {
        dir: [9.2, 5.0, 10.8],
        xMin: selectedTokenX - (useMobileTokenZoom ? 4.8 : 6.8),
        xMax: selectedTokenX + (useMobileTokenZoom ? 4.8 : 6.8),
        yMin: -0.65,
        yMax: 6.35,
        zMin: z - 2.3,
        zMax: z + 2.4,
      };
    }

    case 'logits-softmax':
    case 'sampling': {
      const z = STAGE_Z.logitsSampling;
      return {
        dir: stage === 'sampling' ? [0, 3.7, 11.0] : [0, 3.9, 11.5],
        xMin: -7.2,
        xMax: 7.2,
        yMin: -0.7,
        yMax: 6.1,
        zMin: z - 2.6,
        zMax: z + 6.9,
      };
    }

    case 'autoregressive':
      return {
        dir: isPortraitMobile ? [18.5, 33.0, 31.0] : [42.5, 25.5, 29.5],
        xMin: Math.min(-8.2, tokLeft - (isPortraitMobile ? 2.6 : 4.2)),
        xMax: Math.max(8.2, nextLandingRight + (isPortraitMobile ? 2.8 : 4.4)),
        yMin: -0.8,
        yMax: 8.2,
        zMin: STAGE_Z.tokenizer - 1.8,
        zMax: STAGE_Z.logitsSampling + 7.0,
      };
  }
}

interface ChromeConfig {
  panelCollapsed: boolean;
  mobileSheetSnap: MobileSheetSnap;
  mobileHudHidden: boolean;
  mobileTokensExpanded: boolean;
}

/**
 * Exact perspective sub-frustum solver:
 * - Desktop (>= 1024px): Frames stage cleanly to the right of the 372px left side dock (100% unchanged!).
 * - Mobile (< 1024px): Frees full horizontal width and frames cleanly between the compact mobile top bar
 *   and the 3-snap bottom sheet!
 */
function solveViewportFraming(
  spec: StageBoundsSpec,
  viewportW: number,
  viewportH: number,
  fovDeg: number,
  chrome: ChromeConfig,
  outPos: THREE.Vector3,
  outTarget: THREE.Vector3
) {
  const isMobile = viewportW < 1024;
  const W = Math.max(320, viewportW);
  const H = Math.max(460, viewportH);

  let leftChromePx: number;
  let rightChromePx: number;
  let topChromePx: number;
  let bottomChromePx: number;

  if (!isMobile) {
    // Desktop (>= 1024px): Left side panel + top header bar
    leftChromePx = chrome.panelCollapsed ? 28 : Math.min(W * 0.44, 404);
    rightChromePx = 28;
    topChromePx = W < 1220 ? 188 : 158;
    bottomChromePx = 30;
  } else {
    // Mobile (< 1024px): Full horizontal width + compact top bar + bottom sheet!
    leftChromePx = 14;
    rightChromePx = 14;
    topChromePx = chrome.mobileHudHidden ? 52 : chrome.mobileTokensExpanded ? 138 : 98;
    bottomChromePx = chrome.mobileHudHidden
      ? 18
      : chrome.mobileSheetSnap === 'minimized'
        ? 62
        : chrome.mobileSheetSnap === 'controls'
          ? Math.round(H * 0.39)
          : Math.round(H * 0.5);
  }

  const ndcLeft = -1 + (2 * leftChromePx) / W;
  const ndcRight = 1 - (2 * rightChromePx) / W;
  const ndcBottom = -1 + (2 * bottomChromePx) / H;
  const ndcTop = 1 - (2 * topChromePx) / H;

  const cx = (ndcLeft + ndcRight) * 0.5;
  const cy = (ndcBottom + ndcTop) * 0.5;
  const hx = Math.max(0.18, (ndcRight - ndcLeft) * 0.5 * 0.9);
  const hy = Math.max(0.18, (ndcTop - ndcBottom) * 0.5 * 0.9);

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

  outTarget
    .copy(center)
    .addScaledVector(right, ux)
    .addScaledVector(camUp, uy);

  outPos.copy(outTarget).addScaledVector(unitDir, D);
}

export function CameraRig() {
  const controlsRef = useRef<OrbitControlsImpl>(null);
  const activeStage = useVisualizerStore((s) => s.activeStage);
  const promptBundle = useVisualizerStore((s) => s.promptBundle);
  const stepIndex = useVisualizerStore((s) => s.stepIndex);
  const selectedTokenIndex = useVisualizerStore((s) => s.selectedTokenIndex);
  const panelCollapsed = useVisualizerStore((s) => s.panelCollapsed);

  const mobileSheetSnap = useVisualizerStore((s) => s.mobileSheetSnap);
  const mobileFocusSelectedToken = useVisualizerStore((s) => s.mobileFocusSelectedToken);
  const mobileOneFingerMode = useVisualizerStore((s) => s.mobileOneFingerMode);
  const mobileHudHidden = useVisualizerStore((s) => s.mobileHudHidden);
  const mobileTokensExpanded = useVisualizerStore((s) => s.mobileTokensExpanded);

  const { camera, size } = useThree();

  const seqLen = promptBundle?.steps[stepIndex]?.seqLen ?? 13;
  const isMobile = size.width < 1024;
  const isPortraitMobile = isMobile && size.width < size.height;
  const useMobileTokenZoom = isMobile && mobileFocusSelectedToken;
  const needsTokenTracking = activeStage === 'ffn' || useMobileTokenZoom;

  const trackedTokenX = needsTokenTracking
    ? getTokenX(Math.min(selectedTokenIndex, Math.max(0, seqLen - 1)), seqLen)
    : 0;

  const startPos = useRef(new THREE.Vector3(...STAGE_META_MAP.overview.cameraPos));
  const startTarget = useRef(new THREE.Vector3(...STAGE_META_MAP.overview.cameraTarget));
  const desiredPos = useRef(new THREE.Vector3(...STAGE_META_MAP.overview.cameraPos));
  const desiredTarget = useRef(new THREE.Vector3(...STAGE_META_MAP.overview.cameraTarget));
  const transitionElapsed = useRef(0);
  const transitionDuration = useRef(0.95);
  const isTransitioning = useRef(true);

  useEffect(() => {
    const fov = camera instanceof THREE.PerspectiveCamera ? camera.fov : 44;
    const spec = getStageBoundsSpec(
      activeStage,
      seqLen,
      trackedTokenX,
      useMobileTokenZoom,
      isPortraitMobile
    );

    startPos.current.copy(camera.position);
    if (controlsRef.current) {
      startTarget.current.copy(controlsRef.current.target);
    }

    solveViewportFraming(
      spec,
      size.width,
      size.height,
      fov,
      {
        panelCollapsed,
        mobileSheetSnap,
        mobileHudHidden,
        mobileTokensExpanded,
      },
      desiredPos.current,
      desiredTarget.current
    );

    const travelDist = startPos.current.distanceTo(desiredPos.current);
    transitionDuration.current = THREE.MathUtils.clamp(0.72 + travelDist * 0.011, 0.75, 1.22);
    transitionElapsed.current = 0;
    isTransitioning.current = true;
  }, [
    activeStage,
    seqLen,
    trackedTokenX,
    useMobileTokenZoom,
    isPortraitMobile,
    panelCollapsed,
    mobileSheetSnap,
    mobileHudHidden,
    mobileTokensExpanded,
    size.width,
    size.height,
    camera,
  ]);

  useFrame((_, delta) => {
    const controls = controlsRef.current;
    if (!controls) return;

    if (isTransitioning.current) {
      transitionElapsed.current += Math.min(delta, 0.05);
      const rawT = Math.min(1, transitionElapsed.current / transitionDuration.current);
      // Smooth cubic ease-in-out S-curve: gentle acceleration from rest + cushioned stop!
      const ease =
        rawT < 0.5 ? 4 * rawT * rawT * rawT : 1 - Math.pow(-2 * rawT + 2, 3) / 2;

      camera.position.lerpVectors(startPos.current, desiredPos.current, ease);
      controls.target.lerpVectors(startTarget.current, desiredTarget.current, ease);
      controls.update();

      if (rawT >= 1) {
        isTransitioning.current = false;
      }
    } else {
      controls.update();
    }
  });

  return (
    <OrbitControls
      ref={controlsRef}
      makeDefault
      enableDamping
      dampingFactor={0.08}
      screenSpacePanning={true}
      mouseButtons={{
        LEFT: THREE.MOUSE.PAN,
        MIDDLE: THREE.MOUSE.DOLLY,
        RIGHT: THREE.MOUSE.ROTATE,
      }}
      touches={{
        ONE: mobileOneFingerMode === 'pan' ? THREE.TOUCH.PAN : THREE.TOUCH.ROTATE,
        TWO: THREE.TOUCH.DOLLY_PAN,
      }}
      minDistance={5}
      maxDistance={200}
      maxPolarAngle={Math.PI * 0.48}
      onStart={() => {
        isTransitioning.current = false;
      }}
    />
  );
}
