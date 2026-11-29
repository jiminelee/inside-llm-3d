import { useEffect, useRef } from 'react';
import { useThree } from '@react-three/fiber';
import { OrbitControls } from '@react-three/drei';
import * as THREE from 'three';
import type { OrbitControls as OrbitControlsImpl } from 'three-stdlib';

interface FitBounds {
  width: number;
  height: number;
  /** Vertical elevation factor (e.g., 0.22 places camera slightly above center looking down) */
  elevation?: number;
  /** Horizontal azimuth angle in radians (0 = straight front, ~0.5 = 3/4 isometric view) */
  azimuth?: number;
  /** Margin multiplier (1.08 = fills ~92% of viewport) */
  padding?: number;
}

interface ChapterOrbitControlsProps {
  target?: [number, number, number];
  fitBounds?: FitBounds;
  minDistance?: number;
  maxDistance?: number;
  autoRotate?: boolean;
  autoRotateSpeed?: number;
  minPolarAngle?: number;
  maxPolarAngle?: number;
}

/**
 * Standardized 3D camera controls matching Part I (GPT-2 Visualizer):
 * - Left-click drag: Pan (move)
 * - Right-click drag: Rotate (orbit)
 * - Mouse wheel: Zoom in / out
 *
 * When `fitBounds` is provided, automatically solves the exact camera distance for the
 * canvas's live aspect ratio so the 3D scene fills the frame cleanly without clipping or excess margin.
 */
export function ChapterOrbitControls({
  target = [0, 1.25, 0],
  fitBounds,
  minDistance = 2.5,
  maxDistance = 28,
  autoRotate = false,
  autoRotateSpeed = 0.55,
  minPolarAngle = 0.15,
  maxPolarAngle = Math.PI * 0.48,
}: ChapterOrbitControlsProps) {
  const controlsRef = useRef<OrbitControlsImpl>(null);
  const { camera, size } = useThree();

  const tx = target[0];
  const ty = target[1];
  const tz = target[2];
  const bw = fitBounds?.width;
  const bh = fitBounds?.height;
  const elev = fitBounds?.elevation ?? 0.22;
  const azim = fitBounds?.azimuth ?? 0;
  const pad = fitBounds?.padding ?? 1.08;

  useEffect(() => {
    if (!bw || !bh || size.width <= 0 || size.height <= 0) return;
    const persp = camera as THREE.PerspectiveCamera;
    const fovRad = THREE.MathUtils.degToRad(persp.fov || 38);
    const aspect = size.width / size.height;
    const tanHalfY = Math.tan(fovRad / 2);
    const tanHalfX = tanHalfY * aspect;

    const distForH = bh / (2 * tanHalfY);
    const distForW = bw / (2 * tanHalfX);
    const dist = Math.max(distForH, distForW) * pad;

    camera.position.set(
      tx + dist * Math.sin(azim),
      ty + dist * elev,
      tz + dist * Math.cos(azim)
    );
    camera.lookAt(tx, ty, tz);
    if (controlsRef.current) {
      controlsRef.current.target.set(tx, ty, tz);
      controlsRef.current.update();
    }
  }, [bw, bh, elev, azim, pad, tx, ty, tz, size.width, size.height, camera]);

  return (
    <OrbitControls
      ref={controlsRef}
      makeDefault
      target={target}
      enableDamping
      dampingFactor={0.08}
      enablePan
      enableZoom
      enableRotate
      screenSpacePanning
      mouseButtons={{
        LEFT: THREE.MOUSE.PAN,
        MIDDLE: THREE.MOUSE.DOLLY,
        RIGHT: THREE.MOUSE.ROTATE,
      }}
      touches={{
        ONE: THREE.TOUCH.ROTATE,
        TWO: THREE.TOUCH.DOLLY_PAN,
      }}
      minDistance={minDistance}
      maxDistance={maxDistance}
      autoRotate={autoRotate}
      autoRotateSpeed={autoRotateSpeed}
      minPolarAngle={minPolarAngle}
      maxPolarAngle={maxPolarAngle}
    />
  );
}

/**
 * Subtle corner hint showing the standardized 3D camera controls (matching Part I).
 */
export function CanvasControlHint({ className = '' }: { className?: string }) {
  return (
    <div
      className={`pointer-events-none select-none absolute bottom-2 right-2.5 hidden sm:block rounded-md border border-slate-800/80 bg-slate-950/75 px-2 py-0.5 font-mono text-[10px] text-slate-400 backdrop-blur-sm ${className}`}
    >
      Left-Drag: Pan · Right-Drag: Orbit · Scroll: Zoom
    </div>
  );
}
