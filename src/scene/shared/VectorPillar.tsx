import { useCallback, useLayoutEffect, useMemo, useRef } from 'react';
import { useFrame } from '@react-three/fiber';
import * as THREE from 'three';

interface VectorPillarProps {
  values: number[];
  position?: [number, number, number];
  height?: number;
  width?: number;
  depth?: number;
  maxAbs?: number;
  positiveColor?: string;
  negativeColor?: string;
  isSelected?: boolean;
  isDimmed?: boolean;
  /** Solid matte dimming (0..1): smoothly interpolates over time so stage transitions never flash! */
  dimFactor?: number;
  /** True alpha transparency (0..1): used ONLY when an interactive slider explicitly fades a vector in/out */
  opacity?: number;
  allowTransparency?: boolean;
  onClick?: () => void;
  onPointerOver?: () => void;
  onPointerOut?: () => void;
}

const tempObj = new THREE.Object3D();
const tempColor = new THREE.Color();
const posCol = new THREE.Color();
const negCol = new THREE.Color();
const baseCol = new THREE.Color('#1e293b');
const matteDimCol = new THREE.Color('#111827');

/**
 * Renders a 1D vector slice as a crisp 3D bidirectional waveform tower.
 * Smoothly interpolates `dimFactor` and `height` across frames so entering or leaving stages
 * feels organic rather than snapping brightness or height in 1 frame!
 */
export function VectorPillar({
  values,
  position = [0, 0, 0],
  height = 2.4,
  width = 0.44,
  depth = 0.34,
  maxAbs = 0.32,
  positiveColor = '#22d3ee',
  negativeColor = '#fb7185',
  isSelected = false,
  isDimmed = false,
  dimFactor = 1,
  opacity = 1,
  allowTransparency = false,
  onClick,
  onPointerOver,
  onPointerOut,
}: VectorPillarProps) {
  const meshRef = useRef<THREE.InstancedMesh>(null);
  const count = values.length || 1;
  const isMuted = dimFactor < 0.95 || isDimmed;

  const targetEffectiveDim = isDimmed ? Math.min(dimFactor, 0.42) : dimFactor;
  const currentDimRef = useRef(targetEffectiveDim);
  const currentHeightRef = useRef(height);
  const currentWidthRef = useRef(width);

  const applyInstances = useCallback(
    (effDim: number, h: number, w: number) => {
      const mesh = meshRef.current;
      if (!mesh || !values.length) return;

      const cHeight = (h / count) * 0.84;
      posCol.set(positiveColor);
      negCol.set(negativeColor);

      for (let i = 0; i < values.length; i++) {
        const v = values[i];
        const norm = Math.max(-1, Math.min(1, v / maxAbs));
        const mag = Math.abs(norm);

        const y = (i / (values.length - 1 || 1)) * h;
        const barLen = w * (0.18 + mag * 1.15);
        const xOffset = (norm >= 0 ? 1 : -1) * (barLen * 0.45);
        const zScale = depth * (0.65 + mag * 0.45);

        tempObj.position.set(xOffset, y, 0);
        tempObj.scale.set(barLen, cHeight, zScale);
        tempObj.updateMatrix();
        mesh.setMatrixAt(i, tempObj.matrix);

        if (norm >= 0) {
          tempColor.copy(baseCol).lerp(posCol, 0.3 + mag * 0.7);
        } else {
          tempColor.copy(baseCol).lerp(negCol, 0.3 + mag * 0.7);
        }
        if (isSelected && effDim > 0.75) {
          tempColor.offsetHSL(0, 0.06, 0.09 * ((effDim - 0.75) / 0.25));
        }
        if (effDim < 0.995) {
          tempColor.lerp(matteDimCol, Math.min(0.82, 1 - effDim));
        }
        mesh.setColorAt(i, tempColor);
      }

      mesh.instanceMatrix.needsUpdate = true;
      if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
    },
    [values, count, depth, maxAbs, positiveColor, negativeColor, isSelected]
  );

  useLayoutEffect(() => {
    applyInstances(currentDimRef.current, currentHeightRef.current, currentWidthRef.current);
  }, [applyInstances]);

  useFrame((_, delta) => {
    const dDim = targetEffectiveDim - currentDimRef.current;
    const dH = height - currentHeightRef.current;
    const dW = width - currentWidthRef.current;

    if (Math.abs(dDim) < 0.005 && Math.abs(dH) < 0.004 && Math.abs(dW) < 0.003) {
      return;
    }

    const alpha = 1 - Math.exp(-6.5 * Math.min(delta, 0.05));
    currentDimRef.current =
      Math.abs(dDim) < 0.005 ? targetEffectiveDim : currentDimRef.current + dDim * alpha;
    currentHeightRef.current =
      Math.abs(dH) < 0.004 ? height : currentHeightRef.current + dH * alpha;
    currentWidthRef.current =
      Math.abs(dW) < 0.003 ? width : currentWidthRef.current + dW * alpha;

    applyInstances(currentDimRef.current, currentHeightRef.current, currentWidthRef.current);
  });

  const spineHeight = useMemo(() => height + 0.08, [height]);

  return (
    <group
      position={position}
      onClick={(e) => {
        if (onClick) {
          e.stopPropagation();
          onClick();
        }
      }}
      onPointerOver={(e) => {
        if (onPointerOver) {
          e.stopPropagation();
          document.body.style.cursor = 'pointer';
          onPointerOver();
        }
      }}
      onPointerOut={(e) => {
        if (onPointerOut) {
          e.stopPropagation();
          document.body.style.cursor = 'auto';
          onPointerOut();
        }
      }}
    >
      {/* Pedestal ring */}
      <mesh position={[0, -0.06, 0]} rotation={[-Math.PI / 2, 0, 0]}>
        <ringGeometry args={[width * 0.45, width * 0.82, 24]} />
        <meshBasicMaterial
          color={isSelected && !isMuted ? '#38bdf8' : '#263244'}
          transparent={allowTransparency}
          opacity={allowTransparency ? opacity : 1}
          side={THREE.DoubleSide}
        />
      </mesh>

      {/* Zero-axis reference spine */}
      <mesh position={[0, height * 0.5, 0]}>
        <cylinderGeometry args={[0.028, 0.028, spineHeight, 8]} />
        <meshBasicMaterial
          color={isSelected && !isMuted ? '#e2e8f0' : '#334155'}
          transparent={allowTransparency}
          opacity={allowTransparency ? opacity : 1}
        />
      </mesh>

      {/* Solid crisp 3D bars by default; alpha-transparent ONLY when allowTransparency=true (Pos Emb slider) */}
      <instancedMesh ref={meshRef} args={[undefined, undefined, count]}>
        <boxGeometry args={[1, 1, 1]} />
        <meshStandardMaterial
          roughness={isMuted ? 0.55 : 0.26}
          metalness={isMuted ? 0.08 : 0.18}
          toneMapped={false}
          transparent={allowTransparency}
          opacity={allowTransparency ? opacity : 1}
          depthWrite={!allowTransparency || opacity > 0.85}
        />
      </instancedMesh>
    </group>
  );
}
