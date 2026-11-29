import { ReactNode, useEffect, useRef, useState } from 'react';
import { useFrame } from '@react-three/fiber';
import * as THREE from 'three';

interface StageRevealGroupProps {
  visible: boolean;
  children: ReactNode;
}

/**
 * Smoothly unfurls a 3D stage upward when entering (`visible: false -> true`)
 * and folds it softly downward before unmounting when leaving (`visible: true -> false`),
 * eliminating abrupt 1-frame pop-in / pop-out during stage navigation!
 */
export function StageRevealGroup({ visible, children }: StageRevealGroupProps) {
  const [mounted, setMounted] = useState(visible);
  const groupRef = useRef<THREE.Group>(null);
  const progressRef = useRef(visible ? 1 : 0);

  useEffect(() => {
    if (visible) {
      setMounted(true);
    }
  }, [visible]);

  useFrame((_, delta) => {
    const dt = Math.min(delta, 0.05);
    const target = visible ? 1 : 0;
    const diff = target - progressRef.current;

    if (Math.abs(diff) > 0.004) {
      const speed = visible ? 2.1 : 2.8;
      progressRef.current = THREE.MathUtils.clamp(
        progressRef.current + Math.sign(diff) * dt * speed,
        0,
        1
      );
    } else {
      progressRef.current = target;
      if (!visible && mounted) {
        setMounted(false);
      }
    }

    const grp = groupRef.current;
    if (grp) {
      const p = progressRef.current;
      // Smooth ease-out cubic on reveal, ease-in-out on hide
      const ease = visible ? 1 - Math.pow(1 - p, 3) : p * p * (3 - 2 * p);
      grp.scale.set(1, Math.max(0.02, ease), 1);
      grp.position.y = (1 - ease) * -0.45;
      grp.visible = p > 0.01;
    }
  });

  if (!mounted) return null;

  return <group ref={groupRef}>{children}</group>;
}
