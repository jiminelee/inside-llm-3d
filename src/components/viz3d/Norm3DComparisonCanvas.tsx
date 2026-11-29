import { useMemo } from 'react';
import { Canvas } from '@react-three/fiber';
import { Grid, Html } from '@react-three/drei';
import { VectorPillar } from '../../scene/shared/VectorPillar';
import { CanvasControlHint, ChapterOrbitControls } from './ChapterOrbitControls';
import { CONCEPT_COLORS } from './colorTokens';

interface Norm3DComparisonCanvasProps {
  rawVec: number[];
  layerNormVec: number[];
  rmsNormVec: number[];
  rawMean: number;
  lnMean: number;
  rmsMean: number;
}

/**
 * Single spacious 3D canvas comparing Raw Input vs. LayerNorm vs. RMSNorm
 * using the shared VectorPillar component and auto-fit ChapterOrbitControls.
 */
export function Norm3DComparisonCanvas({
  rawVec,
  layerNormVec,
  rmsNormVec,
  rawMean,
  lnMean,
  rmsMean,
}: Norm3DComparisonCanvasProps) {
  const rawMax = useMemo(() => {
    const peak = rawVec.reduce((m, v) => Math.max(m, Math.abs(v)), 0.5);
    return Math.max(1.2, peak);
  }, [rawVec]);

  return (
    <div className="relative h-[340px] w-full overflow-hidden rounded-xl border border-slate-800 bg-[#060913]">
      <Canvas camera={{ position: [0, 2.2, 8.6], fov: 38 }} dpr={[1, 2]}>
        <color attach="background" args={[CONCEPT_COLORS.canvasBg]} />
        <ambientLight intensity={0.85} />
        <directionalLight position={[6, 12, 8]} intensity={1.25} />
        <pointLight position={[-4, 4, 4]} intensity={0.8} color={CONCEPT_COLORS.token} />
        <pointLight position={[4, 4, 4]} intensity={0.8} color={CONCEPT_COLORS.embedding} />

        <Grid
          position={[0, -0.15, 0]}
          args={[22, 22]}
          cellSize={0.75}
          cellThickness={0.45}
          cellColor="#0f172a"
          sectionSize={3}
          sectionThickness={0.9}
          sectionColor="#1e293b"
          fadeDistance={18}
        />

        {/* 1. Raw Hidden State */}
        <group position={[-2.15, 0, 0]}>
          <VectorPillar
            values={rawVec}
            height={2.25}
            width={0.46}
            maxAbs={rawMax}
            positiveColor={CONCEPT_COLORS.positional}
            negativeColor={CONCEPT_COLORS.negative}
          />
          <Html position={[0, 2.6, 0]} center>
            <div className="pointer-events-none whitespace-nowrap rounded-md border border-amber-500/45 bg-slate-950/90 px-2 py-0.5 text-[10px] font-mono text-amber-300">
              Raw Input (μ={rawMean.toFixed(2)})
            </div>
          </Html>
        </group>

        {/* 2. LayerNorm */}
        <group position={[0, 0, 0]}>
          <VectorPillar
            values={layerNormVec}
            height={2.25}
            width={0.46}
            maxAbs={2.5}
            positiveColor={CONCEPT_COLORS.token}
            negativeColor={CONCEPT_COLORS.negative}
            isSelected
          />
          <Html position={[0, 2.6, 0]} center>
            <div className="pointer-events-none whitespace-nowrap rounded-md border border-sky-500/45 bg-slate-950/90 px-2 py-0.5 text-[10px] font-mono text-sky-300">
              LayerNorm (μ={lnMean.toFixed(2)})
            </div>
          </Html>
        </group>

        {/* 3. RMSNorm */}
        <group position={[2.15, 0, 0]}>
          <VectorPillar
            values={rmsNormVec}
            height={2.25}
            width={0.46}
            maxAbs={2.5}
            positiveColor={CONCEPT_COLORS.embedding}
            negativeColor={CONCEPT_COLORS.negative}
            isSelected
          />
          <Html position={[0, 2.6, 0]} center>
            <div className="pointer-events-none whitespace-nowrap rounded-md border border-emerald-500/45 bg-slate-950/90 px-2 py-0.5 text-[10px] font-mono text-emerald-300">
              RMSNorm (μ={rmsMean.toFixed(2)})
            </div>
          </Html>
        </group>

        <ChapterOrbitControls
          target={[0, 1.25, 0]}
          fitBounds={{ width: 6.4, height: 3.5, elevation: 0.16, padding: 1.1 }}
        />
      </Canvas>

      <div className="pointer-events-none absolute top-2.5 left-2.5 flex flex-wrap items-center gap-1.5 text-[10px] font-mono">
        <span className="rounded-md border border-slate-700 bg-slate-950/88 px-2 py-0.5 text-slate-300">
          Right bars = positive · Left bars = negative
        </span>
      </div>
      <CanvasControlHint />
    </div>
  );
}
