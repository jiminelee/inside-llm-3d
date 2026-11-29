import { Canvas } from '@react-three/fiber';
import { Grid, Stars } from '@react-three/drei';
import { CameraRig } from './CameraRig';
import { STAGE_META_MAP, STAGE_Z } from './layout';
import { StageRevealGroup } from './shared/StageRevealGroup';
import { TokenizerStage } from './stages/TokenizerStage';
import { EmbeddingStage } from './stages/EmbeddingStage';
import { SelfAttentionStage } from './stages/SelfAttentionStage';
import { FFNStage } from './stages/FFNStage';
import { LogitsSamplingStage } from './stages/LogitsSamplingStage';
import { AutoregressiveArc } from './stages/AutoregressiveArc';
import { useVisualizerStore } from '../store/useVisualizerStore';

export function VisualizerCanvas() {
  const promptBundle = useVisualizerStore((s) => s.promptBundle);
  const stepIndex = useVisualizerStore((s) => s.stepIndex);
  const activeStage = useVisualizerStore((s) => s.activeStage);
  const arAnimActive = useVisualizerStore((s) => Boolean(s.arAnim?.active));
  const step = promptBundle?.steps[stepIndex] ?? null;

  const isOverviewLike = activeStage === 'overview' || activeStage === 'autoregressive';
  const showAutoregressiveArc = activeStage === 'autoregressive' || arAnimActive;
  const maxVisibleZ = isOverviewLike ? Infinity : STAGE_META_MAP[activeStage].zPos;

  return (
    <div className="absolute inset-0 w-full h-full">
      <Canvas
        camera={{
          position: STAGE_META_MAP.overview.cameraPos,
          fov: 44,
          near: 0.1,
          far: 320,
        }}
        dpr={[1, 2]}
      >
        <color attach="background" args={['#060913']} />
        <fog attach="fog" args={['#060913', 115, 255]} />

        {/* Scene Lighting */}
        <ambientLight intensity={0.75} />
        <directionalLight position={[14, 24, 16]} intensity={1.25} color="#f8fafc" />
        <pointLight position={[-12, 10, -18]} intensity={0.9} color="#38bdf8" />
        <pointLight position={[12, 10, 18]} intensity={0.9} color="#c084fc" />

        {/* Subtle Cosmic / Blueprint Spatial Reference */}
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

        {step && (
          <group>
            <TokenizerStage step={step} />
            <StageRevealGroup visible={STAGE_Z.wordEmbedding <= maxVisibleZ}>
              <EmbeddingStage step={step} />
            </StageRevealGroup>
            <StageRevealGroup visible={STAGE_Z.selfAttention <= maxVisibleZ}>
              <SelfAttentionStage step={step} />
            </StageRevealGroup>
            <StageRevealGroup visible={STAGE_Z.ffn <= maxVisibleZ}>
              <FFNStage step={step} />
            </StageRevealGroup>
            <StageRevealGroup visible={STAGE_Z.logitsSampling <= maxVisibleZ}>
              <LogitsSamplingStage step={step} />
            </StageRevealGroup>
            <StageRevealGroup visible={showAutoregressiveArc}>
              <AutoregressiveArc step={step} />
            </StageRevealGroup>
          </group>
        )}

        <CameraRig />
      </Canvas>
    </div>
  );
}
