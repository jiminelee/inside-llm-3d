import { useEffect, useMemo, useRef } from 'react';
import { useFrame, useThree } from '@react-three/fiber';
import { Html, Line, RoundedBox } from '@react-three/drei';
import * as THREE from 'three';
import { GenerationStepData, TokenMeta } from '../../types/transformer';
import { getTokenX, STAGE_Z } from '../layout';
import { useVisualizerStore } from '../../store/useVisualizerStore';

interface TokenizerStageProps {
  step: GenerationStepData;
}

interface WordGroup {
  wordIndex: number;
  rawWordText: string;
  tokens: TokenMeta[];
  centerX: number;
  widthX: number;
  isMultiSubword: boolean;
}

export function TokenizerStage({ step }: TokenizerStageProps) {
  const activeStage = useVisualizerStore((s) => s.activeStage);
  const setActiveStage = useVisualizerStore((s) => s.setActiveStage);
  const selectedTokenIndex = useVisualizerStore((s) => s.selectedTokenIndex);
  const hoveredTokenIndex = useVisualizerStore((s) => s.hoveredTokenIndex);
  const setSelectedTokenIndex = useVisualizerStore((s) => s.setSelectedTokenIndex);
  const setHoveredTokenIndex = useVisualizerStore((s) => s.setHoveredTokenIndex);
  const tokenizerSplitAnim = useVisualizerStore((s) => s.tokenizerSplitAnim);
  const isNarrowPhone = useThree((s) => s.size.width < 768);

  const isFocused = activeStage === 'tokenizer';
  const isOverviewLike = activeStage === 'overview' || activeStage === 'autoregressive';
  const isPastStage = !isFocused && !isOverviewLike;
  const z = STAGE_Z.tokenizer;

  // Group BPE subword tokens back into human space-separated word chunks!
  // E.g. "didn't" -> WordGroup { rawWordText: "didn't", tokens: ["didn", "'t"], isMultiSubword: true }
  const { wordGroups, tokenToGroup } = useMemo(() => {
    const groups: WordGroup[] = [];
    const map = new Map<number, WordGroup>();

    for (const tok of step.tokens) {
      if (groups.length === 0 || tok.hasLeadingSpace) {
        groups.push({
          wordIndex: groups.length,
          rawWordText: tok.displayToken.trimStart(),
          tokens: [tok],
          centerX: 0,
          widthX: 1.2,
          isMultiSubword: false,
        });
      } else {
        const last = groups[groups.length - 1];
        last.rawWordText += tok.displayToken;
        last.tokens.push(tok);
        last.isMultiSubword = true;
      }
    }

    for (const g of groups) {
      const xs = g.tokens.map((t) => getTokenX(t.index, step.seqLen));
      const minX = Math.min(...xs);
      const maxX = Math.max(...xs);
      g.centerX = (minX + maxX) * 0.5;
      g.widthX = Math.max(1.18, maxX - minX + 1.22);
      for (const t of g.tokens) {
        map.set(t.index, g);
      }
    }

    return { wordGroups: groups, tokenToGroup: map };
  }, [step.tokens, step.seqLen]);

  // Smooth animated split progress: 0 = unsplit word blocks at top, 1 = split into subword tiles + ID stamps!
  const splitProgressRef = useRef(1);
  const tilesGroupRef = useRef<THREE.Group>(null);

  useEffect(() => {
    if (isFocused) {
      // Negative lead-in (-0.24) pauses briefly while the camera glides in, then splits smoothly!
      splitProgressRef.current = -0.24;
    }
  }, [isFocused, tokenizerSplitAnim, step.stepIndex]);

  useFrame((_, delta) => {
    const dt = Math.min(delta, 0.05);
    if (splitProgressRef.current < 1) {
      splitProgressRef.current = Math.min(1, splitProgressRef.current + dt * 0.68);
    }
    const p = Math.max(0, splitProgressRef.current);
    // Smooth S-curve ease-in-out so tiles accelerate gently and cushion into place!
    const ease = p * p * (3 - 2 * p);

    const grp = tilesGroupRef.current;
    if (!grp) return;

    step.tokens.forEach((tok, idx) => {
      const tileWrapper = grp.children[idx] as THREE.Group | undefined;
      if (!tileWrapper) return;
      const targetX = getTokenX(idx, step.seqLen);
      const parentWord = tokenToGroup.get(idx);
      const startX = parentWord ? parentWord.centerX : targetX;

      const isSelected = idx === selectedTokenIndex;
      const isHovered = idx === hoveredTokenIndex;
      const targetY = isSelected ? 1.88 : isHovered ? 1.78 : 1.68;
      const startY = 3.25;

      tileWrapper.position.x = THREE.MathUtils.lerp(startX, targetX, ease);
      tileWrapper.position.y = THREE.MathUtils.lerp(startY, targetY, ease);
    });
  });

  return (
    <group position={[0, 0, z]}>
      {/* Stage Floor Platform (Solid opaque in past stages so zero blurry alpha ghosting!) */}
      <mesh position={[0, -0.08, 0]} receiveShadow>
        <boxGeometry args={[Math.max(15, step.seqLen * 1.65 + 2.6), 0.12, 3.0]} />
        <meshStandardMaterial
          color={isPastStage ? '#090e1c' : '#0b1329'}
          roughness={0.65}
          metalness={0.25}
        />
      </mesh>

      {/* Stage Title Banner — Native crisp CSS size so Overview stays 100% readable! */}
      {(isFocused || activeStage === 'overview') && (
        <Html
          position={
            activeStage === 'overview'
              ? [Math.min(-6.2, getTokenX(0, step.seqLen) - 1.2), 2.85, 0]
              : [0, 4.55, -0.8]
          }
          center
          zIndexRange={[12, 0]}
        >
          <div
            onClick={() => setActiveStage('tokenizer')}
            className="cursor-pointer flex flex-col items-center gap-1 whitespace-nowrap group"
          >
            <span className="max-w-[92vw] truncate rounded-full bg-slate-950/92 group-hover:bg-sky-950 border border-sky-400/65 px-3 py-1 text-[11px] font-bold tracking-wide text-sky-200 shadow-lg transition-colors">
              {isOverviewLike
                ? '01 · BPE Tokenizer'
                : isNarrowPhone
                  ? 'STEP 01 · BPE Subword Tokenizer'
                  : 'STEP 01 · BPE Subword Tokenizer (Words → Subwords → Token IDs)'}
            </span>
          </div>
        </Html>
      )}

      {/* TIER 1 (TOP, Y = 3.35): Original Human Words BEFORE Subword Splitting */}
      {wordGroups.map((wg) => {
        const containsSelected = wg.tokens.some((t) => t.index === selectedTokenIndex);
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
              <Html position={[0, 0, 0.16]} center distanceFactor={19} zIndexRange={[10, 0]}>
                <div
                  onClick={() => setSelectedTokenIndex(wg.tokens[0].index)}
                  className={`cursor-pointer rounded-md px-2 py-0.5 text-center whitespace-nowrap border ${
                    wg.isMultiSubword
                      ? 'bg-fuchsia-950/90 border-fuchsia-400/70 text-fuchsia-100 shadow-md'
                      : 'bg-slate-900/85 border-slate-700/80 text-slate-200'
                  }`}
                >
                  <span className="font-mono text-[11px] font-semibold">{wg.rawWordText}</span>
                  {wg.isMultiSubword && (
                    <span className="ml-1.5 rounded bg-amber-500/30 px-1 py-0.2 text-[9px] font-bold text-amber-200">
                      ✂️ {wg.tokens.length}-way split
                    </span>
                  )}
                </div>
              </Html>
            )}
          </group>
        );
      })}

      {/* TIER 2 (MIDDLE, Animated Y = 3.25 -> 1.72): Split Subword Tiles */}
      <group ref={tilesGroupRef}>
        {step.tokens.map((tok, idx) => {
          const isSelected = idx === selectedTokenIndex;
          const isHovered = idx === hoveredTokenIndex;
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
            <group
              key={`subtile-${tok.index}-${tok.tokenId}`}
              position={[getTokenX(idx, step.seqLen), 1.72, 0]}
              onClick={(e) => {
                e.stopPropagation();
                setSelectedTokenIndex(idx);
              }}
              onPointerOver={(e) => {
                e.stopPropagation();
                document.body.style.cursor = 'pointer';
                setHoveredTokenIndex(idx);
              }}
              onPointerOut={(e) => {
                e.stopPropagation();
                document.body.style.cursor = 'auto';
                setHoveredTokenIndex(null);
              }}
            >
              {/* Leading Space '␣' Attachment Block on left edge of tile */}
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
                <Html position={[0, 0, 0.2]} center distanceFactor={19} zIndexRange={[10, 0]}>
                  <div
                    onClick={() => setSelectedTokenIndex(idx)}
                    className={`cursor-pointer rounded-lg px-2 py-0.5 text-center transition-transform whitespace-nowrap ${
                      isSelected
                        ? 'ring-2 ring-sky-300 bg-slate-950/90 scale-105'
                        : 'bg-slate-950/75 hover:bg-slate-900/90'
                    }`}
                  >
                    <div className="font-mono text-xs font-bold text-white">
                      {tok.hasLeadingSpace ? (
                        <>
                          <span className="text-sky-400 mr-0.5" title="Includes leading space (0x20)">
                            ␣
                          </span>
                          <span>{tok.visibleToken.replace(/^␣/, '')}</span>
                        </>
                      ) : (
                        <span className="text-amber-200">{tok.visibleToken}</span>
                      )}
                    </div>
                  </div>
                </Html>
              )}
            </group>
          );
        })}
      </group>

      {/* TIER 3 (BOTTOM, Y = 0.55): Vocabulary Integer Token ID Plaques + Beams */}
      {step.tokens.map((tok, idx) => {
        const x = getTokenX(idx, step.seqLen);
        const parentWord = tokenToGroup.get(idx);
        const isSelected = idx === selectedTokenIndex;

        return (
          <group key={`id-plaque-${idx}`} position={[x, 0, 0]}>
            {/* Split trajectory beam from Word Group (Y=3.05) -> Subword Tile (Y=1.7) -> ID Stamp (Y=0.55) */}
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

            {/* Token ID Stamp Box */}
            <mesh
              position={[0, 0.45, 0.3]}
              onClick={(e) => {
                e.stopPropagation();
                setSelectedTokenIndex(idx);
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
              <Html position={[0, 0.45, 0.48]} center distanceFactor={19} zIndexRange={[8, 0]}>
                <div
                  onClick={() => setSelectedTokenIndex(idx)}
                  className={`cursor-pointer rounded px-1.5 py-0.5 font-mono text-[10px] whitespace-nowrap border ${
                    isSelected
                      ? 'bg-sky-950/95 border-sky-400 text-sky-200 font-bold'
                      : 'bg-slate-950/85 border-slate-700/70 text-slate-300'
                  }`}
                >
                  ID #{tok.tokenId}
                </div>
              </Html>
            )}

            {/* Track forward to Word Embedding (shown only when Word Emb stage is mounted) */}
            {!isFocused && (
              <Line
                points={[
                  [0, 0.05, 0.3],
                  [0, 0.05, STAGE_Z.wordEmbedding - z],
                ]}
                color={isSelected ? '#38bdf8' : '#1e293b'}
                lineWidth={isSelected ? 2.4 : 1.1}
                transparent={isPastStage}
                opacity={isPastStage ? 0.4 : 1}
              />
            )}
          </group>
        );
      })}
      {/* Crisp Appended Tokens Summary Badge in Overview / Autoregressive when tokens have been generated */}
      {isOverviewLike && step.tokens.some((t) => t.isGenerated) && (
        <Html
          position={[
            getTokenX(step.seqLen - 1, step.seqLen),
            2.95,
            0.2,
          ]}
          center
          zIndexRange={[11, 0]}
        >
          <div className="pointer-events-none whitespace-nowrap rounded-lg bg-emerald-950/95 border border-emerald-400/75 px-2.5 py-1 font-mono text-[11px] font-bold text-emerald-200 shadow-lg">
            ✨ Generated:{' '}
            {step.tokens
              .filter((t) => t.isGenerated)
              .map((t) => t.visibleToken)
              .join(' · ')}
          </div>
        </Html>
      )}
    </group>
  );
}
