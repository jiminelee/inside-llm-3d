import { computeReceptiveField } from '../../engine/swa';

interface SwaReceptiveFieldDiagramProps {
  windowSize: number;
  numLayers: number;
  hybridMode: boolean;
  onSelectLayers: (layers: number) => void;
}

/**
 * Visual multi-layer propagation diagram showing how stacking L Sliding-Window layers
 * expands the effective receptive field linearly: 1 + L * (W - 1).
 * Also contrasts Pure SWA with Hybrid Local + Global (e.g. Gemma 2 alternating layers).
 */
export function SwaReceptiveFieldDiagram({
  windowSize,
  numLayers,
  hybridMode,
  onSelectLayers,
}: SwaReceptiveFieldDiagramProps) {
  const numTokens = 12;
  const targetIdx = numTokens - 1; // rightmost token (t11)
  const displayLayers = 4; // Layers 1..4 stacked above Input (Layer 0)
  const effectiveReach = hybridMode
    ? numTokens
    : Math.min(numTokens, computeReceptiveField(numLayers, windowSize));

  const svgW = 780;
  const svgH = 290;
  const padX = 110;
  const tokenGap = (svgW - padX - 40) / (numTokens - 1);
  const rowY = (layer: number) => 242 - layer * 52; // layer 0 (bottom) -> layer 4 (top)
  const tokenX = (t: number) => padX + t * tokenGap;

  // Determine which tokens at each layer `l` contribute to (numLayers, targetIdx)
  const isNodeReachable = (layer: number, tokIdx: number): boolean => {
    if (layer > numLayers) return false;
    if (layer === numLayers) return tokIdx === targetIdx;
    const stepsDown = numLayers - layer;
    if (hybridMode) {
      // In 1:1 alternating hybrid (even layers = global), any global layer between layer+1..numLayers reaches all past tokens
      for (let l = layer + 1; l <= numLayers; l++) {
        if (l % 2 === 0) return tokIdx <= targetIdx;
      }
    }
    const maxDist = stepsDown * (windowSize - 1);
    return tokIdx <= targetIdx && targetIdx - tokIdx <= maxDist;
  };

  return (
    <div className="rounded-2xl border border-slate-800 bg-slate-950/85 p-4 sm:p-5 space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800/80 pb-3">
        <div>
          <div className="text-xs font-bold text-white">
            Multi-Layer Receptive Field Propagation (W = {windowSize}, Depth = {numLayers}L)
          </div>
          <p className="text-[11px] text-slate-400 mt-0.5">
            Click any layer label on the left to see how information hops across layers from earlier
            tokens to <span className="font-mono text-violet-300">t₁₁</span>.
          </p>
        </div>

        <div className="rounded-lg border border-amber-400/40 bg-amber-500/10 px-3 py-1 font-mono text-xs text-amber-200">
          {hybridMode ? (
            <>
              Hybrid Reach: <strong>Full ({numTokens} / {numTokens} tokens)</strong>
            </>
          ) : (
            <>
              Reach = 1 + {numLayers}×({windowSize}−1) ={' '}
              <strong>{effectiveReach} tokens</strong>
            </>
          )}
        </div>
      </div>

      <div className="w-full overflow-x-auto">
        <svg viewBox={`0 0 ${svgW} ${svgH}`} className="w-full min-w-[620px] h-auto select-none">
          {/* Layer-to-layer propagation edges */}
          {Array.from({ length: numLayers }).map((_, idx) => {
            const upperLayer = idx + 1;
            const lowerLayer = idx;
            const isGlobalLayer = hybridMode && upperLayer % 2 === 0;

            return Array.from({ length: numTokens }).map((__, q) => {
              if (!isNodeReachable(upperLayer, q)) return null;
              const startK = isGlobalLayer ? 0 : Math.max(0, q - (windowSize - 1));
              return Array.from({ length: q - startK + 1 }).map((___, off) => {
                const k = startK + off;
                return (
                  <line
                    key={`edge-${upperLayer}-${q}-${k}`}
                    x1={tokenX(k)}
                    y1={rowY(lowerLayer)}
                    x2={tokenX(q)}
                    y2={rowY(upperLayer)}
                    stroke={isGlobalLayer ? '#38bdf8' : '#fbbf24'}
                    strokeOpacity={upperLayer === numLayers ? 0.55 : 0.28}
                    strokeWidth={upperLayer === numLayers ? 1.8 : 1.1}
                  />
                );
              });
            });
          })}

          {/* Layer Rows & Nodes */}
          {Array.from({ length: displayLayers + 1 }).map((_, layer) => {
            const y = rowY(layer);
            const isGlobalLayer = hybridMode && layer > 0 && layer % 2 === 0;
            const isActiveTop = layer === numLayers;

            return (
              <g key={`layer-${layer}`}>
                {/* Left clickable layer label */}
                <g
                  onClick={() => layer > 0 && onSelectLayers(layer)}
                  className={layer > 0 ? 'cursor-pointer' : ''}
                >
                  <rect
                    x="8"
                    y={y - 12}
                    width="88"
                    height="24"
                    rx="6"
                    fill={
                      isActiveTop
                        ? '#312e81'
                        : isGlobalLayer
                          ? '#0c2734'
                          : '#0f172a'
                    }
                    stroke={
                      isActiveTop
                        ? '#818cf8'
                        : isGlobalLayer
                          ? '#38bdf8'
                          : '#1e293b'
                    }
                    strokeWidth={isActiveTop ? 1.6 : 1}
                  />
                  <text
                    x="52"
                    y={y + 3.5}
                    textAnchor="middle"
                    fill={isActiveTop ? '#ffffff' : isGlobalLayer ? '#7dd3fc' : '#94a3b8'}
                    fontSize="10"
                    fontFamily="monospace"
                    fontWeight={isActiveTop ? 'bold' : 'normal'}
                  >
                    {layer === 0
                      ? 'Input'
                      : isGlobalLayer
                        ? `L${layer} Global`
                        : `L${layer} Local`}
                  </text>
                </g>

                {/* Token Nodes */}
                {Array.from({ length: numTokens }).map((__, t) => {
                  const reachable = isNodeReachable(layer, t);
                  const isTarget = layer === numLayers && t === targetIdx;
                  return (
                    <g key={`node-${layer}-${t}`}>
                      <circle
                        cx={tokenX(t)}
                        cy={y}
                        r={isTarget ? 8 : reachable ? 6 : 4.5}
                        fill={
                          isTarget
                            ? '#a78bfa'
                            : reachable
                              ? isGlobalLayer
                                ? '#38bdf8'
                                : '#fbbf24'
                              : '#1e293b'
                        }
                        stroke={isTarget ? '#ffffff' : reachable ? '#060913' : '#334155'}
                        strokeWidth={isTarget ? 2 : 1.2}
                      />
                      {layer === 0 && (
                        <text
                          x={tokenX(t)}
                          y={y + 22}
                          textAnchor="middle"
                          fill={reachable ? '#fde68a' : '#64748b'}
                          fontSize="9.5"
                          fontFamily="monospace"
                        >
                          t{t}
                        </text>
                      )}
                    </g>
                  );
                })}
              </g>
            );
          })}
        </svg>
      </div>
    </div>
  );
}
