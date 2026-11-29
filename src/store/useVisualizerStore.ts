import { create } from 'zustand';
import { fetchManifest, fetchPromptBundle } from '../data/dataLoader';
import { STAGE_ORDER } from '../scene/layout';
import {
  GenerationStepData,
  ManifestData,
  PromptBundle,
  StageId,
} from '../types/transformer';

export type ArAnimPhase = 'sampling' | 'returning' | 'forwarding';
export type MobileSheetSnap = 'minimized' | 'controls' | 'full';
export type MobileOneFingerMode = 'orbit' | 'pan';

export interface ArAnimState {
  active: boolean;
  phase: ArAnimPhase;
  progress: number; // 0.0 -> 1.0 across entire 3-phase cycle
  fromStep: number;
  targetStep: number;
  stepCommitted: boolean;
  tokenLabel: string;
  tokenProb: number;
}

interface VisualizerState {
  manifest: ManifestData | null;
  promptBundle: PromptBundle | null;
  selectedPromptId: string;
  stepIndex: number;
  activeStage: StageId;

  // Interactive parameters
  selectedTokenIndex: number;
  hoveredTokenIndex: number | null;
  selectedLayer: number;
  selectedHead: number;
  selectedHeadPresetId: string | null;
  showCausalMask: boolean;
  posBlend: number;
  ffnAnimTrigger: number;
  ffnResidualBlend: number;
  logitsViewMode: 'logits' | 'softmax';
  temperature: number;
  topK: number;
  topP: number;
  sampledTokenId: number | null;
  samplingSpinCounter: number;
  isRouletteSpinning: boolean;
  rouletteTargetId: number | null;
  tokenizerSplitAnim: number;
  embeddingLookupAnim: number;
  logitsAnimTrigger: number;
  isAutoLooping: boolean;
  panelCollapsed: boolean;

  // Mobile-only UX state (< 1024px; desktop lg+ layout remains 100% unchanged)
  mobileSheetSnap: MobileSheetSnap;
  mobileFocusSelectedToken: boolean;
  mobileOneFingerMode: MobileOneFingerMode;
  mobileHudHidden: boolean;
  mobileTokensExpanded: boolean;

  // Choreographed Autoregressive 3-phase animation
  arAnim: ArAnimState | null;
  arSpeed: number; // 1.0 = normal (~4.2s), 0.55 = slow (~7.5s)

  isLoading: boolean;
  error: string | null;

  // Actions
  initialize: () => Promise<void>;
  selectPrompt: (promptId: string) => Promise<void>;
  setStepIndex: (step: number) => void;
  nextGenerationStep: () => void;
  prevGenerationStep: () => void;
  advanceArAnim: (deltaSeconds: number) => void;
  setArSpeed: (speed: number) => void;
  setActiveStage: (stage: StageId) => void;
  nextStage: () => void;
  prevStage: () => void;
  setSelectedTokenIndex: (idx: number) => void;
  setHoveredTokenIndex: (idx: number | null) => void;
  setSelectedLayer: (layer: number) => void;
  setSelectedHead: (head: number) => void;
  jumpToHead: (layer: number, head: number, tokenIdx?: number, presetId?: string) => void;
  setShowCausalMask: (show: boolean) => void;
  setPosBlend: (blend: number) => void;
  replayFfnCycle: () => void;
  setFfnResidualBlend: (blend: number) => void;
  setLogitsViewMode: (mode: 'logits' | 'softmax') => void;
  setTemperature: (temp: number) => void;
  setTopK: (k: number) => void;
  setTopP: (p: number) => void;
  triggerSampleSpin: (pickedTokenId: number) => void;
  startRouletteSpin: (pickedTokenId: number) => void;
  finishRouletteSpin: (pickedTokenId: number) => void;
  replayTokenizerSplit: () => void;
  replayEmbeddingLookup: () => void;
  replayLogitsEntrance: () => void;
  setIsAutoLooping: (looping: boolean) => void;
  setPanelCollapsed: (collapsed: boolean) => void;
  setMobileSheetSnap: (snap: MobileSheetSnap) => void;
  setMobileFocusSelectedToken: (focus: boolean) => void;
  setMobileOneFingerMode: (mode: MobileOneFingerMode) => void;
  setMobileHudHidden: (hidden: boolean) => void;
  setMobileTokensExpanded: (expanded: boolean) => void;
  getCurrentStep: () => GenerationStepData | null;
}

export const useVisualizerStore = create<VisualizerState>((set, get) => ({
  manifest: null,
  promptBundle: null,
  selectedPromptId: 'pronoun-resolution',
  stepIndex: 0,
  activeStage: 'overview',

  selectedTokenIndex: 0,
  hoveredTokenIndex: null,
  selectedLayer: 4,
  selectedHead: 3,
  selectedHeadPresetId: 'semantic-link',
  showCausalMask: true,
  posBlend: 1,
  ffnAnimTrigger: 0,
  ffnResidualBlend: 1,
  logitsViewMode: 'softmax',
  temperature: 1.0,
  topK: 12,
  topP: 0.92,
  sampledTokenId: null,
  samplingSpinCounter: 0,
  isRouletteSpinning: false,
  rouletteTargetId: null,
  tokenizerSplitAnim: 0,
  embeddingLookupAnim: 0,
  logitsAnimTrigger: 0,
  isAutoLooping: false,
  panelCollapsed: false,
  mobileSheetSnap: 'controls',
  mobileFocusSelectedToken: true,
  mobileOneFingerMode: 'orbit',
  mobileHudHidden: false,
  mobileTokensExpanded: false,

  arAnim: null,
  arSpeed: 1.0,

  isLoading: true,
  error: null,

  initialize: async () => {
    set({ isLoading: true, error: null });
    try {
      const manifest = await fetchManifest();
      const first = manifest.prompts[0];
      if (!first) throw new Error('No preset prompts found in manifest.');
      const bundle = await fetchPromptBundle(first.id, first.file);
      const step0 = bundle.steps[0];
      const semHead = step0?.notableHeads[0];
      set({
        manifest,
        promptBundle: bundle,
        selectedPromptId: first.id,
        stepIndex: 0,
        selectedTokenIndex: step0 ? step0.seqLen - 1 : 0,
        selectedLayer: semHead ? semHead.layer : bundle.highlightLayer,
        selectedHead: semHead ? semHead.head : bundle.highlightHead,
        selectedHeadPresetId: semHead ? semHead.id : null,
        temperature: bundle.defaultTemperature ?? 1.0,
        topK: bundle.defaultTopK ?? 12,
        sampledTokenId: step0 ? step0.chosenToken.tokenId : null,
        isLoading: false,
      });
    } catch (err) {
      set({
        error: err instanceof Error ? err.message : 'Failed to load initial GPT-2 data.',
        isLoading: false,
      });
    }
  },

  selectPrompt: async (promptId: string) => {
    const { manifest } = get();
    const meta = manifest?.prompts.find((p) => p.id === promptId);
    set({ isLoading: true, error: null, isAutoLooping: false, arAnim: null });
    try {
      const bundle = await fetchPromptBundle(promptId, meta?.file);
      const step0 = bundle.steps[0];
      const semHead = step0?.notableHeads[0];
      set({
        promptBundle: bundle,
        selectedPromptId: promptId,
        stepIndex: 0,
        selectedTokenIndex: step0 ? step0.seqLen - 1 : 0,
        selectedLayer: semHead ? semHead.layer : bundle.highlightLayer,
        selectedHead: semHead ? semHead.head : bundle.highlightHead,
        selectedHeadPresetId: semHead ? semHead.id : null,
        temperature: bundle.defaultTemperature ?? 1.0,
        topK: bundle.defaultTopK ?? 12,
        topP: 0.92,
        sampledTokenId: step0 ? step0.chosenToken.tokenId : null,
        tokenizerSplitAnim: get().tokenizerSplitAnim + 1,
        embeddingLookupAnim: get().embeddingLookupAnim + 1,
        isLoading: false,
      });
    } catch (err) {
      set({
        error: err instanceof Error ? err.message : 'Failed to load prompt data.',
        isLoading: false,
      });
    }
  },

  setStepIndex: (step: number) => {
    const { promptBundle } = get();
    if (!promptBundle) return;
    const clamped = Math.max(0, Math.min(promptBundle.steps.length - 1, step));
    const stepData = promptBundle.steps[clamped];
    const semHead = stepData.notableHeads[0];
    set((s) => ({
      stepIndex: clamped,
      arAnim: null,
      selectedTokenIndex: stepData.seqLen - 1,
      selectedLayer: semHead ? semHead.layer : s.selectedLayer,
      selectedHead: semHead ? semHead.head : s.selectedHead,
      selectedHeadPresetId: semHead ? semHead.id : null,
      sampledTokenId: stepData.chosenToken.tokenId,
      tokenizerSplitAnim: s.tokenizerSplitAnim + 1,
      embeddingLookupAnim: s.embeddingLookupAnim + 1,
    }));
  },

  nextGenerationStep: () => {
    const { promptBundle, stepIndex, activeStage, arAnim } = get();
    if (!promptBundle) return;
    // Prevent double-trigger while animation is mid-flight
    if (arAnim?.active) return;

    const next = (stepIndex + 1) % promptBundle.steps.length;
    // If wrapping around from final step back to 0, reset cleanly first if not in overview/autoregressive
    if (next === 0) {
      get().setStepIndex(0);
      return;
    }

    const curStep = promptBundle.steps[stepIndex];
    // Switch to full-pipeline 'autoregressive' stage if currently zoomed into a single stage
    // OR if already in 'autoregressive'/'overview', play the 3-phase animation in full view!
    const nextStage: StageId =
      activeStage === 'overview' || activeStage === 'autoregressive'
        ? 'autoregressive'
        : 'autoregressive';

    set({
      activeStage: nextStage,
      arAnim: {
        active: true,
        phase: 'sampling',
        progress: 0,
        fromStep: stepIndex,
        targetStep: next,
        stepCommitted: false,
        tokenLabel: curStep.chosenToken.visibleToken,
        tokenProb: curStep.chosenToken.baseProb,
      },
    });
  },

  advanceArAnim: (deltaSeconds: number) => {
    const { arAnim, arSpeed, promptBundle } = get();
    if (!arAnim || !arAnim.active || !promptBundle) return;

    // Total base duration ~4.4 seconds at 1.0x speed so user can clearly follow all 3 phases!
    const baseDuration = 4.4;
    const nextProg = arAnim.progress + (Math.min(deltaSeconds, 0.05) / baseDuration) * arSpeed;

    if (nextProg >= 1.0) {
      set({ arAnim: null });
      return;
    }

    // Phase boundaries:
    // 0.00 ~ 0.24: 'sampling' (Spotlight on chosen token at Step 07 Z=+26)
    // 0.24 ~ 0.68: 'returning' (Token flies along overhead sky-arc from Z=+26 -> Z=-25)
    // 0.68 ~ 1.00: 'forwarding' (Token lands at Step 01; stepIndex commits; forward wave sweeps Z=-25 -> Z=+26!)
    const nextPhase: ArAnimPhase =
      nextProg < 0.24 ? 'sampling' : nextProg < 0.68 ? 'returning' : 'forwarding';

    if (nextProg >= 0.68 && !arAnim.stepCommitted) {
      const targetData = promptBundle.steps[arAnim.targetStep];
      const semHead = targetData.notableHeads[0];
      set((s) => ({
        stepIndex: arAnim.targetStep,
        selectedTokenIndex: targetData.seqLen - 1,
        selectedLayer: semHead ? semHead.layer : s.selectedLayer,
        selectedHead: semHead ? semHead.head : s.selectedHead,
        selectedHeadPresetId: semHead ? semHead.id : null,
        sampledTokenId: targetData.chosenToken.tokenId,
        arAnim: {
          ...arAnim,
          phase: nextPhase,
          progress: nextProg,
          stepCommitted: true,
        },
      }));
    } else {
      set({
        arAnim: {
          ...arAnim,
          phase: nextPhase,
          progress: nextProg,
        },
      });
    }
  },

  setArSpeed: (speed: number) => set({ arSpeed: speed }),

  prevGenerationStep: () => {
    const { promptBundle, stepIndex } = get();
    if (!promptBundle) return;
    const prev = Math.max(0, stepIndex - 1);
    get().setStepIndex(prev);
  },

  setActiveStage: (stage: StageId) => {
    const updates: Partial<VisualizerState> = { activeStage: stage };
    if (stage === 'logits-softmax') {
      updates.logitsViewMode = 'softmax';
    } else if (stage === 'sampling') {
      updates.logitsViewMode = 'softmax';
    } else if (stage === 'tokenizer') {
      updates.tokenizerSplitAnim = get().tokenizerSplitAnim + 1;
    } else if (stage === 'word-embedding') {
      updates.embeddingLookupAnim = get().embeddingLookupAnim + 1;
    } else if (stage === 'ffn') {
      updates.ffnAnimTrigger = get().ffnAnimTrigger + 1;
    }
    set(updates);
  },

  nextStage: () => {
    const { activeStage } = get();
    const idx = STAGE_ORDER.indexOf(activeStage);
    const next = STAGE_ORDER[(idx + 1) % STAGE_ORDER.length];
    get().setActiveStage(next);
  },

  prevStage: () => {
    const { activeStage } = get();
    const idx = STAGE_ORDER.indexOf(activeStage);
    const prev = STAGE_ORDER[(idx - 1 + STAGE_ORDER.length) % STAGE_ORDER.length];
    get().setActiveStage(prev);
  },

  setSelectedTokenIndex: (idx: number) =>
    set((s) => ({
      selectedTokenIndex: idx,
      embeddingLookupAnim: s.embeddingLookupAnim + 1,
      ffnAnimTrigger: s.ffnAnimTrigger + 1,
    })),
  setHoveredTokenIndex: (idx: number | null) => set({ hoveredTokenIndex: idx }),
  setSelectedLayer: (layer: number) =>
    set({ selectedLayer: Math.max(0, Math.min(11, layer)), selectedHeadPresetId: null }),
  setSelectedHead: (head: number) =>
    set({ selectedHead: Math.max(0, Math.min(11, head)), selectedHeadPresetId: null }),
  jumpToHead: (layer: number, head: number, tokenIdx?: number, presetId?: string) =>
    set((s) => ({
      selectedLayer: layer,
      selectedHead: head,
      selectedTokenIndex: tokenIdx !== undefined ? tokenIdx : s.selectedTokenIndex,
      selectedHeadPresetId: presetId ?? null,
    })),
  setShowCausalMask: (show: boolean) => set({ showCausalMask: show }),
  setPosBlend: (blend: number) => set({ posBlend: Math.max(0, Math.min(1, blend)) }),
  replayFfnCycle: () => set((s) => ({ ffnAnimTrigger: s.ffnAnimTrigger + 1 })),
  setFfnResidualBlend: (blend: number) =>
    set({ ffnResidualBlend: Math.max(0, Math.min(1, blend)) }),
  setLogitsViewMode: (mode: 'logits' | 'softmax') => set({ logitsViewMode: mode }),
  setTemperature: (temp: number) => set({ temperature: temp }),
  setTopK: (k: number) => set({ topK: k }),
  setTopP: (p: number) => set({ topP: p }),
  triggerSampleSpin: (pickedTokenId: number) =>
    set((s) => ({
      sampledTokenId: pickedTokenId,
      isRouletteSpinning: false,
      rouletteTargetId: null,
      samplingSpinCounter: s.samplingSpinCounter + 1,
    })),
  startRouletteSpin: (pickedTokenId: number) =>
    set((s) => ({
      isRouletteSpinning: true,
      rouletteTargetId: pickedTokenId,
      samplingSpinCounter: s.samplingSpinCounter + 1,
    })),
  finishRouletteSpin: (pickedTokenId: number) =>
    set({
      sampledTokenId: pickedTokenId,
      isRouletteSpinning: false,
      rouletteTargetId: null,
    }),
  replayTokenizerSplit: () => set((s) => ({ tokenizerSplitAnim: s.tokenizerSplitAnim + 1 })),
  replayEmbeddingLookup: () => set((s) => ({ embeddingLookupAnim: s.embeddingLookupAnim + 1 })),
  replayLogitsEntrance: () => set((s) => ({ logitsAnimTrigger: s.logitsAnimTrigger + 1 })),
  setIsAutoLooping: (looping: boolean) => set({ isAutoLooping: looping }),
  setPanelCollapsed: (collapsed: boolean) => set({ panelCollapsed: collapsed }),
  setMobileSheetSnap: (snap: MobileSheetSnap) => set({ mobileSheetSnap: snap }),
  setMobileFocusSelectedToken: (focus: boolean) => set({ mobileFocusSelectedToken: focus }),
  setMobileOneFingerMode: (mode: MobileOneFingerMode) => set({ mobileOneFingerMode: mode }),
  setMobileHudHidden: (hidden: boolean) => set({ mobileHudHidden: hidden }),
  setMobileTokensExpanded: (expanded: boolean) => set({ mobileTokensExpanded: expanded }),

  getCurrentStep: () => {
    const { promptBundle, stepIndex } = get();
    if (!promptBundle) return null;
    return promptBundle.steps[stepIndex] ?? null;
  },
}));
