export type StageId =
  | 'overview'
  | 'tokenizer'
  | 'word-embedding'
  | 'pos-embedding'
  | 'self-attention'
  | 'ffn'
  | 'logits-softmax'
  | 'sampling'
  | 'autoregressive';

export interface ModelInfo {
  name: string;
  vocabSize: number;
  dModel: number;
  nLayers: number;
  nHeads: number;
  dHead: number;
  dFf: number;
}

export interface ManifestPromptItem {
  id: string;
  title: string;
  subtitle: string;
  learningGoal: string;
  initialText: string;
  finalText: string;
  generatedTokens: string[];
  stepCount: number;
  highlightLayer: number;
  highlightHead: number;
  defaultTemperature: number;
  defaultTopK: number;
  file: string;
}

export interface ManifestData {
  model: ModelInfo;
  prompts: ManifestPromptItem[];
}

export interface TokenMeta {
  index: number;
  tokenId: number;
  rawToken: string;
  displayToken: string;
  visibleToken: string;
  hasLeadingSpace: boolean;
  byteLength: number;
  isGenerated: boolean;
  generatedAtStep: number;
}

export interface SemanticNeighbor {
  tokenId: number;
  word: string;
  rawToken: string;
  similarity: number;
  pca3d: [number, number, number];
}

export interface EmbeddingTokenData {
  index: number;
  wordSlice: number[];
  posSlice: number[];
  combinedSlice: number[];
  wordNorm: number;
  posNorm: number;
  combinedNorm: number;
  pcaWord3d: [number, number, number];
  pcaCombined3d: [number, number, number];
  neighbors: SemanticNeighbor[];
}

export interface TopNeuronInfo {
  neuronIdx: number;
  preGelu: number;
  postGelu: number;
}

export interface FfnTokenData {
  preGeluSample: number[];
  postGeluSample: number[];
  activeRatio: number;
  maxActivation: number;
  topNeurons: TopNeuronInfo[];
  ffnDeltaSlice: number[];
}

export interface LogitLensItem {
  tokenId: number;
  displayToken: string;
  visibleToken: string;
  prob: number;
}

export interface LayerData {
  layer: number;
  residPreNorms: number[];
  attnOutNorms: number[];
  ffnOutNorms: number[];
  residPostNorms: number[];
  residPostSlice: number[][];
  residPca3d: [number, number, number][];
  attnWeights: number[][][];
  qkScaled: number[][][];
  qSlice: number[][][];
  kSlice: number[][][];
  vSlice: number[][][];
  ffnTokens: FfnTokenData[];
  logitLensTop: LogitLensItem[];
}

export interface NotableHead {
  id: string;
  layer: number;
  head: number;
  label: string;
  desc: string;
  fromIdx: number;
  toIdx: number;
  weight: number;
}

export interface TopCandidate {
  rank: number;
  tokenId: number;
  rawToken: string;
  displayToken: string;
  visibleToken: string;
  hasLeadingSpace: boolean;
  rawLogit: number;
  relativeLogit: number;
  baseProb: number;
}

export interface ChosenTokenInfo {
  tokenId: number;
  rawToken: string;
  displayToken: string;
  visibleToken: string;
  rank: number;
  rawLogit: number;
  relativeLogit: number;
  baseProb: number;
  nextText: string;
}

export interface GenerationStepData {
  stepIndex: number;
  inputText: string;
  seqLen: number;
  initialPromptLen: number;
  tokens: TokenMeta[];
  embeddings: EmbeddingTokenData[];
  layers: LayerData[];
  notableHeads: NotableHead[];
  finalHiddenSlice: number[];
  topCandidates: TopCandidate[];
  topCandidatesProbMass: number;
  chosenToken: ChosenTokenInfo;
}

export interface PromptBundle {
  id: string;
  title: string;
  subtitle: string;
  learningGoal: string;
  initialText: string;
  finalText: string;
  generatedTokens: string[];
  samplingMode: 'greedy' | 'sampled';
  defaultTemperature: number;
  defaultTopK: number;
  highlightLayer: number;
  highlightHead: number;
  modelInfo: ModelInfo;
  steps: GenerationStepData[];
}
