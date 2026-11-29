# Inside LLM 3D — The Evolution of Large Language Models

*From GPT-2 to Modern LLMs — See what changed. Understand why.*

An interactive 3D educational web platform powered by **React Three Fiber (Three.js)**, **real precomputed GPT-2 Small (124M) & Qwen2.5-0.5B activations**, and **verified architecture simulations** that walks step-by-step through how classic 2019 Transformers evolved into modern frontier LLMs (Llama 3, Qwen2.5, Mistral, Mixtral, DeepSeek).

**Live Demo:** [https://jiminelee.github.io/inside-llm-3d/](https://jiminelee.github.io/inside-llm-3d/)

![Inside LLM 3D — From GPT-2 to Modern LLMs](public/og-image.jpg)

## Interactive Curriculum (Parts I–VI)

- **Part I · The Foundation (`#/part-1/gpt2`)**
  - **GPT-2 Small (124M) 3D Forward Pass**: Full 8-stage interactive 3D Transformer visualizer (Tokenizer → Word Embedding → Positional Embedding → Self-Attention → FFN & Residual → Logits & Softmax → Sampling → Autoregressive Loop) powered by real precomputed activations.
- **Part II · Beyond the Context Limit**
  - **2.1 Learned Absolute PE vs. RoPE (`#/part-2/rope`)**: Real GPT-2 vs. Qwen2.5-0.5B Q/K rotations, 2D rotary plane explorer, and relative-offset dot-product invariance.
  - **2.2 Full Attention vs. Sliding Window Attention (`#/part-2/swa`)**: Causal attention mask explorer, multi-layer `L × W` receptive field growth, and hybrid local/global patterns.
- **Part III · Rethinking Attention**
  - **3.1 MHA vs. MQA vs. GQA (`#/part-3/gqa`)**: Interactive 3D KV head grouping, decode bandwidth & KV cache footprint comparison, and composability with Sliding Window Attention.
- **Part IV · Inside the Transformer Block**
  - **4.1 LayerNorm vs. RMSNorm (`#/part-4/rmsnorm`)**: Re-centering vs. pure RMS scaling, activation distribution shift, and memory-pass overhead.
  - **4.2 GELU FFN vs. SwiGLU FFN (`#/part-4/swiglu`)**: 2-matrix vs. 3-matrix gated FFN, live SiLU/SwiGLU gating curves, and parameter-matched hidden widths.
  - **4.3 Dense FFN vs. Mixture of Experts (`#/part-4/moe`)**: Top-K Softmax router, sparse expert activation in 3D, and Total vs. Active parameter scaling.
- **Part V · Faster Inference**
  - **5.1 With vs. Without KV Cache (`#/part-5/kv-cache`)**: Live step-by-step recomputation pulse vs. frozen KV cache vault, O(N²) → O(N) FLOPs savings, and exact logit equivalence.
  - **5.2 Standard vs. Speculative Decoding (`#/part-5/speculative`)**: 3-phase animated Draft → 1-Pass Parallel Target Verify → Verdict & Target replacement, plus Target pass reduction vs. wall-clock speedup.
- **Part VI · Putting It All Together**
  - **6.1 Modern LLM Architecture in 3D (`#/part-6/modern-llm`)**: Interactive 8-stage 3D Modern Sparse MoE pipeline (BPE → Token Embedding → Pre-RMSNorm → RoPE + GQA + KV Cache → Sparse SwiGLU MoE → Speculative Decoding Burst) with stage-by-stage GPT-2 diffs and a verified landmark model comparison table (GPT-2 through Qwen3, Llama 4, DeepSeek-V3.2, and Gemma 4).

## Quick Start

```bash
# Install dependencies (once)
npm install

# Start the local dev server (http://localhost:5173)
npm run dev

# Run unit tests (Vitest)
npm test

# Build for production (GitHub Pages base path)
VITE_BASE_PATH=/inside-llm-3d/ npm run build
```

## Re-extracting Real Model Activations

```bash
# Re-extract GPT-2 Small activations (scripts/extract_gpt2.py)
npm run extract

# Re-extract Qwen2.5-0.5B RoPE activations (scripts/extract_modern.py)
npm run extract:modern
```

## License

MIT License — see [LICENSE](./LICENSE) for details.
