#!/usr/bin/env python3
"""
Offline Modern LLM Activation Extractor for Inside LLM 3D.
Extracts real pre-RoPE and post-RoPE Q/K activations and unrotated V activations
from Qwen/Qwen2.5-0.5B (RoPE + GQA + RMSNorm + SwiGLU) into a compact static JSON
for Chapter 2.1 (and future modern LLM chapters).

Usage:
  uv run --python 3.12 --with torch --with transformers --with numpy scripts/extract_modern.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(1)

MODEL_ID = "Qwen/Qwen2.5-0.5B"
PROMPT_TEXT = "The cat sat on the mat while the cat watched"
SELECTED_LAYERS = [0, 6, 12, 23]
SELECTED_Q_HEADS = [0, 7]  # Head 0 -> KV head 0; Head 7 -> KV head 1 (14Q / 2KV = 7:1 GQA)


def round_nested(tensor: torch.Tensor, decimals: int = 4) -> list[Any]:
    return np.round(tensor.detach().cpu().float().numpy(), decimals).tolist()


def apply_rotary_half_split(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Exact HuggingFace Qwen2/Llama half-split RoPE: pairs (i, i + d_head/2)."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    rotated = torch.cat((-x2, x1), dim=-1)
    return (x * cos) + (rotated * sin)


def main() -> None:
    print(f"Loading {MODEL_ID}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32)
    model.eval()

    cfg = model.config
    d_model = int(cfg.hidden_size)
    n_layers = int(cfg.num_hidden_layers)
    n_q_heads = int(cfg.num_attention_heads)
    n_kv_heads = int(cfg.num_key_value_heads)
    d_head = d_model // n_q_heads
    group_size = n_q_heads // n_kv_heads
    rope_theta = float(getattr(cfg, "rope_theta", 1_000_000.0))

    inputs = tokenizer(PROMPT_TEXT, return_tensors="pt")
    input_ids = inputs["input_ids"]  # [1, seq_len]
    seq_len = int(input_ids.shape[1])

    tokens = []
    for idx, tid in enumerate(input_ids[0].tolist()):
        text = tokenizer.decode([tid])
        visible = text.replace(" ", "␣").replace("\n", "↵")
        tokens.append(
            {
                "index": idx,
                "tokenId": int(tid),
                "text": text,
                "visibleToken": visible,
            }
        )

    # Capture layer inputs (after input_layernorm) via forward hooks on self_attn
    captured: dict[int, dict[str, torch.Tensor]] = {}

    def make_hook(layer_idx: int):
        def hook(module, args, kwargs):
            hidden_states = kwargs.get("hidden_states", args[0] if args else None)
            position_embeddings = kwargs.get("position_embeddings", None)
            if hidden_states is None:
                return
            with torch.no_grad():
                bsz, q_len, _ = hidden_states.shape
                q = module.q_proj(hidden_states).view(bsz, q_len, n_q_heads, d_head).transpose(1, 2)
                k = module.k_proj(hidden_states).view(bsz, q_len, n_kv_heads, d_head).transpose(1, 2)
                v = module.v_proj(hidden_states).view(bsz, q_len, n_kv_heads, d_head).transpose(1, 2)

                if position_embeddings is not None:
                    cos, sin = position_embeddings
                else:
                    pos_ids = torch.arange(q_len, device=hidden_states.device).unsqueeze(0)
                    inv_freq = 1.0 / (
                        rope_theta ** (torch.arange(0, d_head, 2, dtype=torch.float32) / d_head)
                    )
                    freqs = torch.einsum("bi,j->bij", pos_ids.float(), inv_freq)
                    emb = torch.cat((freqs, freqs), dim=-1)
                    cos, sin = emb.cos(), emb.sin()

                cos_u = cos.unsqueeze(1)  # [1, 1, seq_len, d_head]
                sin_u = sin.unsqueeze(1)
                q_rot = apply_rotary_half_split(q, cos_u, sin_u)
                k_rot = apply_rotary_half_split(k, cos_u, sin_u)

                captured[layer_idx] = {
                    "q_pre": q[0],       # [n_q_heads, seq_len, d_head]
                    "q_post": q_rot[0],
                    "k_pre": k[0],       # [n_kv_heads, seq_len, d_head]
                    "k_post": k_rot[0],
                    "v": v[0],           # [n_kv_heads, seq_len, d_head]
                }

        return hook

    handles = []
    for layer_idx in SELECTED_LAYERS:
        attn = model.model.layers[layer_idx].self_attn
        handles.append(attn.register_forward_pre_hook(make_hook(layer_idx), with_kwargs=True))

    with torch.no_grad():
        model(**inputs)

    for h in handles:
        h.remove()

    layers_out = []
    for layer_idx in SELECTED_LAYERS:
        data = captured[layer_idx]
        heads_out = []
        for qh in SELECTED_Q_HEADS:
            kvh = qh // group_size
            heads_out.append(
                {
                    "qHead": qh,
                    "kvHead": kvh,
                    "qBeforeRope": round_nested(data["q_pre"][qh]),
                    "qAfterRope": round_nested(data["q_post"][qh]),
                    "kBeforeRope": round_nested(data["k_pre"][kvh]),
                    "kAfterRope": round_nested(data["k_post"][kvh]),
                    "v": round_nested(data["v"][kvh]),
                }
            )
        layers_out.append({"layer": layer_idx, "heads": heads_out})

    payload = {
        "model": {
            "name": MODEL_ID,
            "dModel": d_model,
            "nLayers": n_layers,
            "nQueryHeads": n_q_heads,
            "nKvHeads": n_kv_heads,
            "dHead": d_head,
            "ropeTheta": rope_theta,
            "ropePairing": "half-split",
        },
        "prompt": PROMPT_TEXT,
        "seqLen": seq_len,
        "tokens": tokens,
        "layers": layers_out,
    }

    out_path = Path("public/data/modern/qwen25-rope.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))

    size_kb = out_path.stat().st_size / 1024
    print(f"Saved {out_path} ({size_kb:.1f} KB, seqLen={seq_len}, layers={SELECTED_LAYERS})")


if __name__ == "__main__":
    main()
