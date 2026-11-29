#!/usr/bin/env python3
"""
Offline GPT-2 Activation Extractor for Transformer 3D Interactive Visualizer.
Extracts real tokenizations, embeddings, 3D PCA projections, semantic neighbors,
12x12 multi-head Q/K/V slices, pre-mask QK scores, causal attention weights,
FFN pre/post-GELU activations, Logit Lens progressions, and Top-30 logits
across multiple autoregressive generation steps.
"""

from __future__ import annotations

import faulthandler
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import GPT2LMHeadModel, GPT2Tokenizer

faulthandler.enable()
torch.set_num_threads(1)


PROMPTS: list[dict[str, Any]] = [
    {
        "id": "pronoun-resolution",
        "title": "Subwords & Pronouns",
        "subtitle": "How BPE splits compound words and Self-Attention resolves 'it'",
        "text": "The tiny grasshopper couldn't escape the birdhouse because it",
        "steps": 4,
        "samplingMode": "greedy",
        "highlightLayer": 4,
        "highlightHead": 3,
        "learningGoal": "Watch 'grasshopper' (3 pieces), 'couldn\\'t' (2), and 'birdhouse' (2) split in Step 01, then see how 'it' resolves back to the tiny grasshopper to generate 'was too small.'",
    },
    {
        "id": "fact-recall",
        "title": "Fact Recall",
        "subtitle": "How factual knowledge ('Paris') surfaces across late FFN layers",
        "text": "The Eiffel Tower is located in the city of",
        "steps": 5,
        "samplingMode": "greedy",
        "highlightLayer": 10,
        "highlightHead": 0,
        "learningGoal": "Notice how early layers only guess generic grammar ('the'), while late Attention + FFN layers surface 'Paris' as the #1 prediction.",
    },
    {
        "id": "creative-story",
        "title": "Creative Sampling",
        "subtitle": "How Temperature, Top-K, and Top-P shape open-ended storytelling",
        "text": "Once upon a time, there was a little",
        "steps": 5,
        "samplingMode": "sampled",
        "temperature": 0.85,
        "topK": 12,
        "seed": 42,
        "highlightLayer": 5,
        "highlightHead": 1,
        "learningGoal": "In an open-ended prompt with many plausible continuations ('girl', 'boy', 'house', 'bird'), drag Temperature in Step 07 to flatten or sharpen the probability towers.",
    },
    {
        "id": "pattern-induction",
        "title": "Pattern Induction",
        "subtitle": "How induction heads spot sequential patterns to continue counting",
        "text": "1, 2, 3, 4,",
        "steps": 4,
        "samplingMode": "greedy",
        "highlightLayer": 7,
        "highlightHead": 10,
        "learningGoal": "See how the model alternates between numbers and commas across autoregressive steps to reliably continue '5', ',', '6', ','.",
    },
]

EMB_SLICE_DIM = 32
RESID_SLICE_DIM = 24
QKV_SLICE_DIM = 8
FFN_SAMPLE_DIM = 32
TOP_LOGITS_K = 30


def round_list(arr: np.ndarray | list[float], decimals: int = 4) -> list[Any]:
    return np.round(np.asarray(arr, dtype=np.float64), decimals).tolist()


def clean_gpt2_token(raw_tok: str) -> tuple[str, str, bool]:
    """Return (display_token_with_space, visible_label, has_leading_space)."""
    has_space = raw_tok.startswith("Ġ")
    replaced = raw_tok.replace("Ġ", " ").replace("Ċ", "\\n")
    visible = raw_tok.replace("Ġ", "␣").replace("Ċ", "↵")
    return replaced, visible, has_space


def compute_pca_basis_torch(matrix: torch.Tensor, n_components: int = 3) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute PCA mean and projection basis (D, n_components) via torch.pca_lowrank."""
    mean = matrix.mean(dim=0, keepdim=True)
    centered = matrix - mean
    _, _, v = torch.pca_lowrank(centered, q=max(6, n_components + 2), center=False)
    basis = v[:, :n_components].contiguous()  # (D, 3)
    return mean.squeeze(0), basis


def project_pca_torch(vecs: torch.Tensor, mean: torch.Tensor, basis: torch.Tensor, scale: float = 1.0) -> np.ndarray:
    centered = vecs - mean.unsqueeze(0)
    # Elementwise sum avoids CPU BLAS SGEMM/SGEMV SIGBUS on macOS ARM64 SME
    proj = (centered.unsqueeze(-1) * basis.unsqueeze(0)).sum(dim=1) * scale
    return proj.detach().cpu().numpy()


def load_local_gpt2() -> tuple[GPT2Tokenizer, GPT2LMHeadModel]:
    print("Loading GPT-2 model & tokenizer from cache (local_files_only=True first)...")
    try:
        tokenizer = GPT2Tokenizer.from_pretrained("gpt2", local_files_only=True)
        model = GPT2LMHeadModel.from_pretrained("gpt2", local_files_only=True)
    except Exception:
        print("Local cache incomplete, falling back to standard load...")
        tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
        model = GPT2LMHeadModel.from_pretrained("gpt2")
    model.eval()
    if torch.backends.mps.is_available():
        print("Moving GPT-2 model to Apple Silicon MPS device...")
        model = model.to("mps")
    return tokenizer, model


@torch.no_grad()
def build_vocab_pca_and_norms(
    model: GPT2LMHeadModel, tokenizer: GPT2Tokenizer
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[int]]:
    """
    Precompute normalized word embeddings for clean single-word tokens so semantic
    neighbor lookup is fast and meaningful (filtering out noisy punctuation/control tokens).
    """
    wte = model.transformer.wte.weight.detach().float().cpu().clone()  # (50257, 768)
    candidate_ids: list[int] = []
    for tid in range(wte.shape[0]):
        raw = tokenizer.convert_ids_to_tokens(tid)
        if raw is None:
            continue
        clean = raw.lstrip("Ġ")
        if len(clean) >= 2 and clean.isalpha():
            candidate_ids.append(tid)

    cand_tensor = torch.tensor(candidate_ids, dtype=torch.long)
    sub_wte = wte[cand_tensor[:6000]]
    pca_mean, pca_basis = compute_pca_basis_torch(sub_wte, n_components=3)
    wte_normed = F.normalize(wte, p=2, dim=-1)
    return wte, wte_normed, pca_mean, pca_basis, candidate_ids


@torch.no_grad()
def get_semantic_neighbors(
    token_id: int,
    wte: torch.Tensor,
    wte_normed: torch.Tensor,
    cand_normed: torch.Tensor,
    candidate_ids: list[int],
    tokenizer: GPT2Tokenizer,
    pca_mean: torch.Tensor,
    pca_basis: torch.Tensor,
    top_k: int = 6,
) -> list[dict[str, Any]]:
    vec = wte_normed[token_id]  # (768,)
    sims = (cand_normed * vec.unsqueeze(0)).sum(dim=-1)  # elementwise dot product avoids BLAS SIGBUS
    top_vals, top_idx = torch.topk(sims, k=top_k + 6)
    neighbors: list[dict[str, Any]] = []
    raw_self = tokenizer.convert_ids_to_tokens(token_id) or ""
    self_clean = raw_self.lstrip("Ġ").lower()
    for sim_val, idx in zip(top_vals.tolist(), top_idx.tolist()):
        cid = candidate_ids[int(idx)]
        if cid == token_id:
            continue
        raw = tokenizer.convert_ids_to_tokens(cid) or ""
        disp, vis, _ = clean_gpt2_token(raw)
        if disp.strip().lower() == self_clean and len(neighbors) >= 1:
            continue
        p3d = project_pca_torch(wte[cid : cid + 1], pca_mean, pca_basis, scale=0.35)[0]
        neighbors.append(
            {
                "tokenId": int(cid),
                "word": disp.strip(),
                "rawToken": vis,
                "similarity": round(float(sim_val), 4),
                "pca3d": round_list(p3d, 3),
            }
        )
        if len(neighbors) >= top_k:
            break
    return neighbors


def detect_notable_heads(
    attn_all_layers: np.ndarray, tokens_meta: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """
    Automatically find 3 guaranteed-distinct (layer, head) pairs:
    1) Long-range semantic link from the last token (distance >= 2, non-sink)
    2) Strongest previous-token head (diagonal offset -1)
    3) Broad sentence-integration head (highest attention entropy)
    """
    n_layers, n_heads, seq_len, _ = attn_all_layers.shape
    notable: list[dict[str, Any]] = []
    used_heads: set[tuple[int, int]] = set()

    # 1. Best long-range semantic link from the last token (exclude self AND immediate prev token seq_len-2)
    best_sem = (-1.0, 0, 0, 0)
    upper_src = seq_len - 2 if seq_len >= 4 else seq_len - 1
    for l in range(2, n_layers):
        for h in range(n_heads):
            row = attn_all_layers[l, h, seq_len - 1]
            # Penalize pure first-token sink heads so genuine mid-sentence semantic heads win
            non_sink_mass = 1.0 - float(row[0])
            for src in range(1, max(2, upper_src)):
                tok_str = tokens_meta[src]["displayToken"].strip()
                is_word = any(ch.isalnum() for ch in tok_str)
                bonus = (1.35 if len(tok_str) >= 3 else 1.0) * (1.25 if is_word else 0.55)
                score = float(row[src]) * bonus * (0.5 + 0.5 * non_sink_mass)
                if score > best_sem[0]:
                    best_sem = (score, l, h, src)

    if best_sem[0] > 0:
        _, l, h, src = best_sem
        used_heads.add((int(l), int(h)))
        w = float(attn_all_layers[l, h, seq_len - 1, src])
        src_label = tokens_meta[src]["displayToken"].strip() or tokens_meta[src]["visibleToken"]
        last_label = tokens_meta[-1]["displayToken"].strip() or tokens_meta[-1]["visibleToken"]
        notable.append(
            {
                "id": "semantic-link",
                "layer": int(l),
                "head": int(h),
                "label": f"Long-Range Context Head (L{l}·H{h})",
                "desc": f"Final token '{last_label}' directs {w*100:.1f}% of its attention back to '{src_label}' (slot #{src}).",
                "fromIdx": int(seq_len - 1),
                "toIdx": int(src),
                "weight": round(w, 4),
            }
        )

    # 2. Previous-token head (strictly distinct from semantic-link)
    if seq_len >= 3:
        best_prev = (-1.0, 0, 0)
        for l in range(n_layers):
            for h in range(n_heads):
                if (l, h) in used_heads:
                    continue
                diag_vals = [attn_all_layers[l, h, i, i - 1] for i in range(1, seq_len)]
                avg_prev = float(np.mean(diag_vals))
                if avg_prev > best_prev[0]:
                    best_prev = (avg_prev, l, h)
        avg_w, l, h = best_prev
        used_heads.add((int(l), int(h)))
        notable.append(
            {
                "id": "prev-token",
                "layer": int(l),
                "head": int(h),
                "label": f"Previous-Token Head (L{l}·H{h})",
                "desc": f"Attends an average of {avg_w*100:.1f}% to the immediately preceding token (i−1) to track local word order.",
                "fromIdx": int(seq_len - 1),
                "toIdx": int(seq_len - 2),
                "weight": round(avg_w, 4),
            }
        )

    # 3. Broad context head (strictly distinct from previous two)
    best_broad = (-1.0, 0, 0)
    for l in range(1, n_layers):
        for h in range(n_heads):
            if (l, h) in used_heads:
                continue
            row = attn_all_layers[l, h, seq_len - 1]
            ent = -float(np.sum(row * np.log(np.clip(row, 1e-8, 1.0))))
            if ent > best_broad[0]:
                best_broad = (ent, l, h)
    _, l, h = best_broad
    used_heads.add((int(l), int(h)))
    notable.append(
        {
            "id": "broad-context",
            "layer": int(l),
            "head": int(h),
            "label": f"Sentence-Wide Mixer Head (L{l}·H{h})",
            "desc": "Spreads attention broadly across the whole prompt instead of locking onto a single token.",
            "fromIdx": int(seq_len - 1),
            "toIdx": 0,
            "weight": round(float(np.max(attn_all_layers[l, h, seq_len - 1])), 4),
        }
    )

    return notable


@torch.no_grad()
def extract_single_step(
    input_ids: list[int],
    initial_len: int,
    step_idx: int,
    model: GPT2LMHeadModel,
    tokenizer: GPT2Tokenizer,
    wte_t: torch.Tensor,
    wte_normed: torch.Tensor,
    cand_normed: torch.Tensor,
    pca_mean: torch.Tensor,
    pca_basis: torch.Tensor,
    candidate_ids: list[int],
    neighbor_cache: dict[int, list[dict[str, Any]]],
    prompt_cfg: dict[str, Any],
) -> tuple[dict[str, Any], int]:
    """Run one forward pass with full manual inspection of GPT-2 internals."""
    seq_len = len(input_ids)
    device = next(model.parameters()).device
    ids_tensor = torch.tensor([input_ids], dtype=torch.long, device=device)
    pos_ids = torch.arange(0, seq_len, dtype=torch.long, device=device).unsqueeze(0)

    # Stride indices for consistent channel slices
    emb_idx = np.linspace(0, 767, EMB_SLICE_DIM, dtype=int)
    resid_idx = np.linspace(0, 767, RESID_SLICE_DIM, dtype=int)
    qkv_idx = np.linspace(0, 63, QKV_SLICE_DIM, dtype=int)
    ffn_idx = np.linspace(0, 3071, FFN_SAMPLE_DIM, dtype=int)

    # 1. Tokens metadata
    tokens_meta: list[dict[str, Any]] = []
    for pos, tid in enumerate(input_ids):
        raw_tok = tokenizer.convert_ids_to_tokens(tid) or ""
        disp_tok, vis_tok, has_space = clean_gpt2_token(raw_tok)
        if tid not in neighbor_cache:
            neighbor_cache[tid] = get_semantic_neighbors(
                tid, wte_t, wte_normed, cand_normed, candidate_ids, tokenizer, pca_mean, pca_basis
            )
        tokens_meta.append(
            {
                "index": pos,
                "tokenId": int(tid),
                "rawToken": raw_tok,
                "displayToken": disp_tok,
                "visibleToken": vis_tok,
                "hasLeadingSpace": has_space,
                "byteLength": len(disp_tok.encode("utf-8")),
                "isGenerated": pos >= initial_len,
                "generatedAtStep": (pos - initial_len + 1) if pos >= initial_len else 0,
            }
        )

    # 2. Embeddings (Word + Positional)
    word_emb_t = model.transformer.wte(ids_tensor)[0].float()  # (seq_len, 768)
    pos_emb_t = model.transformer.wpe(pos_ids)[0].float()  # (seq_len, 768)
    hidden = word_emb_t + pos_emb_t  # (seq_len, 768)

    word_emb_np = word_emb_t.cpu().numpy()
    pos_emb_np = pos_emb_t.cpu().numpy()
    comb_emb_np = hidden.cpu().numpy()

    pca_word = project_pca_torch(word_emb_t.cpu(), pca_mean, pca_basis, scale=0.35)
    pca_comb = project_pca_torch(hidden.cpu(), pca_mean, pca_basis, scale=0.35)

    embeddings_data: list[dict[str, Any]] = []
    for pos, tid in enumerate(input_ids):
        embeddings_data.append(
            {
                "index": pos,
                "wordSlice": round_list(word_emb_np[pos, emb_idx], 4),
                "posSlice": round_list(pos_emb_np[pos, emb_idx], 4),
                "combinedSlice": round_list(comb_emb_np[pos, emb_idx], 4),
                "wordNorm": round(float(np.linalg.norm(word_emb_np[pos])), 3),
                "posNorm": round(float(np.linalg.norm(pos_emb_np[pos])), 3),
                "combinedNorm": round(float(np.linalg.norm(comb_emb_np[pos])), 3),
                "pcaWord3d": round_list(pca_word[pos], 3),
                "pcaCombined3d": round_list(pca_comb[pos], 3),
                "neighbors": neighbor_cache[tid],
            }
        )

    # 3. Step through all 12 GPT-2 Transformer blocks explicitly
    layers_data: list[dict[str, Any]] = []
    attn_all_layers = np.zeros((12, 12, seq_len, seq_len), dtype=np.float32)

    causal_mask = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=device))

    for layer_idx, block in enumerate(model.transformer.h):
        resid_pre = hidden  # (seq_len, 768)
        ln1_out = block.ln_1(resid_pre)

        # GPT-2 Conv1D c_attn projects 768 -> 2304 (Q, K, V concatenated)
        qkv = block.attn.c_attn(ln1_out)  # (seq_len, 2304)
        q, k, v = qkv.split(768, dim=-1)

        # Reshape to (12, seq_len, 64)
        q_heads = q.view(seq_len, 12, 64).permute(1, 0, 2)
        k_heads = k.view(seq_len, 12, 64).permute(1, 0, 2)
        v_heads = v.view(seq_len, 12, 64).permute(1, 0, 2)

        scale_factor = 1.0 / math.sqrt(64.0)
        qk_scaled = torch.matmul(q_heads, k_heads.transpose(-1, -2)) * scale_factor  # (12, S, S)

        qk_masked = qk_scaled.masked_fill(~causal_mask.unsqueeze(0), -1e9)
        attn_weights = F.softmax(qk_masked, dim=-1)  # (12, S, S)
        attn_all_layers[layer_idx] = attn_weights.cpu().numpy()

        attn_head_out = torch.matmul(attn_weights, v_heads)  # (12, S, 64)
        attn_merged = attn_head_out.permute(1, 0, 2).contiguous().view(seq_len, 768)
        attn_out = block.attn.c_proj(attn_merged)  # (seq_len, 768)

        resid_mid = resid_pre + attn_out

        # MLP (768 -> 3072 -> 768)
        ln2_out = block.ln_2(resid_mid)
        fc_pre_gelu = block.mlp.c_fc(ln2_out)  # (seq_len, 3072)
        fc_post_gelu = block.mlp.act(fc_pre_gelu)  # (seq_len, 3072)
        ffn_out = block.mlp.c_proj(fc_post_gelu)  # (seq_len, 768)

        resid_post = resid_mid + ffn_out
        hidden = resid_post

        # Logit Lens on last token after this layer
        ln_f_lens = model.transformer.ln_f(resid_post[-1:])
        lens_logits = model.lm_head(ln_f_lens)[0]
        lens_probs = F.softmax(lens_logits, dim=-1)
        top_lens_probs, top_lens_ids = torch.topk(lens_probs, k=4)
        logit_lens_top: list[dict[str, Any]] = []
        for p_val, tid_val in zip(top_lens_probs.tolist(), top_lens_ids.tolist()):
            raw_t = tokenizer.convert_ids_to_tokens(int(tid_val))
            disp_t, vis_t, _ = clean_gpt2_token(raw_t)
            logit_lens_top.append(
                {
                    "tokenId": int(tid_val),
                    "displayToken": disp_t,
                    "visibleToken": vis_t,
                    "prob": round(float(p_val), 4),
                }
            )

        # FFN per-token summary
        pre_gelu_np = fc_pre_gelu.cpu().numpy()
        post_gelu_np = fc_post_gelu.cpu().numpy()
        ffn_out_np = ffn_out.cpu().numpy()

        ffn_tokens: list[dict[str, Any]] = []
        for pos in range(seq_len):
            abs_post = np.abs(post_gelu_np[pos])
            top_n_idx = np.argsort(-abs_post)[:6]
            active_ratio = float(np.mean(post_gelu_np[pos] > 0.05))
            ffn_tokens.append(
                {
                    "preGeluSample": round_list(pre_gelu_np[pos, ffn_idx], 3),
                    "postGeluSample": round_list(post_gelu_np[pos, ffn_idx], 3),
                    "activeRatio": round(active_ratio, 4),
                    "maxActivation": round(float(np.max(post_gelu_np[pos])), 3),
                    "topNeurons": [
                        {
                            "neuronIdx": int(ni),
                            "preGelu": round(float(pre_gelu_np[pos, ni]), 3),
                            "postGelu": round(float(post_gelu_np[pos, ni]), 3),
                        }
                        for ni in top_n_idx
                    ],
                    "ffnDeltaSlice": round_list(ffn_out_np[pos, resid_idx], 3),
                }
            )

        resid_post_np = resid_post.cpu().numpy()
        resid_pca = project_pca_torch(resid_post.cpu().float(), pca_mean, pca_basis, scale=0.08)

        layers_data.append(
            {
                "layer": layer_idx,
                "residPreNorms": round_list(torch.norm(resid_pre, dim=-1).cpu().numpy(), 3),
                "attnOutNorms": round_list(torch.norm(attn_out, dim=-1).cpu().numpy(), 3),
                "ffnOutNorms": round_list(torch.norm(ffn_out, dim=-1).cpu().numpy(), 3),
                "residPostNorms": round_list(torch.norm(resid_post, dim=-1).cpu().numpy(), 3),
                "residPostSlice": round_list(resid_post_np[:, resid_idx], 3),
                "residPca3d": round_list(resid_pca, 3),
                "attnWeights": round_list(attn_all_layers[layer_idx], 4),
                "qkScaled": round_list(qk_scaled.cpu().numpy(), 3),
                "qSlice": round_list(q_heads[:, :, qkv_idx].cpu().numpy(), 3),
                "kSlice": round_list(k_heads[:, :, qkv_idx].cpu().numpy(), 3),
                "vSlice": round_list(v_heads[:, :, qkv_idx].cpu().numpy(), 3),
                "ffnTokens": ffn_tokens,
                "logitLensTop": logit_lens_top,
            }
        )

    # 4. Final LayerNorm + Unembedding (Logits & Softmax on last token)
    final_normed = model.transformer.ln_f(hidden[-1:])  # (1, 768)
    final_logits = model.lm_head(final_normed)[0]  # (50257,)
    # Shift logits by subtracting mean of top logits or max for clean display, while keeping raw logits too!
    raw_logits_np = final_logits.cpu().numpy()
    # GPT-2 raw logits often sit around -80 to -110 due to tied embedding bias; also store centeredLogit = logit - max_logit + 8.0 for intuitive visualization alongside exact raw logit
    max_logit = float(np.max(raw_logits_np))
    base_probs = F.softmax(final_logits, dim=-1).cpu().numpy()

    top_indices = np.argsort(-raw_logits_np)[:TOP_LOGITS_K]
    top_candidates: list[dict[str, Any]] = []
    for rank, tid in enumerate(top_indices):
        raw_t = tokenizer.convert_ids_to_tokens(int(tid))
        disp_t, vis_t, has_space = clean_gpt2_token(raw_t)
        top_candidates.append(
            {
                "rank": rank + 1,
                "tokenId": int(tid),
                "rawToken": raw_t,
                "displayToken": disp_t,
                "visibleToken": vis_t,
                "hasLeadingSpace": has_space,
                "rawLogit": round(float(raw_logits_np[tid]), 3),
                "relativeLogit": round(float(raw_logits_np[tid] - max_logit + 10.0), 3),
                "baseProb": round(float(base_probs[tid]), 5),
            }
        )

    top_prob_sum = float(np.sum(base_probs[top_indices]))

    # Choose next token for autoregressive step
    if prompt_cfg.get("samplingMode") == "sampled":
        temp = float(prompt_cfg.get("temperature", 0.85))
        top_k = int(prompt_cfg.get("topK", 12))
        rng = np.random.default_rng(int(prompt_cfg.get("seed", 42)) + step_idx * 17)
        cand_ids = top_indices[:top_k]
        scaled = (raw_logits_np[cand_ids] - max_logit) / temp
        probs_k = np.exp(scaled) / np.sum(np.exp(scaled))
        # Avoid picking pure newline on creative story so sentence stays clean
        for idx_i, cid in enumerate(cand_ids):
            if "Ċ" in tokenizer.convert_ids_to_tokens(int(cid)):
                probs_k[idx_i] = 0.0
        probs_k = probs_k / np.sum(probs_k)
        chosen_id = int(rng.choice(cand_ids, p=probs_k))
    else:
        chosen_id = int(top_indices[0])

    chosen_raw = tokenizer.convert_ids_to_tokens(chosen_id)
    chosen_disp, chosen_vis, _ = clean_gpt2_token(chosen_raw)
    chosen_rank = next(
        (c["rank"] for c in top_candidates if c["tokenId"] == chosen_id), 1
    )

    notable_heads = detect_notable_heads(attn_all_layers, tokens_meta)

    step_payload: dict[str, Any] = {
        "stepIndex": step_idx,
        "inputText": tokenizer.decode(input_ids),
        "seqLen": seq_len,
        "initialPromptLen": initial_len,
        "tokens": tokens_meta,
        "embeddings": embeddings_data,
        "layers": layers_data,
        "notableHeads": notable_heads,
        "finalHiddenSlice": round_list(final_normed[0, emb_idx].cpu().numpy(), 4),
        "topCandidates": top_candidates,
        "topCandidatesProbMass": round(top_prob_sum, 4),
        "chosenToken": {
            "tokenId": chosen_id,
            "rawToken": chosen_raw,
            "displayToken": chosen_disp,
            "visibleToken": chosen_vis,
            "rank": chosen_rank,
            "rawLogit": round(float(raw_logits_np[chosen_id]), 3),
            "relativeLogit": round(float(raw_logits_np[chosen_id] - max_logit + 10.0), 3),
            "baseProb": round(float(base_probs[chosen_id]), 5),
            "nextText": tokenizer.decode(input_ids + [chosen_id]),
        },
    }

    return step_payload, chosen_id


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    out_dir = root / "public" / "data"
    prompts_dir = out_dir / "prompts"
    prompts_dir.mkdir(parents=True, exist_ok=True)

    tokenizer, model = load_local_gpt2()
    wte_t, wte_normed, pca_mean, pca_basis, candidate_ids = build_vocab_pca_and_norms(
        model, tokenizer
    )
    cand_normed = wte_normed[torch.tensor(candidate_ids, dtype=torch.long)].contiguous()
    neighbor_cache: dict[int, list[dict[str, Any]]] = {}

    manifest_prompts: list[dict[str, Any]] = []

    for cfg in PROMPTS:
        pid = cfg["id"]
        print(f"\n=== Extracting prompt: {pid} ({cfg['text']!r}) ===")
        init_ids = tokenizer.encode(cfg["text"])
        curr_ids = list(init_ids)
        initial_len = len(init_ids)
        steps_list: list[dict[str, Any]] = []

        for step_idx in range(cfg["steps"]):
            step_data, next_tid = extract_single_step(
                curr_ids,
                initial_len,
                step_idx,
                model,
                tokenizer,
                wte_t,
                wte_normed,
                cand_normed,
                pca_mean,
                pca_basis,
                candidate_ids,
                neighbor_cache,
                cfg,
            )
            steps_list.append(step_data)
            curr_ids.append(next_tid)
            print(
                f"  Step {step_idx}: +{step_data['chosenToken']['displayToken']!r} "
                f"(p={step_data['chosenToken']['baseProb']*100:.1f}%) -> {tokenizer.decode(curr_ids)!r}"
            )

        final_text = tokenizer.decode(curr_ids)
        generated_tokens = [
            s["chosenToken"]["displayToken"] for s in steps_list
        ]

        prompt_bundle = {
            "id": pid,
            "title": cfg["title"],
            "subtitle": cfg["subtitle"],
            "learningGoal": cfg["learningGoal"],
            "initialText": cfg["text"],
            "finalText": final_text,
            "generatedTokens": generated_tokens,
            "samplingMode": cfg["samplingMode"],
            "defaultTemperature": cfg.get("temperature", 1.0),
            "defaultTopK": cfg.get("topK", 15),
            "highlightLayer": cfg["highlightLayer"],
            "highlightHead": cfg["highlightHead"],
            "modelInfo": {
                "name": "GPT-2 Small (124M)",
                "vocabSize": 50257,
                "dModel": 768,
                "nLayers": 12,
                "nHeads": 12,
                "dHead": 64,
                "dFf": 3072,
            },
            "steps": steps_list,
        }

        out_file = prompts_dir / f"{pid}.json"
        # Sync highlightLayer/Head with step 0's semantic-link notable head if detected
        sem_head = steps_list[0]["notableHeads"][0] if steps_list and steps_list[0]["notableHeads"] else None
        hl_layer = sem_head["layer"] if sem_head else cfg["highlightLayer"]
        hl_head = sem_head["head"] if sem_head else cfg["highlightHead"]
        prompt_bundle["highlightLayer"] = hl_layer
        prompt_bundle["highlightHead"] = hl_head

        with out_file.open("w", encoding="utf-8") as f:
            json.dump(prompt_bundle, f, ensure_ascii=False, separators=(",", ":"))

        size_kb = out_file.stat().st_size / 1024.0
        print(f"  Saved {out_file.name} ({size_kb:.1f} KB)")

        manifest_prompts.append(
            {
                "id": pid,
                "title": cfg["title"],
                "subtitle": cfg["subtitle"],
                "learningGoal": cfg["learningGoal"],
                "initialText": cfg["text"],
                "finalText": final_text,
                "generatedTokens": generated_tokens,
                "stepCount": len(steps_list),
                "highlightLayer": hl_layer,
                "highlightHead": hl_head,
                "defaultTemperature": cfg.get("temperature", 1.0),
                "defaultTopK": cfg.get("topK", 15),
                "file": f"data/prompts/{pid}.json",
            }
        )

    manifest = {
        "model": {
            "name": "GPT-2 Small (124M)",
            "vocabSize": 50257,
            "dModel": 768,
            "nLayers": 12,
            "nHeads": 12,
            "dHead": 64,
            "dFf": 3072,
        },
        "prompts": manifest_prompts,
    }
    manifest_file = out_dir / "manifest.json"
    with manifest_file.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"\nWrote manifest to {manifest_file}")


if __name__ == "__main__":
    main()
