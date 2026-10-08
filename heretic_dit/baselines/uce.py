"""Unified Concept Editing (UCE) reference baseline.

Implements the official UCE algorithm from:
    Gandikota et al., "Unified Concept Editing in Diffusion Models", WACV 2024.
    Official repository: https://github.com/rohitgandikota/unified-concept-editing

Modifies cross-attention projection weights (to_k and to_v in attn2) using the closed-form:
    W* = (λ W0 + Σ v*_i c_i^T) (λ I + Σ c_i c_i^T)^-1
where:
    - For erased concepts: c_i is the concept token embedding, v*_i is the guide concept projection.
    - For preserved concepts: c_i is the retain token embedding, v*_i = W0 c_i.
    - λ is the regularization parameter (default 0.5 in official code).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple
import torch
import torch.nn as nn
from torch import Tensor


def extract_concept_token_embedding(
    pipe: Any,
    concept_prompt: str,
    device: Optional[torch.device] = None,
) -> Tensor:
    """Extract text token embedding for concept word following official UCE index convention."""
    tokenizer = getattr(pipe, "tokenizer", None)
    text_encoder = getattr(pipe, "text_encoder", None)
    transformer = getattr(pipe, "transformer", None)
    dev = device or next(iter(text_encoder.parameters())).device

    max_len = getattr(tokenizer, "model_max_length", 77)
    if max_len > 1000:
        max_len = 120

    encoded = tokenizer(
        concept_prompt,
        padding="max_length",
        max_length=max_len,
        truncation=True,
        return_tensors="pt",
    )
    input_ids = encoded.input_ids.to(dev)
    attn_mask = encoded.attention_mask.to(dev)

    # In official UCE: last_token_idx = (attention_mask).sum() - 2
    # which points to the last content token before EOS
    last_token_idx = int(attn_mask.sum().item()) - 2
    last_token_idx = max(0, min(last_token_idx, max_len - 1))

    with torch.no_grad():
        try:
            out = text_encoder(input_ids, attention_mask=attn_mask)
        except TypeError:
            out = text_encoder(input_ids)
        t_emb = out[0][:, last_token_idx, :]  # (1, text_dim)

    # If model has caption_projection (e.g. PixArt), project embedding to match cross-attention in_dim
    if transformer is not None and getattr(transformer, "caption_projection", None) is not None:
        with torch.no_grad():
            t_emb = transformer.caption_projection(t_emb.unsqueeze(1)).squeeze(1)

    return t_emb


def compute_uce_edits(
    pipe: Any,
    edit_concepts: Sequence[str],
    guide_concepts: Sequence[str],
    preserve_concepts: Sequence[str],
    *,
    lamb: float = 0.5,
    erase_scale: float = 1.0,
    preserve_scale: float = 1.0,
    site_filter: str = "both",  # "to_k", "to_v", or "both"
    device: Optional[torch.device] = None,
) -> Dict[str, Tensor]:
    """Compute exact official UCE weight deltas across cross-attention layers.

    Args:
        pipe: StableDiffusionPipeline or PixArtAlphaPipeline.
        edit_concepts: Concepts to erase (e.g. ["Van Gogh"]).
        guide_concepts: Guidance concepts (e.g. ["art"]).
        preserve_concepts: Retained concepts (e.g. ["Monet", "Picasso", "Rembrandt"]).
        lamb: Regularization parameter (default 0.5).
        erase_scale: Weight on erase terms (default 1.0).
        preserve_scale: Weight on preserve terms (default 1.0).
        site_filter: Which projections to edit ("to_k", "to_v", or "both").
        device: Device to run computations on.

    Returns:
        Dict mapping module_name to delta Tensor (w_new - w_old).
    """
    model = getattr(pipe, "transformer", None) or getattr(pipe, "unet", None) or pipe
    dev = device or next(iter(model.parameters())).device

    # 1. Discover cross-attention modules (strictly excluding self-attention attn1)
    uce_modules: List[Tuple[str, nn.Module]] = []
    for name, module in model.named_modules():
        if "attn1" in name:
            continue
        if "attn2" in name:
            if site_filter == "to_v" and not name.endswith("to_v"):
                continue
            if site_filter == "to_k" and not name.endswith("to_k"):
                continue
            if site_filter == "both" and not (name.endswith("to_v") or name.endswith("to_k")):
                continue
            uce_modules.append((name, module))

    # 2. Collect concept token embeddings
    all_prompts = list(edit_concepts) + list(guide_concepts) + list(preserve_concepts)
    uce_embeds: Dict[str, Tensor] = {}
    for p in all_prompts:
        if p not in uce_embeds:
            uce_embeds[p] = extract_concept_token_embedding(pipe, p, device=dev)

    # 3. Collect guide outputs from original model
    uce_guide_outputs: Dict[str, List[Tensor]] = {}
    for g in list(guide_concepts) + list(preserve_concepts):
        if g in uce_guide_outputs:
            continue
        t_emb = uce_embeds[g]
        outputs = []
        for _, module in uce_modules:
            with torch.no_grad():
                out = module(t_emb)  # (1, out_dim)
            outputs.append(out)
        uce_guide_outputs[g] = outputs

    # 4. Compute closed-form UCE update per module
    deltas: Dict[str, Tensor] = {}
    for mod_idx, (name, module) in enumerate(uce_modules):
        w_old = module.weight.data.clone().to(dev, dtype=torch.float32)
        out_dim, in_dim = w_old.shape

        mat1 = lamb * w_old
        mat2 = lamb * torch.eye(in_dim, device=dev, dtype=torch.float32)

        # Erase terms
        for e, g in zip(edit_concepts, guide_concepts):
            c_i = uce_embeds[e].T.float()  # (in_dim, 1)
            v_i_star = uce_guide_outputs[g][mod_idx].T.float()  # (out_dim, 1)
            mat1 = mat1 + erase_scale * (v_i_star @ c_i.T)
            mat2 = mat2 + erase_scale * (c_i @ c_i.T)

        # Retain terms
        for p in preserve_concepts:
            c_i = uce_embeds[p].T.float()  # (in_dim, 1)
            v_i_star = uce_guide_outputs[p][mod_idx].T.float()  # (out_dim, 1)
            mat1 = mat1 + preserve_scale * (v_i_star @ c_i.T)
            mat2 = mat2 + preserve_scale * (c_i @ c_i.T)

        # Solve: W* = mat1 @ mat2^-1  <=>  mat2^T W*^T = mat1^T
        w_new_T = torch.linalg.solve(mat2.T, mat1.T)
        w_new = w_new_T.T

        delta = (w_new - w_old).to(module.weight.dtype)
        deltas[name] = delta

    return deltas
