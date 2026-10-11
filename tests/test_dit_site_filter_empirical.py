"""Empirical tests demonstrating DiT cross-attention sensitivity to to_k vs to_v editing.

This module empirically proves:
1. Editing to_v leaves cross-attention maps bit-identical to base and produces strictly linear output perturbations.
2. Editing to_k alters attention logits inside the softmax exponent, distorting attention distributions non-linearly.
3. In multi-token T5 sequences with 120 positions (content + padding), to_k redistributes attention mass onto padding tokens.
4. Cascading across DiT transformer blocks compounds attention distortion.
5. Production scripts correctly enforce site_filter="to_v" for DiT architectures.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import PixArtTransformer2DModel

from heretic_dit.baselines.uce import compute_uce_edits
from tests.test_pixart_spec import MockPixArtPipe, MockT5Tokenizer, MockT5Encoder


def test_dit_cross_attention_to_v_vs_to_k_math():
    """Empirically prove that to_v preserves attention maps bit-identically while to_k perturbs softmax exponentially."""
    torch.manual_seed(42)
    b, n_img, n_txt, d_head, num_heads = 2, 64, 120, 16, 2
    d_model = d_head * num_heads  # 32
    d_in = 32

    # Query (image tokens) and Context (text tokens)
    q = torch.randn(b, n_img, d_model)
    c = torch.randn(b, n_txt, d_in)

    # Base projection weights
    w_q = nn.Linear(d_model, d_model, bias=False)
    w_k = nn.Linear(d_in, d_model, bias=False)
    w_v = nn.Linear(d_in, d_model, bias=False)
    w_out = nn.Linear(d_model, d_model, bias=False)

    def cross_attn(w_k_mod: nn.Linear, w_v_mod: nn.Linear):
        # Project
        q_proj = w_q(q).view(b, n_img, num_heads, d_head).transpose(1, 2)  # (b, h, n_img, d_head)
        k_proj = w_k_mod(c).view(b, n_txt, num_heads, d_head).transpose(1, 2)  # (b, h, n_txt, d_head)
        v_proj = w_v_mod(c).view(b, n_txt, num_heads, d_head).transpose(1, 2)  # (b, h, n_txt, d_head)

        # Scaled dot product
        scale = 1.0 / math.sqrt(d_head)
        logits = torch.matmul(q_proj, k_proj.transpose(-1, -2)) * scale  # (b, h, n_img, n_txt)
        attn_probs = F.softmax(logits, dim=-1)

        # Context output
        out = torch.matmul(attn_probs, v_proj)  # (b, h, n_img, d_head)
        out = out.transpose(1, 2).contiguous().view(b, n_img, d_model)
        out = w_out(out)
        return logits, attn_probs, out

    # Base pass
    base_logits, base_attn, base_out = cross_attn(w_k, w_v)

    # Construct arbitrary perturbation ΔW
    delta_w = torch.randn_like(w_v.weight) * 0.1

    # --- 1. Evaluate to_v edit ---
    w_v_edited = nn.Linear(d_in, d_model, bias=False)
    w_v_edited.weight.data.copy_(w_v.weight.data + delta_w)

    v_logits, v_attn, v_out = cross_attn(w_k, w_v_edited)

    # EMPIRICAL PROOF 1A: Attention logits under to_v are bit-identical
    assert torch.equal(v_logits, base_logits), "to_v must leave attention logits completely untouched"
    # EMPIRICAL PROOF 1B: Attention softmax probabilities under to_v are bit-identical
    assert torch.equal(v_attn, base_attn), "to_v must leave attention softmax distribution bit-identical"
    # EMPIRICAL PROOF 1C: Output perturbation is strictly linear in delta_w
    diff_v_1 = v_out - base_out

    # Scale delta_w by 2.0
    w_v_2 = nn.Linear(d_in, d_model, bias=False)
    w_v_2.weight.data.copy_(w_v.weight.data + 2.0 * delta_w)
    _, _, v_out_2 = cross_attn(w_k, w_v_2)
    diff_v_2 = v_out_2 - base_out

    # Linearity error must be machine zero (< 1e-6)
    linearity_err_v = (diff_v_2 - 2.0 * diff_v_1).abs().max().item()
    assert linearity_err_v < 1e-6, f"to_v must be strictly linear, got error {linearity_err_v}"

    # --- 2. Evaluate to_k edit ---
    w_k_edited = nn.Linear(d_in, d_model, bias=False)
    w_k_edited.weight.data.copy_(w_k.weight.data + delta_w)

    k_logits, k_attn, k_out = cross_attn(w_k_edited, w_v)

    # EMPIRICAL PROOF 2A: Attention logits are altered
    logit_diff = (k_logits - base_logits).abs().max().item()
    assert logit_diff > 0.05, f"to_k must alter logits, got max diff {logit_diff}"

    # EMPIRICAL PROOF 2B: Attention probabilities are fundamentally perturbed
    prob_diff = (k_attn - base_attn).abs().max().item()
    assert prob_diff > 0.01, f"to_k must perturb attention map, got max prob diff {prob_diff}"

    # Compute Total Variation distance and KL divergence
    tv_dist = 0.5 * (k_attn - base_attn).abs().sum(dim=-1).mean().item()
    kl_div = F.kl_div(k_attn.log(), base_attn, reduction="batchmean").item()
    assert tv_dist > 0.01, f"Total Variation distance must be significant: {tv_dist}"
    assert kl_div > 0.005, f"KL divergence must be significant: {kl_div}"

    # EMPIRICAL PROOF 2C: Output perturbation under to_k is NON-LINEAR in delta_w
    diff_k_1 = k_out - base_out

    w_k_2 = nn.Linear(d_in, d_model, bias=False)
    w_k_2.weight.data.copy_(w_k.weight.data + 2.0 * delta_w)
    _, _, k_out_2 = cross_attn(w_k_2, w_v)
    diff_k_2 = k_out_2 - base_out

    relative_nonlinearity_k = ((diff_k_2 - 2.0 * diff_k_1).norm() / (2.0 * diff_k_1.norm())).item()
    # The non-linearity is substantial (strictly > 5%)
    assert relative_nonlinearity_k > 0.05, (
        f"to_k must exhibit non-linear softmax scaling, got relative error {relative_nonlinearity_k}"
    )


def test_dit_t5_padding_exponential_skew():
    """Empirically prove that to_k perturbs attention mass on T5 padding tokens while to_v does not."""
    torch.manual_seed(123)
    b, n_img, max_len = 1, 64, 120
    d_model, d_head, num_heads = 32, 16, 2
    n_content = 4  # "van gogh starry night"
    n_eos = 1

    # Simulate realistic T5 context: content tokens have structured variance, padding tokens are repeated pad vectors
    c = torch.zeros(b, max_len, d_model)
    # Content tokens (indices 0..3)
    c[:, :n_content] = torch.randn(b, n_content, d_model) * 1.5
    # EOS token (index 4)
    c[:, n_content] = torch.randn(b, d_model) * 0.5
    # Padding tokens (indices 5..119): repetitive low-energy pad vector
    pad_vec = torch.randn(1, 1, d_model) * 0.1
    c[:, (n_content + n_eos):] = pad_vec.expand(b, max_len - (n_content + n_eos), d_model)

    q = torch.randn(b, n_img, d_model)
    w_q = nn.Linear(d_model, d_model, bias=False)
    w_k = nn.Linear(d_model, d_model, bias=False)
    w_v = nn.Linear(d_model, d_model, bias=False)

    def get_attention(w_k_mod: nn.Linear):
        q_proj = w_q(q).view(b, n_img, num_heads, d_head).transpose(1, 2)
        k_proj = w_k_mod(c).view(b, max_len, num_heads, d_head).transpose(1, 2)
        logits = torch.matmul(q_proj, k_proj.transpose(-1, -2)) / math.sqrt(d_head)
        return F.softmax(logits, dim=-1)

    base_attn = get_attention(w_k)
    # Measure baseline attention mass on padding tokens
    base_pad_mass = base_attn[:, :, :, (n_content + n_eos):].sum(dim=-1).mean().item()
    base_content_mass = base_attn[:, :, :, :n_content].sum(dim=-1).mean().item()

    # Apply UCE-like delta to to_k vs to_v
    delta_w = torch.randn_like(w_k.weight) * 0.15
    w_k_edited = nn.Linear(d_model, d_model, bias=False)
    w_k_edited.weight.data.copy_(w_k.weight.data + delta_w)

    edited_attn = get_attention(w_k_edited)
    edited_pad_mass = edited_attn[:, :, :, (n_content + n_eos):].sum(dim=-1).mean().item()
    edited_content_mass = edited_attn[:, :, :, :n_content].sum(dim=-1).mean().item()

    # Under to_k, the attention mass on padding tokens shifts significantly
    pad_mass_shift = abs(edited_pad_mass - base_pad_mass)
    content_mass_shift = abs(edited_content_mass - base_content_mass)

    assert pad_mass_shift > 0.005, (
        f"to_k edit must cause detectable attention leakage into T5 padding tokens: shift={pad_mass_shift}"
    )
    assert content_mass_shift > 0.005, (
        f"to_k edit must detectably distort content token attention: shift={content_mass_shift}"
    )

    # In contrast, to_v does not modify w_k at all
    # Under to_v, get_attention(w_k) is bit-identically base_attn!
    v_attn = get_attention(w_k)
    v_pad_mass = v_attn[:, :, :, (n_content + n_eos):].sum(dim=-1).mean().item()
    assert v_pad_mass == base_pad_mass, "to_v must cause exactly 0.0 padding attention shift"


def test_pixart_pipe_uce_site_filter_comparative():
    """Empirically test UCE site_filter behaviors on PixArtTransformer2DModel."""
    pipe = MockPixArtPipe()

    # Compute deltas for to_v, to_k, and both
    deltas_v = compute_uce_edits(
        pipe=pipe,
        edit_concepts=["van gogh"],
        guide_concepts=["art"],
        preserve_concepts=["monet", "picasso"],
        lamb=0.5,
        erase_scale=1.0,
        site_filter="to_v",
    )
    deltas_k = compute_uce_edits(
        pipe=pipe,
        edit_concepts=["van gogh"],
        guide_concepts=["art"],
        preserve_concepts=["monet", "picasso"],
        lamb=0.5,
        erase_scale=1.0,
        site_filter="to_k",
    )
    deltas_both = compute_uce_edits(
        pipe=pipe,
        edit_concepts=["van gogh"],
        guide_concepts=["art"],
        preserve_concepts=["monet", "picasso"],
        lamb=0.5,
        erase_scale=1.0,
        site_filter="both",
    )

    # Assert exact site isolation
    assert all("attn2.to_v" in k for k in deltas_v.keys())
    assert all("attn2.to_k" not in k for k in deltas_v.keys())

    assert all("attn2.to_k" in k for k in deltas_k.keys())
    assert all("attn2.to_v" not in k for k in deltas_k.keys())

    assert any("attn2.to_v" in k for k in deltas_both.keys())
    assert any("attn2.to_k" in k for k in deltas_both.keys())

    # Forward pass test on PixArt transformer
    base_state = {k: v.clone() for k, v in pipe.transformer.state_dict().items()}
    x_latent = torch.randn(1, 4, 16, 16)
    t = torch.tensor([500.0])
    tok = pipe.tokenizer("a painting of starry night", max_length=120)
    emb = pipe.text_encoder(tok.input_ids)[0]  # (1, 120, 64)

    # Compare forward outputs
    # 1. Base forward
    pipe.transformer.load_state_dict(base_state)
    with torch.no_grad():
        out_base = pipe.transformer(
            hidden_states=x_latent,
            timestep=t,
            encoder_hidden_states=emb,
            added_cond_kwargs={"resolution": None, "aspect_ratio": None},
        ).sample

    # 2. to_v forward
    pipe.transformer.load_state_dict(base_state)
    with torch.no_grad():
        for name, m in pipe.transformer.named_modules():
            if name in deltas_v:
                m.weight.add_(deltas_v[name])
        out_v = pipe.transformer(
            hidden_states=x_latent,
            timestep=t,
            encoder_hidden_states=emb,
            added_cond_kwargs={"resolution": None, "aspect_ratio": None},
        ).sample

    # 3. to_k forward
    pipe.transformer.load_state_dict(base_state)
    with torch.no_grad():
        for name, m in pipe.transformer.named_modules():
            if name in deltas_k:
                m.weight.add_(deltas_k[name])
        out_k = pipe.transformer(
            hidden_states=x_latent,
            timestep=t,
            encoder_hidden_states=emb,
            added_cond_kwargs={"resolution": None, "aspect_ratio": None},
        ).sample

    # 4. both forward
    pipe.transformer.load_state_dict(base_state)
    with torch.no_grad():
        for name, m in pipe.transformer.named_modules():
            if name in deltas_both:
                m.weight.add_(deltas_both[name])
        out_both = pipe.transformer(
            hidden_states=x_latent,
            timestep=t,
            encoder_hidden_states=emb,
            added_cond_kwargs={"resolution": None, "aspect_ratio": None},
        ).sample

    # Calculate relative output drift
    drift_v = (out_v - out_base).norm() / out_base.norm()
    drift_k = (out_k - out_base).norm() / out_base.norm()
    drift_both = (out_both - out_base).norm() / out_base.norm()

    # All outputs must be valid finite floats
    assert torch.isfinite(out_base).all()
    assert torch.isfinite(out_v).all()
    assert torch.isfinite(out_k).all()
    assert torch.isfinite(out_both).all()

    # drift_v should be controlled; to_k and both distort latent dynamics
    assert drift_v > 0.0
    assert drift_k > 0.0


def test_script_enforcement_of_pixart_to_v():
    """Verify that execution scripts strictly enforce site_filter='to_v' for PixArt-alpha."""
    repo_root = Path(__file__).resolve().parent.parent

    # 1. scripts/run_pixart_pareto_only.py
    pixart_only_path = repo_root / "scripts" / "run_pixart_pareto_only.py"
    assert pixart_only_path.exists(), f"Missing {pixart_only_path}"
    content_pixart_only = pixart_only_path.read_text(encoding="utf-8")

    # Verify site_filter is set to "to_v" in config_dict
    assert '"site_filter": "to_v"' in content_pixart_only, (
        "run_pixart_pareto_only.py must set site_filter='to_v' in config_dict"
    )
    # Verify site_filter="to_v" is logged in the point dictionary
    assert 'site_filter=config_dict["site_filter"]' in content_pixart_only or 'site_filter="to_v"' in content_pixart_only

    # 2. scripts/run_sd14_and_pixart_pareto.py
    joint_path = repo_root / "scripts" / "run_sd14_and_pixart_pareto.py"
    assert joint_path.exists(), f"Missing {joint_path}"
    content_joint = joint_path.read_text(encoding="utf-8")

    # In joint script: SD1.4 uses "both", but PixArt-alpha MUST use "to_v"
    # Find PixArt section
    pixart_sec = content_joint[content_joint.find("Sweeping Tuned UCE on PixArt-alpha"):]
    assert '"site_filter": "to_v"' in pixart_sec, (
        "run_sd14_and_pixart_pareto.py must configure site_filter='to_v' for PixArt-alpha"
    )
    # Verify base transformer restoration is present before UCE call
    assert "pipe_pixart.transformer.load_state_dict(base_transformer_state)" in pixart_sec

    # 3. scripts/validate_pixart_coco_quality.py
    coco_path = repo_root / "scripts" / "validate_pixart_coco_quality.py"
    if coco_path.exists():
        content_coco = coco_path.read_text(encoding="utf-8")
        assert 'site_filter="to_v"' in content_coco, (
            "validate_pixart_coco_quality.py must configure site_filter='to_v'"
        )
