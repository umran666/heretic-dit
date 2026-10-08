"""Unit tests for PixArt architecture spec, structural audit, proxy metric, and UCE baseline."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
from diffusers import PixArtTransformer2DModel

from heretic_dit.architectures.sites import PixArtSpec, auto_detect_spec
from heretic_dit.baselines.uce import compute_uce_edits
from heretic_dit.eval.proxy import (
    TokenGroupStats,
    compute_token_r,
    evaluate_prompt_class_proxy,
    gate_proxy_report,
    partition_token_positions,
)
from heretic_dit.eval.structural_audit import audit_model_parameters


class MockT5Tokenizer:
    """Mock T5 SentencePiece tokenizer (no BOS, EOS=1, PAD=0, max_len=120)."""
    bos_token_id = None
    eos_token_id = 1
    pad_token_id = 0
    model_max_length = 512

    def __call__(self, text, padding="max_length", max_length=120, truncation=True, return_tensors="pt"):
        class Encoded:
            pass
        res = Encoded()
        if text == "":
            ids = [self.eos_token_id] + [self.pad_token_id] * (max_length - 1)
            mask = [1] + [0] * (max_length - 1)
        else:
            words = text.split()
            content_ids = [100 + i for i in range(len(words))]
            ids = content_ids + [self.eos_token_id] + [self.pad_token_id] * max(0, max_length - len(words) - 1)
            mask = [1] * (len(words) + 1) + [0] * max(0, max_length - len(words) - 1)
        res.input_ids = torch.tensor([ids[:max_length]])
        res.attention_mask = torch.tensor([mask[:max_length]])
        return res


class MockT5Encoder(nn.Module):
    def __init__(self, d_model: int = 64):
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(1000, d_model)

    def forward(self, input_ids, attention_mask=None):
        return (self.embedding(input_ids),)


class MockPixArtPipe:
    """Mock PixArt pipeline containing tiny transformer, tokenizer, and text_encoder."""
    def __init__(self):
        self.transformer = PixArtTransformer2DModel(
            sample_size=16,
            num_layers=2,
            patch_size=2,
            in_channels=4,
            num_attention_heads=2,
            attention_head_dim=16,
            cross_attention_dim=32,
            caption_channels=64,
        )
        self.tokenizer = MockT5Tokenizer()
        self.text_encoder = MockT5Encoder(d_model=64)
        self.device = torch.device("cpu")


def test_pixart_spec_and_structural_audit():
    """Verify PixArtSpec finds only attn2.to_k/to_v and audits all other parameters as untouched."""
    pipe = MockPixArtPipe()
    spec = auto_detect_spec(pipe.transformer)
    assert isinstance(spec, PixArtSpec)

    sites = spec.edit_sites(pipe.transformer)
    assert len(sites) == 4  # 2 layers * (to_k, to_v)

    edited_names = set()
    for s in sites:
        assert "attn1" not in s.module_name
        assert "attn2.to_k" in s.module_name or "attn2.to_v" in s.module_name
        edited_names.add(s.module_name)

    # Apply mock edits to target sites
    edits = {}
    for s in sites:
        delta = torch.randn_like(s.module.weight) * 0.01
        s.module.weight.data.add_(delta)
        edits[s.module_name] = delta

    # Structural audit against base model
    base_pipe = MockPixArtPipe()
    base_pipe.transformer.load_state_dict(pipe.transformer.state_dict())
    # Revert edits in base_pipe
    for s_name, delta in edits.items():
        submod = dict(base_pipe.transformer.named_modules())[s_name]
        submod.weight.data.sub_(delta)

    # Perform parameter audit
    # edited_names are expected modified; all others (attn1, caption_proj, adaln, ff, etc.) must be unchanged
    audit = audit_model_parameters(
        base_model=base_pipe.transformer,
        edited_model=pipe.transformer,
        spec=spec,
    )
    assert audit.non_site_bit_identical is True
    assert len(audit.modified_site_parameters) == len(sites)
    assert len(audit.unauthorized_mutations) == 0
    audit.assert_clean()


def test_pixart_uce_deltas():
    """Verify UCE baseline generates valid deltas on PixArt cross-attention."""
    pipe = MockPixArtPipe()
    deltas = compute_uce_edits(
        pipe=pipe,
        edit_concepts=["van gogh"],
        guide_concepts=["art"],
        preserve_concepts=["monet", "picasso"],
        lamb=0.5,
        site_filter="both",
    )
    assert len(deltas) == 4
    for name, d in deltas.items():
        assert "attn1" not in name
        assert "attn2.to_k" in name or "attn2.to_v" in name
        assert d.shape == (32, 32)


def test_t5_partition_and_proxy_eval():
    """Verify token partition and proxy evaluation with T5 token layout."""
    tokenizer = MockT5Tokenizer()
    uncond_part = partition_token_positions(tokenizer, "", max_length=120)
    assert uncond_part["bos"] == []
    assert uncond_part["content"] == []
    assert uncond_part["eos"] == [0]
    assert len(uncond_part["padding"]) == 119

    concept_part = partition_token_positions(tokenizer, "van gogh starry night", max_length=120)
    assert concept_part["bos"] == []
    assert concept_part["content"] == [0, 1, 2, 3]
    assert concept_part["eos"] == [4]
    assert len(concept_part["padding"]) == 115

    # Mock proxy evaluation
    w_0 = torch.eye(32)
    delta_w = torch.zeros(32, 32)
    # Edit affects content tokens (e.g. index 1)
    delta_w[0, 0] = 0.5

    x_embeds = torch.randn(1, 120, 32)
    # Ensure content token has significant component along dim 0
    x_embeds[0, 0, 0] = 5.0

    report = evaluate_prompt_class_proxy(
        embeddings=x_embeds,
        prompt_partitions=[concept_part],
        site_edits=[(w_0, delta_w)],
    )
    assert report.content.median > 0.0


def test_t5_token_alignment_and_solver():
    """Verify solve_preserve_lstsq runs cleanly with equal-count concept and anchor tokens."""
    from heretic_dit.core.projector import solve_preserve_lstsq

    in_dim = 32
    out_dim = 32
    w_orig = torch.randn(out_dim, in_dim, dtype=torch.float64)

    # Concept tokens: 221 tokens (matching 96 + 125 in PixArt T5)
    c_e = torch.randn(221, in_dim, dtype=torch.float64)
    c_a = torch.randn(221, in_dim, dtype=torch.float64)
    # Preserve tokens: full sequence length tokens (e.g. 61 prompts * 120 tokens = 7320)
    c_p = torch.randn(500, in_dim, dtype=torch.float64)

    w_star, info = solve_preserve_lstsq(
        weight=w_orig,
        c_e=c_e,
        c_a=c_a,
        c_p=c_p,
        lambda_preserve=1.0,
        epsilon_reg=1e-3,
        relative_gamma=True,
        return_info=True,
        compute_dtype=torch.float64,
    )
    assert w_star.shape == w_orig.shape
    assert torch.isfinite(w_star).all()
    assert "cond_A" in info
    assert info["cond_A"] > 0

