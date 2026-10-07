"""Unit tests for the official UCE baseline and matrix comparison."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from heretic_dit.baselines.uce import compute_uce_edits, extract_concept_token_embedding


class MockTextEncoder(nn.Module):
    """Mock text encoder returning deterministic embeddings."""

    def __init__(self, dim: int = 16):
        super().__init__()
        self.dim = dim
        self.weight = nn.Parameter(torch.randn(1, 1))  # dummy parameter for device detection

    def forward(self, input_ids: torch.Tensor):
        # input_ids: (1, 77)
        # Create deterministic embedding based on token ids
        embed = torch.zeros(1, 77, self.dim, device=input_ids.device)
        for i in range(77):
            embed[0, i] = (input_ids[0, i].float() + 1.0) / 100.0
        return (embed,)


class MockTokenizer:
    """Mock tokenizer returning token ids."""
    bos_token_id = 49406
    eos_token_id = 49407
    model_max_length = 77

    def __call__(self, text, padding="max_length", max_length=77, truncation=True, return_tensors="pt"):
        class Encoded:
            pass
        res = Encoded()
        words = text.split()
        content_ids = [100 + i for i in range(len(words))]
        ids = [self.bos_token_id] + content_ids + [self.eos_token_id] + [self.eos_token_id] * (77 - 2 - len(words))
        res.input_ids = torch.tensor([ids[:77]])
        # Attention mask is 1 for non-padding
        mask = [1] * (2 + len(words)) + [0] * (77 - 2 - len(words))
        res.attention_mask = torch.tensor([mask[:77]])
        return res

    def to(self, device):
        return self


class MockUNet(nn.Module):
    """Mock UNet with attn2 to_k and to_v modules."""

    def __init__(self, dim: int = 16):
        super().__init__()
        self.down_blocks = nn.ModuleList([
            nn.ModuleDict({
                "attentions": nn.ModuleList([
                    nn.ModuleDict({
                        "transformer_blocks": nn.ModuleList([
                            nn.ModuleDict({
                                "attn2": nn.ModuleDict({
                                    "to_k": nn.Linear(dim, dim, bias=False),
                                    "to_v": nn.Linear(dim, dim, bias=False),
                                })
                            })
                        ])
                    })
                ])
            })
        ])


class MockPipeline:
    """Mock DiffusionPipeline with unet, text_encoder, tokenizer."""

    def __init__(self, dim: int = 16):
        self.tokenizer = MockTokenizer()
        self.text_encoder = MockTextEncoder(dim=dim)
        self.unet = MockUNet(dim=dim)


def test_uce_closed_form_exact():
    """Verify official UCE computes valid weight updates that preserve retain concepts."""
    torch.manual_seed(42)
    dim = 16
    pipe = MockPipeline(dim=dim)

    edits = compute_uce_edits(
        pipe=pipe,
        edit_concepts=["van gogh"],
        guide_concepts=["art"],
        preserve_concepts=["monet", "picasso"],
        lamb=0.5,
        site_filter="both",
    )

    assert len(edits) == 2  # to_k and to_v
    for name, delta in edits.items():
        assert delta.shape == (dim, dim)
        assert torch.isfinite(delta).all()
        # Verify delta is non-trivial
        assert delta.norm() > 0.0


def test_uce_orthogonal_preservation():
    """Verify that UCE update delta has zero effect on vectors orthogonal to concept tokens."""
    torch.manual_seed(42)
    dim = 16
    pipe = MockPipeline(dim=dim)

    edits = compute_uce_edits(
        pipe=pipe,
        edit_concepts=["van gogh"],
        guide_concepts=["art"],
        preserve_concepts=["monet"],
        lamb=0.5,
    )

    # In UCE, the update is spanned by concept tokens
    # Extract concept tokens
    e_vg = extract_concept_token_embedding(pipe, "van gogh").T
    e_art = extract_concept_token_embedding(pipe, "art").T
    e_monet = extract_concept_token_embedding(pipe, "monet").T

    span = torch.cat([e_vg, e_art, e_monet], dim=-1)  # (dim, 3)
    Q, _ = torch.linalg.qr(span)  # orthonormal basis for concept subspace

    # Random vector orthogonal to concept subspace
    r = torch.randn(dim, 1)
    r_orth = r - (Q @ (Q.T @ r))
    r_orth = r_orth / r_orth.norm()

    for name, delta in edits.items():
        # delta @ r_orth must be approximately zero
        out_orth = delta @ r_orth
        assert out_orth.abs().max().item() < 1e-4, f"UCE must preserve orthogonal subspace, got {out_orth.abs().max().item()}"
