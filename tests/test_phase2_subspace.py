"""Unit tests for Phase 2: Activation-based, token-aligned subspace extraction."""

import pytest
import torch
import torch.nn as nn
from transformers import CLIPTokenizer

from heretic_dit.architectures.sites import EditSite, UNetSpec
from heretic_dit.core.subspace import (
    PAIRED_STYLE_TEMPLATES,
    collect_site_inputs,
    concept_subspace,
    find_token_span,
    generate_paired_prompts,
)


def test_paired_prompt_generation():
    pos, neg = generate_paired_prompts(concept="Van Gogh", anchor="a painter")
    assert len(pos) >= 50
    assert len(neg) >= 50
    assert len(pos) == len(neg)

    for p, n in zip(pos, neg):
        assert "Van Gogh" in p
        assert "a painter" in n
        assert p != n


def test_find_token_span():
    tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
    prompt = "a classic painting in the style of Van Gogh"

    # With concept specified: isolates concept through EOS
    start_idx, end_idx = find_token_span(tokenizer, prompt, concept_phrase="Van Gogh")
    tok_ids = tokenizer(prompt).input_ids
    decoded_span = [tokenizer.decode([i]) for i in tok_ids[start_idx : end_idx + 1]]

    assert any("van" in t.lower() for t in decoded_span)
    assert any("gogh" in t.lower() for t in decoded_span)
    assert any("<|endoftext|>" in t.lower() for t in decoded_span)
    assert "<|startoftext|>" not in decoded_span  # BOS dropped

    # Without concept specified: drops BOS, includes all valid tokens through EOS
    start_all, end_all = find_token_span(tokenizer, prompt, concept_phrase=None)
    assert start_all == 1
    assert end_all >= start_all


def test_concept_subspace_arbitrary_dimensions():
    # Test across multiple dimensions including 768 (CLIP) and 4096 (T5)
    for dim in [32, 128, 768, 4096]:
        n_samples = 60
        # Generate rank-2 synthetic concept contrast
        true_dir1 = torch.randn(dim, 1, dtype=torch.float64)
        true_dir1 /= true_dir1.norm()
        true_dir2 = torch.randn(dim, 1, dtype=torch.float64)
        true_dir2 /= true_dir2.norm()

        c1 = torch.randn(n_samples, 1, dtype=torch.float64) * 5.0
        c2 = torch.randn(n_samples, 1, dtype=torch.float64) * 2.0
        noise = torch.randn(n_samples, dim, dtype=torch.float64) * 0.1

        pos = c1 @ true_dir1.T + c2 @ true_dir2.T + noise
        neg = torch.randn(n_samples, dim, dtype=torch.float64) * 0.1

        basis, chosen_k, var_ratio = concept_subspace(pos, neg, variance_threshold=0.9, max_rank=8)

        # Output shape must be (dim, chosen_k)
        assert basis.shape == (dim, chosen_k)
        assert 1 <= chosen_k <= 8

        # Orthonormality check: B.T @ B == I
        gram = basis.T @ basis
        torch.testing.assert_close(gram, torch.eye(chosen_k, dtype=torch.float64), atol=1e-8, rtol=1e-8)

        # Canonical sign check (maximum pivot is positive)
        pivots = basis.abs().argmax(dim=0)
        signs = basis.gather(0, pivots.unsqueeze(0)).squeeze(0)
        assert bool((signs > 0).all())


def test_concept_subspace_rank_cap():
    dim = 64
    n_samples = 40
    pos = torch.randn(n_samples, dim, dtype=torch.float64) * 5.0
    neg = torch.randn(n_samples, dim, dtype=torch.float64)

    basis, chosen_k, var_ratio = concept_subspace(pos, neg, k=3, max_rank=8)
    assert chosen_k == 3
    assert basis.shape == (dim, 3)

    # If k exceeds max_rank, capped at max_rank
    basis_capped, chosen_k_capped, _ = concept_subspace(pos, neg, k=16, max_rank=8)
    assert chosen_k_capped == 8
    assert basis_capped.shape == (dim, 8)


class MockLinearBlock(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        return self.linear(x)


class MockPipe:
    """Mock pipeline for verifying collect_site_inputs hook capture."""
    def __init__(self, dim):
        self.dim = dim
        self.site_mod = nn.Linear(dim, dim)
        self.unet = nn.Sequential(self.site_mod)

    def encode_prompt(self, *args, **kwargs):
        pass


def test_collect_site_inputs_hooking():
    dim = 32
    pipe = MockPipe(dim)
    spec = UNetSpec()

    site = EditSite(module_name="unet.0", module=pipe.site_mod, input_dim=dim, role="text_kv")
    prompts = ["a painting in the style of Van Gogh", "a starry night scene"]

    # Mock spec.encode_prompts and predict
    spec.encode_prompts = lambda p, prompts: torch.randn(len(prompts), 10, dim)
    spec.predict = lambda m, latents, t, cond: m(cond)

    collected = collect_site_inputs(spec, pipe, prompts, [site], concept_phrase="Van Gogh")

    assert "unet.0" in collected
    act = collected["unet.0"]
    # Captured input dimension must match site.input_dim
    assert act.shape[1] == dim
    assert act.shape[0] > 0
    assert act.dtype == torch.float64


def test_concept_subspace_uncentered_preserves_mean_shift():
    """Verify that uncentered SVD (default) aligns with the primary concept shift direction."""
    torch.manual_seed(42)
    dim = 64
    n_samples = 50
    # Mean shift direction
    shift_dir = torch.randn(dim, 1, dtype=torch.float64)
    shift_dir /= shift_dir.norm()

    # pos has a clear mean shift along shift_dir; neg has 0 mean
    pos = torch.randn(n_samples, dim, dtype=torch.float64) * 0.1 + 5.0 * shift_dir.T
    neg = torch.randn(n_samples, dim, dtype=torch.float64) * 0.1

    # Uncentered (default)
    basis_uncentered, _, _ = concept_subspace(pos, neg, k=1, center=False)
    cos_sim_uncentered = abs(float((basis_uncentered.T @ shift_dir).item()))
    assert cos_sim_uncentered > 0.99, f"Uncentered SVD should align with shift dir, got {cos_sim_uncentered}"

    # Centered (removes mean shift)
    basis_centered, _, _ = concept_subspace(pos, neg, k=1, center=True)
    cos_sim_centered = abs(float((basis_centered.T @ shift_dir).item()))
    assert cos_sim_centered < 0.20, f"Centered SVD should discard mean shift, got {cos_sim_centered}"

