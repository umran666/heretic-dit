"""Pipeline sanity tests: verifying identity and zero-drift properties.

Tests:
1. alpha=0.0 edit leaves all weights and outputs bit-identical to base.
2. Base vs base under identical seeds yields bit-identical generations and 0.0 drift.
3. Identical image batches produce 0.0 paired LPIPS.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import pytest

from heretic_dit.architectures.sites import auto_detect_spec
from heretic_dit.eval.quality import lpips_paired
from heretic_dit.search.editing import LayerEdit, applied_edit, apply_alpha


class DummyAttentionBlock(nn.Module):
    """Small attention block mimicking cross-attention key/value projection."""

    def __init__(self, dim: int = 32):
        super().__init__()
        self.to_k = nn.Linear(dim, dim, bias=False)
        self.to_v = nn.Linear(dim, dim, bias=False)
        self.to_q = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        q = self.to_q(x)
        k = self.to_k(context)
        v = self.to_v(context)
        attn = torch.softmax(q @ k.transpose(-2, -1) / (q.shape[-1] ** 0.5), dim=-1)
        return attn @ v


def test_alpha_zero_edit_bit_identical():
    """Verify alpha=0 edit leaves weights and outputs strictly bit-identical."""
    torch.manual_seed(42)
    block = DummyAttentionBlock(dim=16)
    orig_k = block.to_k.weight.detach().clone()
    orig_v = block.to_v.weight.detach().clone()

    x = torch.randn(2, 4, 16)
    ctx = torch.randn(2, 8, 16)
    out_base = block(x, ctx)

    # Candidate directions that would normally mutate the layer
    directions = torch.randn(16, 2)
    edit_k = LayerEdit(name="to_k", weight=block.to_k.weight, alpha=0.0, directions=directions, mode="orthogonal")
    edit_v = LayerEdit(name="to_v", weight=block.to_v.weight, alpha=0.0, directions=directions, mode="orthogonal")

    with applied_edit(block, [edit_k, edit_v]):
        # Weights must be bit-identical
        assert torch.equal(block.to_k.weight, orig_k)
        assert torch.equal(block.to_v.weight, orig_v)
        # Outputs must be bit-identical
        out_edited = block(x, ctx)
        assert torch.equal(out_base, out_edited)

    # After exit, weights remain bit-identical
    assert torch.equal(block.to_k.weight, orig_k)
    assert torch.equal(block.to_v.weight, orig_v)


def test_base_vs_base_same_seed_zero_drift():
    """Verify deterministic generation yields identical outputs and 0.0 delta."""
    torch.manual_seed(12345)
    model = DummyAttentionBlock(dim=16)

    g1 = torch.Generator().manual_seed(999)
    x1 = torch.randn(2, 4, 16, generator=g1)
    ctx1 = torch.randn(2, 8, 16, generator=g1)
    out1 = model(x1, ctx1)

    g2 = torch.Generator().manual_seed(999)
    x2 = torch.randn(2, 4, 16, generator=g2)
    ctx2 = torch.randn(2, 8, 16, generator=g2)
    out2 = model(x2, ctx2)

    assert torch.equal(x1, x2)
    assert torch.equal(ctx1, ctx2)
    assert torch.equal(out1, out2)
    diff = (out1 - out2).abs().max().item()
    assert diff == 0.0


def test_identical_batches_zero_lpips():
    """Verify lpips_paired returns exactly 0.0 (or below precision floor) for identical images."""
    try:
        import lpips
    except ImportError:
        pytest.skip("lpips not installed")

    # Synthetic image batch in [0, 1]
    torch.manual_seed(42)
    images = torch.rand(4, 3, 64, 64)
    # Identical comparison
    drift = lpips_paired(images, images)
    assert drift == 0.0 or drift < 1e-6, f"LPIPS for identical images must be ~0.0, got {drift}"
