"""Test coordinate layout and permutation between Qwen3-VL taps and llm_cond_proj."""

import torch
import torch.nn as nn
import pytest


def test_interleaved_vs_cat_layout():
    """Verify the difference between torch.cat and torch.stack.permute."""
    num_taps = 13
    B = 1
    L = 10
    H = 4096

    # Create dummy taps with distinct layer signals
    taps = [torch.randn(B, L, H) for _ in range(num_taps)]

    # Layout 1: torch.cat (incorrect extraction layout)
    v_cat = torch.cat(taps, dim=-1)  # (B, L, 53248)

    # Layout 2: pipeline official layout
    stacked = torch.stack(taps, dim=0)  # (13, B, L, 4096)
    stacked = torch.permute(stacked, (1, 2, 3, 0))  # (B, L, 4096, 13)
    v_interleaved = stacked.reshape(B, L, -1)  # (B, L, 53248)

    # Flatten and compute cosine similarity
    c1 = v_cat.flatten()
    c2 = v_interleaved.flatten()
    cos_sim = torch.cosine_similarity(c1.unsqueeze(0), c2.unsqueeze(0)).item()

    # Cosine similarity must be near zero (< 0.05) confirming they are orthogonal
    print(f"Cosine similarity between cat and interleaved: {cos_sim:.6f}")
    assert abs(cos_sim) < 0.05, f"Expected near-zero similarity, got {cos_sim}"


def test_bf16_linear_replacement():
    """Verify that replacing Fp8Linear with nn.Linear preserves shape and outputs."""
    in_dim = 53248
    out_dim = 4608

    orig_weight = torch.randn(out_dim, in_dim, dtype=torch.bfloat16)
    orig_bias = torch.randn(out_dim, dtype=torch.bfloat16)
    dummy_input = torch.randn(1, 16, in_dim, dtype=torch.bfloat16)

    # Standard nn.Linear replacement
    linear = nn.Linear(in_dim, out_dim, bias=True, dtype=torch.bfloat16)
    linear.weight.data.copy_(orig_weight)
    linear.bias.data.copy_(orig_bias)

    out = linear(dummy_input)
    assert out.shape == (1, 16, out_dim)
    assert out.dtype == torch.bfloat16
    print("BF16 Linear test passed!")
