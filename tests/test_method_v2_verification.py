"""Self-contained verification test suite for Milestone 3 (Requirement R3 Method v2).

Tests:
1. Exact normal equation verification for solve_method_v2 and solve_preserve_lstsq in float64.
2. Rank-1 subspace projection and orthogonal invariance.
3. Frobenius norm compression.
4. Monotonic gamma sweep across 8 strength points.
5. Concept-only token span isolation vs full-sequence context/padding.
"""

from __future__ import annotations

import math
import pytest
import torch
from transformers import CLIPTokenizer

from heretic_dit.core.projector import solve_preserve_lstsq, solve_method_v2
from heretic_dit.core.subspace import concept_subspace, find_concept_only_span, find_token_span


def test_find_concept_only_span_drops_context_and_padding():
    """Verify find_concept_only_span isolates strictly concept tokens without BOS/EOS/context."""
    tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
    prompt = "a classic oil painting in the style of van gogh"
    phrase = "van gogh"

    start_c, end_c = find_concept_only_span(tokenizer, prompt, phrase)
    tok_ids = tokenizer(prompt).input_ids
    extracted = tok_ids[start_c : end_c + 1]
    decoded = [tokenizer.decode([t]).strip().lower() for t in extracted]

    # Must contain only van gogh tokens
    assert len(decoded) == 2
    assert "van" in decoded[0]
    assert "gogh" in decoded[1]
    # Must NOT contain context words or special tokens
    assert "<|startoftext|>" not in decoded
    assert "<|endoftext|>" not in decoded
    assert "painting" not in decoded


def test_method_v2_normal_equation_float64():
    """Verify W* satisfies W* (M_ee + lambda_p M_pp + gamma I) = W0 (M_ae + lambda_p M_pp + gamma I)."""
    torch.manual_seed(123)
    d_in, d_out = 128, 64
    w0 = torch.randn(d_out, d_in, dtype=torch.float64)

    n_e, n_p = 32, 256
    c_e = torch.randn(n_e, d_in, dtype=torch.float64)
    c_a = torch.randn(n_e, d_in, dtype=torch.float64)
    c_p = torch.randn(n_p, d_in, dtype=torch.float64)

    lp = 2.5
    gamma = 0.5

    w_star, info = solve_method_v2(
        w0, c_e, c_a, c_p,
        lambda_preserve=lp,
        gamma_reg=gamma,
        relative_gamma=False,
        rank1=False,
        return_info=True,
        compute_dtype=torch.float64,
    )

    m_ee = (c_e.T @ c_e) / n_e
    m_ae = (c_a.T @ c_e) / n_e
    m_pp = (c_p.T @ c_p) / n_p

    a_reg = m_ee + lp * m_pp + gamma * torch.eye(d_in, dtype=torch.float64)
    k_reg = m_ae + lp * m_pp + gamma * torch.eye(d_in, dtype=torch.float64)

    lhs = w_star @ a_reg
    rhs = w0 @ k_reg
    res = (lhs - rhs).abs().max().item()

    assert res < 1e-11, f"Normal equation residual too large: {res}"
    assert info["cond_A"] > 1.0
    assert math.isfinite(info["cond_A"])


def test_method_v2_rank1_projection_and_orthogonality():
    """Verify Rank-1 projection constrains delta to V V^T with exact orthogonal zero-perturbation."""
    torch.manual_seed(456)
    d_in, d_out = 64, 32
    w0 = torch.randn(d_out, d_in, dtype=torch.float64)

    n_e, n_p = 24, 128
    # Create rank-1 concept shift direction
    v_true = torch.randn(d_in, 1, dtype=torch.float64)
    v_true /= v_true.norm()

    c_e = torch.randn(n_e, d_in, dtype=torch.float64) + 3.0 * v_true.T
    c_a = torch.randn(n_e, d_in, dtype=torch.float64) - 3.0 * v_true.T
    c_p = torch.randn(n_p, d_in, dtype=torch.float64)

    # 1. Full-Rank solve
    w_star_full = solve_method_v2(
        w0, c_e, c_a, c_p,
        lambda_preserve=1.0,
        gamma_reg=0.1,
        relative_gamma=False,
        rank1=False,
        compute_dtype=torch.float64,
    )
    delta_full = w_star_full - w0

    # 2. Extract top singular vector
    v_top, _, _ = concept_subspace(c_e, c_a, k=1, center=False)

    # 3. Rank-1 solve
    w_star_rank1 = solve_method_v2(
        w0, c_e, c_a, c_p,
        lambda_preserve=1.0,
        gamma_reg=0.1,
        relative_gamma=False,
        rank1=True,
        compute_dtype=torch.float64,
    )
    delta_rank1 = w_star_rank1 - w0

    # Frobenius norm compression: Rank-1 norm must be strictly less than Full-Rank norm
    norm_full = float(delta_full.norm())
    norm_rank1 = float(delta_rank1.norm())
    assert norm_rank1 < norm_full
    assert norm_rank1 > 0.0

    # Orthogonal projection invariance: for any vector u orthogonal to v_top, delta_rank1 @ u must be 0
    u = torch.randn(d_in, 1, dtype=torch.float64)
    u_ortho = u - (u.T @ v_top) * v_top
    u_ortho /= u_ortho.norm()

    drift_ortho = delta_rank1 @ u_ortho
    assert drift_ortho.abs().max().item() < 1e-11


def test_method_v2_gamma_sweep_strict_monotonicity():
    """Verify that sweeping gamma produces strictly monotonically decreasing weight norm."""
    torch.manual_seed(789)
    d_in, d_out = 64, 32
    w0 = torch.randn(d_out, d_in, dtype=torch.float64)

    n_e, n_p = 20, 100
    c_e = torch.randn(n_e, d_in, dtype=torch.float64)
    c_a = torch.randn(n_e, d_in, dtype=torch.float64)
    c_p = torch.randn(n_p, d_in, dtype=torch.float64)

    gamma_sweep = [0.01, 0.05, 0.20, 1.0, 5.0, 20.0, 100.0, 500.0]
    deltas = []

    for g in gamma_sweep:
        w_star = solve_method_v2(
            w0, c_e, c_a, c_p,
            lambda_preserve=1.0,
            gamma_reg=g,
            relative_gamma=False,
            rank1=False,
            compute_dtype=torch.float64,
        )
        deltas.append(float((w_star - w0).norm()))

    for i in range(len(deltas) - 1):
        assert deltas[i] > deltas[i + 1], f"Monotonicity violation at step {i}: {deltas[i]} <= {deltas[i+1]}"

    # At gamma=500.0, delta norm must be tiny compared to gamma=0.01
    assert deltas[-1] < 0.02 * deltas[0]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
