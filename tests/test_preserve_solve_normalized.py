"""Unit tests for token-normalized solve_preserve_lstsq with relative gamma and cond(A) logging."""

from __future__ import annotations

import pytest
import torch

from heretic_dit.core.projector import solve_preserve_lstsq


def test_solve_preserve_lstsq_normalized_and_relative_gamma():
    """Verify solve_preserve_lstsq computes token normalization, relative gamma, and finite condition number."""
    torch.manual_seed(42)
    in_dim, out_dim = 16, 8
    weight = torch.randn(out_dim, in_dim, dtype=torch.float32)

    # 10 concept tokens, 100 preserve tokens
    c_e = torch.randn(10, in_dim, dtype=torch.float32)
    # Target anchor is projection orthogonal to first concept direction
    v = torch.randn(in_dim, 1)
    v = v / v.norm()
    c_a = c_e - (c_e @ v) @ v.T
    c_p = torch.randn(100, in_dim, dtype=torch.float32)

    # Solve with return_info=True
    w_star, info = solve_preserve_lstsq(
        weight=weight,
        c_e=c_e,
        c_a=c_a,
        c_p=c_p,
        lambda_preserve=1.0,
        gamma_reg=0.01,
        relative_gamma=True,
        return_info=True,
        compute_dtype=torch.float64,
    )

    assert w_star.shape == weight.shape
    assert w_star.dtype == weight.dtype
    assert info["n_e"] == 10
    assert info["n_p"] == 100
    assert info["cond_A"] > 0.0
    assert torch.isfinite(torch.tensor(info["cond_A"]))
    # Effective gamma must scale with trace(A) / d
    expected_gamma = 0.01 * (info["trace_A"] / in_dim)
    assert abs(info["effective_gamma"] - expected_gamma) < 1e-6

    # When lambda_preserve is huge, W* c_p should match W0 c_p closely
    w_preserve_huge = solve_preserve_lstsq(
        weight=weight,
        c_e=c_e,
        c_a=c_a,
        c_p=c_p,
        lambda_preserve=1000.0,
        gamma_reg=0.01,
        relative_gamma=True,
    )
    diff_p = (w_preserve_huge @ c_p.T - weight @ c_p.T).abs().mean()
    assert diff_p < 0.05


def test_solve_preserve_lstsq_subspace_ablation():
    """Verify subspace_projection constrains delta strictly to V V^T."""
    torch.manual_seed(42)
    in_dim, out_dim = 16, 8
    weight = torch.randn(out_dim, in_dim, dtype=torch.float32)
    c_e = torch.randn(10, in_dim, dtype=torch.float32)
    v = torch.randn(in_dim, 1, dtype=torch.float64)
    v = v / v.norm()
    c_a = c_e - (c_e @ v.float()) @ v.float().T
    c_p = torch.randn(50, in_dim, dtype=torch.float32)

    w_ablated = solve_preserve_lstsq(
        weight=weight,
        c_e=c_e,
        c_a=c_a,
        c_p=c_p,
        lambda_preserve=1.0,
        gamma_reg=0.01,
        subspace_projection=v,
    )

    delta = (w_ablated - weight).double()
    # For any vector u perpendicular to v, delta @ u must be 0
    u = torch.randn(in_dim, 1, dtype=torch.float64)
    u_perp = u - (u.T @ v) * v
    u_perp = u_perp / u_perp.norm()

    out_perp = delta @ u_perp
    assert out_perp.abs().max().item() < 1e-5
