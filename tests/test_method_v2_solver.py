"""Unit tests for Method v2 (Concept-Span Identity Regularizer & Rank-1/Full-Rank Solvers)."""

import math
import pytest
import torch
import torch.nn as nn

from heretic_dit.core.projector import solve_preserve_lstsq


def test_method_v2_formula_exact_match():
    """Verify solve_preserve_lstsq with relative_gamma=False matches closed-form resolvent."""
    torch.manual_seed(42)
    d_in = 32
    d_out = 16
    n_e = 8
    n_p = 10

    W0 = torch.randn(d_out, d_in, dtype=torch.float64)
    C_e = torch.randn(n_e, d_in, dtype=torch.float64)
    C_a = torch.randn(n_e, d_in, dtype=torch.float64)
    C_p = torch.randn(n_p, d_in, dtype=torch.float64)

    lp = 2.0
    gamma = 5.0

    # Manual analytical calculation
    M_ee = (C_e.T @ C_e) / n_e
    M_ae = (C_a.T @ C_e) / n_e
    M_pp = (C_p.T @ C_p) / n_p

    eye = torch.eye(d_in, dtype=torch.float64)
    A_reg = M_ee + lp * M_pp + gamma * eye
    K_reg = M_ae + lp * M_pp + gamma * eye
    W_star_analytic = W0 @ K_reg @ torch.linalg.inv(A_reg)

    # Solve via projector
    W_star_solved = solve_preserve_lstsq(
        W0,
        C_e,
        C_a,
        C_p,
        lambda_preserve=lp,
        gamma_reg=gamma,
        relative_gamma=False,
        compute_dtype=torch.float64,
    )

    diff = (W_star_analytic - W_star_solved).abs().max().item()
    assert diff < 1e-10, f"Max difference {diff} exceeds tolerance"


def test_method_v2_rank1_projection():
    """Verify Rank-1 variant Delta W * V V^T has rank 1 and projects onto V."""
    torch.manual_seed(42)
    d_in = 32
    d_out = 16
    n_e = 8

    W0 = torch.randn(d_out, d_in, dtype=torch.float64)
    C_e = torch.randn(n_e, d_in, dtype=torch.float64)
    C_a = torch.randn(n_e, d_in, dtype=torch.float64)

    # Top eigenvector of M_ee
    M_ee = (C_e.T @ C_e) / n_e
    vals, vecs = torch.linalg.eigh(M_ee)
    V_top = vecs[:, -1:]  # (d_in, 1)

    W_star_r1 = solve_preserve_lstsq(
        W0,
        C_e,
        C_a,
        lambda_preserve=0.0,
        gamma_reg=1.0,
        relative_gamma=False,
        subspace_projection=V_top,
        compute_dtype=torch.float64,
    )

    delta_r1 = W_star_r1 - W0
    rank = torch.linalg.matrix_rank(delta_r1).item()
    assert rank <= 1, f"Expected rank <= 1, got {rank}"

    # Verify delta is orthogonal to any vector perpendicular to V_top
    V_perp = vecs[:, :-1]  # all other eigenvectors
    ortho_proj = delta_r1 @ V_perp
    assert ortho_proj.abs().max().item() < 1e-10


def test_method_v2_large_gamma_convergence_to_base():
    """Verify that as gamma -> infty, W* -> W0 and ||Delta W|| -> 0 monotonically."""
    torch.manual_seed(42)
    d_in = 24
    d_out = 12
    n_e = 6

    W0 = torch.randn(d_out, d_in, dtype=torch.float64)
    C_e = torch.randn(n_e, d_in, dtype=torch.float64)
    C_a = torch.randn(n_e, d_in, dtype=torch.float64)

    gammas = [0.1, 1.0, 10.0, 100.0, 1000.0]
    delta_norms = []

    for g in gammas:
        W_star = solve_preserve_lstsq(
            W0,
            C_e,
            C_a,
            lambda_preserve=0.0,
            gamma_reg=g,
            relative_gamma=False,
            compute_dtype=torch.float64,
        )
        norm = (W_star - W0).norm().item()
        delta_norms.append(norm)

    # Verify strict monotonic decrease of ||Delta W|| as gamma increases
    for i in range(len(delta_norms) - 1):
        assert delta_norms[i] > delta_norms[i + 1], f"Non-monotonic norm at gamma={gammas[i]}: {delta_norms}"

    assert delta_norms[-1] < 0.05, f"Expected near-zero delta at gamma=1000, got {delta_norms[-1]}"
