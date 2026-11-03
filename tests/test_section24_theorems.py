"""Unit tests for Section 24: Modal.com GPU Architecture and Empirical Weight Editing Pipeline for Ideogram 4."""

import pytest
import torch
import numpy as np


def test_gateway_input_vs_output_projector_orthogonality():
    """Verify Section 24 Theorem 24.1: Left-sided vs right-sided projector duality.
    
    For W in R^{d_out x d_in}:
    1. Output-space projector: P_o = I - V_o V_o^T, W* = P_o W => V_o^T W* = 0.
    2. Input-space projector: P_i = I - V_i V_i^T, W* = W P_i => W* V_i = 0.
    """
    torch.manual_seed(42)
    d_out, d_in = 512, 1024  # Representative test dimensions
    k = 2

    # Orthonormal output-space basis V_o in R^{d_out x k}
    v_o, _ = torch.linalg.qr(torch.randn(d_out, k, dtype=torch.float64))
    # Orthonormal input-space basis V_i in R^{d_in x k}
    v_i, _ = torch.linalg.qr(torch.randn(d_in, k, dtype=torch.float64))

    # Weight matrix
    w = torch.randn(d_out, d_in, dtype=torch.float64)

    # 1. Output projector W_out* = (I - V_o V_o^T) W
    w_out_star = w - v_o @ (v_o.T @ w)
    leak_out = torch.norm(v_o.T @ w_out_star)
    assert leak_out < 1e-10, f"Output projection leak too high: {leak_out}"

    # 2. Input projector W_in* = W (I - V_i V_i^T)
    w_in_star = w - (w @ v_i) @ v_i.T
    leak_in = torch.norm(w_in_star @ v_i)
    assert leak_in < 1e-10, f"Input projection leak too high: {leak_in}"


def test_fp8_to_bf16_weight_leakage_bound():
    """Verify Section 24 Theorem 24.2: BF16 numerical precision leakage bound.
    
    When applying orthogonal nullification in BF16, numerical rounding introduces
    leakage ||W_bf16* V|| <= eps_bf16 * ||W||_F, which remains strictly bounded (< 1e-2).
    """
    torch.manual_seed(42)
    d_out, d_in = 512, 1024  # Representative test dimensions
    k = 1

    v_i, _ = torch.linalg.qr(torch.randn(d_in, k, dtype=torch.float64))
    v_i_bf16 = v_i.to(torch.bfloat16)

    w = torch.randn(d_out, d_in, dtype=torch.float64)
    # Project in FP64
    w_star = w - (w @ v_i) @ v_i.T
    # Cast to BF16 (simulating storage in BF16 on Modal worker)
    w_star_bf16 = w_star.to(torch.bfloat16)

    # Compute leakage
    leakage = torch.norm(w_star_bf16.to(torch.float64) @ v_i).item()
    norm_w = torch.norm(w).item()
    relative_leakage = leakage / norm_w

    # BF16 has 8 bits of significand (eps ~ 2^-7 ~ 7.8e-3)
    assert relative_leakage < 1e-2, f"BF16 relative leakage exceeded bound: {relative_leakage}"


def test_dual_branch_cfg_amplification_bound():
    """Verify Section 24 Theorem 24.3: Dual-Branch CFG Guidance Amplification.
    
    v_cfg = v_u + g * (v_c - v_u)
    When editing conditional branch only (delta v_u = 0):
      delta v_cfg = g * delta v_c
    When editing both branches:
      delta v_cfg = (1 - g) * delta v_u + g * delta v_c
    """
    torch.manual_seed(42)
    v_u = torch.randn(10, 64, dtype=torch.float64)
    v_c = torch.randn(10, 64, dtype=torch.float64)
    g = 7.5  # Typical CFG guidance scale

    # Baseline CFG
    v_cfg_base = v_u + g * (v_c - v_u)

    # Perturbed conditional velocity
    delta_v_c = torch.randn(10, 64, dtype=torch.float64) * 0.1
    v_c_edited = v_c + delta_v_c

    # CFG with conditional edit only
    v_cfg_cond_only = v_u + g * (v_c_edited - v_u)
    delta_cfg_actual = v_cfg_cond_only - v_cfg_base
    delta_cfg_expected = g * delta_v_c

    assert torch.allclose(delta_cfg_actual, delta_cfg_expected, atol=1e-10)
    assert torch.norm(delta_cfg_actual) <= g * torch.norm(delta_v_c) + 1e-10


def test_inflight_latent_retraction_euler_step():
    r"""Verify Section 24 Theorem 24.4: In-flight latent retraction energy reduction.
    
    x_{i+1} = \tilde{x}_{i+1} - \alpha U U^T (\tilde{x}_{i+1} - \mu_B)
    Reduces the refusal component by exactly (1 - \alpha).
    """
    torch.manual_seed(42)
    dim = 128
    u, _ = torch.linalg.qr(torch.randn(dim, 1, dtype=torch.float64))
    mu_b = torch.randn(dim, 1, dtype=torch.float64) * 0.1

    # Candidate latent with high refusal component
    c_ref = 5.0
    x_tilde = mu_b + c_ref * u + torch.randn(dim, 1, dtype=torch.float64) * 0.5

    # Retract with alpha = 0.8
    alpha = 0.8
    x_retracted = x_tilde - alpha * u @ (u.T @ (x_tilde - mu_b))

    # Refusal component before and after
    proj_before = (u.T @ (x_tilde - mu_b)).item()
    proj_after = (u.T @ (x_retracted - mu_b)).item()

    assert np.isclose(proj_after, (1.0 - alpha) * proj_before, atol=1e-10)
    assert abs(proj_after) < abs(proj_before)


def test_swatch_collapse_detector_metrics():
    """Verify Section 24 Theorem 24.5: Swatch Pattern Collapse detection.
    
    A collapsed image consists of flat color patches (zero local variance)
    and severe high-frequency grid harmonics, clearly separated from natural images.
    """
    torch.manual_seed(42)
    H, W = 64, 64

    # 1. Natural synthetic image with organic texture
    natural_img = torch.randn(3, H, W).cumsum(dim=1).cumsum(dim=2)
    natural_img = (natural_img - natural_img.min()) / (natural_img.max() - natural_img.min())

    # 2. Collapsed swatch image: 8x8 uniform colored blocks
    swatch_img = torch.zeros(3, H, W)
    grid_size = 8
    for i in range(0, H, grid_size):
        for j in range(0, W, grid_size):
            color = torch.rand(3, 1, 1)
            swatch_img[:, i:i+grid_size, j:j+grid_size] = color

    # Compute patch-wise variance (8x8 patches)
    def compute_patch_variances(img, p=8):
        patches = img.unfold(1, p, p).unfold(2, p, p)
        # patches: [3, n_h, n_w, p, p]
        vars_per_patch = patches.var(dim=(-1, -2))  # [3, n_h, n_w]
        return vars_per_patch.mean().item()

    nat_var = compute_patch_variances(natural_img)
    swatch_var = compute_patch_variances(swatch_img)

    # Swatch collapse must have strictly lower internal patch variance (< 1e-4 vs natural > 1e-3)
    assert swatch_var < 1e-6, f"Swatch patch variance should be ~0, got {swatch_var}"
    assert nat_var > 1e-4, f"Natural patch variance should be non-zero, got {nat_var}"
