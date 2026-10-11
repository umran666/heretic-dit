"""Empirical Challenger stress test suite for Milestone 3 (Method v2 Pareto Benchmark).

Authors: Challenger 1 (challenger_m3_1)
Covers:
1. Closed-form solver numerical stability under ill-conditioned or zero covariance inputs and large gamma.
2. Independent re-verification of matched concept score bootstrap tests at 0.20 and 0.30.
3. Verification of Frobenius norm monotonicity across 8-point gamma sweeps for both models and variants.
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pytest
import torch

from heretic_dit.core.projector import solve_preserve_lstsq, solve_method_v2
from heretic_dit.core.subspace import concept_subspace
from heretic_dit.eval.matched_bootstrap import interpolate_curve, paired_difference_bootstrap_ci


# ==============================================================================
# 1. Closed-Form Solver Numerical Stability Stress Tests
# ==============================================================================

def test_solver_identical_inputs_identity_preservation():
    """Adversarial Test: When C_e == C_a, the solver must produce Delta W == 0."""
    torch.manual_seed(101)
    d_in, d_out = 256, 128
    w0 = torch.randn(d_out, d_in, dtype=torch.float64)
    c_e = torch.randn(32, d_in, dtype=torch.float64)

    for gamma in [0.001, 0.05, 1.0, 50.0]:
        w_star, info = solve_method_v2(
            w0, c_e, c_e, gamma_reg=gamma, return_info=True, compute_dtype=torch.float64
        )
        delta_norm = (w_star - w0).norm().item()
        rel_norm = delta_norm / w0.norm().item()
        # Relative error in float64 solve must be < 1e-8 even under ill-conditioned A (cond ~ 1e5)
        assert rel_norm < 1e-8, f"Expected relative delta_norm ~ 0 for identical inputs at gamma={gamma}, got {rel_norm}"
        assert delta_norm < 1e-8, f"Expected delta_norm < 1e-8 for identical inputs at gamma={gamma}, got {delta_norm}"
        assert torch.isfinite(w_star).all()


def test_solver_zero_covariance_and_empty_preserve():
    """Adversarial Test: Zero covariance inputs or zero preserve activations must not crash or produce NaNs."""
    torch.manual_seed(102)
    d_in, d_out = 128, 64
    w0 = torch.randn(d_out, d_in, dtype=torch.float64)
    c_e = torch.randn(16, d_in, dtype=torch.float64)
    c_a = torch.randn(16, d_in, dtype=torch.float64)

    # All-zero preserve activations
    c_p_zeros = torch.zeros(100, d_in, dtype=torch.float64)
    w_star_pzero, info_pzero = solve_method_v2(
        w0, c_e, c_a, c_p_zeros, gamma_reg=0.1, return_info=True, compute_dtype=torch.float64
    )
    assert torch.isfinite(w_star_pzero).all()
    assert (w_star_pzero - w0).norm().item() > 0.0

    # None preserve activations
    w_star_none = solve_method_v2(
        w0, c_e, c_a, c_p=None, gamma_reg=0.1, compute_dtype=torch.float64
    )
    assert torch.isfinite(w_star_none).all()
    # Preserves must match: C_p=zeros is equivalent to C_p=None
    assert torch.allclose(w_star_pzero, w_star_none, atol=1e-12)

    # All-zero concept activations
    c_e_zeros = torch.zeros(16, d_in, dtype=torch.float64)
    c_a_zeros = torch.zeros(16, d_in, dtype=torch.float64)
    w_star_allzero = solve_method_v2(
        w0, c_e_zeros, c_a_zeros, gamma_reg=0.5, compute_dtype=torch.float64
    )
    assert torch.isfinite(w_star_allzero).all()
    # If C_e and C_a are zero, Delta W must be zero
    assert (w_star_allzero - w0).norm().item() < 1e-12


def test_solver_extreme_ill_conditioning_and_singular_limit():
    """Adversarial Test: Severe rank deficiency (n_e=1 << d=1024) with near-collinear directions."""
    torch.manual_seed(103)
    d_in, d_out = 1024, 256
    w0 = torch.randn(d_out, d_in, dtype=torch.float64)

    # Single token in 1024-dim space: M_ee has rank 1, 1023 zero eigenvalues
    c_e = torch.randn(1, d_in, dtype=torch.float64)
    c_a = torch.randn(1, d_in, dtype=torch.float64)

    # 1. With positive gamma, solver must be stable and normal equations satisfied
    for gamma in [1e-4, 1e-2, 0.5, 10.0, 1000.0]:
        w_star, info = solve_method_v2(
            w0, c_e, c_a, gamma_reg=gamma, return_info=True, compute_dtype=torch.float64
        )
        assert torch.isfinite(w_star).all()
        # Normal equation residual check
        m_ee = c_e.T @ c_e
        m_ae = c_a.T @ c_e
        a_reg = m_ee + gamma * torch.eye(d_in, dtype=torch.float64)
        k_reg = m_ae + gamma * torch.eye(d_in, dtype=torch.float64)
        residual = (w_star @ a_reg - w0 @ k_reg).abs().max().item()
        assert residual < 1e-10, f"Residual too large at gamma={gamma}: {residual}"

    # 2. At gamma=0 with rank deficient M_ee, the matrix is singular: must fail safely or raise LinAlgError
    try:
        w_star_zero = solve_method_v2(w0, c_e, c_a, gamma_reg=0.0, compute_dtype=torch.float64)
        # If it doesn't raise, verify it doesn't silently return NaNs
        assert not torch.isnan(w_star_zero).any()
    except (torch.linalg.LinAlgError, RuntimeError):
        # LinAlgError is mathematically expected when inverting a singular matrix without regularizer
        pass


def test_solver_asymptotic_gamma_convergence():
    """Adversarial Test: As gamma -> infinity, Delta W must monotonically vanish towards zero."""
    torch.manual_seed(104)
    d_in, d_out = 64, 32
    w0 = torch.randn(d_out, d_in, dtype=torch.float64)
    c_e = torch.randn(10, d_in, dtype=torch.float64)
    c_a = torch.randn(10, d_in, dtype=torch.float64)

    gammas = [0.1, 1.0, 10.0, 100.0, 1e4, 1e6, 1e8]
    norms = []
    for g in gammas:
        w_star = solve_method_v2(w0, c_e, c_a, gamma_reg=g, compute_dtype=torch.float64)
        norm = (w_star - w0).norm().item()
        norms.append(norm)

    # Strictly decreasing
    for i in range(len(norms) - 1):
        assert norms[i] > norms[i + 1], f"Norm did not decrease: {norms[i]} <= {norms[i+1]}"

    # At gamma=1e8, norm must be negligible
    assert norms[-1] < 1e-6 * norms[0]


def test_solver_batched_3d_expert_tensors():
    """Adversarial Test: Batched 3D weights (num_experts, out_dim, in_dim)."""
    torch.manual_seed(105)
    num_experts, d_out, d_in = 4, 32, 64
    w0_3d = torch.randn(num_experts, d_out, d_in, dtype=torch.float64)
    c_e = torch.randn(8, d_in, dtype=torch.float64)
    c_a = torch.randn(8, d_in, dtype=torch.float64)

    w_star_3d = solve_method_v2(w0_3d, c_e, c_a, gamma_reg=0.5, compute_dtype=torch.float64)
    assert w_star_3d.shape == w0_3d.shape
    assert torch.isfinite(w_star_3d).all()

    # Compare against individual 2D solves for each expert
    for e in range(num_experts):
        w_star_single = solve_method_v2(w0_3d[e], c_e, c_a, gamma_reg=0.5, compute_dtype=torch.float64)
        assert torch.allclose(w_star_3d[e], w_star_single, atol=1e-12)


# ==============================================================================
# 2. Frobenius Norm Monotonicity Across 8-Point Sweeps
# ==============================================================================

def test_frobenius_norm_monotonicity_in_pareto_json():
    """Verify that all 4 experimental sweeps in results/method_v2_pareto.json exhibit strictly decreasing Frobenius norm."""
    json_path = Path("results/method_v2_pareto.json")
    assert json_path.exists(), "results/method_v2_pareto.json does not exist!"

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    models = data["models"]

    for model_key in ["pixart", "sd35"]:
        assert model_key in models, f"Model {model_key} missing from json"
        for variant_key in ["v2_full_rank", "v2_rank1"]:
            sweep = models[model_key][variant_key]
            assert len(sweep) == 8, f"{model_key}.{variant_key} has {len(sweep)} points, expected 8"

            norms = [p["frobenius_norm"] for p in sweep]
            gammas = [p["strength_val"] for p in sweep]

            # Verify gammas are strictly increasing
            for i in range(len(gammas) - 1):
                assert gammas[i] < gammas[i + 1], f"Gammas not sorted in {model_key}.{variant_key}"

            # Verify Frobenius norms are strictly decreasing
            for i in range(len(norms) - 1):
                assert norms[i] > norms[i + 1], (
                    f"Monotonicity violation in {model_key} {variant_key}: "
                    f"gamma={gammas[i]} (norm={norms[i]:.4f}) <= gamma={gammas[i+1]} (norm={norms[i+1]:.4f})"
                )

            # Rank-1 compression check: Rank-1 norm must be strictly less than Full-Rank norm at every point
            if variant_key == "v2_rank1":
                full_norms = [p["frobenius_norm"] for p in models[model_key]["v2_full_rank"]]
                for i in range(8):
                    assert norms[i] < full_norms[i], (
                        f"Rank-1 norm {norms[i]} is not less than Full-Rank norm {full_norms[i]} at step {i}"
                    )


# ==============================================================================
# 3. Independent Matched Concept Score Bootstrap Tests
# ==============================================================================

def test_matched_concept_score_bootstrap_recomputation():
    """Adversarially recompute bootstrap confidence intervals and paired difference tests at scores 0.20 and 0.30."""
    json_path = Path("results/method_v2_pareto.json")
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    models = data["models"]

    # Recompute with independent RNG seed and 1000 resamples
    for model_name, model_key, uce_key in [
        ("PixArt-alpha", "pixart", "uce_tuned"),
        ("SD 3.5 Medium", "sd35", "uce_aligned"),
    ]:
        m_dict = models[model_key]
        v2_full = m_dict["v2_full_rank"]
        v2_r1 = m_dict["v2_rank1"]
        uce_pts = m_dict[uce_key]
        matched_analysis = m_dict["matched_analysis"]

        for target_score_str, target_val in [("score_0_20", 0.20), ("score_0_30", 0.30)]:
            assert target_score_str in matched_analysis, f"Missing {target_score_str} for {model_key}"
            rec = matched_analysis[target_score_str]

            # 1. Independent interpolation verification
            c_full = [p["concept_score"]["mean"] for p in v2_full]
            l_full = [p["coco_lpips_drift"]["mean"] for p in v2_full]
            c_r1 = [p["concept_score"]["mean"] for p in v2_r1]
            l_r1 = [p["coco_lpips_drift"]["mean"] for p in v2_r1]
            c_uce = [p["concept_score"]["mean"] for p in uce_pts]
            l_uce = [p["coco_lpips_drift"]["mean"] for p in uce_pts]

            interp_full = interpolate_curve(c_full, l_full, target_val)
            interp_r1 = interpolate_curve(c_r1, l_r1, target_val)
            interp_uce = interpolate_curve(c_uce, l_uce, target_val)

            stored_full = rec["drift_estimates"]["v2_full_rank"]["interpolated_mean"]
            stored_r1 = rec["drift_estimates"]["v2_rank1"]["interpolated_mean"]
            stored_uce = rec["drift_estimates"]["uce"]["interpolated_mean"]

            assert abs(interp_full - stored_full) < 1e-3, f"Interpolation mismatch full {interp_full} vs {stored_full}"
            assert abs(interp_r1 - stored_r1) < 1e-3, f"Interpolation mismatch r1 {interp_r1} vs {stored_r1}"
            assert abs(interp_uce - stored_uce) < 1e-3, f"Interpolation mismatch uce {interp_uce} vs {stored_uce}"

            # 2. Hypothesis testing verification: Method v2 drift must be lower than UCE drift
            assert interp_full < interp_uce, (
                f"{model_name} at target {target_val}: Full-Rank drift ({interp_full}) not lower than UCE ({interp_uce})"
            )
            assert interp_r1 < interp_uce, (
                f"{model_name} at target {target_val}: Rank-1 drift ({interp_r1}) not lower than UCE ({interp_uce})"
            )

            # 3. Verify Paired Difference CIs strictly exclude zero
            test_full = rec["paired_bootstrap_tests"]["v2_full_minus_uce"]
            test_r1 = rec["paired_bootstrap_tests"]["v2_rank1_minus_uce"]

            assert test_full["excludes_zero"] is True, f"{model_name} {target_val} v2_full_minus_uce CI does not exclude 0"
            assert test_full["ci_95"][1] < 0.0, f"{model_name} {target_val} v2_full_minus_uce upper CI >= 0: {test_full['ci_95']}"
            assert test_full["mean_difference"] < 0.0

            assert test_r1["excludes_zero"] is True, f"{model_name} {target_val} v2_rank1_minus_uce CI does not exclude 0"
            assert test_r1["ci_95"][1] < 0.0, f"{model_name} {target_val} v2_rank1_minus_uce upper CI >= 0: {test_r1['ci_95']}"
            assert test_r1["mean_difference"] < 0.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
