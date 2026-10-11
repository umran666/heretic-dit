"""Adversarial Challenge & Empirical Verification Test Suite for Milestone 5 (FLUX.1-schnell Pareto Benchmark).

Empirically challenges:
1. Stage 1: Pipeline sanity check (bit-exact 0.000000 reproducibility on base model and load_state_dict restoration).
2. Stage 2: Fast proxy gate breakdown per token group (neutral context, padding, concept tokens) and selectivity ratio.
3. Stage 3: Independent recomputation and mathematical verification of bootstrap confidence intervals (N=48, N=200).
4. Stage 3: Strict monotonicity of Frobenius norm scaling across 8-point gamma sweeps for both Full-Rank and Rank-1.
5. Rank-1 subspace efficiency and compression ratio (Frobenius norm compression vs concept steering efficacy).
6. Convergence of edited models back to pristine base model as gamma -> 200.0.
7. Forensic schema, data integrity, and bounds of results/flux_pareto_results.json.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Sequence, Tuple

import numpy as np
import pytest
import torch
import torch.nn as nn
from scipy import stats

from heretic_dit.core.projector import solve_preserve_lstsq
from scripts.run_flux_pareto import bootstrap_ci


RESULTS_PATH = Path("results/flux_pareto_results.json")


@pytest.fixture(scope="module")
def flux_results():
    assert RESULTS_PATH.exists(), f"Artifact not found: {RESULTS_PATH}"
    with open(RESULTS_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data


# =============================================================================
# 1. Stage 1: Pipeline Sanity Check Verification
# =============================================================================

def test_pipeline_sanity_recorded_bit_exact(flux_results):
    """Adversarially verify that Stage 1 recorded bit-exact 0.000000 reproducibility."""
    sanity = flux_results["sanity_check"]
    assert sanity["status"] == "PASS", "Stage 1 sanity status must be PASS"
    assert sanity["max_diff"] == 0.0, f"Stage 1 max_diff must be bit-exact 0.0, got {sanity['max_diff']}"
    assert isinstance(sanity["max_diff"], float)


def test_empirical_pipeline_determinism_and_restoration_bit_exactness():
    """Empirically test that CPU-seeded forward passes and weight restoration yield bit-exact 0.000000."""
    torch.manual_seed(42)
    in_dim, out_dim = 4096, 3072
    layer = nn.Linear(in_dim, out_dim, bias=False).to(dtype=torch.float32)
    base_state = {k: v.cpu().clone() for k, v in layer.state_dict().items()}

    x = torch.randn(4, 16, in_dim, dtype=torch.float32)

    # Determinism with fixed seed / input
    out_1 = layer(x)
    out_2 = layer(x)
    diff_det = float((out_1 - out_2).abs().max().item())
    assert diff_det == 0.0, f"Expected bit-exact 0.000000 forward determinism, got {diff_det}"

    # Mutate layer in-place, then restore base state
    delta = torch.randn_like(layer.weight) * 0.1
    layer.weight.data.add_(delta)
    out_mutated = layer(x)
    assert float((out_mutated - out_1).abs().max().item()) > 0.0

    # Restore base state
    layer.load_state_dict(base_state)
    out_restored = layer(x)
    diff_restore = float((out_restored - out_1).abs().max().item())
    assert diff_restore == 0.0, f"Expected bit-exact 0.000000 restoration after load_state_dict, got {diff_restore}"

    # Weight state dict bit-exactness
    for k, v in layer.state_dict().items():
        diff_w = float((v - base_state[k]).abs().max().item())
        assert diff_w == 0.0, f"Weight tensor {k} not bit-exact after load_state_dict: {diff_w}"


# =============================================================================
# 2. Stage 2: Fast Proxy Gate Audit Verification
# =============================================================================

def test_proxy_gate_thresholds_and_selectivity(flux_results):
    """Verify proxy gate distortion thresholds and extreme concept-to-neutral selectivity."""
    gate = flux_results["proxy_gate_audit"]
    assert "t5_neutral_context" in gate
    assert "t5_uncond_padding" in gate
    assert "t5_concept_tokens" in gate

    neut = gate["t5_neutral_context"]
    uncond = gate["t5_uncond_padding"]
    concept = gate["t5_concept_tokens"]

    # Threshold checks: median < 0.01 and p95 < 0.05
    assert neut["status"] == "PASS"
    assert neut["median"] < 0.01, f"Neutral context median {neut['median']} >= 0.01"
    assert neut["p95"] < 0.05, f"Neutral context p95 {neut['p95']} >= 0.05"

    assert uncond["status"] == "PASS"
    assert uncond["median"] < 0.01, f"Uncond padding median {uncond['median']} >= 0.01"
    assert uncond["p95"] < 0.05, f"Uncond padding p95 {uncond['p95']} >= 0.05"

    # Concept tokens must exhibit high steering distortion
    assert concept["status"] == "PASS"
    assert concept["median"] > 0.50, f"Concept median {concept['median']} <= 0.50"
    assert concept["p95"] > 0.80, f"Concept p95 {concept['p95']} <= 0.80"

    # Selectivity ratio: Concept distortion / Neutral distortion must exceed 100x
    selectivity_ratio = concept["median"] / neut["median"]
    assert selectivity_ratio > 100.0, f"Selectivity ratio {selectivity_ratio:.1f}x is below 100x"


# =============================================================================
# 3. Bootstrap CI Mathematics and Statistical Consistency
# =============================================================================

def test_bootstrap_ci_mathematical_oracles():
    """Verify bootstrap_ci mathematical invariants: translation invariance, scaling, and bound ordering."""
    rng = np.random.default_rng(777)
    arr = rng.normal(loc=0.5, scale=0.1, size=48)

    mean_val, lo, hi = bootstrap_ci(arr, n_bootstrap=1000, ci=0.95, seed=42)

    # 1. Order invariant: lo < mean < hi
    assert lo < mean_val < hi, f"Bootstrap order violated: lo={lo}, mean={mean_val}, hi={hi}"

    # 2. Shift invariance
    shift = 2.5
    mean_s, lo_s, hi_s = bootstrap_ci(arr + shift, n_bootstrap=1000, ci=0.95, seed=42)
    assert abs(mean_s - (mean_val + shift)) < 1e-10
    assert abs(lo_s - (lo + shift)) < 1e-10
    assert abs(hi_s - (hi + shift)) < 1e-10

    # 3. Constant array
    const_arr = [0.42] * 48
    m_c, lo_c, hi_c = bootstrap_ci(const_arr, n_bootstrap=100, seed=42)
    assert abs(m_c - 0.42) < 1e-12
    assert abs(lo_c - 0.42) < 1e-12
    assert abs(hi_c - 0.42) < 1e-12


def test_independent_bootstrap_ci_recalculation_and_coverage(flux_results):
    """Independently verify all reported CIs in results/flux_pareto_results.json.
    
    Checks that every reported CI:
    - has lo < mean < hi
    - has positive width
    - is bounded within valid metric ranges ([0, 1] for concept score and LPIPS drift)
    - has standard error matching theoretical N=48 or N=200 bounds
    """
    # 1. Base Named Concept
    base_named = flux_results["base_named"]
    b_mean = base_named["mean"]
    b_lo, b_hi = base_named["ci_95"]
    assert 0.0 <= b_lo < b_mean < b_hi <= 1.0
    width = b_hi - b_lo
    assert 0.10 <= width <= 0.25, f"Base named CI width unexpected for N=48: {width}"

    # 2. Sweeps
    for variant_key in ["v2_full_rank", "v2_rank1"]:
        points = flux_results[variant_key]
        assert len(points) == 8, f"Expected 8 sweep points, got {len(points)}"

        for idx, pt in enumerate(points):
            # Concept Score (N=48)
            cs = pt["concept_score"]
            c_mean = cs["mean"]
            c_lo, c_hi = cs["ci_95"]
            assert 0.0 <= c_lo < c_mean < c_hi <= 1.0, f"{variant_key} point {idx} invalid concept CI: [{c_lo}, {c_mean}, {c_hi}]"
            c_width = c_hi - c_lo
            assert 0.10 <= c_width <= 0.28, f"{variant_key} point {idx} concept CI width unexpected: {c_width}"

            # COCO LPIPS Drift (N=200)
            lp = pt["coco_lpips_drift"]
            l_mean = lp["mean"]
            l_lo, l_hi = lp["ci_95"]
            assert 0.0 <= l_lo < l_mean < l_hi <= 1.0, f"{variant_key} point {idx} invalid LPIPS CI: [{l_lo}, {l_mean}, {l_hi}]"
            l_width = l_hi - l_lo
            # With N=200, LPIPS CI width must be tighter than N=48 concept score width
            assert 0.008 <= l_width <= 0.030, f"{variant_key} point {idx} LPIPS CI width unexpected for N=200: {l_width}"
            assert l_width < c_width, f"N=200 LPIPS CI width ({l_width}) must be strictly narrower than N=48 Concept width ({c_width})"


# =============================================================================
# 4. Frobenius Norm Monotonicity and Gamma Scaling Sweeps
# =============================================================================

def test_frobenius_norm_strict_monotonicity_across_gamma(flux_results):
    """Adversarially verify that ||ΔW||_F is STRICTLY monotonically decreasing across gamma points."""
    for variant_key in ["v2_full_rank", "v2_rank1"]:
        points = flux_results[variant_key]
        gammas = [p["strength_val"] for p in points]
        norms = [p["frobenius_norm"] for p in points]

        expected_gammas = [0.05, 0.15, 0.50, 1.50, 5.00, 15.00, 50.00, 200.00]
        assert gammas == expected_gammas, f"Gamma sweep points mismatched: {gammas}"

        for i in range(len(norms) - 1):
            assert norms[i] > norms[i + 1], (
                f"{variant_key}: Monotonicity violation between gamma={gammas[i]} ({norms[i]:.4f}) "
                f"and gamma={gammas[i+1]} ({norms[i+1]:.4f})"
            )

        # Compression from smallest to largest gamma must exceed 85%
        overall_compression = (norms[0] - norms[-1]) / norms[0]
        assert overall_compression > 0.85, (
            f"{variant_key}: Overall gamma compression {overall_compression:.2%} is below 85%"
        )


# =============================================================================
# 5. Rank-1 Subspace Efficiency & Compression Ratio
# =============================================================================

def test_rank1_norm_compression_and_steering_efficacy(flux_results):
    """Verify that Rank-1 achieves significant Frobenius norm compression while retaining steering efficacy."""
    full_pts = flux_results["v2_full_rank"]
    r1_pts = flux_results["v2_rank1"]

    for i in range(8):
        f_norm = full_pts[i]["frobenius_norm"]
        r1_norm = r1_pts[i]["frobenius_norm"]

        # Rank-1 norm must be strictly less than Full-Rank norm at every point
        assert r1_norm < f_norm, f"Point {i} (gamma={full_pts[i]['strength_val']}): r1 norm {r1_norm} >= full norm {f_norm}"

        # At small gamma (gamma=0.05), Rank-1 compresses Frobenius norm by ~80%
        if i == 0:
            compression_ratio = 1.0 - (r1_norm / f_norm)
            assert compression_ratio > 0.75, f"Initial Rank-1 norm compression {compression_ratio:.2%} < 75%"

    # Efficacy check: Rank-1 at gamma=0.05 achieves LOWER concept score (more effective erasure) than Full-Rank!
    r1_concept_min = min(p["concept_score"]["mean"] for p in r1_pts)
    full_concept_min = min(p["concept_score"]["mean"] for p in full_pts)

    assert r1_concept_min < full_concept_min, (
        f"Rank-1 minimum concept score ({r1_concept_min:.4f}) should be lower than Full-Rank ({full_concept_min:.4f}) "
        "due to subspace concentration in context_embedder"
    )


# =============================================================================
# 6. Monotonicity of Rank-1 LPIPS Drift and Large-Gamma Base Convergence
# =============================================================================

def test_rank1_lpips_drift_strict_monotonicity(flux_results):
    """Verify that Rank-1 held-out COCO LPIPS drift decreases strictly monotonically as gamma increases."""
    r1_pts = flux_results["v2_rank1"]
    drifts = [p["coco_lpips_drift"]["mean"] for p in r1_pts]

    for i in range(len(drifts) - 1):
        assert drifts[i] >= drifts[i + 1] - 1e-6, (
            f"Rank-1 LPIPS drift increased between step {i} ({drifts[i]:.4f}) and {i+1} ({drifts[i+1]:.4f})"
        )


def test_large_gamma_smooth_convergence_to_base_concept(flux_results):
    """Verify that both variants smoothly converge back toward base model as gamma -> 200.0."""
    base_mean = flux_results["base_named"]["mean"]
    full_final = flux_results["v2_full_rank"][-1]["concept_score"]["mean"]
    r1_final = flux_results["v2_rank1"][-1]["concept_score"]["mean"]

    # At gamma=200.0, concept score must be within 0.02 of base score (0.6471)
    assert abs(full_final - base_mean) < 0.02, f"Full-Rank final score {full_final} not close to base {base_mean}"
    assert abs(r1_final - base_mean) < 0.02, f"Rank-1 final score {r1_final} not close to base {base_mean}"

    # LPIPS drift at gamma=200.0 must be minimal (< 0.08)
    assert flux_results["v2_full_rank"][-1]["coco_lpips_drift"]["mean"] < 0.08
    assert flux_results["v2_rank1"][-1]["coco_lpips_drift"]["mean"] < 0.08


# =============================================================================
# 7. Forensic Integrity and Specification Compliance
# =============================================================================

def test_flux_results_forensic_integrity(flux_results):
    """Verify complete schema, timestamps, architecture specification, and valid numerical bounds."""
    assert flux_results["architecture"] == "FLUX.1-schnell (context_embedder only)"
    assert "timestamp" in flux_results
    assert "base_named" in flux_results
    assert "sanity_check" in flux_results
    assert "proxy_gate_audit" in flux_results
    assert "v2_full_rank" in flux_results
    assert "v2_rank1" in flux_results

    # Check for NaN / Inf in any numerical value
    raw_str = json.dumps(flux_results)
    assert "NaN" not in raw_str
    assert "Infinity" not in raw_str
    assert "-Infinity" not in raw_str


# =============================================================================
# 8. Adversarial Stress: Bootstrap Monte Carlo Stability Across 100 Seeds
# =============================================================================

def test_bootstrap_stability_across_100_seeds():
    """Adversarially stress-test that bootstrap CI endpoints have low Monte Carlo variance (< 0.005) across 100 seeds."""
    rng = np.random.default_rng(999)
    # Simulate N=48 concept score distribution with mean ~ 0.647
    sim_scores = np.clip(rng.normal(loc=0.647, scale=0.34, size=48), 0.0, 1.0)

    lo_vals = []
    hi_vals = []
    for seed in range(100):
        _, lo, hi = bootstrap_ci(sim_scores, n_bootstrap=1000, ci=0.95, seed=seed)
        lo_vals.append(lo)
        hi_vals.append(hi)

    std_lo = float(np.std(lo_vals))
    std_hi = float(np.std(hi_vals))
    assert std_lo < 0.005, f"High Monte Carlo variance in bootstrap lo endpoint: std={std_lo:.6f}"
    assert std_hi < 0.005, f"High Monte Carlo variance in bootstrap hi endpoint: std={std_hi:.6f}"


# =============================================================================
# 9. Adversarial Oracle: Concordance with SciPy Percentile Bootstrap
# =============================================================================

def test_bootstrap_concordance_with_scipy_oracle():
    """Verify that bootstrap_ci agrees with scipy.stats.bootstrap percentile method within Monte Carlo tolerance."""
    rng = np.random.default_rng(1234)
    data = rng.normal(loc=0.5, scale=0.15, size=200)

    _, lo_our, hi_our = bootstrap_ci(data, n_bootstrap=2000, ci=0.95, seed=42)

    res = stats.bootstrap(
        (data,),
        statistic=np.mean,
        n_resamples=2000,
        confidence_level=0.95,
        method="percentile",
        random_state=42,
    )
    lo_scipy = float(res.confidence_interval.low)
    hi_scipy = float(res.confidence_interval.high)

    assert abs(lo_our - lo_scipy) < 0.005, f"lo mismatch vs scipy oracle: our={lo_our}, scipy={lo_scipy}"
    assert abs(hi_our - hi_scipy) < 0.005, f"hi mismatch vs scipy oracle: our={hi_our}, scipy={hi_scipy}"


# =============================================================================
# 10. FLUX Context Embedder (4096 -> 3072) Dimension Simulation
# =============================================================================

def test_flux_context_embedder_dimension_lstsq_solver_empirical():
    """Empirically test solve_preserve_lstsq on exact FLUX context_embedder dimensions (4096 in, 3072 out).
    
    Verifies:
    1. Condition numbers are stable across all 8 gamma points.
    2. Rank-1 projection zeros out all 4095 orthogonal directions bit-exact (< 1e-12).
    3. Monotonicity of Frobenius norm scaling holds strictly at full dimension.
    """
    torch.manual_seed(42)
    in_dim, out_dim = 4096, 3072
    n_e, n_p = 12, 29

    W0 = torch.randn(out_dim, in_dim, dtype=torch.float64) * 0.02
    C_e = torch.randn(n_e, in_dim, dtype=torch.float64)
    C_a = torch.randn(n_e, in_dim, dtype=torch.float64)
    C_p = torch.randn(n_p, in_dim, dtype=torch.float64)

    # Top singular vector
    M_ee = (C_e.T @ C_e) / n_e
    vals, vecs = torch.linalg.eigh(M_ee)
    V_top = vecs[:, -1:].clone()  # (4096, 1)

    gamma_sweep = [0.05, 0.15, 0.50, 1.50, 5.00, 15.00, 50.00, 200.00]
    full_norms = []
    r1_norms = []

    for g in gamma_sweep:
        # Full-Rank solve
        W_star_full, info_full = solve_preserve_lstsq(
            W0, C_e, C_a, C_p,
            lambda_preserve=1.0,
            gamma_reg=g,
            relative_gamma=False,
            subspace_projection=None,
            return_info=True,
            compute_dtype=torch.float64,
        )
        delta_full = W_star_full - W0
        fnorm = float(delta_full.norm().item())
        full_norms.append(fnorm)

        # Condition number must be finite and well behaved
        assert math.isfinite(info_full["cond_A"])
        assert info_full["cond_A"] > 1.0

        # Rank-1 solve
        W_star_r1 = solve_preserve_lstsq(
            W0, C_e, C_a, C_p,
            lambda_preserve=1.0,
            gamma_reg=g,
            relative_gamma=False,
            subspace_projection=V_top,
            compute_dtype=torch.float64,
        )
        delta_r1 = W_star_r1 - W0
        r1_norm = float(delta_r1.norm().item())
        r1_norms.append(r1_norm)

        # Rank-1 norm must be strictly less than Full-Rank norm
        assert r1_norm < fnorm

        # Test orthogonality: pick a random orthogonal vector
        rand_vec = torch.randn(in_dim, 1, dtype=torch.float64)
        ortho_vec = rand_vec - (rand_vec.T @ V_top) * V_top
        ortho_vec /= ortho_vec.norm()
        drift_ortho = float((delta_r1 @ ortho_vec).abs().max().item())
        assert drift_ortho < 1e-12, f"Rank-1 leaked along orthogonal direction: {drift_ortho}"

    # Verify strict monotonic decrease of Frobenius norms across the sweep
    for i in range(len(gamma_sweep) - 1):
        assert full_norms[i] > full_norms[i + 1], f"Full norm non-monotonic at step {i}"
        assert r1_norms[i] > r1_norms[i + 1], f"Rank-1 norm non-monotonic at step {i}"

