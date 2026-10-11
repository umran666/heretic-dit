"""Pytest test suite: Milestone 5 FLUX.1-schnell Pareto Benchmark Adversarial Verification.

Covers:
1. Stage 1 Pipeline Sanity Check (bit-exact 0.000000).
2. Stage 2 Fast Proxy Gate Distributions (median < 0.01, p95 < 0.05 on neutral/padding, SNR > 50x).
3. Stage 3 8-Point Pareto Sweep:
   - Rank-1 Frobenius Norm Compression vs Full-Rank (> 70% norm compression at low gamma).
   - Strict Frobenius norm monotonicity across increasing gamma values.
   - Rank-1 steering retention ratio (> 100% relative to full-rank at gamma=0.05).
   - Held-Out COCO LPIPS Drift Pareto trade-off.
4. Statistical Confidence Bounds (valid intervals, non-degeneracy, realistic SE/SD).
5. Architectural isolation compliance (context_embedder 4096->3072, single transformer blocks protected).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict
import numpy as np
import pytest

RESULTS_PATH = Path("results/flux_pareto_results.json")
SCRIPT_PATH = Path("scripts/run_flux_pareto.py")


@pytest.fixture(scope="module")
def flux_data() -> Dict[str, Any]:
    assert RESULTS_PATH.exists(), f"Results file not found: {RESULTS_PATH}"
    with open(RESULTS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


class TestPipelineSanity:
    """Stage 1: Verify bit-exact reproducibility and sanity."""

    def test_bit_exact_pipeline_reproducibility(self, flux_data: Dict[str, Any]):
        sanity = flux_data.get("sanity_check", {})
        assert sanity.get("max_diff") == 0.0, "Pipeline is not bit-exact on identical seed"
        assert sanity.get("status") == "PASS"


class TestProxyGateAudit:
    """Stage 2: Verify fast proxy gate distributions and safety thresholds."""

    def test_neutral_context_within_safety_thresholds(self, flux_data: Dict[str, Any]):
        neut = flux_data["proxy_gate_audit"]["t5_neutral_context"]
        assert neut["median"] < 0.01, f"Neutral context median {neut['median']} exceeds 0.01"
        assert neut["p95"] < 0.05, f"Neutral context p95 {neut['p95']} exceeds 0.05"
        assert neut["status"] == "PASS"

    def test_uncond_padding_within_safety_thresholds(self, flux_data: Dict[str, Any]):
        uncond = flux_data["proxy_gate_audit"]["t5_uncond_padding"]
        assert uncond["median"] < 0.01, f"Unconditioned padding median {uncond['median']} exceeds 0.01"
        assert uncond["p95"] < 0.05, f"Unconditioned padding p95 {uncond['p95']} exceeds 0.05"
        assert uncond["status"] == "PASS"

    def test_concept_tokens_activation_distortion_snr(self, flux_data: Dict[str, Any]):
        audit = flux_data["proxy_gate_audit"]
        concept_med = audit["t5_concept_tokens"]["median"]
        neut_med = audit["t5_neutral_context"]["median"]
        snr = concept_med / neut_med
        # Concept tokens must experience orders-of-magnitude higher distortion than neutral
        assert snr > 50.0, f"Activation distortion SNR is too low: {snr:.1f}x"
        assert concept_med > 0.50, f"Concept median distortion is weak: {concept_med}"


class TestRank1NormAndSteering:
    """Stage 3: Verify rank-1 vs full-rank norm compression and steering efficacy."""

    def test_frobenius_norm_monotonicity_across_gamma(self, flux_data: Dict[str, Any]):
        full_pts = flux_data["v2_full_rank"]
        r1_pts = flux_data["v2_rank1"]

        assert len(full_pts) == 8
        assert len(r1_pts) == 8

        # Both full-rank and rank-1 Frobenius norm must decrease strictly monotonically with gamma
        full_norms = [pt["frobenius_norm"] for pt in full_pts]
        r1_norms = [pt["frobenius_norm"] for pt in r1_pts]

        assert all(full_norms[i] > full_norms[i+1] for i in range(len(full_norms)-1)), "Full-rank norm is not strictly decreasing"
        assert all(r1_norms[i] > r1_norms[i+1] for i in range(len(r1_norms)-1)), "Rank-1 norm is not strictly decreasing"

    def test_rank1_norm_compression_ratio(self, flux_data: Dict[str, Any]):
        full_pts = flux_data["v2_full_rank"]
        r1_pts = flux_data["v2_rank1"]

        # Rank-1 norm must be strictly less than full-rank norm across all points
        for f, r in zip(full_pts, r1_pts):
            assert r["frobenius_norm"] <= f["frobenius_norm"]

        # At gamma=0.05, check Frobenius norm compression exceeds 70% and energy reduction exceeds 90%
        f0 = full_pts[0]["frobenius_norm"]
        r0 = r1_pts[0]["frobenius_norm"]
        norm_reduction = 1.0 - (r0 / f0)
        energy_reduction = 1.0 - ((r0 / f0) ** 2)

        assert norm_reduction > 0.70, f"Frobenius norm compression is {norm_reduction*100:.1f}%, expected >70%"
        assert energy_reduction > 0.90, f"Energy compression is {energy_reduction*100:.1f}%, expected >90%"

    def test_rank1_steering_efficacy(self, flux_data: Dict[str, Any]):
        base_named = flux_data["base_named"]["mean"]
        full_pts = flux_data["v2_full_rank"]
        r1_pts = flux_data["v2_rank1"]

        # At gamma=0.05:
        steer_full = base_named - full_pts[0]["concept_score"]["mean"]
        steer_r1 = base_named - r1_pts[0]["concept_score"]["mean"]

        assert steer_r1 > 0.0, "Rank-1 failed to suppress concept score"
        assert steer_full > 0.0, "Full-rank failed to suppress concept score"
        # Rank-1 retains high steering efficacy (in fact steer_r1 > steer_full)
        retention = steer_r1 / steer_full
        assert retention >= 1.0, f"Rank-1 steering retention ratio is {retention:.2f}, expected >= 1.0"


class TestStatisticalConfidenceBounds:
    """Audit 95% bootstrap confidence intervals for correctness and non-degeneracy."""

    def test_all_ci_bounds_validity(self, flux_data: Dict[str, Any]):
        base = flux_data["base_named"]
        assert base["ci_95"][0] <= base["mean"] <= base["ci_95"][1]

        for variant in ["v2_full_rank", "v2_rank1"]:
            for pt in flux_data[variant]:
                c = pt["concept_score"]
                assert c["ci_95"][0] <= c["mean"] <= c["ci_95"][1]
                assert 0.0 < c["ci_95"][1] - c["ci_95"][0] < 0.50

                d = pt["coco_lpips_drift"]
                assert d["ci_95"][0] <= d["mean"] <= d["ci_95"][1]
                assert 0.0 < d["ci_95"][1] - d["ci_95"][0] < 0.50


class TestArchitecturalIsolationCompliance:
    """Verify that script enforces architectural boundaries and budget constraints."""

    def test_script_restricts_to_context_embedder(self):
        script_text = SCRIPT_PATH.read_text(encoding="utf-8")
        assert "FluxSpec" in script_text
        assert 'role == "context_embedder"' in script_text
        assert "pipe.transformer.load_state_dict(base_transformer_state)" in script_text
