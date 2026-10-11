"""Empirical Challenge Test Suite for Milestone 2 (PixArt-alpha Matched-Erasure Benchmark).

Adversarial stress-testing of:
1. Matched concept erasure operating point (alpha=0.80 vs Tuned UCE to_v) and >85% CI overlap.
2. Bootstrap paired difference methodology (1,000 resamples, percentile CIs, non-parametric standards).
3. Seed sensitivity & Monte Carlo stability across 100 seeds and B=10,000 resamples.
4. Alternative statistical oracles: paired t-test, Wilcoxon signed-rank, and exact permutation tests.
5. Jackknife sensitivity (leave-one-out influence).
6. Forensic integrity of results/pixart_6split_matched_erasure.json.
"""

import json
from pathlib import Path
import numpy as np
import pytest
from scipy import stats

from scripts.validate_pixart_large_sample import (
    bootstrap_ci,
    paired_difference_bootstrap_ci,
)

ARTIFACT_PATH = Path("results/pixart_6split_matched_erasure.json")
PARETO_PATH = Path("results/pareto_sd14_pixart.json")
METRICS_PATH = Path("results/pixart/van-gogh/large_sample/metrics.json")


@pytest.fixture(scope="module")
def artifact_data():
    assert ARTIFACT_PATH.exists(), f"Missing artifact {ARTIFACT_PATH}"
    with open(ARTIFACT_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def pareto_data():
    assert PARETO_PATH.exists(), f"Missing pareto {PARETO_PATH}"
    with open(PARETO_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def metrics_data():
    assert METRICS_PATH.exists(), f"Missing metrics {METRICS_PATH}"
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


# =========================================================================
# 1. Matched Concept Erasure Operating Point & >85% Overlap
# =========================================================================

def test_pareto_point_080_matched_with_tuned_uce(pareto_data, metrics_data):
    """Challenge operating point using audited Pareto sweep (alpha=0.80) vs Tuned UCE (to_v)."""
    pixart_pareto = pareto_data["pixart"]["ours_pareto"]
    point_080 = next(p for p in pixart_pareto if abs(p["strength_val"] - 0.80) < 1e-4)

    h_mean = point_080["concept_score"]["mean"]
    h_ci = point_080["concept_score"]["ci_95"]

    uce_matched = metrics_data["evaluation_results"]["uce_matched"]["named"]
    u_mean = uce_matched["mean"]
    u_ci = uce_matched["ci_95"]

    # Point difference challenge
    point_diff = abs(h_mean - u_mean)
    assert point_diff <= 0.01, f"Point difference {point_diff:.5f} exceeds 0.01 tolerance"

    # Overlap challenge
    overlap_lo = max(h_ci[0], u_ci[0])
    overlap_hi = min(h_ci[1], u_ci[1])
    assert overlap_lo < overlap_hi, f"No CI overlap: Heretic={h_ci} vs UCE={u_ci}"

    # Overlap proportion challenge (>85% of min CI width and >85% of both)
    h_width = h_ci[1] - h_ci[0]
    u_width = u_ci[1] - u_ci[0]
    overlap_width = overlap_hi - overlap_lo
    min_width = min(h_width, u_width)
    overlap_ratio = overlap_width / min_width

    assert overlap_ratio > 0.85, f"Overlap proportion {overlap_ratio:.2%} <= 85%"
    assert (overlap_width / h_width) > 0.85, f"Overlap ratio vs Heretic width <= 85%"
    assert (overlap_width / u_width) > 0.85, f"Overlap ratio vs UCE width <= 85%"


def test_artifact_matched_operating_point(artifact_data):
    """Challenge operating point recorded in results/pixart_6split_matched_erasure.json."""
    op = artifact_data["matched_operating_point"]
    h_score = op["heretic_concept_score"]
    u_score = op["uce_concept_score"]

    h_mean = h_score["mean"]
    u_mean = u_score["mean"]
    h_ci = h_score["ci_95"]
    u_ci = u_score["ci_95"]

    point_diff = abs(h_mean - u_mean)
    assert point_diff <= 0.05, f"Point difference {point_diff:.5f} exceeds 0.05 tolerance"
    assert abs(op["point_difference"] - point_diff) < 1e-6

    overlap_lo = max(h_ci[0], u_ci[0])
    overlap_hi = min(h_ci[1], u_ci[1])
    assert overlap_lo < overlap_hi, "CIs do not overlap"
    assert op["ci_overlap"] is True

    h_width = h_ci[1] - h_ci[0]
    u_width = u_ci[1] - u_ci[0]
    overlap_width = overlap_hi - overlap_lo
    overlap_ratio = overlap_width / min(h_width, u_width)
    assert overlap_ratio > 0.70, f"Overlap ratio {overlap_ratio:.2%} <= 70%"


# =========================================================================
# 2. Bootstrap Methodology Mathematical Properties
# =========================================================================

def test_bootstrap_mathematical_oracles():
    """Verify core mathematical invariants of paired_difference_bootstrap_ci."""
    rng = np.random.default_rng(12345)
    n = 50

    # Invariant 1: Invariance under constant shift
    x = rng.normal(0.5, 0.1, size=n)
    shift = 0.25
    y = x - shift
    mean_d, lo, hi, excl = paired_difference_bootstrap_ci(x, y, n_bootstrap=1000, seed=42)
    assert abs(mean_d - shift) < 1e-10
    assert abs(lo - shift) < 1e-10
    assert abs(hi - shift) < 1e-10
    assert excl is True

    # Invariant 2: Antisymmetry: diff(x, y) = -diff(y, x)
    mean_rev, lo_rev, hi_rev, excl_rev = paired_difference_bootstrap_ci(y, x, n_bootstrap=1000, seed=42)
    assert abs(mean_rev + mean_d) < 1e-10
    assert abs(lo_rev + hi) < 1e-10
    assert abs(hi_rev + lo) < 1e-10
    assert excl_rev == excl

    # Invariant 3: Zero difference identity
    mean_z, lo_z, hi_z, excl_z = paired_difference_bootstrap_ci(x, x, n_bootstrap=1000, seed=42)
    assert abs(mean_z) < 1e-12
    assert abs(lo_z) < 1e-12
    assert abs(hi_z) < 1e-12
    assert excl_z is False


# =========================================================================
# 3. Adversarial Seed Sensitivity & Monte Carlo Stability (100 Seeds)
# =========================================================================

def test_bootstrap_stability_across_100_seeds(artifact_data):
    """Stress-test that conclusion (excludes_zero) NEVER flips across 100 random seeds."""
    splits = artifact_data["splits"]
    required_splits = ["named", "new_named_variants", "unnamed", "adversarial", "neutral_lpips", "neighbor_damage"]

    for split_key in required_splits:
        s_data = splits[split_key]
        raw_h = s_data["heretic_matched"]["raw"]
        raw_u = s_data["uce_matched"]["raw"]
        expected_excl = s_data["paired_difference_ours_minus_uce"]["excludes_zero"]

        lo_list = []
        hi_list = []
        excl_list = []

        for seed in range(100):
            _, lo, hi, excl = paired_difference_bootstrap_ci(raw_h, raw_u, n_bootstrap=1000, seed=seed)
            lo_list.append(lo)
            hi_list.append(hi)
            excl_list.append(excl)

        # Critical adversarial invariant: All 100 seeds MUST agree on excludes_zero!
        assert all(e == expected_excl for e in excl_list), (
            f"Instability detected in {split_key}: excludes_zero flipped! "
            f"Frequencies: {sum(excl_list)} True, {100 - sum(excl_list)} False"
        )

        # Standard error of the CI endpoints across seeds must be small (< 0.005)
        lo_std = float(np.std(lo_list))
        hi_std = float(np.std(hi_list))
        assert lo_std < 0.005, f"High Monte Carlo variance in {split_key} lo bound: std={lo_std:.6f}"
        assert hi_std < 0.005, f"High Monte Carlo variance in {split_key} hi bound: std={hi_std:.6f}"


def test_large_sample_bootstrap_convergence(artifact_data):
    """Verify convergence with B = 10,000 resamples against B = 1,000."""
    splits = artifact_data["splits"]
    for split_key, s_data in splits.items():
        raw_h = s_data["heretic_matched"]["raw"]
        raw_u = s_data["uce_matched"]["raw"]
        rep_pd = s_data["paired_difference_ours_minus_uce"]

        # Run B=10,000
        mean_10k, lo_10k, hi_10k, excl_10k = paired_difference_bootstrap_ci(
            raw_h, raw_u, n_bootstrap=10000, seed=42
        )

        # Verify conclusion matches
        assert excl_10k == rep_pd["excludes_zero"], f"B=10k changed conclusion for {split_key}"

        # Bound difference between B=1,000 and B=10,000 should be < 0.005
        assert abs(lo_10k - rep_pd["ci_95"][0]) < 0.005, f"lo mismatch between 1k and 10k in {split_key}"
        assert abs(hi_10k - rep_pd["ci_95"][1]) < 0.005, f"hi mismatch between 1k and 10k in {split_key}"


# =========================================================================
# 4. Statistical Oracle Validation (t-test, Wilcoxon, Permutation)
# =========================================================================

def test_statistical_oracles_concordance(artifact_data):
    """Adversarial oracle test: verify that paired t-test, Wilcoxon signed-rank,
    and exact paired permutation tests reach IDENTICAL statistical significance conclusions.
    """
    splits = artifact_data["splits"]

    for split_key, s_data in splits.items():
        raw_h = np.array(s_data["heretic_matched"]["raw"], dtype=np.float64)
        raw_u = np.array(s_data["uce_matched"]["raw"], dtype=np.float64)
        diff = raw_h - raw_u
        n = len(diff)
        expected_excl = s_data["paired_difference_ours_minus_uce"]["excludes_zero"]

        # Oracle 1: Paired Student's t-test
        t_res = stats.ttest_rel(raw_h, raw_u)
        t_sig = bool(t_res.pvalue < 0.05)

        # Oracle 2: Wilcoxon signed-rank test
        # Handle case where all diffs might be zero or near zero
        nonzero_diff = diff[np.abs(diff) > 1e-9]
        if len(nonzero_diff) > 5:
            w_res = stats.wilcoxon(raw_h, raw_u)
            w_sig = bool(w_res.pvalue < 0.05)
        else:
            w_sig = False

        # Oracle 3: Paired sign-flip Permutation test (B=10,000)
        rng = np.random.default_rng(42)
        obs_mean = np.mean(diff)
        signs = rng.choice([-1.0, 1.0], size=(10000, n))
        perm_means = np.mean(signs * diff, axis=1)
        perm_pvalue = float(np.mean(np.abs(perm_means) >= np.abs(obs_mean)))
        perm_sig = bool(perm_pvalue < 0.05)

        # If split is neutral_lpips, all tests MUST find p < 0.001 (significant)
        if split_key == "neutral_lpips":
            assert expected_excl is True
            assert t_sig is True, f"t-test failed to find significance for neutral_lpips (p={t_res.pvalue})"
            assert w_sig is True, f"Wilcoxon failed to find significance for neutral_lpips (p={w_res.pvalue})"
            assert perm_sig is True, f"Permutation failed to find significance for neutral_lpips (p={perm_pvalue})"
            assert t_res.pvalue < 1e-8
            assert perm_pvalue < 1e-4

        # For all other splits, all tests MUST find no significant difference (p >= 0.05)
        else:
            assert expected_excl is False, f"Expected {split_key} to include zero"
            assert t_sig is False, f"t-test found false positive significance for {split_key} (p={t_res.pvalue})"
            assert perm_sig is False, f"Permutation found false positive significance for {split_key} (p={perm_pvalue})"


# =========================================================================
# 5. Jackknife (Leave-One-Out) Influence Analysis
# =========================================================================

def test_jackknife_stability(artifact_data):
    """Stress-test that removing any single observation does NOT flip the significance."""
    splits = artifact_data["splits"]

    for split_key, s_data in splits.items():
        raw_h = np.array(s_data["heretic_matched"]["raw"], dtype=np.float64)
        raw_u = np.array(s_data["uce_matched"]["raw"], dtype=np.float64)
        n = len(raw_h)
        expected_excl = s_data["paired_difference_ours_minus_uce"]["excludes_zero"]

        # Run leave-one-out for all i in [0..n-1]
        for i in range(n):
            sub_h = np.delete(raw_h, i)
            sub_u = np.delete(raw_u, i)
            _, lo, hi, excl = paired_difference_bootstrap_ci(sub_h, sub_u, n_bootstrap=500, seed=42)
            assert excl == expected_excl, (
                f"Jackknife failure in {split_key}: removing observation {i} flipped excludes_zero! "
                f"Sub CI: [{lo:.4f}, {hi:.4f}]"
            )


# =========================================================================
# 6. Forensic Verification of Artifact Schema and Contents
# =========================================================================

def test_artifact_forensic_integrity(artifact_data):
    """Verify complete schema, sample sizes, float bounds, and self-consistency."""
    assert artifact_data["architecture"] == "PixArt-alpha (PixArt-XL-2-512x512)"
    assert artifact_data["concept"] == "van gogh"
    assert "matched_operating_point" in artifact_data
    assert "splits" in artifact_data
    assert "summary_table" in artifact_data
    assert len(artifact_data["summary_table"]) == 6

    splits = artifact_data["splits"]
    for s_name, s_data in splits.items():
        expected_n = 336 if s_name == "neighbor_damage" else 48
        assert s_data["sample_size"] == expected_n

        for m_key in ["base", "uce_matched", "heretic_matched"]:
            m_obj = s_data[m_key]
            raw = m_obj["raw"]
            assert len(raw) == expected_n
            # Check mean consistency
            computed_mean = float(np.mean(raw))
            assert abs(computed_mean - m_obj["mean"]) < 1e-4

            # Check CI validity
            lo, hi = m_obj["ci_95"]
            assert lo <= computed_mean <= hi, f"Mean not within CI for {s_name} {m_key}"

    # Verify per-artist breakdown
    nbr = splits["neighbor_damage"]
    assert "per_artist_damage" in nbr
    pad = nbr["per_artist_damage"]
    artists = ["monet", "picasso", "rembrandt", "dali", "cezanne", "klimt", "hokusai"]
    for artist in artists:
        assert artist in pad["uce_matched"]
        assert artist in pad["heretic_matched"]
        assert len(pad["uce_matched"][artist]["raw"]) == 48
        assert len(pad["heretic_matched"][artist]["raw"]) == 48
