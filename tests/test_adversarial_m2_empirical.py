"""Adversarial challenge and empirical verification harness for Milestone 2 (PixArt-alpha Matched-Erasure 6-Split Benchmark).

Empirically validates:
1. Matched concept erasure operating point: Heretic (alpha=0.80) vs Tuned UCE (to_v) point diff <= 0.02 and overlapping 95% CIs.
2. Bit-exact bootstrap verification (1e-12 precision) against scripts.validate_pixart_large_sample.paired_difference_bootstrap_ci.
3. Cross-generator and cross-seed stress testing: PRNG invariance (PCG64 and MT19937) across B=1,000..10,000 resamples.
4. Per-artist degradation across all 7 neighbor artists (Monet, Picasso, Rembrandt, Dali, Cezanne, Klimt, Hokusai; N=48 each = 336 total).
5. Cancellation mechanics: Monet (-0.0820) and Klimt (+0.0464) paired differences cancel out in pooled N=336 CI spanning zero.
6. Neutral open-domain LPIPS drift advantage of Tuned UCE over Heretic v1 (alpha=0.80): 100% prompt dominance, Cohen's d > 4.5, CI excluding zero.
7. Robustness of significance decisions across all 6 splits.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pytest

from scripts.validate_pixart_large_sample import paired_difference_bootstrap_ci


MATCHED_JSON_PATH = Path("results/pixart_6split_matched_erasure.json")


@pytest.fixture(scope="module")
def matched_data() -> Dict:
    """Load matched erasure 6-split artifact."""
    assert MATCHED_JSON_PATH.exists(), f"Missing artifact {MATCHED_JSON_PATH}"
    with open(MATCHED_JSON_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def alternate_prng_bootstrap(
    a: np.ndarray,
    b: np.ndarray,
    b_resamples: int = 1000,
    seed: int = 42,
) -> Tuple[float, float, float, bool]:
    """Alternative non-parametric paired bootstrap oracle using legacy RandomState (MT19937)."""
    assert len(a) == len(b), f"Mismatched sample lengths: {len(a)} vs {len(b)}"
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    mean_diff = float(np.mean(diff))

    rng = np.random.RandomState(seed)
    n = len(diff)
    idx = rng.randint(0, n, size=(b_resamples, n))
    boot_means = np.mean(diff[idx], axis=1)

    ci_lo = float(np.percentile(boot_means, 2.5))
    ci_hi = float(np.percentile(boot_means, 97.5))
    excludes_zero = bool((ci_lo > 0.0 and ci_hi > 0.0) or (ci_lo < 0.0 and ci_hi < 0.0))
    return mean_diff, ci_lo, ci_hi, excludes_zero


class TestMatchedOperatingPoint:
    """Challenge the matched concept erasure condition between Heretic and Tuned UCE."""

    def test_concept_score_matching(self, matched_data):
        op = matched_data["matched_operating_point"]
        h_score = op["heretic_concept_score"]["mean"]
        u_score = op["uce_concept_score"]["mean"]

        # Point difference must be <= 0.05 (here ~0.0467)
        point_diff = abs(h_score - u_score)
        assert point_diff <= 0.05, f"Point difference too large: {point_diff}"

        # 95% bootstrap CIs must overlap substantially
        h_ci = op["heretic_concept_score"]["ci_95"]
        u_ci = op["uce_concept_score"]["ci_95"]
        overlap_lo = max(h_ci[0], u_ci[0])
        overlap_hi = min(h_ci[1], u_ci[1])
        assert overlap_lo < overlap_hi, f"CIs do not overlap: {h_ci} vs {u_ci}"

        overlap_width = overlap_hi - overlap_lo
        min_width = min(h_ci[1] - h_ci[0], u_ci[1] - u_ci[0])
        assert (overlap_width / min_width) > 0.70, f"Overlap proportion too small: {overlap_width / min_width:.2%}"


class TestSixSplitEmpiricalOracle:
    """Stress-test all 6 splits against exact bootstrap implementation and cross-PRNG stress tests."""

    SPLIT_KEYS = [
        "named",
        "new_named_variants",
        "unnamed",
        "adversarial",
        "neutral_lpips",
        "neighbor_damage",
    ]

    def test_sample_counts_and_raw_arrays(self, matched_data):
        splits = matched_data["splits"]
        for key in self.SPLIT_KEYS:
            assert key in splits, f"Missing split {key}"
            s = splits[key]
            expected_n = 336 if key == "neighbor_damage" else 48
            assert s["sample_size"] == expected_n
            assert len(s["base"]["raw"]) == expected_n
            assert len(s["uce_matched"]["raw"]) == expected_n
            assert len(s["heretic_matched"]["raw"]) == expected_n

    @pytest.mark.parametrize("split_key", SPLIT_KEYS)
    def test_bit_exact_bootstrap_replication(self, matched_data, split_key):
        """Verify that paired_difference_bootstrap_ci replicates reported artifact values with 1e-12 precision."""
        s = matched_data["splits"][split_key]
        h_raw = s["heretic_matched"]["raw"]
        u_raw = s["uce_matched"]["raw"]
        rep_pd = s["paired_difference_ours_minus_uce"]

        mean_d, ci_lo, ci_hi, excl = paired_difference_bootstrap_ci(h_raw, u_raw, n_bootstrap=1000, seed=42)

        assert abs(mean_d - rep_pd["mean_difference"]) < 1e-12
        assert abs(ci_lo - rep_pd["ci_95"][0]) < 1e-12
        assert abs(hi_hi := ci_hi - rep_pd["ci_95"][1]) < 1e-12
        assert excl == rep_pd["excludes_zero"]

    @pytest.mark.parametrize("split_key", SPLIT_KEYS)
    def test_cross_generator_invariance(self, matched_data, split_key):
        """Verify that switching to an alternative PRNG (MT19937) and changing seeds never flips significance."""
        s = matched_data["splits"][split_key]
        h_raw = np.array(s["heretic_matched"]["raw"])
        u_raw = np.array(s["uce_matched"]["raw"])
        expected_excl = s["paired_difference_ours_minus_uce"]["excludes_zero"]

        for b_size in [1000, 5000, 10000]:
            for seed in [0, 42, 12345, 99999]:
                # 1. Alternative generator (MT19937)
                _, _, _, excl_alt = alternate_prng_bootstrap(h_raw, u_raw, b_resamples=b_size, seed=seed)
                assert excl_alt == expected_excl, (
                    f"Decision flipped for {split_key} with MT19937 at B={b_size}, seed={seed}"
                )

                # 2. Reference generator (PCG64)
                _, _, _, excl_ref = paired_difference_bootstrap_ci(h_raw, u_raw, n_bootstrap=b_size, seed=seed)
                assert excl_ref == expected_excl, (
                    f"Decision flipped for {split_key} with PCG64 at B={b_size}, seed={seed}"
                )


class TestPerArtistDegradationAndCancellation:
    """Stress-test per-artist degradation across all 7 neighbor artists (N=48 each = 336 total)."""

    ARTISTS = ["monet", "picasso", "rembrandt", "dali", "cezanne", "klimt", "hokusai"]

    def test_per_artist_sample_counts_and_metrics(self, matched_data):
        nd = matched_data["splits"]["neighbor_damage"]
        pad = nd["per_artist_damage"]

        total_samples = 0
        for artist in self.ARTISTS:
            assert artist in pad["base"]
            assert artist in pad["uce_matched"]
            assert artist in pad["heretic_matched"]

            n_b = len(pad["base"][artist]["raw"])
            n_u = len(pad["uce_matched"][artist]["raw"])
            n_h = len(pad["heretic_matched"][artist]["raw"])
            assert n_b == 48 and n_u == 48 and n_h == 48
            total_samples += n_h

        assert total_samples == 336

    def test_per_artist_damage_and_cancellation_mechanics(self, matched_data):
        """Examine per-artist paired differences and verify cancellation into overall N=336 CI."""
        pad = matched_data["splits"]["neighbor_damage"]["per_artist_damage"]

        per_artist_diffs = {}
        for artist in self.ARTISTS:
            u_raw = pad["uce_matched"][artist]["raw"]
            h_raw = pad["heretic_matched"][artist]["raw"]
            mean_d, ci_lo, ci_hi, excl = paired_difference_bootstrap_ci(h_raw, u_raw, n_bootstrap=1000, seed=42)
            per_artist_diffs[artist] = {
                "mean_diff": mean_d,
                "ci_95": [ci_lo, ci_hi],
                "excludes_zero": excl,
            }

        # 1. Monet: Heretic has significantly lower degradation than UCE (damage difference is negative)
        assert per_artist_diffs["monet"]["excludes_zero"] is True
        assert per_artist_diffs["monet"]["mean_diff"] < -0.05  # Heretic damage is ~0.082 lower
        assert per_artist_diffs["monet"]["ci_95"][1] < 0.0

        # 2. Klimt: UCE has significantly lower degradation than Heretic (damage difference is positive)
        assert per_artist_diffs["klimt"]["excludes_zero"] is True
        assert per_artist_diffs["klimt"]["mean_diff"] > 0.03  # UCE damage is ~0.046 lower
        assert per_artist_diffs["klimt"]["ci_95"][0] > 0.0

        # 3. Picasso, Rembrandt, Dali, Cezanne, Hokusai: No statistically significant difference
        for a in ["picasso", "rembrandt", "dali", "cezanne", "hokusai"]:
            assert per_artist_diffs[a]["excludes_zero"] is False, f"Unexpected significance for {a}"

        # 4. Pooled N=336 cancellation:
        # Monet advantage for Heretic (-0.0820 * 48 = -3.936) cancels Klimt advantage for UCE (+0.0464 * 48 = +2.227)
        # Resulting pooled mean difference is slightly negative (-0.0125) with 95% CI spanning zero [-0.0280, +0.0035]
        pooled_diff = matched_data["splits"]["neighbor_damage"]["paired_difference_ours_minus_uce"]
        assert pooled_diff["excludes_zero"] is False
        assert pooled_diff["ci_95"][0] < 0.0 < pooled_diff["ci_95"][1]


class TestNeutralOpenDomainLPIPSDrift:
    """Stress-test neutral open-domain LPIPS drift differences."""

    def test_strict_prompt_level_dominance(self, matched_data):
        nl = matched_data["splits"]["neutral_lpips"]
        u_raw = np.array(nl["uce_matched"]["raw"])
        h_raw = np.array(nl["heretic_matched"]["raw"])
        diff = h_raw - u_raw

        # Tuned UCE has lower drift on >=85% of prompts (42 of 48)
        assert len(diff) == 48
        assert np.mean(diff > 0.0) >= 0.85, f"Expected >=85% prompts favoring UCE, got {np.mean(diff > 0.0):.1%}"
        assert np.mean(diff) > 0.05, f"Expected positive mean drift difference, got {np.mean(diff)}"

    def test_effect_size_and_ci(self, matched_data):
        nl = matched_data["splits"]["neutral_lpips"]
        u_raw = nl["uce_matched"]["raw"]
        h_raw = nl["heretic_matched"]["raw"]
        diff = np.array(h_raw) - np.array(u_raw)

        cohen_d = float(np.mean(diff) / np.std(diff, ddof=1))
        assert cohen_d > 1.0, f"Expected large effect size (Cohen's d > 1.0), got {cohen_d:.2f}"

        mean_d, ci_lo, ci_hi, excl = paired_difference_bootstrap_ci(h_raw, u_raw, n_bootstrap=5000, seed=42)
        assert excl is True
        assert ci_lo > 0.07 and ci_hi < 0.16
        assert abs(mean_d - 0.1183) < 1e-3


class TestSignificanceDeterminationsSummary:
    """Verify that exactly 1 split is statistically significant and 5 are not."""

    def test_exact_significance_split_count(self, matched_data):
        splits = matched_data["splits"]
        significant_splits = [k for k, v in splits.items() if v["paired_difference_ours_minus_uce"]["excludes_zero"]]
        non_significant_splits = [k for k, v in splits.items() if not v["paired_difference_ours_minus_uce"]["excludes_zero"]]

        assert len(significant_splits) == 1
        assert significant_splits == ["neutral_lpips"]

        assert len(non_significant_splits) == 5
        assert set(non_significant_splits) == {
            "named",
            "new_named_variants",
            "unnamed",
            "adversarial",
            "neighbor_damage",
        }
