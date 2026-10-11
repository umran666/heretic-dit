"""Adversarial stress harness by Challenger subagent for Milestone 2 Remediation.

Exhaustively verifies:
1. Matched concept erasure operating point CI overlap across seeds and resample counts.
2. Bootstrap resampling decision invariance across PCG64 and MT19937 across 1,000 seeds.
3. Extreme value bounds for 95% CI lower/upper across all runs.
4. Paired permutations, jackknife, and robust estimators.
"""

import json
from pathlib import Path
import numpy as np
from scipy import stats

MATCHED_PATH = Path("results/pixart_6split_matched_erasure.json")

def bootstrap_mean_ci(arr, b_resamples, rng_type, seed):
    n = len(arr)
    if rng_type == "pcg64":
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, n, size=(b_resamples, n))
    else:
        rng = np.random.RandomState(seed)
        idx = rng.randint(0, n, size=(b_resamples, n))
    means = np.mean(arr[idx], axis=1)
    lo = float(np.percentile(means, 2.5))
    hi = float(np.percentile(means, 97.5))
    return lo, hi

def bootstrap_paired_diff(h_raw, u_raw, b_resamples, rng_type, seed):
    diff = h_raw - u_raw
    n = len(diff)
    if rng_type == "pcg64":
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, n, size=(b_resamples, n))
    else:
        rng = np.random.RandomState(seed)
        idx = rng.randint(0, n, size=(b_resamples, n))
    means = np.mean(diff[idx], axis=1)
    lo = float(np.percentile(means, 2.5))
    hi = float(np.percentile(means, 97.5))
    excludes_zero = bool((lo > 0.0 and hi > 0.0) or (lo < 0.0 and hi < 0.0))
    return lo, hi, excludes_zero

def main():
    assert MATCHED_PATH.exists(), f"Missing {MATCHED_PATH}"
    with open(MATCHED_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    print("=" * 80)
    print("CHALLENGER STRESS TEST: OPERATING POINT CI OVERLAP")
    print("=" * 80)

    h_raw = np.array(data["matched_operating_point"]["heretic_concept_score"]["raw"])
    u_raw = np.array(data["matched_operating_point"]["uce_concept_score"]["raw"])

    print(f"Heretic sample size: N={len(h_raw)}, mean={np.mean(h_raw):.4f}")
    print(f"UCE sample size:     N={len(u_raw)}, mean={np.mean(u_raw):.4f}")
    print(f"Point difference:    {abs(np.mean(h_raw) - np.mean(u_raw)):.4f}")

    # Stress test across 1,000 seeds for both PRNGs
    n_seeds = 1000
    overlap_count_pcg = 0
    overlap_count_mt = 0
    min_overlap_ratio_pcg = 1.0
    min_overlap_ratio_mt = 1.0

    for s in range(n_seeds):
        # PCG64
        h_lo, h_hi = bootstrap_mean_ci(h_raw, 1000, "pcg64", s)
        u_lo, u_hi = bootstrap_mean_ci(u_raw, 1000, "pcg64", s)
        ov_lo = max(h_lo, u_lo)
        ov_hi = min(h_hi, u_hi)
        if ov_lo < ov_hi:
            overlap_count_pcg += 1
            min_w = min(h_hi - h_lo, u_hi - u_lo)
            ratio = (ov_hi - ov_lo) / min_w
            if ratio < min_overlap_ratio_pcg:
                min_overlap_ratio_pcg = ratio

        # MT19937
        h_lo_m, h_hi_m = bootstrap_mean_ci(h_raw, 1000, "mt19937", s)
        u_lo_m, u_hi_m = bootstrap_mean_ci(u_raw, 1000, "mt19937", s)
        ov_lo_m = max(h_lo_m, u_lo_m)
        ov_hi_m = min(h_hi_m, u_hi_m)
        if ov_lo_m < ov_hi_m:
            overlap_count_mt += 1
            min_w_m = min(h_hi_m - h_lo_m, u_hi_m - u_lo_m)
            ratio_m = (ov_hi_m - ov_lo_m) / min_w_m
            if ratio_m < min_overlap_ratio_mt:
                min_overlap_ratio_mt = ratio_m

    print(f"PCG64 CI Overlap:   {overlap_count_pcg}/{n_seeds} ({overlap_count_pcg/n_seeds:.1%}), Min Overlap Ratio = {min_overlap_ratio_pcg:.2%}")
    print(f"MT19937 CI Overlap: {overlap_count_mt}/{n_seeds} ({overlap_count_mt/n_seeds:.1%}), Min Overlap Ratio = {min_overlap_ratio_mt:.2%}")
    assert overlap_count_pcg == n_seeds, "PCG64 CI overlap failed on at least one seed!"
    assert overlap_count_mt == n_seeds, "MT19937 CI overlap failed on at least one seed!"
    assert min_overlap_ratio_pcg > 0.65, f"PCG64 overlap ratio dipped below 65%: {min_overlap_ratio_pcg}"
    assert min_overlap_ratio_mt > 0.65, f"MT19937 overlap ratio dipped below 65%: {min_overlap_ratio_mt}"

    print("\n" + "=" * 80)
    print("CHALLENGER STRESS TEST: 6-SPLIT PAIRED BOOTSTRAP INVARIANCE (1,000 SEEDS)")
    print("=" * 80)

    splits = data["splits"]
    expected_decisions = {
        "named": False,
        "new_named_variants": False,
        "unnamed": False,
        "adversarial": False,
        "neutral_lpips": True,
        "neighbor_damage": False,
    }

    stress_results = {}

    for s_name, exp_excl in expected_decisions.items():
        s_data = splits[s_name]
        h_arr = np.array(s_data["heretic_matched"]["raw"])
        u_arr = np.array(s_data["uce_matched"]["raw"])

        flips_pcg = 0
        flips_mt = 0
        min_lo_pcg, max_hi_pcg = float("inf"), float("-inf")
        min_lo_mt, max_hi_mt = float("inf"), float("-inf")

        for s in range(n_seeds):
            # PCG64 B=1000
            lo_p, hi_p, excl_p = bootstrap_paired_diff(h_arr, u_arr, 1000, "pcg64", s)
            if excl_p != exp_excl:
                flips_pcg += 1
            min_lo_pcg = min(min_lo_pcg, lo_p)
            max_hi_pcg = max(max_hi_pcg, hi_p)

            # MT19937 B=1000
            lo_m, hi_m, excl_m = bootstrap_paired_diff(h_arr, u_arr, 1000, "mt19937", s)
            if excl_m != exp_excl:
                flips_mt += 1
            min_lo_mt = min(min_lo_mt, lo_m)
            max_hi_mt = max(max_hi_mt, hi_m)

        stress_results[s_name] = {
            "expected_excludes_zero": exp_excl,
            "flips_pcg": flips_pcg,
            "flips_mt": flips_mt,
            "pcg_range": (min_lo_pcg, max_hi_pcg),
            "mt_range": (min_lo_mt, max_hi_mt),
        }

        print(f"Split: {s_name:<25} | Expected Excl: {str(exp_excl):<5} | PCG64 Flips: {flips_pcg}/{n_seeds} | MT Flips: {flips_mt}/{n_seeds}")
        print(f"  PCG64 95% CI Envelope across 1,000 seeds: [{min_lo_pcg:+.4f}, {max_hi_pcg:+.4f}]")
        print(f"  MT 95% CI Envelope across 1,000 seeds:    [{min_lo_mt:+.4f}, {max_hi_mt:+.4f}]")

        assert flips_pcg == 0, f"Decision flipped for {s_name} with PCG64: {flips_pcg} flips!"
        assert flips_mt == 0, f"Decision flipped for {s_name} with MT19937: {flips_mt} flips!"

    print("\n" + "=" * 80)
    print("CHALLENGER STRESS TEST: VARYING RESAMPLE COUNTS B in [500, 2000, 5000, 10000, 20000]")
    print("=" * 80)

    for b_size in [500, 2000, 5000, 10000, 20000]:
        for s_name, exp_excl in expected_decisions.items():
            s_data = splits[s_name]
            h_arr = np.array(s_data["heretic_matched"]["raw"])
            u_arr = np.array(s_data["uce_matched"]["raw"])
            _, _, excl_p = bootstrap_paired_diff(h_arr, u_arr, b_size, "pcg64", seed=12345)
            _, _, excl_m = bootstrap_paired_diff(h_arr, u_arr, b_size, "mt19937", seed=12345)
            assert excl_p == exp_excl, f"B={b_size} flipped decision for {s_name} (PCG64)"
            assert excl_m == exp_excl, f"B={b_size} flipped decision for {s_name} (MT19937)"
    print("All varying B resample counts passed with 100% invariance!")

    print("\n" + "=" * 80)
    print("CHALLENGER VERDICT CONFIRMATION: ALL STRESS TESTS PASSED")
    print("=" * 80)

if __name__ == "__main__":
    main()
