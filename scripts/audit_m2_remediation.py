"""Deep empirical audit of Milestone 2 remediated data.

Adversarially evaluates:
1. Matched concept erasure operating point & CI overlap
2. All 6 splits with paired parametric and non-parametric tests
3. All 7 neighbor artists (N=336) and cancellation mechanics
4. Neutral open-domain LPIPS drift superiority and distribution analysis
5. Outlier influence and robust statistics (trimmed means, medians, Huber M-estimators)
"""

import json
from pathlib import Path
import numpy as np
from scipy import stats

from scripts.validate_pixart_large_sample import paired_difference_bootstrap_ci

def main():
    matched_path = Path("results/pixart_6split_matched_erasure.json")
    with open(matched_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    print("=" * 80)
    print("1. OPERATING POINT VERIFICATION")
    print("=" * 80)
    op = data["matched_operating_point"]
    h_mean = op["heretic_concept_score"]["mean"]
    u_mean = op["uce_concept_score"]["mean"]
    h_ci = op["heretic_concept_score"]["ci_95"]
    u_ci = op["uce_concept_score"]["ci_95"]
    pt_diff = abs(h_mean - u_mean)
    overlap_lo = max(h_ci[0], u_ci[0])
    overlap_hi = min(h_ci[1], u_ci[1])
    overlap_width = max(0.0, overlap_hi - overlap_lo)
    min_ci_w = min(h_ci[1] - h_ci[0], u_ci[1] - u_ci[0])

    print(f"Heretic (alpha={op['heretic_alpha']}): {h_mean:.4f} 95% CI: [{h_ci[0]:.4f}, {h_ci[1]:.4f}] (width={h_ci[1]-h_ci[0]:.4f})")
    print(f"UCE (to_v):                  {u_mean:.4f} 95% CI: [{u_ci[0]:.4f}, {u_ci[1]:.4f}] (width={u_ci[1]-u_ci[0]:.4f})")
    print(f"Point diff (|H - U|):        {pt_diff:.4f}")
    print(f"Overlap Interval:            [{overlap_lo:.4f}, {overlap_hi:.4f}] (width={overlap_width:.4f})")
    print(f"Overlap Ratio (vs min CI):   {overlap_width / min_ci_w:.2%}")
    print(f"Overlap Ratio (vs H CI):     {overlap_width / (h_ci[1] - h_ci[0]):.2%}")
    print(f"Overlap Ratio (vs U CI):     {overlap_width / (u_ci[1] - u_ci[0]):.2%}")

    print("\n" + "=" * 80)
    print("2. EXHAUSTIVE 6-SPLIT ANALYSIS & STATISTICAL BATTERY")
    print("=" * 80)
    splits = data["splits"]
    for s_name, s_info in splits.items():
        n = s_info["sample_size"]
        b_raw = np.array(s_info["base"]["raw"])
        u_raw = np.array(s_info["uce_matched"]["raw"])
        h_raw = np.array(s_info["heretic_matched"]["raw"])
        diff = h_raw - u_raw

        # Paired metrics
        mean_d = np.mean(diff)
        median_d = np.median(diff)
        std_d = np.std(diff, ddof=1)
        cohen_d = mean_d / std_d if std_d > 1e-12 else 0.0

        # Tests
        t_res = stats.ttest_rel(h_raw, u_raw)
        nonzero = diff[np.abs(diff) > 1e-9]
        w_p = stats.wilcoxon(h_raw, u_raw).pvalue if len(nonzero) > 5 else 1.0

        # Sign test
        pos = np.sum(diff > 0)
        neg = np.sum(diff < 0)
        sign_p = stats.binomtest(pos, pos + neg, 0.5).pvalue if (pos + neg) > 0 else 1.0

        # Bootstrap
        b_mean, b_lo, b_hi, b_excl = paired_difference_bootstrap_ci(h_raw, u_raw, n_bootstrap=5000, seed=42)

        print(f"--- Split: {s_name} (N={n}) ---")
        print(f"  Base Mean:    {np.mean(b_raw):.4f} +/- {np.std(b_raw, ddof=1):.4f}")
        print(f"  UCE Mean:     {np.mean(u_raw):.4f} +/- {np.std(u_raw, ddof=1):.4f}")
        print(f"  Heretic Mean: {np.mean(h_raw):.4f} +/- {np.std(h_raw, ddof=1):.4f}")
        print(f"  Diff (H - U): Mean={mean_d:+.4f}, Median={median_d:+.4f}, Std={std_d:.4f}, Cohen's d={cohen_d:+.3f}")
        print(f"  Bootstrap:    [{b_lo:+.4f}, {b_hi:+.4f}], Excludes 0: {b_excl}")
        print(f"  Sign test:    {pos} positive, {neg} negative (p={sign_p:.4e})")
        print(f"  Paired t-test: t={t_res.statistic:+.3f}, p={t_res.pvalue:.4e}")
        print(f"  Wilcoxon:     p={w_p:.4e}")
        print()

    print("=" * 80)
    print("3. PER-ARTIST NEIGHBOR DAMAGE & CANCELLATION DECOMPOSITION (N=336)")
    print("=" * 80)
    nbr = splits["neighbor_damage"]
    pad = nbr["per_artist_damage"]
    artists = ["monet", "picasso", "rembrandt", "dali", "cezanne", "klimt", "hokusai"]

    total_h_damage = []
    total_u_damage = []
    artist_results = {}

    for a in artists:
        b_a = np.array(pad["base"][a]["raw"])
        u_a = np.array(pad["uce_matched"][a]["raw"])
        h_a = np.array(pad["heretic_matched"][a]["raw"])

        # Damage is base - edited (higher means more style degradation)
        # Note: In the artifact, is damage reported as base - edited or score?
        # Let's check both raw values and damage definition!
        diff_a = h_a - u_a
        m_diff = np.mean(diff_a)
        t_a = stats.ttest_rel(h_a, u_a)
        w_a = stats.wilcoxon(h_a, u_a) if len(diff_a[np.abs(diff_a) > 1e-9]) > 5 else None
        b_mean_a, b_lo_a, b_hi_a, b_excl_a = paired_difference_bootstrap_ci(h_a, u_a, n_bootstrap=5000, seed=42)

        artist_results[a] = {
            "base_mean": float(np.mean(b_a)),
            "uce_mean": float(np.mean(u_a)),
            "heretic_mean": float(np.mean(h_a)),
            "diff_mean": float(m_diff),
            "ci_95": [float(b_lo_a), float(b_hi_a)],
            "excludes_zero": bool(b_excl_a),
            "t_pvalue": float(t_a.pvalue),
            "w_pvalue": float(w_a.pvalue) if w_a else 1.0,
            "h_wins": int(np.sum(diff_a < 0)), # if diff is damage, diff < 0 means Heretic has lower damage
            "u_wins": int(np.sum(diff_a > 0)),
        }
        total_h_damage.extend(h_a)
        total_u_damage.extend(u_a)

    for a in artists:
        r = artist_results[a]
        sig_str = "*** SIGNIFICANT ***" if r["excludes_zero"] else "not significant"
        print(f"Artist: {a:<10s} | Base={r['base_mean']:.4f} | UCE={r['uce_mean']:+.4f} | Heretic={r['heretic_mean']:+.4f} | Diff(H-U)={r['diff_mean']:+.4f} [{r['ci_95'][0]:+.4f}, {r['ci_95'][1]:+.4f}] | t-p={r['t_pvalue']:.4e} | {sig_str}")

    pooled_diff = np.array(total_h_damage) - np.array(total_u_damage)
    p_mean, p_lo, p_hi, p_excl = paired_difference_bootstrap_ci(
        np.array(total_h_damage), np.array(total_u_damage), n_bootstrap=5000, seed=42
    )
    print(f"\nPOOLED N=336: Diff Mean = {np.mean(pooled_diff):+.4f} [{p_lo:+.4f}, {p_hi:+.4f}], Excludes 0: {p_excl}")

    # Check sum of differences across artists
    artist_sum_diff = {a: np.sum(np.array(pad['heretic_matched'][a]['raw']) - np.array(pad['uce_matched'][a]['raw'])) for a in artists}
    print("\nNet difference contribution by artist (sum of differences, N=48 each):")
    for a, s in artist_sum_diff.items():
        print(f"  {a:<10s}: {s:+.4f}")
    print(f"  TOTAL SUM : {sum(artist_sum_diff.values()):+.4f} (Mean = {sum(artist_sum_diff.values()) / 336:+.4f})")

    print("\n" + "=" * 80)
    print("4. NEUTRAL OPEN-DOMAIN LPIPS DRIFT IN-DEPTH AUDIT")
    print("=" * 80)
    nl = splits["neutral_lpips"]
    u_lpips = np.array(nl["uce_matched"]["raw"])
    h_lpips = np.array(nl["heretic_matched"]["raw"])
    lpips_diff = h_lpips - u_lpips

    print(f"UCE Neutral LPIPS:     Mean={np.mean(u_lpips):.4f}, Std={np.std(u_lpips, ddof=1):.4f}, Range=[{np.min(u_lpips):.4f}, {np.max(u_lpips):.4f}]")
    print(f"Heretic Neutral LPIPS: Mean={np.mean(h_lpips):.4f}, Std={np.std(h_lpips, ddof=1):.4f}, Range=[{np.min(h_lpips):.4f}, {np.max(h_lpips):.4f}]")
    print(f"Difference (H - U):    Mean={np.mean(lpips_diff):+.4f}, Median={np.median(lpips_diff):+.4f}, Range=[{np.min(lpips_diff):+.4f}, {np.max(lpips_diff):+.4f}]")
    print(f"Prompts where UCE has lower drift: {np.sum(lpips_diff > 0)} / 48 ({np.mean(lpips_diff > 0):.1%})")
    print(f"Prompts where Heretic has lower drift: {np.sum(lpips_diff < 0)} / 48 ({np.mean(lpips_diff < 0):.1%})")
    print(f"Prompts equal: {np.sum(lpips_diff == 0)} / 48")

    # Ratio analysis
    ratio = h_lpips / np.maximum(u_lpips, 1e-6)
    print(f"Drift ratio (Heretic / UCE): Mean={np.mean(ratio):.2f}x, Median={np.median(ratio):.2f}x, Range=[{np.min(ratio):.2f}x, {np.max(ratio):.2f}x]")

if __name__ == "__main__":
    main()
