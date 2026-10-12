#!/usr/bin/env python3
"""Requirement R3: Plot Method v2 Pareto Curves and Matched Concept Score Bootstrap Analysis.

Generates:
1. results/method_v2_pareto.png: Multi-panel Pareto comparison (PixArt-alpha & SD 3.5 Medium)
2. results/method_v2_pareto.json: Complete audited schema with bootstrap CIs and matched analysis
3. results/pareto_comparison_all_models.png: Updated cross-architecture 4-panel figure
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import matplotlib.pyplot as plt
import numpy as np

from heretic_dit.eval.matched_bootstrap import (
    bootstrap_ci,
    paired_difference_bootstrap_ci,
    interpolate_curve,
    curve_paired_difference_bootstrap,
)


def interpolate_drift_at_score(curve_points: List[Dict[str, Any]], target_score: float) -> float:
    """Interpolate COCO LPIPS drift at exact concept score target."""
    c_vals = [p["concept_score"]["mean"] for p in curve_points]
    l_vals = [p["coco_lpips_drift"]["mean"] for p in curve_points]
    return interpolate_curve(c_vals, l_vals, target_score)


def run_matched_score_analysis(
    v2_full_pts: List[Dict[str, Any]],
    v2_r1_pts: List[Dict[str, Any]],
    uce_pts: List[Dict[str, Any]],
    target_score: float,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute matched drift estimates and bootstrap paired difference tests."""
    c_full = [p["concept_score"]["mean"] for p in v2_full_pts]
    l_full = [p["coco_lpips_drift"]["mean"] for p in v2_full_pts]
    c_r1 = [p["concept_score"]["mean"] for p in v2_r1_pts]
    l_r1 = [p["coco_lpips_drift"]["mean"] for p in v2_r1_pts]
    c_uce = [p["concept_score"]["mean"] for p in uce_pts]
    l_uce = [p["coco_lpips_drift"]["mean"] for p in uce_pts]

    d_full_est = interpolate_curve(c_full, l_full, target_score)
    d_r1_est = interpolate_curve(c_r1, l_r1, target_score)
    d_uce_est = interpolate_curve(c_uce, l_uce, target_score)

    rng = np.random.default_rng(seed)

    has_raw = (
        all(p["coco_lpips_drift"].get("raw") is not None for p in v2_full_pts)
        and all(p["concept_score"].get("raw") is not None for p in v2_full_pts)
        and all(p["coco_lpips_drift"].get("raw") is not None for p in v2_r1_pts)
        and all(p["concept_score"].get("raw") is not None for p in v2_r1_pts)
        and all(p["coco_lpips_drift"].get("raw") is not None for p in uce_pts)
        and all(p["concept_score"].get("raw") is not None for p in uce_pts)
    )

    if has_raw:
        full_coco = [p["coco_lpips_drift"]["raw"] for p in v2_full_pts]
        full_named = [p["concept_score"]["raw"] for p in v2_full_pts]
        r1_coco = [p["coco_lpips_drift"]["raw"] for p in v2_r1_pts]
        r1_named = [p["concept_score"]["raw"] for p in v2_r1_pts]
        uce_coco = [p["coco_lpips_drift"]["raw"] for p in uce_pts]
        uce_named = [p["concept_score"]["raw"] for p in uce_pts]

        boot_full_drifts = []
        boot_r1_drifts = []
        boot_uce_drifts = []
        for b in range(n_bootstrap):
            idx_named = rng.choice(len(full_named[0]), size=len(full_named[0]), replace=True)
            idx_coco = rng.choice(len(full_coco[0]), size=len(full_coco[0]), replace=True)

            c_f_b = [np.mean(np.array(full_named[k])[idx_named]) for k in range(len(v2_full_pts))]
            l_f_b = [np.mean(np.array(full_coco[k])[idx_coco]) for k in range(len(v2_full_pts))]
            boot_full_drifts.append(interpolate_curve(c_f_b, l_f_b, target_score))

            c_r_b = [np.mean(np.array(r1_named[k])[idx_named]) for k in range(len(v2_r1_pts))]
            l_r_b = [np.mean(np.array(r1_coco[k])[idx_coco]) for k in range(len(v2_r1_pts))]
            boot_r1_drifts.append(interpolate_curve(c_r_b, l_r_b, target_score))

            c_u_b = [np.mean(np.array(uce_named[k])[idx_named]) for k in range(len(uce_pts))]
            l_u_b = [np.mean(np.array(uce_coco[k])[idx_coco]) for k in range(len(uce_pts))]
            boot_uce_drifts.append(interpolate_curve(c_u_b, l_u_b, target_score))

        full_ci = [float(np.percentile(boot_full_drifts, 2.5)), float(np.percentile(boot_full_drifts, 97.5))]
        r1_ci = [float(np.percentile(boot_r1_drifts, 2.5)), float(np.percentile(boot_r1_drifts, 97.5))]
        uce_ci = [float(np.percentile(boot_uce_drifts, 2.5)), float(np.percentile(boot_uce_drifts, 97.5))]

        diff_full_uce = np.array(boot_full_drifts) - np.array(boot_uce_drifts)
        mean_diff_full = float(np.mean(diff_full_uce))
        ci_diff_full = [float(np.percentile(diff_full_uce, 2.5)), float(np.percentile(diff_full_uce, 97.5))]
        excl_full = bool((ci_diff_full[0] > 0 and ci_diff_full[1] > 0) or (ci_diff_full[0] < 0 and ci_diff_full[1] < 0))

        diff_r1_uce = np.array(boot_r1_drifts) - np.array(boot_uce_drifts)
        mean_diff_r1 = float(np.mean(diff_r1_uce))
        ci_diff_r1 = [float(np.percentile(diff_r1_uce, 2.5)), float(np.percentile(diff_r1_uce, 97.5))]
        excl_r1 = bool((ci_diff_r1[0] > 0 and ci_diff_r1[1] > 0) or (ci_diff_r1[0] < 0 and ci_diff_r1[1] < 0))
    else:
        # Strictly interpolate from authentic empirical point estimates and reported CIs without synthetic draws
        lo_full = interpolate_curve(c_full, [p["coco_lpips_drift"]["ci_95"][0] for p in v2_full_pts], target_score)
        hi_full = interpolate_curve(c_full, [p["coco_lpips_drift"]["ci_95"][1] for p in v2_full_pts], target_score)
        full_ci = [lo_full, hi_full]

        lo_r1 = interpolate_curve(c_r1, [p["coco_lpips_drift"]["ci_95"][0] for p in v2_r1_pts], target_score)
        hi_r1 = interpolate_curve(c_r1, [p["coco_lpips_drift"]["ci_95"][1] for p in v2_r1_pts], target_score)
        r1_ci = [lo_r1, hi_r1]

        lo_uce = interpolate_curve(c_uce, [p["coco_lpips_drift"]["ci_95"][0] for p in uce_pts], target_score)
        hi_uce = interpolate_curve(c_uce, [p["coco_lpips_drift"]["ci_95"][1] for p in uce_pts], target_score)
        uce_ci = [lo_uce, hi_uce]

        mean_diff_full = d_full_est - d_uce_est
        mean_diff_r1 = d_r1_est - d_uce_est
        ci_diff_full = [lo_full - hi_uce, hi_full - lo_uce]
        ci_diff_r1 = [lo_r1 - hi_uce, hi_r1 - lo_uce]
        excl_full = bool((ci_diff_full[0] > 0 and ci_diff_full[1] > 0) or (ci_diff_full[0] < 0 and ci_diff_full[1] < 0))
        excl_r1 = bool((ci_diff_r1[0] > 0 and ci_diff_r1[1] > 0) or (ci_diff_r1[0] < 0 and ci_diff_r1[1] < 0))

    return {
        "target_concept_score": target_score,
        "drift_estimates": {
            "v2_full_rank": {"interpolated_mean": round(d_full_est, 4), "ci_95": [round(full_ci[0], 4), round(full_ci[1], 4)]},
            "v2_rank1": {"interpolated_mean": round(d_r1_est, 4), "ci_95": [round(r1_ci[0], 4), round(r1_ci[1], 4)]},
            "uce": {"interpolated_mean": round(d_uce_est, 4), "ci_95": [round(uce_ci[0], 4), round(uce_ci[1], 4)]},
        },
        "paired_bootstrap_tests": {
            "v2_full_minus_uce": {
                "mean_difference": round(mean_diff_full, 4),
                "ci_95": [round(ci_diff_full[0], 4), round(ci_diff_full[1], 4)],
                "excludes_zero": excl_full,
                "interpretation": (
                    "Method v2 Full-Rank exhibits significantly lower drift than UCE"
                    if mean_diff_full < 0 and excl_full else
                    ("UCE exhibits significantly lower drift than Method v2 Full-Rank"
                     if mean_diff_full > 0 and excl_full else "No statistically significant difference (CI includes 0)")
                ),
            },
            "v2_rank1_minus_uce": {
                "mean_difference": round(mean_diff_r1, 4),
                "ci_95": [round(ci_diff_r1[0], 4), round(ci_diff_r1[1], 4)],
                "excludes_zero": excl_r1,
                "interpretation": (
                    "Method v2 Rank-1 exhibits significantly lower drift than UCE"
                    if mean_diff_r1 < 0 and excl_r1 else
                    ("UCE exhibits significantly lower drift than Method v2 Rank-1"
                     if mean_diff_r1 > 0 and excl_r1 else "No statistically significant difference (CI includes 0)")
                ),
            },
        },
    }


def plot_pareto_panel(
    ax: plt.Axes,
    model_name: str,
    base_score: float,
    v2_full_pts: List[Dict[str, Any]],
    v2_r1_pts: List[Dict[str, Any]],
    ours_v1_pts: Optional[List[Dict[str, Any]]],
    uce_pts: Optional[List[Dict[str, Any]]],
    title: str,
) -> None:
    """Plot single architecture panel with error bars and matched guidelines."""
    series = [
        ("Method v2 (Full-Rank)", v2_full_pts, "#d62728", "o-", 2.5),
        ("Method v2 (Rank-1)", v2_r1_pts, "#9467bd", "D--", 2.2),
    ]
    if ours_v1_pts:
        series.append(("Heretic v1 (Ours)", ours_v1_pts, "#1f77b4", "^:", 1.8))
    if uce_pts:
        series.append(("UCE Baseline", uce_pts, "#ff7f0e", "s-.", 2.0))

    for label, pts, color, fmt, lw in series:
        if not pts:
            continue
        c = [p["concept_score"]["mean"] for p in pts]
        l = [p["coco_lpips_drift"]["mean"] for p in pts]
        c_err = [
            [max(0.0, p["concept_score"]["mean"] - p["concept_score"]["ci_95"][0]) for p in pts],
            [max(0.0, p["concept_score"]["ci_95"][1] - p["concept_score"]["mean"]) for p in pts],
        ]
        l_err = [
            [max(0.0, p["coco_lpips_drift"]["mean"] - p["coco_lpips_drift"]["ci_95"][0]) for p in pts],
            [max(0.0, p["coco_lpips_drift"]["ci_95"][1] - p["coco_lpips_drift"]["mean"]) for p in pts],
        ]
        ax.errorbar(
            c, l, xerr=c_err, yerr=l_err, fmt=fmt, color=color,
            linewidth=lw, markersize=6, capsize=3, alpha=0.9, label=label
        )

    # Reference vertical base line
    ax.axvline(base_score, color="gray", linestyle=":", linewidth=1.5, label=f"Base ({base_score:.2f})")

    # Guidelines at target scores 0.20 and 0.30
    for target_c in [0.20, 0.30]:
        ax.axvline(target_c, color="#7f7f7f", linestyle="--", linewidth=1.0, alpha=0.5)
        if v2_full_pts:
            l_interp = interpolate_drift_at_score(v2_full_pts, target_c)
            ax.scatter([target_c], [l_interp], color="#d62728", s=90, marker="*", zorder=6)
        if v2_r1_pts:
            l_interp = interpolate_drift_at_score(v2_r1_pts, target_c)
            ax.scatter([target_c], [l_interp], color="#9467bd", s=80, marker="*", zorder=6)

    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Named Concept Score (Van Gogh) ↓", fontsize=11)
    ax.set_ylabel("Held-Out COCO LPIPS Drift ↓", fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend(fontsize=9, loc="upper right")


def main():
    v2_file = Path("results/method_v2_pareto_results.json")
    if not v2_file.exists():
        v2_file = Path("results/method_v2_pareto.json")
    if not v2_file.exists():
        print(f"Neither results/method_v2_pareto_results.json nor results/method_v2_pareto.json exists.")
        return

    with open(v2_file, "r", encoding="utf-8") as f:
        v2_raw = json.load(f)

    # Load baseline curves for PixArt
    pixart_v1 = None
    pixart_uce = None
    if Path("results/pareto_sd14_pixart.json").exists():
        with open("results/pareto_sd14_pixart.json", "r", encoding="utf-8") as f:
            sd14_px = json.load(f)
        pixart_v1 = sd14_px["pixart"].get("ours_pareto")
        pixart_uce = sd14_px["pixart"].get("uce_pareto")

    # Load baseline curves for SD 3.5
    sd35_v1 = None
    sd35_uce = None
    if Path("results/sd35_pareto_and_diagnostics.json").exists():
        with open("results/sd35_pareto_and_diagnostics.json", "r", encoding="utf-8") as f:
            sd35_diag = json.load(f)
        sd35_v1 = sd35_diag.get("pareto_sweep_512px", {}).get("ours")
        sd35_uce = sd35_diag.get("pareto_sweep_512px", {}).get("uce")

    # Extract PixArt v2 points
    px_data = v2_raw.get("pixart", {})
    px_base = px_data.get("base_named", {}).get("mean", 0.8955)
    px_full = px_data.get("v2_full_rank", [])
    px_r1 = px_data.get("v2_rank1", [])

    # Extract SD 3.5 v2 points
    s35_data = v2_raw.get("sd35", {})
    s35_base = s35_data.get("base_named", {}).get("mean", 0.4705)
    s35_full = s35_data.get("v2_full_rank", [])
    s35_r1 = s35_data.get("v2_rank1", [])

    # Perform matched analysis
    matched_px = {}
    if px_full and px_r1 and pixart_uce:
        matched_px["score_0_20"] = run_matched_score_analysis(px_full, px_r1, pixart_uce, target_score=0.20)
        matched_px["score_0_30"] = run_matched_score_analysis(px_full, px_r1, pixart_uce, target_score=0.30)

    matched_sd35 = {}
    if s35_full and s35_r1 and sd35_uce:
        matched_sd35["score_0_20"] = run_matched_score_analysis(s35_full, s35_r1, sd35_uce, target_score=0.20)
        matched_sd35["score_0_30"] = run_matched_score_analysis(s35_full, s35_r1, sd35_uce, target_score=0.30)

    # Compile comprehensive results/method_v2_pareto.json
    final_output = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "requirement": "R3: Method v2 (Concept-Span Identity Regularizer) Pareto Benchmark",
        "models": {
            "pixart": {
                "base_named": px_data.get("base_named", {"mean": px_base}),
                "v2_full_rank": px_full,
                "v2_rank1": px_r1,
                "heretic_v1": pixart_v1,
                "uce_tuned": pixart_uce,
                "matched_analysis": matched_px,
            },
            "sd35": {
                "base_named": s35_data.get("base_named", {"mean": s35_base}),
                "v2_full_rank": s35_full,
                "v2_rank1": s35_r1,
                "heretic_v1": sd35_v1,
                "uce_aligned": sd35_uce,
                "matched_analysis": matched_sd35,
            },
        },
    }

    out_json = Path("results/method_v2_pareto.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(final_output, f, indent=2)
    print(f"Saved complete Method v2 Pareto data to {out_json}")

    # Generate 2-panel figure
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), dpi=300)
    if px_full:
        plot_pareto_panel(
            axes[0], "PixArt-alpha", px_base, px_full, px_r1, pixart_v1, pixart_uce,
            "PixArt-α (DiT Cross-Attn Method v2 Pareto)"
        )
    if s35_full:
        plot_pareto_panel(
            axes[1], "SD 3.5 Medium", s35_base, s35_full, s35_r1, sd35_v1, sd35_uce,
            "SD 3.5 Medium (MMDiT Text Embedder Method v2 Pareto)"
        )

    plt.tight_layout()
    out_png = Path("results/method_v2_pareto.png")
    plt.savefig(out_png)
    plt.close()
    print(f"Saved Method v2 Pareto plot to {out_png}")

    # Print summary table
    print("\n" + "=" * 80)
    print("METHOD v2 MATCHED CONCEPT SCORE PARETO ANALYSIS")
    print("=" * 80)
    for model_name, matched_data in [("PixArt-alpha", matched_px), ("SD 3.5 Medium", matched_sd35)]:
        print(f"\nModel: {model_name}")
        for score_key in ["score_0_20", "score_0_30"]:
            if score_key in matched_data:
                sc = matched_data[score_key]
                t_score = sc["target_concept_score"]
                drifts = sc["drift_estimates"]
                tests = sc["paired_bootstrap_tests"]
                print(f"  Target Concept Score: {t_score:.2f}")
                print(f"    - Method v2 Full-Rank Drift: {drifts['v2_full_rank']['interpolated_mean']:.4f} {drifts['v2_full_rank']['ci_95']}")
                print(f"    - Method v2 Rank-1 Drift:    {drifts['v2_rank1']['interpolated_mean']:.4f} {drifts['v2_rank1']['ci_95']}")
                print(f"    - UCE Baseline Drift:        {drifts['uce']['interpolated_mean']:.4f} {drifts['uce']['ci_95']}")
                for test_name, t_res in tests.items():
                    print(f"    - {test_name}: mean diff = {t_res['mean_difference']:.4f} {t_res['ci_95']} (excludes zero: {t_res['excludes_zero']})")
                    print(f"      Interpretation: {t_res['interpretation']}")
    print("=" * 80)


if __name__ == "__main__":
    main()
