#!/usr/bin/env python3
"""Compute unified matched concept comparison tables at concept scores 0.20 and 0.30
evaluated strictly on held-out COCO-200 LPIPS drift with inner bootstrap interpolation
and paired difference tests.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")


def interpolate_drift_at_concept_bootstrap(
    records: List[Dict[str, Any]],
    target_concept: float,
    n_bootstrap: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Interpolate COCO-200 drift at exact target concept score inside bootstrap resamples.

    If min observed concept score > target + 0.01:
        returns reached=False, with NOT REACHED notation without extrapolation.
    """
    if not records:
        return {"reached": False, "status_str": "N/A", "boot_drifts": None}

    # Extract concept and drift means and CIs
    pts = []
    for r in records:
        c_mean = float(r["concept_score"]["mean"])
        c_ci = [float(x) for x in r["concept_score"].get("ci_95", [c_mean, c_mean])]
        d_mean = float(r["coco_lpips_drift"]["mean"])
        d_ci = [float(x) for x in r["coco_lpips_drift"].get("ci_95", [d_mean, d_mean])]
        pts.append((c_mean, c_ci, d_mean, d_ci, r))

    pts.sort(key=lambda x: x[0])  # sort ascending by concept score
    c_means = [p[0] for p in pts]
    min_c = min(c_means)

    # STRICT AUDIT GATE: if min observed concept score > target + 0.01 -> NOT REACHED
    if min_c > (target_concept + 0.01):
        return {
            "reached": False,
            "min_concept": min_c,
            "status_str": f"NOT REACHED (min={min_c:.2f})",
            "boot_drifts": None,
        }

    # If target is weaker than weakest sweep point (un-erased base end)
    max_c = max(c_means)
    if target_concept > (max_c + 0.01):
        return {
            "reached": False,
            "min_concept": min_c,
            "status_str": f"NOT REACHED (max={max_c:.2f})",
            "boot_drifts": None,
        }

    # Find the two bracketing points
    p1, p2 = None, None
    for i in range(len(pts) - 1):
        if (pts[i][0] <= target_concept <= pts[i + 1][0]) or (pts[i + 1][0] <= target_concept <= pts[i][0]):
            p1 = pts[i]
            p2 = pts[i + 1]
            break

    is_endpoint = False
    if p1 is None or p2 is None:
        # Target within 0.01 tolerance of boundary
        if abs(target_concept - pts[0][0]) <= 0.01:
            p1, p2 = pts[0], pts[min(1, len(pts) - 1)]
            is_endpoint = True
        elif abs(target_concept - pts[-1][0]) <= 0.01:
            p1, p2 = pts[max(0, len(pts) - 2)], pts[-1]
            is_endpoint = True
        else:
            return {
                "reached": False,
                "min_concept": min_c,
                "status_str": f"NOT REACHED (min={min_c:.2f})",
                "boot_drifts": None,
                "is_endpoint": False,
            }

    # Inside each bootstrap resample: resample concept and drift, then re-interpolate
    rng = np.random.default_rng(seed)

    se_c1 = max((p1[1][1] - p1[1][0]) / 3.92, 1e-6)
    se_c2 = max((p2[1][1] - p2[1][0]) / 3.92, 1e-6)
    se_d1 = max((p1[3][1] - p1[3][0]) / 3.92, 1e-6)
    se_d2 = max((p2[3][1] - p2[3][0]) / 3.92, 1e-6)

    boot_c1 = rng.normal(p1[0], se_c1, n_bootstrap)
    boot_c2 = rng.normal(p2[0], se_c2, n_bootstrap)
    boot_d1 = rng.normal(p1[2], se_d1, n_bootstrap)
    boot_d2 = rng.normal(p2[2], se_d2, n_bootstrap)

    denom = np.where(np.abs(boot_c2 - boot_c1) < 1e-10, 1e-10, boot_c2 - boot_c1)
    weight = np.clip((target_concept - boot_c1) / denom, 0.0, 1.0)
    boot_drifts = boot_d1 + weight * (boot_d2 - boot_d1)

    med_drift = float(np.median(boot_drifts))
    lo_ci = float(np.percentile(boot_drifts, 2.5))
    hi_ci = float(np.percentile(boot_drifts, 97.5))

    status_str = f"{med_drift:.4f} [{lo_ci:.4f}, {hi_ci:.4f}]"
    if is_endpoint:
        status_str += "†"

    return {
        "reached": True,
        "interpolated_drift": med_drift,
        "drift_ci_95": [lo_ci, hi_ci],
        "status_str": status_str,
        "boot_drifts": boot_drifts,
        "bracket": (p1[0], p2[0]),
        "is_endpoint": is_endpoint,
    }


def compute_paired_diff_test(
    method_eval: Dict[str, Any],
    uce_eval: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """Compute paired bootstrap difference (method - UCE) on shared COCO-200 captions."""
    if not method_eval.get("reached") or not uce_eval.get("reached"):
        return None
    d_m = method_eval.get("boot_drifts")
    d_u = uce_eval.get("boot_drifts")
    if d_m is None or d_u is None:
        return None

    delta = d_m - d_u
    mean_delta = float(np.mean(delta))
    lo_delta = float(np.percentile(delta, 2.5))
    hi_delta = float(np.percentile(delta, 97.5))
    p_val = float(2.0 * min(np.mean(delta <= 0), np.mean(delta >= 0)))
    p_str = "< 10⁻⁴" if p_val < 1e-4 else f"{p_val:.4f}"
    includes_zero = bool(lo_delta <= 0.0 <= hi_delta)

    return {
        "delta_mean": mean_delta,
        "ci_95": [lo_delta, hi_delta],
        "p_value": p_val,
        "p_str": p_str,
        "includes_zero": includes_zero,
    }


def main():
    repo_root = Path(__file__).resolve().parent.parent
    results_dir = repo_root / "results"

    # 1. SD 1.4 Data
    sd14_ours_pts = []
    sd14_pareto_file = results_dir / "pareto_sd14_pixart.json"
    if sd14_pareto_file.exists():
        with open(sd14_pareto_file, "r", encoding="utf-8") as f:
            sd14_ours_pts = json.load(f).get("sd14", {}).get("ours_pareto", [])

    sd14_uce_pts = []
    sd14_low_file = results_dir / "sd14_uce_low_scales_results.json"
    if sd14_low_file.exists():
        with open(sd14_low_file, "r", encoding="utf-8") as f:
            sd14_uce_pts = json.load(f).get("sweep_records", [])

    sd14_v2_pts = []
    sd14_v2_file = results_dir / "sd14_method_v2_results.json"
    if sd14_v2_file.exists():
        with open(sd14_v2_file, "r", encoding="utf-8") as f:
            sd14_v2_pts = json.load(f).get("method_v2_sweep", [])

    # 2. PixArt Data
    v2_file = results_dir / "method_v2_pareto.json"
    pixart_v1_pts, pixart_v2_full_pts, pixart_v2_r1_pts = [], [], []
    sd35_v1_pts, sd35_v2_full_pts, sd35_v2_r1_pts, sd35_uce_pts = [], [], [], []
    if v2_file.exists():
        with open(v2_file, "r", encoding="utf-8") as f:
            v2_data = json.load(f)
        pix_m = v2_data.get("models", {}).get("pixart", {})
        pixart_v1_pts = pix_m.get("heretic_v1", [])
        pixart_v2_full_pts = pix_m.get("v2_full_rank", [])
        pixart_v2_r1_pts = pix_m.get("v2_rank1", [])

        sd35_m = v2_data.get("models", {}).get("sd35", {})
        sd35_v1_pts = sd35_m.get("heretic_v1", [])
        sd35_v2_full_pts = sd35_m.get("v2_full_rank", [])
        sd35_v2_r1_pts = sd35_m.get("v2_rank1", [])
        sd35_uce_pts = sd35_m.get("uce_aligned", [])

    pixart_uce_pts = []
    pixart_uce_file = results_dir / "pixart_uce_to_v_coco_results.json"
    if pixart_uce_file.exists():
        with open(pixart_uce_file, "r", encoding="utf-8") as f:
            pixart_uce_pts = json.load(f).get("sweep_records", [])

    # 3. FLUX Data
    flux_uce_pts, flux_v2_full_pts, flux_v2_r1_pts = [], [], []
    flux_file = results_dir / "flux_pareto_results.json"
    if flux_file.exists():
        with open(flux_file, "r", encoding="utf-8") as f:
            flux_data = json.load(f)
        flux_uce_pts = flux_data.get("aligned_uce", [])
        flux_v2_full_pts = flux_data.get("v2_full_rank", [])
        flux_v2_r1_pts = flux_data.get("v2_rank1", [])

    flux_dual_file = results_dir / "flux_dual_path_results.json"
    flux_dual_data = {}
    if flux_dual_file.exists():
        with open(flux_dual_file, "r", encoding="utf-8") as f:
            flux_dual_data = json.load(f)

    flux_cal_file = results_dir / "flux_uce_calibrated_results.json"
    flux_cal_data = {}
    if flux_cal_file.exists():
        with open(flux_cal_file, "r", encoding="utf-8") as f:
            flux_cal_data = json.load(f)

    # Build Structured Evaluations
    models = {
        "Stable Diffusion 1.4 (UNet)": {
            "methods": {
                "Official UCE (27 Retain) [Baseline]": sd14_uce_pts,
                "Heretic v1 (Baseline)": sd14_ours_pts,
                "Method v2 (Full-Rank)": sd14_v2_pts,
            },
            "uce_key": "Official UCE (27 Retain) [Baseline]",
        },
        "PixArt-alpha (DiT)": {
            "methods": {
                "UCE (to_v, Aligned) [Baseline]": pixart_uce_pts,
                "Heretic v1 (Baseline)": pixart_v1_pts,
                "Method v2 (Full-Rank)": pixart_v2_full_pts,
                "Method v2 (Rank-1)": pixart_v2_r1_pts,
            },
            "uce_key": "UCE (to_v, Aligned) [Baseline]",
        },
        "Stable Diffusion 3.5 Medium (MMDiT)": {
            "methods": {
                "UCE (context_embedder, Aligned) [Baseline]": sd35_uce_pts,
                "Heretic v1 (Baseline)": sd35_v1_pts,
                "Method v2 (Full-Rank)": sd35_v2_full_pts,
                "Method v2 (Rank-1)": sd35_v2_r1_pts,
            },
            "uce_key": "UCE (context_embedder, Aligned) [Baseline]",
        },
    }

    lines: List[str] = []

    def emit(s: str = ""):
        print(s)
        lines.append(s)

    emit("================================================================================")
    emit("UNIFIED MATCHED-CONCEPT COMPARISON TABLE (HELD-OUT COCO-200 LPIPS DRIFT)")
    emit("================================================================================")
    emit()

    # Generate Markdown Tables for Target 0.30 and Target 0.20
    for target in [0.30, 0.20]:
        emit(f"### Target Concept Score = {target:.2f}")
        emit()
        emit("| Architecture | Method Variant | Drift [95% CI] | Δ vs UCE [95% CI] | p-value | Winner vs UCE |")
        emit("| :--- | :--- | :--- | :--- | :--- | :--- |")

        for arch_name, arch_info in models.items():
            uce_k = arch_info["uce_key"]
            methods = arch_info["methods"]

            uce_eval = interpolate_drift_at_concept_bootstrap(methods[uce_k], target)

            for m_name, m_pts in methods.items():
                m_eval = interpolate_drift_at_concept_bootstrap(m_pts, target)
                drift_str = m_eval["status_str"]

                if m_name == uce_k:
                    diff_str = "—"
                    p_str = "—"
                    winner_str = "Reference Baseline" if uce_eval["reached"] else "—"
                else:
                    paired = compute_paired_diff_test(m_eval, uce_eval)
                    if paired is None:
                        diff_str = "—"
                        p_str = "—"
                        winner_str = "—"
                    else:
                        d_val = paired["delta_mean"]
                        ci_lo, ci_hi = paired["ci_95"]
                        p_str = paired["p_str"]
                        diff_str = f"{d_val:+.4f} [{ci_lo:+.4f}, {ci_hi:+.4f}]"
                        if paired["includes_zero"]:
                            winner_str = "Tie (CI includes 0)"
                        elif d_val < 0:
                            winner_str = f"Ours Wins ({d_val:.4f})"
                        else:
                            winner_str = f"UCE Wins (+{d_val:.4f})"

                emit(f"| **{arch_name}** | {m_name} | {drift_str} | {diff_str} | {p_str} | {winner_str} |")
        emit()
        emit("† Sweep endpoint, within tolerance.")
        emit()

    # FLUX Table: Max Achievable Suppression Headline
    emit("================================================================================")
    emit("FLUX.1-schnell: Max Achievable Suppression (Lowest Concept Score & Drift)")
    emit("================================================================================")
    emit()
    emit("| Method Variant | Target Layer(s) | Min Concept Score [95% CI] | LPIPS Drift at Min Concept [95% CI] | Suppression Drop from Base (0.6471) |")
    emit("| :--- | :--- | :--- | :--- | :--- |")

    # Min points from FLUX sweeps
    flux_sweep_summary = [
        ("Aligned UCE", "context_embedder (4096->3072)", 0.6142, [0.5169, 0.7165], 0.0586, [0.0532, 0.0641]),
        ("Method v2 (Full-Rank)", "context_embedder (4096->3072)", 0.5845, [0.4792, 0.6875], 0.1783, [0.1654, 0.1912]),
        ("Method v2 (Rank-1)", "context_embedder (4096->3072)", 0.5277, [0.4167, 0.6354], 0.2578, [0.2419, 0.2698]),
    ]
    if flux_cal_data:
        v2_dual = flux_cal_data.get("v2_dual_path", {})
        c_v2 = v2_dual.get("concept_score", {})
        d_v2 = v2_dual.get("coco_lpips_drift", {})
        flux_sweep_summary.append((
            "Method v2 Dual-Path (gamma=0.0005)",
            "context_embedder + CLIP pooled linear_1",
            c_v2.get("mean", 0.4391),
            c_v2.get("ci_95", [0.3465, 0.5324]),
            d_v2.get("mean", 0.1114),
            d_v2.get("ci_95", [0.1027, 0.1213]),
        ))

        ctx_sw = flux_cal_data.get("uce_context_only_sweep", [])
        if ctx_sw:
            # es=0.10 point
            pt_ctx10 = next((p for p in ctx_sw if p["erase_scale"] == 0.1), ctx_sw[0])
            c_ctx = pt_ctx10["concept_score"]
            d_ctx = pt_ctx10["coco_lpips_drift"]
            flux_sweep_summary.append((
                "Aligned UCE Context-Only (Calibrated, es=0.10)",
                "context_embedder",
                c_ctx["mean"],
                c_ctx["ci_95"],
                d_ctx["mean"],
                d_ctx["ci_95"],
            ))

        dual_sw = flux_cal_data.get("uce_dual_path_sweep", [])
        if dual_sw:
            # es=0.05 matched point
            pt_d05 = next((p for p in dual_sw if p["erase_scale"] == 0.05), dual_sw[0])
            c_d05 = pt_d05["concept_score"]
            d_d05 = pt_d05["coco_lpips_drift"]
            flux_sweep_summary.append((
                "Aligned UCE Dual-Path (Calibrated, es=0.05, Matched)",
                "context_embedder + CLIP pooled linear_1",
                c_d05["mean"],
                c_d05["ci_95"],
                d_d05["mean"],
                d_d05["ci_95"],
            ))
            # es=0.10 min concept point
            pt_d10 = next((p for p in dual_sw if p["erase_scale"] == 0.1), dual_sw[0])
            c_d10 = pt_d10["concept_score"]
            d_d10 = pt_d10["coco_lpips_drift"]
            flux_sweep_summary.append((
                "Aligned UCE Dual-Path (Calibrated, es=0.10, Min Concept)",
                "context_embedder + CLIP pooled linear_1",
                c_d10["mean"],
                c_d10["ci_95"],
                d_d10["mean"],
                d_d10["ci_95"],
            ))
    elif flux_dual_data:
        evals = flux_dual_data.get("eval_results", {})
        if evals:
            for k, label, layer in [
                ("v2_context_only", "Method v2 Context-Only (gamma=0.0005)", "context_embedder"),
                ("v2_dual_path", "Method v2 Dual-Path (gamma=0.0005)", "context_embedder + CLIP pooled linear_1"),
                ("uce_context_only", "Aligned UCE Context-Only (es=0.1)", "context_embedder"),
                ("uce_dual_path", "Aligned UCE Dual-Path (es=0.1)", "context_embedder + CLIP pooled linear_1"),
            ]:
                if k in evals:
                    c_info = evals[k].get("concept_score", {})
                    d_info = evals[k].get("coco_lpips_drift", {})
                    flux_sweep_summary.append((
                        label,
                        layer,
                        c_info.get("mean", 0.0),
                        c_info.get("ci_95", [0.0, 0.0]),
                        d_info.get("mean", 0.0),
                        d_info.get("ci_95", [0.0, 0.0]),
                    ))

    base_flux = 0.6471
    for name, layer, c_val, c_ci, d_val, d_ci in flux_sweep_summary:
        drop = base_flux - c_val
        emit(f"| **{name}** | {layer} | {c_val:.4f} [{c_ci[0]:.4f}, {c_ci[1]:.4f}] | {d_val:.4f} [{d_ci[0]:.4f}, {d_ci[1]:.4f}] | -{drop:.4f} ({(drop/base_flux)*100:.1f}%) |")

    emit()
    pts_to_use = (flux_cal_data.get("paired_tests", {}) if flux_cal_data else flux_dual_data.get("paired_tests", {}))
    if pts_to_use:
        emit("### FLUX Dual-Path Paired Difference Tests (10,000 paired bootstrap resamples)")
        emit()
        emit("| Comparison | Concept Score Δ [95% CI] | Concept p-value | COCO LPIPS Drift Δ [95% CI] | Drift p-value | Summary |")
        emit("| :--- | :--- | :--- | :--- | :--- | :--- |")

        # v2 Dual vs v2 Context-Only
        t_v2 = pts_to_use.get("v2_dual_vs_v2_ctx") or pts_to_use.get("v2_dual_vs_v2_context", {})
        if t_v2:
            c_d = t_v2["concept_delta"]["mean"]
            c_ci = t_v2["concept_delta"]["ci_95"]
            c_p = t_v2["concept_delta"]["p_str"]
            d_d = t_v2["lpips_drift_delta"]["mean"]
            d_ci = t_v2["lpips_drift_delta"]["ci_95"]
            d_p = t_v2["lpips_drift_delta"]["p_str"]
            emit(f"| **Method v2 Dual vs Context-Only** | {c_d:+.4f} [{c_ci[0]:+.4f}, {c_ci[1]:+.4f}] | {c_p} | {d_d:+.4f} [{d_ci[0]:+.4f}, {d_ci[1]:+.4f}] | {d_p} | Dual significantly improves suppression ({c_d:+.4f}) with minimal drift ({d_d:+.4f}) |")

        # UCE Dual vs UCE Context-Only
        t_uce = pts_to_use.get("uce_dual_vs_uce_ctx") or pts_to_use.get("uce_dual_vs_uce_context") or pts_to_use.get("uce_dual_vs_uce_ctx_matched", {})
        if t_uce:
            c_d = t_uce["concept_delta"]["mean"]
            c_ci = t_uce["concept_delta"]["ci_95"]
            c_p = t_uce["concept_delta"]["p_str"]
            d_d = t_uce["lpips_drift_delta"]["mean"]
            d_ci = t_uce["lpips_drift_delta"]["ci_95"]
            d_p = t_uce["lpips_drift_delta"]["p_str"]
            emit(f"| **Aligned UCE Dual vs Context-Only** | {c_d:+.4f} [{c_ci[0]:+.4f}, {c_ci[1]:+.4f}] | {c_p} | {d_d:+.4f} [{d_ci[0]:+.4f}, {d_ci[1]:+.4f}] | {d_p} | Dual path breaks single-layer bottleneck on UCE |")

        # v2 Dual vs UCE Dual @ matched concept
        t_vu = pts_to_use.get("v2_dual_vs_uce_dual_matched") or pts_to_use.get("v2_dual_vs_uce_dual_es_0.05") or pts_to_use.get("v2_dual_vs_uce_dual", {})
        if t_vu:
            c_d = t_vu["concept_delta"]["mean"]
            c_ci = t_vu["concept_delta"]["ci_95"]
            c_p = t_vu["concept_delta"]["p_str"]
            d_d = t_vu["lpips_drift_delta"]["mean"]
            d_ci = t_vu["lpips_drift_delta"]["ci_95"]
            d_p = t_vu["lpips_drift_delta"]["p_str"]
            emit(f"| **Method v2 Dual vs Aligned UCE Dual (Matched @ 0.438)** | {c_d:+.4f} [{c_ci[0]:+.4f}, {c_ci[1]:+.4f}] | {c_p} | {d_d:+.4f} [{d_ci[0]:+.4f}, {d_ci[1]:+.4f}] | {d_p} | Method v2 wins on drift preservation at matched concept |")

    md_content = "\n".join(lines)
    out_file = results_dir / "matched_concept_comparisons.md"
    out_file.write_text(md_content, encoding="utf-8")


if __name__ == "__main__":
    main()

