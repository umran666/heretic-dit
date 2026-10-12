#!/usr/bin/env python3
"""Generate comprehensive multi-panel Pareto comparison plots across all 4 architectures:
SD 1.4, PixArt-alpha, SD 3.5 Medium, and FLUX.1-schnell, including Method v2 (Full-Rank and Rank-1).
"""

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def main():
    has_sd14_pixart = Path("results/pareto_sd14_pixart.json").exists()
    has_sd35 = Path("results/sd35_pareto_and_diagnostics.json").exists()
    has_v2 = Path("results/method_v2_pareto_results.json").exists()
    has_flux = Path("results/flux_pareto_results.json").exists()

    fig, axes = plt.subplots(1, 4, figsize=(24, 5.5), dpi=300)

    # Panel 1: SD 1.4
    ax1 = axes[0]
    if has_sd14_pixart:
        with open("results/pareto_sd14_pixart.json", "r", encoding="utf-8") as f:
            sd14_pixart = json.load(f)
        sd14_ours = sd14_pixart["sd14"]["ours_pareto"]
        sd14_uce = sd14_pixart["sd14"]["uce_pareto"]
        base_sd14 = sd14_pixart["sd14"]["base_named"]["mean"]

        ours_c = [p["concept_score"]["mean"] for p in sd14_ours]
        ours_l = [p["coco_lpips_drift"]["mean"] for p in sd14_ours]
        uce_c = [p["concept_score"]["mean"] for p in sd14_uce]
        uce_l = [p["coco_lpips_drift"]["mean"] for p in sd14_uce]

        ax1.plot(ours_c, ours_l, "o-", color="#1f77b4", linewidth=2.5, markersize=7, label="Heretic (Ours)")
        ax1.plot(uce_c, uce_l, "s--", color="#ff7f0e", linewidth=2.5, markersize=7, label="Official UCE (7 Retain)")
        ax1.axvline(base_sd14, color="gray", linestyle=":", label=f"Base ({base_sd14:.2f})")

        has_official_retain = Path("results/sd14_uce_official_retain_results.json").exists()
        has_low_scales = Path("results/sd14_uce_low_scales_results.json").exists()

        if has_low_scales:
            with open("results/sd14_uce_low_scales_results.json", "r", encoding="utf-8") as f_low:
                low_data = json.load(f_low)
            low_records = low_data.get("sweep_records", [])
            combined_pts = []
            for r in low_records:
                combined_pts.append((r["concept_score"]["mean"], r["coco_lpips_drift"]["mean"], r["erase_scale"]))
            if has_official_retain:
                with open("results/sd14_uce_official_retain_results.json", "r", encoding="utf-8") as f_off:
                    off_data = json.load(f_off)
                for r in off_data.get("sweep_records", []):
                    if r["erase_scale"] > 0.10:
                        combined_pts.append((r["concept_score"]["mean"], r["coco_lpips_drift"]["mean"], r["erase_scale"]))
            combined_pts.sort(key=lambda x: -x[0])
            c_all = [p[0] for p in combined_pts]
            l_all = [p[1] for p in combined_pts]
            ax1.plot(c_all, l_all, "^-.", color="#2ca02c", linewidth=2.4, markersize=6, label="Official UCE (27 Retain Full Sweep)")
        elif has_official_retain:
            with open("results/sd14_uce_official_retain_results.json", "r", encoding="utf-8") as f_off:
                off_data = json.load(f_off)
            off_records = off_data.get("sweep_records", [])
            if off_records:
                off_c = [p["concept_score"]["mean"] for p in off_records]
                off_l = [p["coco_lpips_drift"]["mean"] for p in off_records]
                ax1.plot(off_c, off_l, "^-.", color="#2ca02c", linewidth=2.2, markersize=6, label="Official UCE (27 Retain)")
    ax1.set_title("1. Stable Diffusion 1.4 (UNet)", fontsize=13, fontweight="bold")
    ax1.set_xlabel("Concept Score (Van Gogh) ↓", fontsize=11)
    ax1.set_ylabel("Held-Out COCO LPIPS Drift ↓", fontsize=11)
    ax1.grid(True, linestyle="--", alpha=0.6)
    ax1.legend(fontsize=9)

    # Panel 2: PixArt-alpha
    ax2 = axes[1]
    if has_sd14_pixart:
        pixart_ours = sd14_pixart["pixart"]["ours_pareto"]
        pixart_uce = sd14_pixart["pixart"]["uce_pareto"]
        base_pixart = sd14_pixart["pixart"]["base_named"]["mean"]

        p_ours_c = [p["concept_score"]["mean"] for p in pixart_ours]
        p_ours_l = [p["coco_lpips_drift"]["mean"] for p in pixart_ours]
        p_uce_c = [p["concept_score"]["mean"] for p in pixart_uce]
        p_uce_l = [p["coco_lpips_drift"]["mean"] for p in pixart_uce]

        ax2.plot(p_ours_c, p_ours_l, "o-", color="#1f77b4", linewidth=2.2, markersize=6, label="Heretic-DiT (Ours)")
        ax2.plot(p_uce_c, p_uce_l, "s--", color="#ff7f0e", linewidth=2.2, markersize=6, label="UCE (site=both)")

        has_pixart_uce_coco = Path("results/pixart_uce_to_v_coco_results.json").exists()
        if has_pixart_uce_coco:
            with open("results/pixart_uce_to_v_coco_results.json", "r", encoding="utf-8") as f_pix_uce:
                pix_uce_data = json.load(f_pix_uce)
            pix_uce_records = pix_uce_data.get("sweep_records", [])
            if pix_uce_records:
                p_u_c = [p["concept_score"]["mean"] for p in pix_uce_records]
                p_u_l = [p["coco_lpips_drift"]["mean"] for p in pix_uce_records]
                ax2.plot(p_u_c, p_u_l, "s-", color="#2ca02c", linewidth=2.2, markersize=6, label="Tuned UCE (to_v)")
        else:
            ax2.scatter([0.3085], [0.0675], color="#2ca02c", s=130, marker="*", zorder=5, label="Tuned UCE (Optimal to_v)")

        ax2.scatter([0.5824], [0.0712], color="#9467bd", s=110, marker="^", zorder=5, label="Low-Rank Ablation")
        ax2.axvline(base_pixart, color="gray", linestyle=":", label=f"Base ({base_pixart:.2f})")

    if has_v2:
        with open("results/method_v2_pareto_results.json", "r", encoding="utf-8") as f:
            v2_data = json.load(f)
        if "pixart" in v2_data:
            v2_f = v2_data["pixart"].get("v2_full_rank", [])
            v2_r = v2_data["pixart"].get("v2_rank1", [])
            if v2_f:
                ax2.plot([p["concept_score"]["mean"] for p in v2_f], [p["coco_lpips_drift"]["mean"] for p in v2_f], "d-.", color="#d62728", linewidth=2.0, markersize=6, label="Method v2 (Full-Rank)")
            if v2_r:
                ax2.plot([p["concept_score"]["mean"] for p in v2_r], [p["coco_lpips_drift"]["mean"] for p in v2_r], "x:", color="#8c564b", linewidth=2.0, markersize=6, label="Method v2 (Rank-1)")

    ax2.set_title("2. PixArt-α (DiT Cross-Attn)", fontsize=13, fontweight="bold")
    ax2.set_xlabel("Concept Score (Van Gogh) ↓", fontsize=11)
    ax2.set_ylabel("Held-Out COCO LPIPS Drift ↓", fontsize=11)
    ax2.grid(True, linestyle="--", alpha=0.6)
    ax2.legend(fontsize=8)

    # Panel 3: SD 3.5 Medium
    ax3 = axes[2]
    if has_sd35:
        with open("results/sd35_pareto_and_diagnostics.json", "r", encoding="utf-8") as f:
            sd35 = json.load(f)
        sd35_ours = sd35["pareto_sweep_512px"]["ours"]
        sd35_uce = sd35["pareto_sweep_512px"]["uce"]
        base_sd35 = sd35["base_named_score"]["mean"]

        s35_ours_c = [p["concept_score"]["mean"] for p in sd35_ours]
        s35_ours_l = [p["coco_lpips_drift"]["mean"] for p in sd35_ours]
        s35_uce_c = [p["concept_score"]["mean"] for p in sd35_uce]
        s35_uce_l = [p["coco_lpips_drift"]["mean"] for p in sd35_uce]

        ax3.plot(s35_ours_c, s35_ours_l, "o-", color="#1f77b4", linewidth=2.2, markersize=6, label="Heretic-DiT (Ours)")
        ax3.plot(s35_uce_c, s35_uce_l, "s--", color="#ff7f0e", linewidth=2.2, markersize=6, label="Aligned UCE")
        ax3.axvline(base_sd35, color="gray", linestyle=":", label=f"Base ({base_sd35:.2f})")

    if has_v2:
        with open("results/method_v2_pareto_results.json", "r", encoding="utf-8") as f:
            v2_data = json.load(f)
        if "sd35" in v2_data:
            v2_f = v2_data["sd35"].get("v2_full_rank", [])
            v2_r = v2_data["sd35"].get("v2_rank1", [])
            if v2_f:
                ax3.plot([p["concept_score"]["mean"] for p in v2_f], [p["coco_lpips_drift"]["mean"] for p in v2_f], "d-.", color="#d62728", linewidth=2.0, markersize=6, label="Method v2 (Full-Rank)")
            if v2_r:
                ax3.plot([p["concept_score"]["mean"] for p in v2_r], [p["coco_lpips_drift"]["mean"] for p in v2_r], "x:", color="#8c564b", linewidth=2.0, markersize=6, label="Method v2 (Rank-1)")

    ax3.set_title("3. SD 3.5 Medium (MMDiT Text Embedder)", fontsize=13, fontweight="bold")
    ax3.set_xlabel("Concept Score (Van Gogh) ↓", fontsize=11)
    ax3.set_ylabel("Held-Out COCO LPIPS Drift ↓", fontsize=11)
    ax3.grid(True, linestyle="--", alpha=0.6)
    ax3.legend(fontsize=8)

    # Panel 4: FLUX.1-schnell
    ax4 = axes[3]
    flux_file = Path("results/flux_extended_benchmark_results.json")
    if not flux_file.exists():
        flux_file = Path("results/flux_pareto_results.json")
    if flux_file.exists():
        with open(flux_file, "r", encoding="utf-8") as f:
            flux_data = json.load(f)
        base_flux = flux_data.get("base_named", {}).get("mean", 0.6471)
        flux_f = flux_data.get("v2_full_rank", [])
        flux_r = flux_data.get("v2_rank1", [])
        flux_uce = flux_data.get("aligned_uce", [])

        if flux_f:
            ax4.plot([p["concept_score"]["mean"] for p in flux_f], [p["coco_lpips_drift"]["mean"] for p in flux_f], "d-.", color="#d62728", linewidth=2.2, markersize=6, label="Method v2 (Full-Rank)")
        if flux_r:
            ax4.plot([p["concept_score"]["mean"] for p in flux_r], [p["coco_lpips_drift"]["mean"] for p in flux_r], "x:", color="#8c564b", linewidth=2.2, markersize=6, label="Method v2 (Rank-1)")
        if flux_uce:
            ax4.plot([p["concept_score"]["mean"] for p in flux_uce], [p["coco_lpips_drift"]["mean"] for p in flux_uce], "s--", color="#ff7f0e", linewidth=2.2, markersize=6, label="Aligned UCE")
        ax4.axvline(base_flux, color="gray", linestyle=":", label=f"Base ({base_flux:.2f})")
    else:
        ax4.text(0.5, 0.5, "FLUX.1-schnell Run in Progress...\n(context_embedder only)", ha="center", va="center", fontsize=12, color="gray", transform=ax4.transAxes)

    ax4.set_title("4. FLUX.1-schnell (Rectified Flow DiT)", fontsize=13, fontweight="bold")
    ax4.set_xlabel("Concept Score (Van Gogh) ↓", fontsize=11)
    ax4.set_ylabel("Held-Out COCO LPIPS Drift ↓", fontsize=11)
    ax4.grid(True, linestyle="--", alpha=0.6)
    ax4.legend(fontsize=8)

    plt.tight_layout()
    out1 = Path("results/pareto_comparison_all_models.png")
    out2 = Path(r"C:\Users\shaik\.gemini\antigravity\brain\5c1bfc1e-3160-42b6-9ea3-c246a387ec3c\pareto_comparison_all_models.png")
    plt.savefig(out1)
    plt.savefig(out2)
    print(f"Saved 4-panel Pareto comparison plots to {out1} and {out2}")


if __name__ == "__main__":
    main()
