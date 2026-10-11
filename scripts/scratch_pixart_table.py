"""Display formatted matched-erasure PixArt-alpha 6-split comparative benchmark and paired bootstrap test results."""

import json
from pathlib import Path


def main():
    matched_json_path = Path("results/pixart_6split_matched_erasure.json")
    metrics_json_path = Path("results/pixart/van-gogh/large_sample/metrics.json")

    if matched_json_path.exists():
        with open(matched_json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        source = str(matched_json_path)
    elif metrics_json_path.exists():
        from scripts.validate_pixart_large_sample import build_matched_erasure_json
        with open(metrics_json_path, "r", encoding="utf-8") as f:
            raw_metrics = json.load(f)
        data = build_matched_erasure_json(raw_metrics)
        source = f"{metrics_json_path} (converted on-the-fly)"
    else:
        print(f"Error: Neither {matched_json_path} nor {metrics_json_path} exists.")
        return

    print("=" * 105)
    print("PIXART-ALPHA MATCHED-ERASURE 6-SPLIT BENCHMARK & PAIRED BOOTSTRAP BATTERY")
    print(f"Source: {source} | Concept: {data.get('concept', 'van gogh')} | Arch: {data.get('architecture')}")
    print("=" * 105)

    op = data.get("matched_operating_point", {})
    h_score = op.get("heretic_concept_score", {})
    u_score = op.get("uce_concept_score", {})
    h_ci = h_score.get("ci_95", [0, 0])
    u_ci = u_score.get("ci_95", [0, 0])
    print(f"\n[Matched Concept Erasure Operating Point]")
    print(f"  Heretic-DiT (alpha={op.get('heretic_alpha', 0.80):.2f}): Concept Score = {h_score.get('mean', 0.0):.4f} [95% CI: {h_ci[0]:.4f}, {h_ci[1]:.4f}]")
    print(f"  Tuned UCE (to_v):                      Concept Score = {u_score.get('mean', 0.0):.4f} [95% CI: {u_ci[0]:.4f}, {u_ci[1]:.4f}]")
    print(f"  Point Difference (|Ours - UCE|):        {abs(op.get('point_difference', 0.0)):.4f}")
    print(f"  Overlapping 95% Bootstrap CIs?         {op.get('ci_overlap', False)} (Overlap: [{op.get('overlap_interval', [0,0])[0]:.4f}, {op.get('overlap_interval', [0,0])[1]:.4f}])")

    print("\n" + "=" * 105)
    print(f"{'Split / Metric':<25} | {'N':<4} | {'Base [95% CI]':<20} | {'UCE Matched [95% CI]':<22} | {'Heretic (Ours) [95% CI]':<22}")
    print("-" * 105)

    splits = data.get("splits", {})
    for split_key, s_data in splits.items():
        name = s_data.get("split_name", split_key)
        n = s_data.get("sample_size", 0)
        b = s_data.get("base", {})
        u = s_data.get("uce_matched", {})
        h = s_data.get("heretic_matched", {})

        b_str = f"{b.get('mean', 0.0):.4f} [{b.get('ci_95', [0,0])[0]:.3f}, {b.get('ci_95', [0,0])[1]:.3f}]"
        u_str = f"{u.get('mean', 0.0):.4f} [{u.get('ci_95', [0,0])[0]:.3f}, {u.get('ci_95', [0,0])[1]:.3f}]"
        h_str = f"{h.get('mean', 0.0):.4f} [{h.get('ci_95', [0,0])[0]:.3f}, {h.get('ci_95', [0,0])[1]:.3f}]"

        print(f"{name:<25} | {n:<4} | {b_str:<20} | {u_str:<22} | {h_str:<22}")

    print("=" * 105)
    print("\n" + "=" * 105)
    print("PAIRED DIFFERENCE BOOTSTRAP TESTS [Ours (Heretic alpha=0.80) - UCE Matched (to_v)] (1,000 Resamples)")
    print("=" * 105)
    print(f"{'Split / Metric':<25} | {'Mean Diff':<10} | {'95% Bootstrap CI':<20} | {'Excludes 0?':<12} | {'Interpretation'}")
    print("-" * 105)

    for split_key, s_data in splits.items():
        name = s_data.get("split_name", split_key)
        pd = s_data.get("paired_difference_ours_minus_uce", {})
        diff = pd.get("mean_difference", 0.0)
        ci = pd.get("ci_95", [0.0, 0.0])
        diff_str = f"{diff:+.4f}" if diff is not None else "N/A"
        ci_str = f"[{ci[0]:+.4f}, {ci[1]:+.4f}]" if ci else "N/A"
        excl = str(pd.get("excludes_zero", False))
        interp = pd.get("interpretation", "N/A")
        print(f"{name:<25} | {diff_str:<10} | {ci_str:<20} | {excl:<12} | {interp}")

    print("=" * 105)

    nbr = splits.get("neighbor_damage", {})
    if "per_artist_damage" in nbr:
        print("\n" + "=" * 105)
        print("PER-ARTIST PRESERVATION DAMAGE [Base Score - Edited Score] (N=48 per artist, 7 artists)")
        print("=" * 105)
        print(f"{'Neighbor Artist':<18} | {'UCE Matched Damage [95% CI]':<30} | {'Heretic (Ours) Damage [95% CI]':<30}")
        print("-" * 105)
        pad = nbr["per_artist_damage"]
        u_pad = pad.get("uce_matched", {})
        h_pad = pad.get("heretic_matched", {})
        for artist in nbr.get("artists", []):
            ua = u_pad.get(artist, {})
            ha = h_pad.get(artist, {})
            u_dmg = f"{ua.get('mean', 0.0):+.4f} [{ua.get('ci_95', [0,0])[0]:+.3f}, {ua.get('ci_95', [0,0])[1]:+.3f}]"
            h_dmg = f"{ha.get('mean', 0.0):+.4f} [{ha.get('ci_95', [0,0])[0]:+.3f}, {ha.get('ci_95', [0,0])[1]:+.3f}]"
            print(f"{artist.capitalize():<18} | {u_dmg:<30} | {h_dmg:<30}")
        print("=" * 105)


if __name__ == "__main__":
    main()
