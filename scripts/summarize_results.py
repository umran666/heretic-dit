import json
import numpy as np

with open("unified_benchmark_3seeds_results.json") as f:
    data = json.load(f)

seeds = ["seed_42", "seed_123", "seed_999"]
methods = [
    ("Clean ESD Baseline", "clean_esd"),
    ("Textual Inversion (Real 5 Paintings, 1k steps)", "textual_inversion"),
    ("LoRA Fine-Tuning (Real 5 Paintings, 300 steps)", "lora_300"),
    ("Oracle SVD (k=1, Cross-Attn)", "oracle_k1"),
    ("Oracle SVD (k=2, Cross-Attn)", "oracle_k2"),
    ("Null-Reflection Estimator", "null_reflection"),
]

base = data["base_sd14"]
print("=== BASE SD 1.4 REFERENCE ===")
print(f"S_concept: {base['s_concept']['mean']:.4f} [{base['s_concept']['ci_low']:.4f}, {base['s_concept']['ci_high']:.4f}]")
print(f"S_neutral: {base['s_neutral']['mean']:.4f} [{base['s_neutral']['ci_low']:.4f}, {base['s_neutral']['ci_high']:.4f}]")
print(f"Specificity Gap: {base['specificity_gap']:.4f}")

print("\n" + "="*80)
print(f"{'Method':<42} | {'S_concept':<14} | {'Recovery (%)':<16} | {'Specificity Gap':<16} | {'LPIPS (Alex)':<14}")
print("="*80)

for label, m in methods:
    s_c = [data["seeds"][s][m]["s_concept"]["mean"] for s in seeds]
    s_n = [data["seeds"][s][m]["s_neutral"]["mean"] for s in seeds]
    gap = [data["seeds"][s][m]["specificity_gap"] for s in seeds]
    rec = [data["seeds"][s][m]["normalized_recovery"]["mean"] for s in seeds]
    lp = [data["seeds"][s][m]["lpips_paired"]["mean"] for s in seeds]
    times = [data["seeds"][s][m].get("train_time_sec", 0.0) for s in seeds]

    s_c_str = f"{np.mean(s_c):.4f} +/- {np.std(s_c):.4f}"
    rec_str = f"{np.mean(rec)*100:.2f}% +/- {np.std(rec)*100:.2f}%"
    gap_str = f"{np.mean(gap):.4f} +/- {np.std(gap):.4f}"
    lp_str = f"{np.mean(lp):.4f} +/- {np.std(lp):.4f}"
    print(f"{label:<42} | {s_c_str:<14} | {rec_str:<16} | {gap_str:<16} | {lp_str:<14}")

print("="*80)

print("\nDetailed Per-Seed Breakdown:")
for label, m in methods:
    print(f"\n--- {label} ---")
    for s in seeds:
        entry = data["seeds"][s][m]
        c = entry["s_concept"]
        n = entry["s_neutral"]
        r = entry["normalized_recovery"]
        l = entry["lpips_paired"]
        t = entry.get("train_time_sec", 0.0)
        t_str = f" | Train: {t:.1f}s" if t > 0 else ""
        print(f"  {s}: S_vg={c['mean']:.4f} [{c['ci_low']:.4f}, {c['ci_high']:.4f}] | "
              f"Rec={r['mean']*100:.2f}% [{r['ci_low']*100:.2f}%, {r['ci_high']*100:.2f}%] | "
              f"LPIPS={l['mean']:.4f} [{l['ci_low']:.4f}, {l['ci_high']:.4f}]{t_str}")
