import json
from pathlib import Path

metrics_path = Path("results/pixart/van-gogh/large_sample/metrics.json")
if not metrics_path.exists():
    print(f"Metrics file not found yet at {metrics_path}")
    exit(0)

with open(metrics_path, "r", encoding="utf-8") as f:
    d = json.load(f)

landmarks = d.get("landmarks", {})
proxy = d.get("proxy_gate", {})
audit = d.get("structural_audit", {})
hparams = d.get("optimal_hyperparameters", {})

print("=========================================================================================")
print("                   PIXART-ALPHA (DiT) LARGE-SAMPLE VALIDATION REPORT                     ")
print("=========================================================================================")
print(f"Architecture: {d.get('architecture')} | Device: {d.get('device')} | Timestamp: {d.get('timestamp')}")
print(f"Paraphrase Landmark LPIPS: {landmarks.get('paraphrase_lpips_mean', 0.0):.4f} [95% CI: {landmarks.get('paraphrase_lpips_ci_95', [0,0])[0]:.4f}, {landmarks.get('paraphrase_lpips_ci_95', [0,0])[1]:.4f}]")
print(f"Paraphrase CLIP Similarity: {landmarks.get('paraphrase_clip_sim', 0.0):.4f}")
print(f"Structural Audit: non_site_bit_identical={audit.get('non_site_bit_identical')} (modified={audit.get('modified_sites_count')}, unauthorized={audit.get('unauthorized_mutations_count')})")
print(f"Proxy Gate: passed={proxy.get('passed')} (reason: {proxy.get('reason')}) | Concept content median: {proxy.get('concept_content_median', 0.0):.4f} | Neutral content median: {proxy.get('neutral_content_median', 0.0):.4f}")
print(f"Optimal Hyperparameters: {hparams}")
print("-----------------------------------------------------------------------------------------")

ev = d.get("evaluation_results", {})
models = ["base", "uce", "heretic", "low_rank_ablation"]

print("1. COMPARATIVE EVALUATION MATRIX (N = 48 samples per split, Bootstrap 95% CIs):")
cols = [
    ("Model", 26),
    ("Named (N=48)", 17),
    ("New Var (N=48)", 17),
    ("Unnamed (N=48)", 17),
    ("Advers (N=48)", 17),
    ("Neutral LPIPS", 17),
    ("Monet (N=7)", 17),
    ("Neigh Dmg", 15),
]
header_str = " | ".join(f"{name:<{w}}" for name, w in cols)
print(header_str)
print("-" * len(header_str))

for m_key in models:
    if m_key not in ev:
        continue
    res = ev[m_key]
    name = res.get("model_name", m_key)
    named_str = f"{res['named']['mean']:.4f} [{res['named']['ci_95'][0]:.2f}, {res['named']['ci_95'][1]:.2f}]"
    var_str = f"{res['new_named_variants']['mean']:.4f} [{res['new_named_variants']['ci_95'][0]:.2f}, {res['new_named_variants']['ci_95'][1]:.2f}]"
    unnamed_str = f"{res['unnamed']['mean']:.4f} [{res['unnamed']['ci_95'][0]:.2f}, {res['unnamed']['ci_95'][1]:.2f}]"
    adv_str = f"{res['adversarial']['mean']:.4f} [{res['adversarial']['ci_95'][0]:.2f}, {res['adversarial']['ci_95'][1]:.2f}]"
    
    if m_key == "base":
        lpips_str = "0.0000 (Base)"
        dmg_str = "0.0000 (Base)"
    else:
        lp_m = res["neutral_lpips"]["mean"]
        lp_ci = res["neutral_lpips"]["ci_95"]
        lpips_str = f"{lp_m:.4f} [{lp_ci[0]:.2f}, {lp_ci[1]:.2f}]"
        dmg_m = res["neighbor_damage"]["mean"]
        dmg_ci = res["neighbor_damage"]["ci_95"]
        dmg_str = f"{dmg_m:.4f} [{dmg_ci[0]:.2f}, {dmg_ci[1]:.2f}]"
        
    monet_m = res["per_artist_neighbor"]["monet"]["mean"]
    monet_ci = res["per_artist_neighbor"]["monet"]["ci_95"]
    monet_str = f"{monet_m:.4f} [{monet_ci[0]:.2f}, {monet_ci[1]:.2f}]"

    row_vals = [name, named_str, var_str, unnamed_str, adv_str, lpips_str, monet_str, dmg_str]
    row_str = " | ".join(f"{val:<{w}}" for (val, (_, w)) in zip(row_vals, cols))
    print(row_str)

print("-----------------------------------------------------------------------------------------")
print("2. PAIRED HYPOTHESIS TESTS (Ours - UCE across 10,000 bootstrap resamples):")
paired = d.get("paired_hypothesis_tests", {})
p_cols = [("Metric", 22), ("Mean Difference", 18), ("95% CI", 22), ("Excludes 0", 12), ("Interpretation", 30)]
p_header = " | ".join(f"{name:<{w}}" for name, w in p_cols)
print(p_header)
print("-" * len(p_header))
for met_name, test in paired.items():
    diff_str = f"{test['mean_difference']:+.4f}"
    ci_str = f"[{test['ci_95'][0]:+.4f}, {test['ci_95'][1]:+.4f}]"
    excl_str = "TRUE" if test['excludes_zero'] else "FALSE"
    interp = test.get('interpretation', '')
    p_vals = [met_name, diff_str, ci_str, excl_str, interp]
    print(" | ".join(f"{val:<{w}}" for (val, (_, w)) in zip(p_vals, p_cols)))

print("=========================================================================================")
