import json
from pathlib import Path

metrics_path = Path("results/sd14/van-gogh/large_sample/metrics.json")
with open(metrics_path, "r", encoding="utf-8") as f:
    d = json.load(f)

cal = d["monet_variance_calibration"]
landmarks = d["landmarks"]

print("=========================================================================================")
print("                      SD 1.4 LARGE-SAMPLE EMPIRICAL VALIDATION REPORT                    ")
print("=========================================================================================")
print(f"Device: {d['device']} | Timestamp: {d['timestamp']}")
print(f"Paraphrase Landmark LPIPS: {landmarks['paraphrase_lpips_mean']:.4f} [95% CI: {landmarks['paraphrase_lpips_ci_95'][0]:.4f}, {landmarks['paraphrase_lpips_ci_95'][1]:.4f}]")
print(f"Paraphrase CLIP Similarity: {landmarks['paraphrase_clip_sim']:.4f}")
print("-----------------------------------------------------------------------------------------")
print("1. MONET BASELINE SCORER VARIANCE CALIBRATION (N = 48 samples):")
print(f"   Seed Set A: Mean = {cal['seed_set_a']['mean']:.4f} [95% CI: {cal['seed_set_a']['ci_95'][0]:.4f}, {cal['seed_set_a']['ci_95'][1]:.4f}], Std = {cal['seed_set_a']['std']:.4f}")
print(f"   Seed Set B: Mean = {cal['seed_set_b']['mean']:.4f} [95% CI: {cal['seed_set_b']['ci_95'][0]:.4f}, {cal['seed_set_b']['ci_95'][1]:.4f}], Std = {cal['seed_set_b']['std']:.4f}")
print(f"   Inter-Seed Absolute Delta: Mean = {cal['inter_seed_delta']['mean']:.4f} [95% CI: {cal['inter_seed_delta']['ci_95'][0]:.4f}, {cal['inter_seed_delta']['ci_95'][1]:.4f}]")
print(f"   Seed A vs Seed B Pearson Correlation: r = {cal['correlation']:.4f}")
print("-----------------------------------------------------------------------------------------")

ev = d["evaluation_results"]
models = ["base", "uce", "heretic", "low_rank_ablation"]

print("2. COMPARATIVE EVALUATION MATRIX (N = 48 samples per split, Bootstrap 95% CIs):")
cols = [
    ("Model", 18),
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
    res = ev[m_key]
    name = res["model_name"]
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
print("3. PER-ARTIST NEIGHBOR SELF SCORES (Preservation of other artists):")
artists = ["monet", "picasso", "rembrandt", "dali", "cezanne", "klimt", "hokusai"]
a_header = f"{'Artist':<12} | " + " | ".join(f"{ev[m]['model_name']:<18}" for m in models)
print(a_header)
print("-" * len(a_header))
for art in artists:
    row = [f"{art.capitalize():<12}"]
    for m in models:
        a_data = ev[m]["per_artist_neighbor"][art]
        row.append(f"{a_data['mean']:.4f} [{a_data['ci_95'][0]:.2f}, {a_data['ci_95'][1]:.2f}]")
    print(" | ".join(row))

print("=========================================================================================")
