import json

with open("results/method_v2_pareto.json", "r", encoding="utf-8") as f:
    d = json.load(f)

s35 = d["models"]["sd35"]

print("=== SD 3.5 UCE ALIGNED ===")
for p in s35["uce_aligned"]:
    print(f"  val={p.get('strength_val')}: concept={p['concept_score']['mean']:.4f} {p['concept_score']['ci_95']}, coco={p['coco_lpips_drift']['mean']:.4f} {p['coco_lpips_drift']['ci_95']}")

print("\n=== SD 3.5 METHOD V2 FULL-RANK ===")
for p in s35["v2_full_rank"]:
    print(f"  gamma={p.get('strength_val')}: concept={p['concept_score']['mean']:.4f} {p['concept_score']['ci_95']}, coco={p['coco_lpips_drift']['mean']:.4f} {p['coco_lpips_drift']['ci_95']}")

print("\n=== SD 3.5 METHOD V2 RANK-1 ===")
for p in s35["v2_rank1"]:
    print(f"  gamma={p.get('strength_val')}: concept={p['concept_score']['mean']:.4f} {p['concept_score']['ci_95']}, coco={p['coco_lpips_drift']['mean']:.4f} {p['coco_lpips_drift']['ci_95']}")
