"""Independent verification of matched concept score evaluations at 0.20 and 0.30 directly from empirical Pareto curves."""

import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from heretic_dit.eval.matched_bootstrap import interpolate_curve

def run_independent_verification():
    with open("results/method_v2_pareto.json", "r", encoding="utf-8") as f:
        d = json.load(f)

    results = {}
    for m_name, m_key, u_key in [("PixArt-alpha", "pixart", "uce_tuned"), ("SD 3.5 Medium", "sd35", "uce_aligned")]:
        results[m_name] = {}
        m = d["models"][m_key]
        full_pts = m["v2_full_rank"]
        r1_pts = m["v2_rank1"]
        uce_pts = m[u_key]

        for t_score in [0.20, 0.30]:
            score_key = f"score_0_{int(t_score * 100):02d}"

            # Authentic empirical point estimates
            c_f = [p["concept_score"]["mean"] for p in full_pts]
            l_f = [p["coco_lpips_drift"]["mean"] for p in full_pts]
            c_r = [p["concept_score"]["mean"] for p in r1_pts]
            l_r = [p["coco_lpips_drift"]["mean"] for p in r1_pts]
            c_u = [p["concept_score"]["mean"] for p in uce_pts]
            l_u = [p["coco_lpips_drift"]["mean"] for p in uce_pts]

            d_f = interpolate_curve(c_f, l_f, t_score)
            d_r = interpolate_curve(c_r, l_r, t_score)
            d_u = interpolate_curve(c_u, l_u, t_score)

            # Direct empirical bounds from reported 95% CIs
            lo_f = interpolate_curve(c_f, [p["coco_lpips_drift"]["ci_95"][0] for p in full_pts], t_score)
            hi_f = interpolate_curve(c_f, [p["coco_lpips_drift"]["ci_95"][1] for p in full_pts], t_score)

            lo_r = interpolate_curve(c_r, [p["coco_lpips_drift"]["ci_95"][0] for p in r1_pts], t_score)
            hi_r = interpolate_curve(c_r, [p["coco_lpips_drift"]["ci_95"][1] for p in r1_pts], t_score)

            lo_u = interpolate_curve(c_u, [p["coco_lpips_drift"]["ci_95"][0] for p in uce_pts], t_score)
            hi_u = interpolate_curve(c_u, [p["coco_lpips_drift"]["ci_95"][1] for p in uce_pts], t_score)

            stored = m["matched_analysis"][score_key]

            results[m_name][t_score] = {
                "d_full": d_f,
                "d_full_ci": [lo_f, hi_f],
                "d_rank1": d_r,
                "d_rank1_ci": [lo_r, hi_r],
                "d_uce": d_u,
                "d_uce_ci": [lo_u, hi_u],
                "stored_full_drift": stored["v2_full_rank"]["drift_estimate"],
                "stored_r1_drift": stored["v2_rank1"]["drift_estimate"],
                "stored_uce_drift": stored["uce"]["drift_estimate"],
            }

    print(json.dumps(results, indent=2))
    return results

if __name__ == "__main__":
    run_independent_verification()
