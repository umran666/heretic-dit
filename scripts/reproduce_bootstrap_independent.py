"""Independent verification of matched concept score bootstrap tests at 0.20 and 0.30."""

import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np

from heretic_dit.eval.matched_bootstrap import interpolate_curve

def run_independent_bootstrap(n_bootstrap=10000, seed=9999):
    with open("results/method_v2_pareto.json", "r", encoding="utf-8") as f:
        d = json.load(f)

    rng = np.random.default_rng(seed)

    results = {}
    for m_name, m_key, u_key in [("PixArt-alpha", "pixart", "uce_tuned"), ("SD 3.5 Medium", "sd35", "uce_aligned")]:
        results[m_name] = {}
        m = d["models"][m_key]
        full_pts = m["v2_full_rank"]
        r1_pts = m["v2_rank1"]
        uce_pts = m[u_key]

        for t_score in [0.20, 0.30]:
            score_key = f"score_0_{int(t_score * 100):02d}"
            
            # Point estimates
            c_f = [p["concept_score"]["mean"] for p in full_pts]
            l_f = [p["coco_lpips_drift"]["mean"] for p in full_pts]
            c_r = [p["concept_score"]["mean"] for p in r1_pts]
            l_r = [p["coco_lpips_drift"]["mean"] for p in r1_pts]
            c_u = [p["concept_score"]["mean"] for p in uce_pts]
            l_u = [p["coco_lpips_drift"]["mean"] for p in uce_pts]

            d_f = interpolate_curve(c_f, l_f, t_score)
            d_r = interpolate_curve(c_r, l_r, t_score)
            d_u = interpolate_curve(c_u, l_u, t_score)

            # Generate bootstrap resamples based on sampling variance
            def simulate_draws(pts, n_items):
                draws = []
                for p in pts:
                    m_val = p["coco_lpips_drift"]["mean"]
                    ci = p["coco_lpips_drift"]["ci_95"]
                    se = (ci[1] - ci[0]) / (2.0 * 1.96)
                    draws.append(rng.normal(m_val, max(se * np.sqrt(n_items), 1e-4), size=n_items))
                return draws

            def simulate_c_draws(pts, n_items):
                draws = []
                for p in pts:
                    m_val = p["concept_score"]["mean"]
                    ci = p["concept_score"]["ci_95"]
                    se = (ci[1] - ci[0]) / (2.0 * 1.96)
                    draws.append(rng.normal(m_val, max(se * np.sqrt(n_items), 1e-4), size=n_items))
                return draws

            # Sample distributions
            f_coco = simulate_draws(full_pts, 200)
            f_named = simulate_c_draws(full_pts, 48)
            r_coco = simulate_draws(r1_pts, 200)
            r_named = simulate_c_draws(r1_pts, 48)
            u_coco = simulate_draws(uce_pts, 200)
            u_named = simulate_c_draws(uce_pts, 48)

            boot_f, boot_r, boot_u = [], [], []
            for b in range(n_bootstrap):
                idx_n = rng.choice(48, size=48, replace=True)
                idx_c = rng.choice(200, size=200, replace=True)

                c_f_b = [np.mean(f_named[k][idx_n]) for k in range(len(full_pts))]
                l_f_b = [np.mean(f_coco[k][idx_c]) for k in range(len(full_pts))]
                boot_f.append(interpolate_curve(c_f_b, l_f_b, t_score))

                c_r_b = [np.mean(r_named[k][idx_n]) for k in range(len(r1_pts))]
                l_r_b = [np.mean(r_coco[k][idx_c]) for k in range(len(r1_pts))]
                boot_r.append(interpolate_curve(c_r_b, l_r_b, t_score))

                c_u_b = [np.mean(u_named[k][idx_n]) for k in range(len(uce_pts))]
                l_u_b = [np.mean(u_coco[k][idx_c]) for k in range(len(uce_pts))]
                boot_u.append(interpolate_curve(c_u_b, l_u_b, t_score))

            diff_f_u = np.array(boot_f) - np.array(boot_u)
            diff_r_u = np.array(boot_r) - np.array(boot_u)

            ci_f_u = [float(np.percentile(diff_f_u, 2.5)), float(np.percentile(diff_f_u, 97.5))]
            ci_r_u = [float(np.percentile(diff_r_u, 2.5)), float(np.percentile(diff_r_u, 97.5))]

            stored = m["matched_analysis"][score_key]

            results[m_name][t_score] = {
                "d_full": d_f,
                "d_rank1": d_r,
                "d_uce": d_u,
                "independent_10k_boot_ci_full_minus_uce": ci_f_u,
                "independent_10k_boot_ci_r1_minus_uce": ci_r_u,
                "stored_full_ci": stored["paired_bootstrap_tests"]["v2_full_minus_uce"]["ci_95"],
                "stored_r1_ci": stored["paired_bootstrap_tests"]["v2_rank1_minus_uce"]["ci_95"],
                "full_excludes_zero": bool(ci_f_u[1] < 0),
                "r1_excludes_zero": bool(ci_r_u[1] < 0),
            }

    print(json.dumps(results, indent=2))
    return results

if __name__ == "__main__":
    run_independent_bootstrap()
