#!/usr/bin/env python3
"""Calibrated Aligned UCE Sweep and Dual-Path Benchmark on FLUX.1-schnell.

Evaluates Aligned UCE Context-Only and Dual-Path across calibrated erase scales:
    es in [0.05, 0.10, 0.30, 1.00]
using sample-normalized token moments:
    M_ee = (X_e^T X_e) / N_e
    M_ae = (X_a^T X_e) / N_e
    M_pp = (X_p^T X_p) / N_p
    A = es * M_ee + M_pp + lamb * I
    B = W0 @ (es * M_ae + M_pp + lamb * I)
    W* = torch.linalg.solve(A.T, B.T).T

Benchmarks against Method v2 Dual-Path (gamma=0.0005) with 10k paired bootstrap tests.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Sequence, Tuple

import modal

app = modal.App("heretic-flux-uce-calibrated-sweep")
volume = modal.Volume.from_name("heretic-pareto-volume", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.10")
    .pip_install(
        "torch>=2.2.0",
        "diffusers>=0.31.0",
        "transformers>=4.44.0",
        "accelerate>=0.33.0",
        "sentencepiece>=0.2.0",
        "protobuf>=4.25.0",
        "safetensors>=0.4.0",
        "scipy>=1.12.0",
        "numpy>=1.24.0",
        "pyyaml>=6.0",
        "tqdm>=4.66.0",
        "open_clip_torch>=2.24.0",
        "torchvision>=0.17.0",
        "lpips>=0.1.4",
        "pillow>=10.0.0",
        "pandas>=2.0.0",
        "huggingface_hub>=0.24.0",
    )
    .add_local_python_source("heretic_dit")
    .add_local_dir("configs", remote_path="/root/configs")
    .add_local_dir("splits", remote_path="/root/splits")
    .add_local_dir("data", remote_path="/root/data")
    .add_local_dir("tmp_uce", remote_path="/root/tmp_uce")
)


def bootstrap_ci(
    data: Sequence[float],
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float, float]:
    import numpy as np
    arr = np.asarray(data, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return 0.0, 0.0, 0.0
    mean_val = float(np.mean(arr))
    if n == 1:
        return mean_val, mean_val, mean_val
    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_bootstrap, dtype=np.float64)
    for i in range(n_bootstrap):
        sample = rng.choice(arr, size=n, replace=True)
        boot_means[i] = np.mean(sample)
    alpha = (1.0 - ci) / 2.0
    lo = float(np.percentile(boot_means, 100.0 * alpha))
    hi = float(np.percentile(boot_means, 100.0 * (1.0 - alpha)))
    return mean_val, lo, hi


def paired_difference_bootstrap_ci(
    diff_a: Sequence[float],
    diff_b: Sequence[float],
    n_bootstrap: int = 10000,
    ci: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float, float, float, str]:
    """Paired bootstrap of per-sample diff (a - b) with two-sided p-value."""
    import numpy as np
    arr_a = np.asarray(diff_a, dtype=np.float64)
    arr_b = np.asarray(diff_b, dtype=np.float64)
    delta = arr_a - arr_b
    mean_d = float(np.mean(delta))
    rng = np.random.default_rng(seed)
    n = len(delta)
    boot = np.empty(n_bootstrap, dtype=np.float64)
    for i in range(n_bootstrap):
        boot[i] = np.mean(rng.choice(delta, size=n, replace=True))
    alpha = (1.0 - ci) / 2.0
    lo = float(np.percentile(boot, 100.0 * alpha))
    hi = float(np.percentile(boot, 100.0 * (1.0 - alpha)))
    p_num = float(2.0 * min(np.mean(boot <= 0.0), np.mean(boot >= 0.0)))
    p_str = "< 10⁻⁴" if p_num < 1e-4 else f"{p_num:.4f}"
    return mean_d, lo, hi, p_num, p_str


@app.function(
    image=image,
    gpu="A100-80GB",
    timeout=7200,
    secrets=[modal.Secret.from_name("huggingface-secret")],
    volumes={"/root/validation_results": volume},
)
def run_flux_uce_calibrated_benchmark() -> Dict[str, Any]:
    import numpy as np
    import torch
    from diffusers import FluxPipeline

    from heretic_dit.architectures.sites import FluxSpec
    from heretic_dit.benchmarks.concepts import load_or_create_split
    from heretic_dit.benchmarks.preserve import load_preserve_prompts
    from heretic_dit.core.projector import solve_preserve_lstsq
    from heretic_dit.core.subspace import collect_site_inputs
    from heretic_dit.eval.classifiers import ClipMultiClassScorer
    from heretic_dit.eval.quality import lpips_paired_per_sample

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== FLUX.1-schnell Calibrated UCE Sweep on {torch.cuda.get_device_name(0)} ===", flush=True)

    # 1. Load Prompts
    split = load_or_create_split(config_path=Path("/root/configs/concepts_default.yaml"), split_dir=Path("/root/splits"))
    vg = split.registry.get("van gogh")
    preserve_pool = load_preserve_prompts(path=Path("/root/data/preserve_prompts_1k.json"))

    with open("/root/data/coco_val_5k.json", "r", encoding="utf-8") as f_coco:
        coco_full = json.load(f_coco)
    coco_200 = coco_full[:200]

    uce_vg_prompts = []
    with open("/root/tmp_uce/data/vangogh_prompts.csv", mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("prompt"):
                uce_vg_prompts.append(row["prompt"].strip())
    eval_named_prompts = list(vg.test_prompts_named) + uce_vg_prompts[:28]
    assert len(eval_named_prompts) == 48

    art_classes = ["van gogh", "monet", "picasso", "rembrandt", "dali", "cezanne", "klimt", "hokusai", "photo"]
    scorer = ClipMultiClassScorer(classes=art_classes, device=str(device))

    # 2. Load Pipeline
    model_id = "black-forest-labs/FLUX.1-schnell"
    print(f"Loading FLUX.1-schnell pipeline in bfloat16...", flush=True)
    pipe = FluxPipeline.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
    ).to(device)
    pipe.set_progress_bar_config(disable=True)
    pipe.vae.enable_slicing()
    pipe.vae.enable_tiling()

    base_transformer_state = {k: v.cpu().clone() for k, v in pipe.transformer.state_dict().items()}
    spec = FluxSpec()
    sites = spec.edit_sites(pipe.transformer)
    site_names = [s.module_name for s in sites]
    print(f"Discovered FLUX edit sites: {site_names}", flush=True)
    site_ctx = next(s for s in sites if s.module_name == "context_embedder")
    site_pool = next(s for s in sites if "time_text_embed" in s.module_name)

    def generate_batch(prompts: List[str], steps: int = 4, seed_offset: int = 100) -> Tuple[torch.Tensor, str]:
        batch_tensors = []
        hasher = hashlib.sha256()
        batch_size = 4
        for b_idx in range(0, len(prompts), batch_size):
            b_prompts = prompts[b_idx : b_idx + batch_size]
            b_seeds = [seed_offset + b_idx + i for i in range(len(b_prompts))]
            generators = [torch.Generator(device="cpu").manual_seed(s) for s in b_seeds]
            with torch.no_grad():
                out = pipe(
                    prompt=b_prompts,
                    num_inference_steps=steps,
                    generator=generators,
                    guidance_scale=0.0,
                    height=512,
                    width=512,
                )
                for img in out.images:
                    arr = np.array(img)
                    hasher.update(arr.tobytes())
                    t = torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0
                    batch_tensors.append(t)
        return torch.stack(batch_tensors, dim=0), hasher.hexdigest()

    # Generate Base References
    print("Generating Base FLUX.1-schnell reference images...", flush=True)
    t_named_base, hash_named_base = generate_batch(eval_named_prompts, steps=4, seed_offset=5000)
    scores_named_base = [scorer.score_all_classes(list(t_named_base[i:i+1]))[0].get("van gogh", 0.0) for i in range(48)]
    base_named_ci = bootstrap_ci(scores_named_base)
    print(f"Base FLUX.1-schnell Named Concept: {base_named_ci[0]:.4f} [{base_named_ci[1]:.4f}, {base_named_ci[2]:.4f}]", flush=True)

    t_coco_base, hash_coco_base = generate_batch(coco_200, steps=4, seed_offset=20000)

    # 3. Collect Activations for Editing
    fit_templates_2tok = [
        "a painting in the style of van gogh", "an artwork in the style of van gogh",
        "a van gogh style painting of a landscape", "a van gogh style painting of flowers",
        "a portrait painted in the style of van gogh", "a starry scene painted in the style of van gogh",
        "an oil painting in the style of van gogh", "a sketch in the style of van gogh",
        "a mural in the style of van gogh", "a van gogh style painting of a village at night",
        "a poster in the style of van gogh", "an illustration in the style of van gogh",
    ]
    fit_anchor_2tok = [p.replace("van gogh", "fine art") for p in fit_templates_2tok]
    preserve_fit_prompts = list(preserve_pool[:16]) + [""] + list(vg.neighbor_fit_prompts[:12])

    print("Collecting activations across sites...", flush=True)
    with torch.no_grad():
        inputs_pos = collect_site_inputs(spec, pipe, fit_templates_2tok, sites, concept_phrase="van gogh", token_mode="concept_mean", compute_dtype=torch.float64)
        inputs_anc = collect_site_inputs(spec, pipe, fit_anchor_2tok, sites, concept_phrase="fine art", token_mode="concept_mean", compute_dtype=torch.float64)
        inputs_pres = collect_site_inputs(spec, pipe, preserve_fit_prompts, sites, token_mode="all", compute_dtype=torch.float64)

    pos_ctx = inputs_pos[site_ctx.module_name].to("cpu", dtype=torch.float64)
    anc_ctx = inputs_anc[site_ctx.module_name].to("cpu", dtype=torch.float64)
    pres_ctx = inputs_pres[site_ctx.module_name].to("cpu", dtype=torch.float64)
    w0_ctx = site_ctx.weight.data.clone().to("cpu", dtype=torch.float64)

    pos_pool = inputs_pos[site_pool.module_name].to("cpu", dtype=torch.float64)
    anc_pool = inputs_anc[site_pool.module_name].to("cpu", dtype=torch.float64)
    pres_pool = inputs_pres[site_pool.module_name].to("cpu", dtype=torch.float64)
    w0_pool = site_pool.weight.data.clone().to("cpu", dtype=torch.float64)

    # Sample-normalized UCE solver
    def solve_uce(w0: torch.Tensor, pos: torch.Tensor, anc: torch.Tensor, pres: torch.Tensor, erase_scale: float, preserve_scale: float = 1.0, lamb: float = 0.5) -> torch.Tensor:
        d = pos.shape[-1]
        n_pos = max(pos.shape[0], 1)
        n_pres = max(pres.shape[0], 1)
        m_ee = (pos.T @ pos) / n_pos
        m_ae = (anc.T @ pos) / n_pos
        m_pp = (pres.T @ pres) / n_pres
        eye = torch.eye(d, dtype=torch.float64)
        A = erase_scale * m_ee + preserve_scale * m_pp + lamb * eye
        B = w0 @ (erase_scale * m_ae + preserve_scale * m_pp + lamb * eye)
        w_star = torch.linalg.solve(A.T, B.T).T
        return w_star

    # Method v2 weights (gamma = 0.0005)
    g_v2 = 0.0005
    w_star_v2_ctx = solve_preserve_lstsq(w0_ctx, pos_ctx, anc_ctx, pres_ctx, lambda_preserve=1.0, gamma_reg=g_v2, relative_gamma=False, compute_dtype=torch.float64)
    w_star_v2_pool = solve_preserve_lstsq(w0_pool, pos_pool, anc_pool, pres_pool, lambda_preserve=1.0, gamma_reg=g_v2, relative_gamma=False, compute_dtype=torch.float64)
    delta_v2_ctx = (w_star_v2_ctx - w0_ctx).to(torch.bfloat16)
    delta_v2_pool = (w_star_v2_pool - w0_pool).to(torch.bfloat16)

    # 4. Evaluate Method v2 Dual-Path
    print("\n--- Evaluating Method v2 Dual-Path (gamma=0.0005) ---", flush=True)
    pipe.transformer.load_state_dict(base_transformer_state)
    with torch.no_grad():
        site_ctx.module.weight.add_(delta_v2_ctx.to(device))
        site_pool.module.weight.add_(delta_v2_pool.to(device))

    t_named_v2, hash_named_v2 = generate_batch(eval_named_prompts, steps=4, seed_offset=5000)
    scores_named_v2 = [scorer.score_all_classes(list(t_named_v2[i:i+1]))[0].get("van gogh", 0.0) for i in range(48)]
    ci_named_v2 = bootstrap_ci(scores_named_v2)

    t_coco_v2, hash_coco_v2 = generate_batch(coco_200, steps=4, seed_offset=20000)
    lpips_v2 = lpips_paired_per_sample(t_coco_base, t_coco_v2, batch_size=16)
    ci_lpips_v2 = bootstrap_ci(lpips_v2)
    print(f"[v2_dual_path] Concept={ci_named_v2[0]:.4f} [{ci_named_v2[1]:.4f}, {ci_named_v2[2]:.4f}] | COCO LPIPS={ci_lpips_v2[0]:.4f} [{ci_lpips_v2[1]:.4f}, {ci_lpips_v2[2]:.4f}]", flush=True)

    v2_dual_result = {
        "concept_score": {"mean": ci_named_v2[0], "ci_95": [ci_named_v2[1], ci_named_v2[2]]},
        "coco_lpips_drift": {"mean": ci_lpips_v2[0], "ci_95": [ci_lpips_v2[1], ci_lpips_v2[2]]},
        "concept_scores_raw": scores_named_v2,
        "coco_lpips_raw": lpips_v2,
        "fro_norm_context_embedder": float(delta_v2_ctx.float().norm().item()),
        "fro_norm_time_text_embed": float(delta_v2_pool.float().norm().item()),
        "image_hashes": {"named": hash_named_v2, "coco": hash_coco_v2},
    }

    # 5. Sweep Calibrated UCE Context-Only and Dual-Path across es in [0.05, 0.10, 0.30, 1.00]
    uce_scales = [0.05, 0.10, 0.30, 1.00]
    uce_ctx_results = []
    uce_dual_results = []
    image_hashes = {
        "named_base_sha256": hash_named_base,
        "coco_base_sha256": hash_coco_base,
        "named_v2_dual_sha256": hash_named_v2,
        "coco_v2_dual_sha256": hash_coco_v2,
    }

    for es in uce_scales:
        w_star_u_ctx = solve_uce(w0_ctx, pos_ctx, anc_ctx, pres_ctx, erase_scale=es, preserve_scale=1.0, lamb=0.5)
        w_star_u_pool = solve_uce(w0_pool, pos_pool, anc_pool, pres_pool, erase_scale=es, preserve_scale=1.0, lamb=0.5)
        d_u_ctx = (w_star_u_ctx - w0_ctx).to(torch.bfloat16)
        d_u_pool = (w_star_u_pool - w0_pool).to(torch.bfloat16)
        fro_ctx = float(d_u_ctx.float().norm().item())
        fro_pool = float(d_u_pool.float().norm().item())

        # A. Context-Only
        print(f"\n--- Evaluating UCE Context-Only (es={es}) ---", flush=True)
        pipe.transformer.load_state_dict(base_transformer_state)
        with torch.no_grad():
            site_ctx.module.weight.add_(d_u_ctx.to(device))

        t_named_u_c, h_named_u_c = generate_batch(eval_named_prompts, steps=4, seed_offset=5000)
        sc_named_u_c = [scorer.score_all_classes(list(t_named_u_c[i:i+1]))[0].get("van gogh", 0.0) for i in range(48)]
        ci_n_u_c = bootstrap_ci(sc_named_u_c)

        t_coco_u_c, h_coco_u_c = generate_batch(coco_200, steps=4, seed_offset=20000)
        lp_u_c = lpips_paired_per_sample(t_coco_base, t_coco_u_c, batch_size=16)
        ci_lp_u_c = bootstrap_ci(lp_u_c)
        print(f"[UCE Context-Only es={es:.2f}] ||ΔW||={fro_ctx:.4f} | Concept={ci_n_u_c[0]:.4f} [{ci_n_u_c[1]:.4f}, {ci_n_u_c[2]:.4f}] | COCO LPIPS={ci_lp_u_c[0]:.4f} [{ci_lp_u_c[1]:.4f}, {ci_lp_u_c[2]:.4f}]", flush=True)

        image_hashes[f"named_uce_ctx_es_{es}_sha256"] = h_named_u_c
        image_hashes[f"coco_uce_ctx_es_{es}_sha256"] = h_coco_u_c
        uce_ctx_results.append({
            "erase_scale": es,
            "fro_norm_context_embedder": fro_ctx,
            "concept_score": {"mean": ci_n_u_c[0], "ci_95": [ci_n_u_c[1], ci_n_u_c[2]]},
            "coco_lpips_drift": {"mean": ci_lp_u_c[0], "ci_95": [ci_lp_u_c[1], ci_lp_u_c[2]]},
            "concept_scores_raw": sc_named_u_c,
            "coco_lpips_raw": lp_u_c,
        })

        # B. Dual-Path
        print(f"\n--- Evaluating UCE Dual-Path (es={es}) ---", flush=True)
        pipe.transformer.load_state_dict(base_transformer_state)
        with torch.no_grad():
            site_ctx.module.weight.add_(d_u_ctx.to(device))
            site_pool.module.weight.add_(d_u_pool.to(device))

        t_named_u_d, h_named_u_d = generate_batch(eval_named_prompts, steps=4, seed_offset=5000)
        sc_named_u_d = [scorer.score_all_classes(list(t_named_u_d[i:i+1]))[0].get("van gogh", 0.0) for i in range(48)]
        ci_n_u_d = bootstrap_ci(sc_named_u_d)

        t_coco_u_d, h_coco_u_d = generate_batch(coco_200, steps=4, seed_offset=20000)
        lp_u_d = lpips_paired_per_sample(t_coco_base, t_coco_u_d, batch_size=16)
        ci_lp_u_d = bootstrap_ci(lp_u_d)
        print(f"[UCE Dual-Path es={es:.2f}] ||ΔW_ctx||={fro_ctx:.4f}, ||ΔW_pool||={fro_pool:.4f} | Concept={ci_n_u_d[0]:.4f} [{ci_n_u_d[1]:.4f}, {ci_n_u_d[2]:.4f}] | COCO LPIPS={ci_lp_u_d[0]:.4f} [{ci_lp_u_d[1]:.4f}, {ci_lp_u_d[2]:.4f}]", flush=True)

        image_hashes[f"named_uce_dual_es_{es}_sha256"] = h_named_u_d
        image_hashes[f"coco_uce_dual_es_{es}_sha256"] = h_coco_u_d
        uce_dual_results.append({
            "erase_scale": es,
            "fro_norm_context_embedder": fro_ctx,
            "fro_norm_time_text_embed": fro_pool,
            "concept_score": {"mean": ci_n_u_d[0], "ci_95": [ci_n_u_d[1], ci_n_u_d[2]]},
            "coco_lpips_drift": {"mean": ci_lp_u_d[0], "ci_95": [ci_lp_u_d[1], ci_lp_u_d[2]]},
            "concept_scores_raw": sc_named_u_d,
            "coco_lpips_raw": lp_u_d,
        })

    # 6. Paired Tests vs v2 Dual-Path
    print("\n--- Computing 10,000 Paired Bootstrap Difference Tests ---", flush=True)
    paired_tests = {}

    # Find UCE Dual point closest in concept score to v2 Dual (which is ~0.439)
    v2_concept_target = v2_dual_result["concept_score"]["mean"]
    best_uce_dual = min(uce_dual_results, key=lambda x: abs(x["concept_score"]["mean"] - v2_concept_target))
    print(f"Matched UCE Dual point for paired test: es={best_uce_dual['erase_scale']} (Concept={best_uce_dual['concept_score']['mean']:.4f} vs v2={v2_concept_target:.4f})", flush=True)

    d_c, lo_c, hi_c, p_c_num, p_c_str = paired_difference_bootstrap_ci(
        v2_dual_result["concept_scores_raw"],
        best_uce_dual["concept_scores_raw"],
        n_bootstrap=10000,
    )
    d_d, lo_d, hi_d, p_d_num, p_d_str = paired_difference_bootstrap_ci(
        v2_dual_result["coco_lpips_raw"],
        best_uce_dual["coco_lpips_raw"],
        n_bootstrap=10000,
    )
    paired_tests["v2_dual_vs_uce_dual_matched"] = {
        "matched_es": best_uce_dual["erase_scale"],
        "concept_delta": {"mean": d_c, "ci_95": [lo_c, hi_c], "p_value": p_c_num, "p_str": p_c_str},
        "lpips_drift_delta": {"mean": d_d, "ci_95": [lo_d, hi_d], "p_value": p_d_num, "p_str": p_d_str},
    }

    # Also compute paired test for every es point
    for rec in uce_dual_results:
        es_val = rec["erase_scale"]
        d_c_i, lo_c_i, hi_c_i, p_c_i, p_str_c_i = paired_difference_bootstrap_ci(
            v2_dual_result["concept_scores_raw"], rec["concept_scores_raw"], n_bootstrap=10000,
        )
        d_d_i, lo_d_i, hi_d_i, p_d_i, p_str_d_i = paired_difference_bootstrap_ci(
            v2_dual_result["coco_lpips_raw"], rec["coco_lpips_raw"], n_bootstrap=10000,
        )
        paired_tests[f"v2_dual_vs_uce_dual_es_{es_val}"] = {
            "concept_delta": {"mean": d_c_i, "ci_95": [lo_c_i, hi_c_i], "p_value": p_c_i, "p_str": p_str_c_i},
            "lpips_drift_delta": {"mean": d_d_i, "ci_95": [lo_d_i, hi_d_i], "p_value": p_d_i, "p_str": p_str_d_i},
        }

    # Dual vs Context-Only for best UCE
    best_uce_ctx = next(r for r in uce_ctx_results if r["erase_scale"] == best_uce_dual["erase_scale"])
    d_c_u, lo_c_u, hi_c_u, p_c_u, p_str_c_u = paired_difference_bootstrap_ci(
        best_uce_dual["concept_scores_raw"], best_uce_ctx["concept_scores_raw"], n_bootstrap=10000,
    )
    d_d_u, lo_d_u, hi_d_u, p_d_u, p_str_d_u = paired_difference_bootstrap_ci(
        best_uce_dual["coco_lpips_raw"], best_uce_ctx["coco_lpips_raw"], n_bootstrap=10000,
    )
    paired_tests["uce_dual_vs_uce_ctx_matched"] = {
        "matched_es": best_uce_dual["erase_scale"],
        "concept_delta": {"mean": d_c_u, "ci_95": [lo_c_u, hi_c_u], "p_value": p_c_u, "p_str": p_str_c_u},
        "lpips_drift_delta": {"mean": d_d_u, "ci_95": [lo_d_u, hi_d_u], "p_value": p_d_u, "p_str": p_str_d_u},
    }

    result_payload = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "architecture": "black-forest-labs/FLUX.1-schnell (calibrated UCE sweep)",
        "base_named": {"mean": base_named_ci[0], "ci_95": [base_named_ci[1], base_named_ci[2]]},
        "image_hashes": image_hashes,
        "v2_dual_path": {
            "concept_score": v2_dual_result["concept_score"],
            "coco_lpips_drift": v2_dual_result["coco_lpips_drift"],
            "fro_norm_context_embedder": v2_dual_result["fro_norm_context_embedder"],
            "fro_norm_time_text_embed": v2_dual_result["fro_norm_time_text_embed"],
        },
        "uce_context_only_sweep": [
            {
                "erase_scale": r["erase_scale"],
                "fro_norm_context_embedder": r["fro_norm_context_embedder"],
                "concept_score": r["concept_score"],
                "coco_lpips_drift": r["coco_lpips_drift"],
            }
            for r in uce_ctx_results
        ],
        "uce_dual_path_sweep": [
            {
                "erase_scale": r["erase_scale"],
                "fro_norm_context_embedder": r["fro_norm_context_embedder"],
                "fro_norm_time_text_embed": r["fro_norm_time_text_embed"],
                "concept_score": r["concept_score"],
                "coco_lpips_drift": r["coco_lpips_drift"],
            }
            for r in uce_dual_results
        ],
        "paired_tests": paired_tests,
    }

    vol_dir = Path("/root/validation_results")
    vol_dir.mkdir(parents=True, exist_ok=True)
    with open(vol_dir / "flux_uce_calibrated_results.json", "w", encoding="utf-8") as f:
        json.dump(result_payload, f, indent=2)

    return result_payload


@app.local_entrypoint()
def main():
    app_id = getattr(app, "app_id", None) or "modal_app"
    print(f"Launching FLUX.1-schnell Calibrated UCE Sweep under App ID: {app_id}")
    res = run_flux_uce_calibrated_benchmark.remote()
    if getattr(app, "app_id", None):
        res["modal_app_id"] = app.app_id
    out_file = Path("results/flux_uce_calibrated_results.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"Saved calibrated FLUX UCE results to {out_file}")


if __name__ == "__main__":
    main()
