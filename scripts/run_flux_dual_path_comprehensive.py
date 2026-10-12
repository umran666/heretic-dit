#!/usr/bin/env python3
"""Run FLUX.1-schnell Dual-Path Benchmark (context_embedder + CLIP pooled time_text_embed)
for BOTH Method v2 and Aligned UCE on Modal A100-80GB.

Computes paired difference bootstrap tests on BOTH concept suppression (N=48)
and COCO-200 LPIPS drift (N=200).
"""

from __future__ import annotations

import copy
import csv
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import modal

app = modal.App("heretic-flux-dual-path-full")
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
    n_bootstrap: int = 2000,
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
def run_flux_dual_path_benchmark() -> Dict[str, Any]:
    import numpy as np
    import torch
    import torch.nn as nn
    from diffusers import FluxPipeline
    from PIL import Image

    from heretic_dit.architectures.sites import FluxSpec
    from heretic_dit.benchmarks.concepts import load_or_create_split
    from heretic_dit.benchmarks.preserve import load_preserve_prompts
    from heretic_dit.core.projector import solve_preserve_lstsq
    from heretic_dit.core.subspace import collect_site_inputs
    from heretic_dit.eval.classifiers import ClipMultiClassScorer
    from heretic_dit.eval.quality import lpips_paired_per_sample

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== FLUX.1-schnell Comprehensive Dual-Path Benchmark on {torch.cuda.get_device_name(0)} ===", flush=True)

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

    # 2. Load FLUX Pipeline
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
    print(f"Base FLUX.1-schnell Named Concept Score: {base_named_ci[0]:.4f} [{base_named_ci[1]:.4f}, {base_named_ci[2]:.4f}]", flush=True)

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

    with torch.no_grad():
        inputs_pos = collect_site_inputs(spec, pipe, fit_templates_2tok, sites, concept_phrase="van gogh", token_mode="concept_mean", compute_dtype=torch.float64)
        inputs_anc = collect_site_inputs(spec, pipe, fit_anchor_2tok, sites, concept_phrase="fine art", token_mode="concept_mean", compute_dtype=torch.float64)
        inputs_pres = collect_site_inputs(spec, pipe, preserve_fit_prompts, sites, token_mode="all", compute_dtype=torch.float64)

    # Site 0: context_embedder
    pos_ctx = inputs_pos[site_ctx.module_name].to("cpu", dtype=torch.float64)
    anc_ctx = inputs_anc[site_ctx.module_name].to("cpu", dtype=torch.float64)
    pres_ctx = inputs_pres[site_ctx.module_name].to("cpu", dtype=torch.float64)
    w0_ctx = site_ctx.weight.data.clone().to("cpu", dtype=torch.float64)

    # Site 1: time_text_embed.text_embedder.linear_1 (pooled)
    pos_pool = inputs_pos[site_pool.module_name].to("cpu", dtype=torch.float64)
    anc_pool = inputs_anc[site_pool.module_name].to("cpu", dtype=torch.float64)
    pres_pool = inputs_pres[site_pool.module_name].to("cpu", dtype=torch.float64)
    w0_pool = site_pool.weight.data.clone().to("cpu", dtype=torch.float64)

    # Helper for Aligned UCE solve
    def solve_uce(w0: torch.Tensor, pos: torch.Tensor, anc: torch.Tensor, pres: torch.Tensor, erase_scale: float = 2.0, preserve_scale: float = 1.0, lamb: float = 0.5) -> torch.Tensor:
        d = pos.shape[-1]
        m_ee = (pos.T @ pos) / max(pos.shape[0], 1)
        m_ae = (anc.T @ pos) / max(pos.shape[0], 1)
        m_pp = (pres.T @ pres) / max(pres.shape[0], 1)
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

    # Aligned UCE weights (erase_scale = 2.0)
    w_star_uce_ctx = solve_uce(w0_ctx, pos_ctx, anc_ctx, pres_ctx, erase_scale=2.0, preserve_scale=1.0, lamb=0.5)
    w_star_uce_pool = solve_uce(w0_pool, pos_pool, anc_pool, pres_pool, erase_scale=2.0, preserve_scale=1.0, lamb=0.5)
    delta_uce_ctx = (w_star_uce_ctx - w0_ctx).to(torch.bfloat16)
    delta_uce_pool = (w_star_uce_pool - w0_pool).to(torch.bfloat16)

    eval_results = {}
    image_hashes = {
        "named_base_sha256": hash_named_base,
        "coco_base_sha256": hash_coco_base,
    }

    configurations = [
        ("v2_context_only", [ (site_ctx, delta_v2_ctx) ]),
        ("v2_dual_path", [ (site_ctx, delta_v2_ctx), (site_pool, delta_v2_pool) ]),
        ("uce_context_only", [ (site_ctx, delta_uce_ctx) ]),
        ("uce_dual_path", [ (site_ctx, delta_uce_ctx), (site_pool, delta_uce_pool) ]),
    ]

    for name, site_deltas in configurations:
        print(f"\n--- Evaluating {name} ---", flush=True)
        pipe.transformer.load_state_dict(base_transformer_state)
        with torch.no_grad():
            for s, delta in site_deltas:
                s.module.weight.add_(delta.to(device))

        t_named, hash_named = generate_batch(eval_named_prompts, steps=4, seed_offset=5000)
        scores_named = [scorer.score_all_classes(list(t_named[i:i+1]))[0].get("van gogh", 0.0) for i in range(48)]
        ci_named = bootstrap_ci(scores_named)

        t_coco, hash_coco = generate_batch(coco_200, steps=4, seed_offset=20000)
        lpips_vals = lpips_paired_per_sample(t_coco_base, t_coco, batch_size=16)
        ci_lpips = bootstrap_ci(lpips_vals)

        image_hashes[f"named_{name}_sha256"] = hash_named
        image_hashes[f"coco_{name}_sha256"] = hash_coco

        entry = {
            "concept_score": {"mean": ci_named[0], "ci_95": [ci_named[1], ci_named[2]]},
            "coco_lpips_drift": {"mean": ci_lpips[0], "ci_95": [ci_lpips[1], ci_lpips[2]]},
            "concept_scores_raw": scores_named,
            "coco_lpips_raw": lpips_vals,
        }
        for s, d in site_deltas:
            entry[f"fro_norm_{s.module_name}"] = float(d.float().norm().item())
        eval_results[name] = entry
        print(f"[{name}] Concept={ci_named[0]:.4f} [{ci_named[1]:.4f}, {ci_named[2]:.4f}] | COCO LPIPS={ci_lpips[0]:.4f} [{ci_lpips[1]:.4f}, {ci_lpips[2]:.4f}]", flush=True)

    # 4. Compute Paired Tests (Bootstrap N=10,000)
    paired_tests = {}

    # A. Method v2 Dual-Path vs Context-Only
    d_c, lo_c, hi_c, p_c_num, p_c_str = paired_difference_bootstrap_ci(
        eval_results["v2_dual_path"]["concept_scores_raw"],
        eval_results["v2_context_only"]["concept_scores_raw"],
        n_bootstrap=10000,
    )
    d_d, lo_d, hi_d, p_d_num, p_d_str = paired_difference_bootstrap_ci(
        eval_results["v2_dual_path"]["coco_lpips_raw"],
        eval_results["v2_context_only"]["coco_lpips_raw"],
        n_bootstrap=10000,
    )
    paired_tests["v2_dual_vs_v2_context"] = {
        "concept_delta": {"mean": d_c, "ci_95": [lo_c, hi_c], "p_value": p_c_num, "p_str": p_c_str},
        "lpips_drift_delta": {"mean": d_d, "ci_95": [lo_d, hi_d], "p_value": p_d_num, "p_str": p_d_str},
    }

    # B. UCE Dual-Path vs Context-Only
    d_uc_c, lo_uc_c, hi_uc_c, p_uc_c_num, p_uc_c_str = paired_difference_bootstrap_ci(
        eval_results["uce_dual_path"]["concept_scores_raw"],
        eval_results["uce_context_only"]["concept_scores_raw"],
        n_bootstrap=10000,
    )
    d_uc_d, lo_uc_d, hi_uc_d, p_uc_d_num, p_uc_d_str = paired_difference_bootstrap_ci(
        eval_results["uce_dual_path"]["coco_lpips_raw"],
        eval_results["uce_context_only"]["coco_lpips_raw"],
        n_bootstrap=10000,
    )
    paired_tests["uce_dual_vs_uce_context"] = {
        "concept_delta": {"mean": d_uc_c, "ci_95": [lo_uc_c, hi_uc_c], "p_value": p_uc_c_num, "p_str": p_uc_c_str},
        "lpips_drift_delta": {"mean": d_uc_d, "ci_95": [lo_uc_d, hi_uc_d], "p_value": p_uc_d_num, "p_str": p_uc_d_str},
    }

    # C. Method v2 Dual-Path vs UCE Dual-Path
    d_vu_c, lo_vu_c, hi_vu_c, p_vu_c_num, p_vu_c_str = paired_difference_bootstrap_ci(
        eval_results["v2_dual_path"]["concept_scores_raw"],
        eval_results["uce_dual_path"]["concept_scores_raw"],
        n_bootstrap=10000,
    )
    d_vu_d, lo_vu_d, hi_vu_d, p_vu_d_num, p_vu_d_str = paired_difference_bootstrap_ci(
        eval_results["v2_dual_path"]["coco_lpips_raw"],
        eval_results["uce_dual_path"]["coco_lpips_raw"],
        n_bootstrap=10000,
    )
    paired_tests["v2_dual_vs_uce_dual"] = {
        "concept_delta": {"mean": d_vu_c, "ci_95": [lo_vu_c, hi_vu_c], "p_value": p_vu_c_num, "p_str": p_vu_c_str},
        "lpips_drift_delta": {"mean": d_vu_d, "ci_95": [lo_vu_d, hi_vu_d], "p_value": p_vu_d_num, "p_str": p_vu_d_str},
    }

    print("\n=== SUMMARY OF PAIRED TESTS ===", flush=True)
    print(f"v2 Dual vs v2 Ctx Concept: Δ={d_c:+.4f} [{lo_c:+.4f}, {hi_c:+.4f}], p={p_c_str}", flush=True)
    print(f"v2 Dual vs v2 Ctx Drift:   Δ={d_d:+.4f} [{lo_d:+.4f}, {hi_d:+.4f}], p={p_d_str}", flush=True)
    print(f"UCE Dual vs UCE Ctx Concept: Δ={d_uc_c:+.4f} [{lo_uc_c:+.4f}, {hi_uc_c:+.4f}], p={p_uc_c_str}", flush=True)
    print(f"UCE Dual vs UCE Ctx Drift:   Δ={d_uc_d:+.4f} [{lo_uc_d:+.4f}, {hi_uc_d:+.4f}], p={p_uc_d_str}", flush=True)
    print(f"v2 Dual vs UCE Dual Concept: Δ={d_vu_c:+.4f} [{lo_vu_c:+.4f}, {hi_vu_c:+.4f}], p={p_vu_c_str}", flush=True)
    print(f"v2 Dual vs UCE Dual Drift:   Δ={d_vu_d:+.4f} [{lo_vu_d:+.4f}, {hi_vu_d:+.4f}], p={p_vu_d_str}", flush=True)

    result_payload = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "architecture": "black-forest-labs/FLUX.1-schnell (comprehensive dual-path audit)",
        "base_named": {"mean": base_named_ci[0], "ci_95": [base_named_ci[1], base_named_ci[2]]},
        "image_hashes": image_hashes,
        "eval_results": {
            k: {
                "concept_score": v["concept_score"],
                "coco_lpips_drift": v["coco_lpips_drift"],
                "fro_norm_context_embedder": v.get("fro_norm_context_embedder"),
                "fro_norm_time_text_embed": v.get("fro_norm_time_text_embed.text_embedder.linear_1"),
            }
            for k, v in eval_results.items()
        },
        "paired_tests": paired_tests,
    }

    vol_dir = Path("/root/validation_results")
    vol_dir.mkdir(parents=True, exist_ok=True)
    with open(vol_dir / "flux_dual_path_results.json", "w", encoding="utf-8") as f:
        json.dump(result_payload, f, indent=2)

    return result_payload


@app.local_entrypoint()
def main():
    app_id = getattr(app, "app_id", None) or "modal_app"
    print(f"Launching FLUX.1-schnell Comprehensive Dual-Path Benchmark under App ID: {app_id}")
    res = run_flux_dual_path_benchmark.remote()
    if getattr(app, "app_id", None):
        res["modal_app_id"] = app.app_id
    out_file = Path("results/flux_dual_path_results.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"Saved FLUX dual-path results to {out_file}")


if __name__ == "__main__":
    main()
