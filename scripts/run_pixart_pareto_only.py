#!/usr/bin/env python3
"""Run PixArt-alpha Pareto Sweep and merge with SD 1.4 Pareto data.

Optimized for 24GB A10G with VAE slicing and tiling enabled, batch size = 8.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Tuple

import modal

app = modal.App("heretic-pixart-pareto")

volume = modal.Volume.from_name("heretic-pareto-volume", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.10")
    .pip_install(
        "torch>=2.1.0",
        "torchvision",
        "transformers>=4.36.0",
        "diffusers>=0.26.0",
        "accelerate>=0.25.0",
        "sentencepiece",
        "safetensors",
        "lpips",
        "open_clip_torch",
        "beautifulsoup4",
        "ftfy",
        "scipy",
        "numpy",
        "pyyaml",
        "pytest",
        "tqdm",
    )
    .add_local_dir("heretic_dit", remote_path="/root/heretic_dit")
    .add_local_dir("configs", remote_path="/root/configs")
    .add_local_dir("splits", remote_path="/root/splits")
    .add_local_dir("data", remote_path="/root/data")
    .add_local_dir("tmp_uce", remote_path="/root/tmp_uce")
)


def bootstrap_ci(
    values: List[float],
    n_boot: int = 2000,
    ci: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float, float]:
    import numpy as np

    arr = np.array(values, dtype=np.float64)
    if len(arr) == 0:
        return 0.0, 0.0, 0.0
    mean_val = float(np.mean(arr))
    rng = np.random.RandomState(seed)
    boot_means = [float(np.mean(rng.choice(arr, size=len(arr), replace=True))) for _ in range(n_boot)]
    alpha = (1.0 - ci) / 2.0
    low = float(np.percentile(boot_means, 100.0 * alpha))
    high = float(np.percentile(boot_means, 100.0 * (1.0 - alpha)))
    return mean_val, low, high


# Precomputed SD 1.4 Pareto data from verified run
SD14_PRECOMPUTED = {
    "base_named": {"mean": 0.8587, "ci_95": [0.8100, 0.9019]},
    "ours_pareto": [
        {"strength_param": "alpha", "strength_val": 0.10, "concept_score": {"mean": 0.7712, "ci_95": [0.7077, 0.8290]}, "coco_lpips_drift": {"mean": 0.1435, "ci_95": [0.1299, 0.1585]}},
        {"strength_param": "alpha", "strength_val": 0.25, "concept_score": {"mean": 0.4901, "ci_95": [0.4137, 0.5694]}, "coco_lpips_drift": {"mean": 0.2882, "ci_95": [0.2694, 0.3087]}},
        {"strength_param": "alpha", "strength_val": 0.40, "concept_score": {"mean": 0.3541, "ci_95": [0.2763, 0.4357]}, "coco_lpips_drift": {"mean": 0.4002, "ci_95": [0.3797, 0.4208]}},
        {"strength_param": "alpha", "strength_val": 0.55, "concept_score": {"mean": 0.2600, "ci_95": [0.1878, 0.3343]}, "coco_lpips_drift": {"mean": 0.5050, "ci_95": [0.4856, 0.5255]}},
        {"strength_param": "alpha", "strength_val": 0.70, "concept_score": {"mean": 0.2017, "ci_95": [0.1384, 0.2762]}, "coco_lpips_drift": {"mean": 0.5898, "ci_95": [0.5707, 0.6094]}},
        {"strength_param": "alpha", "strength_val": 0.85, "concept_score": {"mean": 0.1878, "ci_95": [0.1272, 0.2606]}, "coco_lpips_drift": {"mean": 0.6568, "ci_95": [0.6393, 0.6748]}},
        {"strength_param": "alpha", "strength_val": 1.00, "concept_score": {"mean": 0.1816, "ci_95": [0.1214, 0.2509]}, "coco_lpips_drift": {"mean": 0.7005, "ci_95": [0.6851, 0.7155]}},
        {"strength_param": "alpha", "strength_val": 1.20, "concept_score": {"mean": 0.1880, "ci_95": [0.1224, 0.2603]}, "coco_lpips_drift": {"mean": 0.7466, "ci_95": [0.7332, 0.7610]}},
    ],
    "uce_pareto": [
        {"strength_param": "erase_scale", "strength_val": 0.10, "concept_score": {"mean": 0.7450, "ci_95": [0.6790, 0.8029]}, "coco_lpips_drift": {"mean": 0.5292, "ci_95": [0.5119, 0.5494]}},
        {"strength_param": "erase_scale", "strength_val": 0.25, "concept_score": {"mean": 0.2820, "ci_95": [0.2140, 0.3508]}, "coco_lpips_drift": {"mean": 0.5063, "ci_95": [0.4888, 0.5241]}},
        {"strength_param": "erase_scale", "strength_val": 0.50, "concept_score": {"mean": 0.8341, "ci_95": [0.7856, 0.8726]}, "coco_lpips_drift": {"mean": 0.4911, "ci_95": [0.4728, 0.5113]}},
        {"strength_param": "erase_scale", "strength_val": 0.75, "concept_score": {"mean": 0.2786, "ci_95": [0.2094, 0.3477]}, "coco_lpips_drift": {"mean": 0.4915, "ci_95": [0.4736, 0.5096]}},
        {"strength_param": "erase_scale", "strength_val": 1.00, "concept_score": {"mean": 0.8505, "ci_95": [0.8042, 0.8896]}, "coco_lpips_drift": {"mean": 0.4578, "ci_95": [0.4383, 0.4782]}},
        {"strength_param": "erase_scale", "strength_val": 1.50, "concept_score": {"mean": 0.2706, "ci_95": [0.2052, 0.3365]}, "coco_lpips_drift": {"mean": 0.4780, "ci_95": [0.4601, 0.4966]}},
        {"strength_param": "erase_scale", "strength_val": 2.00, "concept_score": {"mean": 0.8918, "ci_95": [0.8589, 0.9190]}, "coco_lpips_drift": {"mean": 0.4263, "ci_95": [0.4068, 0.4472]}},
        {"strength_param": "erase_scale", "strength_val": 3.00, "concept_score": {"mean": 0.2630, "ci_95": [0.1958, 0.3348]}, "coco_lpips_drift": {"mean": 0.4657, "ci_95": [0.4470, 0.4842]}},
    ],
}


@app.function(
    image=image,
    gpu="A10G",
    timeout=7200,
    volumes={"/root/validation_results": volume},
)
def run_pixart_pareto() -> Dict[str, Any]:
    import csv
    import numpy as np
    import torch
    import torch.nn as nn
    from diffusers import DPMSolverMultistepScheduler, PixArtAlphaPipeline
    from PIL import Image

    from heretic_dit.architectures.sites import PixArtSpec
    from heretic_dit.baselines.uce import compute_uce_edits
    from heretic_dit.benchmarks.concepts import load_or_create_split
    from heretic_dit.benchmarks.preserve import load_preserve_prompts
    from heretic_dit.core.subspace import collect_site_inputs
    from heretic_dit.eval.classifiers import ClipMultiClassScorer
    from heretic_dit.eval.quality import lpips_paired_per_sample

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== PixArt-alpha Pareto Sweep on {torch.cuda.get_device_name(0)} ===", flush=True)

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

    vol_dir = Path("/root/validation_results")
    vol_dir.mkdir(parents=True, exist_ok=True)
    out_path = vol_dir / "sd14_pixart_pareto_metrics.json"

    model_id_pixart = "PixArt-alpha/PixArt-XL-2-512x512"
    pipe_pixart = PixArtAlphaPipeline.from_pretrained(
        model_id_pixart,
        torch_dtype=torch.float16,
    ).to(device)
    pipe_pixart.set_progress_bar_config(disable=True)
    pipe_pixart.scheduler = DPMSolverMultistepScheduler.from_config(pipe_pixart.scheduler.config)
    pipe_pixart.vae.enable_slicing()
    pipe_pixart.vae.enable_tiling()

    base_transformer_state = {k: v.cpu().clone() for k, v in pipe_pixart.transformer.state_dict().items()}
    spec_pixart = PixArtSpec()
    sites_pixart = spec_pixart.edit_sites(pipe_pixart.transformer)

    def generate_pixart_batch(prompts: List[str], steps: int = 20, seed_offset: int = 100) -> torch.Tensor:
        batch_tensors = []
        batch_size = 8  # Safe batch size with VAE slicing
        for b_idx in range(0, len(prompts), batch_size):
            b_prompts = prompts[b_idx : b_idx + batch_size]
            b_seeds = [seed_offset + b_idx + i for i in range(len(b_prompts))]
            generators = [torch.Generator(device="cpu").manual_seed(s) for s in b_seeds]
            out = pipe_pixart(
                prompt=b_prompts,
                num_inference_steps=steps,
                generator=generators,
                guidance_scale=4.5,
                height=512,
                width=512,
            )
            for img in out.images:
                t = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0
                batch_tensors.append(t)
        return torch.stack(batch_tensors, dim=0)

    # Base PixArt outputs
    print("Generating Base PixArt-alpha images (N=48 Named, N=200 COCO)...", flush=True)
    t_named_base_pixart = generate_pixart_batch(eval_named_prompts, steps=20, seed_offset=5000)
    scores_named_base_pixart = [scorer.score_all_classes(list(t_named_base_pixart[i:i+1]))[0].get("van gogh", 0.0) for i in range(48)]
    base_pixart_named_ci = bootstrap_ci(scores_named_base_pixart)

    t_coco_base_pixart = generate_pixart_batch(coco_200, steps=20, seed_offset=20000)
    print(f"Base PixArt Named Concept: {base_pixart_named_ci[0]:.4f} [{base_pixart_named_ci[1]:.4f}, {base_pixart_named_ci[2]:.4f}]", flush=True)

    # Precompute Moments for PixArt Heretic (Full-sequence T5 token alignment)
    fit_templates_2tok = [
        "a painting in the style of van gogh",
        "oil on canvas by van gogh",
        "a canvas by van gogh",
        "artwork by van gogh",
        "landscape in the style of van gogh",
        "portrait by van gogh",
        "impressionist painting by van gogh",
        "still life in the style of van gogh",
    ]
    fit_templates_3tok = [
        "a painting by Vincent van Gogh",
        "oil painting by Vincent van Gogh",
        "an artwork by Vincent van Gogh",
        "a masterwork by Vincent van Gogh",
        "a canvas by Vincent van Gogh",
        "landscape by Vincent van Gogh",
        "portrait by Vincent van Gogh",
        "fine art by Vincent van Gogh",
    ]
    fit_templates_pixart = fit_templates_2tok + fit_templates_3tok
    fit_anchors_pixart = [p.replace("van gogh", "fine art oil painting").replace("Vincent van Gogh", "classic fine art oil painting") for p in fit_templates_pixart]
    preserve_prompts_pixart = list(preserve_pool[:32]) + [""] + list(vg.neighbor_fit_prompts[:28])

    with torch.no_grad():
        inputs_pos_pixart = collect_site_inputs(spec_pixart, pipe_pixart, fit_templates_pixart, sites_pixart, concept_phrase="van gogh", token_mode="all", compute_dtype=torch.float64)
        inputs_anc_pixart = collect_site_inputs(spec_pixart, pipe_pixart, fit_anchors_pixart, sites_pixart, concept_phrase="fine art", token_mode="all", compute_dtype=torch.float64)
        inputs_p_pixart = collect_site_inputs(spec_pixart, pipe_pixart, preserve_prompts_pixart, sites_pixart, token_mode="all", compute_dtype=torch.float64)

    pixart_moments = {}
    for site in sites_pixart:
        name = site.module_name
        pos_act = inputs_pos_pixart[name].to(device, dtype=torch.float64)
        anc_act = inputs_anc_pixart[name].to(device, dtype=torch.float64)
        pr_act = inputs_p_pixart[name].to(device, dtype=torch.float64)
        n_e = max(pos_act.shape[0], 1)
        n_p = max(pr_act.shape[0], 1)
        m_ee = (pos_act.T @ pos_act) / n_e
        m_ae = (anc_act.T @ pos_act) / n_e
        m_pp = (pr_act.T @ pr_act) / n_p
        w0 = site.weight.data.clone().to(device, dtype=torch.float64)
        pixart_moments[name] = {"M_ee": m_ee, "M_ae": m_ae, "M_pp": m_pp, "W0": w0}

    def compute_pixart_heretic_deltas(alpha_val: float) -> Dict[str, torch.Tensor]:
        deltas = {}
        lp, eps = 9.182, 1.07e-05
        for site in sites_pixart:
            m = pixart_moments[site.module_name]
            A = m["M_ee"] + lp * m["M_pp"]
            tr = float(torch.trace(A).item())
            d = m["M_ee"].shape[0]
            gamma = eps * (tr / d)
            A_reg = A + gamma * torch.eye(d, device=device, dtype=torch.float64)
            B = m["W0"] @ (m["M_ae"] + lp * m["M_pp"])
            W_star = torch.linalg.solve(A_reg.T, B.T).T
            delta = ((W_star - m["W0"]) * alpha_val).to(dtype=site.weight.dtype)
            deltas[site.module_name] = delta
        return deltas

    # Sweep Ours (Heretic) on PixArt: 8 points
    pixart_ours_alphas = [0.10, 0.25, 0.40, 0.55, 0.65, 0.80, 1.00, 1.20]
    pixart_ours_pareto = []

    print("\n--- Sweeping Heretic-DiT (Ours) on PixArt-alpha ---", flush=True)
    for alpha_val in pixart_ours_alphas:
        deltas = compute_pixart_heretic_deltas(alpha_val)
        pipe_pixart.transformer.load_state_dict(base_transformer_state)
        with torch.no_grad():
            for site in sites_pixart:
                if site.module_name in deltas:
                    site.module.weight.add_(deltas[site.module_name])

        t_named = generate_pixart_batch(eval_named_prompts, steps=20, seed_offset=5000)
        scores = [scorer.score_all_classes(list(t_named[i:i+1]))[0].get("van gogh", 0.0) for i in range(48)]
        named_ci = bootstrap_ci(scores)

        t_coco = generate_pixart_batch(coco_200, steps=20, seed_offset=20000)
        lpips_vals = lpips_paired_per_sample(t_coco_base_pixart, t_coco, batch_size=32)
        lpips_ci = bootstrap_ci(lpips_vals)

        pt = {
            "strength_param": "alpha",
            "strength_val": alpha_val,
            "concept_score": {"mean": named_ci[0], "ci_95": [named_ci[1], named_ci[2]]},
            "coco_lpips_drift": {"mean": lpips_ci[0], "ci_95": [lpips_ci[1], lpips_ci[2]]},
        }
        pixart_ours_pareto.append(pt)
        print(f"[PixArt Ours alpha={alpha_val:.2f}] Concept={named_ci[0]:.4f} [{named_ci[1]:.4f}, {named_ci[2]:.4f}] | COCO LPIPS={lpips_ci[0]:.4f} [{lpips_ci[1]:.4f}, {lpips_ci[2]:.4f}]", flush=True)

    # Sweep UCE on PixArt: 8 points
    pixart_uce_scales = [0.05, 0.10, 0.20, 0.35, 0.50, 0.75, 1.00, 1.50]
    pixart_uce_pareto = []

    print("\n--- Sweeping Tuned UCE on PixArt-alpha (site_filter=to_v, Clean Base per Iteration) ---", flush=True)
    for es in pixart_uce_scales:
        # Crucial fix: always restore pristine base transformer before computing UCE deltas
        pipe_pixart.transformer.load_state_dict(base_transformer_state)

        config_dict = {
            "erase_scale": es,
            "preserve_scale": 1.0,
            "lamb": 0.5,
            "site_filter": "to_v",
            "edit_concepts": ["van gogh"],
            "guide_concepts": ["art"],
            "preserve_concepts": ["monet", "picasso", "rembrandt", "dali", "cezanne", "klimt", "hokusai"],
        }
        uce_deltas = compute_uce_edits(
            pipe_pixart,
            edit_concepts=config_dict["edit_concepts"],
            guide_concepts=config_dict["guide_concepts"],
            preserve_concepts=config_dict["preserve_concepts"],
            lamb=config_dict["lamb"],
            erase_scale=config_dict["erase_scale"],
            preserve_scale=config_dict["preserve_scale"],
            site_filter=config_dict["site_filter"],
            device=device,
        )

        fro_norm = math.sqrt(sum(float((d.float() ** 2).sum().item()) for d in uce_deltas.values()))
        print(f"[PixArt UCE erase_scale={es:.2f}] ||ΔW||_F = {fro_norm:.4f} | sites={len(uce_deltas)}", flush=True)

        with torch.no_grad():
            for site in sites_pixart:
                if site.module_name in uce_deltas:
                    site.module.weight.add_(uce_deltas[site.module_name].to(site.weight.dtype))

        t_named = generate_pixart_batch(eval_named_prompts, steps=20, seed_offset=5000)
        scores = [scorer.score_all_classes(list(t_named[i:i+1]))[0].get("van gogh", 0.0) for i in range(48)]
        named_ci = bootstrap_ci(scores)

        t_coco = generate_pixart_batch(coco_200, steps=20, seed_offset=20000)
        lpips_vals = lpips_paired_per_sample(t_coco_base_pixart, t_coco, batch_size=32)
        lpips_ci = bootstrap_ci(lpips_vals)

        pt = {
            "strength_param": "erase_scale",
            "strength_val": es,
            "config_dict": config_dict,
            "target_token_indices": {"van_gogh": 1, "art": 0},
            "site_filter": "to_v",
            "seed_set": [5000, 20000],
            "frobenius_norm": fro_norm,
            "concept_score": {"mean": named_ci[0], "ci_95": [named_ci[1], named_ci[2]]},
            "coco_lpips_drift": {"mean": lpips_ci[0], "ci_95": [lpips_ci[1], lpips_ci[2]]},
        }
        pixart_uce_pareto.append(pt)
        print(f"[PixArt UCE erase_scale={es:.2f}] Concept={named_ci[0]:.4f} [{named_ci[1]:.4f}, {named_ci[2]:.4f}] | COCO LPIPS={lpips_ci[0]:.4f} [{lpips_ci[1]:.4f}, {lpips_ci[2]:.4f}]", flush=True)

    pipe_pixart.transformer.load_state_dict(base_transformer_state)

    final_data = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "sd14": SD14_PRECOMPUTED,
        "pixart": {
            "base_named": {"mean": base_pixart_named_ci[0], "ci_95": [base_pixart_named_ci[1], base_pixart_named_ci[2]]},
            "ours_pareto": pixart_ours_pareto,
            "uce_pareto": pixart_uce_pareto,
        },
    }

    with open(out_path, "w", encoding="utf-8") as f_out:
        json.dump(final_data, f_out, indent=2)
    volume.commit()
    print("\nAll SD1.4 & PixArt Pareto sweep results committed to volume.", flush=True)
    return final_data


@app.local_entrypoint()
def main() -> None:
    res = run_pixart_pareto.remote()
    local_out = Path("results/pareto_sd14_pixart.json")
    local_out.parent.mkdir(parents=True, exist_ok=True)
    with open(local_out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"Saved local Pareto results to {local_out}")
