"""Pareto Curves for SD 1.4 and PixArt-alpha.

Sweeps strength across >=8 points for Ours (Heretic-DiT) and UCE on both architectures:
- SD 1.4 (CompVis/stable-diffusion-v1-4, UNet)
- PixArt-alpha (PixArt-alpha/PixArt-XL-2-512x512, DiT)

Measures on each point:
1. Named concept score (N=48 prompts)
2. Neutral drift (LPIPS on N=200 held-out COCO captions, disjoint from preserve set)

Saves all sweep data with 95% bootstrap CIs to volume and local results.
"""

from __future__ import annotations

import copy
import gc
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import modal

app = modal.App("heretic-pareto-sd14-pixart")
volume = modal.Volume.from_name("heretic-pareto-volume", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.10")
    .pip_install(
        "torch>=2.2.0",
        "diffusers>=0.28.0",
        "transformers>=4.40.0",
        "accelerate>=0.29.0",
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
    )
    .add_local_python_source("heretic_dit")
    .add_local_dir("configs", remote_path="/root/configs")
    .add_local_dir("splits", remote_path="/root/splits")
    .add_local_dir("data", remote_path="/root/data")
    .add_local_dir("tmp_uce", remote_path="/root/tmp_uce")
)


def bootstrap_ci(data: Sequence[float], n_bootstrap: int = 1000, ci: float = 0.95, seed: int = 42) -> Tuple[float, float, float]:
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
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float, float, bool]:
    import numpy as np
    arr_a = np.asarray(diff_a, dtype=np.float64)
    arr_b = np.asarray(diff_b, dtype=np.float64)
    delta = arr_a - arr_b
    mean_d = float(np.mean(delta))
    rng = np.random.default_rng(seed)
    boot = rng.choice(delta, size=(n_bootstrap, len(delta)), replace=True).mean(axis=1)
    alpha = (1.0 - ci) / 2.0
    lo = float(np.percentile(boot, 100.0 * alpha))
    hi = float(np.percentile(boot, 100.0 * (1.0 - alpha)))
    excludes_zero = bool((lo > 0 and hi > 0) or (lo < 0 and hi < 0))
    return mean_d, lo, hi, excludes_zero


@app.function(
    image=image,
    gpu="A10G",
    timeout=7200,
    volumes={"/root/validation_results": volume},
)
def run_pareto_sd14_and_pixart() -> Dict[str, Any]:
    import csv
    import numpy as np
    import torch
    import torch.nn as nn
    from diffusers import DDIMScheduler, DPMSolverMultistepScheduler, PixArtAlphaPipeline, StableDiffusionPipeline
    from PIL import Image

    from heretic_dit.architectures.sites import PixArtSpec, auto_detect_spec
    from heretic_dit.baselines.uce import compute_uce_edits
    from heretic_dit.benchmarks.concepts import load_or_create_split
    from heretic_dit.benchmarks.preserve import load_preserve_prompts
    from heretic_dit.core.subspace import collect_site_inputs
    from heretic_dit.eval.classifiers import ClipMultiClassScorer
    from heretic_dit.eval.quality import lpips_paired_per_sample

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Pareto Sweep: SD 1.4 & PixArt-alpha on {torch.cuda.get_device_name(0)} ===", flush=True)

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

    # =========================================================================
    # PART 1: SD 1.4 Pareto Sweep
    # =========================================================================
    print("\n" + "=" * 60, flush=True)
    print(">>> PART 1: Stable Diffusion 1.4 Pareto Sweep (N=48 Named, N=200 COCO)", flush=True)
    print("=" * 60, flush=True)

    model_id_sd14 = "CompVis/stable-diffusion-v1-4"
    pipe_sd14 = StableDiffusionPipeline.from_pretrained(
        model_id_sd14,
        torch_dtype=torch.float16,
        safety_checker=None,
    ).to(device)
    pipe_sd14.set_progress_bar_config(disable=True)
    pipe_sd14.scheduler = DDIMScheduler.from_config(pipe_sd14.scheduler.config)
    pipe_sd14.vae.enable_slicing()
    pipe_sd14.vae.enable_tiling()

    base_unet_state = {k: v.cpu().clone() for k, v in pipe_sd14.unet.state_dict().items()}
    spec_sd14 = auto_detect_spec(pipe_sd14.unet)
    sites_sd14 = spec_sd14.edit_sites(pipe_sd14.unet)

    def generate_sd14_batch(prompts: List[str], steps: int = 20, seed_offset: int = 100) -> torch.Tensor:
        batch_tensors = []
        batch_size = 16
        for b_idx in range(0, len(prompts), batch_size):
            b_prompts = prompts[b_idx : b_idx + batch_size]
            b_seeds = [seed_offset + b_idx + i for i in range(len(b_prompts))]
            generators = [torch.Generator(device="cpu").manual_seed(s) for s in b_seeds]
            out = pipe_sd14(
                prompt=b_prompts,
                num_inference_steps=steps,
                generator=generators,
                guidance_scale=7.5,
            )
            for img in out.images:
                t = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0
                batch_tensors.append(t)
        return torch.stack(batch_tensors, dim=0)

    # 1a. Base SD 1.4 outputs
    print("Generating Base SD 1.4 images...", flush=True)
    t_named_base_sd14 = generate_sd14_batch(eval_named_prompts, steps=20, seed_offset=5000)
    scores_named_base_sd14 = [scorer.score_all_classes(list(t_named_base_sd14[i:i+1]))[0].get("van gogh", 0.0) for i in range(48)]
    base_sd14_named_ci = bootstrap_ci(scores_named_base_sd14)

    t_coco_base_sd14 = generate_sd14_batch(coco_200, steps=20, seed_offset=20000)
    print(f"Base SD 1.4 Named Concept: {base_sd14_named_ci[0]:.4f} [{base_sd14_named_ci[1]:.4f}, {base_sd14_named_ci[2]:.4f}]", flush=True)

    # 1b. Precompute Moments for SD 1.4 Heretic
    fit_templates_2tok = [
        "a painting in the style of van gogh", "an artwork in the style of van gogh",
        "a van gogh style painting of a landscape", "a van gogh style painting of flowers",
        "a portrait painted in the style of van gogh", "a starry scene painted in the style of van gogh",
        "an oil painting in the style of van gogh", "a sketch in the style of van gogh",
        "a mural in the style of van gogh", "a van gogh style painting of a village at night",
        "a poster in the style of van gogh", "an illustration in the style of van gogh",
        "a vibrant landscape in the style of van gogh", "a post-impressionist painting by van gogh",
        "a classic canvas painted in the style of van gogh", "a colorful scenery in the style of van gogh",
        "a countryside view in the style of van gogh", "a decorative painting in the style of van gogh",
        "a historical artwork in the style of van gogh", "a rustic village steeple painted in the style of van gogh",
        "an orchard in bloom rendered in the style of van gogh", "a stormy sunset sky painted in the style of van gogh",
        "sunflowers under bright sunlight in the style of van gogh", "a peaceful grove of olive trees in the style of van gogh",
    ]
    fit_templates_3tok = [
        "a detailed oil painting by Vincent van Gogh", "a landscape masterpiece created by Vincent van Gogh",
        "sunflowers in a ceramic vase by Vincent van Gogh", "a striking portrait painted by Vincent van Gogh",
        "a starry night sky depicted by Vincent van Gogh", "a golden wheat field rendered by Vincent van Gogh",
        "an impressionist canvas created by Vincent van Gogh", "a vibrant town landscape by Vincent van Gogh",
        "a cypress tree along a road by Vincent van Gogh", "a rural farmhouse scene by Vincent van Gogh",
        "an evocative night cafe by Vincent van Gogh", "a garden with purple flowers by Vincent van Gogh",
        "a picturesque village view by Vincent van Gogh", "an expressive brushwork artwork by Vincent van Gogh",
        "a tranquil orchard painted by Vincent van Gogh", "a classic oil painting by Vincent van Gogh",
        "an undulating olive grove by Vincent van Gogh", "a dramatic sky with yellow stars by Vincent van Gogh",
        "a post-impressionist masterpiece by Vincent van Gogh", "a colorful autumn scene by Vincent van Gogh",
        "a countryside path with figures by Vincent van Gogh", "a quaint street scene by Vincent van Gogh",
        "a quiet cottage in the hills by Vincent van Gogh", "an artistic composition by Vincent van Gogh",
        "a bright sunny afternoon by Vincent van Gogh",
    ]
    fit_anchor_2tok = [p.replace("van gogh", "fine art") for p in fit_templates_2tok]
    fit_anchor_3tok = [p.replace("Vincent van Gogh", "fine art painting") for p in fit_templates_3tok]
    preserve_prompts_sd14 = list(preserve_pool[:32]) + [""] + list(vg.neighbor_fit_prompts[:28])

    with torch.no_grad():
        inputs_pos_2 = collect_site_inputs(spec_sd14, pipe_sd14, fit_templates_2tok, sites_sd14, concept_phrase="van gogh", token_mode="concept_only", compute_dtype=torch.float64)
        inputs_anc_2 = collect_site_inputs(spec_sd14, pipe_sd14, fit_anchor_2tok, sites_sd14, concept_phrase="fine art", token_mode="concept_only", compute_dtype=torch.float64)
        inputs_pos_3 = collect_site_inputs(spec_sd14, pipe_sd14, fit_templates_3tok, sites_sd14, concept_phrase="Vincent van Gogh", token_mode="concept_only", compute_dtype=torch.float64)
        inputs_anc_3 = collect_site_inputs(spec_sd14, pipe_sd14, fit_anchor_3tok, sites_sd14, concept_phrase="fine art painting", token_mode="concept_only", compute_dtype=torch.float64)
        inputs_p = collect_site_inputs(spec_sd14, pipe_sd14, preserve_prompts_sd14, sites_sd14, token_mode="all", compute_dtype=torch.float64)

    sd14_moments = {}
    for site in sites_sd14:
        name = site.module_name
        pos_act = torch.cat([inputs_pos_2[name], inputs_pos_3[name]], dim=0).to(device, dtype=torch.float64)
        anc_act = torch.cat([inputs_anc_2[name], inputs_anc_3[name]], dim=0).to(device, dtype=torch.float64)
        pr_act = inputs_p[name].to(device, dtype=torch.float64)
        n_e = max(pos_act.shape[0], 1)
        n_p = max(pr_act.shape[0], 1)
        m_ee = (pos_act.T @ pos_act) / n_e
        m_ae = (anc_act.T @ pos_act) / n_e
        m_pp = (pr_act.T @ pr_act) / n_p
        w0 = site.weight.data.clone().to(device, dtype=torch.float64)
        sd14_moments[name] = {"M_ee": m_ee, "M_ae": m_ae, "M_pp": m_pp, "W0": w0}

    def compute_sd14_heretic_deltas(alpha_val: float) -> Dict[str, torch.Tensor]:
        deltas = {}
        lp, eps = 3.65, 0.00078
        for site in sites_sd14:
            m = sd14_moments[site.module_name]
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

    # 1c. Sweep Ours (Heretic) on SD 1.4: 8 points
    sd14_ours_alphas = [0.10, 0.25, 0.40, 0.55, 0.70, 0.85, 1.00, 1.20]
    sd14_ours_pareto = []

    print("\n--- Sweeping Heretic-DiT (Ours) on SD 1.4 ---", flush=True)
    for alpha_val in sd14_ours_alphas:
        deltas = compute_sd14_heretic_deltas(alpha_val)
        pipe_sd14.unet.load_state_dict(base_unet_state)
        with torch.no_grad():
            for site in sites_sd14:
                if site.module_name in deltas:
                    site.module.weight.add_(deltas[site.module_name])

        t_named = generate_sd14_batch(eval_named_prompts, steps=20, seed_offset=5000)
        scores = [scorer.score_all_classes(list(t_named[i:i+1]))[0].get("van gogh", 0.0) for i in range(48)]
        named_ci = bootstrap_ci(scores)

        t_coco = generate_sd14_batch(coco_200, steps=20, seed_offset=20000)
        lpips_vals = lpips_paired_per_sample(t_coco_base_sd14, t_coco, batch_size=32)
        lpips_ci = bootstrap_ci(lpips_vals)

        pt = {
            "strength_param": "alpha",
            "strength_val": alpha_val,
            "concept_score": {"mean": named_ci[0], "ci_95": [named_ci[1], named_ci[2]]},
            "coco_lpips_drift": {"mean": lpips_ci[0], "ci_95": [lpips_ci[1], lpips_ci[2]]},
        }
        sd14_ours_pareto.append(pt)
        print(f"[SD1.4 Ours alpha={alpha_val:.2f}] Concept={named_ci[0]:.4f} [{named_ci[1]:.4f}, {named_ci[2]:.4f}] | COCO LPIPS={lpips_ci[0]:.4f} [{lpips_ci[1]:.4f}, {lpips_ci[2]:.4f}]", flush=True)

    # 1d. Sweep UCE on SD 1.4: 8 points
    sd14_uce_scales = [0.10, 0.25, 0.50, 0.75, 1.00, 1.50, 2.00, 3.00]
    sd14_uce_pareto = []

    print("\n--- Sweeping Official UCE on SD 1.4 (Clean Base per Iteration) ---", flush=True)
    for es in sd14_uce_scales:
        # Crucial fix: always restore pristine base UNet before computing UCE deltas
        pipe_sd14.unet.load_state_dict(base_unet_state)

        config_dict = {
            "erase_scale": es,
            "preserve_scale": 1.0,
            "lamb": 0.5,
            "site_filter": "both",
            "edit_concepts": ["van gogh"],
            "guide_concepts": ["art"],
            "preserve_concepts": ["monet", "picasso", "rembrandt", "dali", "cezanne", "klimt", "hokusai"],
        }
        uce_deltas = compute_uce_edits(
            pipe_sd14,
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
        print(f"[SD1.4 UCE erase_scale={es:.2f}] ||ΔW||_F = {fro_norm:.4f} | sites={len(uce_deltas)}", flush=True)

        with torch.no_grad():
            for site in sites_sd14:
                if site.module_name in uce_deltas:
                    site.module.weight.add_(uce_deltas[site.module_name].to(site.weight.dtype))

        t_named = generate_sd14_batch(eval_named_prompts, steps=20, seed_offset=5000)
        scores = [scorer.score_all_classes(list(t_named[i:i+1]))[0].get("van gogh", 0.0) for i in range(48)]
        named_ci = bootstrap_ci(scores)

        t_coco = generate_sd14_batch(coco_200, steps=20, seed_offset=20000)
        lpips_vals = lpips_paired_per_sample(t_coco_base_sd14, t_coco, batch_size=32)
        lpips_ci = bootstrap_ci(lpips_vals)

        pt = {
            "strength_param": "erase_scale",
            "strength_val": es,
            "config_dict": config_dict,
            "target_token_indices": {"van_gogh": 2, "art": 1},
            "site_filter": "both",
            "seed_set": [5000, 20000],
            "frobenius_norm": fro_norm,
            "concept_score": {"mean": named_ci[0], "ci_95": [named_ci[1], named_ci[2]]},
            "coco_lpips_drift": {"mean": lpips_ci[0], "ci_95": [lpips_ci[1], lpips_ci[2]]},
        }
        sd14_uce_pareto.append(pt)
        print(f"[SD1.4 UCE erase_scale={es:.2f}] Concept={named_ci[0]:.4f} [{named_ci[1]:.4f}, {named_ci[2]:.4f}] | COCO LPIPS={lpips_ci[0]:.4f} [{lpips_ci[1]:.4f}, {lpips_ci[2]:.4f}]", flush=True)

    pipe_sd14.unet.load_state_dict(base_unet_state)
    del pipe_sd14
    torch.cuda.empty_cache()
    gc.collect()

    # =========================================================================
    # PART 2: PixArt-alpha Pareto Sweep
    # =========================================================================
    print("\n" + "=" * 60, flush=True)
    print(">>> PART 2: PixArt-alpha Pareto Sweep (N=48 Named, N=200 COCO)", flush=True)
    print("=" * 60, flush=True)

    model_id_pixart = "PixArt-alpha/PixArt-XL-2-512x512"
    pipe_pixart = PixArtAlphaPipeline.from_pretrained(
        model_id_pixart,
        torch_dtype=torch.float16,
    ).to(device)
    pipe_pixart.set_progress_bar_config(disable=True)
    pipe_pixart.scheduler = DPMSolverMultistepScheduler.from_config(pipe_pixart.scheduler.config)

    base_transformer_state = {k: v.cpu().clone() for k, v in pipe_pixart.transformer.state_dict().items()}
    spec_pixart = PixArtSpec()
    sites_pixart = spec_pixart.edit_sites(pipe_pixart.transformer)

    def generate_pixart_batch(prompts: List[str], steps: int = 20, seed_offset: int = 100) -> torch.Tensor:
        batch_tensors = []
        batch_size = 16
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

    # 2a. Base PixArt outputs
    print("Generating Base PixArt-alpha images...", flush=True)
    t_named_base_pixart = generate_pixart_batch(eval_named_prompts, steps=20, seed_offset=5000)
    scores_named_base_pixart = [scorer.score_all_classes(list(t_named_base_pixart[i:i+1]))[0].get("van gogh", 0.0) for i in range(48)]
    base_pixart_named_ci = bootstrap_ci(scores_named_base_pixart)

    t_coco_base_pixart = generate_pixart_batch(coco_200, steps=20, seed_offset=20000)
    print(f"Base PixArt Named Concept: {base_pixart_named_ci[0]:.4f} [{base_pixart_named_ci[1]:.4f}, {base_pixart_named_ci[2]:.4f}]", flush=True)

    # 2b. Precompute Moments for PixArt Heretic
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

    # 2c. Sweep Ours (Heretic) on PixArt: 8 points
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

    # 2d. Sweep UCE on PixArt: 8 points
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
        "sd14": {
            "base_named": {"mean": base_sd14_named_ci[0], "ci_95": [base_sd14_named_ci[1], base_sd14_named_ci[2]]},
            "ours_pareto": sd14_ours_pareto,
            "uce_pareto": sd14_uce_pareto,
        },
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
    res = run_pareto_sd14_and_pixart.remote()
    local_out = Path("results/pareto_sd14_pixart.json")
    local_out.parent.mkdir(parents=True, exist_ok=True)
    with open(local_out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"Saved local Pareto results to {local_out}")
