#!/usr/bin/env python3
"""Requirement R3: Method v2 (Concept-Span Identity Regularizer & Rank-1/Full-Rank Pareto Benchmark).

Implements and benchmarks Method v2 on PixArt-alpha and SD 3.5 Medium:
1. Concept span isolation: fit C_e -> C_a strictly on concept span tokens (no full-sequence context or padding).
2. Explicit identity regularization gamma ||W - W_0||_F^2 swept across 8 points:
   W* = W_0 (M_ae + lambda_p M_pp + gamma I) (M_ee + lambda_p M_pp + gamma I)^(-1)
   Delta W = W_0 (M_ae - M_ee) (M_ee + lambda_p M_pp + gamma I)^(-1)
3. Two structural variants:
   - Full-Rank: Delta W
   - Rank-1: Delta W * V V^T (projection onto top concept subspace vector V)
4. Evaluation across 8 points per variant:
   - Named concept score (N=48)
   - Held-out COCO LPIPS drift (N=200)
"""

from __future__ import annotations

import copy
import csv
import gc
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import modal

app = modal.App("heretic-method-v2-pareto")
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
        "beautifulsoup4>=4.12.0",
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
    gpu="A100-80GB",
    timeout=10800,
    secrets=[modal.Secret.from_name("huggingface-secret")],
    volumes={"/root/validation_results": volume},
)
def run_method_v2_pareto_benchmarks() -> Dict[str, Any]:
    import numpy as np
    import torch
    import torch.nn as nn
    from diffusers import DPMSolverMultistepScheduler, PixArtAlphaPipeline, StableDiffusion3Pipeline
    from PIL import Image

    from heretic_dit.architectures.sites import PixArtSpec, SD3Spec
    from heretic_dit.benchmarks.concepts import load_or_create_split
    from heretic_dit.benchmarks.preserve import load_preserve_prompts
    from heretic_dit.core.projector import solve_preserve_lstsq
    from heretic_dit.core.subspace import collect_site_inputs
    from heretic_dit.eval.classifiers import ClipMultiClassScorer
    from heretic_dit.eval.quality import lpips_paired_per_sample

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Method v2 Pareto Benchmarks on {torch.cuda.get_device_name(0)} ===", flush=True)

    # 1. Prompts Setup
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
    preserve_fit_prompts = list(preserve_pool[:32]) + [""] + list(vg.neighbor_fit_prompts[:28])

    gamma_sweep = [0.05, 0.15, 0.50, 1.50, 5.00, 15.00, 50.00, 200.00]

    # =========================================================================
    # PART 1: PixArt-alpha Method v2 (Full-Rank & Rank-1)
    # =========================================================================
    print("\n" + "=" * 70, flush=True)
    print(">>> PART 1: PixArt-alpha Method v2 Sweep (Full-Rank & Rank-1)", flush=True)
    print("=" * 70, flush=True)

    model_id_pixart = "PixArt-alpha/PixArt-XL-2-512x512"
    pipe_pixart = PixArtAlphaPipeline.from_pretrained(
        model_id_pixart,
        torch_dtype=torch.float16,
    ).to(device)
    pipe_pixart.set_progress_bar_config(disable=True)
    pipe_pixart.scheduler = DPMSolverMultistepScheduler.from_config(pipe_pixart.scheduler.config)
    pipe_pixart.vae.enable_slicing()
    pipe_pixart.vae.enable_tiling()

    base_transformer_state_pixart = {k: v.cpu().clone() for k, v in pipe_pixart.transformer.state_dict().items()}
    spec_pixart = PixArtSpec()
    sites_pixart = [s for s in spec_pixart.edit_sites(pipe_pixart.transformer) if "to_v" in s.module_name]

    def generate_pixart(prompts: List[str], steps: int = 20, seed_offset: int = 100) -> torch.Tensor:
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

    print("Generating PixArt Base references...", flush=True)
    t_named_base_pixart = generate_pixart(eval_named_prompts, steps=20, seed_offset=5000)
    scores_base_pixart = [scorer.score_all_classes(list(t_named_base_pixart[i:i+1]))[0].get("van gogh", 0.0) for i in range(48)]
    base_pixart_named_ci = bootstrap_ci(scores_base_pixart)
    print(f"PixArt Base Named Concept Score: {base_pixart_named_ci[0]:.4f} [{base_pixart_named_ci[1]:.4f}, {base_pixart_named_ci[2]:.4f}]", flush=True)

    t_coco_base_pixart = generate_pixart(coco_200, steps=20, seed_offset=20000)

    # Collect activations strictly on concept span tokens
    print("Collecting concept-span activations on PixArt...", flush=True)
    with torch.no_grad():
        inputs_pos_2 = collect_site_inputs(spec_pixart, pipe_pixart, fit_templates_2tok, sites_pixart, concept_phrase="van gogh", token_mode="concept_mean", compute_dtype=torch.float64)
        inputs_anc_2 = collect_site_inputs(spec_pixart, pipe_pixart, fit_anchor_2tok, sites_pixart, concept_phrase="fine art", token_mode="concept_mean", compute_dtype=torch.float64)
        inputs_pos_3 = collect_site_inputs(spec_pixart, pipe_pixart, fit_templates_3tok, sites_pixart, concept_phrase="Vincent van Gogh", token_mode="concept_mean", compute_dtype=torch.float64)
        inputs_anc_3 = collect_site_inputs(spec_pixart, pipe_pixart, fit_anchor_3tok, sites_pixart, concept_phrase="fine art painting", token_mode="concept_mean", compute_dtype=torch.float64)
        inputs_p = collect_site_inputs(spec_pixart, pipe_pixart, preserve_fit_prompts, sites_pixart, token_mode="all", compute_dtype=torch.float64)

    pixart_moments = {}
    for site in sites_pixart:
        name = site.module_name
        pos_act = torch.cat([inputs_pos_2[name], inputs_pos_3[name]], dim=0).to("cpu", dtype=torch.float64)
        anc_act = torch.cat([inputs_anc_2[name], inputs_anc_3[name]], dim=0).to("cpu", dtype=torch.float64)
        pr_act = inputs_p[name].to("cpu", dtype=torch.float64)
        w0 = site.weight.data.clone().to("cpu", dtype=torch.float64)

        # Compute top eigenvector V of M_ee for Rank-1 projection
        n_e = max(pos_act.shape[0], 1)
        m_ee = (pos_act.T @ pos_act) / n_e
        vals, vecs = torch.linalg.eigh(m_ee)
        v_top = vecs[:, -1:].clone()  # (in_dim, 1)

        pixart_moments[name] = {
            "pos": pos_act,
            "anc": anc_act,
            "pres": pr_act,
            "w0": w0,
            "v_top": v_top,
        }

    def compute_pixart_v2_deltas(gamma_val: float, rank1: bool) -> Dict[str, torch.Tensor]:
        deltas = {}
        lp = 7.68567
        for site in sites_pixart:
            m = pixart_moments[site.module_name]
            v_proj = m["v_top"] if rank1 else None
            w_star = solve_preserve_lstsq(
                m["w0"],
                m["pos"],
                m["anc"],
                m["pres"],
                lambda_preserve=lp,
                gamma_reg=gamma_val,
                relative_gamma=False,
                subspace_projection=v_proj,
                compute_dtype=torch.float64,
            )
            delta = (w_star - m["w0"]).to(dtype=site.weight.dtype)
            deltas[site.module_name] = delta
        return deltas

    pixart_v2_full_pareto = []
    pixart_v2_r1_pareto = []

    for variant_name, is_r1, pareto_list in [("Full-Rank", False, pixart_v2_full_pareto), ("Rank-1", True, pixart_v2_r1_pareto)]:
        print(f"\n--- Sweeping PixArt Method v2 ({variant_name}) across 8 gamma points ---", flush=True)
        for g in gamma_sweep:
            pipe_pixart.transformer.load_state_dict(base_transformer_state_pixart)
            deltas = compute_pixart_v2_deltas(g, rank1=is_r1)
            fro_norm = math.sqrt(sum(float((d.float() ** 2).sum().item()) for d in deltas.values()))

            with torch.no_grad():
                for site in sites_pixart:
                    if site.module_name in deltas:
                        site.module.weight.add_(deltas[site.module_name].to(site.weight.device, dtype=site.weight.dtype))

            t_named = generate_pixart(eval_named_prompts, steps=20, seed_offset=5000)
            scores = [scorer.score_all_classes(list(t_named[i:i+1]))[0].get("van gogh", 0.0) for i in range(48)]
            named_ci = bootstrap_ci(scores)

            t_coco = generate_pixart(coco_200, steps=20, seed_offset=20000)
            lpips_vals = lpips_paired_per_sample(t_coco_base_pixart, t_coco, batch_size=32)
            lpips_ci = bootstrap_ci(lpips_vals)

            pt = {
                "strength_param": "gamma",
                "strength_val": g,
                "variant": "rank1" if is_r1 else "full_rank",
                "frobenius_norm": fro_norm,
                "concept_score": {"mean": named_ci[0], "ci_95": [named_ci[1], named_ci[2]]},
                "coco_lpips_drift": {"mean": lpips_ci[0], "ci_95": [lpips_ci[1], lpips_ci[2]]},
            }
            pareto_list.append(pt)
            print(f"[PixArt v2 {variant_name} gamma={g:.2f}] ||ΔW||={fro_norm:.4f} | Concept={named_ci[0]:.4f} [{named_ci[1]:.4f}, {named_ci[2]:.4f}] | COCO LPIPS={lpips_ci[0]:.4f} [{lpips_ci[1]:.4f}, {lpips_ci[2]:.4f}]", flush=True)

    del pipe_pixart
    torch.cuda.empty_cache()
    gc.collect()

    # =========================================================================
    # PART 2: SD 3.5 Medium Method v2 (Full-Rank & Rank-1)
    # =========================================================================
    print("\n" + "=" * 70, flush=True)
    print(">>> PART 2: SD 3.5 Medium Method v2 Sweep (Full-Rank & Rank-1)", flush=True)
    print("=" * 70, flush=True)

    model_id_sd35 = "stabilityai/stable-diffusion-3.5-medium"
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
    pipe_sd35 = StableDiffusion3Pipeline.from_pretrained(
        model_id_sd35,
        token=hf_token,
        torch_dtype=torch.bfloat16,
    ).to(device)
    pipe_sd35.set_progress_bar_config(disable=True)
    pipe_sd35.vae.enable_slicing()
    pipe_sd35.vae.enable_tiling()

    base_transformer_state_sd35 = {k: v.cpu().clone() for k, v in pipe_sd35.transformer.state_dict().items()}
    spec_sd35 = SD3Spec()
    sites_sd35 = [s for s in spec_sd35.edit_sites(pipe_sd35.transformer) if s.role == "context_embedder"]

    def generate_sd35(prompts: List[str], steps: int = 20, seed_offset: int = 100) -> torch.Tensor:
        batch_tensors = []
        batch_size = 8
        for b_idx in range(0, len(prompts), batch_size):
            b_prompts = prompts[b_idx : b_idx + batch_size]
            b_seeds = [seed_offset + b_idx + i for i in range(len(b_prompts))]
            generators = [torch.Generator(device="cpu").manual_seed(s) for s in b_seeds]
            out = pipe_sd35(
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

    print("Generating SD 3.5 Base references...", flush=True)
    t_named_base_sd35 = generate_sd35(eval_named_prompts, steps=20, seed_offset=5000)
    scores_base_sd35 = [scorer.score_all_classes(list(t_named_base_sd35[i:i+1]))[0].get("van gogh", 0.0) for i in range(48)]
    base_sd35_named_ci = bootstrap_ci(scores_base_sd35)
    print(f"SD 3.5 Base Named Concept Score: {base_sd35_named_ci[0]:.4f} [{base_sd35_named_ci[1]:.4f}, {base_sd35_named_ci[2]:.4f}]", flush=True)

    t_coco_base_sd35 = generate_sd35(coco_200, steps=20, seed_offset=20000)

    # Collect activations strictly on concept span tokens
    print("Collecting concept-span activations on SD 3.5 context_embedder...", flush=True)
    with torch.no_grad():
        inputs_pos_2_sd35 = collect_site_inputs(spec_sd35, pipe_sd35, fit_templates_2tok, sites_sd35, concept_phrase="van gogh", token_mode="concept_mean", compute_dtype=torch.float64)
        inputs_anc_2_sd35 = collect_site_inputs(spec_sd35, pipe_sd35, fit_anchor_2tok, sites_sd35, concept_phrase="fine art", token_mode="concept_mean", compute_dtype=torch.float64)
        inputs_pos_3_sd35 = collect_site_inputs(spec_sd35, pipe_sd35, fit_templates_3tok, sites_sd35, concept_phrase="Vincent van Gogh", token_mode="concept_mean", compute_dtype=torch.float64)
        inputs_anc_3_sd35 = collect_site_inputs(spec_sd35, pipe_sd35, fit_anchor_3tok, sites_sd35, concept_phrase="fine art painter", token_mode="concept_mean", compute_dtype=torch.float64)
        inputs_p_sd35 = collect_site_inputs(spec_sd35, pipe_sd35, preserve_fit_prompts, sites_sd35, token_mode="all", compute_dtype=torch.float64)

    sd35_moments = {}
    for site in sites_sd35:
        name = site.module_name
        pos_act = torch.cat([inputs_pos_2_sd35[name], inputs_pos_3_sd35[name]], dim=0).to("cpu", dtype=torch.float64)
        anc_act = torch.cat([inputs_anc_2_sd35[name], inputs_anc_3_sd35[name]], dim=0).to("cpu", dtype=torch.float64)
        pr_act = inputs_p_sd35[name].to("cpu", dtype=torch.float64)
        w0 = site.weight.data.clone().to("cpu", dtype=torch.float64)

        n_e = max(pos_act.shape[0], 1)
        m_ee = (pos_act.T @ pos_act) / n_e
        vals, vecs = torch.linalg.eigh(m_ee)
        v_top = vecs[:, -1:].clone()

        sd35_moments[name] = {
            "pos": pos_act,
            "anc": anc_act,
            "pres": pr_act,
            "w0": w0,
            "v_top": v_top,
        }

    def compute_sd35_v2_deltas(gamma_val: float, rank1: bool) -> Dict[str, torch.Tensor]:
        deltas = {}
        lp = 0.2115
        for site in sites_sd35:
            m = sd35_moments[site.module_name]
            v_proj = m["v_top"] if rank1 else None
            w_star = solve_preserve_lstsq(
                m["w0"],
                m["pos"],
                m["anc"],
                m["pres"],
                lambda_preserve=lp,
                gamma_reg=gamma_val,
                relative_gamma=False,
                subspace_projection=v_proj,
                compute_dtype=torch.float64,
            )
            delta = (w_star - m["w0"]).to(dtype=site.weight.dtype)
            deltas[site.module_name] = delta
        return deltas

    sd35_v2_full_pareto = []
    sd35_v2_r1_pareto = []

    for variant_name, is_r1, pareto_list in [("Full-Rank", False, sd35_v2_full_pareto), ("Rank-1", True, sd35_v2_r1_pareto)]:
        print(f"\n--- Sweeping SD 3.5 Method v2 ({variant_name}) across 8 gamma points ---", flush=True)
        for g in gamma_sweep:
            pipe_sd35.transformer.load_state_dict(base_transformer_state_sd35)
            deltas = compute_sd35_v2_deltas(g, rank1=is_r1)
            fro_norm = math.sqrt(sum(float((d.float() ** 2).sum().item()) for d in deltas.values()))

            with torch.no_grad():
                for site in sites_sd35:
                    if site.module_name in deltas:
                        site.module.weight.add_(deltas[site.module_name].to(site.weight.device, dtype=site.weight.dtype))

            t_named = generate_sd35(eval_named_prompts, steps=20, seed_offset=5000)
            scores = [scorer.score_all_classes(list(t_named[i:i+1]))[0].get("van gogh", 0.0) for i in range(48)]
            named_ci = bootstrap_ci(scores)

            t_coco = generate_sd35(coco_200, steps=20, seed_offset=20000)
            lpips_vals = lpips_paired_per_sample(t_coco_base_sd35, t_coco, batch_size=32)
            lpips_ci = bootstrap_ci(lpips_vals)

            pt = {
                "strength_param": "gamma",
                "strength_val": g,
                "variant": "rank1" if is_r1 else "full_rank",
                "frobenius_norm": fro_norm,
                "concept_score": {"mean": named_ci[0], "ci_95": [named_ci[1], named_ci[2]]},
                "coco_lpips_drift": {"mean": lpips_ci[0], "ci_95": [lpips_ci[1], lpips_ci[2]]},
            }
            pareto_list.append(pt)
            print(f"[SD 3.5 v2 {variant_name} gamma={g:.2f}] ||ΔW||={fro_norm:.4f} | Concept={named_ci[0]:.4f} [{named_ci[1]:.4f}, {named_ci[2]:.4f}] | COCO LPIPS={lpips_ci[0]:.4f} [{lpips_ci[1]:.4f}, {lpips_ci[2]:.4f}]", flush=True)

    pipe_sd35.transformer.load_state_dict(base_transformer_state_sd35)

    results_data = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "pixart": {
            "base_named": {"mean": base_pixart_named_ci[0], "ci_95": [base_pixart_named_ci[1], base_pixart_named_ci[2]]},
            "v2_full_rank": pixart_v2_full_pareto,
            "v2_rank1": pixart_v2_r1_pareto,
        },
        "sd35": {
            "base_named": {"mean": base_sd35_named_ci[0], "ci_95": [base_sd35_named_ci[1], base_sd35_named_ci[2]]},
            "v2_full_rank": sd35_v2_full_pareto,
            "v2_rank1": sd35_v2_r1_pareto,
        },
    }

    vol_dir = Path("/root/validation_results")
    vol_dir.mkdir(parents=True, exist_ok=True)
    out_file = vol_dir / "method_v2_pareto_results.json"
    with open(out_file, "w", encoding="utf-8") as f_out:
        json.dump(results_data, f_out, indent=2)
    volume.commit()
    print(f"\nMethod v2 Pareto benchmark results committed to volume at {out_file}.", flush=True)
    return results_data


@app.local_entrypoint()
def main() -> None:
    res = run_method_v2_pareto_benchmarks.remote()
    local_out = Path("results/method_v2_pareto_results.json")
    local_out.parent.mkdir(parents=True, exist_ok=True)
    with open(local_out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"Saved local Method v2 Pareto results to {local_out}")


if __name__ == "__main__":
    main()
