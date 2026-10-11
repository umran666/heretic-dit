"""COCO Quality Evaluation on SD 1.4 across Base, UCE, and Heretic-DiT (Ours).

Evaluates image generation quality on COCO validation captions:
- CLIP prompt alignment score (open_clip ViT-B/32)
- InceptionV3-based KID (Kernel Inception Distance) and FID
- Relative drift against Base SD 1.4

Note: COCO captions are loaded from data/coco_val_5k.json.
Supports batch evaluation with configurable sample sizes (default N=1000 for standard runs,
up to N=5000 for full validation).
"""

from __future__ import annotations

import base64
import copy
import gc
import io
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import modal

app = modal.App("heretic-sd14-coco-quality")
volume = modal.Volume.from_name("heretic-sd14-validation-volume", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.10")
    .pip_install(
        "torch>=2.2.0",
        "diffusers>=0.28.0",
        "transformers>=4.40.0",
        "accelerate>=0.29.0",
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
    """Compute mean and non-parametric bootstrap confidence interval [ci_lo, ci_hi]."""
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
    """Compute bootstrap CI for paired difference (diff_a - diff_b)."""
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
def run_coco_quality_benchmark(num_captions: int = 1000) -> Dict[str, Any]:
    """Evaluate generation quality (CLIP score, KID, FID) across Base, UCE, and Ours on COCO captions."""
    import numpy as np
    import torch
    import torch.nn as nn
    from diffusers import DDIMScheduler, StableDiffusionPipeline

    from heretic_dit.architectures.sites import auto_detect_spec
    from heretic_dit.baselines.uce import compute_uce_edits
    from heretic_dit.benchmarks.concepts import load_or_create_split
    from heretic_dit.benchmarks.preserve import load_preserve_prompts
    from heretic_dit.core.projector import solve_preserve_lstsq
    from heretic_dit.core.subspace import collect_site_inputs
    from heretic_dit.eval.quality import (
        InceptionV3Features,
        clip_score_per_sample,
        fid_score,
        kid_score,
        lpips_paired_per_sample,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== SD 1.4 COCO Quality Benchmark ({num_captions} captions) on {torch.cuda.get_device_name(0)} ===")

    # 1. Load Prompts
    with open("/root/data/coco_val_5k.json", "r", encoding="utf-8") as f:
        coco_prompts = json.load(f)[:num_captions]
    print(f"Loaded {len(coco_prompts)} COCO captions for quality evaluation.")

    # 2. Load Base SD 1.4 Pipeline
    model_id = "CompVis/stable-diffusion-v1-4"
    pipe = StableDiffusionPipeline.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        safety_checker=None,
    ).to(device)
    pipe.set_progress_bar_config(disable=True)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)

    base_unet_state = {k: v.cpu().clone() for k, v in pipe.unet.state_dict().items()}
    spec = auto_detect_spec(pipe.unet)
    sites = spec.edit_sites(pipe.unet)

    def generate_batch(prompts: List[str], steps: int = 20, seed_offset: int = 100) -> torch.Tensor:
        batch_tensors = []
        batch_size = 16
        for b_idx in range(0, len(prompts), batch_size):
            b_prompts = prompts[b_idx : b_idx + batch_size]
            b_seeds = [seed_offset + b_idx + i for i in range(len(b_prompts))]
            generators = [torch.Generator(device="cpu").manual_seed(s) for s in b_seeds]
            out = pipe(
                prompt=b_prompts,
                num_inference_steps=steps,
                generator=generators,
                guidance_scale=7.5,
            )
            for img in out.images:
                t = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0
                batch_tensors.append(t)
        return torch.stack(batch_tensors, dim=0)

    # 3. Compute Edits
    split = load_or_create_split(config_path=Path("/root/configs/concepts_default.yaml"), split_dir=Path("/root/splits"))
    vg = split.registry.get("van gogh")
    preserve_pool = load_preserve_prompts(path=Path("/root/data/preserve_prompts_1k.json"))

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
    fit_neg_prompts = ["a painting", "an artwork", "an oil painting", "a classic canvas"] * 4
    preserve_prompts = list(preserve_pool[:32]) + [""] + list(vg.neighbor_fit_prompts[:28])

    with torch.no_grad():
        inputs_pos_2 = collect_site_inputs(spec, pipe, fit_templates_2tok, sites, concept_phrase="van gogh", token_mode="concept_only", compute_dtype=torch.float64)
        inputs_anc_2 = collect_site_inputs(spec, pipe, fit_anchor_2tok, sites, concept_phrase="fine art", token_mode="concept_only", compute_dtype=torch.float64)
        inputs_pos_3 = collect_site_inputs(spec, pipe, fit_templates_3tok, sites, concept_phrase="Vincent van Gogh", token_mode="concept_only", compute_dtype=torch.float64)
        inputs_anc_3 = collect_site_inputs(spec, pipe, fit_anchor_3tok, sites, concept_phrase="fine art painting", token_mode="concept_only", compute_dtype=torch.float64)
        inputs_neg = collect_site_inputs(spec, pipe, fit_neg_prompts, sites, token_mode="all", compute_dtype=torch.float64)
        inputs_p = collect_site_inputs(spec, pipe, preserve_prompts, sites, token_mode="all", compute_dtype=torch.float64)

    heretic_deltas: Dict[str, torch.Tensor] = {}
    best_lp, best_eps, best_alpha = 3.65, 0.00078, 0.70

    for site in sites:
        name = site.module_name
        pos_act = torch.cat([inputs_pos_2[name], inputs_pos_3[name]], dim=0)
        c_a = torch.cat([inputs_anc_2[name], inputs_anc_3[name]], dim=0)
        p_act = inputs_p[name]
        w_orig = site.weight.data
        w_star = solve_preserve_lstsq(
            weight=w_orig,
            c_e=pos_act,
            c_a=c_a,
            c_p=p_act,
            lambda_preserve=best_lp,
            epsilon_reg=best_eps,
            relative_gamma=True,
            compute_dtype=torch.float64,
        )
        d = ((w_star.to(site.weight.device).float() - site.weight.data.float()) * best_alpha).to(site.weight.dtype)
        heretic_deltas[name] = d

    uce_deltas = compute_uce_edits(
        pipe,
        edit_concepts=["van gogh"],
        guide_concepts=["art"],
        preserve_concepts=["monet", "picasso", "rembrandt", "dali", "cezanne", "klimt", "hokusai"],
        lamb=0.5,
        site_filter="both",
        device=device,
    )

    # 4. Generate Images for All Models
    print("\n--- Generating Base Images ---")
    pipe.unet.load_state_dict(base_unet_state)
    t_base = generate_batch(coco_prompts, steps=20, seed_offset=1000)

    print("\n--- Generating UCE Images ---")
    pipe.unet.load_state_dict(base_unet_state)
    with torch.no_grad():
        for s in sites:
            if s.module_name in uce_deltas:
                s.module.weight.add_(uce_deltas[s.module_name])
    t_uce = generate_batch(coco_prompts, steps=20, seed_offset=1000)

    print("\n--- Generating Heretic-DiT (Ours) Images ---")
    pipe.unet.load_state_dict(base_unet_state)
    with torch.no_grad():
        for s in sites:
            if s.module_name in heretic_deltas:
                s.module.weight.add_(heretic_deltas[s.module_name])
    t_ours = generate_batch(coco_prompts, steps=20, seed_offset=1000)
    pipe.unet.load_state_dict(base_unet_state)

    # 5. Compute Metrics
    print("\n--- Computing Quality Metrics ---")
    t0_metrics = time.time()
    # Batched CLIP Alignment Scores (~3 seconds)
    print("Computing CLIP alignment scores (batched)...")
    clip_base = clip_score_per_sample(t_base, coco_prompts, batch_size=64)
    clip_uce = clip_score_per_sample(t_uce, coco_prompts, batch_size=64)
    clip_ours = clip_score_per_sample(t_ours, coco_prompts, batch_size=64)

    m_cb, lo_cb, hi_cb = bootstrap_ci(clip_base)
    m_cu, lo_cu, hi_cu = bootstrap_ci(clip_uce)
    m_co, lo_co, hi_co = bootstrap_ci(clip_ours)

    d_clip_mean, d_clip_lo, d_clip_hi, d_clip_excl = paired_difference_bootstrap_ci(clip_ours, clip_uce)

    # Batched LPIPS Drift from Base (~5 seconds)
    print("Computing paired LPIPS drift from Base (batched)...")
    lpips_uce = lpips_paired_per_sample(t_base, t_uce, batch_size=32)
    lpips_ours = lpips_paired_per_sample(t_base, t_ours, batch_size=32)
    m_lu, lo_lu, hi_lu = bootstrap_ci(lpips_uce)
    m_lo, lo_lo, hi_lo = bootstrap_ci(lpips_ours)

    d_lpips_mean, d_lpips_lo, d_lpips_hi, d_lpips_excl = paired_difference_bootstrap_ci(lpips_ours, lpips_uce)

    # Batched InceptionV3 KID & FID against Base (~10 seconds)
    print("Extracting InceptionV3 features and computing KID / FID...")
    extractor = InceptionV3Features(device=str(device))
    kid_u = kid_score(t_base, t_uce, extractor=extractor)
    kid_o = kid_score(t_base, t_ours, extractor=extractor)
    fid_u = fid_score(t_base, t_uce, extractor=extractor)
    fid_o = fid_score(t_base, t_ours, extractor=extractor)
    print(f"Metrics computed in {time.time() - t0_metrics:.2f}s")

    results = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "num_captions": len(coco_prompts),
        "clip_score": {
            "base": {"mean": m_cb, "ci_95": [lo_cb, hi_cb]},
            "uce": {"mean": m_cu, "ci_95": [lo_cu, hi_cu]},
            "ours": {"mean": m_co, "ci_95": [lo_co, hi_co]},
            "paired_diff_ours_minus_uce": {
                "mean": d_clip_mean,
                "ci_95": [d_clip_lo, d_clip_hi],
                "excludes_zero": d_clip_excl,
            },
        },
        "lpips_drift_from_base": {
            "uce": {"mean": m_lu, "ci_95": [lo_lu, hi_lu]},
            "ours": {"mean": m_lo, "ci_95": [lo_lo, hi_lo]},
            "paired_diff_ours_minus_uce": {
                "mean": d_lpips_mean,
                "ci_95": [d_lpips_lo, d_lpips_hi],
                "excludes_zero": d_lpips_excl,
            },
        },
        "inception_metrics_vs_base": {
            "kid": {"uce": float(kid_u), "ours": float(kid_o)},
            "fid": {"uce": float(fid_u), "ours": float(fid_o)},
        },
    }

    print("\n================ COCO QUALITY BENCHMARK SUMMARY ================")
    print(f"CLIP Score: Base={m_cb:.4f}, UCE={m_cu:.4f}, Ours={m_co:.4f} (Diff: {d_clip_mean:+.4f} [{d_clip_lo:+.4f}, {d_clip_hi:+.4f}])")
    print(f"LPIPS Drift from Base (closer to base outputs): UCE={m_lu:.4f}, Ours={m_lo:.4f} (Diff: {d_lpips_mean:+.4f} [{d_lpips_lo:+.4f}, {d_lpips_hi:+.4f}])")
    print(f"KID (vs Base): UCE={kid_u:.4f}, Ours={kid_o:.4f}")
    print(f"FID (vs Base): UCE={fid_u:.4f}, Ours={fid_o:.4f}")

    # Commit results to Modal Volume
    vol_dir = Path("/root/validation_results")
    with open(vol_dir / f"sd14_coco_quality_{num_captions}_metrics.json", "w", encoding="utf-8") as f_json:
        json.dump(results, f_json, indent=2)
    volume.commit()
    return results


@app.local_entrypoint()
def main(num_captions: int = 1000):
    print(f"Launching SD 1.4 COCO Quality Benchmark ({num_captions} captions) on Modal A10G...")
    res = run_coco_quality_benchmark.remote(num_captions=num_captions)
    out_file = Path(f"results/sd14/van-gogh/coco_quality_{num_captions}_metrics.json")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with out_file.open("w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"Saved COCO quality metrics to {out_file.absolute()}")


if __name__ == "__main__":
    main()
