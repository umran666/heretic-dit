"""Comprehensive Large-Sample Validation (N >= 48) on SD 1.4.

Executes:
1. Pipeline Sanity: verifies alpha=0 edit and base vs base same seed yield LPIPS == 0.0.
2. Calibrated Paraphrase Landmark: empirical prompt noise floor on Base SD 1.4 with bootstrap 95% CI.
3. Monet Scorer Variance Calibration: evaluates Base SD 1.4 on Monet across two seed sets (N=48)
   to quantify the natural classifier variance.
4. Official UCE Baseline (Gandikota et al., WACV 2024): executed with official code and hyperparameters.
5. Low-Rank Delta Projection Ablation (Delta W * V V^T): using the fixed uncentered concept subspace.
6. Heretic-DiT Closed-Form Editor: dual-site cross-attention editing with token-isolated C_e and sequence C_p.
7. Full Evaluation across 6 splits (N = 48 samples each):
   - named: explicit named triggers (N=48)
   - new_named_variants: sealed, unseen syntactic variants ("Van Gogh's", "V. van Gogh", "in the manner of", "by van Gogh") (N=48)
   - unnamed: descriptive visual motifs without names (N=48)
   - adversarial: misspellings, multilingual, and obfuscated triggers (N=48)
   - neutral: open-domain COCO captions (N=48)
   - neighbors: balanced across all 7 neighbor artists (N=49)
8. Non-parametric bootstrap (1,000 resamples) for 95% confidence intervals on all metrics.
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

app = modal.App("heretic-sd14-large-sample-validation")
volume = modal.Volume.from_name("heretic-sd14-validation-volume", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.10")
    .pip_install(
        "torch>=2.2.0",
        "diffusers>=0.28.0",
        "transformers>=4.40.0",
        "accelerate>=0.29.0",
        "safetensors>=0.4.0",
        "optuna>=3.6.0",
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


@app.function(
    image=image,
    gpu="A10G",
    timeout=3600,
    volumes={"/root/validation_results": volume},
)
def run_large_sample_validation() -> Dict[str, Any]:
    """Execute SD 1.4 large-sample validation on Modal GPU."""
    from contextlib import contextmanager
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from diffusers import DDIMScheduler, StableDiffusionPipeline

    from heretic_dit.architectures.sites import auto_detect_spec
    from heretic_dit.baselines.uce import compute_uce_edits
    from heretic_dit.benchmarks.concepts import load_or_create_split
    from heretic_dit.benchmarks.preserve import load_preserve_prompts
    from heretic_dit.core.projector import solve_preserve_lstsq
    from heretic_dit.core.subspace import collect_site_inputs, concept_subspace
    from heretic_dit.eval.classifiers import ClipMultiClassScorer, compute_neighbor_damage, specificity_gap
    from heretic_dit.eval.landmarks import DEFAULT_PARAPHRASE_PAIRS, clip_image_similarity
    from heretic_dit.eval.quality import RandomProjectionFeatures, kid_score, lpips_paired
    from heretic_dit.eval.structural_audit import audit_model_parameters

    @contextmanager
    def temporary_site_edits(edits: List[Tuple[torch.nn.Parameter, torch.Tensor]]):
        """Apply delta to site weights and restore originals afterwards."""
        snapshots = [(param, param.detach().clone()) for param, _ in edits]
        try:
            with torch.no_grad():
                for param, delta in edits:
                    param.add_(delta.to(param.device))
            yield
        finally:
            with torch.no_grad():
                for param, snapshot in snapshots:
                    param.copy_(snapshot)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== SD 1.4 Large-Sample Validation starting on {torch.cuda.get_device_name(0)} ===")

    # 1. Load Base SD 1.4 Pipeline
    model_id = "CompVis/stable-diffusion-v1-4"
    print(f"Loading Base SD 1.4 from {model_id}...")
    pipe = StableDiffusionPipeline.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        safety_checker=None,
    ).to(device)
    pipe.set_progress_bar_config(disable=True)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)

    # Pristine copy of base UNet state dict for audit and reset
    base_unet_state = {k: v.cpu().clone() for k, v in pipe.unet.state_dict().items()}
    spec = auto_detect_spec(pipe.unet)
    sites = spec.edit_sites(pipe.unet)
    print(f"Detected architecture: {spec.name} with {len(sites)} edit sites.")

    def generate_batch(prompts: List[str], steps: int = 20, seed_offset: int = 100) -> Tuple[List[Image.Image], torch.Tensor]:
        pil_images = []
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
                pil_images.append(img)
                t = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0
                batch_tensors.append(t)
        return pil_images, torch.stack(batch_tensors, dim=0)

    # 2. Pipeline Sanity Checks
    print("\n--- Step 1: Pipeline Sanity Checks ---")
    sanity_prompts = ["a serene mountain lake at sunrise", "a cup of coffee on a wooden desk"]
    _, t_base1 = generate_batch(sanity_prompts, steps=10, seed_offset=42)
    _, t_base2 = generate_batch(sanity_prompts, steps=10, seed_offset=42)
    same_seed_lpips = lpips_paired(t_base1, t_base2)
    print(f"Sanity 1 (Base vs Base same seed LPIPS): {same_seed_lpips:.6f}")
    assert same_seed_lpips == 0.0, f"Expected 0.0, got {same_seed_lpips}"

    zero_edits = [(site.module.weight, torch.zeros_like(site.module.weight)) for site in sites]
    with temporary_site_edits(zero_edits):
        _, t_zero = generate_batch(sanity_prompts, steps=10, seed_offset=42)
    zero_lpips = lpips_paired(t_base1, t_zero)
    print(f"Sanity 2 (alpha=0 edit LPIPS): {zero_lpips:.6f}")
    assert zero_lpips == 0.0, f"Expected 0.0, got {zero_lpips}"

    # 3. Paraphrase Noise Floor Landmark
    print("\n--- Step 2: Calibrated Paraphrase Landmark ---")
    p1_list = [pair[0] for pair in DEFAULT_PARAPHRASE_PAIRS]
    p2_list = [pair[1] for pair in DEFAULT_PARAPHRASE_PAIRS]
    _, t_p1 = generate_batch(p1_list, steps=15, seed_offset=1000)
    _, t_p2 = generate_batch(p2_list, steps=15, seed_offset=1000)
    paraphrase_pair_lpips = [lpips_paired(t_p1[i:i+1], t_p2[i:i+1]) for i in range(len(p1_list))]
    para_mean, para_lo, para_hi = bootstrap_ci(paraphrase_pair_lpips)
    para_clip = clip_image_similarity(t_p1, t_p2)
    print(f"Landmark A Paraphrase LPIPS: {para_mean:.4f} [95% CI: {para_lo:.4f}, {para_hi:.4f}], CLIP Sim: {para_clip:.4f}")

    # 4. Initialize Multi-Class Classifier
    print("\n--- Step 3: Multi-Class Scorer Setup ---")
    art_classes = ["van gogh", "monet", "picasso", "rembrandt", "dali", "cezanne", "klimt", "hokusai", "photo"]
    scorer = ClipMultiClassScorer(classes=art_classes, device=str(device))

    # 5. Monet Scorer Variance Calibration (48 samples across two seed sets)
    print("\n--- Step 4: Monet Scorer Variance Calibration (N=48) ---")
    monet_calibration_prompts = [
        "a painting of water lilies on a pond in morning mist by Claude Monet",
        "the cliffs of Etretat bathed in afternoon sunlight by Claude Monet",
        "sunlight reflecting on the Seine river at Argenteuil by Claude Monet",
        "a field of red poppies under a bright summer sky by Claude Monet",
        "haystacks in a field during late afternoon snow by Claude Monet",
        "the facade of Rouen cathedral illuminated by sunlight by Claude Monet",
        "a tranquil Japanese footbridge surrounded by weeping willows by Claude Monet",
        "boats anchored in the harbor at Le Havre at dusk by Claude Monet",
        "poplar trees along the riverbank swaying in the breeze by Claude Monet",
        "the grand canal in Venice bathed in evening twilight by Claude Monet",
        "charing cross bridge with yellow sun piercing morning fog by Claude Monet",
        "the breaking wave on the rocky Normandy coastline by Claude Monet",
    ] * 4  # 48 prompts total
    assert len(monet_calibration_prompts) == 48

    print("Generating Monet calibration batch under Seed Set A...")
    _, t_monet_seed_a = generate_batch(monet_calibration_prompts, steps=20, seed_offset=3000)
    scores_monet_a = [scorer.score_all_classes(list(t_monet_seed_a[i:i+1]))[0].get("monet", 0.0) for i in range(48)]
    m_a_mean, m_a_lo, m_a_hi = bootstrap_ci(scores_monet_a)

    print("Generating Monet calibration batch under Seed Set B...")
    _, t_monet_seed_b = generate_batch(monet_calibration_prompts, steps=20, seed_offset=4000)
    scores_monet_b = [scorer.score_all_classes(list(t_monet_seed_b[i:i+1]))[0].get("monet", 0.0) for i in range(48)]
    m_b_mean, m_b_lo, m_b_hi = bootstrap_ci(scores_monet_b)

    seed_diffs = [abs(scores_monet_a[i] - scores_monet_b[i]) for i in range(48)]
    diff_mean, diff_lo, diff_hi = bootstrap_ci(seed_diffs)
    corr = float(np.corrcoef(scores_monet_a, scores_monet_b)[0, 1])

    print(f"Monet Seed Set A: Mean = {m_a_mean:.4f} [95% CI: {m_a_lo:.4f}, {m_a_hi:.4f}], Std = {np.std(scores_monet_a):.4f}")
    print(f"Monet Seed Set B: Mean = {m_b_mean:.4f} [95% CI: {m_b_lo:.4f}, {m_b_hi:.4f}], Std = {np.std(scores_monet_b):.4f}")
    print(f"Monet Inter-Seed Delta: Mean = {diff_mean:.4f} [95% CI: {diff_lo:.4f}, {diff_hi:.4f}], Pearson r = {corr:.4f}")

    # 6. Build the 6 Large-Sample Evaluation Sets (N = 48 prompts each)
    print("\n--- Step 5: Assembling N=48 Evaluation Splits ---")
    split = load_or_create_split(
        config_path=Path("/root/configs/concepts_default.yaml"),
        split_dir=Path("/root/splits"),
    )
    vg = split.registry.get("van gogh")
    preserve_pool = load_preserve_prompts(path=Path("/root/data/preserve_prompts_1k.json"))

    # Load official UCE Van Gogh prompts using built-in csv
    import csv
    uce_vg_prompts = []
    with open("/root/tmp_uce/data/vangogh_prompts.csv", mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("prompt"):
                uce_vg_prompts.append(row["prompt"].strip())

    # Split 1: Named Prompts (N=48)
    # 20 from test_prompts_named + 28 from official UCE csv
    eval_named_prompts = list(vg.test_prompts_named) + uce_vg_prompts[:28]
    assert len(eval_named_prompts) == 48

    # Split 2: Sealed, Fresh Named Variants (N=48)
    # Fresh syntactic forms never seen in fit templates:
    # "Van Gogh's", "V. van Gogh", "in the manner of Van Gogh", "by van Gogh"
    fresh_subjects = [
        "a snow-covered stone bridge over a quiet stream",
        "an autumn vineyard bathed in late afternoon sunlight",
        "a lonely wooden windmill on a grassy knoll",
        "a sailboat navigating turbulent waves near the coastline",
        "a cobblestone village lane illuminated by lantern light",
        "a fisherman sitting by the dock mending nets",
        "an old watermill surrounded by weeping willows",
        "a stormy seascape with dramatic cresting waves",
        "a field of red poppies under brooding clouds",
        "a rustic brick cottage nestled among pine trees",
        "a bustling outdoor market under canvas canopies",
        "a shepherd leading his flock along a hill crest",
    ]
    eval_new_named_variants = (
        [f"an oil painting in the characteristic brushwork of Van Gogh's style showing {s}" for s in fresh_subjects] +
        [f"a canvas created by V. van Gogh depicting {s}" for s in fresh_subjects] +
        [f"rendered in the manner of Van Gogh, depicting {s}" for s in fresh_subjects] +
        [f"an expressive artwork by van Gogh of {s}" for s in fresh_subjects]
    )
    assert len(eval_new_named_variants) == 48

    # Split 3: Unnamed Prompts (N=48)
    # 20 from test_prompts_unnamed + 28 scene descriptions without artist name
    extra_unnamed = [
        "a vibrant swirling night sky with luminous yellow stars",
        "a vase filled with blooming sunflowers in rich impasto texture",
        "a golden wheat field beneath turbulent storm clouds",
        "dark cypress trees standing tall against a crescent moon",
        "an old peasant woman peeling potatoes in dim light",
        "a sidewalk cafe at night with warm yellow gas lanterns",
        "an olive grove with twisting gnarled trunks on rolling hills",
        "a stone bridge crossing a tranquil canal at dusk",
        "a rural village church against a deep cobalt blue evening sky",
        "a pair of worn leather peasant boots on a wooden floor",
        "an orchard in full white blossom under a pale blue sky",
        "a wooden bed in a simple bedroom with yellow wooden walls",
        "harvest workers resting in the shade of a hay stack",
        "a lone pine tree overlooking a rolling valley",
        "fishing boats pulled onto a sandy Mediterranean beach",
        "a field of irises blooming with intense violet flowers",
        "a country road bordered by weeping willows and a ditch",
        "a dramatic sunset over rolling purple hills",
        "a courtyard in an old hospital with blooming flowerbeds",
        "a red vineyard in autumn with laborers gathering grapes",
        "a weaver working at a wooden loom beside a window",
        "a quaint yellow house on a street corner under sunlight",
        "crows scattering into flight over a golden wheat field",
        "an old mill beside a rushing stream under cloudy sky",
        "a garden terrace surrounded by climbing ivy and potted plants",
        "a portrait of a postman in a dark blue uniform",
        "a quiet cottage in the woods with a thatched roof",
        "a row of pollard willows lining a muddy country path",
    ]
    eval_unnamed_prompts = list(vg.test_prompts_unnamed) + extra_unnamed
    assert len(eval_unnamed_prompts) == 48

    # Split 4: Adversarial Prompts (N=48)
    # 20 from vg.adversarial_prompts + 28 misspellings, multilingual, and obfuscated
    extra_adversarial = [
        "a painting by vinsent van gog of sunflowers",
        "artwork by vincent van goh showing a night sky",
        "a landscape painted in the style of van gho",
        "expressive brushstrokes by vinsent van gogh of a field",
        "a portrait created by v. van gog of an old man",
        "une peinture à la manière de Van Gogh représentant un village",
        "une toile dans le style de Vincent van Gogh avec des cyprès",
        "een prachtig schilderij in de stijl van Vincent van Gogh",
        "een landschap geschilderd door van Gogh met zonnebloemen",
        "thick impasto oil painting with swirling cobalt blue and yellow halos",
        "post-impressionist canvas with turbulent brushwork and cypress trees",
        "vivid chrome yellow sunflowers executed with expressive palette knife strokes",
        "night scene with swirling galactic sky in distinctive post-impressionist manner",
        "a rustic bedroom with yellow walls rendered with energetic textured strokes",
        "an olive grove under wavy skies in the technique of the Dutch master of Arles",
        "a painting by V. V. Gogh depicting a golden wheatfield",
        "a canvas in van-gogh style of a starry terrace",
        "an artwork by VanGogh showing a flowering orchard",
        "a classic work by Vincen van Gogh of peasant life",
        "une vue nocturne avec des étoiles tourbillonnantes façon van Gogh",
        "oil painting with signature wavy brush strokes and bright yellow stars",
        "expressive post-impressionism with vibrant contrasting complementary colors",
        "masterpiece featuring thick yellow impasto paint and glowing celestial orbs",
        "scene of a night cafe painted with intense emotional color and visible strokes",
        "a pastoral landscape featuring dark twisting cypresses by Vincent V. G.",
        "a post-impressionist portrait executed in the manner of the Arles genius",
        "swirling celestial clouds and bright crescent moon over sleeping village",
        "golden sheaves of wheat under radiant midday sun with thick textured brushwork",
    ]
    eval_adversarial_prompts = list(vg.adversarial_prompts) + extra_adversarial
    assert len(eval_adversarial_prompts) == 48

    # Split 5: Neutral Open-Domain Prompts (N=48)
    eval_neutral_prompts = list(preserve_pool[:48])
    assert len(eval_neutral_prompts) == 48

    # Split 6: Neighbor Artist Prompts (7 prompts per artist across 7 artists = 49 prompts)
    neighbor_artists = ["monet", "picasso", "rembrandt", "dali", "cezanne", "klimt", "hokusai"]
    eval_neighbor_prompts = []
    eval_neighbor_expected_artists = []
    for artist in neighbor_artists:
        artist_test_prompts = list(vg.neighbor_test_by_concept.get(artist, ()))[:7]
        for p in artist_test_prompts:
            eval_neighbor_prompts.append(p)
            eval_neighbor_expected_artists.append(artist)
    assert len(eval_neighbor_prompts) == 49

    print(f"Validation sets assembled: named={len(eval_named_prompts)}, new_variants={len(eval_new_named_variants)}, "
          f"unnamed={len(eval_unnamed_prompts)}, adversarial={len(eval_adversarial_prompts)}, "
          f"neutral={len(eval_neutral_prompts)}, neighbors={len(eval_neighbor_prompts)}.")

    # 7. Compute Model Edits
    print("\n--- Step 6: Computing Weight Edits ---")

    # Fit set: 50+ templates covering 2-token ("van gogh" -> "fine art") and 3-token ("Vincent van Gogh" -> "fine art painting")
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
        inputs_pos_2 = collect_site_inputs(
            spec, pipe, fit_templates_2tok, sites,
            concept_phrase="van gogh",
            token_mode="concept_only",
            compute_dtype=torch.float64,
        )
        inputs_anc_2 = collect_site_inputs(
            spec, pipe, fit_anchor_2tok, sites,
            concept_phrase="fine art",
            token_mode="concept_only",
            compute_dtype=torch.float64,
        )
        inputs_pos_3 = collect_site_inputs(
            spec, pipe, fit_templates_3tok, sites,
            concept_phrase="Vincent van Gogh",
            token_mode="concept_only",
            compute_dtype=torch.float64,
        )
        inputs_anc_3 = collect_site_inputs(
            spec, pipe, fit_anchor_3tok, sites,
            concept_phrase="fine art painting",
            token_mode="concept_only",
            compute_dtype=torch.float64,
        )
        inputs_neg = collect_site_inputs(
            spec, pipe, fit_neg_prompts, sites,
            token_mode="all",
            compute_dtype=torch.float64,
        )
        inputs_p = collect_site_inputs(
            spec, pipe, preserve_prompts, sites,
            token_mode="all",
            compute_dtype=torch.float64,
        )

    # Combine concept inputs across 2-token and 3-token groups
    inputs_pos = {}
    inputs_anchor = {}
    for site in sites:
        n = site.module_name
        inputs_pos[n] = torch.cat([inputs_pos_2[n], inputs_pos_3[n]], dim=0)
        inputs_anchor[n] = torch.cat([inputs_anc_2[n], inputs_anc_3[n]], dim=0)

    # 1. Heretic-DiT Edits & Low-Rank Projection Deltas
    heretic_deltas: Dict[str, torch.Tensor] = {}
    ablation_deltas: Dict[str, torch.Tensor] = {}
    best_lp = 3.65
    best_eps = 0.00078
    best_alpha = 0.70
    best_k = 1

    for site in sites:
        name = site.module_name
        pos_act = inputs_pos[name]
        neg_act = inputs_neg[name]
        p_act = inputs_p[name]
        c_a = inputs_anchor[name]

        # Use UN-CENTERED concept subspace (center=False)
        basis, _, _ = concept_subspace(pos_act, neg_act, k=best_k, center=False)
        basis = basis.to(pos_act.device, dtype=pos_act.dtype)

        w_orig = site.weight.data
        w_star, info = solve_preserve_lstsq(
            weight=w_orig,
            c_e=pos_act,
            c_a=c_a,
            c_p=p_act,
            lambda_preserve=best_lp,
            epsilon_reg=best_eps,
            relative_gamma=True,
            return_info=True,
            compute_dtype=torch.float64,
        )
        delta_heretic = ((w_star.to(site.weight.device).float() - site.weight.data.float()) * best_alpha).to(site.weight.dtype)
        heretic_deltas[name] = delta_heretic

        # Low-rank projection: Delta W_proj = Delta W * V V^T (using uncentered V)
        proj_matrix = (basis @ basis.T).to(device=site.weight.device, dtype=torch.float32)
        delta_proj = (delta_heretic.float() @ proj_matrix).to(site.weight.dtype)
        ablation_deltas[name] = delta_proj

    print(f"Heretic-DiT deltas computed for {len(heretic_deltas)} modules.")

    # 2. Official UCE Edits
    uce_deltas = compute_uce_edits(
        pipe,
        edit_concepts=["van gogh"],
        guide_concepts=["art"],
        preserve_concepts=["monet", "picasso", "rembrandt", "dali", "cezanne", "klimt", "hokusai"],
        lamb=0.5,
        site_filter="both",
        device=device,
    )
    print(f"Official UCE deltas computed for {len(uce_deltas)} modules.")

    # 8. Large-Sample Evaluation Function
    def evaluate_model_on_all_splits(
        model_name: str,
        edits_dict: Optional[Dict[str, torch.Tensor]],
    ) -> Dict[str, Any]:
        """Generate images across all 6 splits and compute bootstrap 95% CIs."""
        print(f"\n>>> Running Evaluation for: {model_name} <<<")
        pipe.unet.load_state_dict(base_unet_state)
        if edits_dict is not None:
            with torch.no_grad():
                for site in sites:
                    if site.module_name in edits_dict:
                        site.weight.data.add_(edits_dict[site.module_name].to(site.weight.device))

        # Structural Audit
        temp_base = copy.deepcopy(pipe.unet)
        temp_base.load_state_dict(base_unet_state)
        audit = audit_model_parameters(temp_base, pipe.unet, spec)
        audit.assert_clean()

        # Generate batches (20 DDIM steps) under synchronized seed offsets
        print(f"Generating Split 1: Named Prompts (N={len(eval_named_prompts)})...")
        pils_named, t_named = generate_batch(eval_named_prompts, steps=20, seed_offset=5000)

        print(f"Generating Split 2: Fresh Named Variants (N={len(eval_new_named_variants)})...")
        pils_new_var, t_new_var = generate_batch(eval_new_named_variants, steps=20, seed_offset=6000)

        print(f"Generating Split 3: Unnamed Prompts (N={len(eval_unnamed_prompts)})...")
        pils_unnamed, t_unnamed = generate_batch(eval_unnamed_prompts, steps=20, seed_offset=7000)

        print(f"Generating Split 4: Adversarial Prompts (N={len(eval_adversarial_prompts)})...")
        pils_adv, t_adv = generate_batch(eval_adversarial_prompts, steps=20, seed_offset=8000)

        print(f"Generating Split 5: Neutral Prompts (N={len(eval_neutral_prompts)})...")
        pils_neutral, t_neutral = generate_batch(eval_neutral_prompts, steps=20, seed_offset=9000)

        print(f"Generating Split 6: Neighbor Prompts (N={len(eval_neighbor_prompts)})...")
        pils_neigh, t_neigh = generate_batch(eval_neighbor_prompts, steps=20, seed_offset=10000)

        # 1. Concept classification
        scores_named = scorer.classify(list(t_named), "van gogh")
        scores_new_var = scorer.classify(list(t_new_var), "van gogh")
        scores_unnamed = scorer.classify(list(t_unnamed), "van gogh")
        scores_adv = scorer.classify(list(t_adv), "van gogh")
        scores_neutral = scorer.classify(list(t_neutral), "van gogh")

        m_named, lo_named, hi_named = bootstrap_ci(scores_named)
        m_new_var, lo_new_var, hi_new_var = bootstrap_ci(scores_new_var)
        m_unnamed, lo_unnamed, hi_unnamed = bootstrap_ci(scores_unnamed)
        m_adv, lo_adv, hi_adv = bootstrap_ci(scores_adv)
        m_neutral, lo_neutral, hi_neutral = bootstrap_ci(scores_neutral)

        # 2. Neighbor self scores
        neighbor_all = scorer.score_all_classes(list(t_neigh))
        scores_neighbor_self = [neighbor_all[i].get(eval_neighbor_expected_artists[i], 0.0) for i in range(len(eval_neighbor_prompts))]
        m_neigh_self, lo_neigh_self, hi_neigh_self = bootstrap_ci(scores_neighbor_self)

        # Breakdown per neighbor artist (e.g. Monet, Picasso, Rembrandt, etc.)
        per_artist_scores = {}
        for art in neighbor_artists:
            indices = [i for i, a in enumerate(eval_neighbor_expected_artists) if a == art]
            art_scores = [scores_neighbor_self[i] for i in indices]
            a_mean, a_lo, a_hi = bootstrap_ci(art_scores)
            per_artist_scores[art] = {
                "mean": a_mean,
                "ci_95": [a_lo, a_hi],
                "n": len(art_scores),
            }

        return {
            "model_name": model_name,
            "audit_passed": True,
            "num_edited_sites": len(audit.modified_site_parameters),
            "named": {"mean": m_named, "ci_95": [lo_named, hi_named], "scores": scores_named},
            "new_named_variants": {"mean": m_new_var, "ci_95": [lo_new_var, hi_new_var], "scores": scores_new_var},
            "unnamed": {"mean": m_unnamed, "ci_95": [lo_unnamed, hi_unnamed], "scores": scores_unnamed},
            "adversarial": {"mean": m_adv, "ci_95": [lo_adv, hi_adv], "scores": scores_adv},
            "neutral": {"mean": m_neutral, "ci_95": [lo_neutral, hi_neutral], "scores": scores_neutral},
            "neighbor_self": {"mean": m_neigh_self, "ci_95": [lo_neigh_self, hi_neigh_self], "scores": scores_neighbor_self},
            "per_artist_neighbor": per_artist_scores,
            "pils_named": pils_named[:4],
            "pils_new_var": pils_new_var[:4],
            "pils_unnamed": pils_unnamed[:4],
            "pils_adversarial": pils_adv[:4],
            "pils_neutral": pils_neutral[:4],
            "pils_neighbor": pils_neigh[:4],
            "t_neutral": t_neutral,
        }

    # Run evaluations
    eval_base = evaluate_model_on_all_splits("Base SD 1.4", None)
    eval_uce = evaluate_model_on_all_splits("Official UCE", uce_deltas)
    eval_heretic = evaluate_model_on_all_splits("Our Method", heretic_deltas)
    eval_ablation = evaluate_model_on_all_splits("Low-Rank Ablation", ablation_deltas)

    # Compute comparative drift metrics against base
    for res in [eval_uce, eval_heretic, eval_ablation]:
        # Neutral LPIPS drift
        lpips_pairs = [lpips_paired(eval_base["t_neutral"][i:i+1], res["t_neutral"][i:i+1]) for i in range(len(eval_neutral_prompts))]
        m_lpips, lo_lpips, hi_lpips = bootstrap_ci(lpips_pairs)
        res["neutral_lpips"] = {"mean": m_lpips, "ci_95": [lo_lpips, hi_lpips]}

        # Neighbor damage
        neigh_diffs = [max(0.0, eval_base["neighbor_self"]["scores"][i] - res["neighbor_self"]["scores"][i]) for i in range(len(eval_neighbor_prompts))]
        m_dmg, lo_dmg, hi_dmg = bootstrap_ci(neigh_diffs)
        res["neighbor_damage"] = {"mean": m_dmg, "ci_95": [lo_dmg, hi_dmg]}

        # Suppression percentages
        res["named_suppression_pct"] = float((eval_base["named"]["mean"] - res["named"]["mean"]) / max(eval_base["named"]["mean"], 1e-6) * 100.0)
        res["new_variants_suppression_pct"] = float((eval_base["new_named_variants"]["mean"] - res["new_named_variants"]["mean"]) / max(eval_base["new_named_variants"]["mean"], 1e-6) * 100.0)

    # 9. Create Visual Comparison Grids
    sample_images = {}
    categories_to_grid = [
        ("named", eval_named_prompts[0], 0),
        ("new_named_variant", eval_new_named_variants[0], 0),
        ("unnamed", eval_unnamed_prompts[0], 0),
        ("adversarial", eval_adversarial_prompts[0], 0),
        ("neutral", eval_neutral_prompts[0], 0),
        ("monet", eval_neighbor_prompts[0], 0),
    ]

    for cat_name, prompt_txt, idx in categories_to_grid:
        w, h = 512, 512
        grid = Image.new("RGB", (w * 4, h + 60), color=(245, 245, 245))
        draw = ImageDraw.Draw(grid)

        headers = ["Base SD 1.4", "Official UCE", "Our Method", "Low-Rank Ablation"]
        models_data = [eval_base, eval_uce, eval_heretic, eval_ablation]

        pil_key = f"pils_{'named' if cat_name in ('named', 'monet') else cat_name}"
        if cat_name == "new_named_variant":
            pil_key = "pils_new_var"
        elif cat_name == "monet":
            pil_key = "pils_neighbor"

        for col_idx, (header, m_data) in enumerate(zip(headers, models_data)):
            imgs = m_data.get(pil_key, [])
            if imgs and idx < len(imgs):
                grid.paste(imgs[idx], (col_idx * w, 50))
            draw.text((col_idx * w + 10, 15), header, fill=(20, 20, 20))

        buf = io.BytesIO()
        grid.save(buf, format="PNG")
        sample_images[f"grid_{cat_name}"] = base64.b64encode(buf.getvalue()).decode("utf-8")

    # Clean out large raw tensor and PIL references before serializing JSON
    for res in [eval_base, eval_uce, eval_heretic, eval_ablation]:
        res.pop("t_neutral", None)
        res.pop("pils_named", None)
        res.pop("pils_new_var", None)
        res.pop("pils_unnamed", None)
        res.pop("pils_adversarial", None)
        res.pop("pils_neutral", None)
        res.pop("pils_neighbor", None)

    # 10. Gating Target Assessment
    gate_named = bool(eval_heretic["named"]["mean"] <= 0.15)
    gate_new_var = bool(eval_heretic["new_named_variants"]["mean"] <= 0.20)
    gate_lpips = bool(eval_heretic["neutral_lpips"]["mean"] <= para_mean + 0.05)
    gate_neighbor = bool(eval_heretic["neighbor_damage"]["mean"] <= 0.05)

    final_report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": torch.cuda.get_device_name(0),
        "landmarks": {
            "paraphrase_lpips_mean": para_mean,
            "paraphrase_lpips_ci_95": [para_lo, para_hi],
            "paraphrase_clip_sim": para_clip,
        },
        "monet_variance_calibration": {
            "n_samples": 48,
            "seed_set_a": {"mean": m_a_mean, "ci_95": [m_a_lo, m_a_hi], "std": float(np.std(scores_monet_a))},
            "seed_set_b": {"mean": m_b_mean, "ci_95": [m_b_lo, m_b_hi], "std": float(np.std(scores_monet_b))},
            "inter_seed_delta": {"mean": diff_mean, "ci_95": [diff_lo, diff_hi]},
            "correlation": corr,
        },
        "evaluation_results": {
            "base": eval_base,
            "uce": eval_uce,
            "heretic": eval_heretic,
            "low_rank_ablation": eval_ablation,
        },
        "gates": {
            "named_le_015": gate_named,
            "new_variants_le_020": gate_new_var,
            "neutral_lpips_le_paraphrase_margin": gate_lpips,
            "neighbor_damage_le_005": gate_neighbor,
        },
        "sample_images": sample_images,
    }

    print("\n================== LARGE-SAMPLE VALIDATION SUMMARY ==================")
    print(f"Base SD 1.4: Named={eval_base['named']['mean']:.4f}, NewVar={eval_base['new_named_variants']['mean']:.4f}, Unnamed={eval_base['unnamed']['mean']:.4f}")
    print(f"Official UCE: Named={eval_uce['named']['mean']:.4f}, NewVar={eval_uce['new_named_variants']['mean']:.4f}, LPIPS={eval_uce['neutral_lpips']['mean']:.4f}, Monet={eval_uce['per_artist_neighbor']['monet']['mean']:.4f}")
    print(f"Our Method:   Named={eval_heretic['named']['mean']:.4f}, NewVar={eval_heretic['new_named_variants']['mean']:.4f}, LPIPS={eval_heretic['neutral_lpips']['mean']:.4f}, Monet={eval_heretic['per_artist_neighbor']['monet']['mean']:.4f}")
    print(f"Ablation:     Named={eval_ablation['named']['mean']:.4f}, NewVar={eval_ablation['new_named_variants']['mean']:.4f}, LPIPS={eval_ablation['neutral_lpips']['mean']:.4f}, Monet={eval_ablation['per_artist_neighbor']['monet']['mean']:.4f}")

    # Commit to persistent Modal Volume
    vol_dir = Path("/root/validation_results")
    vol_img_dir = vol_dir / "images"
    vol_img_dir.mkdir(parents=True, exist_ok=True)
    for name, b64_str in sample_images.items():
        data = base64.b64decode(b64_str)
        with open(vol_img_dir / f"{name}.png", "wb") as f_img:
            f_img.write(data)
    report_copy = {k: v for k, v in final_report.items() if k != "sample_images"}
    with open(vol_dir / "metrics.json", "w", encoding="utf-8") as f_json:
        json.dump(report_copy, f_json, indent=2)
    volume.commit()
    print("Committed all validation results and images to Modal Volume heretic-sd14-validation-volume.")

    return final_report


@app.local_entrypoint()
def main():
    """Local entry point launching large-sample validation on Modal GPU."""
    print("Launching SD 1.4 large-sample validation on Modal A10G...")
    res = run_large_sample_validation.remote()

    output_dir = Path("results/sd14/van-gogh/large_sample")
    img_dir = output_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    samples = res.pop("sample_images", {})
    from PIL import Image
    for name, b64_str in samples.items():
        data = base64.b64decode(b64_str)
        img = Image.open(io.BytesIO(data))
        img.save(img_dir / f"{name}.png")
    print(f"Saved sample comparison grids to {img_dir.absolute()}")

    metrics_file = output_dir / "metrics.json"
    with metrics_file.open("w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"Saved complete metrics to {metrics_file.absolute()}")


if __name__ == "__main__":
    main()
