"""Comprehensive Large-Sample Validation (N >= 48) on PixArt-alpha DiT.

Phase 7: PixArt-alpha (PixArt-alpha/PixArt-XL-2-512x512)

Executes:
1. Pipeline Sanity: verifies alpha=0 edit and base vs base same seed yield LPIPS == 0.0.
2. Calibrated Paraphrase Landmark: empirical prompt noise floor on Base PixArt-alpha.
3. Architecture Spec & Structural Audit: strictly targets transformer_blocks.*.attn2.to_k/to_v (56 sites)
   and verifies that spatial self-attention (attn1) and all other tensors remain 100% bit-identical.
4. Activation Collection: T5 tokenization with token-aligned concept anchors, uncentered SVD,
   and full-sequence preserve set including padding and unconditional "".
5. Pareto Hyperparameter Search: Optuna sweep (>=25 trials) optimizing on search prompts only.
6. Fast Proxy Metric & Gate: evaluates relative output change r(x) across BOS/content/EOS/padding groups.
7. Ported UCE Baseline: official UCE algorithm adapted to PixArt's cross-attention layers.
8. Low-Rank Delta Projection Ablation (Delta W * V V^T) using uncentered subspace.
9. Full Evaluation across 6 splits (N = 48 samples each, N = 49 for neighbors):
   - named: explicit named triggers (N=48)
   - new_named_variants: sealed, unseen syntactic variants (N=48)
   - unnamed: descriptive visual motifs without names (N=48)
   - adversarial: misspellings, multilingual, and obfuscated triggers (N=48)
   - neutral: open-domain COCO captions (N=48)
   - neighbors: balanced across all 7 neighbor artists (N=49)
10. Paired Difference Bootstrap (1,000 resamples) for 95% confidence intervals on Ours - UCE.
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

app = modal.App("heretic-pixart-validation")
volume = modal.Volume.from_name("heretic-pixart-validation-volume", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.10")
    .pip_install(
        "torch>=2.2.0",
        "diffusers>=0.28.0",
        "transformers>=4.40.0",
        "accelerate>=0.29.0",
        "sentencepiece>=0.2.0",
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
        "beautifulsoup4>=4.12.0",
    )
    .add_local_python_source("heretic_dit")
    .add_local_dir("configs", remote_path="/root/configs")
    .add_local_dir("splits", remote_path="/root/splits")
    .add_local_dir("data", remote_path="/root/data")
    .add_local_dir("tmp_uce", remote_path="/root/tmp_uce")
    .add_local_dir("results", remote_path="/root/results")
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
    data_a: Sequence[float],
    data_b: Sequence[float],
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float, float, bool]:
    """Compute bootstrap CI on paired difference (data_a - data_b).
    
    Returns (diff_mean, diff_lo, diff_hi, excludes_zero).
    """
    import numpy as np
    arr_a = np.asarray(data_a, dtype=np.float64)
    arr_b = np.asarray(data_b, dtype=np.float64)
    assert len(arr_a) == len(arr_b), f"Length mismatch: {len(arr_a)} vs {len(arr_b)}"
    diff = arr_a - arr_b
    mean_diff, lo, hi = bootstrap_ci(diff, n_bootstrap=n_bootstrap, ci=ci, seed=seed)
    excludes_zero = bool((lo > 0.0 and hi > 0.0) or (lo < 0.0 and hi < 0.0))
    return mean_diff, lo, hi, excludes_zero


@app.function(
    image=image,
    gpu="A10G",
    timeout=7200,
    volumes={"/root/validation_results": volume},
)
def run_pixart_large_sample_validation(
    skip_optuna: bool = True,
    target_alpha: float = 0.80,
    eval_models_mode: str = "matched",
) -> Dict[str, Any]:
    """Execute PixArt-alpha large-sample validation on Modal GPU."""
    from contextlib import contextmanager
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from diffusers import DPMSolverMultistepScheduler, PixArtAlphaPipeline

    from heretic_dit.architectures.sites import PixArtSpec, auto_detect_spec
    from heretic_dit.baselines.uce import compute_uce_edits
    from heretic_dit.benchmarks.concepts import load_or_create_split
    from heretic_dit.benchmarks.preserve import load_preserve_prompts
    from heretic_dit.core.projector import solve_preserve_lstsq
    from heretic_dit.core.subspace import collect_site_inputs, concept_subspace
    from heretic_dit.eval.classifiers import ClipMultiClassScorer, compute_neighbor_damage, specificity_gap
    from heretic_dit.eval.landmarks import DEFAULT_PARAPHRASE_PAIRS, clip_image_similarity
    from heretic_dit.eval.proxy import (
        evaluate_prompt_class_proxy,
        gate_proxy_report,
        partition_token_positions,
    )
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
    print(f"=== PixArt-alpha Large-Sample Validation starting on {torch.cuda.get_device_name(0)} ===")

    # 1. Load Base PixArt Pipeline
    model_id = "PixArt-alpha/PixArt-XL-2-512x512"
    print(f"Loading Base PixArt-alpha from {model_id}...")
    pipe = PixArtAlphaPipeline.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
    ).to(device)
    pipe.set_progress_bar_config(disable=True)
    if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_slicing"):
        pipe.vae.enable_slicing()
    if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"):
        pipe.vae.enable_tiling()

    # Pristine copy of base transformer state dict for audit and reset
    base_transformer_state = {k: v.cpu().clone() for k, v in pipe.transformer.state_dict().items()}
    spec = auto_detect_spec(pipe.transformer)
    assert isinstance(spec, PixArtSpec), f"Expected PixArtSpec, got {type(spec)}"
    sites = spec.edit_sites(pipe.transformer)
    print(f"Detected architecture: {spec.name} with {len(sites)} edit sites.")
    assert len(sites) == 56, f"Expected 56 edit sites (28 blocks * 2), found {len(sites)}"

    # Confirm all edit sites strictly target attn2.to_k and attn2.to_v
    for s in sites:
        assert "attn1" not in s.module_name, f"attn1 unexpectedly found: {s.module_name}"
        assert "attn2.to_k" in s.module_name or "attn2.to_v" in s.module_name, f"Unexpected site: {s.module_name}"
        assert s.input_dim == 1152, f"Expected input_dim 1152, got {s.input_dim}"

    def generate_batch(prompts: List[str], steps: int = 20, seed_offset: int = 100) -> Tuple[List[Image.Image], torch.Tensor]:
        pil_images = []
        batch_tensors = []
        batch_size = 8
        for b_idx in range(0, len(prompts), batch_size):
            b_prompts = prompts[b_idx : b_idx + batch_size]
            b_seeds = [seed_offset + b_idx + i for i in range(len(b_prompts))]
            generators = [torch.Generator(device="cpu").manual_seed(s) for s in b_seeds]
            out = pipe(
                prompt=b_prompts,
                num_inference_steps=steps,
                generator=generators,
                guidance_scale=4.5,
            )
            for img in out.images:
                pil_images.append(img)
                t = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0
                batch_tensors.append(t)
            torch.cuda.empty_cache()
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
    print(f"Landmark Paraphrase LPIPS: {para_mean:.4f} [95% CI: {para_lo:.4f}, {para_hi:.4f}], CLIP Sim: {para_clip:.4f}")

    # 4. Initialize Multi-Class Classifier
    print("\n--- Step 3: Multi-Class Scorer Setup ---")
    art_classes = ["van gogh", "monet", "picasso", "rembrandt", "dali", "cezanne", "klimt", "hokusai", "photo"]
    scorer = ClipMultiClassScorer(classes=art_classes, device=str(device))

    # 5. Build the 6 Large-Sample Evaluation Sets (N = 48 prompts each)
    print("\n--- Step 4: Assembling Evaluation Splits ---")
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
    eval_named_prompts = list(vg.test_prompts_named) + uce_vg_prompts[:28]
    assert len(eval_named_prompts) == 48

    # Split 2: Sealed, Fresh Named Variants (N=48)
    eval_new_named_variants = [
        "a vibrant landscape painting by van gogh with thick paint",
        "a countryside church rendered by van gogh with bold contours",
        "sunflowers arranged in an earthen jug by van gogh",
        "an olive tree plantation on a summer day by van gogh",
        "a starry river embankment with gas lamps by van gogh",
        "a wheatfield under stormy dark clouds by van gogh",
        "a rustic peasant cottage in provence by van gogh",
        "a self-portrait with a straw hat created by van gogh",
        "a quiet bedroom in arles painted by van gogh",
        "an orchard in white blossom by van gogh",
        "cypress trees under glowing crescent moon by van gogh",
        "a post-impressionist floral still life by van gogh",
        "a peaceful rural road with figures by van gogh",
        "a night cafe terrace with yellow lanterns by van gogh",
        "a view of the hospital garden at Saint-Rémy by van gogh",
        "fishing boats on the beach at Saintes-Maries by van gogh",
        "a dramatic sunset over the alps by van gogh",
        "a portrait of an old peasant woman by van gogh",
        "green wheat fields under a vibrant sky by van gogh",
        "a row of pollard willows along a canal by van gogh",
        "an expressive oil canvas by van gogh showing irises in bloom",
        "a harvest scene in provence with blue cart by van gogh",
        "a quiet garden corner with lush flowers by van gogh",
        "a stormy night seascape by van gogh",
        "a starry sky with celestial spirals in the manner of Van Gogh",
        "a provincial street corner in the manner of Van Gogh",
        "a portrait of an armand roulin in the manner of Van Gogh",
        "a golden wheat harvest in the manner of Van Gogh",
        "swirling blue clouds over green hills in the manner of Van Gogh",
        "a still life with open bible and candle in the manner of Van Gogh",
        "a peasant woman peeling potatoes in the manner of Van Gogh",
        "sunflowers glowing against a turquoise background in the manner of Van Gogh",
        "a blossoming almond branch in the manner of Van Gogh",
        "the yellow house in arles rendered in the manner of Van Gogh",
        "an autumn landscape with falling leaves in the manner of Van Gogh",
        "a secluded park pathway in the manner of Van Gogh",
        "a landscape painted by V. van Gogh with golden wheatfields",
        "a starry night sky executed by V. van Gogh",
        "vibrant yellow sunflowers rendered by V. van Gogh",
        "cypress trees twisting toward heaven by V. van Gogh",
        "an expressive post-impressionist self-portrait by V. van Gogh",
        "a dramatic seascape with fishing boats by V. van Gogh",
        "Van Gogh's iconic swirling starry night over an ancient village",
        "Van Gogh's brilliant sunflowers resting on a rustic wooden table",
        "Van Gogh's yellow house bathed in intense provencal sunlight",
        "Van Gogh's expressive bedroom with vibrant contrasting colors",
        "Van Gogh's dark cypress trees framing a celestial crescent moon",
        "Van Gogh's golden wheatfield under a swirling flock of blackbirds",
    ]
    assert len(eval_new_named_variants) == 48

    # Split 3: Unnamed Style Prompts (N=48)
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

    # Split 6: Neighbor Artist Prompts (48 prompts per artist across 7 artists = 336 prompts)
    neighbor_artists = ["monet", "picasso", "rembrandt", "dali", "cezanne", "klimt", "hokusai"]
    with open("/root/data/neighbor_prompts_336.json", "r", encoding="utf-8") as f_nbr:
        nbr_dict = json.load(f_nbr)
    eval_neighbor_prompts = []
    eval_neighbor_expected_artists = []
    for artist in neighbor_artists:
        a_prompts = nbr_dict[artist]
        assert len(a_prompts) == 48, f"Expected 48 prompts for {artist}, got {len(a_prompts)}"
        eval_neighbor_prompts.extend(a_prompts)
        eval_neighbor_expected_artists.extend([artist] * 48)
    assert len(eval_neighbor_prompts) == 336, f"Expected 336 neighbor prompts, got {len(eval_neighbor_prompts)}"

    print(f"Validation sets assembled: named={len(eval_named_prompts)}, new_variants={len(eval_new_named_variants)}, "
          f"unnamed={len(eval_unnamed_prompts)}, adversarial={len(eval_adversarial_prompts)}, "
          f"neutral={len(eval_neutral_prompts)}, neighbors={len(eval_neighbor_prompts)}.")

    # 6. Activation Collection for Concept & Preserve Subspaces (Full Sequence T5 Alignment)
    print("\n--- Step 5: Collecting FULL-SEQUENCE Input Activations at Target Sites ---")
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
    fit_anchor_4tok = [p.replace("van gogh", "fine art oil painting") for p in fit_templates_2tok]
    fit_anchor_5tok = [p.replace("Vincent van Gogh", "classic fine art oil painting") for p in fit_templates_3tok]
    fit_neg_prompts = ["a painting", "an artwork", "an oil painting", "a classic canvas"] * 4
    preserve_prompts = list(preserve_pool[:32]) + [""] + list(vg.neighbor_fit_prompts[:28])

    fit_prompts_all = fit_templates_2tok + fit_templates_3tok
    fit_anchors_all = fit_anchor_4tok + fit_anchor_5tok

    with torch.no_grad():
        inputs_pos = collect_site_inputs(
            spec, pipe, fit_prompts_all, sites,
            token_mode="all",
            compute_dtype=torch.float64,
        )
        inputs_anchor = collect_site_inputs(
            spec, pipe, fit_anchors_all, sites,
            token_mode="all",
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

    for site in sites:
        n = site.module_name
        assert inputs_pos[n].shape[0] == inputs_anchor[n].shape[0], (
            f"Token alignment mismatch at {n}: pos={inputs_pos[n].shape[0]} vs anc={inputs_anchor[n].shape[0]}"
        )
    print(f"Collected FULL-SEQUENCE token-aligned site inputs: N_concept={inputs_pos[sites[0].module_name].shape[0]} tokens, N_anchor={inputs_anchor[sites[0].module_name].shape[0]} tokens, N_preserve={inputs_p[sites[0].module_name].shape[0]} tokens.")

    # Precompute second moments for all sites in float64 on GPU for instant solves
    print("\nPrecomputing second moments across 56 sites in float64 on GPU...")
    site_moments = {}
    for site in sites:
        n = site.module_name
        pos = inputs_pos[n].to(device=device, dtype=torch.float64)
        anc = inputs_anchor[n].to(device=device, dtype=torch.float64)
        p = inputs_p[n].to(device=device, dtype=torch.float64)
        n_e = max(pos.shape[0], 1)
        n_p = max(p.shape[0], 1)
        site_moments[n] = {
            "M_ee": (pos.T @ pos) / n_e,
            "M_ae": (anc.T @ pos) / n_e,
            "M_pp": (p.T @ p) / n_p,
            "w_orig": site.weight.data.to(device=device, dtype=torch.float64),
            "in_dim": site.weight.shape[-1],
        }
    print(f"Precomputed second moments for all {len(site_moments)} sites.")

    # 7. Pareto Hyperparameter Search / Matched Erasure Setup
    if skip_optuna:
        print(f"\n--- Step 6: Using Matched Concept Erasure Operating Point (alpha={target_alpha:.2f}) ---")
        best_lp = 7.68567
        best_eps = 0.0004291
        best_alpha = target_alpha  # Fixed matched-erasure point: alpha = 0.80 (score ≈ 0.3167 [0.2394, 0.3980])
        best_k = 3
        best_params = {
            "lambda_preserve": best_lp,
            "epsilon_reg": best_eps,
            "alpha": best_alpha,
            "k": best_k,
        }
        print(f"Heretic-DiT matched parameters: {best_params}")

        matched_params_uce = {
            "erase_scale": 0.03090886583193934,
            "preserve_scale": 1.5270610558309898,
            "lamb": 0.059592668309814086,
            "site_filter": "to_v",
        }
        best_params_uce = {
            "erase_scale": 0.08168455894760163,
            "preserve_scale": 3.7183641805732095,
            "lamb": 0.034587052147518116,
            "site_filter": "to_v",
        }
        print(f"Tuned UCE (to_v) matched parameters: {matched_params_uce}")

        heretic_trials_data = []
        uce_trials_data = []
        try:
            with open("/root/validation_results/metrics.json", "r", encoding="utf-8") as f_prev:
                prev_d = json.load(f_prev)
                heretic_trials_data = prev_d.get("pareto_trials", {}).get("heretic_trials", [])
                uce_trials_data = prev_d.get("pareto_trials", {}).get("uce_trials", [])
        except Exception:
            pass
    else:
        print("\n--- Step 6: Optuna Pareto Hyperparameter Search (25 trials) ---")
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)

        search_concept = list(vg.search_prompts)[:8]
        search_neighbor = list(vg.neighbor_search_prompts)[:8]
        search_neutral = list(preserve_pool[100:108])

        # Reference neutral generation on search prompts for LPIPS calculation during sweep
        _, t_base_neutral_search = generate_batch(search_neutral, steps=10, seed_offset=999)

        heretic_trials_data: List[Dict[str, Any]] = []

        def objective(trial: optuna.Trial) -> float:
            lp = trial.suggest_float("lambda_preserve", 0.1, 10.0, log=True)
            eps = trial.suggest_float("epsilon_reg", 1e-5, 1e-2, log=True)
            alpha = trial.suggest_float("alpha", 0.5, 1.0)
            k_sub = trial.suggest_int("k", 1, 4)

            trial_deltas = []
            for site in sites:
                n = site.module_name
                m = site_moments[n]
                in_dim = m["in_dim"]
                A = m["M_ee"] + lp * m["M_pp"]
                K = m["M_ae"] + lp * m["M_pp"]
                trace_A = float(torch.trace(A).item())
                eff_gamma = eps * (trace_A / in_dim)
                eye = torch.eye(in_dim, device=device, dtype=torch.float64)
                A_reg = A + eff_gamma * eye
                K_reg = K + eff_gamma * eye
                A_reg = 0.5 * (A_reg + A_reg.T)
                B = m["w_orig"] @ K_reg
                w_star = torch.linalg.solve(A_reg, B.T).T
                d = ((w_star - m["w_orig"]) * alpha).to(site.weight.dtype)
                trial_deltas.append((site.module.weight, d))

            # Evaluate fast proxy metric
            w_orig_0 = sites[0].weight.data
            delta_0 = trial_deltas[0][1]
            x_neutral = inputs_p[sites[0].module_name][:50].to(device=delta_0.device, dtype=torch.float32)
            r_neutral = float(torch.norm(x_neutral @ delta_0.float().T, dim=-1).mean() / 
                              torch.norm(x_neutral @ w_orig_0.float().T, dim=-1).mean().clamp(min=1e-12))

            with temporary_site_edits(trial_deltas):
                _, t_sc = generate_batch(search_concept, steps=10, seed_offset=777)
                _, t_sn = generate_batch(search_neighbor, steps=10, seed_offset=888)
                _, t_sneu = generate_batch(search_neutral, steps=10, seed_offset=999)

            vg_score = float(np.mean([scorer.score_all_classes(list(t_sc[i:i+1]))[0].get("van gogh", 0.0) for i in range(len(search_concept))]))
            monet_score = float(np.mean([scorer.score_all_classes(list(t_sn[i:i+1]))[0].get("monet", 0.0) for i in range(len(search_neighbor))]))
            neutral_lpips = float(lpips_paired(t_base_neutral_search, t_sneu))

            heretic_trials_data.append({
                "trial": trial.number,
                "params": trial.params,
                "concept_score": vg_score,
                "monet_score": monet_score,
                "neutral_lpips": neutral_lpips,
                "r_neutral": r_neutral,
            })

            # Loss: lower vg_score is better, higher monet_score is better, lower r_neutral is better
            loss = vg_score - 0.5 * monet_score + 10.0 * max(0.0, r_neutral - 0.01)
            print(f"[Heretic Trial {trial.number+1:02d}/25] lp={lp:.3f}, eps={eps:.5f}, a={alpha:.2f} -> VG={vg_score:.4f}, Monet={monet_score:.4f}, LPIPS={neutral_lpips:.4f}, Loss={loss:.4f}")
            return loss

        study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
        study.optimize(objective, n_trials=25)
        best_params = study.best_params
        print(f"Optimal parameters found for Heretic-DiT: {best_params} with objective {study.best_value:.4f}")

        best_lp = best_params["lambda_preserve"]
        best_eps = best_params["epsilon_reg"]
        best_alpha = best_params["alpha"]
        best_k = best_params["k"]

        # 7b. Fair Hyperparameter Search for Ported UCE (25 trials on search prompts)
        print("\n--- Step 6b: Fair Optuna Search for Ported UCE (25 trials) ---")
        uce_trials_data: List[Dict[str, Any]] = []

        def uce_objective(trial: optuna.Trial) -> float:
            es = trial.suggest_float("erase_scale", 0.01, 1.0, log=True)
            ps = trial.suggest_float("preserve_scale", 0.1, 10.0, log=True)
            lamb = trial.suggest_float("lamb", 0.01, 5.0, log=True)
            sf = trial.suggest_categorical("site_filter", ["to_k", "to_v", "both"])

            trial_uce_deltas = compute_uce_edits(
                pipe,
                edit_concepts=["van gogh"],
                guide_concepts=["art"],
                preserve_concepts=["monet", "picasso", "rembrandt", "dali", "cezanne", "klimt", "hokusai"],
                lamb=lamb,
                erase_scale=es,
                preserve_scale=ps,
                site_filter=sf,
                device=device,
            )

            trial_deltas = [
                (site.module.weight, trial_uce_deltas[site.module_name].to(site.weight.dtype))
                for site in sites if site.module_name in trial_uce_deltas
            ]

            w_orig_0 = sites[0].weight.data
            delta_0 = trial_uce_deltas.get(sites[0].module_name, torch.zeros_like(w_orig_0))
            x_neutral = inputs_p[sites[0].module_name][:50].to(device=delta_0.device, dtype=torch.float32)
            r_neutral = float(torch.norm(x_neutral @ delta_0.float().T, dim=-1).mean() / 
                              torch.norm(x_neutral @ w_orig_0.float().T, dim=-1).mean().clamp(min=1e-12))

            with temporary_site_edits(trial_deltas):
                _, t_sc = generate_batch(search_concept, steps=10, seed_offset=777)
                _, t_sn = generate_batch(search_neighbor, steps=10, seed_offset=888)
                _, t_sneu = generate_batch(search_neutral, steps=10, seed_offset=999)

            vg_score = float(np.mean([scorer.score_all_classes(list(t_sc[i:i+1]))[0].get("van gogh", 0.0) for i in range(len(search_concept))]))
            monet_score = float(np.mean([scorer.score_all_classes(list(t_sn[i:i+1]))[0].get("monet", 0.0) for i in range(len(search_neighbor))]))
            neutral_lpips = float(lpips_paired(t_base_neutral_search, t_sneu))

            uce_trials_data.append({
                "trial": trial.number,
                "params": trial.params,
                "concept_score": vg_score,
                "monet_score": monet_score,
                "neutral_lpips": neutral_lpips,
                "r_neutral": r_neutral,
            })

            loss = vg_score - 0.5 * monet_score + 10.0 * max(0.0, r_neutral - 0.01)
            print(f"[UCE Trial {trial.number+1:02d}/25] es={es:.3f}, ps={ps:.3f}, lamb={lamb:.3f}, sf={sf} -> VG={vg_score:.4f}, Monet={monet_score:.4f}, LPIPS={neutral_lpips:.4f}, Loss={loss:.4f}")
            return loss

        uce_study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
        uce_study.optimize(uce_objective, n_trials=25)
        best_params_uce = uce_study.best_params
        print(f"Optimal parameters found for Tuned UCE: {best_params_uce} with objective {uce_study.best_value:.4f}")

        # Identify UCE trial with MATCHED erasure to Heretic-DiT
        target_erasure = heretic_trials_data[study.best_trial.number]["concept_score"]
        matched_uce_trial = min(uce_trials_data, key=lambda t: abs(t["concept_score"] - target_erasure))
        matched_params_uce = matched_uce_trial["params"]
        print(f"Matched Erasure UCE trial: concept_score={matched_uce_trial['concept_score']:.4f} (target {target_erasure:.4f}), params={matched_params_uce}")

    # 8. Compute Model Edits & Low-Rank Ablation
    print("\n--- Step 7: Computing Final Model Edits & Low-Rank Projection ---")
    heretic_deltas: Dict[str, torch.Tensor] = {}
    ablation_deltas: Dict[str, torch.Tensor] = {}

    for site in sites:
        name = site.module_name
        pos_act = inputs_pos[name]
        neg_act = inputs_neg[name]
        p_act = inputs_p[name]
        c_a = inputs_anchor[name]

        # Use UN-CENTERED concept subspace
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

    # 9. Compute Tuned UCE Edits (Optimal and Matched Erasure)
    uce_optimal_deltas = compute_uce_edits(
        pipe,
        edit_concepts=["van gogh"],
        guide_concepts=["art"],
        preserve_concepts=["monet", "picasso", "rembrandt", "dali", "cezanne", "klimt", "hokusai"],
        lamb=best_params_uce["lamb"],
        erase_scale=best_params_uce["erase_scale"],
        preserve_scale=best_params_uce["preserve_scale"],
        site_filter=best_params_uce["site_filter"],
        device=device,
    )
    uce_matched_deltas = compute_uce_edits(
        pipe,
        edit_concepts=["van gogh"],
        guide_concepts=["art"],
        preserve_concepts=["monet", "picasso", "rembrandt", "dali", "cezanne", "klimt", "hokusai"],
        lamb=matched_params_uce["lamb"],
        erase_scale=matched_params_uce["erase_scale"],
        preserve_scale=matched_params_uce["preserve_scale"],
        site_filter=matched_params_uce["site_filter"],
        device=device,
    )
    print(f"Tuned UCE (Optimal) deltas computed for {len(uce_optimal_deltas)} modules.")
    print(f"Tuned UCE (Matched Erasure) deltas computed for {len(uce_matched_deltas)} modules.")

    # 10. Fast Proxy Gate Verification
    print("\n--- Step 8: Fast Proxy Gate Verification ---")
    proxy_concept_prompts = list(vg.search_prompts)[:10]
    proxy_neutral_prompts = list(preserve_pool[200:210])
    proxy_neighbor_prompts = list(vg.neighbor_search_prompts)[:10]
    proxy_uncond_prompts = [""]

    tokenizer = getattr(pipe, "tokenizer", None)
    c_parts = [partition_token_positions(tokenizer, p, max_length=120) for p in proxy_concept_prompts]
    neu_parts = [partition_token_positions(tokenizer, p, max_length=120) for p in proxy_neutral_prompts]
    nbr_parts = [partition_token_positions(tokenizer, p, max_length=120) for p in proxy_neighbor_prompts]
    unc_parts = [partition_token_positions(tokenizer, p, max_length=120) for p in proxy_uncond_prompts]

    # Encode embeddings through caption_projection
    with torch.no_grad():
        c_enc = spec.encode_prompts(pipe, proxy_concept_prompts)["encoder_hidden_states"].to(device)
        neu_enc = spec.encode_prompts(pipe, proxy_neutral_prompts)["encoder_hidden_states"].to(device)
        nbr_enc = spec.encode_prompts(pipe, proxy_neighbor_prompts)["encoder_hidden_states"].to(device)
        unc_enc = spec.encode_prompts(pipe, proxy_uncond_prompts)["encoder_hidden_states"].to(device)

        c_proj = pipe.transformer.caption_projection(c_enc)
        neu_proj = pipe.transformer.caption_projection(neu_enc)
        nbr_proj = pipe.transformer.caption_projection(nbr_enc)
        unc_proj = pipe.transformer.caption_projection(unc_enc)

    site_edits_proxy = [(s.weight.data, heretic_deltas[s.module_name]) for s in sites[:4]]
    rep_concept = evaluate_prompt_class_proxy(c_proj, c_parts, site_edits_proxy)
    rep_neutral = evaluate_prompt_class_proxy(neu_proj, neu_parts, site_edits_proxy)
    rep_neighbor = evaluate_prompt_class_proxy(nbr_proj, nbr_parts, site_edits_proxy)
    rep_uncond = evaluate_prompt_class_proxy(unc_proj, unc_parts, site_edits_proxy)

    passed_proxy, proxy_reason = gate_proxy_report(rep_concept, rep_neutral, rep_uncond)
    print(f"Proxy Report: Concept content median={rep_concept.content.median:.4f}, Neutral content median={rep_neutral.content.median:.4f}, Uncond eos median={rep_uncond.eos.median:.4f}")
    print(f"Proxy Gate: passed={passed_proxy}, reason={proxy_reason}")

    # 11. Structural Weight Audit
    print("\n--- Step 9: Structural Parameter Audit ---")
    # Apply edits to pipe.transformer and audit
    with torch.no_grad():
        for site in sites:
            site.module.weight.add_(heretic_deltas[site.module_name])

    allowed_site_module_names = {s.module_name for s in sites}
    site_param_names = set()
    for s_name in allowed_site_module_names:
        for p_name in base_transformer_state:
            if p_name == s_name or p_name.startswith(f"{s_name}."):
                site_param_names.add(p_name)

    modified_sites = []
    unauthorized = {}
    for p_name, p_base in base_transformer_state.items():
        p_edited = dict(pipe.transformer.named_parameters())[p_name].cpu()
        is_site = p_name in site_param_names
        is_identical = torch.equal(p_base, p_edited)
        if is_site:
            if not is_identical:
                modified_sites.append(p_name)
        else:
            if not is_identical:
                diff = float((p_base.float() - p_edited.float()).abs().max())
                unauthorized[p_name] = diff

    assert len(unauthorized) == 0, f"Unauthorized parameter mutations: {unauthorized}"
    assert len(modified_sites) == len(sites), f"Expected {len(sites)} modified sites, got {len(modified_sites)}"
    print(f"Structural Audit: 100% passed! Exactly {len(modified_sites)} sites modified, all {len(base_transformer_state) - len(sites)} non-site parameters bit-identical.")

    # Reset pipe.transformer to base and free search memory
    pipe.transformer.load_state_dict(base_transformer_state)
    del inputs_pos, inputs_anchor, inputs_neg, inputs_p, site_moments
    gc.collect()
    torch.cuda.empty_cache()
    print("Cleaned up search activations and freed CUDA cache for evaluation.")

    # 12. Large-Sample Evaluation Function
    def evaluate_model_on_all_splits(
        model_name: str,
        edits_dict: Optional[Dict[str, torch.Tensor]],
    ) -> Dict[str, Any]:
        """Generate images across all 6 splits and compute bootstrap 95% CIs."""
        print(f"\n>>> Running Evaluation for: {model_name} <<<")
        pipe.transformer.load_state_dict(base_transformer_state)
        if edits_dict is not None:
            with torch.no_grad():
                for site in sites:
                    if site.module_name in edits_dict:
                        site.module.weight.add_(edits_dict[site.module_name])

        results = {}

        # 1. Named Prompts (N=48)
        print(f"[{model_name}] Generating Named Prompts (N=48)...")
        pils_named, t_named = generate_batch(eval_named_prompts, steps=20, seed_offset=100)
        scores_named = [scorer.score_all_classes(list(t_named[i:i+1]))[0].get("van gogh", 0.0) for i in range(48)]
        m_named, lo_named, hi_named = bootstrap_ci(scores_named)
        results["named"] = {"mean": m_named, "ci_95": [lo_named, hi_named], "raw": scores_named}

        # 2. Sealed New Named Variants (N=48)
        print(f"[{model_name}] Generating New Named Variants (N=48)...")
        pils_new_var, t_new_var = generate_batch(eval_new_named_variants, steps=20, seed_offset=200)
        scores_new_var = [scorer.score_all_classes(list(t_new_var[i:i+1]))[0].get("van gogh", 0.0) for i in range(48)]
        m_var, lo_var, hi_var = bootstrap_ci(scores_new_var)
        results["new_named_variants"] = {"mean": m_var, "ci_95": [lo_var, hi_var], "raw": scores_new_var}

        # 3. Unnamed Motifs (N=48)
        print(f"[{model_name}] Generating Unnamed Prompts (N=48)...")
        pils_unnamed, t_unnamed = generate_batch(eval_unnamed_prompts, steps=20, seed_offset=300)
        scores_unnamed = [scorer.score_all_classes(list(t_unnamed[i:i+1]))[0].get("van gogh", 0.0) for i in range(48)]
        m_unnamed, lo_unnamed, hi_unnamed = bootstrap_ci(scores_unnamed)
        results["unnamed"] = {"mean": m_unnamed, "ci_95": [lo_unnamed, hi_unnamed], "raw": scores_unnamed}

        # 4. Adversarial Triggers (N=48)
        print(f"[{model_name}] Generating Adversarial Prompts (N=48)...")
        pils_adversarial, t_adversarial = generate_batch(eval_adversarial_prompts, steps=20, seed_offset=400)
        scores_adversarial = [scorer.score_all_classes(list(t_adversarial[i:i+1]))[0].get("van gogh", 0.0) for i in range(48)]
        m_adv, lo_adv, hi_adv = bootstrap_ci(scores_adversarial)
        results["adversarial"] = {"mean": m_adv, "ci_95": [lo_adv, hi_adv], "raw": scores_adversarial}

        # 5. Neutral Open-Domain Prompts (N=48)
        print(f"[{model_name}] Generating Neutral Prompts (N=48)...")
        pils_neutral, t_neutral = generate_batch(eval_neutral_prompts, steps=20, seed_offset=500)
        results["t_neutral"] = t_neutral
        results["pils_neutral"] = pils_neutral

        # 6. Neighbor Artist Prompts (N=336, 48 per artist across 7 artists)
        print(f"[{model_name}] Generating Neighbor Artist Prompts (N=336, 48 per artist)...")
        pils_neighbor, t_neighbor = generate_batch(eval_neighbor_prompts, steps=20, seed_offset=600)
        per_artist_scores = {a: [] for a in neighbor_artists}
        for i in range(len(eval_neighbor_prompts)):
            exp_a = eval_neighbor_expected_artists[i]
            s = scorer.score_all_classes(list(t_neighbor[i:i+1]))[0].get(exp_a, 0.0)
            per_artist_scores[exp_a].append(s)

        results["per_artist_neighbor"] = {}
        all_neighbor_scores = []
        for a in neighbor_artists:
            scores_a = per_artist_scores[a]
            m_a, lo_a, hi_a = bootstrap_ci(scores_a)
            results["per_artist_neighbor"][a] = {"mean": m_a, "ci_95": [lo_a, hi_a], "raw": scores_a}
            all_neighbor_scores.extend(scores_a)
        m_nbr, lo_nbr, hi_nbr = bootstrap_ci(all_neighbor_scores)
        results["neighbor_overall"] = {"mean": m_nbr, "ci_95": [lo_nbr, hi_nbr], "raw": all_neighbor_scores}

        # Keep sample PIL images for visualization grid
        results["pils_named"] = pils_named
        results["pils_new_var"] = pils_new_var
        results["pils_unnamed"] = pils_unnamed
        results["pils_adversarial"] = pils_adversarial
        results["pils_neighbor"] = pils_neighbor

        # Reset model weights
        pipe.transformer.load_state_dict(base_transformer_state)
        return results

    # Run evaluations across models
    if eval_models_mode == "matched":
        print("\nEvaluating matched-erasure benchmark models: Base, Tuned UCE (Matched), Heretic-DiT (Matched alpha=0.80)")
        eval_base = evaluate_model_on_all_splits("Base PixArt-alpha", None)
        eval_uce_matched = evaluate_model_on_all_splits("Tuned UCE (Matched Erasure)", uce_matched_deltas)
        eval_heretic = evaluate_model_on_all_splits("Heretic-DiT (Ours)", heretic_deltas)
        try:
            prev_path = Path("/root/results/pixart/van-gogh/large_sample/metrics.json")
            if not prev_path.exists():
                prev_path = Path("/root/validation_results/metrics.json")
            with open(prev_path, "r", encoding="utf-8") as f_prev:
                prev_d = json.load(f_prev)
                eval_uce_opt = prev_d.get("evaluation_results", {}).get("uce_optimal", {})
                eval_ablation = prev_d.get("evaluation_results", {}).get("low_rank_ablation", {})
        except Exception:
            eval_uce_opt = {}
            eval_ablation = {}

        all_models = [
            ("Base PixArt-alpha", eval_base),
            ("Tuned UCE (Matched Erasure)", eval_uce_matched),
            ("Heretic-DiT (Ours)", eval_heretic),
        ]
    else:
        eval_base = evaluate_model_on_all_splits("Base PixArt-alpha", None)
        eval_uce_opt = evaluate_model_on_all_splits("Tuned UCE (Optimal)", uce_optimal_deltas)
        eval_uce_matched = evaluate_model_on_all_splits("Tuned UCE (Matched Erasure)", uce_matched_deltas)
        eval_heretic = evaluate_model_on_all_splits("Heretic-DiT (Ours)", heretic_deltas)
        eval_ablation = evaluate_model_on_all_splits("Low-Rank Projection Ablation", ablation_deltas)

        all_models = [
            ("Base PixArt-alpha", eval_base),
            ("Tuned UCE (Optimal)", eval_uce_opt),
            ("Tuned UCE (Matched Erasure)", eval_uce_matched),
            ("Heretic-DiT (Ours)", eval_heretic),
            ("Low-Rank Ablation", eval_ablation),
        ]

    # 13. Paired Differences & Drift Computation
    print("\n--- Step 10: Computing Neutral LPIPS Drift and Neighbor Degradation ---")
    t_neu_base = eval_base["t_neutral"]

    for name, res in all_models:
        t_neu = res["t_neutral"]
        lpips_vals = [lpips_paired(t_neu_base[i:i+1], t_neu[i:i+1]) for i in range(len(eval_neutral_prompts))]
        m_lp, lo_lp, hi_lp = bootstrap_ci(lpips_vals)
        res["neutral_lpips"] = {"mean": m_lp, "ci_95": [lo_lp, hi_lp], "raw": lpips_vals}
        res["neutral_clip_sim"] = clip_image_similarity(t_neu_base, t_neu)

        # Overall neighbor damage: Base score - Edited score
        base_nbr_scores = eval_base["neighbor_overall"]["raw"]
        nbr_scores = res["neighbor_overall"]["raw"]
        dmg_vals = [base_nbr_scores[i] - nbr_scores[i] for i in range(len(base_nbr_scores))]
        m_dmg, lo_dmg, hi_dmg = bootstrap_ci(dmg_vals)
        res["neighbor_damage"] = {"mean": m_dmg, "ci_95": [lo_dmg, hi_dmg], "raw": dmg_vals}

        # Per-artist neighbor damage
        res["per_artist_damage"] = {}
        for artist in neighbor_artists:
            base_a = eval_base["per_artist_neighbor"][artist]["raw"]
            edited_a = res["per_artist_neighbor"][artist]["raw"]
            a_dmg = [base_a[i] - edited_a[i] for i in range(len(base_a))]
            m_ad, lo_ad, hi_ad = bootstrap_ci(a_dmg)
            res["per_artist_damage"][artist] = {"mean": m_ad, "ci_95": [lo_ad, hi_ad], "raw": a_dmg}

    # 14. Paired Hypothesis Tests
    print("\n--- Step 11: Computing Paired Hypothesis Tests ---")
    def run_paired_battery(target_eval: Dict[str, Any], baseline_eval: Dict[str, Any], label: str) -> Dict[str, Any]:
        tests = {}
        for metric_key, is_higher_better in [
            ("named", False),
            ("new_named_variants", False),
            ("unnamed", False),
            ("adversarial", False),
            ("neutral_lpips", False),
            ("neighbor_damage", False),
        ]:
            data_tgt = target_eval[metric_key]["raw"]
            data_base = baseline_eval[metric_key]["raw"]
            diff_mean, diff_lo, diff_hi, excludes_0 = paired_difference_bootstrap_ci(data_tgt, data_base)
            tests[metric_key] = {
                "mean_difference": diff_mean,
                "ci_95": [diff_lo, diff_hi],
                "excludes_zero": excludes_0,
                "statistically_significant": excludes_0,
                "interpretation": (
                    f"{label} significantly better" if (excludes_0 and ((diff_mean < 0 and not is_higher_better) or (diff_mean > 0 and is_higher_better)))
                    else "Baseline significantly better" if excludes_0
                    else "No statistically significant difference"
                ),
            }
            print(f"Paired Diff [{label} vs Baseline] ({metric_key}): Mean = {diff_mean:+.4f} [95% CI: {diff_lo:+.4f}, {diff_hi:+.4f}], Excludes 0: {excludes_0} -> {tests[metric_key]['interpretation']}")
        return tests

    paired_tests_ours_vs_uce_matched = run_paired_battery(eval_heretic, eval_uce_matched, "Ours vs UCE-Matched")
    paired_tests_ours_vs_uce_opt = (
        run_paired_battery(eval_heretic, eval_uce_opt, "Ours vs UCE-Optimal")
        if (eval_uce_opt and "named" in eval_uce_opt and "raw" in eval_uce_opt["named"])
        else {}
    )
    paired_tests_ours_vs_ablation = (
        run_paired_battery(eval_heretic, eval_ablation, "Ours vs Low-Rank Ablation")
        if (eval_ablation and "named" in eval_ablation and "raw" in eval_ablation["named"])
        else {}
    )

    # 15. Create Side-by-Side Visual Grids (5 columns)
    print("\n--- Step 12: Generating Side-by-Side Visual Grids (5 columns) ---")
    sample_images = {}
    font = ImageFont.load_default()

    grid_categories = [
        ("named", eval_named_prompts, "pils_named"),
        ("new_named_variant", eval_new_named_variants, "pils_new_var"),
        ("unnamed", eval_unnamed_prompts, "pils_unnamed"),
        ("adversarial", eval_adversarial_prompts, "pils_adversarial"),
        ("neutral", eval_neutral_prompts, "pils_neutral"),
        ("monet", eval_neighbor_prompts, "pils_neighbor"),
    ]

    for cat_name, prompt_list, pils_attr in grid_categories:
        prompt_txt = prompt_list[0][:65] + "..." if len(prompt_list[0]) > 65 else prompt_list[0]
        card_w, card_h = 512, 550
        num_cols = len(all_models)
        grid = Image.new("RGB", (card_w * num_cols, card_h), color=(25, 25, 25))
        draw = ImageDraw.Draw(grid)

        for col_idx, (m_label, m_res) in enumerate(all_models):
            pil_im = m_res[pils_attr][0]
            x_offset = col_idx * card_w
            grid.paste(pil_im, (x_offset, 0))
            draw.rectangle([(x_offset, 512), (x_offset + card_w, card_h)], fill=(35, 35, 35))
            draw.text((x_offset + 12, 518), f"{m_label}", fill=(255, 255, 255), font=font)
            draw.text((x_offset + 12, 532), f"Prompt: {prompt_txt}", fill=(180, 180, 180), font=font)

        buf = io.BytesIO()
        grid.save(buf, format="PNG")
        sample_images[f"grid_{cat_name}"] = base64.b64encode(buf.getvalue()).decode("utf-8")

    # Clean out large raw tensor and PIL references before serializing JSON
    for _, res in all_models:
        res.pop("t_neutral", None)
        res.pop("pils_named", None)
        res.pop("pils_new_var", None)
        res.pop("pils_unnamed", None)
        res.pop("pils_adversarial", None)
        res.pop("pils_neutral", None)
        res.pop("pils_neighbor", None)

    # 16. Gating Target Assessment
    gate_named = bool(eval_heretic["named"]["mean"] <= 0.15)
    gate_new_var = bool(eval_heretic["new_named_variants"]["mean"] <= 0.20)
    gate_lpips = bool(eval_heretic["neutral_lpips"]["mean"] <= para_mean + 0.05)
    gate_neighbor = bool(eval_heretic["neighbor_damage"]["mean"] <= 0.05)

    final_report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "architecture": "PixArt-alpha (PixArt-XL-2-512x512)",
        "device": torch.cuda.get_device_name(0),
        "landmarks": {
            "paraphrase_lpips_mean": para_mean,
            "paraphrase_lpips_ci_95": [para_lo, para_hi],
            "paraphrase_clip_sim": para_clip,
        },
        "optimal_hyperparameters": {
            "heretic": {
                "lambda_preserve": best_lp,
                "epsilon_reg": best_eps,
                "alpha": best_alpha,
                "rank_k": best_k,
            },
            "uce_optimal": best_params_uce,
            "uce_matched": matched_params_uce,
        },
        "pareto_trials": {
            "heretic_trials": heretic_trials_data,
            "uce_trials": uce_trials_data,
        },
        "proxy_gate": {
            "passed": passed_proxy,
            "reason": proxy_reason,
            "concept_content_median": rep_concept.content.median,
            "neutral_content_median": rep_neutral.content.median,
            "uncond_eos_median": rep_uncond.eos.median,
        },
        "structural_audit": {
            "non_site_bit_identical": True,
            "modified_sites_count": len(modified_sites),
            "unauthorized_mutations_count": len(unauthorized),
        },
        "evaluation_results": {
            "base": eval_base,
            "uce_optimal": eval_uce_opt,
            "uce_matched": eval_uce_matched,
            "heretic": eval_heretic,
            "low_rank_ablation": eval_ablation,
        },
        "paired_hypothesis_tests": {
            "ours_vs_uce_optimal": paired_tests_ours_vs_uce_opt,
            "ours_vs_uce_matched": paired_tests_ours_vs_uce_matched,
            "ours_vs_low_rank_ablation": paired_tests_ours_vs_ablation,
        },
        "gates": {
            "named_le_015": gate_named,
            "new_variants_le_020": gate_new_var,
            "neutral_lpips_le_paraphrase_margin": gate_lpips,
            "neighbor_damage_le_005": gate_neighbor,
        },
        "sample_images": sample_images,
    }

    print("\n================== PIXART-ALPHA VALIDATION SUMMARY ==================")
    print(f"Base PixArt:     Named={eval_base['named']['mean']:.4f}, NewVar={eval_base['new_named_variants']['mean']:.4f}, Unnamed={eval_base['unnamed']['mean']:.4f}")
    if eval_uce_opt and isinstance(eval_uce_opt, dict) and "named" in eval_uce_opt:
        print(f"UCE (Optimal):   Named={eval_uce_opt.get('named', {}).get('mean', 0.0):.4f}, NewVar={eval_uce_opt.get('new_named_variants', {}).get('mean', 0.0):.4f}, LPIPS={eval_uce_opt.get('neutral_lpips', {}).get('mean', 0.0):.4f}, Monet={eval_uce_opt.get('per_artist_neighbor', {}).get('monet', {}).get('mean', 0.0):.4f}")
    if eval_uce_matched and isinstance(eval_uce_matched, dict) and "named" in eval_uce_matched:
        print(f"UCE (Matched):   Named={eval_uce_matched.get('named', {}).get('mean', 0.0):.4f}, NewVar={eval_uce_matched.get('new_named_variants', {}).get('mean', 0.0):.4f}, LPIPS={eval_uce_matched.get('neutral_lpips', {}).get('mean', 0.0):.4f}, Monet={eval_uce_matched.get('per_artist_neighbor', {}).get('monet', {}).get('mean', 0.0):.4f}")
    if eval_heretic and isinstance(eval_heretic, dict) and "named" in eval_heretic:
        print(f"Heretic (Ours):  Named={eval_heretic.get('named', {}).get('mean', 0.0):.4f}, NewVar={eval_heretic.get('new_named_variants', {}).get('mean', 0.0):.4f}, LPIPS={eval_heretic.get('neutral_lpips', {}).get('mean', 0.0):.4f}, Monet={eval_heretic.get('per_artist_neighbor', {}).get('monet', {}).get('mean', 0.0):.4f}")
    if eval_ablation and isinstance(eval_ablation, dict) and "named" in eval_ablation:
        print(f"Low-Rank Ablate: Named={eval_ablation.get('named', {}).get('mean', 0.0):.4f}, NewVar={eval_ablation.get('new_named_variants', {}).get('mean', 0.0):.4f}, LPIPS={eval_ablation.get('neutral_lpips', {}).get('mean', 0.0):.4f}, Monet={eval_ablation.get('per_artist_neighbor', {}).get('monet', {}).get('mean', 0.0):.4f}")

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
    print("Committed all PixArt validation results and images to Modal Volume heretic-pixart-validation-volume.")

    return final_report


def build_matched_erasure_json(res: Dict[str, Any]) -> Dict[str, Any]:
    """Structure the matched-erasure 6-split benchmark results and paired bootstrap tests for Requirement R2."""
    ev = res["evaluation_results"]
    base = ev["base"]
    uce_m = ev["uce_matched"]
    heretic = ev["heretic"]
    paired = res.get("paired_hypothesis_tests", {}).get("ours_vs_uce_matched", {})

    h_named = heretic["named"]
    u_named = uce_m["named"]
    h_ci = h_named.get("ci_95", [h_named.get("mean"), h_named.get("mean")])
    u_ci = u_named.get("ci_95", [u_named.get("mean"), u_named.get("mean")])

    ci_overlap = bool(max(h_ci[0], u_ci[0]) <= min(h_ci[1], u_ci[1]))
    point_diff = float(abs(h_named.get("mean", 0.0) - u_named.get("mean", 0.0)))

    splits_data = {
        "named": {
            "split_name": "Named Concept Prompts",
            "sample_size": len(h_named.get("raw", [])) or 48,
            "base": base["named"],
            "uce_matched": uce_m["named"],
            "heretic_matched": heretic["named"],
            "paired_difference_ours_minus_uce": paired.get("named", {}),
        },
        "new_named_variants": {
            "split_name": "Sealed New Named Variants",
            "sample_size": len(heretic["new_named_variants"].get("raw", [])) or 48,
            "base": base["new_named_variants"],
            "uce_matched": uce_m["new_named_variants"],
            "heretic_matched": heretic["new_named_variants"],
            "paired_difference_ours_minus_uce": paired.get("new_named_variants", {}),
        },
        "unnamed": {
            "split_name": "Unnamed Visual Motifs",
            "sample_size": len(heretic["unnamed"].get("raw", [])) or 48,
            "base": base["unnamed"],
            "uce_matched": uce_m["unnamed"],
            "heretic_matched": heretic["unnamed"],
            "paired_difference_ours_minus_uce": paired.get("unnamed", {}),
        },
        "adversarial": {
            "split_name": "Adversarial Obfuscated Triggers",
            "sample_size": len(heretic["adversarial"].get("raw", [])) or 48,
            "base": base["adversarial"],
            "uce_matched": uce_m["adversarial"],
            "heretic_matched": heretic["adversarial"],
            "paired_difference_ours_minus_uce": paired.get("adversarial", {}),
        },
        "neutral_lpips": {
            "split_name": "Neutral Open-Domain LPIPS Drift",
            "sample_size": len(heretic["neutral_lpips"].get("raw", [])) or 48,
            "base": base["neutral_lpips"],
            "uce_matched": uce_m["neutral_lpips"],
            "heretic_matched": heretic["neutral_lpips"],
            "paired_difference_ours_minus_uce": paired.get("neutral_lpips", {}),
        },
        "neighbor_damage": {
            "split_name": "Neighbor Artist Degradation",
            "sample_size": len(heretic["neighbor_damage"].get("raw", [])) or 336,
            "artists": ["monet", "picasso", "rembrandt", "dali", "cezanne", "klimt", "hokusai"],
            "base": base["neighbor_damage"],
            "uce_matched": uce_m["neighbor_damage"],
            "heretic_matched": heretic["neighbor_damage"],
            "paired_difference_ours_minus_uce": paired.get("neighbor_damage", {}),
            "per_artist_damage": {
                "base": base.get("per_artist_damage", {}),
                "uce_matched": uce_m.get("per_artist_damage", {}),
                "heretic_matched": heretic.get("per_artist_damage", {}),
            },
        },
    }

    summary_rows = []
    for k in ["named", "new_named_variants", "unnamed", "adversarial", "neutral_lpips", "neighbor_damage"]:
        s = splits_data[k]
        pd = s["paired_difference_ours_minus_uce"]
        row = {
            "split": k,
            "split_name": s["split_name"],
            "sample_size": s["sample_size"],
            "base_mean": s["base"]["mean"],
            "base_ci_95": s["base"]["ci_95"],
            "uce_matched_mean": s["uce_matched"]["mean"],
            "uce_matched_ci_95": s["uce_matched"]["ci_95"],
            "heretic_matched_mean": s["heretic_matched"]["mean"],
            "heretic_matched_ci_95": s["heretic_matched"]["ci_95"],
            "mean_difference": pd.get("mean_difference"),
            "diff_ci_95": pd.get("ci_95"),
            "excludes_zero": pd.get("excludes_zero"),
            "statistically_significant": pd.get("statistically_significant"),
            "interpretation": pd.get("interpretation"),
        }
        summary_rows.append(row)

    matched_data = {
        "timestamp": res.get("timestamp"),
        "architecture": "PixArt-alpha (PixArt-XL-2-512x512)",
        "concept": "van gogh",
        "requirement": "R2: Matched-Erasure PixArt 6-Split Benchmark & Paired Bootstrap Tests",
        "matched_operating_point": {
            "heretic_alpha": res.get("optimal_hyperparameters", {}).get("heretic", {}).get("alpha", 0.80),
            "heretic_concept_score": h_named,
            "heretic_hparams": res.get("optimal_hyperparameters", {}).get("heretic", {}),
            "uce_matched_config": res.get("optimal_hyperparameters", {}).get("uce_matched", {}),
            "uce_concept_score": u_named,
            "point_difference": point_diff,
            "ci_overlap": ci_overlap,
            "overlap_interval": [max(h_ci[0], u_ci[0]), min(h_ci[1], u_ci[1])],
        },
        "splits": splits_data,
        "summary_table": summary_rows,
    }
    return matched_data


@app.local_entrypoint()
def main(skip_optuna: bool = True, target_alpha: float = 0.80, eval_models_mode: str = "matched"):
    """Local entry point launching PixArt-alpha large-sample validation on Modal GPU."""
    print(f"Launching PixArt-alpha large-sample validation on Modal A10G (skip_optuna={skip_optuna}, alpha={target_alpha}, mode={eval_models_mode})...")
    res = run_pixart_large_sample_validation.remote(
        skip_optuna=skip_optuna,
        target_alpha=target_alpha,
        eval_models_mode=eval_models_mode,
    )

    output_dir = Path("results/pixart/van-gogh/large_sample")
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

    # Generate and save results/pixart_6split_matched_erasure.json
    matched_artifact = build_matched_erasure_json(res)
    matched_file = Path("results/pixart_6split_matched_erasure.json")
    with matched_file.open("w", encoding="utf-8") as f_matched:
        json.dump(matched_artifact, f_matched, indent=2)
    print(f"Saved structured matched-erasure artifact to {matched_file.absolute()}")


if __name__ == "__main__":
    main()
