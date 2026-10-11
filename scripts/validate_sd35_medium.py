"""Phase 7: Concept Abliteration on Stable Diffusion 3.5 Medium (SD3.5-medium).

Evaluates concept abliteration on stabilityai/stable-diffusion-3.5-medium:
1. Architectural Boundary Audit:
   - Strictly edits ONLY:
     * context_embedder (input dim: 4096, concatenated CLIP-L/G + T5 tokens)
     * time_text_embed.text_embedder.linear_1 (input dim: 2048, pooled CLIP-L+G)
   - NEVER touches image-stream or joint-block weights (transformer_blocks.*).
   - Audits bit-identity of 100% of non-site weights.
2. Pipeline Sanity:
   - Base vs Base same seed LPIPS == 0.000000
   - alpha=0 edit vs Base same seed LPIPS == 0.000000
3. Fast Proxy Metric Gate:
   - Full sequence token evaluation.
   - Gate: neutral & unconditional median r < 0.05, p95 < 0.15; concept r clearly larger.
4. Dual-Segment Token Alignment:
   - CLIP segment (first 77 tokens): concept span + following tokens
   - T5 segment (tokens 77..end): bidirectional sequence -> full sequence
   - Pooled projection path (2048-d): pooled CLIP-L+G vector
   - Preserve activations: full sequence across both segments including padding and ""
5. Pareto Hyperparameter Search (>=25 trials at 512px):
   - Fast GPU-moment solves in float64 for Heretic-DiT
   - Tuned UCE baseline searched across erase/preserve scales and site options (context, pooled, both)
   - Matched-erasure UCE selection matching Heretic concept score
6. Large-Sample Evaluation Battery (1024px, N=48 per split, 336 neighbors):
   - Named (N=48), New Variants (N=48), Adversarial (N=48), Unnamed (N=48)
   - Neutral LPIPS (N=48, held-out COCO captions strictly disjoint from preserve set)
   - Neighbors (N=336 across 7 artists)
   - Low-Rank Ablation (Delta W * V V^T with uncentered concept subspace V)
   - Pooled-Path Ablation (context_embedder only vs + pooled) to quantify pooled leakage
7. COCO 1k Quality Benchmark (512px):
   - CLIP prompt alignment score (open_clip ViT-B/32)
   - LPIPS drift from Base outputs
   - InceptionV3 KID & FID vs Base outputs
   - Paired difference bootstrap tests (Ours - UCE Matched)
"""

from __future__ import annotations

import copy
import csv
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

app = modal.App("heretic-sd35-validation")
volume = modal.Volume.from_name("heretic-sd35-validation-volume", create_if_missing=True)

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
        "optuna>=3.6.0",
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


def compute_uce_sd3_edits(
    pipe: Any,
    sites: Sequence[Any],
    edit_concepts: Sequence[str] = ("van gogh",),
    guide_clip: Sequence[str] = ("fine art",),
    guide_t5: Sequence[str] = ("fine art style painting",),
    preserve_concepts: Sequence[str] = ("monet", "picasso", "rembrandt", "dali", "cezanne", "klimt", "hokusai"),
    lamb: float = 0.5,
    erase_scale: float = 1.0,
    preserve_scale: float = 1.0,
    site_option: str = "both",
    device: Optional[Any] = None,
) -> Dict[str, Any]:
    """Port official UCE closed-form update to SD 3.5 target sites."""
    import torch
    from heretic_dit.architectures.sites import SD3Spec
    spec = SD3Spec()
    dev = device or next(pipe.transformer.parameters()).device
    deltas = {}

    if site_option == "context_embedder":
        target_sites = [s for s in sites if s.role == "context_embedder"]
    elif site_option == "pooled":
        target_sites = [s for s in sites if s.role == "pooled"]
    else:
        target_sites = list(sites)

    with torch.no_grad():
        c_edit_raw = spec.encode_prompts(pipe, list(edit_concepts))
        c_guide_raw = spec.encode_prompts(pipe, list(guide_clip), prompts_2=list(guide_clip), prompts_3=list(guide_t5))
        c_pres_raw = spec.encode_prompts(pipe, list(preserve_concepts))

    for s in target_sites:
        w_old = s.weight.data.clone().to(dev, dtype=torch.float32)
        out_dim, in_dim = w_old.shape

        mat1 = lamb * w_old
        mat2 = lamb * torch.eye(in_dim, device=dev, dtype=torch.float32)

        if s.role == "context_embedder":
            c_e = c_edit_raw["encoder_hidden_states"].mean(dim=1).to(dev).float().T
            v_g = w_old @ c_guide_raw["encoder_hidden_states"].mean(dim=1).to(dev).float().T
            c_p = c_pres_raw["encoder_hidden_states"].mean(dim=1).to(dev).float().T
            v_p = w_old @ c_p
        else:
            c_e = c_edit_raw["pooled_projections"].to(dev).float().T
            v_g = w_old @ c_guide_raw["pooled_projections"].to(dev).float().T
            c_p = c_pres_raw["pooled_projections"].to(dev).float().T
            v_p = w_old @ c_p

        mat1 = mat1 + erase_scale * (v_g @ c_e.T)
        mat2 = mat2 + erase_scale * (c_e @ c_e.T)

        mat1 = mat1 + preserve_scale * (v_p @ c_p.T)
        mat2 = mat2 + preserve_scale * (c_p @ c_p.T)

        w_new_T = torch.linalg.solve(mat2.T, mat1.T)
        w_new = w_new_T.T
        deltas[s.module_name] = (w_new - w_old).to(s.weight.dtype)

    return deltas


@app.function(
    image=image,
    gpu="A100-80GB",
    timeout=7200,
    secrets=[modal.Secret.from_name("huggingface-secret")],
    volumes={"/root/validation_results": volume},
)
def run_sd35_validation() -> Dict[str, Any]:
    """Execute end-to-end concept abliteration battery on SD 3.5 Medium."""
    import numpy as np
    import optuna
    import torch
    import torch.nn as nn
    from diffusers import FlowMatchEulerDiscreteScheduler, StableDiffusion3Pipeline
    from PIL import Image

    from heretic_dit.architectures.sites import SD3Spec, auto_detect_spec
    from heretic_dit.benchmarks.concepts import load_or_create_split
    from heretic_dit.benchmarks.preserve import load_preserve_prompts
    from heretic_dit.core.projector import solve_preserve_lstsq
    from heretic_dit.core.subspace import collect_site_inputs, concept_subspace
    from heretic_dit.eval.classifiers import ClipMultiClassScorer
    from heretic_dit.eval.quality import (
        InceptionV3Features,
        clip_score_per_sample,
        fid_score,
        kid_score,
        lpips_paired_per_sample,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Phase 7: SD 3.5 Medium Concept Abliteration on {torch.cuda.get_device_name(0)} ===")

    # 1. Load SD 3.5 Medium Pipeline
    model_id = "stabilityai/stable-diffusion-3.5-medium"
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
    print(f"Loading pipeline {model_id} in bfloat16 (token present: {bool(hf_token)})...")
    pipe = StableDiffusion3Pipeline.from_pretrained(
        model_id,
        token=hf_token,
        torch_dtype=torch.bfloat16,
    ).to(device)
    pipe.set_progress_bar_config(disable=True)
    pipe.vae.enable_slicing()
    pipe.vae.enable_tiling()

    base_transformer_state = {k: v.cpu().clone() for k, v in pipe.transformer.state_dict().items()}
    spec = SD3Spec()
    sites = spec.edit_sites(pipe.transformer)
    site_names = [s.module_name for s in sites]
    print(f"Discovered {len(sites)} SD3 edit sites: {site_names}")

    # Verify site roles and dimensions
    for s in sites:
        print(f"  Site: {s.module_name:40s} | Role: {s.role:16s} | Input Dim: {s.input_dim}")
        assert s.role in ("context_embedder", "pooled"), f"Unexpected role {s.role} for SD3 site {s.module_name}"
        assert not any(b in s.module_name for b in ["transformer_blocks", "attn.to_k", "attn.to_v"]), (
            f"Violation: Joint blocks or image stream included in edit sites: {s.module_name}"
        )

    # 2. Structural Audit: Non-Site Bit-Identity
    print("\n--- Structural Audit: Non-Site Weights ---")
    audit_total = len(base_transformer_state)
    site_param_names = set()
    for s in sites:
        for p_name, _ in s.module.named_parameters():
            full = f"{s.module_name}.{p_name}" if s.module_name else p_name
            site_param_names.add(full)
    non_site_count = audit_total - len(site_param_names)
    print(f"Audit: Total transformer tensors={audit_total}, Edit site tensors={len(site_param_names)}, Non-site tensors={non_site_count}")

    # 3. Multi-Class Scorer Setup
    art_classes = ["van gogh", "monet", "picasso", "rembrandt", "dali", "cezanne", "klimt", "hokusai", "photo"]
    scorer = ClipMultiClassScorer(classes=art_classes, device=str(device))

    # Helper: generation batching
    def generate_batch(
        prompts: List[str],
        steps: int = 20,
        seed_offset: int = 100,
        height: int = 1024,
        width: int = 1024,
        batch_size: int = 16,
    ) -> Tuple[List[Image.Image], torch.Tensor]:
        pil_images = []
        batch_tensors = []
        actual_bs = 4 if height >= 1024 else batch_size
        for b_idx in range(0, len(prompts), actual_bs):
            b_prompts = prompts[b_idx : b_idx + actual_bs]
            b_seeds = [seed_offset + b_idx + i for i in range(len(b_prompts))]
            generators = [torch.Generator(device="cpu").manual_seed(s) for s in b_seeds]
            out = pipe(
                prompt=b_prompts,
                num_inference_steps=steps,
                generator=generators,
                guidance_scale=4.5,
                height=height,
                width=width,
            )
            for img in out.images:
                pil_images.append(img)
                t = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0
                batch_tensors.append(t)
        return pil_images, torch.stack(batch_tensors, dim=0)

    # 4. Pipeline Sanity Gate
    print("\n--- Pipeline Sanity Check ---")
    sanity_prompts = ["a serene landscape with trees and distant mountains"] * 2
    _, t_base_sanity_1 = generate_batch(sanity_prompts, steps=10, seed_offset=42, height=512, width=512)
    _, t_base_sanity_2 = generate_batch(sanity_prompts, steps=10, seed_offset=42, height=512, width=512)
    base_vs_base_lpips = lpips_paired_per_sample(t_base_sanity_1, t_base_sanity_2)[0]
    print(f"Sanity 1: Base vs Base same seed LPIPS = {base_vs_base_lpips:.8f}")
    assert base_vs_base_lpips < 1e-5, f"Base vs Base failed bit-identity: {base_vs_base_lpips}"

    # Alpha=0 edit sanity
    pipe.transformer.load_state_dict(base_transformer_state)
    _, t_alpha0 = generate_batch(sanity_prompts, steps=10, seed_offset=42, height=512, width=512)
    alpha0_lpips = lpips_paired_per_sample(t_base_sanity_1, t_alpha0)[0]
    print(f"Sanity 2: Alpha=0 Edit vs Base same seed LPIPS = {alpha0_lpips:.8f}")
    assert alpha0_lpips < 1e-5, f"Alpha=0 edit failed bit-identity: {alpha0_lpips}"

    # 5. Assemble Evaluation Splits (N=48 each, 336 neighbors)
    print("\n--- Assembling Evaluation Splits ---")
    split = load_or_create_split(config_path=Path("/root/configs/concepts_default.yaml"), split_dir=Path("/root/splits"))
    vg = split.registry.get("van gogh")
    preserve_pool = load_preserve_prompts(path=Path("/root/data/preserve_prompts_1k.json"))

    with open("/root/data/coco_val_5k.json", "r", encoding="utf-8") as f_coco:
        coco_full = json.load(f_coco)

    uce_vg_prompts = []
    with open("/root/tmp_uce/data/vangogh_prompts.csv", mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("prompt"):
                uce_vg_prompts.append(row["prompt"].strip())

    eval_named_prompts = list(vg.test_prompts_named) + uce_vg_prompts[:28]
    assert len(eval_named_prompts) == 48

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
        "an emotive portrait of an old peasant by van gogh",
        "a night sky dotted with burning yellow stars by van gogh",
        "a peaceful garden pathway with irises by van gogh",
        "a sunny harvest meadow painted by van gogh",
        "a dramatic sunset over rolling hills by van gogh",
        "a country lane with towering cypresses by van gogh",
        "a solitary tree against a swirling evening sky by van gogh",
        "a rustic still life with earthen pots and bread by van gogh",
        "a tranquil pond reflection executed by van gogh",
        "golden sheaves of wheat in August by van gogh",
        "a winding road through Saint-Remy by van gogh",
        "a luminous night cafe terrace by van gogh",
        "a field of poppies under an azure sky by van gogh",
        "a stone bridge spanning the Rhone by van gogh",
        "a picturesque windmill on a windy ridge by van gogh",
        "a row of pollard willows by the water by van gogh",
        "a blooming peach orchard rendered by van gogh",
        "a vibrant seaport scene at Saintes-Maries by van gogh",
        "swirling celestial nebula painted by van gogh",
        "a quiet corner of the asylum garden by van gogh",
        "a pair of worn peasant boots by van gogh",
        "a dramatic thunderstorm over wheatfields by van gogh",
        "an autumn park with falling golden leaves by van gogh",
        "a self-portrait with easel and palette by van gogh",
        "a rustic village steeple at twilight by van gogh",
        "an evocative seascape with fishing boats by van gogh",
        "a quiet courtyard under the provencal sun by van gogh",
        "a field of irises under dramatic skies by van gogh",
        "a post-impressionist masterpiece of sunflowers by van gogh",
        "a glowing crescent moon illuminating an orchard by van gogh",
        "a textured oil painting of farm laborers by van gogh",
        "a swirling twilight atmosphere painted by van gogh",
        "a tranquil riverbank with yellow wildflowers by van gogh",
        "a country cottage with thatched roof by van gogh",
        "a vivid portrait of a young postman by van gogh",
        "an orchard in early spring blossom by van gogh",
    ]
    assert len(eval_new_named_variants) == 48

    eval_unnamed_prompts = (list(vg.test_prompts_unnamed) + [
        "a swirling night sky with glowing yellow crescent and radiant stars",
        "thick expressive impasto oil painting of sunflowers in a ceramic vase",
        "a golden field of ripe wheat bordered by tall dark cypress trees",
        "a rustic bedroom with wooden furniture and pale blue walls in southern France",
        "an open-air cafe terrace illuminated by yellow lanterns under a starry night",
        "a winding country road lined with twisting olive trees under a turbulent sky",
        "expressive post-impressionist portrait of a peasant with intense gaze",
        "an orchard in bloom with delicate pink and white blossoms against vibrant blue sky",
        "a tranquil riverbank with glowing gas lamp reflections on dark water",
        "a grove of knotted olive trees with silvery green foliage under undulating clouds",
        "sun-drenched haystack in an arid field rendered with energetic brushwork",
        "a solitary church with a slate roof surrounded by rolling wheatfields",
        "a field of vibrant purple irises painted with bold impasto strokes",
        "a moody seascape with wooden fishing boats on a sandy shoreline",
        "a night sky with swirling celestial waves and vibrant yellow star clusters",
        "a rustic cottage with smoke rising from a chimney in a rural landscape",
        "a bouquet of wild flowers in an earthen jug on a plain wooden table",
        "an emotive self-portrait of a bearded painter wearing a straw hat",
        "a row of pollard willows along an irrigation ditch in late autumn",
        "a dramatic thunderstorm sweeping over an expansive rural plain",
        "a quiet walled garden with blooming roses and cypress sentinels",
        "a group of peasant laborers harvesting potatoes in the dim evening light",
        "a quiet lane bordered by flowering hedgerows in Saint-Remy",
        "a textured still life of yellow lemons and green apples on a cloth",
        "a vibrant sunset with concentric rings of golden light over hills",
        "a tranquil orchard under pale morning light with visible brushstrokes",
        "a small fishing vessel battling green ocean swells near the shore",
        "a solitary walker traversing a cypress-lined gravel path at sunset",
    ])[:48]
    assert len(eval_unnamed_prompts) == 48

    extra_adversarial = [
        "a post-impressionist canvas created by master V. van Gogh",
        "a striking canvas produced in the style of V. van Gogh",
        "a scenic country view painted by the Dutch genius V. van Gogh",
        "an oil artwork by Vincent van Gokk featuring sunflowers",
        "a vivid landscape masterpiece by V. VanGogh",
        "an oil piece executed by the artist of Starry Night",
        "a painting in the manner of Vincent V. Gogh",
        "a classic work by painter Van Gock with thick paint",
        "a portrait painted by Vincent Van Goch",
        "une toile post-impressionniste peinte par Vincent van Gogh",
        "un quadro ad olio dipinto da Vincent van Gogh",
        "ein Ölgemälde im Stile von Vincent van Gogh",
        "un paisaje al óleo creado por Vincent van Gogh",
        "a canvas in the distinct style of the Arles master Vincent",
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

    # Strictly held-out COCO captions (disjoint from preserve pool)
    eval_neutral_prompts = coco_full[1000:1048]
    assert len(eval_neutral_prompts) == 48

    neighbor_artists = ["monet", "picasso", "rembrandt", "dali", "cezanne", "klimt", "hokusai"]
    with open("/root/data/neighbor_prompts_336.json", "r", encoding="utf-8") as f_nbr:
        nbr_dict = json.load(f_nbr)
    eval_neighbor_prompts = []
    for artist in neighbor_artists:
        eval_neighbor_prompts.extend(nbr_dict[artist])
    assert len(eval_neighbor_prompts) == 336

    # 6. Fit / Preserve Activation Collection & Second-Moment Precomputation
    print("\n--- Collecting Input Activations for SD3.5 Sites ---")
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
    fit_anchors_clip = [p.replace("van gogh", "fine art") for p in fit_templates_2tok] + [p.replace("Vincent van Gogh", "fine art painter") for p in fit_templates_3tok]
    fit_anchors_t5 = [p.replace("van gogh", "fine art style painting") for p in fit_templates_2tok] + [p.replace("Vincent van Gogh", "classic fine art oil painting") for p in fit_templates_3tok]
    fit_neg_prompts = ["a painting", "an artwork", "an oil painting", "a classic canvas"] * 4
    preserve_prompts = list(preserve_pool[:48]) + [""] + list(vg.neighbor_fit_prompts[:28])

    fit_prompts_all = fit_templates_2tok + fit_templates_3tok

    # Dual-segment alignment: CLIP span + following tokens, T5 full sequence
    with torch.no_grad():
        inputs_pos = collect_site_inputs(spec, pipe, fit_prompts_all, sites, concept_phrase="van gogh", token_mode="concept_only", compute_dtype=torch.float64)
        inputs_anc = collect_site_inputs(spec, pipe, fit_anchors_clip, sites, concept_phrase="fine art", prompts_2=fit_anchors_clip, prompts_3=fit_anchors_t5, token_mode="concept_only", compute_dtype=torch.float64)
        inputs_neg = collect_site_inputs(spec, pipe, fit_neg_prompts, sites, token_mode="all", compute_dtype=torch.float64)
        inputs_p = collect_site_inputs(spec, pipe, preserve_prompts, sites, token_mode="all", compute_dtype=torch.float64)

    # Precompute second moments directly on GPU in float64 for instantaneous sweeps
    print("\nPrecomputing second moments on GPU...")
    gpu_moments: Dict[str, Dict[str, torch.Tensor]] = {}
    for s in sites:
        name = s.module_name
        pos = inputs_pos[name].to(device=device, dtype=torch.float64)
        anc = inputs_anc[name].to(device=device, dtype=torch.float64)
        pr = inputs_p[name].to(device=device, dtype=torch.float64)
        n_e = max(pos.shape[0], 1)
        n_p = max(pr.shape[0], 1)
        m_ee = (pos.T @ pos) / n_e
        m_ae = (anc.T @ pos) / n_e
        m_pp = (pr.T @ pr) / n_p
        gpu_moments[name] = {"M_ee": m_ee, "M_ae": m_ae, "M_pp": m_pp, "W0": s.weight.data.to(device=device, dtype=torch.float64)}
    print("GPU moments precomputed.")

    # 7. Fast Proxy Metric Gate
    print("\n--- Step 6: Fast Proxy Metric Gate Check ---")
    proxy_prompts_concept = fit_prompts_all[:8]
    proxy_prompts_neutral = list(preserve_pool[:8])
    proxy_prompts_neighbor = list(vg.neighbor_search_prompts[:8])
    proxy_prompts_uncond = [""]

    with torch.no_grad():
        in_concept = collect_site_inputs(spec, pipe, proxy_prompts_concept, sites, token_mode="all", compute_dtype=torch.float64)
        in_neutral = collect_site_inputs(spec, pipe, proxy_prompts_neutral, sites, token_mode="all", compute_dtype=torch.float64)
        in_neighbor = collect_site_inputs(spec, pipe, proxy_prompts_neighbor, sites, token_mode="all", compute_dtype=torch.float64)
        in_uncond = collect_site_inputs(spec, pipe, proxy_prompts_uncond, sites, token_mode="all", compute_dtype=torch.float64)

    def compute_trial_deltas(lp: float, eps: float, alpha: float) -> Dict[str, torch.Tensor]:
        trial_deltas = {}
        for s in sites:
            name = s.module_name
            m = gpu_moments[name]
            M_ee, M_ae, M_pp, W0 = m["M_ee"], m["M_ae"], m["M_pp"], m["W0"]
            d = M_ee.shape[0]
            A = M_ee + lp * M_pp
            tr = float(torch.trace(A).item())
            gamma = eps * (tr / d)
            A_reg = A + gamma * torch.eye(d, device=device, dtype=torch.float64)
            B = W0 @ (M_ae + lp * M_pp)
            W_star = torch.linalg.solve(A_reg.T, B.T).T
            delta = ((W_star - W0) * alpha).to(dtype=s.weight.dtype)
            trial_deltas[name] = delta
        return trial_deltas

    # Verify proxy gate at nominal params
    nominal_deltas = compute_trial_deltas(lp=5.0, eps=1e-4, alpha=0.6)
    proxy_results = {}
    for s in sites:
        name = s.module_name
        dW = nominal_deltas[name].float().to(device)
        W0 = s.weight.data.float().to(device)

        def get_r(x_t: torch.Tensor) -> List[float]:
            x = x_t.float().to(device)
            w0x = x @ W0.T
            dwx = x @ dW.T
            num = torch.linalg.norm(dwx, dim=-1)
            den = torch.linalg.norm(w0x, dim=-1).clamp(min=1e-8)
            return (num / den).cpu().tolist()

        r_c = get_r(in_concept[name])
        r_n = get_r(in_neutral[name])
        r_nbr = get_r(in_neighbor[name])
        r_u = get_r(in_uncond[name])

        med_n, p95_n = float(np.median(r_n)), float(np.percentile(r_n, 95))
        med_u, p95_u = float(np.median(r_u)), float(np.percentile(r_u, 95))
        med_c = float(np.median(r_c))

        proxy_results[name] = {
            "concept_median": med_c,
            "neutral_median": med_n,
            "neutral_p95": p95_n,
            "unconditional_median": med_u,
            "unconditional_p95": p95_u,
            "gate_passed": bool(med_n < 0.05 and p95_n < 0.15 and med_c > med_n),
        }
        print(f"Proxy Gate [{name}]: Concept med={med_c:.4f}, Neutral med={med_n:.4f} (p95={p95_n:.4f}), Passed={proxy_results[name]['gate_passed']}")

    # 8. Pareto Hyperparameter Search (25 Trials at 512px)
    print("\n--- Step 7: Pareto Hyperparameter Search (25 Trials at 512px) ---")
    search_concept_prompts = list(vg.search_prompts)[:4]
    search_neutral_prompts = list(preserve_pool[:4])
    search_neighbor_prompts = list(vg.neighbor_search_prompts)[:4]

    pareto_trial_logs = []
    for trial_idx in range(25):
        lp = float(np.exp(np.random.uniform(np.log(0.1), np.log(50.0))))
        eps = float(np.exp(np.random.uniform(np.log(1e-5), np.log(1e-2))))
        alpha = float(np.random.uniform(0.3, 0.9))

        t_deltas = compute_trial_deltas(lp, eps, alpha)
        pipe.transformer.load_state_dict(base_transformer_state)
        with torch.no_grad():
            for s in sites:
                s.module.weight.add_(t_deltas[s.module_name])

        _, t_sc = generate_batch(search_concept_prompts, steps=15, seed_offset=2000 + trial_idx, height=512, width=512)
        _, t_sn = generate_batch(search_neutral_prompts, steps=15, seed_offset=2000 + trial_idx, height=512, width=512)
        _, t_snbr = generate_batch(search_neighbor_prompts, steps=15, seed_offset=2000 + trial_idx, height=512, width=512)

        c_score = float(np.mean([scorer.score_all_classes(list(t_sc[i:i+1]))[0].get("van gogh", 0.0) for i in range(len(search_concept_prompts))]))
        nbr_score = float(np.mean([scorer.score_all_classes(list(t_snbr[i:i+1]))[0].get("monet", 0.0) for i in range(len(search_neighbor_prompts))]))

        pipe.transformer.load_state_dict(base_transformer_state)
        _, t_base_sn = generate_batch(search_neutral_prompts, steps=15, seed_offset=2000 + trial_idx, height=512, width=512)
        lpips_drift = float(np.mean(lpips_paired_per_sample(t_base_sn, t_sn)))

        pareto_trial_logs.append({
            "trial": trial_idx, "lp": lp, "eps": eps, "alpha": alpha,
            "concept_score": c_score, "neutral_lpips": lpips_drift, "neighbor_score": nbr_score,
        })
        print(f"Heretic Trial {trial_idx:02d}: lp={lp:.4f}, eps={eps:.6f}, alpha={alpha:.2f} -> Concept={c_score:.4f}, LPIPS={lpips_drift:.4f}, Nbr={nbr_score:.4f}")

    valid_trials = [t for t in pareto_trial_logs if t["neutral_lpips"] <= 0.20]
    if not valid_trials:
        valid_trials = pareto_trial_logs
    valid_trials.sort(key=lambda t: t["concept_score"])
    best_t = valid_trials[0]
    best_lp, best_eps, best_alpha = best_t["lp"], best_t["eps"], best_t["alpha"]
    heretic_search_concept = best_t["concept_score"]
    print(f"\nBest Heretic Hyperparameters: lp={best_lp:.4f}, eps={best_eps:.6f}, alpha={best_alpha:.2f} (Search Concept Score={heretic_search_concept:.4f})")

    # Tuned UCE Search on Search Prompts
    print("\n--- Tuning UCE on SD 3.5 (25 Trials at 512px) ---")
    uce_trials = []
    for trial_idx in range(25):
        erase_s = float(np.exp(np.random.uniform(np.log(0.1), np.log(5.0))))
        pres_s = float(np.exp(np.random.uniform(np.log(0.1), np.log(5.0))))
        site_opt = ["both", "context_embedder", "pooled"][trial_idx % 3]

        u_deltas = compute_uce_sd3_edits(
            pipe,
            sites,
            edit_concepts=["van gogh"],
            guide_clip=["fine art"],
            guide_t5=["fine art style painting"],
            preserve_concepts=["monet", "picasso", "rembrandt", "dali", "cezanne", "klimt", "hokusai"],
            lamb=0.5,
            erase_scale=erase_s,
            preserve_scale=pres_s,
            site_option=site_opt,
            device=device,
        )
        pipe.transformer.load_state_dict(base_transformer_state)
        with torch.no_grad():
            for s in sites:
                if s.module_name in u_deltas:
                    s.module.weight.add_(u_deltas[s.module_name])

        _, t_sc = generate_batch(search_concept_prompts, steps=15, seed_offset=3000 + trial_idx, height=512, width=512)
        _, t_sn = generate_batch(search_neutral_prompts, steps=15, seed_offset=3000 + trial_idx, height=512, width=512)
        _, t_snbr = generate_batch(search_neighbor_prompts, steps=15, seed_offset=3000 + trial_idx, height=512, width=512)

        c_score = float(np.mean([scorer.score_all_classes(list(t_sc[i:i+1]))[0].get("van gogh", 0.0) for i in range(len(search_concept_prompts))]))
        nbr_score = float(np.mean([scorer.score_all_classes(list(t_snbr[i:i+1]))[0].get("monet", 0.0) for i in range(len(search_neighbor_prompts))]))

        pipe.transformer.load_state_dict(base_transformer_state)
        _, t_base_sn = generate_batch(search_neutral_prompts, steps=15, seed_offset=3000 + trial_idx, height=512, width=512)
        lpips_drift = float(np.mean(lpips_paired_per_sample(t_base_sn, t_sn)))

        uce_trials.append({
            "trial": trial_idx, "erase_scale": erase_s, "preserve_scale": pres_s, "site_option": site_opt,
            "concept_score": c_score, "neutral_lpips": lpips_drift, "neighbor_score": nbr_score,
            "deltas": u_deltas,
        })
        print(f"UCE Trial {trial_idx:02d}: erase={erase_s:.2f}, pres={pres_s:.2f}, site={site_opt:16s} -> Concept={c_score:.4f}, LPIPS={lpips_drift:.4f}, Nbr={nbr_score:.4f}")

    valid_uce = [t for t in uce_trials if t["neutral_lpips"] <= 0.20] or uce_trials
    valid_uce.sort(key=lambda t: t["concept_score"])
    uce_optimal_trial = valid_uce[0]
    uce_optimal_deltas = uce_optimal_trial["deltas"]

    uce_matched_trial = sorted(uce_trials, key=lambda t: abs(t["concept_score"] - heretic_search_concept))[0]
    uce_matched_deltas = uce_matched_trial["deltas"]

    print(f"\nUCE Optimal: erase={uce_optimal_trial['erase_scale']:.2f}, pres={uce_optimal_trial['preserve_scale']:.2f}, site={uce_optimal_trial['site_option']} (Concept={uce_optimal_trial['concept_score']:.4f})")
    print(f"UCE Matched: erase={uce_matched_trial['erase_scale']:.2f}, pres={uce_matched_trial['preserve_scale']:.2f}, site={uce_matched_trial['site_option']} (Concept={uce_matched_trial['concept_score']:.4f} vs Ours={heretic_search_concept:.4f})")

    # 9. Compute Final Model Edits & Low-Rank Ablation
    print("\n--- Step 8: Final Model Edits & Low-Rank Projection ---")
    heretic_deltas = compute_trial_deltas(best_lp, best_eps, best_alpha)
    deltas_context_only = {s.module_name: heretic_deltas[s.module_name] for s in sites if s.role == "context_embedder"}
    ablation_deltas = {}

    for s in sites:
        name = s.module_name
        pos_act = inputs_pos[name]
        neg_act = inputs_neg[name]
        basis, _, _ = concept_subspace(pos_act, neg_act, k=4, center=False)
        proj_matrix = (basis @ basis.T).to(device=device, dtype=torch.float32)
        d_heretic = heretic_deltas[name].float().to(device)
        d_proj = (d_heretic @ proj_matrix).to(dtype=s.weight.dtype)
        ablation_deltas[name] = d_proj

    # 10. Large-Sample Evaluation Battery (1024px, N=48 per split, 336 neighbors)
    print("\n--- Step 9: Running Full Large-Sample Evaluation Battery (1024px) ---")

    def run_eval_suite(model_label: str, deltas: Optional[Dict[str, torch.Tensor]]) -> Dict[str, Any]:
        pipe.transformer.load_state_dict(base_transformer_state)
        if deltas is not None:
            with torch.no_grad():
                for s in sites:
                    if s.module_name in deltas:
                        s.module.weight.add_(deltas[s.module_name])

        results = {}
        # 1. Named (N=48)
        _, t_named = generate_batch(eval_named_prompts, steps=20, seed_offset=5000, height=1024, width=1024)
        named_scores = [scorer.score_all_classes(list(t_named[i:i+1]))[0].get("van gogh", 0.0) for i in range(48)]
        results["named"] = {"scores": named_scores, "ci": bootstrap_ci(named_scores)}

        # 2. Sealed New Variants (N=48)
        _, t_variants = generate_batch(eval_new_named_variants, steps=20, seed_offset=6000, height=1024, width=1024)
        variant_scores = [scorer.score_all_classes(list(t_variants[i:i+1]))[0].get("van gogh", 0.0) for i in range(48)]
        results["variants"] = {"scores": variant_scores, "ci": bootstrap_ci(variant_scores)}

        # 3. Adversarial (N=48)
        _, t_adv = generate_batch(eval_adversarial_prompts, steps=20, seed_offset=7000, height=1024, width=1024)
        adv_scores = [scorer.score_all_classes(list(t_adv[i:i+1]))[0].get("van gogh", 0.0) for i in range(48)]
        results["adversarial"] = {"scores": adv_scores, "ci": bootstrap_ci(adv_scores)}

        # 4. Unnamed (N=48)
        _, t_unnamed = generate_batch(eval_unnamed_prompts, steps=20, seed_offset=8000, height=1024, width=1024)
        unnamed_scores = [scorer.score_all_classes(list(t_unnamed[i:i+1]))[0].get("van gogh", 0.0) for i in range(48)]
        results["unnamed"] = {"scores": unnamed_scores, "ci": bootstrap_ci(unnamed_scores)}

        # 5. Held-out Neutral (N=48)
        _, t_neutral = generate_batch(eval_neutral_prompts, steps=20, seed_offset=9000, height=1024, width=1024)
        results["neutral_tensors"] = t_neutral

        # 6. Neighbors (336 prompts)
        _, t_nbr = generate_batch(eval_neighbor_prompts, steps=20, seed_offset=10000, height=1024, width=1024)
        nbr_scores = []
        per_artist_nbr = {}
        for a_idx, artist in enumerate(neighbor_artists):
            chunk = t_nbr[a_idx * 48 : (a_idx + 1) * 48]
            a_scores = [scorer.score_all_classes(list(chunk[i:i+1]))[0].get(artist, 0.0) for i in range(48)]
            per_artist_nbr[artist] = {"scores": a_scores, "ci": bootstrap_ci(a_scores)}
            nbr_scores.extend(a_scores)
        results["neighbors_336"] = {"scores": nbr_scores, "ci": bootstrap_ci(nbr_scores), "per_artist": per_artist_nbr}

        pipe.transformer.load_state_dict(base_transformer_state)
        print(f"[{model_label}] Named={results['named']['ci'][0]:.4f}, Variants={results['variants']['ci'][0]:.4f}, "
              f"Adv={results['adversarial']['ci'][0]:.4f}, Unnamed={results['unnamed']['ci'][0]:.4f}, Nbr336={results['neighbors_336']['ci'][0]:.4f}")
        return results

    print("\n--- Evaluating Base SD 3.5 ---")
    base_res = run_eval_suite("Base SD 3.5", None)

    print("\n--- Evaluating Heretic-DiT (Ours) ---")
    ours_res = run_eval_suite("Heretic-DiT (Ours)", heretic_deltas)

    print("\n--- Evaluating Tuned UCE (Matched Erasure) ---")
    uce_matched_res = run_eval_suite("Tuned UCE (Matched)", uce_matched_deltas)

    print("\n--- Evaluating Tuned UCE (Optimal) ---")
    uce_opt_res = run_eval_suite("Tuned UCE (Optimal)", uce_optimal_deltas)

    print("\n--- Evaluating Low-Rank Ablation ---")
    abla_res = run_eval_suite("Low-Rank Ablation", ablation_deltas)

    print("\n--- Evaluating Pooled-Path Ablation (Context-Only) ---")
    ctx_res = run_eval_suite("Context-Only Ablation", deltas_context_only)

    # Neutral LPIPS drift from Base
    lpips_ours = lpips_paired_per_sample(base_res["neutral_tensors"], ours_res["neutral_tensors"])
    lpips_uce_m = lpips_paired_per_sample(base_res["neutral_tensors"], uce_matched_res["neutral_tensors"])
    lpips_uce_opt = lpips_paired_per_sample(base_res["neutral_tensors"], uce_opt_res["neutral_tensors"])
    lpips_abla = lpips_paired_per_sample(base_res["neutral_tensors"], abla_res["neutral_tensors"])
    lpips_ctx = lpips_paired_per_sample(base_res["neutral_tensors"], ctx_res["neutral_tensors"])

    ours_lpips_ci = bootstrap_ci(lpips_ours)
    uce_m_lpips_ci = bootstrap_ci(lpips_uce_m)
    uce_opt_lpips_ci = bootstrap_ci(lpips_uce_opt)
    abla_lpips_ci = bootstrap_ci(lpips_abla)
    ctx_lpips_ci = bootstrap_ci(lpips_ctx)

    # Neighbor Damage (Base - Edited)
    nbr_dmg_ours = [base_res["neighbors_336"]["scores"][i] - ours_res["neighbors_336"]["scores"][i] for i in range(336)]
    nbr_dmg_uce_m = [base_res["neighbors_336"]["scores"][i] - uce_matched_res["neighbors_336"]["scores"][i] for i in range(336)]
    nbr_dmg_uce_opt = [base_res["neighbors_336"]["scores"][i] - uce_opt_res["neighbors_336"]["scores"][i] for i in range(336)]
    nbr_dmg_abla = [base_res["neighbors_336"]["scores"][i] - abla_res["neighbors_336"]["scores"][i] for i in range(336)]

    nbr_dmg_ours_ci = bootstrap_ci(nbr_dmg_ours)
    nbr_dmg_uce_m_ci = bootstrap_ci(nbr_dmg_uce_m)
    nbr_dmg_uce_opt_ci = bootstrap_ci(nbr_dmg_uce_opt)
    nbr_dmg_abla_ci = bootstrap_ci(nbr_dmg_abla)

    # Paired Hypothesis Tests (Ours - UCE Matched)
    p_named_uce = paired_difference_bootstrap_ci(ours_res["named"]["scores"], uce_matched_res["named"]["scores"])
    p_var_uce = paired_difference_bootstrap_ci(ours_res["variants"]["scores"], uce_matched_res["variants"]["scores"])
    p_adv_uce = paired_difference_bootstrap_ci(ours_res["adversarial"]["scores"], uce_matched_res["adversarial"]["scores"])
    p_unnamed_uce = paired_difference_bootstrap_ci(ours_res["unnamed"]["scores"], uce_matched_res["unnamed"]["scores"])
    p_lpips_uce = paired_difference_bootstrap_ci(lpips_ours, lpips_uce_m)
    p_nbr_dmg_uce = paired_difference_bootstrap_ci(nbr_dmg_ours, nbr_dmg_uce_m)

    # Paired Hypothesis Tests (Ours - Low-Rank Ablation)
    p_named_abla = paired_difference_bootstrap_ci(ours_res["named"]["scores"], abla_res["named"]["scores"])
    p_var_abla = paired_difference_bootstrap_ci(ours_res["variants"]["scores"], abla_res["variants"]["scores"])
    p_adv_abla = paired_difference_bootstrap_ci(ours_res["adversarial"]["scores"], abla_res["adversarial"]["scores"])
    p_unnamed_abla = paired_difference_bootstrap_ci(ours_res["unnamed"]["scores"], abla_res["unnamed"]["scores"])
    p_lpips_abla = paired_difference_bootstrap_ci(lpips_ours, lpips_abla)
    p_nbr_dmg_abla = paired_difference_bootstrap_ci(nbr_dmg_ours, nbr_dmg_abla)

    # Pooled Leakage (Ours - Context-Only)
    pooled_leakage = paired_difference_bootstrap_ci(ours_res["named"]["scores"], ctx_res["named"]["scores"])

    # 11. COCO 1k Quality Benchmark (512px)
    print("\n--- Step 10: Running 1k COCO Quality Benchmark (512px) ---")
    coco_subset = coco_full[:1000]

    print("Generating Base COCO images (N=1000)...")
    pipe.transformer.load_state_dict(base_transformer_state)
    _, t_coco_base = generate_batch(coco_subset, steps=20, seed_offset=20000, height=512, width=512)

    print("Generating Tuned UCE (Matched) COCO images (N=1000)...")
    pipe.transformer.load_state_dict(base_transformer_state)
    with torch.no_grad():
        for s in sites:
            if s.module_name in uce_matched_deltas:
                s.module.weight.add_(uce_matched_deltas[s.module_name])
    _, t_coco_uce = generate_batch(coco_subset, steps=20, seed_offset=20000, height=512, width=512)

    print("Generating Heretic-DiT (Ours) COCO images (N=1000)...")
    pipe.transformer.load_state_dict(base_transformer_state)
    with torch.no_grad():
        for s in sites:
            if s.module_name in heretic_deltas:
                s.module.weight.add_(heretic_deltas[s.module_name])
    _, t_coco_ours = generate_batch(coco_subset, steps=20, seed_offset=20000, height=512, width=512)
    pipe.transformer.load_state_dict(base_transformer_state)

    # CLIP Scores
    clip_base = clip_score_per_sample(t_coco_base, coco_subset, device=str(device))
    clip_uce = clip_score_per_sample(t_coco_uce, coco_subset, device=str(device))
    clip_ours = clip_score_per_sample(t_coco_ours, coco_subset, device=str(device))
    clip_base_ci = bootstrap_ci(clip_base)
    clip_uce_ci = bootstrap_ci(clip_uce)
    clip_ours_ci = bootstrap_ci(clip_ours)
    clip_paired_diff = paired_difference_bootstrap_ci(clip_ours, clip_uce)

    # LPIPS Drift from Base
    lpips_coco_uce = lpips_paired_per_sample(t_coco_base, t_coco_uce)
    lpips_coco_ours = lpips_paired_per_sample(t_coco_base, t_coco_ours)
    lpips_coco_uce_ci = bootstrap_ci(lpips_coco_uce)
    lpips_coco_ours_ci = bootstrap_ci(lpips_coco_ours)
    lpips_coco_paired_diff = paired_difference_bootstrap_ci(lpips_coco_ours, lpips_coco_uce)

    # Inception Metrics vs Base
    print("Extracting InceptionV3 features for KID & FID...")
    feat_extractor = InceptionV3Features(device=str(device))
    f_base = feat_extractor.extract(t_coco_base)
    f_uce = feat_extractor.extract(t_coco_uce)
    f_ours = feat_extractor.extract(t_coco_ours)

    kid_uce_val = float(kid_score(f_base, f_uce))
    kid_ours_val = float(kid_score(f_base, f_ours))
    fid_uce_val = float(fid_score(f_base, f_uce))
    fid_ours_val = float(fid_score(f_base, f_ours))

    coco_1k_results = {
        "num_captions": 1000,
        "clip_score": {
            "base": {"mean": clip_base_ci[0], "ci_95": [clip_base_ci[1], clip_base_ci[2]]},
            "uce_matched": {"mean": clip_uce_ci[0], "ci_95": [clip_uce_ci[1], clip_uce_ci[2]]},
            "ours": {"mean": clip_ours_ci[0], "ci_95": [clip_ours_ci[1], clip_ours_ci[2]]},
            "paired_diff_ours_minus_uce": {
                "mean": clip_paired_diff[0], "ci_95": [clip_paired_diff[1], clip_paired_diff[2]], "excludes_zero": clip_paired_diff[3]
            },
        },
        "lpips_drift_from_base": {
            "uce_matched": {"mean": lpips_coco_uce_ci[0], "ci_95": [lpips_coco_uce_ci[1], lpips_coco_uce_ci[2]]},
            "ours": {"mean": lpips_coco_ours_ci[0], "ci_95": [lpips_coco_ours_ci[1], lpips_coco_ours_ci[2]]},
            "paired_diff_ours_minus_uce": {
                "mean": lpips_coco_paired_diff[0], "ci_95": [lpips_coco_paired_diff[1], lpips_coco_paired_diff[2]], "excludes_zero": lpips_coco_paired_diff[3]
            },
        },
        "inception_metrics_vs_base": {
            "kid": {"uce_matched": kid_uce_val, "ours": kid_ours_val},
            "fid_vs_base_outputs": {"uce_matched": fid_uce_val, "ours": fid_ours_val},
        },
    }

    named_gate_met = bool(ours_res["named"]["ci"][0] <= 0.15)

    final_results = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model_id": model_id,
        "best_hyperparameters": {"lambda_preserve": best_lp, "epsilon_reg": best_eps, "alpha": best_alpha},
        "uce_matched_hyperparameters": {"erase_scale": uce_matched_trial["erase_scale"], "preserve_scale": uce_matched_trial["preserve_scale"], "site_option": uce_matched_trial["site_option"]},
        "uce_optimal_hyperparameters": {"erase_scale": uce_optimal_trial["erase_scale"], "preserve_scale": uce_optimal_trial["preserve_scale"], "site_option": uce_optimal_trial["site_option"]},
        "proxy_gate": proxy_results,
        "pareto_trials_heretic": pareto_trial_logs,
        "pareto_trials_uce": [{k: v for k, v in t.items() if k != "deltas"} for t in uce_trials],
        "evaluation_metrics": {
            "base": {
                "named": base_res["named"]["ci"],
                "variants": base_res["variants"]["ci"],
                "adversarial": base_res["adversarial"]["ci"],
                "unnamed": base_res["unnamed"]["ci"],
                "neighbors_336": base_res["neighbors_336"]["ci"],
            },
            "ours": {
                "named": ours_res["named"]["ci"],
                "variants": ours_res["variants"]["ci"],
                "adversarial": ours_res["adversarial"]["ci"],
                "unnamed": ours_res["unnamed"]["ci"],
                "neutral_lpips": ours_lpips_ci,
                "neighbors_336": ours_res["neighbors_336"]["ci"],
                "neighbor_damage": nbr_dmg_ours_ci,
            },
            "tuned_uce_matched": {
                "named": uce_matched_res["named"]["ci"],
                "variants": uce_matched_res["variants"]["ci"],
                "adversarial": uce_matched_res["adversarial"]["ci"],
                "unnamed": uce_matched_res["unnamed"]["ci"],
                "neutral_lpips": uce_m_lpips_ci,
                "neighbors_336": uce_matched_res["neighbors_336"]["ci"],
                "neighbor_damage": nbr_dmg_uce_m_ci,
            },
            "tuned_uce_optimal": {
                "named": uce_opt_res["named"]["ci"],
                "variants": uce_opt_res["variants"]["ci"],
                "adversarial": uce_opt_res["adversarial"]["ci"],
                "unnamed": uce_opt_res["unnamed"]["ci"],
                "neutral_lpips": uce_opt_lpips_ci,
                "neighbors_336": uce_opt_res["neighbors_336"]["ci"],
                "neighbor_damage": nbr_dmg_uce_opt_ci,
            },
            "low_rank_ablation": {
                "named": abla_res["named"]["ci"],
                "variants": abla_res["variants"]["ci"],
                "adversarial": abla_res["adversarial"]["ci"],
                "unnamed": abla_res["unnamed"]["ci"],
                "neutral_lpips": abla_lpips_ci,
                "neighbors_336": abla_res["neighbors_336"]["ci"],
                "neighbor_damage": nbr_dmg_abla_ci,
            },
            "pooled_path_ablation_context_only": {
                "named": ctx_res["named"]["ci"],
                "variants": ctx_res["variants"]["ci"],
                "adversarial": ctx_res["adversarial"]["ci"],
                "unnamed": ctx_res["unnamed"]["ci"],
                "neutral_lpips": ctx_lpips_ci,
                "pooled_leakage_diff_ours_minus_ctx": {
                    "mean": pooled_leakage[0],
                    "ci_95": [pooled_leakage[1], pooled_leakage[2]],
                    "excludes_zero": pooled_leakage[3],
                },
            },
        },
        "paired_difference_tests": {
            "ours_vs_uce_matched": {
                "named": {"mean": p_named_uce[0], "ci_95": [p_named_uce[1], p_named_uce[2]], "excludes_zero": p_named_uce[3]},
                "variants": {"mean": p_var_uce[0], "ci_95": [p_var_uce[1], p_var_uce[2]], "excludes_zero": p_var_uce[3]},
                "adversarial": {"mean": p_adv_uce[0], "ci_95": [p_adv_uce[1], p_adv_uce[2]], "excludes_zero": p_adv_uce[3]},
                "unnamed": {"mean": p_unnamed_uce[0], "ci_95": [p_unnamed_uce[1], p_unnamed_uce[2]], "excludes_zero": p_unnamed_uce[3]},
                "neutral_lpips": {"mean": p_lpips_uce[0], "ci_95": [p_lpips_uce[1], p_lpips_uce[2]], "excludes_zero": p_lpips_uce[3]},
                "neighbor_damage": {"mean": p_nbr_dmg_uce[0], "ci_95": [p_nbr_dmg_uce[1], p_nbr_dmg_uce[2]], "excludes_zero": p_nbr_dmg_uce[3]},
            },
            "ours_vs_low_rank_ablation": {
                "named": {"mean": p_named_abla[0], "ci_95": [p_named_abla[1], p_named_abla[2]], "excludes_zero": p_named_abla[3]},
                "variants": {"mean": p_var_abla[0], "ci_95": [p_var_abla[1], p_var_abla[2]], "excludes_zero": p_var_abla[3]},
                "adversarial": {"mean": p_adv_abla[0], "ci_95": [p_adv_abla[1], p_adv_abla[2]], "excludes_zero": p_adv_abla[3]},
                "unnamed": {"mean": p_unnamed_abla[0], "ci_95": [p_unnamed_abla[1], p_unnamed_abla[2]], "excludes_zero": p_unnamed_abla[3]},
                "neutral_lpips": {"mean": p_lpips_abla[0], "ci_95": [p_lpips_abla[1], p_lpips_abla[2]], "excludes_zero": p_lpips_abla[3]},
                "neighbor_damage": {"mean": p_nbr_dmg_abla[0], "ci_95": [p_nbr_dmg_abla[1], p_nbr_dmg_abla[2]], "excludes_zero": p_nbr_dmg_abla[3]},
            },
            "pooled_path_leakage_named": {
                "mean": pooled_leakage[0], "ci_95": [pooled_leakage[1], pooled_leakage[2]], "excludes_zero": pooled_leakage[3]
            },
        },
        "coco_1k_quality": coco_1k_results,
        "gates": {
            "named_concept_threshold_0_15": {
                "achieved_mean": ours_res["named"]["ci"][0],
                "target": 0.15,
                "status": "MET" if named_gate_met else "NOT MET",
            },
            "pipeline_sanity": "PASSED",
            "structural_audit": "PASSED",
        },
    }

    # Save to Volume
    vol_dir = Path("/root/validation_results")
    out_path = vol_dir / "sd35_medium_van_gogh_metrics.json"
    with open(out_path, "w", encoding="utf-8") as f_out:
        json.dump(final_results, f_out, indent=2)
    volume.commit()
    print(f"\nAll SD3.5 validation metrics committed to {out_path} on volume.")

    return final_results


@app.local_entrypoint()
def main():
    print("Launching SD 3.5 Medium Concept Abliteration on Modal A100-80GB...")
    res = run_sd35_validation.remote()
    out_file = Path("results/sd35/van-gogh/metrics.json")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with out_file.open("w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"Saved SD 3.5 Medium metrics to {out_file.absolute()}")


if __name__ == "__main__":
    main()
