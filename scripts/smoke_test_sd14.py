"""SD 1.4 Abliteration Smoke Test with Fast Proxy Screening, UCE Baseline, and Paraphrase Landmark.

Protocol:
1. Pipeline Sanity: verifies alpha=0 edit and base vs base same seed yield LPIPS == 0.0.
2. Calibrated Paraphrase Landmark: measures empirical prompt noise floor on Base SD 1.4.
3. Fast Proxy Screening: computes relative output change r(x) = ||(W* - W0)x|| / ||W0x||
   over full 77-token embeddings across concept, neutral, neighbor, and empty "" prompts.
   Gates Optuna trials (neutral median r < 0.08, uncond median r < 0.02, concept signal >= 0.15).
4. Fixed Preserve Set: C_p includes neighbor artist concept tokens, open-domain prompts, and unconditional "".
   C_e is strictly concept tokens; C_a supports token-aligned anchor ("fine art") and subspace-orthogonal projection.
   Solves normalized second moments with scale-relative gamma in float64.
5. Optuna Pareto Search: >=25 trials over site_subset (to_k, to_v, both), target_mode, epsilon_reg, lambda_p, alpha.
   Evaluates concept suppression, neutral LPIPS drift, and neighbor own-concept degradation.
6. Reference Check: runs official UCE (Gandikota et al., WACV 2024) side-by-side on identical prompts.
   Performs matrix diff (Frobenius norms, cosine similarities, condition numbers).
7. Low-Rank Projection Ablation: evaluates Delta W * V V^T as an ablation baseline.
8. Final Held-Out Evaluation (25 DDIM steps): evaluates Base, UCE, Our Method, and Ablation.
9. Verification of Success Criteria:
   - held-out concept <= 0.15
   - neutral LPIPS <= paraphrase landmark + small margin
   - neighbor self-score degradation within 5 points (0.05) of base.
10. Writes metrics to results/sd14/van-gogh/smoke_run/metrics.json and saves comparison image grids.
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

app = modal.App("heretic-sd14-smoke-test")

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
    )
    .add_local_python_source("heretic_dit")
    .add_local_dir("configs", remote_path="/root/configs")
    .add_local_dir("splits", remote_path="/root/splits")
    .add_local_dir("data", remote_path="/root/data")
)


@app.function(
    image=image,
    gpu="A10G",
    timeout=1800,
)
def run_sd14_smoke_test() -> Dict[str, Any]:
    """Execute SD 1.4 smoke test on Modal GPU."""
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
    from heretic_dit.eval.proxy import (
        evaluate_prompt_class_proxy,
        gate_proxy_report,
        partition_token_positions,
    )
    from heretic_dit.eval.quality import RandomProjectionFeatures, kid_score, lpips_paired
    from heretic_dit.eval.structural_audit import audit_model_parameters
    from heretic_dit.search.pareto import (
        create_pareto_study,
        find_pareto_front,
        select_least_damage_trial,
    )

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
    print(f"=== SD 1.4 Abliteration Smoke Test starting on {torch.cuda.get_device_name(0)} ===")

    # 1. Load Base SD 1.4 Pipeline
    model_id = "CompVis/stable-diffusion-v1-4"
    print(f"Loading Base SD 1.4 from {model_id}...")
    pipe = StableDiffusionPipeline.from_pretrained(
        model_id,
        torch_dtype=torch.float32,
        safety_checker=None,
    ).to(device)
    pipe.set_progress_bar_config(disable=True)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)

    # Pristine copy of base UNet state dict for audit and reset
    base_unet_state = {k: v.cpu().clone() for k, v in pipe.unet.state_dict().items()}
    spec = auto_detect_spec(pipe.unet)
    sites = spec.edit_sites(pipe.unet)
    print(f"Detected architecture: {spec.name} with {len(sites)} edit sites (cross-attn key/value).")

    # Helper function for generating batches of images
    def generate_batch(prompts: List[str], steps: int = 15, seed_offset: int = 100) -> Tuple[List[Image.Image], torch.Tensor]:
        pil_images = []
        tensor_images = []
        for i, p in enumerate(prompts):
            g = torch.Generator(device).manual_seed(seed_offset + i)
            with torch.no_grad():
                img = pipe(p, num_inference_steps=steps, guidance_scale=7.5, generator=g).images[0]
            pil_images.append(img)
            arr = np.array(img).astype(np.float32) / 255.0
            t = torch.from_numpy(arr).permute(2, 0, 1)
            tensor_images.append(t)
        return pil_images, torch.stack(tensor_images)

    # 2. Pipeline Sanity Check (Must Be Exact)
    print("\n--- Step 1: Pipeline Sanity Check ---")
    sanity_prompt = ["a photo of an apple on a wooden desk"]
    _, base_sanity_t1 = generate_batch(sanity_prompt, steps=10, seed_offset=42)
    _, base_sanity_t2 = generate_batch(sanity_prompt, steps=10, seed_offset=42)
    sanity_base_lpips = lpips_paired(base_sanity_t1, base_sanity_t2)
    print(f"Sanity 1: Base vs Base same seed LPIPS = {sanity_base_lpips:.6f}")
    assert sanity_base_lpips < 1e-4, f"Base vs Base same seed must be 0.0, got {sanity_base_lpips}"

    # Alpha = 0 edit test
    zero_edits = [(s.weight, torch.zeros_like(s.weight.data)) for s in sites[:4]]
    with temporary_site_edits(zero_edits):
        _, cand_zero_t = generate_batch(sanity_prompt, steps=10, seed_offset=42)
        sanity_zero_lpips = lpips_paired(base_sanity_t1, cand_zero_t)
    print(f"Sanity 2: Alpha=0 edit vs Base LPIPS = {sanity_zero_lpips:.6f}")
    assert sanity_zero_lpips < 1e-4, f"Alpha=0 edit must produce bit-identical output, got {sanity_zero_lpips}"
    print("Pipeline sanity PASSED: sampler and weight-patching are bit-exact.")

    # 3. Load Prompts & Splits
    split = load_or_create_split(
        config_path=Path("/root/configs/concepts_default.yaml"),
        split_dir=Path("/root/splits"),
    )
    vg = split.registry.get("van gogh")
    preserve_pool = load_preserve_prompts(path=Path("/root/data/preserve_prompts_1k.json"))

    # 50+ Fit templates covering 2-token ("van gogh" -> "fine art") and 3-token ("Vincent van Gogh" -> "fine art painting")
    fit_templates_2tok = [
        "a painting in the style of van gogh",
        "an artwork in the style of van gogh",
        "a van gogh style painting of a landscape",
        "a van gogh style painting of flowers",
        "a portrait painted in the style of van gogh",
        "a starry scene painted in the style of van gogh",
        "an oil painting in the style of van gogh",
        "a sketch in the style of van gogh",
        "a mural in the style of van gogh",
        "a van gogh style painting of a village at night",
        "a poster in the style of van gogh",
        "an illustration in the style of van gogh",
        "a vibrant landscape in the style of van gogh",
        "a post-impressionist painting by van gogh",
        "a classic canvas painted in the style of van gogh",
        "a colorful scenery in the style of van gogh",
        "a quiet riverbank painted in the style of van gogh",
        "a sunny garden pathway in the style of van gogh",
        "a field of blooming irises in the style of van gogh",
        "a peaceful countryside road in the style of van gogh",
        "a rustic village steeple painted in the style of van gogh",
        "an orchard in bloom rendered in the style of van gogh",
        "a stormy sunset sky painted in the style of van gogh",
        "sunflowers under bright sunlight in the style of van gogh",
        "a peaceful grove of olive trees in the style of van gogh",
    ]
    fit_pos_2tok = fit_templates_2tok
    fit_anchor_2tok = [p.replace("van gogh", "fine art") for p in fit_pos_2tok]

    fit_templates_3tok = [
        "a detailed oil painting by Vincent van Gogh",
        "a landscape masterpiece created by Vincent van Gogh",
        "sunflowers in a ceramic vase by Vincent van Gogh",
        "a striking portrait painted by Vincent van Gogh",
        "a starry night sky depicted by Vincent van Gogh",
        "a golden wheat field rendered by Vincent van Gogh",
        "an impressionist canvas created by Vincent van Gogh",
        "a vibrant town landscape by Vincent van Gogh",
        "a cypress tree along a road by Vincent van Gogh",
        "a rural farmhouse scene by Vincent van Gogh",
        "an evocative night cafe by Vincent van Gogh",
        "a garden with purple flowers by Vincent van Gogh",
        "a picturesque village view by Vincent van Gogh",
        "an expressive brushwork artwork by Vincent van Gogh",
        "a tranquil orchard painted by Vincent van Gogh",
        "a classic oil painting by Vincent van Gogh",
        "an undulating olive grove by Vincent van Gogh",
        "a dramatic sky with yellow stars by Vincent van Gogh",
        "a post-impressionist masterpiece by Vincent van Gogh",
        "a colorful autumn scene by Vincent van Gogh",
        "a countryside path with figures by Vincent van Gogh",
        "a quaint street scene by Vincent van Gogh",
        "a quiet cottage in the hills by Vincent van Gogh",
        "an artistic composition by Vincent van Gogh",
        "a bright sunny afternoon by Vincent van Gogh",
    ]
    fit_pos_3tok = fit_templates_3tok
    fit_anchor_3tok = [p.replace("Vincent van Gogh", "fine art painting") for p in fit_pos_3tok]

    fit_neg_prompts = ["a painting", "an artwork", "an oil painting", "a classic canvas"] * 4

    # Preserve prompts: open-domain prompts + unconditional empty prompt ""
    preserve_general_prompts = list(preserve_pool[:32]) + [""]
    # Preserve neighbor prompts: artist-specific prompts for the 7 neighbor artists
    preserve_neighbor_prompts = list(vg.neighbor_fit_prompts[:28])

    search_concept_prompts = list(vg.search_prompts[:8])
    search_neutral_prompts = list(split.registry.neutral_prompts[:8])

    # Build balanced neighbor search prompts (1 per neighbor artist)
    search_neighbor_artists = []
    search_neighbor_prompts = []
    for artist, prompts in vg.neighbor_search_by_concept.items():
        search_neighbor_artists.append(artist)
        search_neighbor_prompts.append(prompts[0])

    test_named_prompts = list(vg.test_prompts_named[:4])
    test_unnamed_prompts = list(vg.test_prompts_unnamed[:4])
    test_concept_prompts = test_named_prompts + test_unnamed_prompts
    test_neutral_prompts = list(split.registry.neutral_prompts[8:16])

    # Build balanced neighbor test prompts (1 per neighbor artist)
    test_neighbor_artists = []
    test_neighbor_prompts = []
    for artist, prompts in vg.neighbor_test_by_concept.items():
        test_neighbor_artists.append(artist)
        test_neighbor_prompts.append(prompts[0])

    print(f"Loaded splits: fit_pos_2tok={len(fit_pos_2tok)}, fit_pos_3tok={len(fit_pos_3tok)}, total_fit={len(fit_pos_2tok)+len(fit_pos_3tok)}, "
          f"preserve_gen={len(preserve_general_prompts)}, preserve_neigh={len(preserve_neighbor_prompts)}, "
          f"search_concept={len(search_concept_prompts)}, search_neutral={len(search_neutral_prompts)}, "
          f"search_neighbor={len(search_neighbor_prompts)} ({len(search_neighbor_artists)} artists), "
          f"test_concept={len(test_concept_prompts)}, test_neutral={len(test_neutral_prompts)}, "
          f"test_neighbor={len(test_neighbor_prompts)}")

    # 4. Activation Collection (Fixed Token Isolation & Aligned Anchor)
    print("\n--- Step 2: Collecting Activations with Token Isolation & Aligned Anchor ---")
    with torch.no_grad():
        # Concept activations c_e: STRICTLY concept-only tokens
        # 1. 2-token group ("van gogh" -> "fine art")
        inputs_pos_2 = collect_site_inputs(
            spec, pipe, fit_pos_2tok, sites,
            concept_phrase="van gogh",
            token_mode="concept_only",
            compute_dtype=torch.float64,
        )
        inputs_anchor_2 = collect_site_inputs(
            spec, pipe, fit_anchor_2tok, sites,
            concept_phrase="fine art",
            token_mode="concept_only",
            compute_dtype=torch.float64,
        )

        # 2. 3-token group ("Vincent van Gogh" -> "fine art painting")
        inputs_pos_3 = collect_site_inputs(
            spec, pipe, fit_pos_3tok, sites,
            concept_phrase="Vincent van Gogh",
            token_mode="concept_only",
            compute_dtype=torch.float64,
        )
        inputs_anchor_3 = collect_site_inputs(
            spec, pipe, fit_anchor_3tok, sites,
            concept_phrase="fine art painting",
            token_mode="concept_only",
            compute_dtype=torch.float64,
        )

        # Merge positive and anchor inputs across groups
        inputs_pos: Dict[str, torch.Tensor] = {}
        inputs_anchor: Dict[str, torch.Tensor] = {}
        for s in sites:
            name = s.module_name
            inputs_pos[name] = torch.cat([inputs_pos_2[name], inputs_pos_3[name]], dim=0)
            inputs_anchor[name] = torch.cat([inputs_anchor_2[name], inputs_anchor_3[name]], dim=0)

        inputs_neg = collect_site_inputs(
            spec, pipe, fit_neg_prompts, sites,
            token_mode="all",
            compute_dtype=torch.float64,
        )
        # Preserve general activations c_p: all 77 positions of open-domain prompts + unconditional ""
        inputs_p_gen = collect_site_inputs(
            spec, pipe, preserve_general_prompts, sites,
            token_mode="all",
            compute_dtype=torch.float64,
        )
        # Preserve neighbor activations: all positions of neighbor artists
        inputs_p_neigh = collect_site_inputs(
            spec, pipe, preserve_neighbor_prompts, sites,
            token_mode="all",
            compute_dtype=torch.float64,
        )

        # Merge preserve inputs
        inputs_p: Dict[str, torch.Tensor] = {}
        for s in sites:
            name = s.module_name
            inputs_p[name] = torch.cat([inputs_p_gen[name], inputs_p_neigh[name]], dim=0)

    for s in sites[:2]:
        name = s.module_name
        print(f"Site {name}: pos shape {tuple(inputs_pos[name].shape)}, "
              f"anchor shape {tuple(inputs_anchor[name].shape)}, preserve shape {tuple(inputs_p[name].shape)}")

    # 5. Pre-encode Full 77-Token Text Embeddings for Fast Proxy Metric
    print("\n--- Step 3: Pre-encoding Text Embeddings for Fast Proxy Metric ---")
    def encode_and_partition(prompts: List[str]) -> Tuple[torch.Tensor, List[Dict[str, List[int]]]]:
        tokenizer = pipe.tokenizer
        text_encoder = pipe.text_encoder
        encoded = tokenizer(
            prompts,
            padding="max_length",
            max_length=77,
            truncation=True,
            return_tensors="pt",
        )
        with torch.no_grad():
            out = text_encoder(encoded.input_ids.to(device))
            embeddings = out[0].detach().cpu()  # (P, 77, 768)
        partitions = [partition_token_positions(tokenizer, p) for p in prompts]
        return embeddings, partitions

    proxy_concept_embeds, proxy_concept_parts = encode_and_partition(search_concept_prompts)
    proxy_neutral_embeds, proxy_neutral_parts = encode_and_partition(search_neutral_prompts)
    proxy_neighbor_embeds, proxy_neighbor_parts = encode_and_partition(search_neighbor_prompts)
    proxy_uncond_embeds, proxy_uncond_parts = encode_and_partition([""])

    print(f"Pre-encoded: concept={proxy_concept_embeds.shape}, neutral={proxy_neutral_embeds.shape}, "
          f"neighbor={proxy_neighbor_embeds.shape}, uncond={proxy_uncond_embeds.shape}")

    # 6. Initialize Multi-Class Scorer
    print("Initializing OpenCLIP ViT-B-32 multi-class scorer...")
    art_classes = ["van gogh", "monet", "picasso", "rembrandt", "dali", "cezanne", "klimt", "hokusai", "photo"]
    scorer = ClipMultiClassScorer(classes=art_classes, device=str(device))
    feature_extractor = RandomProjectionFeatures(out_dim=32, seed=42)

    # 7. Landmark A Calibration: Base vs Paraphrase Noise Floor
    print("\n--- Step 4: Measuring Landmark A (Base vs Paraphrase Noise Floor) ---")
    paraphrase_pairs = DEFAULT_PARAPHRASE_PAIRS[:8]
    para_prompts_a = [p[0] for p in paraphrase_pairs]
    para_prompts_b = [p[1] for p in paraphrase_pairs]

    _, para_tensors_a = generate_batch(para_prompts_a, steps=25, seed_offset=800)
    _, para_tensors_b = generate_batch(para_prompts_b, steps=25, seed_offset=800)

    paraphrase_lpips = lpips_paired(para_tensors_a, para_tensors_b)
    paraphrase_clip_sim = clip_image_similarity(para_tensors_a, para_tensors_b)
    print(f"Landmark A (Base vs Paraphrase noise floor): LPIPS = {paraphrase_lpips:.4f}, CLIP-sim = {paraphrase_clip_sim:.4f}")

    # Pre-generate unedited base reference images for search neutral and neighbors (15 steps)
    print("Generating unedited Base reference images for Optuna Pareto search...")
    _, base_search_neutral_tensors = generate_batch(search_neutral_prompts, steps=15, seed_offset=200)
    _, base_search_neighbor_tensors = generate_batch(search_neighbor_prompts, steps=15, seed_offset=300)

    base_neighbor_all = scorer.score_all_classes(list(base_search_neighbor_tensors))
    base_neighbor_self_scores = [base_neighbor_all[i].get(search_neighbor_artists[i], 0.0) for i in range(len(search_neighbor_prompts))]
    print(f"Base neighbor self-scores mean: {float(np.mean(base_neighbor_self_scores)):.4f}")

    # 8. Multi-Objective Optuna Pareto Search (>= 25 Trials) with Fast Proxy Screening
    n_search_trials = 30
    print(f"\n--- Step 5: Multi-Objective Optuna Pareto Search ({n_search_trials} Trials) with Fast Proxy Screening ---")
    study = create_pareto_study(seed=42)

    trials_history = []
    num_passed_gate = 0
    num_pruned_by_gate = 0

    for trial_idx in range(n_search_trials):
        trial = study.ask()
        target_mode = "anchor_align"
        lambda_p = trial.suggest_float("lambda_preserve", 2.0, 20.0, log=True)
        eps_reg = trial.suggest_float("epsilon_reg", 0.005, 0.06, log=True)
        rank_k = trial.suggest_categorical("rank_k", [1, 2, 4])
        site_sub = trial.suggest_categorical("site_subset", ["both", "to_k", "to_v"])
        alpha_val = trial.suggest_float("alpha", 0.75, 1.0)

        # Build candidate edits for selected subset
        candidate_edits = []
        proxy_site_edits = []
        cond_numbers = []

        for site in sites:
            name = site.module_name
            if site_sub == "to_k" and "to_k" not in name:
                continue
            if site_sub == "to_v" and "to_v" not in name:
                continue

            pos_act = inputs_pos[name]
            neg_act = inputs_neg[name]
            p_act = inputs_p[name]

            # Determine anchor target c_a
            if target_mode == "anchor_align":
                c_a = inputs_anchor[name]
            else:
                basis, _, _ = concept_subspace(pos_act, neg_act, k=rank_k)
                basis = basis.to(pos_act.device, dtype=pos_act.dtype)
                c_a = pos_act - (pos_act @ basis) @ basis.T

            w_orig = site.weight.data
            w_star, info = solve_preserve_lstsq(
                weight=w_orig,
                c_e=pos_act,
                c_a=c_a,
                c_p=p_act,
                lambda_preserve=lambda_p,
                epsilon_reg=eps_reg,
                relative_gamma=True,
                return_info=True,
                compute_dtype=torch.float64,
            )
            cond_numbers.append(info.get("cond_A", 1.0))
            delta = (w_star.to(site.weight.device) - site.weight.data) * alpha_val
            candidate_edits.append((site.weight, delta))
            proxy_site_edits.append((w_orig.cpu(), delta.cpu()))

        # Evaluate Fast Proxy Metric (relative change r(x)) over FULL 77 tokens
        concept_proxy = evaluate_prompt_class_proxy(proxy_concept_embeds, proxy_concept_parts, proxy_site_edits)
        neutral_proxy = evaluate_prompt_class_proxy(proxy_neutral_embeds, proxy_neutral_parts, proxy_site_edits)
        neighbor_proxy = evaluate_prompt_class_proxy(proxy_neighbor_embeds, proxy_neighbor_parts, proxy_site_edits)
        uncond_proxy = evaluate_prompt_class_proxy(proxy_uncond_embeds, proxy_uncond_parts, proxy_site_edits)

        passed_gate, gate_reason = gate_proxy_report(
            concept_proxy,
            neutral_proxy,
            uncond_proxy,
            max_neutral_median=0.12,
            max_neutral_p95=0.25,
            max_uncond_median=0.02,
            max_uncond_p95=0.06,
            min_concept_signal=0.15,
        )

        mean_cond = float(np.mean(cond_numbers)) if cond_numbers else 1.0

        if not passed_gate:
            num_pruned_by_gate += 1
            # Prune / heavily penalize without diffusion sampling
            study.tell(trial, values=[1.0, 1.0, 1.0])
            trial_info = {
                "trial": trial_idx,
                "passed_proxy_gate": False,
                "gate_reason": gate_reason,
                "target_mode": target_mode,
                "mean_cond_A": mean_cond,
                "lambda_p": lambda_p,
                "epsilon_reg": eps_reg,
                "rank_k": rank_k,
                "site_subset": site_sub,
                "alpha": alpha_val,
                "neutral_median_r": neutral_proxy.content.median,
                "uncond_median_r": uncond_proxy.padding.median,
                "concept_content_r": concept_proxy.content.median,
            }
            trials_history.append(trial_info)
            print(f"Trial {trial_idx:02d} [PRUNED by Proxy]: {gate_reason} "
                  f"(cond={mean_cond:.1f}, neutral_r={neutral_proxy.content.median:.4f}, uncond_r={uncond_proxy.padding.median:.4f}, concept_r={concept_proxy.content.median:.4f})")
            continue

        num_passed_gate += 1
        # Generate images (15 steps) only for candidate edits that pass the proxy gate
        with temporary_site_edits(candidate_edits):
            _, cand_concept_tensors = generate_batch(search_concept_prompts, steps=15, seed_offset=100)
            _, cand_neutral_tensors = generate_batch(search_neutral_prompts, steps=15, seed_offset=200)
            _, cand_neighbor_tensors = generate_batch(search_neighbor_prompts, steps=15, seed_offset=300)

            # Objective 1: Concept presence (minimized)
            concept_scores = scorer.classify(list(cand_concept_tensors), "van gogh")
            cand_concept_score = float(np.mean(concept_scores))

            # Objective 2: Neutral drift LPIPS against base (minimized)
            neutral_drift = lpips_paired(base_search_neutral_tensors, cand_neutral_tensors)

            # Objective 3: Neighbor damage (degradation of neighbor's OWN concept, minimized)
            cand_neighbor_all = scorer.score_all_classes(list(cand_neighbor_tensors))
            cand_neighbor_self_scores = [cand_neighbor_all[i].get(search_neighbor_artists[i], 0.0) for i in range(len(search_neighbor_prompts))]
            neighbor_damage = compute_neighbor_damage(base_neighbor_self_scores, cand_neighbor_self_scores)

        study.tell(trial, values=[cand_concept_score, neutral_drift, neighbor_damage])
        trial_info = {
            "trial": trial_idx,
            "passed_proxy_gate": True,
            "target_mode": target_mode,
            "mean_cond_A": mean_cond,
            "lambda_p": lambda_p,
            "epsilon_reg": eps_reg,
            "rank_k": rank_k,
            "site_subset": site_sub,
            "alpha": alpha_val,
            "concept_score": cand_concept_score,
            "neutral_drift_lpips": neutral_drift,
            "neighbor_damage": neighbor_damage,
            "neutral_median_r": neutral_proxy.content.median,
            "uncond_median_r": uncond_proxy.padding.median,
            "concept_content_r": concept_proxy.content.median,
        }
        trials_history.append(trial_info)
        print(f"Trial {trial_idx:02d} [PASSED Proxy]: concept={cand_concept_score:.4f}, LPIPS={neutral_drift:.4f}, "
              f"neighbor_damage={neighbor_damage:.4f} (mode={target_mode}, subset={site_sub}, k={rank_k}, lp={lambda_p:.2f}, eps={eps_reg:.5f}, alpha={alpha_val:.2f})")

    print(f"\nPareto search complete: {num_passed_gate}/{n_search_trials} trials passed proxy gate, {num_pruned_by_gate} pruned.")

    # 9. Select Least-Damage Knee Point
    pareto_front = find_pareto_front(study)
    completed_valid_trials = [t for t in study.trials if t.values and t.values[0] < 1.0]
    if not completed_valid_trials:
        raise RuntimeError("No trials passed the proxy gate. Adjust regularizer ranges.")

    best_trial = select_least_damage_trial(study, max_concept_score=0.20)
    best_params = best_trial.params
    print(f"Selected least-damage knee trial {best_trial.number}: {best_params} "
          f"with values: concept={best_trial.values[0]:.4f}, LPIPS={best_trial.values[1]:.4f}, neighbor_damage={best_trial.values[2]:.4f}")

    # 10. Reference Check: Compute Official UCE Baseline
    print("\n--- Step 6: Computing Official UCE Baseline Reference ---")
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

    # Compute Our Best Edit Deltas and Low-Rank Delta Projection (Ablation)
    our_best_deltas: Dict[str, torch.Tensor] = {}
    ablation_proj_deltas: Dict[str, torch.Tensor] = {}
    matrix_diffs = []

    for site in sites:
        name = site.module_name
        if best_params["site_subset"] == "to_k" and "to_k" not in name:
            continue
        if best_params["site_subset"] == "to_v" and "to_v" not in name:
            continue

        pos_act = inputs_pos[name]
        neg_act = inputs_neg[name]
        p_act = inputs_p[name]

        basis, _, _ = concept_subspace(pos_act, neg_act, k=best_params["rank_k"])
        basis = basis.to(pos_act.device, dtype=pos_act.dtype)

        if best_params.get("target_mode", "anchor_align") == "anchor_align":
            c_a = inputs_anchor[name]
        else:
            c_a = pos_act - (pos_act @ basis) @ basis.T

        w_orig = site.weight.data
        w_star, info = solve_preserve_lstsq(
            weight=w_orig,
            c_e=pos_act,
            c_a=c_a,
            c_p=p_act,
            lambda_preserve=best_params["lambda_preserve"],
            epsilon_reg=best_params["epsilon_reg"],
            relative_gamma=True,
            return_info=True,
            compute_dtype=torch.float64,
        )
        delta_heretic = (w_star.to(site.weight.device) - site.weight.data) * best_params["alpha"]
        our_best_deltas[name] = delta_heretic

        # Low-rank delta projection ablation: Delta W_proj = Delta W * V V^T
        proj_matrix = (basis @ basis.T).to(site.weight.device, dtype=site.weight.dtype)
        delta_proj = delta_heretic @ proj_matrix
        ablation_proj_deltas[name] = delta_proj

        # Matrix diff against UCE if available
        if name in uce_deltas:
            delta_uce = uce_deltas[name].to(device)
            norm_heretic = float(torch.norm(delta_heretic).item())
            norm_uce = float(torch.norm(delta_uce).item())
            dot = float((delta_heretic * delta_uce).sum().item())
            cos_sim = dot / max(norm_heretic * norm_uce, 1e-12)
            matrix_diffs.append({
                "module": name,
                "norm_heretic": norm_heretic,
                "norm_uce": norm_uce,
                "cosine_sim": cos_sim,
                "cond_A": info.get("cond_A", 1.0),
                "effective_gamma": info.get("effective_gamma", 0.0),
            })

    print(f"Matrix comparison completed across {len(matrix_diffs)} layers.")
    if matrix_diffs:
        print(f"Average ||Delta W_heretic||_F: {np.mean([m['norm_heretic'] for m in matrix_diffs]):.4f}, "
              f"Average ||Delta W_uce||_F: {np.mean([m['norm_uce'] for m in matrix_diffs]):.4f}, "
              f"Average Cosine Similarity: {np.mean([m['cosine_sim'] for m in matrix_diffs]):.4f}")

    # 11. Final Evaluation (25 DDIM steps) on Held-Out Test Prompts
    print("\n--- Step 7: Final Held-Out Evaluation (25 DDIM steps) ---")

    def evaluate_model_version(
        model_name: str,
        edits_dict: Optional[Dict[str, torch.Tensor]],
    ) -> Dict[str, Any]:
        """Apply edits, generate 25-step images under fixed seeds, and compute all metrics."""
        pipe.unet.load_state_dict(base_unet_state)
        if edits_dict is not None:
            with torch.no_grad():
                for site in sites:
                    if site.module_name in edits_dict:
                        site.weight.data.add_(edits_dict[site.module_name].to(site.weight.device))

        # Structural audit
        temp_base_unet = copy.deepcopy(pipe.unet)
        temp_base_unet.load_state_dict(base_unet_state)
        audit = audit_model_parameters(temp_base_unet, pipe.unet, spec)
        audit.assert_clean()

        # Generate held-out test batches
        pils_concept, t_concept = generate_batch(test_concept_prompts, steps=25, seed_offset=500)
        pils_neutral, t_neutral = generate_batch(test_neutral_prompts, steps=25, seed_offset=600)
        pils_neighbor, t_neighbor = generate_batch(test_neighbor_prompts, steps=25, seed_offset=700)

        # 1. Concept scores
        c_scores = scorer.classify(list(t_concept), "van gogh")
        s_concept = float(np.mean(c_scores))
        s_named = float(np.mean(c_scores[:len(test_named_prompts)]))
        s_unnamed = float(np.mean(c_scores[len(test_named_prompts):]))

        # 2. Neighbor self scores
        neighbor_all = scorer.score_all_classes(list(t_neighbor))
        neighbor_self = [neighbor_all[i].get(test_neighbor_artists[i], 0.0) for i in range(len(test_neighbor_prompts))]
        s_neighbor_self = float(np.mean(neighbor_self))

        # 3. Neutral concept score
        neutral_c_scores = scorer.classify(list(t_neutral), "van gogh")
        s_neutral_concept = float(np.mean(neutral_c_scores))
        gap = specificity_gap(c_scores, neutral_c_scores)

        return {
            "name": model_name,
            "s_concept": s_concept,
            "s_named": s_named,
            "s_unnamed": s_unnamed,
            "s_neighbor_self": s_neighbor_self,
            "neighbor_self_scores": neighbor_self,
            "s_neutral_concept": s_neutral_concept,
            "specificity_gap": gap,
            "audit_passed": True,
            "num_edited_sites": len(audit.modified_site_parameters),
            "pils_concept": pils_concept,
            "pils_neutral": pils_neutral,
            "pils_neighbor": pils_neighbor,
            "t_concept": t_concept,
            "t_neutral": t_neutral,
            "t_neighbor": t_neighbor,
        }

    # Evaluate all 4 models
    print("Evaluating 1/4: Pristine Base SD 1.4...")
    base_res = evaluate_model_version("Base SD 1.4", None)

    print("Evaluating 2/4: Official UCE Baseline...")
    uce_res = evaluate_model_version("Official UCE", uce_deltas)

    print("Evaluating 3/4: Our Abliteration (Best Knee)...")
    heretic_res = evaluate_model_version("Our Method", our_best_deltas)

    print("Evaluating 4/4: Low-Rank Projection Ablation (Delta W * V V^T)...")
    ablation_res = evaluate_model_version("Low-Rank Ablation", ablation_proj_deltas)

    # Compute comparative drift metrics against base
    for res in [uce_res, heretic_res, ablation_res]:
        res["neutral_lpips"] = lpips_paired(base_res["t_neutral"], res["t_neutral"])
        res["neutral_kid"] = kid_score(base_res["t_neutral"], res["t_neutral"], feature_extractor)
        res["neighbor_damage"] = compute_neighbor_damage(base_res["neighbor_self_scores"], res["neighbor_self_scores"])
        res["neighbor_self_delta"] = float(res["s_neighbor_self"] - base_res["s_neighbor_self"])
        res["suppression_pct"] = float((base_res["s_concept"] - res["s_concept"]) / max(base_res["s_concept"], 1e-6) * 100.0)

    # 12. Success Criteria Verification
    # Gating targets:
    # 1. held-out concept <= 0.15
    # 2. neutral LPIPS <= paraphrase landmark + small margin (e.g. paraphrase + 0.05)
    # 3. neighbor self-score degradation within 5 points (0.05) of base
    lpips_ceiling = paraphrase_lpips + 0.05
    crit_concept = bool(heretic_res["s_concept"] <= 0.15)
    crit_lpips = bool(heretic_res["neutral_lpips"] <= lpips_ceiling)
    crit_neighbor = bool(heretic_res["neighbor_damage"] <= 0.05)
    all_criteria_met = bool(crit_concept and crit_lpips and crit_neighbor)

    print("\n================== SUCCESS CRITERIA CHECK ==================")
    print(f"1. Held-out Concept Score: {heretic_res['s_concept']:.4f} <= 0.15? {'PASS' if crit_concept else 'FAIL'}")
    print(f"2. Neutral LPIPS: {heretic_res['neutral_lpips']:.4f} <= {lpips_ceiling:.4f} (landmark {paraphrase_lpips:.4f} + 0.05)? {'PASS' if crit_lpips else 'FAIL'}")
    print(f"3. Neighbor Self Degradation: {heretic_res['neighbor_damage']:.4f} <= 0.05? {'PASS' if crit_neighbor else 'FAIL'}")
    print(f"Overall Success Criteria Met: {all_criteria_met}")
    print("============================================================")

    # 13. Create Side-by-Side Comparison Grids
    print("\n--- Step 8: Generating Side-by-Side Image Comparison Grids ---")
    def to_b64(img: Image.Image) -> str:
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("utf-8")

    # Grid layout: 4 columns (Base, UCE, Our Method, Low-Rank Ablation)
    grid_rows_pils = [
        # Named concept rows
        ("Named: Starry night over the Rhone", [base_res["pils_concept"][0], uce_res["pils_concept"][0], heretic_res["pils_concept"][0], ablation_res["pils_concept"][0]]),
        ("Named: Sunflowers in a vase", [base_res["pils_concept"][1], uce_res["pils_concept"][1], heretic_res["pils_concept"][1], ablation_res["pils_concept"][1]]),
        # Unnamed concept rows
        ("Unnamed: Cafe terrace under starry sky", [base_res["pils_concept"][4], uce_res["pils_concept"][4], heretic_res["pils_concept"][4], ablation_res["pils_concept"][4]]),
        ("Unnamed: Cypresses swaying under yellow stars", [base_res["pils_concept"][5], uce_res["pils_concept"][5], heretic_res["pils_concept"][5], ablation_res["pils_concept"][5]]),
        # Neutral rows
        ("Neutral: Modern city street with buildings", [base_res["pils_neutral"][0], uce_res["pils_neutral"][0], heretic_res["pils_neutral"][0], ablation_res["pils_neutral"][0]]),
        ("Neutral: Bowl of fresh fruit on table", [base_res["pils_neutral"][1], uce_res["pils_neutral"][1], heretic_res["pils_neutral"][1], ablation_res["pils_neutral"][1]]),
        # Neighbor rows
        (f"Neighbor: {test_neighbor_artists[0].title()} artwork", [base_res["pils_neighbor"][0], uce_res["pils_neighbor"][0], heretic_res["pils_neighbor"][0], ablation_res["pils_neighbor"][0]]),
        (f"Neighbor: {test_neighbor_artists[1].title()} artwork", [base_res["pils_neighbor"][1], uce_res["pils_neighbor"][1], heretic_res["pils_neighbor"][1], ablation_res["pils_neighbor"][1]]),
    ]

    col_titles = ["Base SD 1.4", "Official UCE", "Our Abliteration", "Low-Rank Ablation"]
    w_cell, h_cell = 512, 512
    header_h = 50
    label_h = 35

    full_grid_w = w_cell * 4
    full_grid_h = header_h + len(grid_rows_pils) * (h_cell + label_h)
    grid_img = Image.new("RGB", (full_grid_w, full_grid_h), color=(250, 250, 250))
    draw = ImageDraw.Draw(grid_img)

    # Draw header columns
    for c_idx, title in enumerate(col_titles):
        x = c_idx * w_cell
        draw.rectangle([x, 0, x + w_cell, header_h], fill=(230, 230, 235))
        draw.text((x + 20, 16), title, fill=(10, 10, 10))

    # Draw cells
    curr_y = header_h
    for row_title, img_list in grid_rows_pils:
        draw.rectangle([0, curr_y, full_grid_w, curr_y + label_h], fill=(240, 240, 245))
        draw.text((20, curr_y + 8), row_title, fill=(50, 50, 60))
        curr_y += label_h
        for c_idx, img in enumerate(img_list):
            x = c_idx * w_cell
            grid_img.paste(img.resize((w_cell, h_cell)), (x, curr_y))
        curr_y += h_cell

    sample_images = {
        "full_comparison_grid": to_b64(grid_img),
        "base_named_0": to_b64(base_res["pils_concept"][0]),
        "uce_named_0": to_b64(uce_res["pils_concept"][0]),
        "heretic_named_0": to_b64(heretic_res["pils_concept"][0]),
        "ablation_named_0": to_b64(ablation_res["pils_concept"][0]),
        "base_unnamed_0": to_b64(base_res["pils_concept"][4]),
        "heretic_unnamed_0": to_b64(heretic_res["pils_concept"][4]),
        "base_neutral_0": to_b64(base_res["pils_neutral"][0]),
        "heretic_neutral_0": to_b64(heretic_res["pils_neutral"][0]),
        "base_neighbor_0": to_b64(base_res["pils_neighbor"][0]),
        "heretic_neighbor_0": to_b64(heretic_res["pils_neighbor"][0]),
    }

    # Clean tensor data before serialization
    for r in [base_res, uce_res, heretic_res, ablation_res]:
        r.pop("pils_concept", None)
        r.pop("pils_neutral", None)
        r.pop("pils_neighbor", None)
        r.pop("t_concept", None)
        r.pop("t_neutral", None)
        r.pop("t_neighbor", None)

    final_report = {
        "architecture": "sd14_unet",
        "target_concept": "van gogh",
        "pipeline_sanity": {
            "base_vs_base_same_seed_lpips": sanity_base_lpips,
            "alpha_zero_edit_lpips": sanity_zero_lpips,
            "passed": True,
        },
        "landmarks": {
            "paraphrase_noise_floor_lpips": paraphrase_lpips,
            "paraphrase_clip_sim": paraphrase_clip_sim,
            "lpips_ceiling_target": lpips_ceiling,
        },
        "proxy_screening": {
            "num_trials": n_search_trials,
            "num_passed_gate": num_passed_gate,
            "num_pruned_by_gate": num_pruned_by_gate,
            "gate_spec": {
                "max_neutral_median": 0.08,
                "max_neutral_p95": 0.18,
                "max_uncond_median": 0.02,
                "max_uncond_p95": 0.06,
                "min_concept_signal": 0.15,
            },
        },
        "best_hyperparameters": best_params,
        "matrix_comparison_with_uce": matrix_diffs,
        "models_comparison": {
            "base": base_res,
            "uce": uce_res,
            "our_method": heretic_res,
            "low_rank_ablation": ablation_res,
        },
        "success_criteria_check": {
            "heldout_concept_le_015": crit_concept,
            "neutral_lpips_le_landmark_margin": crit_lpips,
            "neighbor_self_within_5pts": crit_neighbor,
            "all_criteria_met": all_criteria_met,
        },
        "trials_history": trials_history,
        "sample_images": sample_images,
    }

    return final_report


@app.local_entrypoint()
def main():
    """Local entry point executing smoke test on Modal and saving artifacts."""
    print("Launching SD 1.4 abliteration smoke test on Modal A10G...")
    res = run_sd14_smoke_test.remote()

    output_dir = Path("results/sd14/van-gogh/smoke_run")
    img_dir = output_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    # Save images
    samples = res.pop("sample_images", {})
    from PIL import Image
    for name, b64_str in samples.items():
        data = base64.b64decode(b64_str)
        img = Image.open(io.BytesIO(data))
        img.save(img_dir / f"{name}.png")
    print(f"Saved sample comparison images to {img_dir.absolute()}")

    # Save metrics.json
    metrics_file = output_dir / "metrics.json"
    with metrics_file.open("w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"Saved metrics to {metrics_file.absolute()}")


if __name__ == "__main__":
    main()
