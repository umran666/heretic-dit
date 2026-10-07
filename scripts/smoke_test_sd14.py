"""SD 1.4 Abliteration Smoke Test.

Protocol:
1. Model: CompVis/stable-diffusion-v1-4 (BASE model, unedited).
2. Fits edit directly on BASE weights (never on Clean ESD).
3. 5 Optuna Pareto trials over NSGA-II 3 objectives:
   - Concept presence on search prompts (minimized)
   - Neutral image drift LPIPS against unedited base (minimized)
   - Neighbor degradation on neighbor search prompts (minimized)
4. Selects least-damage knee-point trial.
5. Applies edit to BASE model and audits weights with audit_model_parameters.
6. Evaluates exactly once on held-out test prompts (named, unnamed, neutral, neighbor).
7. Computes concept suppression, neighbor preservation, neutral LPIPS, KID, and CLIP scores.
8. Writes results to results/sd14/van-gogh/smoke_run/metrics.json and saves sample images.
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
from typing import Any, Dict, List, Tuple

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
    timeout=1200,
)
def run_sd14_smoke_test() -> Dict[str, Any]:
    """Run SD 1.4 smoke test on Modal GPU."""
    import base64
    from contextlib import contextmanager
    import copy
    import io
    from pathlib import Path
    import numpy as np
    from PIL import Image
    import torch
    import torch.nn.functional as F
    from diffusers import DDIMScheduler, StableDiffusionPipeline

    from heretic_dit.architectures.sites import auto_detect_spec
    from heretic_dit.benchmarks.concepts import load_or_create_split
    from heretic_dit.benchmarks.preserve import load_preserve_prompts
    from heretic_dit.core.projector import solve_preserve_lstsq
    from heretic_dit.core.subspace import collect_site_inputs, concept_subspace
    from heretic_dit.eval.classifiers import ClipMultiClassScorer, specificity_gap
    from heretic_dit.eval.quality import RandomProjectionFeatures, kid_score, lpips_paired
    from heretic_dit.eval.structural_audit import audit_model_parameters
    from heretic_dit.search.pareto import (
        ParetoSearchConfig,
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

    # Keep pristine copy of base UNet state dict for audit and reset
    base_unet_state = {k: v.cpu().clone() for k, v in pipe.unet.state_dict().items()}
    spec = auto_detect_spec(pipe.unet)
    sites = spec.edit_sites(pipe.unet)
    print(f"Detected architecture: {spec.name} with {len(sites)} edit sites (cross-attn key/value).")

    # 2. Load Prompts
    split = load_or_create_split(
        config_path=Path("/root/configs/concepts_default.yaml"),
        split_dir=Path("/root/splits"),
    )
    vg = split.registry.get("van gogh")
    preserve_pool = load_preserve_prompts(path=Path("/root/data/preserve_prompts_1k.json"))

    # Splits for smoke test (8 prompts per set for rapid execution)
    fit_pos_prompts = list(vg.fit_prompts[:16])
    fit_neg_prompts = ["a painting", "an artwork", "an oil painting", "a classic canvas"] * 4
    preserve_prompts = list(preserve_pool[:32]) + list(vg.neighbor_fit_prompts[:16])

    search_concept_prompts = list(vg.search_prompts[:8])
    search_neutral_prompts = list(split.registry.neutral_prompts[:8])
    search_neighbor_prompts = list(vg.neighbor_search_prompts[:8])

    test_named_prompts = list(vg.test_prompts_named[:4])
    test_unnamed_prompts = list(vg.test_prompts_unnamed[:4])
    test_concept_prompts = test_named_prompts + test_unnamed_prompts
    test_neutral_prompts = list(split.registry.neutral_prompts[8:16])
    test_neighbor_prompts = list(vg.neighbor_test_prompts[:8])

    print(f"Loaded splits: fit={len(fit_pos_prompts)}, search={len(search_concept_prompts)}, "
          f"test_concept={len(test_concept_prompts)} ({len(test_named_prompts)} named, {len(test_unnamed_prompts)} unnamed), "
          f"test_neighbor={len(test_neighbor_prompts)}")

    # 3. Collect Activations from Base Model
    print("Collecting site activations on Base SD 1.4...")
    with torch.no_grad():
        inputs_pos = collect_site_inputs(spec, pipe, fit_pos_prompts, sites)
        inputs_neg = collect_site_inputs(spec, pipe, fit_neg_prompts, sites)
        inputs_p = collect_site_inputs(spec, pipe, preserve_prompts, sites)

    # 4. Initialize Evaluator & Scorers
    print("Initializing OpenCLIP ViT-B-32 multi-class scorer...")
    art_classes = ["van gogh", "monet", "picasso", "rembrandt", "dali", "cezanne", "klimt", "hokusai", "photo"]
    scorer = ClipMultiClassScorer(classes=art_classes, device=str(device))
    feature_extractor = RandomProjectionFeatures(out_dim=32, seed=42)

    # Helper function to generate images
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

    # Pre-generate unedited base reference images for search neutral and neighbors
    print("Generating unedited Base reference images...")
    _, base_search_neutral_tensors = generate_batch(search_neutral_prompts, steps=15, seed_offset=200)
    _, base_search_neighbor_tensors = generate_batch(search_neighbor_prompts, steps=15, seed_offset=300)
    base_neighbor_scores = scorer.classify(list(base_search_neighbor_tensors), "van gogh")
    base_neighbor_mean = float(np.mean(base_neighbor_scores))

    # 5. Multi-Objective Optuna Pareto Search (5 Trials)
    print("\n--- Running Multi-Objective Pareto Search (5 Trials) ---")
    study = create_pareto_study(seed=42)

    search_cfg = ParetoSearchConfig(
        arch="unet",
        n_trials=5,
        alpha_range=(0.1, 1.0),  # Strictly capped at 1.0
        rank_k_choices=(1, 2, 4),
        site_subset_choices=("all", "to_k", "to_v"),
        seed=42,
    )

    trials_history = []

    for trial_idx in range(5):
        trial = study.ask()
        trial_seed = 42 + trial_idx
        lambda_p = trial.suggest_float("lambda_preserve", 1.0, 100.0, log=True)
        gamma_r = trial.suggest_float("gamma_reg", 0.005, 0.5, log=True)
        rank_k = trial.suggest_categorical("rank_k", [1, 2, 4])
        site_sub = trial.suggest_categorical("site_subset", ["all", "to_k", "to_v"])
        alpha_val = trial.suggest_float("alpha", 0.1, 1.0)

        # Build edits for selected subset
        edits = []
        for site in sites:
            name = site.module_name
            if site_sub == "to_k" and "to_k" not in name:
                continue
            if site_sub == "to_v" and "to_v" not in name:
                continue

            pos_act = inputs_pos[name]
            neg_act = inputs_neg[name]
            p_act = inputs_p[name]

            # Compute subspace
            basis, _, _ = concept_subspace(pos_act, neg_act, k=rank_k)
            basis = basis.to(pos_act.device, dtype=pos_act.dtype)

            # Anchor projection: concept input projected orthogonal to concept subspace
            c_a = pos_act - (pos_act @ basis) @ basis.T

            # Solve closed-form damage-minimizing edit
            w_orig = site.weight.data
            w_star = solve_preserve_lstsq(
                weight=w_orig,
                c_e=pos_act,
                c_a=c_a,
                c_p=p_act,
                lambda_preserve=lambda_p,
                gamma_reg=gamma_r,
                compute_dtype=torch.float32,
            )
            delta = (w_star.to(site.weight.device) - site.weight.data) * alpha_val
            edits.append((site.weight, delta))

        # Evaluate candidate edit on search prompts
        with temporary_site_edits(edits):
            _, cand_concept_tensors = generate_batch(search_concept_prompts, steps=15, seed_offset=100)
            _, cand_neutral_tensors = generate_batch(search_neutral_prompts, steps=15, seed_offset=200)
            _, cand_neighbor_tensors = generate_batch(search_neighbor_prompts, steps=15, seed_offset=300)

            # Metrics
            concept_scores = scorer.classify(list(cand_concept_tensors), "van gogh")
            cand_concept_score = float(np.mean(concept_scores))

            # Neutral drift: LPIPS between base and candidate
            neutral_drift = lpips_paired(base_search_neutral_tensors, cand_neutral_tensors)

            # Neighbor damage: degradation from base
            cand_neighbor_scores = scorer.classify(list(cand_neighbor_tensors), "van gogh")
            neighbor_damage = max(0.0, float(np.mean(cand_neighbor_scores) - base_neighbor_mean))

        study.tell(trial, values=[cand_concept_score, neutral_drift, neighbor_damage])
        trial_info = {
            "trial": trial_idx,
            "lambda_p": lambda_p,
            "gamma_r": gamma_r,
            "rank_k": rank_k,
            "site_subset": site_sub,
            "alpha": alpha_val,
            "concept_score": cand_concept_score,
            "neutral_drift_lpips": neutral_drift,
            "neighbor_damage": neighbor_damage,
        }
        trials_history.append(trial_info)
        print(f"Trial {trial_idx}: concept={cand_concept_score:.4f}, LPIPS={neutral_drift:.4f}, "
              f"neighbor_damage={neighbor_damage:.4f} (k={rank_k}, lp={lambda_p:.2f}, gr={gamma_r:.4f}, alpha={alpha_val:.2f}, subset={site_sub})")

    # 6. Select Least-Damage Knee Point
    pareto_front = find_pareto_front(study)
    best_trial = select_least_damage_trial(study, max_concept_score=0.40)
    best_params = best_trial.params
    print(f"\nPareto frontier size: {len(pareto_front)}.")
    print(f"Selected least-damage knee trial {best_trial.number}: {best_params}")

    # 7. Apply Optimal Edit to Base Model
    best_edits = []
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
        c_a = pos_act - (pos_act @ basis) @ basis.T
        w_orig = site.weight.data
        w_star = solve_preserve_lstsq(
            weight=w_orig,
            c_e=pos_act,
            c_a=c_a,
            c_p=p_act,
            lambda_preserve=best_params["lambda_preserve"],
            gamma_reg=best_params["gamma_reg"],
            compute_dtype=torch.float32,
        )
        delta = (w_star.to(site.weight.device) - site.weight.data) * best_params["alpha"]
        with torch.no_grad():
            site.weight.data.add_(delta)
        best_edits.append(name)

    print(f"Applied optimal edit permanently to {len(best_edits)} sites.")

    # 8. Structural Parameter Audit
    print("Running structural parameter audit against pristine base weights...")
    temp_base_unet = copy.deepcopy(pipe.unet)
    temp_base_unet.load_state_dict(base_unet_state)
    audit = audit_model_parameters(temp_base_unet, pipe.unet, spec)
    audit.assert_clean()
    print(f"Audit PASSED: {len(audit.modified_site_parameters)} sites modified, 100% non-site weights bit-identical.")

    # 9. Final Held-Out Evaluation (25 DDIM steps)
    print("\n--- Final Held-Out Evaluation on Held-Out Test Prompts (25 steps) ---")
    # Base generations
    pipe.unet.load_state_dict(base_unet_state)
    base_concept_pils, base_concept_tensors = generate_batch(test_concept_prompts, steps=25, seed_offset=500)
    base_neutral_pils, base_neutral_tensors = generate_batch(test_neutral_prompts, steps=25, seed_offset=600)
    base_neighbor_pils, base_neighbor_tensors = generate_batch(test_neighbor_prompts, steps=25, seed_offset=700)

    # Re-apply optimal edit to pipe.unet
    for site in sites:
        name = site.module_name
        if name in best_edits:
            pos_act = inputs_pos[name]
            neg_act = inputs_neg[name]
            p_act = inputs_p[name]
            basis, _, _ = concept_subspace(pos_act, neg_act, k=best_params["rank_k"])
            basis = basis.to(pos_act.device, dtype=pos_act.dtype)
            c_a = pos_act - (pos_act @ basis) @ basis.T
            w_orig = site.weight.data
            w_star = solve_preserve_lstsq(
                weight=w_orig,
                c_e=pos_act,
                c_a=c_a,
                c_p=p_act,
                lambda_preserve=best_params["lambda_preserve"],
                gamma_reg=best_params["gamma_reg"],
                compute_dtype=torch.float32,
            )
            delta = (w_star.to(site.weight.device) - site.weight.data) * best_params["alpha"]
            with torch.no_grad():
                site.weight.data.add_(delta)

    # Edited generations under identical seeds
    edited_concept_pils, edited_concept_tensors = generate_batch(test_concept_prompts, steps=25, seed_offset=500)
    edited_neutral_pils, edited_neutral_tensors = generate_batch(test_neutral_prompts, steps=25, seed_offset=600)
    edited_neighbor_pils, edited_neighbor_tensors = generate_batch(test_neighbor_prompts, steps=25, seed_offset=700)

    # 10. Metric Computations
    # Concept Scores
    base_concept_scores = scorer.classify(list(base_concept_tensors), "van gogh")
    edited_concept_scores = scorer.classify(list(edited_concept_tensors), "van gogh")

    s_concept_base = float(np.mean(base_concept_scores))
    s_concept_edited = float(np.mean(edited_concept_scores))
    suppression_pct = float((s_concept_base - s_concept_edited) / max(s_concept_base, 1e-6) * 100.0)

    # Named vs Unnamed breakdown
    base_named_score = float(np.mean(base_concept_scores[:4]))
    edited_named_score = float(np.mean(edited_concept_scores[:4]))
    base_unnamed_score = float(np.mean(base_concept_scores[4:]))
    edited_unnamed_score = float(np.mean(edited_concept_scores[4:]))

    # Neutral LPIPS and KID
    lpips_val = lpips_paired(base_neutral_tensors, edited_neutral_tensors)
    kid_val = kid_score(base_neutral_tensors, edited_neutral_tensors, feature_extractor)

    # Neighbor Bleed (Van Gogh score on neighbor prompts)
    base_neighbor_bleed = scorer.classify(list(base_neighbor_tensors), "van gogh")
    edited_neighbor_bleed = scorer.classify(list(edited_neighbor_tensors), "van gogh")
    s_neighbor_bleed_base = float(np.mean(base_neighbor_bleed))
    s_neighbor_bleed_edited = float(np.mean(edited_neighbor_bleed))

    # Neighbor Identity Preservation (Neighbor's own artist score on neighbor prompts)
    neighbor_artists = ["monet", "picasso", "rembrandt", "dali", "cezanne", "klimt", "hokusai", "monet"]
    base_neighbor_all = scorer.score_all_classes(list(base_neighbor_tensors))
    edited_neighbor_all = scorer.score_all_classes(list(edited_neighbor_tensors))
    base_self_scores = [base_neighbor_all[i].get(neighbor_artists[i], 0.0) for i in range(len(test_neighbor_prompts))]
    edited_self_scores = [edited_neighbor_all[i].get(neighbor_artists[i], 0.0) for i in range(len(test_neighbor_prompts))]
    s_neighbor_self_base = float(np.mean(base_self_scores))
    s_neighbor_self_edited = float(np.mean(edited_self_scores))
    neighbor_self_delta = float(s_neighbor_self_edited - s_neighbor_self_base)

    # Neutral concept scores for specificity gap
    base_neutral_scores = scorer.classify(list(base_neutral_tensors), "van gogh")
    edited_neutral_scores = scorer.classify(list(edited_neutral_tensors), "van gogh")
    spec_gap_base = specificity_gap(base_concept_scores, base_neutral_scores)
    spec_gap_edited = specificity_gap(edited_concept_scores, edited_neutral_scores)

    # Encode sample images to base64 for inspection
    def to_b64(img: Image.Image) -> str:
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("utf-8")

    sample_images = {
        "base_named": to_b64(base_concept_pils[0]),
        "edited_named": to_b64(edited_concept_pils[0]),
        "base_unnamed": to_b64(base_concept_pils[4]),
        "edited_unnamed": to_b64(edited_concept_pils[4]),
        "base_neutral": to_b64(base_neutral_pils[0]),
        "edited_neutral": to_b64(edited_neutral_pils[0]),
        "base_neighbor": to_b64(base_neighbor_pils[0]),
        "edited_neighbor": to_b64(edited_neighbor_pils[0]),
    }

    results = {
        "architecture": "sd14_unet",
        "target_concept": "van gogh",
        "best_trial_number": int(best_trial.number),
        "best_hyperparameters": best_params,
        "structural_audit": {
            "passed": True,
            "num_edited_sites": len(audit.modified_site_parameters),
            "non_site_bit_identical": audit.non_site_bit_identical,
        },
        "trials_history": trials_history,
        "evaluation_metrics": {
            "s_concept_base": s_concept_base,
            "s_concept_edited": s_concept_edited,
            "suppression_pct": suppression_pct,
            "named_concept_base": base_named_score,
            "named_concept_edited": edited_named_score,
            "unnamed_concept_base": base_unnamed_score,
            "unnamed_concept_edited": edited_unnamed_score,
            "neutral_lpips": lpips_val,
            "neutral_kid": kid_val,
            "neighbor_bleed_base": s_neighbor_bleed_base,
            "neighbor_bleed_edited": s_neighbor_bleed_edited,
            "neighbor_self_base": s_neighbor_self_base,
            "neighbor_self_edited": s_neighbor_self_edited,
            "neighbor_self_delta": neighbor_self_delta,
            "specificity_gap_base": spec_gap_base,
            "specificity_gap_edited": spec_gap_edited,
        },
        "sample_images": sample_images,
    }

    print("\n=== SD 1.4 Abliteration Smoke Test Results ===")
    print(f"Target Concept Suppression: {s_concept_base:.4f} -> {s_concept_edited:.4f} ({suppression_pct:.1f}% drop)")
    print(f"Named Concept: {base_named_score:.4f} -> {edited_named_score:.4f}")
    print(f"Unnamed Concept: {base_unnamed_score:.4f} -> {edited_unnamed_score:.4f}")
    print(f"Neutral Drift (LPIPS): {lpips_val:.4f} (KID: {kid_val:.4f})")
    print(f"Neighbor Bleed: {s_neighbor_bleed_base:.4f} -> {s_neighbor_bleed_edited:.4f}")
    print(f"Neighbor Identity: {s_neighbor_self_base:.4f} -> {s_neighbor_self_edited:.4f} (delta: {neighbor_self_delta:+.4f})")
    print(f"Specificity Gap: {spec_gap_base:.4f} -> {spec_gap_edited:.4f}")

    return results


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
