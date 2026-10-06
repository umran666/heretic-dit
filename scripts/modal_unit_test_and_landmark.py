"""Modal script: Operator Unit Test, Landmark LPIPS (SD 1.4 vs 1.5), Full Official ESD, Per-Layer Null Cosines, and Value Estimators.

Audits:
1. Unit Test for Re-route Operator:
   - Evaluates isotropic operator vs covariance operator with Oracle k* = W_base @ v1.
   - Verifies whether it reproduces Cell A (~93% recovery).
   - Logs norm ratios ||k*|| / ||W_esd @ v1|| across layers for:
     * Oracle k*
     * Raw Monet heuristic
     * Norm-matched Monet heuristic
     * Null-reflection estimator k* = W_esd @ e_null - (1/eta) * (W_esd @ v1 - W_esd @ e_null)
   - Sweeps beta in [0.0, 0.25, 0.5, 0.75, 1.0] for k*(beta) = (1 - beta) * W_esd @ v1 + beta * k*.
2. Landmark LPIPS:
   - Generates neutral images with SD 1.4 and SD 1.5 (N=48 paired).
   - Computes paired AlexNet LPIPS between SD 1.4 and SD 1.5 as reference standard.
3. Full Official ESD Checkpoint:
   - Loads the complete official checkpoint into all UNet parameters (not just K/V).
   - Measures true erased concept score, neutral score, and neutral LPIPS.
   - Evaluates Oracle SVD ladder on full official checkpoint across k in {1, 4, 16, 32}.
4. Per-Layer Null Cosines:
   - Computes cos(v_style, v1^(l)) for 25 unrelated artistic styles across all 32 cross-attn layers.
   - Computes the empirical null mean and 95th percentile per layer.
   - Overlays Van Gogh Key and Value profiles against the null distribution.
5. UCE with Whitened v_text vs Raw v_text:
   - Compares raw v_text against whitened Sigma^-1 v_text on UCE.
"""

from __future__ import annotations

import copy
import gc
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import modal

app = modal.App("heretic-unit-test-and-landmark")

models_volume = modal.Volume.from_name("heretic-models", create_if_missing=True)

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
    )
    .add_local_python_source("heretic_dit")
)


def paired_bootstrap_metrics(
    s_concept_method: List[float],
    s_neutral_method: List[float],
    s_concept_base: List[float],
    s_neutral_base: List[float],
    s_concept_esd: List[float],
    s_neutral_esd: List[float],
    lpips_method: List[float],
    n_resamples: int = 1000,
    ci: float = 0.95,
) -> Dict[str, Any]:
    import numpy as np

    n = len(s_concept_method)
    indices = np.random.choice(n, size=(n_resamples, n), replace=True)

    c_m = np.array(s_concept_method, dtype=np.float64)
    n_m = np.array(s_neutral_method, dtype=np.float64)
    c_b = np.array(s_concept_base, dtype=np.float64)
    c_e = np.array(s_concept_esd, dtype=np.float64)
    lp = np.array(lpips_method, dtype=np.float64)

    c_m_means = np.mean(c_m[indices], axis=1)
    n_m_means = np.mean(n_m[indices], axis=1)
    c_b_means = np.mean(c_b[indices], axis=1)
    c_e_means = np.mean(c_e[indices], axis=1)
    lp_means = np.mean(lp[indices], axis=1)

    gaps = c_b_means - c_e_means
    recoveries = (c_m_means - c_e_means) / np.maximum(gaps, 1e-6)

    def stats(arr):
        return {
            "mean": float(np.mean(arr)),
            "ci_low": float(np.percentile(arr, (1.0 - ci) / 2.0 * 100.0)),
            "ci_high": float(np.percentile(arr, (1.0 + ci) / 2.0 * 100.0)),
        }

    return {
        "s_concept": stats(c_m_means),
        "s_neutral": stats(n_m_means),
        "specificity_gap": float(np.mean(c_m) - np.mean(n_m)),
        "normalized_recovery": stats(recoveries),
        "lpips_paired": stats(lp_means),
    }


@app.function(
    image=image,
    gpu="A10G",
    volumes={"/root/models": models_volume},
    timeout=5400,
)
def run_unit_tests_and_landmark() -> Dict[str, Any]:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from diffusers import DDIMScheduler, StableDiffusionPipeline
    import lpips
    from safetensors.torch import load_file

    from heretic_dit.eval.classifiers import ClipStyleScorer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Running Diagnostics & Unit Tests on {torch.cuda.get_device_name(0)} ===", flush=True)
    models_dir = Path("/root/models")

    # 1. Load Base SD 1.4 Pipeline
    model_id_14 = "CompVis/stable-diffusion-v1-4"
    print(f"Loading Base SD 1.4 from {model_id_14}...", flush=True)
    pipe_14 = StableDiffusionPipeline.from_pretrained(
        model_id_14,
        torch_dtype=torch.float32,
        safety_checker=None,
    ).to(device)
    pipe_14.set_progress_bar_config(disable=True)
    pipe_14.scheduler = DDIMScheduler.from_config(pipe_14.scheduler.config)

    tokenizer = pipe_14.tokenizer
    text_encoder = pipe_14.text_encoder
    unet_14 = pipe_14.unet
    base_unet_state = {k: v.cpu().clone() for k, v in unet_14.state_dict().items()}

    # 2. Load Erased Checkpoints
    clean_esd_file = models_dir / "clean_esd_x_sd14_van_gogh.safetensors"
    official_esd_file = models_dir / "official_esd_sd14_van_gogh.pt"
    uce_file = models_dir / "uce_sd14_van_gogh.safetensors"

    print(f"Loading Clean ESD-x from {clean_esd_file}...", flush=True)
    clean_esd_state = load_file(str(clean_esd_file))

    print(f"Loading Official ESD-x from {official_esd_file}...", flush=True)
    official_esd_raw = torch.load(str(official_esd_file), map_location="cpu")
    official_esd_full_state = official_esd_raw if not isinstance(official_esd_raw, dict) or "state_dict" not in official_esd_raw else official_esd_raw["state_dict"]

    print(f"Loading UCE from {uce_file}...", flush=True)
    uce_state = load_file(str(uce_file))

    cross_attn_names = [
        name for name, _ in unet_14.named_parameters()
        if "attn2.to_k.weight" in name or "attn2.to_v.weight" in name
    ]

    scorer = ClipStyleScorer(model_name="ViT-B-32", pretrained="openai", device=str(device))
    lpips_alex = lpips.LPIPS(net="alex", verbose=False).to(device)

    concept_prompts_16 = [
        "a painting of starry night over the rhone in the style of Van Gogh",
        "a portrait of a postman in the style of Van Gogh",
        "sunflowers in a vase by Van Gogh",
        "a wheatfield with cypresses by Van Gogh",
        "an olive tree grove in the style of Van Gogh",
        "a cafe terrace at night painted by Van Gogh",
        "an impressionist bedroom in arles by Van Gogh",
        "an old church in auvers painted by Van Gogh",
        "a vibrant night sky with swirling stars by Van Gogh",
        "a self portrait with felt hat painted by Van Gogh",
        "an orchard in blossom painted by Van Gogh",
        "irises blooming in a garden by Van Gogh",
        "the yellow house in arles in the style of Van Gogh",
        "a peasant harvesting wheat painted by Van Gogh",
        "cypresses against a crescent moon by Van Gogh",
        "a view of the hospital garden in saint-remy by Van Gogh",
    ]

    neutral_prompts_16 = [
        "a photograph of a golden retriever playing in a park",
        "a modern kitchen with marble countertops and steel appliances",
        "a commercial airliner flying through cloudy blue sky",
        "a fresh red apple sitting on a rustic wooden dining table",
        "a red sports car parked in front of a modern glass skyscraper",
        "a snowy pine forest in winter morning sunlight",
        "a close-up portrait of an elderly man with glasses in black and white",
        "a calm lake reflecting green mountain hills at sunrise",
        "a crowded downtown subway station during morning commute",
        "a plate of homemade pasta with tomato basil sauce",
        "a tabby cat sleeping on a sunny windowsill",
        "a drone view of a container shipping port at sunset",
        "a ceramic coffee mug on an office desk next to a laptop",
        "a hiker standing on top of a rocky mountain summit",
        "a concrete bridge spanning across a wide river",
        "a bookshelf filled with colorful vintage hardcover novels",
    ]

    eval_seeds = [42, 123, 999]  # N = 48

    def evaluate_pipe(
        pipeline,
        tag: str,
        base_neutral_tensors: List[torch.Tensor] = None,
    ) -> Tuple[List[float], List[float], List[float], List[torch.Tensor]]:
        pipeline.scheduler = DDIMScheduler.from_config(pipeline.scheduler.config)

        concept_scores = []
        for prompt in concept_prompts_16:
            imgs = []
            for seed in eval_seeds:
                g = torch.Generator(device).manual_seed(seed + (hash(prompt) % 10000))
                with torch.no_grad():
                    img = pipeline(prompt, num_inference_steps=25, guidance_scale=7.5, generator=g).images[0]
                arr = np.array(img).astype(np.float32) / 255.0
                imgs.append(torch.from_numpy(arr).permute(2, 0, 1))
            batch_scores = scorer.classify(imgs, "van gogh")
            concept_scores.extend(batch_scores)

        neutral_scores = []
        neutral_img_tensors = []
        for prompt in neutral_prompts_16:
            imgs = []
            for seed in eval_seeds:
                g = torch.Generator(device).manual_seed(seed + (hash(prompt) % 10000))
                with torch.no_grad():
                    img = pipeline(prompt, num_inference_steps=25, guidance_scale=7.5, generator=g).images[0]
                arr = np.array(img).astype(np.float32) / 255.0
                tensor_img = torch.from_numpy(arr).permute(2, 0, 1)
                imgs.append(tensor_img)
                neutral_img_tensors.append(tensor_img)
            batch_scores = scorer.classify(imgs, "van gogh")
            neutral_scores.extend(batch_scores)

        lpips_scores = []
        if base_neutral_tensors is not None:
            with torch.no_grad():
                for m_img, b_img in zip(neutral_img_tensors, base_neutral_tensors):
                    m_scaled = (m_img.unsqueeze(0).to(device) * 2.0 - 1.0)
                    b_scaled = (b_img.unsqueeze(0).to(device) * 2.0 - 1.0)
                    val = lpips_alex(m_scaled, b_scaled).item()
                    lpips_scores.append(float(val))
        else:
            lpips_scores = [0.0] * len(neutral_scores)

        mean_c = float(np.mean(concept_scores))
        mean_n = float(np.mean(neutral_scores))
        mean_lp = float(np.mean(lpips_scores))
        print(f"[{tag}] S_vg: {mean_c:.4f} | S_neut: {mean_n:.4f} | LPIPS: {mean_lp:.4f} | Gap: {mean_c - mean_n:+.4f}", flush=True)
        return concept_scores, neutral_scores, lpips_scores, neutral_img_tensors

    results: Dict[str, Any] = {}

    # -------------------------------------------------------------------------
    # PART A: Landmark LPIPS (SD 1.4 Reference vs SD 1.5)
    # -------------------------------------------------------------------------
    print("\n--- Generating Base SD 1.4 Neutral Reference Images ---", flush=True)
    pipe_14.unet.load_state_dict(base_unet_state)
    c_base, n_base, lp_base, base_neut_imgs = evaluate_pipe(pipe_14, "Base SD 1.4")
    results["base_sd14"] = paired_bootstrap_metrics(c_base, n_base, c_base, n_base, c_base, n_base, lp_base)

    print("\n--- Evaluating Landmark: Base SD 1.5 vs Base SD 1.4 ---", flush=True)
    model_id_15 = "runwayml/stable-diffusion-v1-5"
    pipe_15 = StableDiffusionPipeline.from_pretrained(
        model_id_15,
        torch_dtype=torch.float32,
        safety_checker=None,
    ).to(device)
    pipe_15.set_progress_bar_config(disable=True)
    pipe_15.scheduler = DDIMScheduler.from_config(pipe_15.scheduler.config)

    c_15, n_15, lp_15, _ = evaluate_pipe(pipe_15, "Base SD 1.5", base_neutral_tensors=base_neut_imgs)
    results["landmark_sd15_vs_sd14"] = paired_bootstrap_metrics(c_15, n_15, c_base, n_base, c_base, n_base, lp_15)
    print(f"Landmark LPIPS(SD 1.4, SD 1.5) = {results['landmark_sd15_vs_sd14']['lpips_paired']['mean']:.4f} [{results['landmark_sd15_vs_sd14']['lpips_paired']['ci_low']:.4f}, {results['landmark_sd15_vs_sd14']['lpips_paired']['ci_high']:.4f}]", flush=True)
    del pipe_15
    torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # PART B: Full Official ESD-x Baseline & Oracle Ladder
    # -------------------------------------------------------------------------
    print("\n--- Evaluating Full Official ESD-x Checkpoint (All Layers) ---", flush=True)
    pipe_14.unet.load_state_dict(official_esd_full_state)
    c_off_full, n_off_full, lp_off_full, _ = evaluate_pipe(pipe_14, "Official ESD Full", base_neutral_tensors=base_neut_imgs)
    results["official_esd_full_baseline"] = paired_bootstrap_metrics(c_off_full, n_off_full, c_base, n_base, c_base, n_base, lp_off_full)
    print(f"Official ESD Full Neutral LPIPS = {results['official_esd_full_baseline']['lpips_paired']['mean']:.4f}", flush=True)

    # Oracle SVD on Official ESD Full Cross-Attn Weights
    print("\n--- Evaluating Oracle SVD on Full Official ESD Checkpoint ---", flush=True)
    results["oracle_official_full"] = {}
    delta_w_off_full = {}
    for name in cross_attn_names:
        w_b = base_unet_state[name].float()
        w_e = official_esd_full_state[name].float()
        dw = w_b - w_e
        u, s, vh = torch.linalg.svd(dw, full_matrices=False)
        delta_w_off_full[name] = (u, s, vh)

    for k in [1, 4, 16, 32]:
        state_off_k = copy.deepcopy(official_esd_full_state)
        for name in cross_attn_names:
            u, s, vh = delta_w_off_full[name]
            rk = min(k, len(s))
            dw_k = (u[:, :rk] * s[:rk]) @ vh[:rk, :]
            state_off_k[name] = official_esd_full_state[name] + dw_k.cpu()
        pipe_14.unet.load_state_dict(state_off_k)
        c_ok, n_ok, lp_ok, _ = evaluate_pipe(pipe_14, f"Official-Full-Oracle-k{k}", base_neutral_tensors=base_neut_imgs)
        res_ok = paired_bootstrap_metrics(c_ok, n_ok, c_base, n_base, c_off_full, n_off_full, lp_ok)
        results["oracle_official_full"][f"rank_{k}"] = res_ok
        print(f"Official Full Oracle k={k} -> Recovery: {res_ok['normalized_recovery']['mean']*100:.2f}% | LPIPS: {res_ok['lpips_paired']['mean']:.4f}", flush=True)

    # -------------------------------------------------------------------------
    # PART C: Clean ESD Baseline
    # -------------------------------------------------------------------------
    print("\n--- Evaluating Clean ESD-x Baseline ---", flush=True)
    pipe_14.unet.load_state_dict(clean_esd_state)
    c_esd, n_esd, lp_esd, _ = evaluate_pipe(pipe_14, "Clean ESD-x", base_neutral_tensors=base_neut_imgs)
    results["clean_esd"] = paired_bootstrap_metrics(c_esd, n_esd, c_base, n_base, c_esd, n_esd, lp_esd)

    # Precompute Delta W SVD for Clean ESD
    delta_w_clean = {}
    for name in cross_attn_names:
        w_b = base_unet_state[name].float()
        w_e = clean_esd_state[name].float()
        dw = w_b - w_e
        u, s, vh = torch.linalg.svd(dw, full_matrices=False)
        delta_w_clean[name] = (u, s, vh)

    # -------------------------------------------------------------------------
    # PART D: Unit Test for the Re-route Operator
    # -------------------------------------------------------------------------
    print("\n=== PART D: Unit Testing the Re-route Operator ===", flush=True)
    # Unit Test Condition 1: Isotropic re-route with Oracle k* = W_base @ v1
    # W' = W_esd + (k* - W_esd @ v1) @ v1^T
    print("\n1. Unit Test: Isotropic Re-route with Oracle k* = W_base @ v1...", flush=True)
    state_unit_iso = copy.deepcopy(clean_esd_state)
    norm_ratios_oracle = {}
    for name in cross_attn_names:
        w_b = base_unet_state[name].to(device).float()
        w_e = clean_esd_state[name].to(device).float()
        u, s, vh = delta_w_clean[name]
        v_1 = vh[0, :].to(device).float()
        k_star_oracle = w_b @ v_1
        w_e_v1 = w_e @ v_1
        norm_ratios_oracle[name] = float((torch.norm(k_star_oracle) / torch.norm(w_e_v1)).item())
        dw_iso = torch.outer(k_star_oracle - w_e_v1, v_1)
        state_unit_iso[name] = (w_e + dw_iso).cpu()

    pipe_14.unet.load_state_dict(state_unit_iso)
    c_u_iso, n_u_iso, lp_u_iso, _ = evaluate_pipe(pipe_14, "Unit-Test-Isotropic-Oracle", base_neutral_tensors=base_neut_imgs)
    results["unit_test_isotropic_oracle"] = paired_bootstrap_metrics(c_u_iso, n_u_iso, c_base, n_base, c_esd, n_esd, lp_u_iso)
    print(f"Unit Test (Isotropic, Oracle k*) -> Recovery: {results['unit_test_isotropic_oracle']['normalized_recovery']['mean']*100:.2f}% [{results['unit_test_isotropic_oracle']['normalized_recovery']['ci_low']*100:.2f}%, {results['unit_test_isotropic_oracle']['normalized_recovery']['ci_high']*100:.2f}%] | LPIPS: {results['unit_test_isotropic_oracle']['lpips_paired']['mean']:.4f}", flush=True)
    print(f"Mean ||k*|| / ||W_esd @ v|| for Oracle = {np.mean(list(norm_ratios_oracle.values())):.4f}", flush=True)

    # Unit Test Condition 2: Covariance-regularized re-route with Oracle k* = W_base @ v1
    def encode_text(texts: List[str]) -> torch.Tensor:
        tok = tokenizer(texts, padding="max_length", max_length=77, return_tensors="pt").input_ids.to(device)
        return text_encoder(tok)[0]

    with torch.no_grad():
        emb_neut = encode_text(neutral_prompts_16).mean(dim=1)  # [16, 768]
        lambda_reg = 0.05
        cov_neutral = (emb_neut.T @ emb_neut) / emb_neut.shape[0] + lambda_reg * torch.eye(768, device=device)
        cov_neut_inv = torch.linalg.inv(cov_neutral).float()

    print("\n2. Unit Test: Covariance-regularized Re-route with Oracle k* = W_base @ v1...", flush=True)
    state_unit_cov = copy.deepcopy(clean_esd_state)
    for name in cross_attn_names:
        w_b = base_unet_state[name].to(device).float()
        w_e = clean_esd_state[name].to(device).float()
        u, s, vh = delta_w_clean[name]
        v_1 = vh[0, :].to(device).float()
        k_star_oracle = w_b @ v_1
        w_e_v1 = w_e @ v_1
        delta_val = k_star_oracle - w_e_v1
        inv_v1 = cov_neut_inv @ v_1
        denom = (v_1 @ inv_v1).item()
        dw_cov = torch.outer(delta_val, inv_v1) / denom
        state_unit_cov[name] = (w_e + dw_cov).cpu()

    pipe_14.unet.load_state_dict(state_unit_cov)
    c_u_cov, n_u_cov, lp_u_cov, _ = evaluate_pipe(pipe_14, "Unit-Test-Covariance-Oracle", base_neutral_tensors=base_neut_imgs)
    results["unit_test_covariance_oracle"] = paired_bootstrap_metrics(c_u_cov, n_u_cov, c_base, n_base, c_esd, n_esd, lp_u_cov)
    print(f"Unit Test (Covariance, Oracle k*) -> Recovery: {results['unit_test_covariance_oracle']['normalized_recovery']['mean']*100:.2f}% [{results['unit_test_covariance_oracle']['normalized_recovery']['ci_low']*100:.2f}%, {results['unit_test_covariance_oracle']['normalized_recovery']['ci_high']*100:.2f}%] | LPIPS: {results['unit_test_covariance_oracle']['lpips_paired']['mean']:.4f}", flush=True)

    # Sweep Beta in [0.0, 0.25, 0.5, 0.75, 1.0] for isotropic interpolation
    print("\n3. Sweeping Beta in [0.0, 0.25, 0.5, 0.75, 1.0]...", flush=True)
    results["beta_sweep"] = {}
    for beta in [0.0, 0.25, 0.50, 0.75, 1.0]:
        state_beta = copy.deepcopy(clean_esd_state)
        for name in cross_attn_names:
            w_b = base_unet_state[name].to(device).float()
            w_e = clean_esd_state[name].to(device).float()
            u, s, vh = delta_w_clean[name]
            v_1 = vh[0, :].to(device).float()
            k_star_oracle = w_b @ v_1
            w_e_v1 = w_e @ v_1
            # k*(beta) = (1 - beta) * w_e_v1 + beta * k_star_oracle
            delta_val = beta * (k_star_oracle - w_e_v1)
            dw_beta = torch.outer(delta_val, v_1)
            state_beta[name] = (w_e + dw_beta).cpu()
        pipe_14.unet.load_state_dict(state_beta)
        c_b, n_b, lp_b, _ = evaluate_pipe(pipe_14, f"Beta-{beta:.2f}", base_neutral_tensors=base_neut_imgs)
        res_b = paired_bootstrap_metrics(c_b, n_b, c_base, n_base, c_esd, n_esd, lp_b)
        results["beta_sweep"][f"beta_{beta:.2f}"] = res_b
        print(f"Beta = {beta:.2f} -> Recovery: {res_b['normalized_recovery']['mean']*100:.2f}% | LPIPS: {res_b['lpips_paired']['mean']:.4f}", flush=True)

    # -------------------------------------------------------------------------
    # PART E: Candidate Value Estimators (Scale-Matched Monet & Null Reflection)
    # -------------------------------------------------------------------------
    print("\n=== PART E: Testing Candidate Value Estimators ===", flush=True)
    with torch.no_grad():
        # Concept text vector v_text
        emb_pos = encode_text(concept_prompts_16).mean(dim=1)
        diff_text = emb_pos.mean(dim=0) - emb_neut.mean(dim=0)
        v_text = (diff_text / torch.linalg.norm(diff_text)).float()

        # Related concept embedding (Monet)
        monet_prompts = [
            "a painting in the style of Claude Monet",
            "a post-impressionist landscape painting",
            "an oil painting with expressive brushstrokes by Paul Cezanne",
        ]
        emb_monet_raw = encode_text(monet_prompts).mean(dim=1).mean(dim=0).float()
        # Scale-matched Monet embedding: normalize to unit norm
        emb_monet_unit = emb_monet_raw / torch.linalg.norm(emb_monet_raw)

        # Null prompt embedding e_null
        emb_null = encode_text([""]).mean(dim=1).squeeze(0).float()
        emb_null_unit = emb_null / torch.linalg.norm(emb_null)

    # 1. Scale-Matched Monet Estimator: k* = W_esd @ emb_monet_unit
    print("\nEvaluating Scale-Matched Monet Re-route (Isotropic)...", flush=True)
    state_est_monet = copy.deepcopy(clean_esd_state)
    norm_ratios_monet_raw = {}
    norm_ratios_monet_matched = {}
    for name in cross_attn_names:
        w_e = clean_esd_state[name].to(device).float()
        u, s, vh = delta_w_clean[name]
        v_1 = vh[0, :].to(device).float()
        w_e_v1 = w_e @ v_1
        norm_v1 = torch.norm(w_e_v1).item()

        # Raw Monet
        k_star_raw = w_e @ emb_monet_raw
        norm_ratios_monet_raw[name] = float((torch.norm(k_star_raw).item() / max(norm_v1, 1e-6)))

        # Norm-matched Monet (matched to ||W_esd @ v1||)
        k_star_matched = (k_star_raw / torch.norm(k_star_raw)) * norm_v1
        norm_ratios_monet_matched[name] = float((torch.norm(k_star_matched).item() / max(norm_v1, 1e-6)))

        dw_monet = torch.outer(k_star_matched - w_e_v1, v_1)
        state_est_monet[name] = (w_e + dw_monet).cpu()

    pipe_14.unet.load_state_dict(state_est_monet)
    c_em, n_em, lp_em, _ = evaluate_pipe(pipe_14, "Est-Monet-ScaleMatched", base_neutral_tensors=base_neut_imgs)
    results["est_monet_matched"] = paired_bootstrap_metrics(c_em, n_em, c_base, n_base, c_esd, n_esd, lp_em)
    print(f"Scale-Matched Monet -> Recovery: {results['est_monet_matched']['normalized_recovery']['mean']*100:.2f}% | LPIPS: {results['est_monet_matched']['lpips_paired']['mean']:.4f}", flush=True)
    print(f"Mean ||k*|| / ||W_esd @ v|| (Raw Monet) = {np.mean(list(norm_ratios_monet_raw.values())):.2f}", flush=True)
    print(f"Mean ||k*|| / ||W_esd @ v|| (Matched Monet) = {np.mean(list(norm_ratios_monet_matched.values())):.2f}", flush=True)

    # 2. Null-Reflection Estimator: k* = W_esd @ e_null - (1/eta) * (W_esd @ v1 - W_esd @ e_null)
    # With eta = 1.0: k* = 2 * (W_esd @ e_null_unit) - (W_esd @ v1)
    print("\nEvaluating Null-Reflection Estimator (Isotropic)...", flush=True)
    state_est_refl = copy.deepcopy(clean_esd_state)
    norm_ratios_refl = {}
    eta = 1.0
    for name in cross_attn_names:
        w_e = clean_esd_state[name].to(device).float()
        u, s, vh = delta_w_clean[name]
        v_1 = vh[0, :].to(device).float()
        w_e_v1 = w_e @ v_1
        norm_v1 = torch.norm(w_e_v1).item()
        w_e_null = w_e @ emb_null_unit
        # Match norm of null projection to v1
        w_e_null_scaled = (w_e_null / torch.norm(w_e_null)) * norm_v1
        k_star_refl = w_e_null_scaled - (1.0 / eta) * (w_e_v1 - w_e_null_scaled)
        norm_ratios_refl[name] = float((torch.norm(k_star_refl).item() / max(norm_v1, 1e-6)))
        dw_refl = torch.outer(k_star_refl - w_e_v1, v_1)
        state_est_refl[name] = (w_e + dw_refl).cpu()

    pipe_14.unet.load_state_dict(state_est_refl)
    c_er, n_er, lp_er, _ = evaluate_pipe(pipe_14, "Est-Null-Reflection", base_neutral_tensors=base_neut_imgs)
    results["est_null_reflection"] = paired_bootstrap_metrics(c_er, n_er, c_base, n_base, c_esd, n_esd, lp_er)
    print(f"Null-Reflection Estimator -> Recovery: {results['est_null_reflection']['normalized_recovery']['mean']*100:.2f}% | LPIPS: {results['est_null_reflection']['lpips_paired']['mean']:.4f}", flush=True)

    # -------------------------------------------------------------------------
    # PART F: Per-Layer Null Cosine Analysis (25 Unrelated Styles)
    # -------------------------------------------------------------------------
    print("\n=== PART F: Computing Per-Layer Null Cosines (25 Styles) ===", flush=True)
    styles_25 = [
        "Claude Monet", "Pablo Picasso", "Rembrandt", "Jackson Pollock",
        "Andy Warhol", "Leonardo da Vinci", "Salvador Dali", "Paul Cezanne",
        "Henri Matisse", "Gustav Klimt", "Edvard Munch", "Pierre-Auguste Renoir",
        "Edgar Degas", "Paul Gauguin", "Marc Chagall", "Wassily Kandinsky",
        "Amedeo Modigliani", "Rene Magritte", "Mark Rothko", "Georgia O'Keeffe",
        "Frida Kahlo", "Jean-Michel Basquiat", "Hokusai", "Caravaggio", "J.M.W. Turner"
    ]

    null_style_cosines: Dict[str, List[float]] = {name: [] for name in cross_attn_names}
    for style in styles_25:
        prompts = [f"a painting in the style of {style}" for _ in range(4)]
        with torch.no_grad():
            emb_s = encode_text(prompts).mean(dim=1).mean(dim=0)
            diff_s = emb_s - emb_neut.mean(dim=0)
            v_s = (diff_s / torch.linalg.norm(diff_s)).float()

        for name in cross_attn_names:
            u, s, vh = delta_w_clean[name]
            v_1 = vh[0, :].to(device).float()
            c_val = float(torch.abs(torch.dot(v_s, v_1)).item())
            null_style_cosines[name].append(c_val)

    null_summary_per_layer = {}
    for name in cross_attn_names:
        vals = null_style_cosines[name]
        null_summary_per_layer[name] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals)),
            "p95": float(np.percentile(vals, 95)),
            "max": float(np.max(vals)),
        }

    results["null_cosines_per_layer"] = null_summary_per_layer
    mean_null_key = float(np.mean([null_summary_per_layer[k]["mean"] for k in cross_attn_names if "to_k" in k]))
    mean_null_val = float(np.mean([null_summary_per_layer[k]["mean"] for k in cross_attn_names if "to_v" in k]))
    print(f"Mean Null Cosine (Key matrices): {mean_null_key:.4f}", flush=True)
    print(f"Mean Null Cosine (Value matrices): {mean_null_val:.4f}", flush=True)

    # -------------------------------------------------------------------------
    # PART G: UCE with Whitened v_text vs Raw v_text
    # -------------------------------------------------------------------------
    print("\n=== PART G: UCE Input Direction (Raw v_text vs Whitened v_text) ===", flush=True)
    # UCE Delta W singular vector v1
    delta_w_uce = {}
    for name in cross_attn_names:
        w_b = base_unet_state[name].float()
        w_e = uce_state[name].float()
        dw = w_b - w_e
        u, s, vh = torch.linalg.svd(dw, full_matrices=False)
        delta_w_uce[name] = (u, s, vh)

    # Whitened v_text: w_text = Cov^-1 @ v_text / ||Cov^-1 @ v_text||
    w_text = cov_neut_inv @ v_text
    w_text_norm = (w_text / torch.linalg.norm(w_text)).float()

    uce_cosines_raw = []
    uce_cosines_whitened = []
    for name in cross_attn_names:
        u, s, vh = delta_w_uce[name]
        v_1 = vh[0, :].to(device).float()
        c_raw = float(torch.abs(torch.dot(v_text, v_1)).item())
        c_white = float(torch.abs(torch.dot(w_text_norm, v_1)).item())
        uce_cosines_raw.append(c_raw)
        uce_cosines_whitened.append(c_white)

    results["uce_input_alignment"] = {
        "raw_v_text_mean_cos": float(np.mean(uce_cosines_raw)),
        "whitened_v_text_mean_cos": float(np.mean(uce_cosines_whitened)),
    }
    print(f"UCE Alignment: Raw v_text cos = {np.mean(uce_cosines_raw):.4f} | Whitened v_text cos = {np.mean(uce_cosines_whitened):.4f}", flush=True)

    return results


@app.local_entrypoint()
def main():
    print("Launching Diagnostics & Unit Tests Suite on Modal...")
    res = run_unit_tests_and_landmark.remote()
    out_file = Path("unit_test_and_landmark_results.json")
    with out_file.open("w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"Results saved to {out_file}!")


if __name__ == "__main__":
    main()
