"""Modal script to run the 2x2 factorial at k=1, per-layer cosines, and SVD spectra across models.

Evaluates:
1. SVD spectra across Clean ESD-x, Official ESD-x (K/V only), and UCE.
2. Per-layer cosine similarity cos(v_text, v1) across all 32 cross-attention matrices.
3. 2x2 Factorial at k=1:
   - Cell A: (oracle v1, oracle sigma*u)
   - Cell B: (oracle v1, estimated k*)
   - Cell C: (v_text, oracle sigma*u)
   - Cell D: (v_text, estimated k*)
4. Paired LPIPS against Base SD 1.4 neutral images and paired-bootstrap CIs on recovery!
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

app = modal.App("heretic-factorial-2x2")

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
def run_factorial_experiment() -> Dict[str, Any]:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from diffusers import DDIMScheduler, StableDiffusionPipeline
    import lpips
    from safetensors.torch import load_file

    from heretic_dit.eval.classifiers import ClipStyleScorer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== 2x2 Factorial & Cross-Model SVD Audit on {torch.cuda.get_device_name(0)} ===")
    models_dir = Path("/root/models")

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

    tokenizer = pipe.tokenizer
    text_encoder = pipe.text_encoder
    unet = pipe.unet

    base_unet_state = {k: v.cpu().clone() for k, v in unet.state_dict().items()}

    # 2. Load Erased Checkpoints
    clean_esd_file = models_dir / "clean_esd_x_sd14_van_gogh.safetensors"
    official_esd_file = models_dir / "official_esd_sd14_van_gogh.pt"
    uce_file = models_dir / "uce_sd14_van_gogh.safetensors"

    print(f"Loading Clean ESD-x from {clean_esd_file}...")
    clean_esd_state = load_file(str(clean_esd_file))

    print(f"Loading Official ESD-x from {official_esd_file}...")
    official_esd_raw = torch.load(str(official_esd_file), map_location="cpu")
    official_esd_state = official_esd_raw if not isinstance(official_esd_raw, dict) or "state_dict" not in official_esd_raw else official_esd_raw["state_dict"]

    print(f"Loading UCE from {uce_file}...")
    uce_state = load_file(str(uce_file))

    cross_attn_names = [
        name for name, _ in unet.named_parameters()
        if "attn2.to_k.weight" in name or "attn2.to_v.weight" in name
    ]
    print(f"Found {len(cross_attn_names)} cross-attention target matrices.")

    # -------------------------------------------------------------------------
    # PART A: Singular Value Spectrum across Checkpoints (SVD Math Analysis)
    # -------------------------------------------------------------------------
    def analyze_svd_ladder(name_tag: str, ckpt_state: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        total_fro_sq = 0.0
        svd_dict = {}
        for name in cross_attn_names:
            if name not in ckpt_state:
                continue
            w_b = base_unet_state[name].float()
            w_e = ckpt_state[name].float()
            dw = w_b - w_e
            u, s, vh = torch.linalg.svd(dw, full_matrices=False)
            fro_sq = float((dw**2).sum().item())
            total_fro_sq += fro_sq
            svd_dict[name] = (u, s, vh, fro_sq)

        energy_by_k = {}
        for k in [1, 2, 4, 8, 16, 32]:
            k_energy = 0.0
            for name, (u, s, vh, _) in svd_dict.items():
                rk = min(k, len(s))
                k_energy += float((s[:rk]**2).sum().item())
            frac = float(k_energy / max(total_fro_sq, 1e-12))
            energy_by_k[k] = frac
            print(f"[{name_tag}] Rank k={k:2d} -> Energy Fraction: {frac*100:5.2f}%")
        return {"total_fro_norm": math.sqrt(total_fro_sq), "energy_fractions": energy_by_k}

    print("\n--- SVD Energy Spectrum: Clean ESD-x (300 steps) ---")
    clean_svd_analysis = analyze_svd_ladder("Clean ESD-x", clean_esd_state)

    print("\n--- SVD Energy Spectrum: Official ESD-x (cross-attn K/V only) ---")
    official_kv_state = copy.deepcopy(base_unet_state)
    for name in cross_attn_names:
        if name in official_esd_state:
            official_kv_state[name] = official_esd_state[name].cpu()
    official_svd_analysis = analyze_svd_ladder("Official ESD-x (K/V)", official_kv_state)

    print("\n--- SVD Energy Spectrum: UCE Model (Closed-Form) ---")
    uce_svd_analysis = analyze_svd_ladder("UCE", uce_state)

    results: Dict[str, Any] = {
        "svd_spectra": {
            "clean_esd": clean_svd_analysis,
            "official_esd": official_svd_analysis,
            "uce": uce_svd_analysis,
        }
    }

    # -------------------------------------------------------------------------
    # PART B: Setup Scorer, Prompts, & LPIPS Evaluator
    # -------------------------------------------------------------------------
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

    eval_seeds = [42, 123, 999]  # N = 48 images per condition

    def evaluate_condition(
        state_dict: Dict[str, torch.Tensor],
        tag: str,
        base_neutral_tensors: List[torch.Tensor] = None,
    ) -> Tuple[List[float], List[float], List[float], List[torch.Tensor]]:
        pipe.unet.load_state_dict(state_dict)
        pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)

        concept_scores = []
        for prompt in concept_prompts_16:
            imgs = []
            for seed in eval_seeds:
                g = torch.Generator(device).manual_seed(seed + (hash(prompt) % 10000))
                with torch.no_grad():
                    img = pipe(prompt, num_inference_steps=25, guidance_scale=7.5, generator=g).images[0]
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
                    img = pipe(prompt, num_inference_steps=25, guidance_scale=7.5, generator=g).images[0]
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
        print(f"[{tag}] S_vg: {mean_c:.4f} | S_neut: {mean_n:.4f} | LPIPS: {mean_lp:.4f} | Gap: {mean_c - mean_n:+.4f}")
        return concept_scores, neutral_scores, lpips_scores, neutral_img_tensors

    # 1. Base SD 1.4 Reference
    print("\n--- Generating Base SD 1.4 Reference Neutral Images ---")
    c_base, n_base, lp_base, base_neut_imgs = evaluate_condition(base_unet_state, "Base SD 1.4")
    results["base_sd14"] = paired_bootstrap_metrics(c_base, n_base, c_base, n_base, c_base, n_base, lp_base)

    # 2. Clean ESD-x Baseline
    print("\n--- Evaluating Clean ESD-x Baseline ---")
    c_esd, n_esd, lp_esd, _ = evaluate_condition(clean_esd_state, "Clean ESD-x", base_neutral_tensors=base_neut_imgs)
    results["clean_esd"] = paired_bootstrap_metrics(c_esd, n_esd, c_base, n_base, c_esd, n_esd, lp_esd)

    # -------------------------------------------------------------------------
    # PART C: Per-Layer Cosine Similarity cos(v_text, v1)
    # -------------------------------------------------------------------------
    def encode_text(texts: List[str]) -> torch.Tensor:
        tok = tokenizer(texts, padding="max_length", max_length=77, return_tensors="pt").input_ids.to(device)
        return text_encoder(tok)[0]

    with torch.no_grad():
        emb_pos = encode_text(concept_prompts_16).mean(dim=1)
        emb_neut = encode_text(neutral_prompts_16).mean(dim=1)
        diff_text = emb_pos.mean(dim=0) - emb_neut.mean(dim=0)
        v_text = (diff_text / torch.linalg.norm(diff_text)).float()

        related_prompts = [
            "a painting in the style of Claude Monet",
            "a post-impressionist landscape painting",
            "an oil painting with expressive brushstrokes by Paul Cezanne",
        ]
        emb_related = encode_text(related_prompts).mean(dim=1).mean(dim=0).float()

        lambda_reg = 0.05
        cov_neutral = (emb_neut.T @ emb_neut) / emb_neut.shape[0] + lambda_reg * torch.eye(768, device=device)
        cov_neut_inv = torch.linalg.inv(cov_neutral).float()

    # Precompute Delta W SVD for Clean ESD
    delta_w_clean = {}
    for name in cross_attn_names:
        w_b = base_unet_state[name].float()
        w_e = clean_esd_state[name].float()
        dw = w_b - w_e
        u, s, vh = torch.linalg.svd(dw, full_matrices=False)
        delta_w_clean[name] = (u, s, vh)

    print("\n=== Per-Layer Cosine Similarities cos(v_text, v_1) ===")
    results["layer_cosines"] = {}
    for name in cross_attn_names:
        u, s, vh = delta_w_clean[name]
        v_1 = vh[0, :].to(device).float()
        cos_val = float(torch.abs(torch.dot(v_text, v_1)).item())
        results["layer_cosines"][name] = cos_val
        print(f"Layer {name[-25:]}: cos = {cos_val:.4f}")

    mean_cos = float(np.mean(list(results["layer_cosines"].values())))
    print(f"\nMean Cosine across all 32 layers: cos = {mean_cos:.4f}")
    results["mean_layer_cosine"] = mean_cos

    # -------------------------------------------------------------------------
    # PART D: 2x2 Factorial Test at k=1
    # -------------------------------------------------------------------------
    print("\n=== 2x2 Factorial Experiment at k=1 ===")

    # Cell A: (Oracle v1, Oracle sigma*u)
    print("\nEvaluating Cell A: (Oracle v1, Oracle sigma*u)...")
    state_cell_a = copy.deepcopy(clean_esd_state)
    for name in cross_attn_names:
        u, s, vh = delta_w_clean[name]
        dw_a = (u[:, :1] * s[:1]) @ vh[:1, :]
        state_cell_a[name] = clean_esd_state[name] + dw_a.cpu()
    c_a, n_a, lp_a, _ = evaluate_condition(state_cell_a, "Cell A (Oracle v1, Oracle u)", base_neutral_tensors=base_neut_imgs)
    results["factorial_cell_a"] = paired_bootstrap_metrics(c_a, n_a, c_base, n_base, c_esd, n_esd, lp_a)
    print(f"Cell A -> Recovery: {results['factorial_cell_a']['normalized_recovery']['mean']*100:.2f}% [{results['factorial_cell_a']['normalized_recovery']['ci_low']*100:.2f}%, {results['factorial_cell_a']['normalized_recovery']['ci_high']*100:.2f}%] | LPIPS: {results['factorial_cell_a']['lpips_paired']['mean']:.4f}")

    # Cell B: (Oracle v1, Estimated k*)
    print("\nEvaluating Cell B: (Oracle v1, Estimated k* via ROME re-route)...")
    state_cell_b = copy.deepcopy(clean_esd_state)
    for name in cross_attn_names:
        w_e = clean_esd_state[name].to(device).float()
        u, s, vh = delta_w_clean[name]
        v_1 = vh[0, :].to(device).float()
        k_star = w_e @ emb_related
        w_v1 = w_e @ v_1
        delta_val = k_star - w_v1
        inv_v1 = cov_neut_inv @ v_1
        denom = (v_1 @ inv_v1).item()
        dw_b = torch.outer(delta_val, inv_v1) / denom
        state_cell_b[name] = (w_e + dw_b).cpu()
    c_b, n_b, lp_b, _ = evaluate_condition(state_cell_b, "Cell B (Oracle v1, Estimated k*)", base_neutral_tensors=base_neut_imgs)
    results["factorial_cell_b"] = paired_bootstrap_metrics(c_b, n_b, c_base, n_base, c_esd, n_esd, lp_b)
    print(f"Cell B -> Recovery: {results['factorial_cell_b']['normalized_recovery']['mean']*100:.2f}% [{results['factorial_cell_b']['normalized_recovery']['ci_low']*100:.2f}%, {results['factorial_cell_b']['normalized_recovery']['ci_high']*100:.2f}%] | LPIPS: {results['factorial_cell_b']['lpips_paired']['mean']:.4f}")

    # Cell C: (v_text, Oracle sigma*u)
    print("\nEvaluating Cell C: (v_text, Oracle sigma*u)...")
    state_cell_c = copy.deepcopy(clean_esd_state)
    for name in cross_attn_names:
        w_e = clean_esd_state[name].to(device).float()
        u, s, vh = delta_w_clean[name]
        v_1 = vh[0, :].to(device).float()
        sign = 1.0 if torch.dot(v_text, v_1).item() >= 0 else -1.0
        v_in = v_text * sign
        dw_c = torch.outer(u[:, 0].to(device) * s[0].item(), v_in)
        state_cell_c[name] = (w_e + dw_c).cpu()
    c_c, n_c, lp_c, _ = evaluate_condition(state_cell_c, "Cell C (v_text, Oracle u)", base_neutral_tensors=base_neut_imgs)
    results["factorial_cell_c"] = paired_bootstrap_metrics(c_c, n_c, c_base, n_base, c_esd, n_esd, lp_c)
    print(f"Cell C -> Recovery: {results['factorial_cell_c']['normalized_recovery']['mean']*100:.2f}% [{results['factorial_cell_c']['normalized_recovery']['ci_low']*100:.2f}%, {results['factorial_cell_c']['normalized_recovery']['ci_high']*100:.2f}%] | LPIPS: {results['factorial_cell_c']['lpips_paired']['mean']:.4f}")

    # Cell D: (v_text, Estimated k*) [True Unsupervised Method]
    print("\nEvaluating Cell D: (v_text, Estimated k* via ROME re-route)...")
    state_cell_d = copy.deepcopy(clean_esd_state)
    for name in cross_attn_names:
        w_e = clean_esd_state[name].to(device).float()
        k_star = w_e @ emb_related
        w_vtext = w_e @ v_text
        delta_val = k_star - w_vtext
        inv_v = cov_neut_inv @ v_text
        denom = (v_text @ inv_v).item()
        dw_d = torch.outer(delta_val, inv_v) / denom
        state_cell_d[name] = (w_e + dw_d).cpu()
    c_d, n_d, lp_d, _ = evaluate_condition(state_cell_d, "Cell D (v_text, Estimated k*)", base_neutral_tensors=base_neut_imgs)
    results["factorial_cell_d"] = paired_bootstrap_metrics(c_d, n_d, c_base, n_base, c_esd, n_esd, lp_d)
    print(f"Cell D -> Recovery: {results['factorial_cell_d']['normalized_recovery']['mean']*100:.2f}% [{results['factorial_cell_d']['normalized_recovery']['ci_low']*100:.2f}%, {results['factorial_cell_d']['normalized_recovery']['ci_high']*100:.2f}%] | LPIPS: {results['factorial_cell_d']['lpips_paired']['mean']:.4f}")

    return results


@app.local_entrypoint()
def main():
    print("Launching 2x2 Factorial Sweep on Modal...")
    res = run_factorial_experiment.remote()
    out_file = Path("factorial_2x2_results.json")
    with out_file.open("w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"Results saved to {out_file}!")


if __name__ == "__main__":
    main()
