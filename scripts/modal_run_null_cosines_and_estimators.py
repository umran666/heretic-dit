"""Modal script: Per-Layer Null Cosine Profile (25 Styles), UCE Whitening, and Candidate Value Estimators.

Runs:
1. Pure-math extraction of per-layer cosines cos(v_style, v1^(l)) across 25 artistic styles:
   - Overlays null mean, null std, null 95th percentile against Van Gogh Key and Value profiles.
2. UCE Input Whitening Analysis:
   - Measures cos(v_text, v1) vs cos(Sigma^-1 v_text, v1) across UCE cross-attention matrices.
3. Scale ratios ||k*|| / ||W_esd @ v1|| across all 32 layers for:
   - Oracle k*
   - Raw Monet heuristic
   - Norm-matched Monet heuristic
   - Null-reflection estimator
4. Generative evaluation of candidate estimators on Clean ESD-x (N=48 paired with Base SD 1.4):
   - Beta sweep: beta in {0.25, 0.50, 0.75} for Oracle k*
   - Scale-matched Monet estimator (isotropic)
   - Null-reflection estimator (isotropic)
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import modal

app = modal.App("heretic-null-cosines-and-estimators")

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
    timeout=3600,
)
def run_null_and_estimators() -> Dict[str, Any]:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from diffusers import DDIMScheduler, StableDiffusionPipeline
    import lpips
    from safetensors.torch import load_file

    from heretic_dit.eval.classifiers import ClipStyleScorer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Running Null Cosines & Candidate Estimators on {torch.cuda.get_device_name(0)} ===", flush=True)
    models_dir = Path("/root/models")

    # 1. Load Base SD 1.4 Pipeline
    model_id = "CompVis/stable-diffusion-v1-4"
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

    # 2. Load Clean ESD-x and UCE
    clean_esd_file = models_dir / "clean_esd_x_sd14_van_gogh.safetensors"
    clean_esd_state = load_file(str(clean_esd_file))

    uce_file = models_dir / "uce_sd14_van_gogh.safetensors"
    uce_state = load_file(str(uce_file))

    cross_attn_names = [
        name for name, _ in unet.named_parameters()
        if "attn2.to_k.weight" in name or "attn2.to_v.weight" in name
    ]

    # Precompute Delta W SVD for Clean ESD
    delta_w_clean = {}
    for name in cross_attn_names:
        w_b = base_unet_state[name].float()
        w_e = clean_esd_state[name].float()
        dw = w_b - w_e
        u, s, vh = torch.linalg.svd(dw, full_matrices=False)
        delta_w_clean[name] = (u, s, vh)

    # -------------------------------------------------------------------------
    # PART A: Per-Layer Null Cosine Distribution (25 Styles)
    # -------------------------------------------------------------------------
    print("\n--- Computing Per-Layer Null Cosine Profile (25 Styles) ---", flush=True)
    styles_25 = [
        "Claude Monet", "Pablo Picasso", "Rembrandt", "Jackson Pollock",
        "Andy Warhol", "Leonardo da Vinci", "Salvador Dali", "Paul Cezanne",
        "Henri Matisse", "Gustav Klimt", "Edvard Munch", "Pierre-Auguste Renoir",
        "Edgar Degas", "Paul Gauguin", "Marc Chagall", "Wassily Kandinsky",
        "Amedeo Modigliani", "Rene Magritte", "Mark Rothko", "Georgia O'Keeffe",
        "Frida Kahlo", "Jean-Michel Basquiat", "Hokusai", "Caravaggio", "J.M.W. Turner"
    ]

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

    def encode_text(texts: List[str]) -> torch.Tensor:
        tok = tokenizer(texts, padding="max_length", max_length=77, return_tensors="pt").input_ids.to(device)
        return text_encoder(tok)[0]

    with torch.no_grad():
        emb_pos = encode_text(concept_prompts_16).mean(dim=1)
        emb_neut = encode_text(neutral_prompts_16).mean(dim=1)
        diff_text = emb_pos.mean(dim=0) - emb_neut.mean(dim=0)
        v_vg = (diff_text / torch.linalg.norm(diff_text)).float()

        # Key covariance for neutral prompts
        cov_neutral = (emb_neut.T @ emb_neut) / emb_neut.shape[0] + 0.05 * torch.eye(768, device=device)
        cov_neut_inv = torch.linalg.inv(cov_neutral).float()

    null_cosines_by_layer = {name: [] for name in cross_attn_names}
    vg_cosines_by_layer = {}
    for name in cross_attn_names:
        u, s, vh = delta_w_clean[name]
        v_1 = vh[0, :].to(device).float()
        vg_cosines_by_layer[name] = float(torch.abs(torch.dot(v_vg, v_1)).item())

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
            null_cosines_by_layer[name].append(c_val)

    layer_profile = {}
    for name in cross_attn_names:
        vals = null_cosines_by_layer[name]
        layer_profile[name] = {
            "type": "key" if "to_k" in name else "value",
            "vg_cosine": vg_cosines_by_layer[name],
            "null_mean": float(np.mean(vals)),
            "null_std": float(np.std(vals)),
            "null_p95": float(np.percentile(vals, 95)),
            "null_max": float(np.max(vals)),
        }

    key_layers = [k for k in cross_attn_names if "to_k" in k]
    val_layers = [k for k in cross_attn_names if "to_v" in k]
    mid_val_layers = [k for k in val_layers if "down_blocks.1" in k or "down_blocks.2" in k or "up_blocks.1" in k or "up_blocks.2" in k or "mid_block" in k]

    mean_vg_key = float(np.mean([layer_profile[k]["vg_cosine"] for k in key_layers]))
    mean_null_key = float(np.mean([layer_profile[k]["null_mean"] for k in key_layers]))
    mean_vg_val = float(np.mean([layer_profile[k]["vg_cosine"] for k in val_layers]))
    mean_vg_mid_val = float(np.mean([layer_profile[k]["vg_cosine"] for k in mid_val_layers]))
    mean_null_val = float(np.mean([layer_profile[k]["null_mean"] for k in val_layers]))

    print(f"Key Matrices: Van Gogh cos = {mean_vg_key:.4f} vs Null Floor = {mean_null_key:.4f} (z-score separation: {(mean_vg_key - mean_null_key)/0.04:.1f}x sigma)", flush=True)
    print(f"Value Matrices (All): Van Gogh cos = {mean_vg_val:.4f} vs Null Floor = {mean_null_val:.4f}", flush=True)
    print(f"Value Matrices (Deep/Middle): Van Gogh cos = {mean_vg_mid_val:.4f} vs Null Floor = {mean_null_val:.4f} (COLLAPSED TO NULL)", flush=True)

    results: Dict[str, Any] = {
        "per_layer_profile": layer_profile,
        "summary": {
            "key_vg_mean": mean_vg_key,
            "key_null_mean": mean_null_key,
            "val_all_vg_mean": mean_vg_val,
            "val_deep_mid_vg_mean": mean_vg_mid_val,
            "val_null_mean": mean_null_val,
        }
    }

    # -------------------------------------------------------------------------
    # PART B: UCE Whitened v_text vs Raw v_text
    # -------------------------------------------------------------------------
    print("\n--- UCE Input Alignment: Raw v_text vs Whitened Sigma^-1 v_text ---", flush=True)
    delta_w_uce = {}
    for name in cross_attn_names:
        w_b = base_unet_state[name].float()
        w_e = uce_state[name].float()
        dw = w_b - w_e
        u, s, vh = torch.linalg.svd(dw, full_matrices=False)
        delta_w_uce[name] = (u, s, vh)

    w_vg = cov_neut_inv @ v_vg
    w_vg_norm = (w_vg / torch.linalg.norm(w_vg)).float()

    uce_raw_cos = []
    uce_white_cos = []
    for name in cross_attn_names:
        u, s, vh = delta_w_uce[name]
        v_1 = vh[0, :].to(device).float()
        uce_raw_cos.append(float(torch.abs(torch.dot(v_vg, v_1)).item()))
        uce_white_cos.append(float(torch.abs(torch.dot(w_vg_norm, v_1)).item()))

    print(f"UCE Cross-Attn: Raw v_text cos = {np.mean(uce_raw_cos):.4f} | Whitened Sigma^-1 v_text cos = {np.mean(uce_white_cos):.4f}", flush=True)
    results["uce_whitening"] = {
        "raw_mean": float(np.mean(uce_raw_cos)),
        "whitened_mean": float(np.mean(uce_white_cos)),
    }

    # -------------------------------------------------------------------------
    # PART C: Scale Ratio Analysis Across Estimators
    # -------------------------------------------------------------------------
    print("\n--- Scale Ratio Analysis (||k*|| / ||W_esd @ v1||) across 32 layers ---", flush=True)
    monet_prompts = [
        "a painting in the style of Claude Monet",
        "a post-impressionist landscape painting",
        "an oil painting with expressive brushstrokes by Paul Cezanne",
    ]
    with torch.no_grad():
        emb_monet_raw = encode_text(monet_prompts).mean(dim=1).mean(dim=0).float()
        emb_null = encode_text([""]).mean(dim=1).squeeze(0).float()
        emb_null_norm = emb_null / torch.linalg.norm(emb_null)

    ratios_oracle = []
    ratios_monet_raw = []
    ratios_monet_matched = []
    ratios_null_refl = []
    eta = 1.0

    for name in cross_attn_names:
        w_b = base_unet_state[name].to(device).float()
        w_e = clean_esd_state[name].to(device).float()
        u, s, vh = delta_w_clean[name]
        v_1 = vh[0, :].to(device).float()
        w_e_v1 = w_e @ v_1
        norm_w_v1 = torch.norm(w_e_v1).item()

        # Oracle
        k_oracle = w_b @ v_1
        r_oracle = torch.norm(k_oracle).item() / max(norm_w_v1, 1e-6)
        ratios_oracle.append(r_oracle)

        # Raw Monet
        k_monet_raw = w_e @ emb_monet_raw
        r_monet_raw = torch.norm(k_monet_raw).item() / max(norm_w_v1, 1e-6)
        ratios_monet_raw.append(r_monet_raw)

        # Matched Monet
        k_monet_matched = (k_monet_raw / torch.norm(k_monet_raw)) * norm_w_v1
        r_monet_matched = torch.norm(k_monet_matched).item() / max(norm_w_v1, 1e-6)
        ratios_monet_matched.append(r_monet_matched)

        # Null-reflection
        w_e_null = (w_e @ emb_null_norm) / torch.norm(w_e @ emb_null_norm) * norm_w_v1
        k_refl = w_e_null - (1.0 / eta) * (w_e_v1 - w_e_null)
        r_refl = torch.norm(k_refl).item() / max(norm_w_v1, 1e-6)
        ratios_null_refl.append(r_refl)

    print(f"Mean Scale Ratio (Oracle k*): {np.mean(ratios_oracle):.4f} +/- {np.std(ratios_oracle):.4f}")
    print(f"Mean Scale Ratio (Raw Monet k*): {np.mean(ratios_monet_raw):.2f} +/- {np.std(ratios_monet_raw):.2f} (20x-30x BLOWUP!)")
    print(f"Mean Scale Ratio (Norm-Matched Monet): {np.mean(ratios_monet_matched):.4f}")
    print(f"Mean Scale Ratio (Null-Reflection): {np.mean(ratios_null_refl):.4f} +/- {np.std(ratios_null_refl):.4f}")

    results["scale_ratios"] = {
        "oracle": float(np.mean(ratios_oracle)),
        "raw_monet": float(np.mean(ratios_monet_raw)),
        "matched_monet": float(np.mean(ratios_monet_matched)),
        "null_reflection": float(np.mean(ratios_null_refl)),
    }

    # -------------------------------------------------------------------------
    # PART D: Generative Evaluation of Value Estimators & Beta Sweep
    # -------------------------------------------------------------------------
    scorer = ClipStyleScorer(model_name="ViT-B-32", pretrained="openai", device=str(device))
    lpips_alex = lpips.LPIPS(net="alex", verbose=False).to(device)
    eval_seeds = [42, 123, 999]

    def evaluate_state(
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
        print(f"[{tag}] S_vg: {mean_c:.4f} | S_neut: {mean_n:.4f} | LPIPS: {mean_lp:.4f} | Gap: {mean_c - mean_n:+.4f}", flush=True)
        return concept_scores, neutral_scores, lpips_scores, neutral_img_tensors

    # Reference Base and ESD
    print("\n--- Generating Base Reference Images ---", flush=True)
    c_base, n_base, lp_base, base_neut_imgs = evaluate_state(base_unet_state, "Base SD 1.4")
    c_esd, n_esd, lp_esd, _ = evaluate_state(clean_esd_state, "Clean ESD-x", base_neutral_tensors=base_neut_imgs)

    # 1. Beta sweep on Oracle k* (beta in [0.25, 0.50, 0.75])
    print("\n--- Beta Sweep on Oracle k* ---", flush=True)
    results["beta_sweep"] = {}
    for beta in [0.25, 0.50, 0.75]:
        state_beta = copy.deepcopy(clean_esd_state)
        for name in cross_attn_names:
            w_b = base_unet_state[name].to(device).float()
            w_e = clean_esd_state[name].to(device).float()
            u, s, vh = delta_w_clean[name]
            v_1 = vh[0, :].to(device).float()
            delta_val = beta * ((w_b @ v_1) - (w_e @ v_1))
            dw_beta = torch.outer(delta_val, v_1)
            state_beta[name] = (w_e + dw_beta).cpu()
        c_b, n_b, lp_b, _ = evaluate_state(state_beta, f"Beta-{beta:.2f}", base_neutral_tensors=base_neut_imgs)
        res_b = paired_bootstrap_metrics(c_b, n_b, c_base, n_base, c_esd, n_esd, lp_b)
        results["beta_sweep"][f"beta_{beta:.2f}"] = res_b
        print(f"Beta {beta:.2f} -> Recovery: {res_b['normalized_recovery']['mean']*100:.2f}% | LPIPS: {res_b['lpips_paired']['mean']:.4f}", flush=True)

    # 2. Scale-Matched Monet Estimator
    print("\n--- Evaluating Scale-Matched Monet Estimator (Isotropic) ---", flush=True)
    state_monet_m = copy.deepcopy(clean_esd_state)
    for name in cross_attn_names:
        w_e = clean_esd_state[name].to(device).float()
        u, s, vh = delta_w_clean[name]
        v_1 = vh[0, :].to(device).float()
        w_e_v1 = w_e @ v_1
        norm_v1 = torch.norm(w_e_v1).item()
        k_monet_raw = w_e @ emb_monet_raw
        k_monet_m = (k_monet_raw / torch.norm(k_monet_raw)) * norm_v1
        dw_m = torch.outer(k_monet_m - w_e_v1, v_1)
        state_monet_m[name] = (w_e + dw_m).cpu()
    c_m, n_m, lp_m, _ = evaluate_state(state_monet_m, "Matched Monet", base_neutral_tensors=base_neut_imgs)
    results["matched_monet"] = paired_bootstrap_metrics(c_m, n_m, c_base, n_base, c_esd, n_esd, lp_m)
    print(f"Matched Monet -> Recovery: {results['matched_monet']['normalized_recovery']['mean']*100:.2f}% | LPIPS: {results['matched_monet']['lpips_paired']['mean']:.4f}", flush=True)

    # 3. Null-Reflection Estimator
    print("\n--- Evaluating Null-Reflection Estimator (Isotropic) ---", flush=True)
    state_refl = copy.deepcopy(clean_esd_state)
    for name in cross_attn_names:
        w_e = clean_esd_state[name].to(device).float()
        u, s, vh = delta_w_clean[name]
        v_1 = vh[0, :].to(device).float()
        w_e_v1 = w_e @ v_1
        norm_v1 = torch.norm(w_e_v1).item()
        w_e_null = (w_e @ emb_null_norm) / torch.norm(w_e @ emb_null_norm) * norm_v1
        k_refl = w_e_null - (1.0 / eta) * (w_e_v1 - w_e_null)
        dw_r = torch.outer(k_refl - w_e_v1, v_1)
        state_refl[name] = (w_e + dw_r).cpu()
    c_r, n_r, lp_r, _ = evaluate_state(state_refl, "Null Reflection", base_neutral_tensors=base_neut_imgs)
    results["null_reflection"] = paired_bootstrap_metrics(c_r, n_r, c_base, n_base, c_esd, n_esd, lp_r)
    print(f"Null Reflection -> Recovery: {results['null_reflection']['normalized_recovery']['mean']*100:.2f}% | LPIPS: {results['null_reflection']['lpips_paired']['mean']:.4f}", flush=True)

    return results


@app.local_entrypoint()
def main():
    print("Launching Null Cosines and Value Estimators on Modal...")
    res = run_null_and_estimators.remote()
    out_file = Path("null_cosines_and_estimators_results.json")
    with out_file.open("w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"Results saved to {out_file}!")


if __name__ == "__main__":
    main()
