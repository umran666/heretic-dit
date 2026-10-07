"""Modal script: Directional Cosine Test, Small-Beta Sweeps, Mixed Cell, and Official Decomposition.

Protocol:
1. Image-Free Directional Test:
   - For each cross-attn layer (32 layers): compute cos(Delta k_est, Delta k_oracle)
     where Delta k_oracle = Delta W @ v1 = sigma1 * u1, and Delta k_est = k*_est - W_esd @ v1.
   - Tested for:
     a. Monet (norm-matched)
     b. Null-Reflection (unscaled)
     c. Null-Reflection (norm-matched, ratio = 1.0)
2. Small-Beta Sweeps (beta in [0.05, 0.10, 0.15, 0.20, 0.25]):
   - Evaluate generative recovery and LPIPS for Monet (norm-matched) and Null-Reflection (norm-matched).
3. Mixed Factorial Cell:
   - v_text on to_k layers, oracle v1 on to_v layers (with oracle sigma1 * u1 on all).
   - oracle v1 on to_k layers, v_text on to_v layers (with oracle sigma1 * u1 on all).
4. Official Checkpoint Decomposition:
   - Decompose diff(W_base, W_official_esd) into:
     (i) K/V diff only
     (ii) Non-K/V diff only
     (iii) Both (Full Base SD 1.4)
     (iv) Neither (Full Official ESD)
   - Measure S_vg and LPIPS.
5. Sampler Noise Floor & Semantic Neutral Metric:
   - Run Base SD 1.4 twice on exact same seeds to get LPIPS sampler noise floor.
   - Compute paired CLIP image-image similarity cos(CLIP(I_edit), CLIP(I_base)) on neutral prompts.
"""

from __future__ import annotations

import copy
import gc
import json
import math
import random
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import modal

app = modal.App("heretic-directional-and-decomposition-audit")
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
        "peft>=0.10.0",
        "pillow>=10.0.0",
    )
    .add_local_python_source("heretic_dit")
)


@app.function(
    image=image,
    gpu="A10G",
    volumes={"/root/models": models_volume},
    timeout=3600,
)
def run_directional_and_decomposition_audit() -> Dict[str, Any]:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from diffusers import DDIMScheduler, StableDiffusionPipeline
    import lpips
    from PIL import Image
    from safetensors.torch import load_file

    from heretic_dit.eval.classifiers import ClipStyleScorer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    print(f"=== Running Audit on {torch.cuda.get_device_name(0)} ===", flush=True)
    models_dir = Path("/root/models")
    models_volume.reload()

    # Load Base SD 1.4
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
    clean_text_encoder = copy.deepcopy(text_encoder).to("cpu")
    clean_tokenizer = copy.deepcopy(tokenizer)

    scorer = ClipStyleScorer(model_name="ViT-B-32", pretrained="openai", device=str(device))
    lpips_alex = lpips.LPIPS(net="alex", verbose=False).to(device)

    import open_clip
    from heretic_dit.eval.classifiers import _as_image_batch, _normalize, _resize, _CLIP_MEAN, _CLIP_STD

    clip_eval_model, _, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")
    clip_eval_model = clip_eval_model.to(device).eval()

    # Load Clean ESD checkpoint (seed 42)
    clean_ckpt_path = models_dir / "clean_esd_x_sd14_van_gogh_seed42.safetensors"
    clean_esd_state = load_file(str(clean_ckpt_path))

    cross_attn_names = [
        name for name, _ in pipe.unet.named_parameters()
        if "attn2.to_k.weight" in name or "attn2.to_v.weight" in name
    ]

    def encode_text(texts: List[str]) -> torch.Tensor:
        tok = pipe.tokenizer(texts, padding="max_length", max_length=77, return_tensors="pt").input_ids.to(device)
        return pipe.text_encoder(tok)[0]

    with torch.no_grad():
        emb_null = encode_text([""]).mean(dim=1).squeeze(0).float()
        emb_null_norm = emb_null / torch.linalg.norm(emb_null)
        emb_monet = encode_text(["Claude Monet"]).mean(dim=1).squeeze(0).float()
        emb_vg = (encode_text(["Vincent van Gogh"]).mean(dim=1).squeeze(0).float() - emb_null)
        emb_vg_norm = emb_vg / torch.linalg.norm(emb_vg)

    # -------------------------------------------------------------
    # 1. Image-Free Directional Analysis: cos(Delta k_est, Delta k_oracle)
    # -------------------------------------------------------------
    print("\n" + "="*70, flush=True)
    print("=== 1. DIRECTIONAL COSINE ANALYSIS: cos(Delta k_est, Delta k_oracle) ===", flush=True)
    print("="*70, flush=True)

    directional_results: Dict[str, Any] = {}
    cos_monet_list = []
    cos_refl_unscaled_list = []
    cos_refl_scaled_list = []

    for name in cross_attn_names:
        w_b = base_unet_state[name].to(device).float()
        w_e = clean_esd_state[name].to(device).float()
        dw = w_b - w_e

        u, s, vh = torch.linalg.svd(dw, full_matrices=False)
        v1 = vh[0, :]
        sigma1 = s[0].item()
        u1 = u[:, 0]

        delta_k_oracle = dw @ v1  # exactly sigma1 * u1
        norm_oracle = torch.linalg.norm(delta_k_oracle).item()

        w_e_v1 = w_e @ v1
        norm_w_e_v1 = torch.linalg.norm(w_e_v1).item()

        # a. Monet (norm-matched)
        w_e_monet = w_e @ emb_monet
        k_monet = (w_e_monet / torch.linalg.norm(w_e_monet)) * norm_w_e_v1
        delta_k_monet = k_monet - w_e_v1
        cos_monet = (torch.dot(delta_k_monet, delta_k_oracle) / (torch.linalg.norm(delta_k_monet) * norm_oracle + 1e-8)).item()

        # b. Null-reflection (unscaled)
        w_e_null = (w_e @ emb_null_norm) / torch.linalg.norm(w_e @ emb_null_norm) * norm_w_e_v1
        k_refl_unscaled = 2.0 * w_e_null - w_e_v1
        delta_k_refl_unscaled = k_refl_unscaled - w_e_v1
        cos_refl_unscaled = (torch.dot(delta_k_refl_unscaled, delta_k_oracle) / (torch.linalg.norm(delta_k_refl_unscaled) * norm_oracle + 1e-8)).item()

        # c. Null-reflection (norm-matched to ratio 1.0)
        k_refl_scaled = (k_refl_unscaled / torch.linalg.norm(k_refl_unscaled)) * norm_w_e_v1
        delta_k_refl_scaled = k_refl_scaled - w_e_v1
        cos_refl_scaled = (torch.dot(delta_k_refl_scaled, delta_k_oracle) / (torch.linalg.norm(delta_k_refl_scaled) * norm_oracle + 1e-8)).item()

        layer_type = "key" if "to_k" in name else "value"
        short_name = name.replace(".transformer_blocks.0.attn2", "").replace(".weight", "")

        cos_monet_list.append(cos_monet)
        cos_refl_unscaled_list.append(cos_refl_unscaled)
        cos_refl_scaled_list.append(cos_refl_scaled)

        directional_results[short_name] = {
            "type": layer_type,
            "cos_monet": cos_monet,
            "cos_refl_unscaled": cos_refl_unscaled,
            "cos_refl_scaled": cos_refl_scaled,
            "norm_oracle": norm_oracle,
            "norm_w_e_v1": norm_w_e_v1,
        }
        print(f"[{layer_type.upper():<5}] {short_name:<45} | cos(Monet): {cos_monet:+.4f} | cos(Refl-Scaled): {cos_refl_scaled:+.4f}", flush=True)

    summary_dir = {
        "cos_monet": {
            "mean": float(np.mean(cos_monet_list)),
            "std": float(np.std(cos_monet_list)),
            "min": float(np.min(cos_monet_list)),
            "max": float(np.max(cos_monet_list)),
        },
        "cos_refl_unscaled": {
            "mean": float(np.mean(cos_refl_unscaled_list)),
            "std": float(np.std(cos_refl_unscaled_list)),
            "min": float(np.min(cos_refl_unscaled_list)),
            "max": float(np.max(cos_refl_unscaled_list)),
        },
        "cos_refl_scaled": {
            "mean": float(np.mean(cos_refl_scaled_list)),
            "std": float(np.std(cos_refl_scaled_list)),
            "min": float(np.min(cos_refl_scaled_list)),
            "max": float(np.max(cos_refl_scaled_list)),
        },
    }
    print(f"\n--- Summary of Directional Cosines ---", flush=True)
    print(f"Monet (norm-matched)     : mean {summary_dir['cos_monet']['mean']:+.4f} (range [{summary_dir['cos_monet']['min']:+.4f}, {summary_dir['cos_monet']['max']:+.4f}])", flush=True)
    print(f"Null-Refl (scaled ratio=1): mean {summary_dir['cos_refl_scaled']['mean']:+.4f} (range [{summary_dir['cos_refl_scaled']['min']:+.4f}, {summary_dir['cos_refl_scaled']['max']:+.4f}])", flush=True)

    # Prompts for Generative Evaluations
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

    def evaluate_condition_full(
        tag: str,
        base_neutral_tensors: List[torch.Tensor] = None,
        base_neutral_clip_features: torch.Tensor = None,
    ) -> Dict[str, Any]:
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

        # LPIPS and CLIP Image Similarity against Base Neutral
        lpips_scores = []
        clip_sims = []
        
        # Compute CLIP image embeddings for neutral batch
        clip_batch = _resize(_normalize(_as_image_batch(neutral_img_tensors), _CLIP_MEAN, _CLIP_STD), 224).to(device)
        with torch.no_grad():
            img_feats = clip_eval_model.encode_image(clip_batch)
            img_feats_norm = F.normalize(img_feats.float(), dim=-1)

        if base_neutral_tensors is not None:
            with torch.no_grad():
                for m_img, b_img in zip(neutral_img_tensors, base_neutral_tensors):
                    m_scaled = (m_img.unsqueeze(0).to(device) * 2.0 - 1.0)
                    b_scaled = (b_img.unsqueeze(0).to(device) * 2.0 - 1.0)
                    val = lpips_alex(m_scaled, b_scaled).item()
                    lpips_scores.append(float(val))
                if base_neutral_clip_features is not None:
                    sims = (img_feats_norm * base_neutral_clip_features).sum(dim=-1).cpu().tolist()
                    clip_sims = [float(s) for s in sims]
        else:
            lpips_scores = [0.0] * len(neutral_scores)
            clip_sims = [1.0] * len(neutral_scores)

        mean_c = float(np.mean(concept_scores))
        mean_n = float(np.mean(neutral_scores))
        mean_lp = float(np.mean(lpips_scores))
        mean_clip_sim = float(np.mean(clip_sims))

        print(f"[{tag}] S_vg: {mean_c:.4f} | S_neut: {mean_n:.4f} | LPIPS: {mean_lp:.4f} | CLIP-Sim: {mean_clip_sim:.4f}", flush=True)

        return {
            "s_concept": mean_c,
            "s_neutral": mean_n,
            "specificity_gap": mean_c - mean_n,
            "lpips_paired": mean_lp,
            "clip_sim_neutral": mean_clip_sim,
            "_neutral_tensors": neutral_img_tensors,
            "_neutral_clip_feats": img_feats_norm,
        }

    # -------------------------------------------------------------
    # 2. Base SD 1.4 Reference & Sampler Noise Floor
    # -------------------------------------------------------------
    print("\n" + "="*70, flush=True)
    print("=== 2. BASE SD 1.4 & SAMPLER NOISE FLOOR ===", flush=True)
    print("="*70, flush=True)

    pipe.unet.load_state_dict(base_unet_state)
    base_run1 = evaluate_condition_full("Base-SD1.4-Run1")
    base_neut_tensors = base_run1["_neutral_tensors"]
    base_neut_clip = base_run1["_neutral_clip_feats"]

    # Re-run Base SD 1.4 with exact same seeds to get bit-exact / kernel noise floor
    base_run2 = evaluate_condition_full(
        "Base-SD1.4-Run2 (Noise Floor)",
        base_neutral_tensors=base_neut_tensors,
        base_neutral_clip_features=base_neut_clip,
    )
    noise_floor_lpips = base_run2["lpips_paired"]
    noise_floor_clip_sim = base_run2["clip_sim_neutral"]
    print(f"--> Measured Sampler Noise Floor: LPIPS = {noise_floor_lpips:.8f} | CLIP Image-Image Sim = {noise_floor_clip_sim:.8f}", flush=True)

    # Clean ESD Baseline
    pipe.unet.load_state_dict(clean_esd_state)
    clean_esd_metrics = evaluate_condition_full(
        "Clean-ESD-seed42",
        base_neutral_tensors=base_neut_tensors,
        base_neutral_clip_features=base_neut_clip,
    )
    s_c_base = base_run1["s_concept"]
    s_c_esd = clean_esd_metrics["s_concept"]
    gap_norm = max(s_c_base - s_c_esd, 1e-6)

    def calc_rec(s_c: float) -> float:
        return (s_c - s_c_esd) / gap_norm

    # -------------------------------------------------------------
    # 3. Small-Beta Sweeps: Monet & Null-Reflection (beta in [0.05 ... 0.25])
    # -------------------------------------------------------------
    print("\n" + "="*70, flush=True)
    print("=== 3. SMALL-BETA SWEEPS: MONET & NULL-REFLECTION ===", flush=True)
    print("="*70, flush=True)

    beta_sweep_results: Dict[str, Any] = {}
    test_betas = [0.05, 0.10, 0.15, 0.20, 0.25]

    # Precompute Delta W SVD and target vectors per layer
    layer_info = {}
    for name in cross_attn_names:
        w_b = base_unet_state[name].to(device).float()
        w_e = clean_esd_state[name].to(device).float()
        dw = w_b - w_e
        u, s, vh = torch.linalg.svd(dw, full_matrices=False)
        v1 = vh[0, :]
        w_e_v1 = w_e @ v1
        norm_v1 = torch.linalg.norm(w_e_v1).item()

        # Monet norm-matched
        w_e_monet = w_e @ emb_monet
        k_monet = (w_e_monet / torch.linalg.norm(w_e_monet)) * norm_v1
        dk_monet = k_monet - w_e_v1

        # Null-Reflection scaled
        w_e_null = (w_e @ emb_null_norm) / torch.linalg.norm(w_e @ emb_null_norm) * norm_v1
        k_refl_unscaled = 2.0 * w_e_null - w_e_v1
        k_refl_scaled = (k_refl_unscaled / torch.linalg.norm(k_refl_unscaled)) * norm_v1
        dk_refl = k_refl_scaled - w_e_v1

        layer_info[name] = {
            "w_e": w_e,
            "v1": v1,
            "dk_monet": dk_monet,
            "dk_refl": dk_refl,
        }

    # Sweep Monet
    for b in test_betas:
        state_b = copy.deepcopy(clean_esd_state)
        for name in cross_attn_names:
            w_e = layer_info[name]["w_e"]
            v1 = layer_info[name]["v1"]
            dk = layer_info[name]["dk_monet"]
            state_b[name] = (w_e + b * torch.outer(dk, v1)).cpu().to(clean_esd_state[name].dtype)
        pipe.unet.load_state_dict(state_b)
        res_b = evaluate_condition_full(
            f"Monet-Beta-{b:.2f}",
            base_neutral_tensors=base_neut_tensors,
            base_neutral_clip_features=base_neut_clip,
        )
        res_b["normalized_recovery"] = calc_rec(res_b["s_concept"])
        beta_sweep_results[f"monet_beta_{b:.2f}"] = res_b

    # Sweep Null-Reflection (scaled)
    for b in test_betas:
        state_b = copy.deepcopy(clean_esd_state)
        for name in cross_attn_names:
            w_e = layer_info[name]["w_e"]
            v1 = layer_info[name]["v1"]
            dk = layer_info[name]["dk_refl"]
            state_b[name] = (w_e + b * torch.outer(dk, v1)).cpu().to(clean_esd_state[name].dtype)
        pipe.unet.load_state_dict(state_b)
        res_b = evaluate_condition_full(
            f"NullRefl-Scaled-Beta-{b:.2f}",
            base_neutral_tensors=base_neut_tensors,
            base_neutral_clip_features=base_neut_clip,
        )
        res_b["normalized_recovery"] = calc_rec(res_b["s_concept"])
        beta_sweep_results[f"null_refl_beta_{b:.2f}"] = res_b

    # -------------------------------------------------------------
    # 4. Mixed Factorial Cells: v_text on K, oracle v1 on V
    # -------------------------------------------------------------
    print("\n" + "="*70, flush=True)
    print("=== 4. MIXED FACTORIAL CELLS ===", flush=True)
    print("="*70, flush=True)

    mixed_cell_results: Dict[str, Any] = {}

    # Cell M1: v_text on to_k, oracle v1 on to_v (with oracle sigma1 * u1 on both)
    state_m1 = copy.deepcopy(clean_esd_state)
    for name in cross_attn_names:
        w_b = base_unet_state[name].to(device).float()
        w_e = clean_esd_state[name].to(device).float()
        dw = w_b - w_e
        u, s, vh = torch.linalg.svd(dw, full_matrices=False)
        u1 = u[:, 0]
        sigma1 = s[0].item()
        target_val = sigma1 * u1

        if "to_k" in name:
            input_v = emb_vg_norm
        else:
            input_v = vh[0, :]
        state_m1[name] = (w_e + torch.outer(target_val, input_v)).cpu().to(clean_esd_state[name].dtype)

    pipe.unet.load_state_dict(state_m1)
    res_m1 = evaluate_condition_full(
        "MixedCell-K(Text)-V(Oracle)",
        base_neutral_tensors=base_neut_tensors,
        base_neutral_clip_features=base_neut_clip,
    )
    res_m1["normalized_recovery"] = calc_rec(res_m1["s_concept"])
    mixed_cell_results["mixed_k_text_v_oracle"] = res_m1

    # Cell M2: oracle v1 on to_k, v_text on to_v (with oracle sigma1 * u1 on both)
    state_m2 = copy.deepcopy(clean_esd_state)
    for name in cross_attn_names:
        w_b = base_unet_state[name].to(device).float()
        w_e = clean_esd_state[name].to(device).float()
        dw = w_b - w_e
        u, s, vh = torch.linalg.svd(dw, full_matrices=False)
        u1 = u[:, 0]
        sigma1 = s[0].item()
        target_val = sigma1 * u1

        if "to_k" in name:
            input_v = vh[0, :]
        else:
            input_v = emb_vg_norm
        state_m2[name] = (w_e + torch.outer(target_val, input_v)).cpu().to(clean_esd_state[name].dtype)

    pipe.unet.load_state_dict(state_m2)
    res_m2 = evaluate_condition_full(
        "MixedCell-K(Oracle)-V(Text)",
        base_neutral_tensors=base_neut_tensors,
        base_neutral_clip_features=base_neut_clip,
    )
    res_m2["normalized_recovery"] = calc_rec(res_m2["s_concept"])
    mixed_cell_results["mixed_k_oracle_v_text"] = res_m2

    # -------------------------------------------------------------
    # 5. Official Checkpoint Decomposition
    # -------------------------------------------------------------
    print("\n" + "="*70, flush=True)
    print("=== 5. OFFICIAL CHECKPOINT DECOMPOSITION ===", flush=True)
    print("="*70, flush=True)

    official_ckpt_path = models_dir / "diffusers-VanGogh-ESDx1-UNET.pt"
    decomp_results: Dict[str, Any] = {}

    if official_ckpt_path.exists():
        official_state = torch.load(official_ckpt_path, map_location="cpu")
        print("Loaded official ESD checkpoint.", flush=True)

        # Baseline: Full Official ESD
        pipe.unet.load_state_dict(official_state)
        res_full_off = evaluate_condition_full(
            "Official-Full-Baseline",
            base_neutral_tensors=base_neut_tensors,
            base_neutral_clip_features=base_neut_clip,
        )
        res_full_off["normalized_recovery"] = calc_rec(res_full_off["s_concept"])
        decomp_results["full_official_baseline"] = res_full_off

        # Decomp 1: K/V diff only restored to Base SD 1.4 (leave non-K/V perturbed)
        state_kv_only = copy.deepcopy(official_state)
        for name in cross_attn_names:
            state_kv_only[name] = base_unet_state[name]
        pipe.unet.load_state_dict(state_kv_only)
        res_kv = evaluate_condition_full(
            "Official-Decomp-KV-Restored",
            base_neutral_tensors=base_neut_tensors,
            base_neutral_clip_features=base_neut_clip,
        )
        res_kv["normalized_recovery"] = calc_rec(res_kv["s_concept"])
        decomp_results["kv_diff_restored_only"] = res_kv

        # Decomp 2: Non-K/V diff only restored to Base SD 1.4 (leave K/V erased)
        state_non_kv = copy.deepcopy(base_unet_state)
        for name in cross_attn_names:
            state_non_kv[name] = official_state[name]
        pipe.unet.load_state_dict(state_non_kv)
        res_non_kv = evaluate_condition_full(
            "Official-Decomp-NonKV-Restored",
            base_neutral_tensors=base_neut_tensors,
            base_neutral_clip_features=base_neut_clip,
        )
        res_non_kv["normalized_recovery"] = calc_rec(res_non_kv["s_concept"])
        decomp_results["non_kv_diff_restored_only"] = res_non_kv
    else:
        print("Official checkpoint diffusers-VanGogh-ESDx1-UNET.pt not found on volume, skipping decomposition.", flush=True)

    # Clean up non-serializable fields before returning
    for r in [base_run1, base_run2, clean_esd_metrics]:
        r.pop("_neutral_tensors", None)
        r.pop("_neutral_clip_feats", None)
    for v in beta_sweep_results.values():
        v.pop("_neutral_tensors", None)
        v.pop("_neutral_clip_feats", None)
    for v in mixed_cell_results.values():
        v.pop("_neutral_tensors", None)
        v.pop("_neutral_clip_feats", None)
    for v in decomp_results.values():
        v.pop("_neutral_tensors", None)
        v.pop("_neutral_clip_feats", None)

    return {
        "directional_analysis": {
            "per_layer": directional_results,
            "summary": summary_dir,
        },
        "base_run1": base_run1,
        "base_run2_noise_floor": base_run2,
        "clean_esd": clean_esd_metrics,
        "beta_sweeps": beta_sweep_results,
        "mixed_cells": mixed_cell_results,
        "official_decomposition": decomp_results,
    }


@app.local_entrypoint()
def main():
    print("Launching Directional and Decomposition Audit on Modal...")
    res = run_directional_and_decomposition_audit.remote()
    out_file = Path("directional_and_decomposition_results.json")
    with out_file.open("w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"\nAudit complete! Results saved to {out_file}.")


if __name__ == "__main__":
    main()
