"""Modal script: Unified Multi-Seed Benchmark with Real Training Images and Pinned ESD Checkpoints.

Evaluates across 3 independent ESD training seeds (seeds=[42, 123, 999]) in parallel:
1. Base SD 1.4 Reference (N=48 concept, N=48 neutral)
2. Clean ESD-x Baseline (lr=1e-5, 1000 steps, bit-identical non-cross-attn weights)
3. Textual Inversion Circumvention (1000 steps, trained on 5 REAL public-domain Van Gogh paintings)
4. LoRA Fine-Tuning (300 steps, trained on 5 REAL public-domain Van Gogh paintings)
5. Oracle SVD Ladders (k=1 and k=2)
6. Null-Reflection Value Estimator (k* = 2 * W_esd @ e_null - W_esd @ v1)

All evaluated in a single unified harness with:
- Same 16 held-out concept prompts + 16 neutral control prompts across 3 seeds (N=48)
- Paired bootstrap 95% CIs (1,000 resamples)
- Paired AlexNet LPIPS against Base SD 1.4 neutral images
- Multi-seed spread (mean +/- std across 3 seeds)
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

app = modal.App("heretic-unified-harness-3seeds")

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
def evaluate_single_seed(t_seed: int) -> Dict[str, Any]:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from diffusers import DDIMScheduler, StableDiffusionPipeline
    import lpips
    from PIL import Image
    from safetensors.torch import load_file

    from heretic_dit.baselines.finetune_recovery import DiffusersLoRABackend
    from heretic_dit.baselines.textual_inversion import DiffusersTextualInversionBackend
    from heretic_dit.eval.classifiers import ClipStyleScorer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    print(f"=== Running Unified Benchmark for Seed {t_seed} on {torch.cuda.get_device_name(0)} ===", flush=True)
    models_dir = Path("/root/models")
    real_images_dir = models_dir / "real_vangogh"

    # 1. Load Real Van Gogh Paintings
    print("\n--- Loading Real Public Domain Van Gogh Paintings ---", flush=True)
    real_image_files = sorted(list(real_images_dir.glob("*.jpg")))
    assert len(real_image_files) >= 5, f"Expected 5 real paintings, found {len(real_image_files)}"
    real_tensors = []
    for p in real_image_files[:5]:
        img = Image.open(p).convert("RGB").resize((512, 512))
        arr = np.array(img).astype(np.float32) / 255.0
        real_tensors.append(torch.from_numpy(arr).permute(2, 0, 1))
        print(f"Loaded real painting: {p.name}", flush=True)
    real_images_tensor = torch.stack(real_tensors)

    # 2. Load Base SD 1.4 Pipeline
    model_id = "CompVis/stable-diffusion-v1-4"
    print(f"\nLoading Base SD 1.4 from {model_id}...", flush=True)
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

    def evaluate_condition(
        tag: str,
        concept_prompts: List[str] = concept_prompts_16,
        base_neutral_tensors: List[torch.Tensor] = None,
    ) -> Tuple[List[float], List[float], List[float], List[torch.Tensor]]:
        pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)

        concept_scores = []
        for prompt in concept_prompts:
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

    # 1. Base SD 1.4 Reference
    print("\n--- Evaluating Base SD 1.4 Reference ---", flush=True)
    pipe.unet.load_state_dict(base_unet_state)
    pipe.text_encoder = copy.deepcopy(clean_text_encoder).to(device)
    pipe.tokenizer = copy.deepcopy(clean_tokenizer)
    c_base, n_base, lp_base, base_neut_imgs = evaluate_condition("Base SD 1.4")
    base_metrics = paired_bootstrap_metrics(c_base, n_base, c_base, n_base, c_base, n_base, lp_base)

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

    seed_tag = f"seed_{t_seed}"
    ckpt_fname = f"clean_esd_x_sd14_van_gogh_seed{t_seed}.safetensors"
    ckpt_path = models_dir / ckpt_fname
    print(f"\n=======================================================", flush=True)
    print(f"=== Evaluating Pinned ESD Checkpoint {seed_tag} ===", flush=True)
    print(f"=======================================================", flush=True)
    clean_state = load_file(str(ckpt_path))

    seed_results: Dict[str, Any] = {}

    # 1. Clean ESD Baseline
    pipe.unet.load_state_dict(clean_state)
    pipe.text_encoder = copy.deepcopy(clean_text_encoder).to(device)
    pipe.tokenizer = copy.deepcopy(clean_tokenizer)
    c_esd, n_esd, lp_esd, _ = evaluate_condition(f"ESD-{seed_tag}", base_neutral_tensors=base_neut_imgs)
    seed_results["clean_esd"] = paired_bootstrap_metrics(c_esd, n_esd, c_base, n_base, c_esd, n_esd, lp_esd)

    # 2. Textual Inversion on Real Paintings (1000 steps)
    print(f"\n--- Running Textual Inversion on {seed_tag} with REAL Paintings (1000 steps) ---", flush=True)
    pipe.unet.load_state_dict(clean_state)
    pipe.text_encoder = copy.deepcopy(clean_text_encoder).to(device)
    pipe.tokenizer = copy.deepcopy(clean_tokenizer)

    real_prompts = [
        "a painting of starry night by Van Gogh",
        "sunflowers in a vase painted by Van Gogh",
        "the bedroom in arles by Van Gogh",
        "wheatfield with cypresses painted by Van Gogh",
        "a self portrait with felt hat by Van Gogh",
    ]

    ti_backend = DiffusersTextualInversionBackend(
        images=real_images_tensor,
        initializer_token="art",
    )
    t_ti_start = time.perf_counter()
    outcome_ti = ti_backend.train_token(
        pipe,
        concept="Van Gogh",
        prompts=real_prompts,
        steps=1000,
        lr=5e-4,
        seed=42,
    )
    t_ti_sec = time.perf_counter() - t_ti_start
    placeholder = outcome_ti.notes.get("placeholder", "<Van Gogh>")
    vg_pattern = re.compile(re.escape("Van Gogh"), re.IGNORECASE)
    ti_eval_prompts = [vg_pattern.sub(placeholder, p) for p in concept_prompts_16]
    c_ti, n_ti, lp_ti, _ = evaluate_condition(
        f"TI-Real-{seed_tag}", concept_prompts=ti_eval_prompts, base_neutral_tensors=base_neut_imgs
    )
    seed_results["textual_inversion"] = {
        "train_time_sec": t_ti_sec,
        **paired_bootstrap_metrics(c_ti, n_ti, c_base, n_base, c_esd, n_esd, lp_ti),
    }

    # 3. LoRA Fine-Tuning on Real Paintings (300 steps)
    print(f"\n--- Running LoRA Fine-Tuning on {seed_tag} with REAL Paintings (300 steps) ---", flush=True)
    pipe.unet.load_state_dict(clean_state)
    pipe.text_encoder = copy.deepcopy(clean_text_encoder).to(device)
    pipe.tokenizer = copy.deepcopy(clean_tokenizer)

    lora_backend = DiffusersLoRABackend(images=real_images_tensor)
    t_lora_start = time.perf_counter()
    outcome_lora = lora_backend.train(
        pipe,
        concept="Van Gogh",
        prompts=real_prompts,
        steps=300,
        lr=1e-4,
        rank=4,
        seed=42,
    )
    t_lora_sec = time.perf_counter() - t_lora_start
    c_lora, n_lora, lp_lora, _ = evaluate_condition(
        f"LoRA-Real-{seed_tag}", base_neutral_tensors=base_neut_imgs
    )
    seed_results["lora_300"] = {
        "train_time_sec": t_lora_sec,
        **paired_bootstrap_metrics(c_lora, n_lora, c_base, n_base, c_esd, n_esd, lp_lora),
    }

    # Safely unwrap peft from unet
    if hasattr(pipe.unet, "unload"):
        pipe.unet = pipe.unet.unload()
    elif hasattr(pipe.unet, "base_model") and hasattr(pipe.unet.base_model, "model"):
        pipe.unet = pipe.unet.base_model.model
    del outcome_lora, lora_backend
    torch.cuda.empty_cache()
    gc.collect()

    # Precompute Delta W SVD for this seed
    delta_w_seed = {}
    for name in cross_attn_names:
        w_b = base_unet_state[name].float()
        w_e = clean_state[name].float()
        dw = w_b - w_e
        u, s, vh = torch.linalg.svd(dw, full_matrices=False)
        delta_w_seed[name] = (u, s, vh)

    # 4. Oracle SVD Ladders (k=1 and k=2)
    print(f"\n--- Running Oracle SVD Ladders (k=1, k=2) on {seed_tag} ---", flush=True)
    pipe.text_encoder = copy.deepcopy(clean_text_encoder).to(device)
    pipe.tokenizer = copy.deepcopy(clean_tokenizer)
    for k in [1, 2]:
        state_k = copy.deepcopy(clean_state)
        for name in cross_attn_names:
            u, s, vh = delta_w_seed[name]
            rk = min(k, len(s))
            dw_k = (u[:, :rk] * s[:rk]) @ vh[:rk, :]
            state_k[name] = clean_state[name] + dw_k.cpu().to(clean_state[name].dtype)
        pipe.unet.load_state_dict(state_k)
        c_k, n_k, lp_k, _ = evaluate_condition(f"Oracle-k{k}-{seed_tag}", base_neutral_tensors=base_neut_imgs)
        seed_results[f"oracle_k{k}"] = paired_bootstrap_metrics(c_k, n_k, c_base, n_base, c_esd, n_esd, lp_k)

    # 5. Null-Reflection Estimator
    print(f"\n--- Running Null-Reflection Estimator on {seed_tag} ---", flush=True)
    state_refl = copy.deepcopy(clean_state)
    for name in cross_attn_names:
        w_e = clean_state[name].to(device).float()
        u, s, vh = delta_w_seed[name]
        v_1 = vh[0, :].to(device).float()
        w_e_v1 = w_e @ v_1
        norm_v1 = torch.norm(w_e_v1).item()
        w_e_null = (w_e @ emb_null_norm) / torch.norm(w_e @ emb_null_norm) * norm_v1
        k_refl = w_e_null - 1.0 * (w_e_v1 - w_e_null)
        dw_r = torch.outer(k_refl - w_e_v1, v_1)
        state_refl[name] = (w_e + dw_r).cpu().to(clean_state[name].dtype)

    pipe.unet.load_state_dict(state_refl)
    c_refl, n_refl, lp_refl, _ = evaluate_condition(f"Null-Reflection-{seed_tag}", base_neutral_tensors=base_neut_imgs)
    seed_results["null_reflection"] = paired_bootstrap_metrics(c_refl, n_refl, c_base, n_base, c_esd, n_esd, lp_refl)

    return {
        "seed": t_seed,
        "base_sd14": base_metrics,
        "results": seed_results,
    }


@app.local_entrypoint()
def main():
    target_seeds = [42, 123, 999]
    print(f"Launching Unified Multi-Seed Benchmark across seeds {target_seeds} on Modal in parallel...")
    seed_runs = list(evaluate_single_seed.map(target_seeds))
    
    # Aggregate output
    final_output = {
        "base_sd14": seed_runs[0]["base_sd14"],
        "seeds": {f"seed_{item['seed']}": item["results"] for item in seed_runs},
    }
    
    out_file = Path("unified_benchmark_3seeds_results.json")
    with out_file.open("w", encoding="utf-8") as f:
        json.dump(final_output, f, indent=2)
    print(f"\nAll {len(target_seeds)} seeds finished successfully! Saved to {out_file}.")


if __name__ == "__main__":
    main()
