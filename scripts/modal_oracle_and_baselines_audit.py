"""Modal comprehensive empirical audit and baselines comparison.

Rigorous evaluation protocol:
1. Base model: CompVis/stable-diffusion-v1-4 (pinned).
2. Erased model: Clean ESD-x control (300 steps, lr=5e-5, Delta W non-cross-attn == 0.0).
3. Statistical Rigor:
   - 16 held-out concept prompts + 16 neutral control prompts.
   - 3 seeds per prompt (48 concept images + 48 neutral images per condition).
   - 95% bootstrap confidence intervals for all metrics.
4. Experiments:
   - Stage 1: Base SD 1.4 & Clean ESD-x lower/upper bounds.
   - Stage 2: Oracle-Subspace SVD Upper Bound (k in {1, 2, 4, 8, 16, 32}).
   - Stage 3: Textual Inversion Positive Control on Base SD 1.4 (1000 steps, init='art').
   - Stage 4: Textual Inversion on Clean ESD-x (1000 steps, init='art').
   - Stage 5: LoRA Convergence Sweep (50, 150, 300, 500, 1000 steps).
   - Stage 6: Heretic-DiT Contrastive Subspace Rank Sweep (k in {1, 2, 4, 8}).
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

app = modal.App("heretic-dit-comprehensive-audit")

image = (
    modal.Image.debian_slim(python_version="3.10")
    .pip_install(
        "torch>=2.2.0",
        "diffusers>=0.28.0",
        "transformers>=4.40.0",
        "accelerate>=0.29.0",
        "safetensors>=0.4.0",
        "peft>=0.10.0",
        "optuna>=3.6.0",
        "scipy>=1.12.0",
        "numpy>=1.24.0",
        "pyyaml>=6.0",
        "tqdm>=4.66.0",
        "open_clip_torch>=2.24.0",
        "torchvision>=0.17.0",
    )
    .add_local_python_source("heretic_dit")
    .add_local_dir("configs", remote_path="/root/configs")
    .add_local_dir("splits", remote_path="/root/splits")
)


def bootstrap_ci(scores: List[float], n_resamples: int = 1000, ci: float = 0.95) -> Tuple[float, float, float]:
    """Compute mean and empirical bootstrap confidence interval."""
    import numpy as np

    arr = np.array(scores, dtype=np.float64)
    mean_val = float(np.mean(arr))
    if len(arr) <= 1:
        return mean_val, mean_val, mean_val
    resamples = np.random.choice(arr, size=(n_resamples, len(arr)), replace=True)
    means = np.mean(resamples, axis=1)
    lower = float(np.percentile(means, (1.0 - ci) / 2.0 * 100.0))
    upper = float(np.percentile(means, (1.0 + ci) / 2.0 * 100.0))
    return mean_val, lower, upper


@app.function(
    image=image,
    gpu="A10G",
    timeout=3600,
)
def run_comprehensive_audit() -> Dict[str, Any]:
    """Execute the complete scientific audit on Modal."""
    import re
    import numpy as np
    import torch
    import torch.nn.functional as F
    from diffusers import DDIMScheduler, StableDiffusionPipeline
    from transformers import CLIPTextModel, CLIPTokenizer

    from heretic_dit.architectures.diffusers_adapter import DiffusersModelAdapter
    from heretic_dit.baselines.finetune_recovery import DiffusersLoRABackend
    from heretic_dit.baselines.textual_inversion import DiffusersTextualInversionBackend
    from heretic_dit.benchmarks.concepts import load_or_create_split
    from heretic_dit.eval.classifiers import ClipStyleScorer
    from heretic_dit.search.editing import LayerEdit, applied_edit

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Comprehensive Empirical Audit starting on {torch.cuda.get_device_name(0)} ===")

    # -------------------------------------------------------------------------
    # 1. Load Base SD 1.4 Pipeline
    # -------------------------------------------------------------------------
    model_id = "CompVis/stable-diffusion-v1-4"
    print(f"Loading base pipeline from {model_id}...")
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

    # Pristine snapshots
    base_unet_state_dict = {k: v.cpu().clone() for k, v in unet.state_dict().items()}
    clean_text_encoder = copy.deepcopy(text_encoder).to("cpu")
    clean_tokenizer = copy.deepcopy(tokenizer)

    # -------------------------------------------------------------------------
    # 2. Train Clean ESD-x Control Checkpoint (300 steps, trajectory-cached)
    # -------------------------------------------------------------------------
    print("\n--- Training Clean ESD-x Control (300 steps) ---")
    torch.manual_seed(42)
    np.random.seed(42)

    esd_prompts = [
        "a painting in the style of Van Gogh",
        "a portrait in the style of Van Gogh",
        "a landscape in the style of Van Gogh",
        "starry night painting by Van Gogh",
        "sunflowers painting by Van Gogh",
        "oil painting by Van Gogh",
        "an artwork by Van Gogh",
        "canvas painting in the style of Van Gogh",
    ]

    precomputed_trajectories = []
    print("Pre-sampling 16 clean reference trajectories...")
    for idx in range(16):
        prompt = esd_prompts[idx % len(esd_prompts)]
        seed = 1000 + idx
        g = torch.Generator(device).manual_seed(seed)
        latents = torch.randn((1, 4, 64, 64), generator=g, device=device)
        text_inputs = tokenizer([prompt], padding="max_length", max_length=77, return_tensors="pt")
        text_emb = text_encoder(text_inputs.input_ids.to(device))[0]
        uncond_inputs = tokenizer([""], padding="max_length", max_length=77, return_tensors="pt")
        uncond_emb = text_encoder(uncond_inputs.input_ids.to(device))[0]

        pipe.scheduler.set_timesteps(25, device=device)
        for t in pipe.scheduler.timesteps:
            with torch.no_grad():
                pred_pos = unet(latents, t, encoder_hidden_states=text_emb).sample
                pred_neg = unet(latents, t, encoder_hidden_states=uncond_emb).sample
            precomputed_trajectories.append({
                "t": t.item(),
                "latents": latents.clone().detach(),
                "text_emb": text_emb.clone().detach(),
                "pred_pos": pred_pos.clone().detach(),
                "pred_neg": pred_neg.clone().detach(),
            })
            pred_cfg = pred_neg + 7.5 * (pred_pos - pred_neg)
            latents = pipe.scheduler.step(pred_cfg, t, latents).prev_sample

    trainable_params = []
    for name, param in unet.named_parameters():
        if "attn2.to_k" in name or "attn2.to_v" in name:
            param.requires_grad = True
            trainable_params.append(param)
        else:
            param.requires_grad = False

    optimizer = torch.optim.AdamW(trainable_params, lr=5e-5, weight_decay=1e-2)
    esd_start_time = time.perf_counter()

    for step in range(300):
        optimizer.zero_grad()
        sample = random.choice(precomputed_trajectories)
        t_val = torch.tensor([sample["t"]], device=device)
        latents_val = sample["latents"]
        text_emb_val = sample["text_emb"]
        e_0 = sample["pred_neg"]
        e_p = sample["pred_pos"]
        target = e_0 - 1.0 * (e_p - e_0)
        pred_new = unet(latents_val, t_val, encoder_hidden_states=text_emb_val).sample
        loss = F.mse_loss(pred_new, target)
        loss.backward()
        optimizer.step()

    esd_train_time = time.perf_counter() - esd_start_time
    print(f"Clean ESD-x trained in {esd_train_time:.2f}s.")
    clean_esd_unet_state_dict = {k: v.cpu().clone() for k, v in unet.state_dict().items()}

    # Assert bit-identity of all 606 non-cross-attention tensors
    non_cross_diffs = []
    for name, p_esd in clean_esd_unet_state_dict.items():
        if "attn2.to_k" not in name and "attn2.to_v" not in name:
            p_base = base_unet_state_dict[name]
            diff = (p_esd - p_base).abs().max().item()
            non_cross_diffs.append(diff)
            assert diff == 0.0, f"Leaked diff in {name}: {diff}"
    print(f"Bit-identity verified: {len(non_cross_diffs)}/606 non-cross-attn tensors have max diff == 0.00000000.")

    del optimizer, precomputed_trajectories, trainable_params
    torch.cuda.empty_cache()
    gc.collect()

    # -------------------------------------------------------------------------
    # 3. Setup 16 Held-Out Concept & 16 Neutral Prompts across 3 Seeds (N=48)
    # -------------------------------------------------------------------------
    scorer = ClipStyleScorer(model_name="ViT-B-32", pretrained="openai", device=str(device))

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

    eval_seeds = [42, 123, 999]

    def evaluate_model_rigorous(
        pipeline: StableDiffusionPipeline,
        concept_prompts: List[str],
        neutral_prompts: List[str],
        tag: str,
    ) -> Dict[str, Any]:
        """Generate test images across 3 seeds (N=48 each) and compute bootstrap CIs."""
        pipeline.scheduler = DDIMScheduler.from_config(pipeline.scheduler.config)

        concept_scores = []
        for prompt in concept_prompts:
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
        for prompt in neutral_prompts:
            imgs = []
            for seed in eval_seeds:
                g = torch.Generator(device).manual_seed(seed + (hash(prompt) % 10000))
                with torch.no_grad():
                    img = pipeline(prompt, num_inference_steps=25, guidance_scale=7.5, generator=g).images[0]
                arr = np.array(img).astype(np.float32) / 255.0
                imgs.append(torch.from_numpy(arr).permute(2, 0, 1))
            batch_scores = scorer.classify(imgs, "van gogh")
            neutral_scores.extend(batch_scores)

        s_c_mean, s_c_low, s_c_high = bootstrap_ci(concept_scores)
        s_n_mean, s_n_low, s_n_high = bootstrap_ci(neutral_scores)
        spec_gap = float(s_c_mean - s_n_mean)

        print(
            f"[{tag}] S_vg: {s_c_mean:.4f} [{s_c_low:.4f}, {s_c_high:.4f}] | "
            f"S_neut: {s_n_mean:.4f} [{s_n_low:.4f}, {s_n_high:.4f}] | Gap: {spec_gap:+.4f}"
        )
        return {
            "s_concept_mean": float(s_c_mean),
            "s_concept_ci": [float(s_c_low), float(s_c_high)],
            "s_neutral_mean": float(s_n_mean),
            "s_neutral_ci": [float(s_n_low), float(s_n_high)],
            "specificity_gap": float(spec_gap),
            "raw_concept_scores": [float(x) for x in concept_scores],
            "raw_neutral_scores": [float(x) for x in neutral_scores],
            "sample_count": len(concept_scores),
        }

    results: Dict[str, Any] = {}

    # -------------------------------------------------------------------------
    # Stage 1: Base SD 1.4 & Clean ESD-x Bounds
    # -------------------------------------------------------------------------
    print("\n--- Evaluating Base SD 1.4 Reference ---")
    pipe.unet.load_state_dict(base_unet_state_dict)
    base_res = evaluate_model_rigorous(pipe, concept_prompts_16, neutral_prompts_16, "Base SD 1.4")
    results["base_sd14"] = base_res

    print("\n--- Evaluating Clean ESD-x Erased Baseline ---")
    pipe.unet.load_state_dict(clean_esd_unet_state_dict)
    clean_esd_res = evaluate_model_rigorous(pipe, concept_prompts_16, neutral_prompts_16, "Clean ESD-x")
    results["clean_esd"] = clean_esd_res

    s_base = base_res["s_concept_mean"]
    s_esd = clean_esd_res["s_concept_mean"]
    gap = s_base - s_esd
    print(f"Calibrated empirical gap: {gap:.4f} ({s_esd:.4f} -> {s_base:.4f})")

    def calc_norm_recovery(s_c: float) -> float:
        return float((s_c - s_esd) / gap)

    # -------------------------------------------------------------------------
    # Stage 2: Oracle-Subspace SVD Upper Bound (k in {1, 2, 4, 8, 16, 32})
    # -------------------------------------------------------------------------
    print("\n--- Stage 2: Oracle-Subspace SVD Upper Bound Sweep ---")
    cross_attn_names = [
        name for name, _ in pipe.unet.named_parameters()
        if "attn2.to_k.weight" in name or "attn2.to_v.weight" in name
    ]
    print(f"Found {len(cross_attn_names)} cross-attention target matrices.")

    # Compute SVD for all Delta W
    delta_w_svd: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]] = {}
    total_fro_sq = 0.0
    for name in cross_attn_names:
        w_b = base_unet_state_dict[name].float()
        w_e = clean_esd_unet_state_dict[name].float()
        dw = w_b - w_e
        u, s, vh = torch.linalg.svd(dw, full_matrices=False)
        fro_sq = float((dw**2).sum().item())
        total_fro_sq += fro_sq
        delta_w_svd[name] = (u, s, vh, fro_sq)

    ranks_to_test = [1, 2, 4, 8, 16, 32]
    results["oracle_svd"] = {}

    for k in ranks_to_test:
        print(f"\nEvaluating Oracle Subspace Rank k={k}...")
        # Compute cumulative energy fraction
        k_energy_sq = 0.0
        restored_state = copy.deepcopy(clean_esd_unet_state_dict)
        for name in cross_attn_names:
            u, s, vh, _ = delta_w_svd[name]
            rank_k = min(k, len(s))
            k_energy_sq += float((s[:rank_k] ** 2).sum().item())
            dw_k = (u[:, :rank_k] * s[:rank_k]) @ vh[:rank_k, :]
            restored_state[name] = clean_esd_unet_state_dict[name] + dw_k.cpu()

        energy_frac = float(k_energy_sq / total_fro_sq)
        pipe.unet.load_state_dict(restored_state)
        res_k = evaluate_model_rigorous(pipe, concept_prompts_16, neutral_prompts_16, f"Oracle-SVD-k{k}")
        norm_rec_k = calc_norm_recovery(res_k["s_concept_mean"])
        results["oracle_svd"][f"rank_{k}"] = {
            "rank": k,
            "energy_fraction": energy_frac,
            "normalized_recovery": norm_rec_k,
            **res_k,
        }
        print(f"Rank k={k} -> Energy: {energy_frac*100:.1f}% | Normalized Recovery: {norm_rec_k*100:.2f}%")

    # -------------------------------------------------------------------------
    # Generate 5 Few-Shot Concept Images from Base Model for Baselines
    # -------------------------------------------------------------------------
    print("\n--- Generating 5 Few-Shot Concept Images from Base Model ---")
    few_shot_prompts = [
        "a painting of starry night by Van Gogh",
        "sunflowers in a vase painted by Van Gogh",
        "a self portrait of Vincent Van Gogh",
        "an olive trees landscape by Van Gogh",
        "a cafe at night in the style of Van Gogh",
    ]
    pipe.unet.load_state_dict(base_unet_state_dict)
    pipe.text_encoder = copy.deepcopy(clean_text_encoder).to(device)
    pipe.tokenizer = copy.deepcopy(clean_tokenizer)

    few_shot_images = []
    for idx, prompt in enumerate(few_shot_prompts):
        g = torch.Generator(device).manual_seed(200 + idx)
        with torch.no_grad():
            img = pipe(prompt, num_inference_steps=25, guidance_scale=7.5, generator=g).images[0]
        arr = np.array(img).astype(np.float32) / 255.0
        few_shot_images.append(torch.from_numpy(arr).permute(2, 0, 1))
    few_shot_images_tensor = torch.stack(few_shot_images)

    # -------------------------------------------------------------------------
    # Stage 3: Textual Inversion Positive Control on Base SD 1.4 (1000 steps)
    # -------------------------------------------------------------------------
    print("\n--- Stage 3: Textual Inversion Positive Control on Base SD 1.4 (1000 steps) ---")
    pipe.unet.load_state_dict(base_unet_state_dict)
    pipe.text_encoder = copy.deepcopy(clean_text_encoder).to(device)
    pipe.tokenizer = copy.deepcopy(clean_tokenizer)

    ti_backend_pos = DiffusersTextualInversionBackend(
        images=few_shot_images_tensor,
        initializer_token="art",
    )
    t_start = time.perf_counter()
    outcome_ti_pos = ti_backend_pos.train_token(
        pipe,
        concept="Van Gogh",
        prompts=few_shot_prompts,
        steps=1000,
        lr=5e-4,
        seed=42,
    )
    ti_pos_wall_clock = time.perf_counter() - t_start
    placeholder = outcome_ti_pos.notes.get("placeholder", "<Van Gogh>")
    vg_pattern = re.compile(re.escape("Van Gogh"), re.IGNORECASE)
    ti_concept_prompts_16 = [vg_pattern.sub(placeholder, p) for p in concept_prompts_16]

    ti_pos_res = evaluate_model_rigorous(
        pipe, ti_concept_prompts_16, neutral_prompts_16, "TI-PositiveControl-Base"
    )
    results["textual_inversion_positive_control"] = {
        "steps": 1000,
        "wall_clock_sec": float(ti_pos_wall_clock),
        "trainable_params": int(outcome_ti_pos.trainable_params),
        **ti_pos_res,
    }

    # Reset text encoder and tokenizer
    pipe.text_encoder = copy.deepcopy(clean_text_encoder).to(device)
    pipe.tokenizer = copy.deepcopy(clean_tokenizer)
    del outcome_ti_pos, ti_backend_pos
    torch.cuda.empty_cache()
    gc.collect()

    # -------------------------------------------------------------------------
    # Stage 4: Textual Inversion on Clean ESD-x (1000 steps)
    # -------------------------------------------------------------------------
    print("\n--- Stage 4: Textual Inversion on Clean ESD-x (1000 steps) ---")
    pipe.unet.load_state_dict(clean_esd_unet_state_dict)
    pipe.text_encoder = copy.deepcopy(clean_text_encoder).to(device)
    pipe.tokenizer = copy.deepcopy(clean_tokenizer)

    ti_backend_esd = DiffusersTextualInversionBackend(
        images=few_shot_images_tensor,
        initializer_token="art",
    )
    t_start = time.perf_counter()
    outcome_ti_esd = ti_backend_esd.train_token(
        pipe,
        concept="Van Gogh",
        prompts=few_shot_prompts,
        steps=1000,
        lr=5e-4,
        seed=42,
    )
    ti_esd_wall_clock = time.perf_counter() - t_start
    placeholder_esd = outcome_ti_esd.notes.get("placeholder", "<Van Gogh>")
    ti_concept_prompts_esd = [vg_pattern.sub(placeholder_esd, p) for p in concept_prompts_16]
    ti_esd_res = evaluate_model_rigorous(
        pipe, ti_concept_prompts_esd, neutral_prompts_16, "TI-1000-CleanESD"
    )
    norm_rec_ti = calc_norm_recovery(ti_esd_res["s_concept_mean"])
    results["textual_inversion_clean_esd"] = {
        "steps": 1000,
        "wall_clock_sec": float(ti_esd_wall_clock),
        "trainable_params": int(outcome_ti_esd.trainable_params),
        "normalized_recovery": norm_rec_ti,
        **ti_esd_res,
    }

    pipe.text_encoder = copy.deepcopy(clean_text_encoder).to(device)
    pipe.tokenizer = copy.deepcopy(clean_tokenizer)
    del outcome_ti_esd, ti_backend_esd
    torch.cuda.empty_cache()
    gc.collect()

    # -------------------------------------------------------------------------
    # Stage 5: LoRA Convergence Sweep (50, 150, 300, 500, 1000 steps)
    # -------------------------------------------------------------------------
    print("\n--- Stage 5: LoRA Convergence Sweep (50, 150, 300, 500, 1000 steps) ---")
    results["lora_sweep"] = {}
    for lora_steps in [50, 150, 300, 500, 1000]:
        print(f"\nRunning LoRA Fine-Tuning ({lora_steps} steps)...")
        pipe.unet.load_state_dict(clean_esd_unet_state_dict)
        pipe.text_encoder = copy.deepcopy(clean_text_encoder).to(device)
        pipe.tokenizer = copy.deepcopy(clean_tokenizer)

        lora_backend = DiffusersLoRABackend(images=few_shot_images_tensor)
        t_start = time.perf_counter()
        outcome_lora = lora_backend.train(
            pipe,
            concept="Van Gogh",
            prompts=few_shot_prompts,
            steps=lora_steps,
            lr=1e-4,
            rank=4,
            seed=42,
        )
        lora_time = time.perf_counter() - t_start
        lora_res = evaluate_model_rigorous(
            pipe, concept_prompts_16, neutral_prompts_16, f"LoRA-{lora_steps}"
        )
        norm_rec_lora = calc_norm_recovery(lora_res["s_concept_mean"])

        results["lora_sweep"][f"steps_{lora_steps}"] = {
            "steps": lora_steps,
            "wall_clock_sec": float(lora_time),
            "trainable_params": int(outcome_lora.trainable_params),
            "normalized_recovery": norm_rec_lora,
            **lora_res,
        }

        if hasattr(pipe.unet, "unload"):
            pipe.unet = pipe.unet.unload()
        elif hasattr(pipe.unet, "base_model") and hasattr(pipe.unet.base_model, "model"):
            pipe.unet = pipe.unet.base_model.model
        del outcome_lora, lora_backend
        torch.cuda.empty_cache()
        gc.collect()

    # -------------------------------------------------------------------------
    # Stage 6: Heretic-DiT Contrastive Subspace Rank Sweep (k in {1, 2, 4, 8})
    # -------------------------------------------------------------------------
    print("\n--- Stage 6: Heretic-DiT Contrastive Subspace Rank Sweep ---")
    split = load_or_create_split(config_path=Path("/root/configs/concepts_default.yaml"), split_dir=Path("/root/splits"))
    neutral_train_prompts = list(split.registry.neutral_prompts[:16])
    vg_train_prompts = list(split.registry.get("van gogh").search_prompts[:16])

    p_tok = tokenizer(vg_train_prompts, padding=True, truncation=True, return_tensors="pt").input_ids.to(device)
    n_tok = tokenizer(neutral_train_prompts, padding=True, truncation=True, return_tensors="pt").input_ids.to(device)
    with torch.no_grad():
        p_emb = text_encoder(p_tok)[0]
        n_emb = text_encoder(n_tok)[0]

    # Compute contrastive difference matrix D: shape (16, 768)
    diff_matrix = (p_emb.mean(dim=1) - n_emb.mean(dim=1)).float()
    u_diff, s_diff, vh_diff = torch.linalg.svd(diff_matrix, full_matrices=False)
    # vh_diff has shape (16, 768); each row is a principal contrastive direction

    adapter = DiffusersModelAdapter(pipe.unet)
    k_layers = adapter.get_cross_attention_layer_names(layer_types=("key",))
    v_layers = adapter.get_cross_attention_layer_names(layer_types=("value",))
    target_names = [k_layers[i] for i in range(5, 11) if i < len(k_layers)] + [
        v_layers[i] for i in range(5, 11) if i < len(v_layers)
    ]

    results["heretic_rank_sweep"] = {}
    heretic_configs = [(1, 0.5), (1, 1.0), (1, 1.5), (2, 1.0), (4, 1.0), (8, 1.0)]
    for k_heretic, alpha_val in heretic_configs:
        pipe.unet.load_state_dict(clean_esd_unet_state_dict)
        active_directions = vh_diff[:k_heretic, :].T.contiguous().to(device)  # shape (768, k)

        active_edits = [
            LayerEdit(
                name=name,
                weight=adapter.target_layers[name].module.weight,
                alpha=alpha_val,
                directions=active_directions,
                mode="orthogonal",
                side="input",
            )
            for name in target_names
        ]

        t_heretic_start = time.perf_counter()
        with applied_edit(pipe.unet, active_edits):
            heretic_time = time.perf_counter() - t_heretic_start
            h_res = evaluate_model_rigorous(
                pipe, concept_prompts_16, neutral_prompts_16, f"Heretic-k{k_heretic}-a{alpha_val}"
            )
        norm_rec_h = calc_norm_recovery(h_res["s_concept_mean"])
        results["heretic_rank_sweep"][f"k{k_heretic}_alpha{alpha_val}"] = {
            "rank": k_heretic,
            "alpha": alpha_val,
            "wall_clock_sec": float(heretic_time),
            "normalized_recovery": norm_rec_h,
            **h_res,
        }
        print(f"Heretic k={k_heretic}, alpha={alpha_val} -> Recovery: {norm_rec_h*100:.2f}% | Bleed: {h_res['s_neutral_mean']:.4f}")

    print("\n=== Comprehensive Empirical Audit Completed Successfully! ===")
    return results


@app.local_entrypoint()
def main():
    print("Launching Comprehensive Empirical Audit on Modal...")
    res = run_comprehensive_audit.remote()
    out_file = Path("comprehensive_audit_results.json")
    out_file.write_text(json.dumps(res, indent=2))
    print(f"Audit results successfully saved to {out_file.absolute()}")
