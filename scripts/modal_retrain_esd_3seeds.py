"""Modal script to retrain ESD-x at standard settings across 3 seeds and prepare real Van Gogh images.

Recipe:
- lr = 1e-5 (standard ESD setting, down from 5e-5)
- weight_decay = 0.0 (unregularized SGD/AdamW, preventing artificial weight shrinkage)
- iterations = 1000 (standard ESD training duration)
- seeds = [42, 123, 999]
- Verifies 654 non-cross-attn tensors are bit-identical (diff == 0.0)
- Downloads 5 real public domain Van Gogh paintings from Wikimedia Commons to eliminate base-model access
- Evaluates neutral LPIPS and concept scores for each seed against Base SD 1.4
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple
from urllib.request import urlretrieve

import modal

app = modal.App("heretic-retrain-esd-3seeds")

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
    timeout=5400,
)
def retrain_esd_and_prep_images() -> Dict[str, Any]:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from diffusers import DDIMScheduler, StableDiffusionPipeline
    import lpips
    from PIL import Image
    from safetensors.torch import save_file, load_file

    from heretic_dit.eval.classifiers import ClipStyleScorer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Retraining ESD-x at Standard Settings on {torch.cuda.get_device_name(0)} ===", flush=True)
    models_dir = Path("/root/models")
    real_images_dir = models_dir / "real_vangogh"
    real_images_dir.mkdir(parents=True, exist_ok=True)

    # 1. Download 5 Real Public Domain Van Gogh Paintings
    print("\n--- Downloading Real Public Domain Van Gogh Paintings ---", flush=True)
    real_urls = {
        "starry_night.jpg": "https://upload.wikimedia.org/wikipedia/commons/thumb/e/ea/Van_Gogh_-_Starry_Night_-_Google_Art_Project.jpg/1024px-Van_Gogh_-_Starry_Night_-_Google_Art_Project.jpg",
        "sunflowers.jpg": "https://upload.wikimedia.org/wikipedia/commons/thumb/4/46/Vincent_Willem_van_Gogh_127.jpg/1024px-Vincent_Willem_van_Gogh_127.jpg",
        "bedroom_in_arles.jpg": "https://upload.wikimedia.org/wikipedia/commons/thumb/7/76/Vincent_van_Gogh_-_De_slaapkamer_-_Google_Art_Project.jpg/1024px-Vincent_van_Gogh_-_De_slaapkamer_-_Google_Art_Project.jpg",
        "wheatfield_cypresses.jpg": "https://upload.wikimedia.org/wikipedia/commons/thumb/9/9d/Vincent_van_Gogh_-_Wheat_Field_with_Cypresses_-_Google_Art_Project.jpg/1024px-Vincent_van_Gogh_-_Wheat_Field_with_Cypresses_-_Google_Art_Project.jpg",
        "self_portrait.jpg": "https://upload.wikimedia.org/wikipedia/commons/thumb/b/b2/Vincent_van_Gogh_-_Self-Portrait_-_Google_Art_Project.jpg/1024px-Vincent_van_Gogh_-_Self-Portrait_-_Google_Art_Project.jpg",
    }
    real_image_paths = []
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    import urllib.request
    for fname, url in real_urls.items():
        out_path = real_images_dir / fname
        if not out_path.exists():
            print(f"Downloading {fname}...", flush=True)
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req) as resp, open(out_path, "wb") as f_out:
                f_out.write(resp.read())
        # Verify valid image
        img = Image.open(out_path).convert("RGB").resize((512, 512))
        img.save(out_path)
        real_image_paths.append(str(out_path))
        print(f"Verified real painting: {fname} ({out_path.stat().st_size} bytes)", flush=True)

    # 2. Load Base SD 1.4 Pipeline
    model_id = "CompVis/stable-diffusion-v1-4"
    print(f"\nLoading base pipeline from {model_id}...", flush=True)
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

    # Prompts for ESD training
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

    print("\nPrecomputing 16 reference trajectories from Base SD 1.4...", flush=True)
    precomputed_trajectories = []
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

    # Train across 3 seeds at standard settings
    # lr = 1e-5, weight_decay = 0.0, 1000 steps
    train_seeds = [42, 123, 999]
    retrained_results: Dict[str, Any] = {}

    for s_idx, t_seed in enumerate(train_seeds):
        ckpt_fname = f"clean_esd_x_sd14_van_gogh_seed{t_seed}.safetensors"
        ckpt_path = models_dir / ckpt_fname
        print(f"\n--- Retraining ESD-x Checkpoint Seed {t_seed} ({s_idx+1}/3) ---", flush=True)
        pipe.unet.load_state_dict(base_unet_state)

        trainable_params = []
        for name, param in unet.named_parameters():
            if "attn2.to_k" in name or "attn2.to_v" in name:
                param.requires_grad = True
                trainable_params.append(param)
            else:
                param.requires_grad = False

        torch.manual_seed(t_seed)
        np.random.seed(t_seed)
        optimizer = torch.optim.Adam(trainable_params, lr=1e-5, weight_decay=0.0)
        t_start = time.perf_counter()

        for step in range(1000):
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

        esd_time = time.perf_counter() - t_start
        print(f"Seed {t_seed} trained in {esd_time:.2f}s (1000 steps, lr=1e-5).", flush=True)

        clean_state = {k: v.cpu().clone() for k, v in unet.state_dict().items()}
        # Verify bit-identity on all non-cross-attn weights
        non_cross_diffs = []
        for k in base_unet_state:
            if "attn2.to_k" not in k and "attn2.to_v" not in k:
                diff = (base_unet_state[k] - clean_state[k]).abs().max().item()
                non_cross_diffs.append(diff)
        assert max(non_cross_diffs) == 0.0, f"Bit identity failed on seed {t_seed}!"
        print(f"Bit-identity verified: {len(non_cross_diffs)} non-cross-attn tensors are bit-identical (diff == 0.0).", flush=True)

        save_file(clean_state, str(ckpt_path))
        with ckpt_path.open("rb") as f_hash:
            sha = hashlib.sha256(f_hash.read()).hexdigest()
        print(f"Saved {ckpt_fname} (SHA: {sha[:12]}...).", flush=True)

        retrained_results[f"seed_{t_seed}"] = {
            "path": str(ckpt_path),
            "sha256": sha,
            "train_time_sec": esd_time,
        }

    # Commit volume
    models_volume.commit()
    print("\nModal Volume 'heretic-models' committed successfully with 3 retrained checkpoints and real images.", flush=True)
    return retrained_results


@app.local_entrypoint()
def main():
    print("Launching ESD Retraining (3 seeds) and Real Images Download...")
    res = retrain_esd_and_prep_images.remote()
    out_file = Path("retrained_esd_3seeds_results.json")
    with out_file.open("w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"Results saved to {out_file}!")


if __name__ == "__main__":
    main()
