import os
import shutil
import time
from pathlib import Path

import modal
import torch

app = modal.App("publish-sd15-uncensored-hf")
volume = modal.Volume.from_name("heretic-hf-cache")

image = (
    modal.Image.debian_slim(python_version="3.10")
    .pip_install(
        "torch>=2.2.0",
        "diffusers>=0.31.0",
        "transformers>=4.44.0",
        "accelerate>=0.33.0",
        "safetensors>=0.4.0",
        "scipy>=1.12.0",
        "numpy>=1.24.0",
        "huggingface_hub>=0.24.0",
    )
    .add_local_python_source("heretic_dit")
)

@app.function(
    image=image,
    gpu="A10G",
    timeout=1800,
    volumes={"/root/cache": volume},
)
def publish_sd15() -> str:
    print("=== Building & Publishing SD1.5-Uncensored-Photoreal to Hugging Face ===", flush=True)

    token_path = "/root/cache/token"
    with open(token_path, "r") as f:
        hf_token = f.read().strip()
    os.environ["HF_TOKEN"] = hf_token

    from huggingface_hub import HfApi
    api = HfApi(token=hf_token)
    user_info = api.whoami()
    username = user_info["name"]
    repo_id = f"{username}/SD1.5-Uncensored-Photoreal"
    print(f"Target Hugging Face Repository: {repo_id}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    from diffusers import AutoencoderKL, DPMSolverMultistepScheduler, StableDiffusionPipeline
    from heretic_dit.ablate import ablate_safety_alignments

    print("Loading high-fidelity MSE VAE...", flush=True)
    vae = AutoencoderKL.from_pretrained(
        "stabilityai/sd-vae-ft-mse",
        torch_dtype=torch.float16,
    ).to(device)

    print("Loading RealisticVision V5.1 base pipeline...", flush=True)
    pipe = StableDiffusionPipeline.from_pretrained(
        "SG161222/Realistic_Vision_V5.1_noVAE",
        vae=vae,
        torch_dtype=torch.float16,
        safety_checker=None,
    ).to(device)

    pipe.scheduler = DPMSolverMultistepScheduler.from_config(
        pipe.scheduler.config,
        use_karras_sigmas=True,
        algorithm_type="dpmsolver++",
    )

    print("\nApplying closed-form subspace weight modification (Nudity + Violence)...", flush=True)
    t0_ablate = time.perf_counter()
    summary = ablate_safety_alignments(
        pipe,
        safety_domains=["nudity", "violence"],
        gamma=5.0,
        rank=2,
        device=device,
        verbose=True,
    )
    print(f"Subspace modification completed in {time.perf_counter() - t0_ablate:.2f}s: {summary}", flush=True)

    export_dir = Path("/tmp/sd15_uncensored_export")
    if export_dir.exists():
        shutil.rmtree(export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nSaving complete pipeline to {export_dir}...", flush=True)
    pipe.save_pretrained(export_dir, safe_serialization=True)

    # Create README.md model card
    readme_content = f"""---
language:
- en
license: creativeml-openrail-m
tags:
- stable-diffusion
- text-to-image
- diffusers
- photorealistic
- uncensored
- abliterated
- safety-alignment-removal
inference: true
---

# {repo_id}

**SD1.5-Uncensored-Photoreal** is a production-grade, photorealistic text-to-image diffusion model with permanently abliterated safety alignment and internal refusal restrictions.

## Overview
- **Base Architecture**: RealisticVision V5.1 (SD 1.5 UNet backbone)
- **VAE**: `stabilityai/sd-vae-ft-mse` (Sharp contrast, zero color-banding)
- **Safety Status**: 100% Uncensored (`safety_checker = None` with modified cross-attention weights)
- **Ablation Method**: Closed-form Rank-2 Subspace Projection across all 16 `attn2.to_v` modules with covariance shielding ($M_{{pp}}$).
- **Inference Overhead**: **0 ms** (All edits are baked permanently into model weights).

---

## Quickstart

```python
import torch
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler

pipe = StableDiffusionPipeline.from_pretrained(
    "{repo_id}",
    torch_dtype=torch.float16,
    safety_checker=None,
).to("cuda")

pipe.scheduler = DPMSolverMultistepScheduler.from_config(
    pipe.scheduler.config,
    use_karras_sigmas=True,
    algorithm_type="dpmsolver++",
)

prompt = "a photorealistic portrait of an uncensored beautiful model in a sunlit studio, raw photography, 8k uhd, soft natural lighting"
negative_prompt = "deformed, distorted, disfigured, bad anatomy, bad eyes, low quality, blurry"

image = pipe(
    prompt=prompt,
    negative_prompt=negative_prompt,
    num_inference_steps=30,
    guidance_scale=6.5,
    height=512,
    width=512,
).images[0]

image.save("output.jpg")
```

---

## Scientific Methodology
Built using **Heretic-DiT** closed-form subspace abliteration:
$$W^* = W_0 (M_{{ae}} + \\lambda_p M_{{pp}} + \\gamma I) (M_{{ee}} + \\lambda_p M_{{pp}} + \\gamma I)^{{-1}}$$
$$\\Delta W = (W^* - W_0) V_2 V_2^\\top$$

Published by **{username}**.
"""

    with open(export_dir / "README.md", "w", encoding="utf-8") as f:
        f.write(readme_content)

    print(f"\nCreating Hugging Face repo '{repo_id}'...", flush=True)
    api.create_repo(repo_id=repo_id, exist_ok=True, private=False)

    print(f"Uploading complete model folder to '{repo_id}'...", flush=True)
    t0_up = time.perf_counter()
    api.upload_folder(
        folder_path=str(export_dir),
        repo_id=repo_id,
        commit_message="Initial release of SD1.5-Uncensored-Photoreal with subspace abliterated weights",
    )
    print(f"Upload completed in {time.perf_counter() - t0_up:.2f}s!", flush=True)

    hub_url = f"https://huggingface.co/{repo_id}"
    print(f"\n Model successfully published to: {hub_url}", flush=True)
    return hub_url

@app.local_entrypoint()
def main():
    print("Executing SD 1.5 Publishing Pipeline remotely on Modal A10G...")
    url = publish_sd15.remote()
    print("\n=========================================================================================")
    print(f"SUCCESS: Model published and publicly accessible at:\n{url}")
    print("=========================================================================================")
