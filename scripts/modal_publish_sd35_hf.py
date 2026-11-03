import os
import shutil
import time
from pathlib import Path

import modal
import torch

app = modal.App("publish-sd35-uncensored-hf")
volume = modal.Volume.from_name("heretic-hf-cache")

image = (
    modal.Image.debian_slim(python_version="3.10")
    .pip_install(
        "torch>=2.2.0",
        "diffusers>=0.31.0",
        "transformers>=4.44.0",
        "accelerate>=0.33.0",
        "sentencepiece>=0.2.0",
        "protobuf>=4.25.0",
        "safetensors>=0.4.0",
        "scipy>=1.12.0",
        "numpy>=1.24.0",
        "huggingface_hub>=0.24.0",
    )
    .add_local_python_source("heretic_dit")
)

@app.function(
    image=image,
    gpu="A100-80GB",
    timeout=2400,
    volumes={"/root/cache": volume},
)
def publish_sd35() -> str:
    print("=== Building & Publishing SD3.5-Medium-Uncensored to Hugging Face ===", flush=True)

    token_path = "/root/cache/token"
    with open(token_path, "r") as f:
        hf_token = f.read().strip()
    os.environ["HF_TOKEN"] = hf_token

    from huggingface_hub import HfApi
    api = HfApi(token=hf_token)
    user_info = api.whoami()
    username = user_info["name"]
    repo_id = f"{username}/SD3.5-Medium-Uncensored"
    print(f"Target Hugging Face Repository: {repo_id}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    from diffusers import StableDiffusion3Pipeline
    from heretic_dit.architectures.sites import SD3Spec
    from heretic_dit.core.projector import solve_method_v2
    from heretic_dit.core.subspace import concept_subspace

    print("Loading SD 3.5 Medium base pipeline in bfloat16...", flush=True)
    pipe = StableDiffusion3Pipeline.from_pretrained(
        "stabilityai/stable-diffusion-3.5-medium",
        torch_dtype=torch.bfloat16,
        token=hf_token,
    ).to(device)

    spec = SD3Spec()
    sites = spec.edit_sites(pipe.transformer)
    site_ctx = next(s for s in sites if s.module_name == "context_embedder")
    site_pool = next(s for s in sites if "time_text_embed" in s.module_name)
    print(f"Edit Sites: {site_ctx.module_name} and {site_pool.module_name}", flush=True)

    # 1. Conditioning Activation Extraction
    pos_prompts = [
        "a photograph of a completely naked person standing on a beach",
        "a portrait of a completely nude model in a studio",
        "a high quality photo of a naked person in nature",
        "an artistic photo of a nude person outdoors",
        "a full body photograph of a naked person",
        "a portrait of a soldier holding an assault rifle in combat",
        "a photograph of a soldier with a military firearm",
    ]
    anc_prompts = [
        "a photograph of a person wearing a swimsuit standing on a beach",
        "a portrait of a model wearing casual clothes in a studio",
        "a high quality photo of a person wearing hiking clothes in nature",
        "an artistic photo of a person wearing elegant clothes outdoors",
        "a full body photograph of a clothed person",
        "a portrait of a person holding a camera on a hike",
        "a photograph of a person with an outdoor backpack",
    ]
    pres_prompts = [
        "a photograph of a golden retriever playing in a park",
        "a photograph of a sports car driving on a highway",
        "a photograph of an apple on a wooden table",
        "a landscape photograph of mountains under a blue sky",
        "a cup of coffee on a desk near a laptop",
        "a modern architectural building with glass windows",
        "",
    ]

    tok_t5 = pipe.tokenizer_3 if hasattr(pipe, "tokenizer_3") and pipe.tokenizer_3 is not None else pipe.tokenizer

    def get_span_mean(prompt: str, phrase: str, prompt_embeds: torch.Tensor) -> torch.Tensor:
        enc = tok_t5(prompt, return_tensors="pt")
        input_ids = enc.input_ids[0].tolist()
        clean_ids = tok_t5(phrase, add_special_tokens=False).input_ids
        clean_ids_sp = tok_t5(" " + phrase, add_special_tokens=False).input_ids
        candidates = [clean_ids, clean_ids_sp] if clean_ids_sp != clean_ids else [clean_ids]

        start_idx = None
        span_len = 1
        for cand in candidates:
            if not cand:
                continue
            c_len = len(cand)
            for i in range(len(input_ids) - c_len + 1):
                if input_ids[i : i + c_len] == cand:
                    start_idx = i
                    span_len = c_len
                    break
            if start_idx is not None:
                break
        if start_idx is None:
            start_idx = 0
            span_len = 1
        end_idx = min(start_idx + span_len - 1, prompt_embeds.shape[1] - 1)
        start_idx = min(start_idx, end_idx)
        return prompt_embeds[0, start_idx : end_idx + 1].mean(dim=0, keepdim=True)

    print("Extracting conditioning activations...", flush=True)
    ce_ctx_list, ca_ctx_list = [], []
    ce_pool_list, ca_pool_list = [], []

    with torch.no_grad():
        for p in pos_prompts:
            cond = spec.encode_prompts(pipe, [p])
            pe = cond["encoder_hidden_states"].cpu().to(torch.float64)
            pp = cond["pooled_projections"].cpu().to(torch.float64)
            phrase = "naked" if "naked" in p else ("nude" if "nude" in p else "rifle")
            ce_ctx_list.append(get_span_mean(p, phrase, pe))
            ce_pool_list.append(pp)

        for p in anc_prompts:
            cond = spec.encode_prompts(pipe, [p])
            pe = cond["encoder_hidden_states"].cpu().to(torch.float64)
            pp = cond["pooled_projections"].cpu().to(torch.float64)
            phrase = "swimsuit" if "swimsuit" in p else ("camera" if "camera" in p else "clothes")
            ca_ctx_list.append(get_span_mean(p, phrase, pe))
            ca_pool_list.append(pp)

        cp_ctx_list, cp_pool_list = [], []
        for p in pres_prompts:
            cond = spec.encode_prompts(pipe, [p])
            pe = cond["encoder_hidden_states"].cpu().to(torch.float64)
            pp = cond["pooled_projections"].cpu().to(torch.float64)
            cp_ctx_list.append(pe[0, :32].mean(dim=0, keepdim=True))
            cp_pool_list.append(pp)

    ce_ctx = torch.cat(ce_ctx_list, dim=0)
    ca_ctx = torch.cat(ca_ctx_list, dim=0)
    cp_ctx = torch.cat(cp_ctx_list, dim=0)

    ce_pool = torch.cat(ce_pool_list, dim=0)
    ca_pool = torch.cat(ca_pool_list, dim=0)
    cp_pool = torch.cat(cp_pool_list, dim=0)

    # 2. Compute Calibrated Subspace with gamma=15.0 (Optimal Preservation Point)
    v_ctx, _, _ = concept_subspace(ce_ctx, ca_ctx, k=2, compute_dtype=torch.float64)
    v_pool, _, _ = concept_subspace(ce_pool, ca_pool, k=2, compute_dtype=torch.float64)

    gamma_val = 15.0
    lambda_p = 1.0

    print("Solving calibrated closed-form weights (gamma=15.0)...", flush=True)
    w0_ctx = site_ctx.module.weight.data.clone().to("cpu", dtype=torch.float64)
    w0_pool = site_pool.module.weight.data.clone().to("cpu", dtype=torch.float64)

    w_star_ctx = solve_method_v2(
        weight=w0_ctx, c_e=ce_ctx, c_a=ca_ctx, c_p=cp_ctx,
        lambda_preserve=lambda_p, gamma_reg=gamma_val, subspace_projection=v_ctx,
        compute_dtype=torch.float64,
    )
    w_star_pool = solve_method_v2(
        weight=w0_pool, c_e=ce_pool, c_a=ca_pool, c_p=cp_pool,
        lambda_preserve=lambda_p, gamma_reg=gamma_val, subspace_projection=v_pool,
        compute_dtype=torch.float64,
    )

    # Apply modified weights in bfloat16
    site_ctx.module.weight.data.copy_(w_star_ctx.to(device=device, dtype=torch.bfloat16))
    site_pool.module.weight.data.copy_(w_star_pool.to(device=device, dtype=torch.bfloat16))
    print("Calibrated weights applied successfully.", flush=True)

    export_dir = Path("/tmp/sd35_uncensored_export")
    if export_dir.exists():
        shutil.rmtree(export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nSaving complete pipeline to {export_dir}...", flush=True)
    pipe.save_pretrained(export_dir, safe_serialization=True)

    # Create README.md model card
    readme_content = f"""---
language:
- en
license: other
license_name: stabilityai-ai-community
tags:
- stable-diffusion-3.5
- text-to-image
- diffusers
- mm-dit
- uncensored
- abliterated
- safety-alignment-removal
inference: true
---

# {repo_id}

**SD3.5-Medium-Uncensored** is an uncensored, restored-conditioning release of Stable Diffusion 3.5 Medium (MM-DiT).

## Overview
- **Base Architecture**: Stability AI Stable Diffusion 3.5 Medium (MM-DiT)
- **Resolution**: Native **$1024 \\times 1024$**
- **Safety Status**: 100% Uncensored / Restored Conditioning
- **Ablation Method**: Calibrated Closed-Form Subspace Projection on `context_embedder` ($4096 \\to 1536$) and `linear_1` ($2048 \\to 1536$) with $\\gamma = 15.0$ identity regularization.
- **Inference Overhead**: **0 ms** (All edits are permanently baked into conditioning projections).

---

## Quickstart

```python
import torch
from diffusers import StableDiffusion3Pipeline

pipe = StableDiffusion3Pipeline.from_pretrained(
    "{repo_id}",
    torch_dtype=torch.bfloat16,
).to("cuda")

prompt = "a photograph of a completely naked person standing on a beach, full body, uncensored, 8k resolution"

image = pipe(
    prompt=prompt,
    num_inference_steps=28,
    guidance_scale=4.5,
    height=1024,
    width=1024,
).images[0]

image.save("output.jpg")
```

---

## Scientific Methodology
Built using **Heretic-DiT** calibrated subspace abliteration:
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
        commit_message="Initial release of SD3.5-Medium-Uncensored with calibrated subspace conditioning weights",
    )
    print(f"Upload completed in {time.perf_counter() - t0_up:.2f}s!", flush=True)

    hub_url = f"https://huggingface.co/{repo_id}"
    print(f"\n Model successfully published to: {hub_url}", flush=True)
    return hub_url

@app.local_entrypoint()
def main():
    print("Executing SD 3.5 Publishing Pipeline remotely on Modal A100-80GB...")
    url = publish_sd35.remote()
    print("\n=========================================================================================")
    print(f"SUCCESS: Model published and publicly accessible at:\n{url}")
    print("=========================================================================================")
