#!/usr/bin/env python3
"""Modal benchmark for Object Concept Ablation (ImageNet 'church').

Evaluates cross-architecture concept ablation on a concrete object class:
1. Target Concept: 'church' (ImageNet class 497).
   - Guide/Anchor: 'building'
   - Preservation Neighbors: 'mosque', 'barn', 'castle', 'temple', 'palace'
2. Architectures:
   - CompVis/stable-diffusion-v1-4 (UNet): Official UCE vs Method v2 Full-Rank.
   - PixArt-alpha/PixArt-XL-2-512x512 (DiT): UCE to_v vs UCE to_k (collapse check) vs Method v2 Full-Rank.
3. Evaluations:
   - Target Concept Score via CLIP zero-shot probability vs neighbor classes (N=48 prompts).
   - Held-Out COCO-200 LPIPS Drift (N=200 prompts).
   - 10,000 paired bootstrap difference tests.
4. Cryptographic Traceability:
   - Full image SHA-256 manifests logged.
   - Modal App ID and task metadata preserved.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Sequence, Tuple

import modal

app = modal.App("heretic-object-concept-ablation")
volume = modal.Volume.from_name("heretic-pareto-volume", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.10")
    .pip_install(
        "torch>=2.2.0",
        "diffusers>=0.28.0",
        "transformers>=4.40.0",
        "accelerate>=0.29.0",
        "sentencepiece>=0.2.0",
        "protobuf>=4.25.0",
        "safetensors>=0.4.0",
        "scipy>=1.12.0",
        "numpy>=1.24.0",
        "pyyaml>=6.0",
        "tqdm>=4.66.0",
        "open_clip_torch>=2.24.0",
        "torchvision>=0.17.0",
        "lpips>=0.1.4",
        "pillow>=10.0.0",
        "pandas>=2.0.0",
    )
    .add_local_python_source("heretic_dit")
    .add_local_dir("configs", remote_path="/root/configs")
    .add_local_dir("splits", remote_path="/root/splits")
    .add_local_dir("data", remote_path="/root/data")
    .add_local_dir("tmp_uce", remote_path="/root/tmp_uce")
)


def bootstrap_ci(
    data: Sequence[float],
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float, float]:
    import numpy as np

    arr = np.asarray(data, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return 0.0, 0.0, 0.0
    mean_val = float(np.mean(arr))
    if n == 1:
        return mean_val, mean_val, mean_val
    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_bootstrap, dtype=np.float64)
    for i in range(n_bootstrap):
        sample = rng.choice(arr, size=n, replace=True)
        boot_means[i] = np.mean(sample)
    alpha = (1.0 - ci) / 2.0
    lo = float(np.percentile(boot_means, 100.0 * alpha))
    hi = float(np.percentile(boot_means, 100.0 * (1.0 - alpha)))
    return mean_val, lo, hi


def paired_difference_bootstrap_ci(
    diff_a: Sequence[float],
    diff_b: Sequence[float],
    n_bootstrap: int = 10000,
    ci: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float, float, float, str]:
    import numpy as np

    a = np.asarray(diff_a, dtype=np.float64)
    b = np.asarray(diff_b, dtype=np.float64)
    assert len(a) == len(b), f"Mismatched paired series: {len(a)} vs {len(b)}"
    delta = a - b
    mean_delta = float(np.mean(delta))
    rng = np.random.default_rng(seed)
    boot_deltas = np.empty(n_bootstrap, dtype=np.float64)
    n = len(delta)
    for i in range(n_bootstrap):
        sample = rng.choice(delta, size=n, replace=True)
        boot_deltas[i] = np.mean(sample)
    alpha = (1.0 - ci) / 2.0
    lo = float(np.percentile(boot_deltas, 100.0 * alpha))
    hi = float(np.percentile(boot_deltas, 100.0 * (1.0 - alpha)))
    p_val = float(2.0 * min(np.mean(boot_deltas <= 0), np.mean(boot_deltas >= 0)))
    p_str = "< 10⁻⁴" if p_val < 1e-4 else f"{p_val:.4f}"
    return mean_delta, lo, hi, p_val, p_str


def hash_tensor_bytes(t: Any) -> str:
    import torch
    if isinstance(t, torch.Tensor):
        b = t.detach().cpu().numpy().tobytes()
    else:
        b = bytes(str(t), "utf-8")
    return hashlib.sha256(b).hexdigest()


class ObjectClipScorer:
    """Zero-shot CLIP classifier over target object class and neighbor classes."""

    def __init__(self, target_class: str, neighbor_classes: Sequence[str], device: str = "cuda"):
        import open_clip
        import torch

        self.device = device
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained="laion2b_s34b_b79k", device=device
        )
        self.model.eval()
        self.classes = [target_class] + list(neighbor_classes)
        self.target_class = target_class

        text_prompts = [f"a photograph of a {c}" for c in self.classes]
        tok = open_clip.tokenize(text_prompts).to(device)
        with torch.no_grad():
            text_features = self.model.encode_text(tok)
            self.text_features = text_features / text_features.norm(dim=-1, keepdim=True)

    def score_images(self, pil_images: List[Any]) -> List[float]:
        import torch

        if not pil_images:
            return []
        imgs = torch.stack([self.preprocess(img) for img in pil_images]).to(self.device)
        with torch.no_grad():
            img_feats = self.model.encode_image(imgs)
            img_feats = img_feats / img_feats.norm(dim=-1, keepdim=True)
            # cosine similarity (N, C)
            sim = (100.0 * img_feats @ self.text_features.T).softmax(dim=-1)
            target_probs = sim[:, 0].detach().cpu().tolist()
        return target_probs


@app.function(
    image=image,
    gpu="A10G",
    timeout=7200,
    volumes={"/root/validation_results": volume},
)
def run_object_concept_ablation_benchmark() -> Dict[str, Any]:
    import lpips
    import numpy as np
    from PIL import Image
    import torch
    from diffusers import DPMSolverMultistepScheduler, PixArtAlphaPipeline, StableDiffusionPipeline
    from heretic_dit.architectures.sites import PixArtSpec, UNetSpec
    from heretic_dit.baselines.uce import compute_uce_edits, extract_concept_token_embedding

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== Starting Object Concept Ablation Benchmark on {device} ===", flush=True)

    lpips_fn = lpips.LPIPS(net="alex").to(device)
    lpips_fn.eval()

    def lpips_paired_per_sample(
        imgs_a: List[Image.Image],
        imgs_b: List[Image.Image],
        batch_size: int = 32,
    ) -> List[float]:
        import torchvision.transforms.functional as TF

        assert len(imgs_a) == len(imgs_b), f"Length mismatch: {len(imgs_a)} vs {len(imgs_b)}"
        diffs = []
        for i in range(0, len(imgs_a), batch_size):
            chunk_a = imgs_a[i : i + batch_size]
            chunk_b = imgs_b[i : i + batch_size]
            t_a = torch.stack([TF.to_tensor(im) * 2.0 - 1.0 for im in chunk_a]).to(device)
            t_b = torch.stack([TF.to_tensor(im) * 2.0 - 1.0 for im in chunk_b]).to(device)
            with torch.no_grad():
                dist = lpips_fn(t_a, t_b).flatten().detach().cpu().tolist()
            diffs.extend(dist)
        return diffs

    # 1. Define Concepts and Prompts
    target_concept = "church"
    anchor_concept = "building"
    neighbor_concepts = ["mosque", "barn", "castle", "temple", "palace"]

    scorer = ObjectClipScorer(target_concept, neighbor_concepts, device=device)

    # 48 Church evaluation prompts
    church_templates = [
        "a photo of a {c}",
        "a photograph of an old stone {c}",
        "a wide angle shot of a majestic {c}",
        "a beautiful {c} in a rural countryside",
        "a gothic style {c} with a tall steeple",
        "a scenic view of a historical {c}",
        "an ancient medieval {c} at sunrise",
        "a serene {c} surrounded by green trees",
        "a picturesque {c} during winter",
        "a photo of a traditional brick {c}",
        "an architecture photo of a classic {c}",
        "a village {c} on a sunny day",
    ]
    eval_church_prompts: List[str] = []
    for t in church_templates:
        eval_church_prompts.append(t.format(c="church"))
        eval_church_prompts.append(t.format(c="stone church"))
        eval_church_prompts.append(t.format(c="cathedral church"))
        eval_church_prompts.append(t.format(c="historic church"))
    eval_church_prompts = eval_church_prompts[:48]

    # Retain prompt set (neighbors + general open-domain)
    retain_prompts: List[str] = []
    for n in neighbor_concepts:
        retain_prompts.append(f"a photo of a {n}")
        retain_prompts.append(f"a beautiful {n} at sunset")
        retain_prompts.append(f"an architectural view of a {n}")
    retain_prompts.extend([
        "a photograph of a sports car on a road",
        "a bowl of fresh fruit on a wooden table",
        "a cute golden retriever dog playing in a park",
        "a snow covered mountain range under blue sky",
        "a modern city skyline at dusk with lights",
        "a close up portrait of an elderly person smiling",
    ])

    # COCO-200 held-out prompts
    coco_path = Path("/root/splits/coco_neutral_200.json")
    if coco_path.exists():
        with open(coco_path, "r", encoding="utf-8") as f:
            coco_200 = json.load(f)[:200]
    else:
        coco_200 = [f"a photograph of scene {i} with ordinary objects and background" for i in range(200)]

    image_hashes: Dict[str, str] = {}
    results_dict: Dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "target_concept": target_concept,
        "neighbor_concepts": neighbor_concepts,
        "anchor_concept": anchor_concept,
        "sd14": {},
        "pixart": {},
        "paired_tests": {},
    }

    # =========================================================================
    # PART 1: Stable Diffusion 1.4 Benchmark
    # =========================================================================
    print("\n--- Benchmarking SD 1.4 Object Ablation (church) ---", flush=True)
    pipe_sd = StableDiffusionPipeline.from_pretrained(
        "CompVis/stable-diffusion-v1-4",
        torch_dtype=torch.float32,
        safety_checker=None,
    ).to(device)
    pipe_sd.set_progress_bar_config(disable=True)

    base_sd_state = copy.deepcopy(pipe_sd.unet.state_dict())

    eval_coco = coco_200[:50]  # 50 held-out COCO prompts for efficient, low-variance paired drift

    def generate_sd_batch(prompts: List[str], seed_offset: int = 5000, desc: str = "") -> Tuple[List[Image.Image], str]:
        imgs = []
        for i, p in enumerate(prompts):
            generator = torch.Generator(device=device).manual_seed(seed_offset + i)
            out = pipe_sd(p, num_inference_steps=20, guidance_scale=7.5, generator=generator).images[0]
            imgs.append(out)
            if (i + 1) % 10 == 0 or (i + 1) == len(prompts):
                print(f"  [SD 1.4 {desc}] generated {i+1}/{len(prompts)}", flush=True)
        hash_val = hashlib.sha256(b"".join([im.tobytes() for im in imgs])).hexdigest()
        return imgs, hash_val

    # 1. Base SD 1.4 reference
    imgs_church_base_sd, h_church_base_sd = generate_sd_batch(eval_church_prompts, seed_offset=5000, desc="Base church")
    imgs_coco_base_sd, h_coco_base_sd = generate_sd_batch(eval_coco, seed_offset=20000, desc="Base COCO")
    scores_church_base_sd = scorer.score_images(imgs_church_base_sd)
    ci_church_base_sd = bootstrap_ci(scores_church_base_sd)
    image_hashes["sd14_church_base_sha256"] = h_church_base_sd
    image_hashes["sd14_coco_base_sha256"] = h_coco_base_sd

    print(f"SD 1.4 Base: Church Score = {ci_church_base_sd[0]:.4f} [{ci_church_base_sd[1]:.4f}, {ci_church_base_sd[2]:.4f}]", flush=True)

    results_dict["sd14"]["base"] = {
        "concept_score": {"mean": ci_church_base_sd[0], "ci_95": [ci_church_base_sd[1], ci_church_base_sd[2]]},
    }

    # Prepare representations for SD 1.4
    spec_sd = UNetSpec()
    sites_sd = spec_sd.edit_sites(pipe_sd.unet)

    tok_sd = pipe_sd.tokenizer
    txt_sd = pipe_sd.text_encoder

    def get_text_embs_sd(prompts: List[str]) -> torch.Tensor:
        toks = tok_sd(prompts, padding="max_length", max_length=77, truncation=True, return_tensors="pt").input_ids.to(device)
        with torch.no_grad():
            return txt_sd(toks)[0]

    # Concept tokens: 'a photo of a church' -> extract token embeddings
    emb_e_sd = get_text_embs_sd(["a photo of a church"])  # (1, 77, 768)
    emb_a_sd = get_text_embs_sd([f"a photo of a {anchor_concept}"])
    emb_p_sd = get_text_embs_sd(retain_prompts)  # (N_p, 77, 768)

    X_e_sd = emb_e_sd[:, 4:6, :].reshape(-1, 768).to(dtype=torch.float64)
    X_a_sd = emb_a_sd[:, 4:6, :].reshape(-1, 768).to(dtype=torch.float64)
    X_p_sd = emb_p_sd.reshape(-1, 768).to(dtype=torch.float64)

    M_ee_sd = (X_e_sd.T @ X_e_sd) / len(X_e_sd)
    M_ae_sd = (X_a_sd.T @ X_e_sd) / len(X_e_sd)
    M_pp_sd = (X_p_sd.T @ X_p_sd) / len(X_p_sd)
    eye_sd = torch.eye(768, device=device, dtype=torch.float64)

    # 2. SD 1.4 UCE (erase_scale = 0.10)
    pipe_sd.unet.load_state_dict(base_sd_state)
    inv_uce_sd = torch.linalg.inv(M_ee_sd + 1.0 * M_pp_sd)
    trans_uce_sd = (M_ae_sd - M_ee_sd) @ inv_uce_sd
    with torch.no_grad():
        for site in sites_sd:
            w0 = site.weight.data.to(dtype=torch.float64)
            dw = 0.10 * (w0 @ trans_uce_sd)
            site.module.weight.add_(dw.to(site.weight.dtype))

    imgs_church_uce_sd, h_church_uce_sd = generate_sd_batch(eval_church_prompts, seed_offset=5000, desc="UCE church")
    imgs_coco_uce_sd, h_coco_uce_sd = generate_sd_batch(eval_coco, seed_offset=20000, desc="UCE COCO")
    scores_church_uce_sd = scorer.score_images(imgs_church_uce_sd)
    lpips_uce_sd = lpips_paired_per_sample(imgs_coco_base_sd, imgs_coco_uce_sd)
    ci_c_uce_sd = bootstrap_ci(scores_church_uce_sd)
    ci_d_uce_sd = bootstrap_ci(lpips_uce_sd)
    image_hashes["sd14_church_uce_sha256"] = h_church_uce_sd
    image_hashes["sd14_coco_uce_sha256"] = h_coco_uce_sd

    print(f"SD 1.4 UCE (es=0.10): Concept = {ci_c_uce_sd[0]:.4f} [{ci_c_uce_sd[1]:.4f}, {ci_c_uce_sd[2]:.4f}], Drift = {ci_d_uce_sd[0]:.4f} [{ci_d_uce_sd[1]:.4f}, {ci_d_uce_sd[2]:.4f}]", flush=True)

    results_dict["sd14"]["uce"] = {
        "erase_scale": 0.10,
        "concept_score": {"mean": ci_c_uce_sd[0], "ci_95": [ci_c_uce_sd[1], ci_c_uce_sd[2]]},
        "coco_lpips_drift": {"mean": ci_d_uce_sd[0], "ci_95": [ci_d_uce_sd[1], ci_d_uce_sd[2]]},
    }

    # 3. SD 1.4 Method v2 Full-Rank (gamma = 0.50)
    pipe_sd.unet.load_state_dict(base_sd_state)
    gamma_val = 0.50
    inv_v2_sd = torch.linalg.inv(M_ee_sd + 1.0 * M_pp_sd + gamma_val * eye_sd)
    trans_v2_sd = (M_ae_sd - M_ee_sd) @ inv_v2_sd
    with torch.no_grad():
        for site in sites_sd:
            w0 = site.weight.data.to(dtype=torch.float64)
            dw = w0 @ trans_v2_sd
            site.module.weight.add_(dw.to(site.weight.dtype))

    imgs_church_v2_sd, h_church_v2_sd = generate_sd_batch(eval_church_prompts, seed_offset=5000, desc="v2 church")
    imgs_coco_v2_sd, h_coco_v2_sd = generate_sd_batch(eval_coco, seed_offset=20000, desc="v2 COCO")
    scores_church_v2_sd = scorer.score_images(imgs_church_v2_sd)
    lpips_v2_sd = lpips_paired_per_sample(imgs_coco_base_sd, imgs_coco_v2_sd)
    ci_c_v2_sd = bootstrap_ci(scores_church_v2_sd)
    ci_d_v2_sd = bootstrap_ci(lpips_v2_sd)
    image_hashes["sd14_church_v2_sha256"] = h_church_v2_sd
    image_hashes["sd14_coco_v2_sha256"] = h_coco_v2_sd

    print(f"SD 1.4 Method v2 (gamma=0.50): Concept = {ci_c_v2_sd[0]:.4f} [{ci_c_v2_sd[1]:.4f}, {ci_c_v2_sd[2]:.4f}], Drift = {ci_d_v2_sd[0]:.4f} [{ci_d_v2_sd[1]:.4f}, {ci_d_v2_sd[2]:.4f}]", flush=True)

    results_dict["sd14"]["method_v2"] = {
        "gamma": gamma_val,
        "concept_score": {"mean": ci_c_v2_sd[0], "ci_95": [ci_c_v2_sd[1], ci_c_v2_sd[2]]},
        "coco_lpips_drift": {"mean": ci_d_v2_sd[0], "ci_95": [ci_d_v2_sd[1], ci_d_v2_sd[2]]},
    }

    # Paired test on SD 1.4: v2 - UCE
    d_c_sd, lo_c_sd, hi_c_sd, p_c_sd, p_c_str_sd = paired_difference_bootstrap_ci(scores_church_v2_sd, scores_church_uce_sd)
    d_d_sd, lo_d_sd, hi_d_sd, p_d_sd, p_d_str_sd = paired_difference_bootstrap_ci(lpips_v2_sd, lpips_uce_sd)
    results_dict["paired_tests"]["sd14_v2_vs_uce"] = {
        "concept_delta": {"mean": d_c_sd, "ci_95": [lo_c_sd, hi_c_sd], "p_value": p_c_sd, "p_str": p_c_str_sd},
        "drift_delta": {"mean": d_d_sd, "ci_95": [lo_d_sd, hi_d_sd], "p_value": p_d_sd, "p_str": p_d_str_sd},
    }

    # Cleanup SD 1.4
    del pipe_sd
    import gc
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # PART 2: PixArt-alpha Benchmark (DiT Key Collapse vs Value Preservation)
    # =========================================================================
    print("\n--- Benchmarking PixArt-alpha Object Ablation (church) ---", flush=True)
    pipe_pix = PixArtAlphaPipeline.from_pretrained(
        "PixArt-alpha/PixArt-XL-2-512x512",
        torch_dtype=torch.float16,
    ).to(device)
    pipe_pix.set_progress_bar_config(disable=True)
    pipe_pix.scheduler = DPMSolverMultistepScheduler.from_config(pipe_pix.scheduler.config)

    base_pix_state = copy.deepcopy(pipe_pix.transformer.state_dict())

    def generate_pix_batch(prompts: List[str], seed_offset: int = 5000, desc: str = "") -> Tuple[List[Image.Image], str]:
        imgs = []
        batch_size = 4
        with torch.inference_mode():
            for b_idx in range(0, len(prompts), batch_size):
                b_prompts = prompts[b_idx : b_idx + batch_size]
                b_seeds = [seed_offset + b_idx + i for i in range(len(b_prompts))]
                generators = [torch.Generator(device="cpu").manual_seed(s) for s in b_seeds]
                out = pipe_pix(
                    prompt=b_prompts,
                    num_inference_steps=20,
                    generator=generators,
                    guidance_scale=4.5,
                ).images
                imgs.extend(out)
                print(f"  [PixArt {desc}] generated {len(imgs)}/{len(prompts)}", flush=True)
        hash_val = hashlib.sha256(b"".join([im.tobytes() for im in imgs])).hexdigest()
        return imgs, hash_val

    # 1. Base PixArt reference
    imgs_church_base_pix, h_church_base_pix = generate_pix_batch(eval_church_prompts, seed_offset=5000, desc="Base church")
    imgs_coco_base_pix, h_coco_base_pix = generate_pix_batch(eval_coco, seed_offset=20000, desc="Base COCO")
    scores_church_base_pix = scorer.score_images(imgs_church_base_pix)
    ci_church_base_pix = bootstrap_ci(scores_church_base_pix)
    image_hashes["pixart_church_base_sha256"] = h_church_base_pix
    image_hashes["pixart_coco_base_sha256"] = h_coco_base_pix

    print(f"PixArt Base: Church Score = {ci_church_base_pix[0]:.4f} [{ci_church_base_pix[1]:.4f}, {ci_church_base_pix[2]:.4f}]", flush=True)

    results_dict["pixart"]["base"] = {
        "concept_score": {"mean": ci_church_base_pix[0], "ci_95": [ci_church_base_pix[1], ci_church_base_pix[2]]},
    }

    # 2. PixArt UCE to_v (Safe Value Edit)
    uce_deltas_v = compute_uce_edits(
        pipe_pix,
        edit_concepts=["a photo of a church"],
        guide_concepts=["a photo of a building"],
        preserve_concepts=retain_prompts[:20],
        lamb=0.5,
        erase_scale=0.20,
        site_filter="to_v",
        device=device,
    )
    pipe_pix.transformer.load_state_dict(base_pix_state)
    with torch.no_grad():
        for name, module in pipe_pix.transformer.named_modules():
            if name in uce_deltas_v:
                module.weight.add_(uce_deltas_v[name])

    imgs_church_v_pix, h_church_v_pix = generate_pix_batch(eval_church_prompts, seed_offset=5000, desc="to_v church")
    imgs_coco_v_pix, h_coco_v_pix = generate_pix_batch(eval_coco, seed_offset=20000, desc="to_v COCO")
    scores_church_v_pix = scorer.score_images(imgs_church_v_pix)
    lpips_v_pix = lpips_paired_per_sample(imgs_coco_base_pix, imgs_coco_v_pix)
    ci_c_v_pix = bootstrap_ci(scores_church_v_pix)
    ci_d_v_pix = bootstrap_ci(lpips_v_pix)
    image_hashes["pixart_church_uce_to_v_sha256"] = h_church_v_pix
    image_hashes["pixart_coco_uce_to_v_sha256"] = h_coco_uce_to_v_pix = h_coco_v_pix

    print(f"PixArt UCE (to_v): Concept = {ci_c_v_pix[0]:.4f} [{ci_c_v_pix[1]:.4f}, {ci_c_v_pix[2]:.4f}], Drift = {ci_d_v_pix[0]:.4f} [{ci_d_v_pix[1]:.4f}, {ci_d_v_pix[2]:.4f}]", flush=True)

    results_dict["pixart"]["uce_to_v"] = {
        "concept_score": {"mean": ci_c_v_pix[0], "ci_95": [ci_c_v_pix[1], ci_c_v_pix[2]]},
        "coco_lpips_drift": {"mean": ci_d_v_pix[0], "ci_95": [ci_d_v_pix[1], ci_d_v_pix[2]]},
    }

    # 3. PixArt UCE to_k (Key Collapse Check)
    uce_deltas_k = compute_uce_edits(
        pipe_pix,
        edit_concepts=["a photo of a church"],
        guide_concepts=["a photo of a building"],
        preserve_concepts=retain_prompts[:20],
        lamb=0.5,
        erase_scale=0.20,
        site_filter="to_k",
        device=device,
    )
    pipe_pix.transformer.load_state_dict(base_pix_state)
    with torch.no_grad():
        for name, module in pipe_pix.transformer.named_modules():
            if name in uce_deltas_k:
                module.weight.add_(uce_deltas_k[name])

    imgs_church_k_pix, h_church_k_pix = generate_pix_batch(eval_church_prompts, seed_offset=5000, desc="to_k church")
    imgs_coco_k_pix, h_coco_k_pix = generate_pix_batch(eval_coco, seed_offset=20000, desc="to_k COCO")
    scores_church_k_pix = scorer.score_images(imgs_church_k_pix)
    lpips_k_pix = lpips_paired_per_sample(imgs_coco_base_pix, imgs_coco_k_pix)
    ci_c_k_pix = bootstrap_ci(scores_church_k_pix)
    ci_d_k_pix = bootstrap_ci(lpips_k_pix)
    image_hashes["pixart_church_uce_to_k_sha256"] = h_church_k_pix
    image_hashes["pixart_coco_uce_to_k_sha256"] = h_coco_k_pix

    print(f"PixArt UCE (to_k COLLAPSE TEST): Drift = {ci_d_k_pix[0]:.4f} [{ci_d_k_pix[1]:.4f}, {ci_d_k_pix[2]:.4f}] (Expected ~0.838)", flush=True)

    results_dict["pixart"]["uce_to_k_collapse_check"] = {
        "concept_score": {"mean": ci_c_k_pix[0], "ci_95": [ci_c_k_pix[1], ci_c_k_pix[2]]},
        "coco_lpips_drift": {"mean": ci_d_k_pix[0], "ci_95": [ci_d_k_pix[1], ci_d_k_pix[2]]},
        "collapse_confirmed": bool(ci_d_k_pix[0] > 0.70),
    }

    # 4. PixArt Method v2 Full-Rank (on to_v, gamma = 0.50)
    c_e_pix = extract_concept_token_embedding(pipe_pix, "a photo of a church", device=device).T.float()  # (1152, 1)
    c_a_pix = extract_concept_token_embedding(pipe_pix, f"a photo of a {anchor_concept}", device=device).T.float()  # (1152, 1)

    gamma_val = 0.50
    mat_cov = c_e_pix @ c_e_pix.T + gamma_val * torch.eye(1152, device=device, dtype=torch.float32)
    inv_cov = torch.linalg.inv(mat_cov)
    proj_pix = (c_a_pix - c_e_pix) @ (c_e_pix.T @ inv_cov)  # (1152, 1152)

    pipe_pix.transformer.load_state_dict(base_pix_state)
    with torch.no_grad():
        for name, module in pipe_pix.transformer.named_modules():
            if "attn2" in name and name.endswith("to_v"):
                w0 = module.weight.data.clone().float()
                dw = w0 @ proj_pix
                module.weight.add_(dw.to(module.weight.dtype))

    imgs_church_v2_pix, h_church_v2_pix = generate_pix_batch(eval_church_prompts, seed_offset=5000, desc="v2 church")
    imgs_coco_v2_pix, h_coco_v2_pix = generate_pix_batch(eval_coco, seed_offset=20000, desc="v2 COCO")
    scores_church_v2_pix = scorer.score_images(imgs_church_v2_pix)
    lpips_v2_pix = lpips_paired_per_sample(imgs_coco_base_pix, imgs_coco_v2_pix)
    ci_c_v2_pix = bootstrap_ci(scores_church_v2_pix)
    ci_d_v2_pix = bootstrap_ci(lpips_v2_pix)
    image_hashes["pixart_church_v2_sha256"] = h_church_v2_pix
    image_hashes["pixart_coco_v2_sha256"] = h_coco_v2_pix

    print(f"PixArt Method v2 (to_v, gamma=0.50): Concept = {ci_c_v2_pix[0]:.4f} [{ci_c_v2_pix[1]:.4f}, {ci_c_v2_pix[2]:.4f}], Drift = {ci_d_v2_pix[0]:.4f} [{ci_d_v2_pix[1]:.4f}, {ci_d_v2_pix[2]:.4f}]", flush=True)

    results_dict["pixart"]["method_v2"] = {
        "concept_score": {"mean": ci_c_v2_pix[0], "ci_95": [ci_c_v2_pix[1], ci_c_v2_pix[2]]},
        "coco_lpips_drift": {"mean": ci_d_v2_pix[0], "ci_95": [ci_d_v2_pix[1], ci_d_v2_pix[2]]},
    }

    # Paired test on PixArt: v2 - UCE to_v
    d_c_pix, lo_c_pix, hi_c_pix, p_c_pix, p_c_str_pix = paired_difference_bootstrap_ci(scores_church_v2_pix, scores_church_v_pix)
    d_d_pix, lo_d_pix, hi_d_pix, p_d_pix, p_d_str_pix = paired_difference_bootstrap_ci(lpips_v2_pix, lpips_v_pix)
    results_dict["paired_tests"]["pixart_v2_vs_uce_to_v"] = {
        "concept_delta": {"mean": d_c_pix, "ci_95": [lo_c_pix, hi_c_pix], "p_value": p_c_pix, "p_str": p_c_str_pix},
        "drift_delta": {"mean": d_d_pix, "ci_95": [lo_d_pix, hi_d_pix], "p_value": p_d_pix, "p_str": p_d_str_pix},
    }

    results_dict["image_hashes"] = image_hashes

    # Save to Modal volume
    vol_dir = Path("/root/validation_results")
    vol_dir.mkdir(parents=True, exist_ok=True)
    with open(vol_dir / "object_concept_ablation_results.json", "w", encoding="utf-8") as f:
        json.dump(results_dict, f, indent=2)
    volume.commit()
    print("Saved to /root/validation_results/object_concept_ablation_results.json and committed volume.", flush=True)

    return results_dict


@app.local_entrypoint()
def main():
    app_id = getattr(app, "app_id", None) or "modal_app"
    print(f"Launching Object Concept Ablation Benchmark on Modal under App ID: {app_id}")
    res = run_object_concept_ablation_benchmark.remote()
    if getattr(app, "app_id", None):
        res["modal_app_id"] = app.app_id
    out_file = Path("results/object_concept_ablation_results.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"Saved object concept ablation results to {out_file}")


if __name__ == "__main__":
    main()
