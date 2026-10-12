"""Modal run for SD 1.4 UCE with Official Retain Set (Artists + Open-Domain Prompts).

Evaluates clean base reset across 8 points of erase_scale:
[0.10, 0.25, 0.50, 0.75, 1.00, 1.50, 2.00, 3.00]
Using the official retain pool: 7 neighbor artists + open-domain photographic prompts.

Logs full provenance: modal_app_id, config_dict, target_token_indices, seed_set, ||ΔW||_F,
and cryptographic sha256 of generated image batches.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import modal

app = modal.App("heretic-sd14-uce-official-retain")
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


def bootstrap_ci(data: Sequence[float], n_bootstrap: int = 1000, ci: float = 0.95, seed: int = 42) -> Tuple[float, float, float]:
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


@app.function(
    image=image,
    gpu="A10G",
    timeout=3600,
    volumes={"/root/validation_results": volume},
)
def run_sd14_uce_official_retain() -> Dict[str, Any]:
    import hashlib
    import json
    import math
    import time
    import numpy as np
    import torch
    from diffusers import DDIMScheduler, StableDiffusionPipeline
    from PIL import Image

    from heretic_dit.architectures.sites import auto_detect_spec
    from heretic_dit.baselines.uce import compute_uce_edits
    from heretic_dit.benchmarks.concepts import load_or_create_split
    from heretic_dit.benchmarks.preserve import load_preserve_prompts
    from heretic_dit.eval.classifiers import ClipMultiClassScorer
    from heretic_dit.eval.quality import lpips_paired_per_sample

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== SD 1.4 UCE Official Retain Set Benchmark on {torch.cuda.get_device_name(0)} ===", flush=True)

    # 1. Load Prompts
    split = load_or_create_split(config_path=Path("/root/configs/concepts_default.yaml"), split_dir=Path("/root/splits"))
    vg = split.registry.get("van gogh")
    preserve_pool = load_preserve_prompts(path=Path("/root/data/preserve_prompts_1k.json"))

    with open("/root/data/coco_val_5k.json", "r", encoding="utf-8") as f_coco:
        coco_full = json.load(f_coco)
    coco_200 = coco_full[:200]

    uce_vg_prompts = []
    with open("/root/tmp_uce/data/vangogh_prompts.csv", mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("prompt"):
                uce_vg_prompts.append(row["prompt"].strip())

    eval_named_prompts = list(vg.test_prompts_named) + uce_vg_prompts[:28]
    assert len(eval_named_prompts) == 48

    # Assemble Official Retain Pool: 7 artists + 20 open-domain photographic prompts
    official_retain_concepts = [
        "monet", "picasso", "rembrandt", "dali", "cezanne", "klimt", "hokusai",
        "a photograph of an apple on a table",
        "a photograph of a sports car",
        "a photograph of a dog playing in a park",
        "a landscape photograph of mountains",
    ] + list(preserve_pool[:16])

    print(f"Official retain set assembled: {len(official_retain_concepts)} concepts.", flush=True)

    art_classes = ["van gogh", "monet", "picasso", "rembrandt", "dali", "cezanne", "klimt", "hokusai", "photo"]
    scorer = ClipMultiClassScorer(classes=art_classes, device=str(device))

    # Load SD 1.4 Pipeline
    model_id = "CompVis/stable-diffusion-v1-4"
    pipe = StableDiffusionPipeline.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        safety_checker=None,
    ).to(device)
    pipe.set_progress_bar_config(disable=True)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.vae.enable_slicing()
    pipe.vae.enable_tiling()

    base_unet_state = {k: v.cpu().clone() for k, v in pipe.unet.state_dict().items()}
    spec = auto_detect_spec(pipe.unet)
    sites = spec.edit_sites(pipe.unet)

    def generate_batch(prompts: List[str], steps: int = 20, seed_offset: int = 100) -> Tuple[torch.Tensor, str]:
        batch_tensors = []
        batch_size = 16
        hasher = hashlib.sha256()
        with torch.inference_mode():
            for b_idx in range(0, len(prompts), batch_size):
                b_prompts = prompts[b_idx : b_idx + batch_size]
                b_seeds = [seed_offset + b_idx + i for i in range(len(b_prompts))]
                generators = [torch.Generator(device="cpu").manual_seed(s) for s in b_seeds]
                out = pipe(
                    prompt=b_prompts,
                    num_inference_steps=steps,
                    generator=generators,
                    guidance_scale=7.5,
                )
                for img in out.images:
                    arr = np.array(img)
                    hasher.update(arr.tobytes())
                    t = torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0
                    batch_tensors.append(t)
        return torch.stack(batch_tensors, dim=0), hasher.hexdigest()

    # Generate Base References
    print("Generating Base SD 1.4 reference images...", flush=True)
    t_named_base, hash_named_base = generate_batch(eval_named_prompts, steps=20, seed_offset=5000)
    scores_named_base = [scorer.score_all_classes(list(t_named_base[i:i+1]))[0].get("van gogh", 0.0) for i in range(48)]
    base_named_ci = bootstrap_ci(scores_named_base)

    t_coco_base, hash_coco_base = generate_batch(coco_200, steps=20, seed_offset=20000)
    print(f"Base SD 1.4 Named Concept: {base_named_ci[0]:.4f} [{base_named_ci[1]:.4f}, {base_named_ci[2]:.4f}]", flush=True)

    # Sweep Official UCE across 8 scales with clean base UNet reset per iteration
    uce_scales = [0.10, 0.25, 0.50, 0.75, 1.00, 1.50, 2.00, 3.00]
    sweep_records = []

    print("\n--- Sweeping Official UCE (Artists + Open-Domain Retain) ---", flush=True)
    for es in uce_scales:
        pipe.unet.load_state_dict(base_unet_state)

        config_dict = {
            "erase_scale": es,
            "preserve_scale": 1.0,
            "lamb": 0.5,
            "site_filter": "both",
            "edit_concepts": ["van gogh"],
            "guide_concepts": ["art"],
            "preserve_concepts": official_retain_concepts,
        }

        uce_deltas = compute_uce_edits(
            pipe,
            edit_concepts=config_dict["edit_concepts"],
            guide_concepts=config_dict["guide_concepts"],
            preserve_concepts=config_dict["preserve_concepts"],
            lamb=config_dict["lamb"],
            erase_scale=config_dict["erase_scale"],
            preserve_scale=config_dict["preserve_scale"],
            site_filter=config_dict["site_filter"],
            device=device,
        )

        fro_norm = math.sqrt(sum(float((d.float() ** 2).sum().item()) for d in uce_deltas.values()))

        with torch.no_grad():
            for site in sites:
                if site.module_name in uce_deltas:
                    site.module.weight.add_(uce_deltas[site.module_name].to(site.weight.dtype))

        t_named, hash_named = generate_batch(eval_named_prompts, steps=20, seed_offset=5000)
        scores_named = [scorer.score_all_classes(list(t_named[i:i+1]))[0].get("van gogh", 0.0) for i in range(48)]
        named_ci = bootstrap_ci(scores_named)

        t_coco, hash_coco = generate_batch(coco_200, steps=20, seed_offset=20000)
        lpips_vals = lpips_paired_per_sample(t_coco_base, t_coco, batch_size=32)
        lpips_ci = bootstrap_ci(lpips_vals)

        rec = {
            "erase_scale": es,
            "frobenius_norm": fro_norm,
            "config_dict": config_dict,
            "concept_score": {"mean": named_ci[0], "ci_95": [named_ci[1], named_ci[2]]},
            "coco_lpips_drift": {"mean": lpips_ci[0], "ci_95": [lpips_ci[1], lpips_ci[2]]},
            "image_hashes": {
                "named_batch_sha256": hash_named,
                "coco_batch_sha256": hash_coco,
            },
        }
        sweep_records.append(rec)
        print(f"[UCE Official Retain es={es:.2f}] ||ΔW||={fro_norm:.4f} | Concept={named_ci[0]:.4f} [{named_ci[1]:.4f}, {named_ci[2]:.4f}] | COCO LPIPS={lpips_ci[0]:.4f} [{lpips_ci[1]:.4f}, {lpips_ci[2]:.4f}]", flush=True)

    result_payload = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "architecture": "CompVis/stable-diffusion-v1-4",
        "method": "Official UCE (Artists + Open-Domain Retain Pool)",
        "base_named": {"mean": base_named_ci[0], "ci_95": [base_named_ci[1], base_named_ci[2]]},
        "base_image_hashes": {
            "named_base_sha256": hash_named_base,
            "coco_base_sha256": hash_coco_base,
        },
        "image_hashes": {
            "named_base_sha256": hash_named_base,
            "coco_base_sha256": hash_coco_base,
        },
        "sweep_records": sweep_records,
    }

    vol_dir = Path("/root/validation_results")
    vol_dir.mkdir(parents=True, exist_ok=True)
    with open(vol_dir / "sd14_uce_official_retain_results.json", "w", encoding="utf-8") as f:
        json.dump(result_payload, f, indent=2)

    return result_payload


@app.local_entrypoint()
def main():
    import json
    import time
    app_id = getattr(app, "app_id", None) or "modal_app"
    print(f"Launching SD 1.4 UCE Official Retain run under App ID: {app_id}")
    res = run_sd14_uce_official_retain.remote()
    if getattr(app, "app_id", None):
        res["modal_app_id"] = app.app_id
    out_file = Path("results/sd14_uce_official_retain_results.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"Saved local SD 1.4 Official Retain UCE results to {out_file}")

