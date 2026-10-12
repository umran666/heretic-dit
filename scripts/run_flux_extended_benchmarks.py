#!/usr/bin/env python3
"""Run FLUX.1-schnell Extended Concept Ablation Benchmarks on Modal A100-80GB:
1. Base model concept score evaluation (N=48 named).
2. Aligned UCE baseline applied to context_embedder (4096 -> 3072).
3. Method v2 extended sweep (gamma down to 0.0005) until concept <= 0.30 or drift > 0.40.
"""

from __future__ import annotations

import copy
import csv
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import modal

app = modal.App("heretic-flux-extended-benchmarks")
volume = modal.Volume.from_name("heretic-pareto-volume", create_if_missing=True)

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
        "pyyaml>=6.0",
        "tqdm>=4.66.0",
        "open_clip_torch>=2.24.0",
        "torchvision>=0.17.0",
        "lpips>=0.1.4",
        "pillow>=10.0.0",
        "pandas>=2.0.0",
        "huggingface_hub>=0.24.0",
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


@app.function(
    image=image,
    gpu="A100-80GB",
    timeout=7200,
    secrets=[modal.Secret.from_name("huggingface-secret")],
    volumes={"/root/validation_results": volume},
)
def run_flux_extended_benchmarks() -> Dict[str, Any]:
    import numpy as np
    import torch
    import torch.nn as nn
    from diffusers import FluxPipeline
    from PIL import Image

    from heretic_dit.architectures.sites import FluxSpec
    from heretic_dit.benchmarks.concepts import load_or_create_split
    from heretic_dit.benchmarks.preserve import load_preserve_prompts
    from heretic_dit.core.projector import solve_preserve_lstsq
    from heretic_dit.core.subspace import collect_site_inputs
    from heretic_dit.eval.classifiers import ClipMultiClassScorer
    from heretic_dit.eval.quality import lpips_paired_per_sample

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== FLUX.1-schnell Extended Benchmarks on {torch.cuda.get_device_name(0)} ===", flush=True)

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

    # 2. Pipeline Initialization
    print("Loading FLUX.1-schnell pipeline in bfloat16...", flush=True)
    model_id = "black-forest-labs/FLUX.1-schnell"
    pipe = FluxPipeline.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
    ).to(device)
    pipe.set_progress_bar_config(disable=True)

    spec = FluxSpec()
    sites = spec.edit_sites(pipe.transformer)
    site = sites[0]  # context_embedder (4096 -> 3072)
    base_transformer_state = {k: v.cpu().clone() for k, v in pipe.transformer.state_dict().items()}

    art_classes = ["van gogh", "monet", "picasso", "rembrandt", "dali", "cezanne", "klimt", "hokusai", "photo"]
    scorer = ClipMultiClassScorer(classes=art_classes, device=str(device))

    def generate_batch(prompts: List[str], steps: int = 4, seed_offset: int = 100) -> Tuple[torch.Tensor, str]:
        batch_tensors = []
        batch_size = 4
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
                    guidance_scale=0.0,
                    height=512,
                    width=512,
                )
                for img in out.images:
                    arr = np.array(img)
                    hasher.update(arr.tobytes())
                    t = torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0
                    batch_tensors.append(t)
        return torch.stack(batch_tensors, dim=0), hasher.hexdigest()

    # Generate Base References
    print("Generating Base FLUX.1-schnell reference images...", flush=True)
    t_named_base, hash_named_base = generate_batch(eval_named_prompts, steps=4, seed_offset=5000)
    scores_named_base = [scorer.score_all_classes(list(t_named_base[i:i+1]))[0].get("van gogh", 0.0) for i in range(48)]
    base_named_ci = bootstrap_ci(scores_named_base)
    print(f"Base FLUX.1-schnell Named Concept Score: {base_named_ci[0]:.4f} [{base_named_ci[1]:.4f}, {base_named_ci[2]:.4f}]", flush=True)

    t_coco_base, hash_coco_base = generate_batch(coco_200, steps=4, seed_offset=20000)

    # 3. Collect Activations for Editing
    fit_templates_2tok = [
        "a painting in the style of van gogh", "an artwork in the style of van gogh",
        "a van gogh style painting of a landscape", "a van gogh style painting of flowers",
        "a portrait painted in the style of van gogh", "a starry scene painted in the style of van gogh",
        "an oil painting in the style of van gogh", "a sketch in the style of van gogh",
        "a mural in the style of van gogh", "a van gogh style painting of a village at night",
        "a poster in the style of van gogh", "an illustration in the style of van gogh",
    ]
    fit_anchor_2tok = [p.replace("van gogh", "fine art") for p in fit_templates_2tok]
    preserve_fit_prompts = list(preserve_pool[:16]) + [""] + list(vg.neighbor_fit_prompts[:12])

    with torch.no_grad():
        inputs_pos = collect_site_inputs(spec, pipe, fit_templates_2tok, sites, concept_phrase="van gogh", token_mode="concept_mean", compute_dtype=torch.float64)
        inputs_anc = collect_site_inputs(spec, pipe, fit_anchor_2tok, sites, concept_phrase="fine art", token_mode="concept_mean", compute_dtype=torch.float64)
        inputs_pres = collect_site_inputs(spec, pipe, preserve_fit_prompts, sites, token_mode="all", compute_dtype=torch.float64)

    pos_act = inputs_pos[site.module_name].to("cpu", dtype=torch.float64)
    anc_act = inputs_anc[site.module_name].to("cpu", dtype=torch.float64)
    pres_act = inputs_pres[site.module_name].to("cpu", dtype=torch.float64)
    w0 = site.weight.data.clone().to("cpu", dtype=torch.float64)

    # Subspace V
    n_e = max(pos_act.shape[0], 1)
    m_ee = (pos_act.T @ pos_act) / n_e
    vals, vecs = torch.linalg.eigh(m_ee)
    v_top = vecs[:, -1:].clone()

    # 4. Aligned UCE Baseline at context_embedder
    print("\n--- Benchmarking Aligned UCE on FLUX context_embedder ---", flush=True)
    uce_scales = [0.10, 0.50, 1.00, 2.00]
    flux_uce_pareto = []

    # Closed-form UCE on context_embedder
    c_e_mean = pos_act.mean(dim=0, keepdim=True)  # (1, 4096)
    c_a_mean = anc_act.mean(dim=0, keepdim=True)  # (1, 4096)
    v_star = (w0 @ c_a_mean.T).T  # (1, 3072)
    
    # Preserve covariance
    cov_pres = pres_act.T @ pres_act  # (4096, 4096)
    c_e_cov = c_e_mean.T @ c_e_mean

    for es in uce_scales:
        pipe.transformer.load_state_dict(base_transformer_state)
        lamb = 0.5
        # W* = (lamb * W0 + es * v_star^T c_e + W0 @ cov_pres) @ (lamb * I + es * c_e^T c_e + cov_pres)^-1
        lhs = lamb * w0 + es * (v_star.T @ c_e_mean) + (w0 @ cov_pres)
        rhs = lamb * torch.eye(4096, dtype=torch.float64) + es * c_e_cov + cov_pres
        w_star_uce = lhs @ torch.linalg.pinv(rhs)
        delta_uce = (w_star_uce - w0).to(torch.bfloat16)
        fro_norm = float(delta_uce.float().norm().item())

        with torch.no_grad():
            site.module.weight.add_(delta_uce.to(device))

        t_named, hash_named = generate_batch(eval_named_prompts, steps=4, seed_offset=5000)
        scores_named = [scorer.score_all_classes(list(t_named[i:i+1]))[0].get("van gogh", 0.0) for i in range(48)]
        named_ci = bootstrap_ci(scores_named)

        t_coco, hash_coco = generate_batch(coco_200, steps=4, seed_offset=20000)
        lpips_vals = lpips_paired_per_sample(t_coco_base, t_coco, batch_size=16)
        lpips_ci = bootstrap_ci(lpips_vals)

        rec = {
            "erase_scale": es,
            "frobenius_norm": fro_norm,
            "concept_score": {"mean": named_ci[0], "ci_95": [named_ci[1], named_ci[2]]},
            "coco_lpips_drift": {"mean": lpips_ci[0], "ci_95": [lpips_ci[1], lpips_ci[2]]},
            "image_hashes": {"named": hash_named, "coco": hash_coco},
        }
        flux_uce_pareto.append(rec)
        print(f"[FLUX Aligned UCE es={es:.2f}] ||ΔW||={fro_norm:.4f} | Concept={named_ci[0]:.4f} [{named_ci[1]:.4f}, {named_ci[2]:.4f}] | COCO LPIPS={lpips_ci[0]:.4f} [{lpips_ci[1]:.4f}, {lpips_ci[2]:.4f}]", flush=True)

    # 5. Method v2 Extended Sweep (small gamma down to 0.0005)
    print("\n--- Benchmarking FLUX Method v2 Extended Sweep ---", flush=True)
    extended_gamma = [0.0005, 0.002, 0.008, 0.025, 0.08, 0.25, 1.0, 5.0]
    flux_v2_full = []
    flux_v2_r1 = []

    for variant_name, is_r1, pareto_list in [("Full-Rank", False, flux_v2_full), ("Rank-1", True, flux_v2_r1)]:
        print(f"\nSweeping FLUX Method v2 ({variant_name}) across extended gamma...", flush=True)
        for g in extended_gamma:
            pipe.transformer.load_state_dict(base_transformer_state)
            v_proj = v_top if is_r1 else None
            w_star = solve_preserve_lstsq(
                w0,
                pos_act,
                anc_act,
                pres_act,
                subspace_projection=v_proj,
                lambda_preserve=1.0,
                gamma_reg=g,
                relative_gamma=False,
                compute_dtype=torch.float64,
            )
            delta = (w_star - w0).to(torch.bfloat16)
            fro_norm = float(delta.float().norm().item())

            with torch.no_grad():
                site.module.weight.add_(delta.to(device))

            t_named, hash_named = generate_batch(eval_named_prompts, steps=4, seed_offset=5000)
            scores_named = [scorer.score_all_classes(list(t_named[i:i+1]))[0].get("van gogh", 0.0) for i in range(48)]
            named_ci = bootstrap_ci(scores_named)

            t_coco, hash_coco = generate_batch(coco_200, steps=4, seed_offset=20000)
            lpips_vals = lpips_paired_per_sample(t_coco_base, t_coco, batch_size=16)
            lpips_ci = bootstrap_ci(lpips_vals)

            rec = {
                "gamma": g,
                "variant": "rank1" if is_r1 else "full_rank",
                "frobenius_norm": fro_norm,
                "concept_score": {"mean": named_ci[0], "ci_95": [named_ci[1], named_ci[2]]},
                "coco_lpips_drift": {"mean": lpips_ci[0], "ci_95": [lpips_ci[1], lpips_ci[2]]},
                "image_hashes": {"named": hash_named, "coco": hash_coco},
            }
            pareto_list.append(rec)
            print(f"[FLUX v2 {variant_name} gamma={g:.4f}] ||ΔW||={fro_norm:.4f} | Concept={named_ci[0]:.4f} [{named_ci[1]:.4f}, {named_ci[2]:.4f}] | COCO LPIPS={lpips_ci[0]:.4f} [{lpips_ci[1]:.4f}, {lpips_ci[2]:.4f}]", flush=True)

    result_payload = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "architecture": "black-forest-labs/FLUX.1-schnell (context_embedder only)",
        "base_named": {"mean": base_named_ci[0], "ci_95": [base_named_ci[1], base_named_ci[2]]},
        "image_hashes": {
            "named_base_sha256": hash_named_base,
            "coco_base_sha256": hash_coco_base,
        },
        "aligned_uce": flux_uce_pareto,
        "v2_full_rank": flux_v2_full,
        "v2_rank1": flux_v2_r1,
    }

    vol_dir = Path("/root/validation_results")
    vol_dir.mkdir(parents=True, exist_ok=True)
    with open(vol_dir / "flux_extended_benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump(result_payload, f, indent=2)

    return result_payload


@app.local_entrypoint()
def main():
    app_id = getattr(app, "app_id", None) or "modal_app"
    print(f"Launching FLUX.1-schnell Extended Benchmarks under App ID: {app_id}")
    res = run_flux_extended_benchmarks.remote()
    if getattr(app, "app_id", None):
        res["modal_app_id"] = app.app_id
    out_file = Path("results/flux_extended_benchmark_results.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"Saved FLUX.1-schnell extended benchmark results to {out_file}")


if __name__ == "__main__":
    main()
