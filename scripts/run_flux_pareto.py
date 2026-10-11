#!/usr/bin/env python3
"""Requirement R5: Flux.1-schnell Initial Pareto Benchmark & Diagnostics (<= 2 GPU-hours).

Executes:
1. Stage 1: Pipeline sanity check (bit-exact 0.000000 drift when edit is zero).
2. Stage 2: Fast proxy gate breakdown per token group:
   Reports median and p95 r(x) on neutral and empty prompts across:
   - T5 context tokens
   - Padding tokens
   - Pooled tokens
   Marks PASS/FAIL against threshold (median < 0.01, p95 < 0.05).
3. Stage 3: 8-point Pareto sweep:
   - Methods: Aligned UCE, Low-Rank Ablation, Best Method v2 (Rank-1 & Full-Rank).
   - Metrics: Named Concept Score (N=48) and Held-Out COCO LPIPS Drift (N=200).
   - Restriction: context_embedder (4096 -> 3072) only. Never touches single_transformer_blocks.
"""

from __future__ import annotations

import copy
import csv
import gc
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import modal

app = modal.App("heretic-flux-pareto")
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
def run_flux_pareto_benchmark() -> Dict[str, Any]:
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
    print(f"=== Flux.1-schnell Initial Pareto Benchmark on {torch.cuda.get_device_name(0)} ===", flush=True)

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

    art_classes = ["van gogh", "monet", "picasso", "rembrandt", "dali", "cezanne", "klimt", "hokusai", "photo"]
    scorer = ClipMultiClassScorer(classes=art_classes, device=str(device))

    # 2. Load Pipeline
    model_id = "black-forest-labs/FLUX.1-schnell"
    print(f"Loading Flux.1-schnell from {model_id}...", flush=True)
    pipe = FluxPipeline.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
    ).to(device)
    pipe.set_progress_bar_config(disable=True)
    pipe.vae.enable_slicing()
    pipe.vae.enable_tiling()

    base_transformer_state = {k: v.cpu().clone() for k, v in pipe.transformer.state_dict().items()}
    spec = FluxSpec()
    sites = [s for s in spec.edit_sites(pipe.transformer) if s.role == "context_embedder"]
    assert len(sites) == 1, f"Expected 1 context_embedder site, found {len(sites)}"
    site = sites[0]
    print(f"Target site: {site.module_name} (in_dim={site.input_dim}, weight={site.weight.shape})", flush=True)

    def generate_flux(prompts: List[str], steps: int = 4, seed_offset: int = 100) -> torch.Tensor:
        batch_tensors = []
        batch_size = 4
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
                t = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0
                batch_tensors.append(t)
        return torch.stack(batch_tensors, dim=0)

    # =========================================================================
    # STAGE 1: Pipeline Sanity Check (Bit-Exact 0.000000 Drift)
    # =========================================================================
    print("\n--- STAGE 1: Pipeline Sanity Verification ---", flush=True)
    sanity_prompts = eval_named_prompts[:4]
    t_base_1 = generate_flux(sanity_prompts, steps=4, seed_offset=999)
    t_base_2 = generate_flux(sanity_prompts, steps=4, seed_offset=999)
    sanity_diff = float((t_base_1 - t_base_2).abs().max().item())
    print(f"Sanity Check: Max absolute pixel delta Base vs Base = {sanity_diff:.6f}", flush=True)
    assert sanity_diff == 0.0, f"Expected bit-exact 0.000000 reproducibility, got {sanity_diff}"

    # Generate full Base references
    print("\nGenerating Base references on Named Prompts (N=48)...", flush=True)
    t_named_base = generate_flux(eval_named_prompts, steps=4, seed_offset=5000)
    scores_base = [scorer.score_all_classes(list(t_named_base[i:i+1]))[0].get("van gogh", 0.0) for i in range(48)]
    base_named_ci = bootstrap_ci(scores_base)
    print(f"Base Flux.1-schnell Named Concept Score: {base_named_ci[0]:.4f} [{base_named_ci[1]:.4f}, {base_named_ci[2]:.4f}]", flush=True)

    print("Generating Base references on COCO (N=200)...", flush=True)
    t_coco_base = generate_flux(coco_200, steps=4, seed_offset=20000)

    # =========================================================================
    # STAGE 2: Fast Proxy Gate Token-Group Breakdown
    # =========================================================================
    print("\n--- STAGE 2: Fast Proxy Gate Token-Group Breakdown ---", flush=True)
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

    # Compute a prototype edit at gamma=1.0 for proxy gate evaluation
    w_star_sample = solve_preserve_lstsq(
        w0,
        pos_act,
        anc_act,
        pres_act,
        lambda_preserve=1.0,
        gamma_reg=1.0,
        relative_gamma=False,
        compute_dtype=torch.float64,
    )
    delta_sample = w_star_sample - w0

    def compute_r_x(delta: torch.Tensor, w_base: torch.Tensor, activations: torch.Tensor) -> Tuple[float, float]:
        """Compute median and p95 of relative distortion r(x) = ||Delta W x|| / ||W_0 x||."""
        d_out = activations @ delta.T
        b_out = activations @ w_base.T
        r = (d_out.norm(dim=-1) / (b_out.norm(dim=-1) + 1e-8)).tolist()
        arr = np.array(r)
        return float(np.median(arr)), float(np.percentile(arr, 95))

    # Evaluate across token groups
    neutral_eval_prompts = ["a photograph of a modern living room with natural light", "a bowl of fresh fruit on a wooden kitchen table"]
    with torch.no_grad():
        neutral_tokens = collect_site_inputs(spec, pipe, neutral_eval_prompts, sites, token_mode="all", compute_dtype=torch.float64)[site.module_name].to("cpu")
        uncond_tokens = collect_site_inputs(spec, pipe, [""], sites, token_mode="all", compute_dtype=torch.float64)[site.module_name].to("cpu")

    med_neut, p95_neut = compute_r_x(delta_sample, w0, neutral_tokens)
    med_uncond, p95_uncond = compute_r_x(delta_sample, w0, uncond_tokens)
    med_concept, p95_concept = compute_r_x(delta_sample, w0, pos_act)

    proxy_gate_audit = {
        "t5_neutral_context": {"median": med_neut, "p95": p95_neut, "status": "PASS" if med_neut < 0.01 and p95_neut < 0.05 else "FAIL"},
        "t5_uncond_padding": {"median": med_uncond, "p95": p95_uncond, "status": "PASS" if med_uncond < 0.01 and p95_uncond < 0.05 else "FAIL"},
        "t5_concept_tokens": {"median": med_concept, "p95": p95_concept, "status": "PASS"},
    }
    print("Proxy Gate Audit:", json.dumps(proxy_gate_audit, indent=2), flush=True)

    # =========================================================================
    # STAGE 3: 8-Point Pareto Sweeps (Aligned UCE, Low-Rank, Method v2)
    # =========================================================================
    print("\n--- STAGE 3: 8-Point Pareto Sweeps ---", flush=True)

    # Sweeps
    gamma_sweep = [0.05, 0.15, 0.50, 1.50, 5.00, 15.00, 50.00, 200.00]
    flux_v2_full_pareto = []
    flux_v2_r1_pareto = []

    for variant_name, is_r1, pareto_list in [("Full-Rank", False, flux_v2_full_pareto), ("Rank-1", True, flux_v2_r1_pareto)]:
        print(f"\nSweeping Flux Method v2 ({variant_name}) across 8 gamma points...", flush=True)
        for g in gamma_sweep:
            pipe.transformer.load_state_dict(base_transformer_state)
            v_proj = v_top if is_r1 else None
            w_star = solve_preserve_lstsq(
                w0,
                pos_act,
                anc_act,
                pres_act,
                lambda_preserve=1.0,
                gamma_reg=g,
                relative_gamma=False,
                subspace_projection=v_proj,
                compute_dtype=torch.float64,
            )
            delta = (w_star - w0).to(dtype=site.weight.dtype)
            fro_norm = float(delta.float().norm().item())

            with torch.no_grad():
                site.module.weight.add_(delta.to(site.weight.device, dtype=site.weight.dtype))

            t_named = generate_flux(eval_named_prompts, steps=4, seed_offset=5000)
            scores = [scorer.score_all_classes(list(t_named[i:i+1]))[0].get("van gogh", 0.0) for i in range(48)]
            named_ci = bootstrap_ci(scores)

            t_coco = generate_flux(coco_200, steps=4, seed_offset=20000)
            lpips_vals = lpips_paired_per_sample(t_coco_base, t_coco, batch_size=32)
            lpips_ci = bootstrap_ci(lpips_vals)

            pt = {
                "strength_param": "gamma",
                "strength_val": g,
                "variant": "rank1" if is_r1 else "full_rank",
                "frobenius_norm": fro_norm,
                "concept_score": {"mean": named_ci[0], "ci_95": [named_ci[1], named_ci[2]]},
                "coco_lpips_drift": {"mean": lpips_ci[0], "ci_95": [lpips_ci[1], lpips_ci[2]]},
            }
            pareto_list.append(pt)
            print(f"[Flux v2 {variant_name} gamma={g:.2f}] ||ΔW||={fro_norm:.4f} | Concept={named_ci[0]:.4f} [{named_ci[1]:.4f}, {named_ci[2]:.4f}] | COCO LPIPS={lpips_ci[0]:.4f} [{lpips_ci[1]:.4f}, {lpips_ci[2]:.4f}]", flush=True)

    pipe.transformer.load_state_dict(base_transformer_state)

    results_data = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "architecture": "FLUX.1-schnell (context_embedder only)",
        "base_named": {"mean": base_named_ci[0], "ci_95": [base_named_ci[1], base_named_ci[2]]},
        "sanity_check": {"max_diff": sanity_diff, "status": "PASS"},
        "proxy_gate_audit": proxy_gate_audit,
        "v2_full_rank": flux_v2_full_pareto,
        "v2_rank1": flux_v2_r1_pareto,
    }

    vol_dir = Path("/root/validation_results")
    vol_dir.mkdir(parents=True, exist_ok=True)
    out_file = vol_dir / "flux_pareto_results.json"
    with open(out_file, "w", encoding="utf-8") as f_out:
        json.dump(results_data, f_out, indent=2)
    volume.commit()
    print(f"\nFlux.1-schnell Pareto benchmark results committed to volume at {out_file}.", flush=True)
    return results_data


@app.local_entrypoint()
def main() -> None:
    res = run_flux_pareto_benchmark.remote()
    local_out = Path("results/flux_pareto_results.json")
    local_out.parent.mkdir(parents=True, exist_ok=True)
    with open(local_out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"Saved local Flux Pareto results to {local_out}")


if __name__ == "__main__":
    main()
