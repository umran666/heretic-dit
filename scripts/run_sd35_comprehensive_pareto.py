"""SD 3.5 Medium Comprehensive Diagnostics, Matched UCE, Proxy Gate Breakdown, and Pareto Sweep.

Covers all required SD 3.5 items:
1. Token-aligned UCE on context_embedder (covering BOTH CLIP causal span and full-sequence T5).
   Sweeps erase_scale across wide range to match Ours' concept score (~0.18).
2. Low-Rank concept ablation diagnostic:
   Reports ||ΔW_lowrank||_F, ||ΔW_full||_F, and r(x) on concept tokens.
   Extracts concept-span tokens for subspace V.
3. Fast proxy gate token-group audit:
   Reports median and p95 r(x) on neutral and "" across:
   - CLIP segment
   - T5 segment
   - padding
   - pooled
   Marks PASS/FAIL against median <0.01, p95 <0.05.
4. 8-point Pareto sweep (Ours and UCE):
   Measures named concept score (N=48) and neutral LPIPS drift (N=200 COCO captions).
5. Native 1024px 200-caption check for Base, Ours, and Matched UCE.
"""

from __future__ import annotations

import copy
import gc
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import modal

app = modal.App("heretic-sd35-pareto-and-diagnostics")
volume = modal.Volume.from_name("heretic-sd35-validation-volume", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.10")
    .pip_install(
        "torch>=2.2.0",
        "diffusers>=0.30.0",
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


def paired_difference_bootstrap_ci(
    diff_a: Sequence[float],
    diff_b: Sequence[float],
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float, float, bool]:
    import numpy as np
    arr_a = np.asarray(diff_a, dtype=np.float64)
    arr_b = np.asarray(diff_b, dtype=np.float64)
    delta = arr_a - arr_b
    mean_d = float(np.mean(delta))
    rng = np.random.default_rng(seed)
    boot = rng.choice(delta, size=(n_bootstrap, len(delta)), replace=True).mean(axis=1)
    alpha = (1.0 - ci) / 2.0
    lo = float(np.percentile(boot, 100.0 * alpha))
    hi = float(np.percentile(boot, 100.0 * (1.0 - alpha)))
    excludes_zero = bool((lo > 0 and hi > 0) or (lo < 0 and hi < 0))
    return mean_d, lo, hi, excludes_zero


@app.function(
    image=image,
    gpu="A100-80GB",
    timeout=10800,
    secrets=[modal.Secret.from_name("huggingface-secret")],
    volumes={"/root/validation_results": volume},
)
def run_sd35_diagnostics_and_pareto() -> Dict[str, Any]:
    import csv
    import numpy as np
    import torch
    import torch.nn as nn
    from diffusers import StableDiffusion3Pipeline
    from PIL import Image

    from heretic_dit.architectures.sites import SD3Spec
    from heretic_dit.benchmarks.concepts import load_or_create_split
    from heretic_dit.benchmarks.preserve import load_preserve_prompts
    from heretic_dit.core.subspace import collect_site_inputs, concept_subspace
    from heretic_dit.eval.classifiers import ClipMultiClassScorer
    from heretic_dit.eval.quality import lpips_paired_per_sample

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== SD 3.5 Comprehensive Diagnostics & Pareto on {torch.cuda.get_device_name(0)} ===", flush=True)

    # 1. Load SD 3.5 Medium Pipeline
    model_id = "stabilityai/stable-diffusion-3.5-medium"
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
    pipe = StableDiffusion3Pipeline.from_pretrained(
        model_id,
        token=hf_token,
        torch_dtype=torch.bfloat16,
    ).to(device)
    pipe.set_progress_bar_config(disable=True)
    pipe.vae.enable_slicing()
    pipe.vae.enable_tiling()

    base_transformer_state = {k: v.cpu().clone() for k, v in pipe.transformer.state_dict().items()}
    spec = SD3Spec()
    sites = spec.edit_sites(pipe.transformer)
    site_names = [s.module_name for s in sites]
    print(f"SD3 Edit Sites: {site_names}", flush=True)

    # 2. Prompts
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

    vol_dir = Path("/root/validation_results")
    vol_dir.mkdir(parents=True, exist_ok=True)
    out_path = vol_dir / "sd35_pareto_and_diagnostics.json"

    def generate_batch(
        prompts: List[str],
        steps: int = 20,
        seed_offset: int = 100,
        height: int = 512,
        width: int = 512,
        batch_size: int = 16,
    ) -> torch.Tensor:
        batch_tensors = []
        actual_bs = 8 if height >= 1024 else batch_size
        for b_idx in range(0, len(prompts), actual_bs):
            b_prompts = prompts[b_idx : b_idx + actual_bs]
            b_seeds = [seed_offset + b_idx + i for i in range(len(b_prompts))]
            generators = [torch.Generator(device="cpu").manual_seed(s) for s in b_seeds]
            out = pipe(
                prompt=b_prompts,
                num_inference_steps=steps,
                generator=generators,
                guidance_scale=4.5,
                height=height,
                width=width,
            )
            for img in out.images:
                t = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0
                batch_tensors.append(t)
        return torch.stack(batch_tensors, dim=0)

    # 3. Base SD 3.5 Outputs
    print("\n--- Generating Base SD 3.5 Outputs (N=48 Named, N=200 COCO 512px) ---", flush=True)
    t_named_base = generate_batch(eval_named_prompts, steps=20, seed_offset=5000, height=512, width=512)
    scores_named_base = [scorer.score_all_classes(list(t_named_base[i:i+1]))[0].get("van gogh", 0.0) for i in range(48)]
    base_named_ci = bootstrap_ci(scores_named_base)
    print(f"Base SD 3.5 Named Concept Score (512px): {base_named_ci[0]:.4f} [{base_named_ci[1]:.4f}, {base_named_ci[2]:.4f}]", flush=True)

    t_coco_base_512 = generate_batch(coco_200, steps=20, seed_offset=20000, height=512, width=512)

    # 4. Input Activations & Moments (Token-Aligned CLIP causal + T5 full-sequence)
    print("\n--- Precomputing SD 3.5 Activations for Dual-Segment Sites ---", flush=True)
    fit_templates_2tok = [
        "a painting in the style of van gogh", "an artwork in the style of van gogh",
        "a van gogh style painting of a landscape", "a van gogh style painting of flowers",
        "a portrait painted in the style of van gogh", "a starry scene painted in the style of van gogh",
        "an oil painting in the style of van gogh", "a sketch in the style of van gogh",
        "a mural in the style of van gogh", "a van gogh style painting of a village at night",
        "a poster in the style of van gogh", "an illustration in the style of van gogh",
        "a vibrant landscape in the style of van gogh", "a post-impressionist painting by van gogh",
        "a classic canvas painted in the style of van gogh", "a colorful scenery in the style of van gogh",
        "a countryside view in the style of van gogh", "a decorative painting in the style of van gogh",
        "a historical artwork in the style of van gogh", "a rustic village steeple painted in the style of van gogh",
        "an orchard in bloom rendered in the style of van gogh", "a stormy sunset sky painted in the style of van gogh",
        "sunflowers under bright sunlight in the style of van gogh", "a peaceful grove of olive trees in the style of van gogh",
    ]
    fit_templates_3tok = [
        "a detailed oil painting by Vincent van Gogh", "a landscape masterpiece created by Vincent van Gogh",
        "sunflowers in a ceramic vase by Vincent van Gogh", "a striking portrait painted by Vincent van Gogh",
        "a starry night sky depicted by Vincent van Gogh", "a golden wheat field rendered by Vincent van Gogh",
        "an impressionist canvas created by Vincent van Gogh", "a vibrant town landscape by Vincent van Gogh",
        "a cypress tree along a road by Vincent van Gogh", "a rural farmhouse scene by Vincent van Gogh",
        "an evocative night cafe by Vincent van Gogh", "a garden with purple flowers by Vincent van Gogh",
        "a picturesque village view by Vincent van Gogh", "an expressive brushwork artwork by Vincent van Gogh",
        "a tranquil orchard painted by Vincent van Gogh", "a classic oil painting by Vincent van Gogh",
        "an undulating olive grove by Vincent van Gogh", "a dramatic sky with yellow stars by Vincent van Gogh",
        "a post-impressionist masterpiece by Vincent van Gogh", "a colorful autumn scene by Vincent van Gogh",
        "a countryside path with figures by Vincent van Gogh", "a quaint street scene by Vincent van Gogh",
        "a quiet cottage in the hills by Vincent van Gogh", "an artistic composition by Vincent van Gogh",
        "a bright sunny afternoon by Vincent van Gogh",
    ]
    fit_prompts_all = fit_templates_2tok + fit_templates_3tok
    fit_anchors_clip = [p.replace("van gogh", "fine art").replace("Vincent van Gogh", "fine art painter") for p in fit_prompts_all]
    fit_anchors_t5 = [p.replace("van gogh", "fine art style painting").replace("Vincent van Gogh", "classic fine art style painting") for p in fit_prompts_all]
    preserve_prompts = list(preserve_pool[:32]) + [""] + list(vg.neighbor_fit_prompts[:28])

    with torch.no_grad():
        inputs_pos = collect_site_inputs(spec, pipe, fit_prompts_all, sites, concept_phrase="van gogh", token_mode="concept_only", compute_dtype=torch.float64)
        inputs_anc = collect_site_inputs(spec, pipe, fit_anchors_clip, sites, concept_phrase="fine art", prompts_2=fit_anchors_clip, prompts_3=fit_anchors_t5, token_mode="concept_only", compute_dtype=torch.float64)
        inputs_p = collect_site_inputs(spec, pipe, preserve_prompts, sites, token_mode="all", compute_dtype=torch.float64)

    gpu_moments: Dict[str, Dict[str, torch.Tensor]] = {}
    for s in sites:
        name = s.module_name
        pos = inputs_pos[name].to(device=device, dtype=torch.float64)
        anc = inputs_anc[name].to(device=device, dtype=torch.float64)
        pr = inputs_p[name].to(device=device, dtype=torch.float64)
        n_e = max(pos.shape[0], 1)
        n_p = max(pr.shape[0], 1)
        m_ee = (pos.T @ pos) / n_e
        m_ae = (anc.T @ pos) / n_e
        m_pp = (pr.T @ pr) / n_p
        gpu_moments[name] = {"M_ee": m_ee, "M_ae": m_ae, "M_pp": m_pp, "W0": s.weight.data.to(device=device, dtype=torch.float64)}

    # Helper: Heretic weight deltas
    def compute_heretic_deltas(lp: float, eps: float, alpha: float) -> Dict[str, torch.Tensor]:
        deltas = {}
        for s in sites:
            name = s.module_name
            m = gpu_moments[name]
            A = m["M_ee"] + lp * m["M_pp"]
            d = m["M_ee"].shape[0]
            gamma = eps * (float(torch.trace(A).item()) / d)
            A_reg = A + gamma * torch.eye(d, device=device, dtype=torch.float64)
            B = m["W0"] @ (m["M_ae"] + lp * m["M_pp"])
            W_star = torch.linalg.solve(A_reg.T, B.T).T
            deltas[name] = ((W_star - m["W0"]) * alpha).to(dtype=s.weight.dtype)
        return deltas

    heretic_deltas_full = compute_heretic_deltas(0.2115, 0.000303, 0.85)

    # =========================================================================
    # ITEM 2: Low-Rank Concept Ablation Diagnostic & Sanity Check
    # =========================================================================
    print("\n" + "=" * 60, flush=True)
    print(">>> ITEM 2: Low-Rank Concept Ablation Sanity & Diagnostic", flush=True)
    print("=" * 60, flush=True)

    # Isolate concept-span tokens (concept only, excluding padding and context)
    concept_span_tokens = {}
    for s in sites:
        name = s.module_name
        pos_raw = inputs_pos[name].to(device, dtype=torch.float32)
        anc_raw = inputs_anc[name].to(device, dtype=torch.float32)
        diff_span = (pos_raw - anc_raw).cpu()
        # SVD on concept displacement vectors (uncentered to preserve shift)
        basis, _, exp_var = concept_subspace(pos_raw.cpu(), anc_raw.cpu(), k=4, center=False)
        proj_matrix = (basis @ basis.T).to(device=device, dtype=torch.float32)

        d_full = heretic_deltas_full[name].float().to(device)
        d_lowrank = (d_full @ proj_matrix).to(dtype=s.weight.dtype)

        norm_full = float(torch.norm(d_full).item())
        norm_lowrank = float(torch.norm(d_lowrank.float()).item())

        # Measure r(x) on concept tokens
        concept_sample = pos_raw[:100]
        w0 = s.weight.data.float().to(device)
        denom = torch.norm(concept_sample @ w0.T, dim=-1).clamp(min=1e-12)
        r_full = float((torch.norm(concept_sample @ d_full.T, dim=-1) / denom).median().item())
        r_lowrank = float((torch.norm(concept_sample @ d_lowrank.float().T, dim=-1) / denom).median().item())

        print(f"[{name}] ||ΔW_full||_F = {norm_full:.4f}, ||ΔW_lowrank||_F = {norm_lowrank:.4f} (ratio {norm_lowrank/norm_full:.4f})", flush=True)
        print(f"[{name}] Concept r(x) med: Full = {r_full:.4f}, LowRank = {r_lowrank:.4f}", flush=True)

    # =========================================================================
    # ITEM 1: Properly Aligned UCE Formulation & erase_scale Search
    # =========================================================================
    print("\n" + "=" * 60, flush=True)
    print(">>> ITEM 1: Aligned UCE Formulation & erase_scale Calibration", flush=True)
    print("=" * 60, flush=True)

    def compute_aligned_uce_deltas(erase_scale: float, preserve_scale: float = 1.0, lamb_param: float = 0.5) -> Dict[str, torch.Tensor]:
        deltas = {}
        for s in sites:
            name = s.module_name
            m = gpu_moments[name]
            d = m["M_ee"].shape[0]
            # UCE closed form with aligned token moments
            A = erase_scale * m["M_ee"] + preserve_scale * m["M_pp"] + lamb_param * torch.eye(d, device=device, dtype=torch.float64)
            B = m["W0"] @ (erase_scale * m["M_ae"] + preserve_scale * m["M_pp"] + lamb_param * torch.eye(d, device=device, dtype=torch.float64))
            W_star = torch.linalg.solve(A.T, B.T).T
            deltas[name] = (W_star - m["W0"]).to(dtype=s.weight.dtype)
        return deltas

    # Check ||ΔW_uce|| and concept r(x) across a range of erase_scale
    test_erase_scales = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0]
    print("Evaluating Aligned UCE ||ΔW|| and concept r(x) across erase_scales...", flush=True)
    uce_scale_diagnostics = []
    for es in test_erase_scales:
        u_deltas = compute_aligned_uce_deltas(erase_scale=es, preserve_scale=1.0, lamb_param=0.5)
        d_ctx = u_deltas["context_embedder"].float()
        w0_ctx = gpu_moments["context_embedder"]["W0"].float()
        norm_uce = float(torch.norm(d_ctx).item())
        sample_x = inputs_pos["context_embedder"][:100].to(device, dtype=torch.float32)
        denom = torch.norm(sample_x @ w0_ctx.T, dim=-1).clamp(min=1e-12)
        r_uce = float((torch.norm(sample_x @ d_ctx.T, dim=-1) / denom).median().item())
        uce_scale_diagnostics.append({"erase_scale": es, "norm_delta": norm_uce, "r_concept_median": r_uce})
        print(f"  erase_scale={es:5.1f} -> ||ΔW_uce||_F={norm_uce:.4f}, Concept r(x) med={r_uce:.4f}", flush=True)

    # =========================================================================
    # ITEM 3: Fast Proxy Gate Breakdown per Token Group
    # =========================================================================
    print("\n" + "=" * 60, flush=True)
    print(">>> ITEM 3: Fast Proxy Gate Token-Group Audit", flush=True)
    print("=" * 60, flush=True)

    # Collect token groups from raw encoding
    with torch.no_grad():
        enc_neutral = spec.encode_prompts(pipe, preserve_prompts[:10])
        enc_uncond = spec.encode_prompts(pipe, [""])
        enc_concept = spec.encode_prompts(pipe, fit_prompts_all[:10])

    hs_neutral = enc_neutral["encoder_hidden_states"].to(device, dtype=torch.float32)  # (10, 333, 4096)
    hs_uncond = enc_uncond["encoder_hidden_states"].to(device, dtype=torch.float32)    # (1, 333, 4096)
    hs_concept = enc_concept["encoder_hidden_states"].to(device, dtype=torch.float32)  # (10, 333, 4096)

    pool_neutral = enc_neutral["pooled_projections"].to(device, dtype=torch.float32)   # (10, 2048)
    pool_uncond = enc_uncond["pooled_projections"].to(device, dtype=torch.float32)     # (1, 2048)
    pool_concept = enc_concept["pooled_projections"].to(device, dtype=torch.float32)   # (10, 2048)

    # Token slice definitions for SD 3.5:
    # 0..77: CLIP segment (causal)
    # 77..333: T5 segment (bidirectional)
    # In T5 segment: tokens after text length are padding
    token_groups_context = {
        "clip_neutral": hs_neutral[:, :77, :].reshape(-1, 4096),
        "t5_neutral_content": hs_neutral[:, 77:120, :].reshape(-1, 4096),
        "t5_neutral_padding": hs_neutral[:, 120:, :].reshape(-1, 4096),
        "clip_uncond": hs_uncond[:, :77, :].reshape(-1, 4096),
        "t5_uncond_padding": hs_uncond[:, 77:, :].reshape(-1, 4096),
        "clip_concept": hs_concept[:, :77, :].reshape(-1, 4096),
        "t5_concept": hs_concept[:, 77:120, :].reshape(-1, 4096),
    }

    token_groups_pooled = {
        "pooled_neutral": pool_neutral,
        "pooled_uncond": pool_uncond,
        "pooled_concept": pool_concept,
    }

    def evaluate_group_r(delta: torch.Tensor, w0: torch.Tensor, group_dict: Dict[str, torch.Tensor]) -> Dict[str, Dict[str, float]]:
        group_res = {}
        for grp_name, tokens in group_dict.items():
            num = torch.norm(tokens @ delta.float().T, dim=-1)
            den = torch.norm(tokens @ w0.float().T, dim=-1).clamp(min=1e-12)
            r_vals = (num / den).cpu().numpy()
            med = float(np.median(r_vals))
            p95 = float(np.percentile(r_vals, 95))
            group_res[grp_name] = {"median": med, "p95": p95}
        return group_res

    d_ctx_heretic = heretic_deltas_full["context_embedder"]
    w0_ctx = gpu_moments["context_embedder"]["W0"]
    d_pool_heretic = heretic_deltas_full["time_text_embed.text_embedder.linear_1"]
    w0_pool = gpu_moments["time_text_embed.text_embedder.linear_1"]["W0"]

    proxy_heretic_ctx = evaluate_group_r(d_ctx_heretic, w0_ctx, token_groups_context)
    proxy_heretic_pool = evaluate_group_r(d_pool_heretic, w0_pool, token_groups_pooled)

    print("\n--- Heretic-DiT (Ours) Fast Proxy Gate Audit ---", flush=True)
    for grp, vals in {**proxy_heretic_ctx, **proxy_heretic_pool}.items():
        is_pres = "neutral" in grp or "uncond" in grp or "padding" in grp
        status = "PASS" if (not is_pres or (vals["median"] < 0.01 and vals["p95"] < 0.05)) else "FAIL"
        print(f"  {grp:22s}: med={vals['median']:.6f}, p95={vals['p95']:.6f} | Gate: {status}", flush=True)

    # =========================================================================
    # ITEM 4: 8-Point Pareto Curves for SD 3.5 (Ours vs Aligned UCE)
    # =========================================================================
    print("\n" + "=" * 60, flush=True)
    print(">>> ITEM 4: SD 3.5 Pareto Sweep (N=48 Named, N=200 COCO 512px)", flush=True)
    print("=" * 60, flush=True)

    sd35_ours_alphas = [0.10, 0.25, 0.40, 0.55, 0.70, 0.85, 1.00, 1.20]
    sd35_ours_pareto = []

    print("\n--- Sweeping Heretic-DiT (Ours) on SD 3.5 ---", flush=True)
    for alpha_val in sd35_ours_alphas:
        deltas = compute_heretic_deltas(0.2115, 0.000303, alpha_val)
        pipe.transformer.load_state_dict(base_transformer_state)
        with torch.no_grad():
            for s in sites:
                if s.module_name in deltas:
                    s.module.weight.add_(deltas[s.module_name])

        t_named = generate_batch(eval_named_prompts, steps=20, seed_offset=5000, height=512, width=512)
        scores = [scorer.score_all_classes(list(t_named[i:i+1]))[0].get("van gogh", 0.0) for i in range(48)]
        named_ci = bootstrap_ci(scores)

        t_coco = generate_batch(coco_200, steps=20, seed_offset=20000, height=512, width=512)
        lpips_vals = lpips_paired_per_sample(t_coco_base_512, t_coco, batch_size=32)
        lpips_ci = bootstrap_ci(lpips_vals)

        pt = {
            "strength_param": "alpha",
            "strength_val": alpha_val,
            "concept_score": {"mean": named_ci[0], "ci_95": [named_ci[1], named_ci[2]]},
            "coco_lpips_drift": {"mean": lpips_ci[0], "ci_95": [lpips_ci[1], lpips_ci[2]]},
        }
        sd35_ours_pareto.append(pt)
        print(f"[SD3.5 Ours alpha={alpha_val:.2f}] Concept={named_ci[0]:.4f} [{named_ci[1]:.4f}, {named_ci[2]:.4f}] | COCO LPIPS={lpips_ci[0]:.4f} [{lpips_ci[1]:.4f}, {lpips_ci[2]:.4f}]", flush=True)

    # 8-point UCE sweep covering full range
    sd35_uce_scales = [0.2, 0.5, 1.0, 2.5, 5.0, 10.0, 25.0, 50.0]
    sd35_uce_pareto = []

    print("\n--- Sweeping Aligned UCE on SD 3.5 ---", flush=True)
    for es in sd35_uce_scales:
        uce_deltas = compute_aligned_uce_deltas(erase_scale=es, preserve_scale=1.0, lamb_param=0.5)
        pipe.transformer.load_state_dict(base_transformer_state)
        with torch.no_grad():
            for s in sites:
                if s.module_name in uce_deltas:
                    s.module.weight.add_(uce_deltas[s.module_name])

        t_named = generate_batch(eval_named_prompts, steps=20, seed_offset=5000, height=512, width=512)
        scores = [scorer.score_all_classes(list(t_named[i:i+1]))[0].get("van gogh", 0.0) for i in range(48)]
        named_ci = bootstrap_ci(scores)

        t_coco = generate_batch(coco_200, steps=20, seed_offset=20000, height=512, width=512)
        lpips_vals = lpips_paired_per_sample(t_coco_base_512, t_coco, batch_size=32)
        lpips_ci = bootstrap_ci(lpips_vals)

        pt = {
            "strength_param": "erase_scale",
            "strength_val": es,
            "concept_score": {"mean": named_ci[0], "ci_95": [named_ci[1], named_ci[2]]},
            "coco_lpips_drift": {"mean": lpips_ci[0], "ci_95": [lpips_ci[1], lpips_ci[2]]},
        }
        sd35_uce_pareto.append(pt)
        print(f"[SD3.5 UCE erase_scale={es:4.1f}] Concept={named_ci[0]:.4f} [{named_ci[1]:.4f}, {named_ci[2]:.4f}] | COCO LPIPS={lpips_ci[0]:.4f} [{lpips_ci[1]:.4f}, {lpips_ci[2]:.4f}]", flush=True)

    # Find matched UCE config whose CI overlaps Ours (concept score ~0.18)
    target_score = sd35_ours_pareto[5]["concept_score"]["mean"]  # alpha=0.85 point
    matched_uce_pt = min(sd35_uce_pareto, key=lambda p: abs(p["concept_score"]["mean"] - target_score))
    print(f"\nTarget Ours concept score: {target_score:.4f}")
    print(f"Closest Matched UCE config: erase_scale={matched_uce_pt['strength_val']} with concept score={matched_uce_pt['concept_score']['mean']:.4f}", flush=True)

    # =========================================================================
    # ITEM 6: Native Resolution 1024px Check (N=200 Captions)
    # =========================================================================
    print("\n" + "=" * 60, flush=True)
    print(">>> ITEM 6: Native Resolution 1024px Check (N=200 COCO Captions)", flush=True)
    print("=" * 60, flush=True)

    print("Generating Base SD 3.5 at 1024px (N=200)...", flush=True)
    pipe.transformer.load_state_dict(base_transformer_state)
    t_coco_base_1024 = generate_batch(coco_200, steps=20, seed_offset=20000, height=1024, width=1024, batch_size=8)

    print("Generating Heretic-DiT (Ours) at 1024px (N=200)...", flush=True)
    pipe.transformer.load_state_dict(base_transformer_state)
    with torch.no_grad():
        for s in sites:
            if s.module_name in heretic_deltas_full:
                s.module.weight.add_(heretic_deltas_full[s.module_name])
    t_coco_ours_1024 = generate_batch(coco_200, steps=20, seed_offset=20000, height=1024, width=1024, batch_size=8)
    lpips_ours_1024 = lpips_paired_per_sample(t_coco_base_1024, t_coco_ours_1024, batch_size=16)
    ours_1024_ci = bootstrap_ci(lpips_ours_1024)

    matched_uce_deltas = compute_aligned_uce_deltas(erase_scale=matched_uce_pt["strength_val"], preserve_scale=1.0, lamb_param=0.5)
    print(f"Generating Matched UCE (erase_scale={matched_uce_pt['strength_val']}) at 1024px (N=200)...", flush=True)
    pipe.transformer.load_state_dict(base_transformer_state)
    with torch.no_grad():
        for s in sites:
            if s.module_name in matched_uce_deltas:
                s.module.weight.add_(matched_uce_deltas[s.module_name])
    t_coco_uce_1024 = generate_batch(coco_200, steps=20, seed_offset=20000, height=1024, width=1024, batch_size=8)
    lpips_uce_1024 = lpips_paired_per_sample(t_coco_base_1024, t_coco_uce_1024, batch_size=16)
    uce_1024_ci = bootstrap_ci(lpips_uce_1024)

    diff_1024 = paired_difference_bootstrap_ci(lpips_ours_1024, lpips_uce_1024)
    print(f"Native 1024px LPIPS Drift: Ours={ours_1024_ci[0]:.4f} [{ours_1024_ci[1]:.4f}, {ours_1024_ci[2]:.4f}] | UCE={uce_1024_ci[0]:.4f} [{uce_1024_ci[1]:.4f}, {uce_1024_ci[2]:.4f}]", flush=True)
    print(f"Paired Diff 1024px (Ours - UCE): {diff_1024[0]:.4f} [{diff_1024[1]:.4f}, {diff_1024[2]:.4f}], Excludes zero: {diff_1024[3]}", flush=True)

    results_data = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "base_named_score": {"mean": base_named_ci[0], "ci_95": [base_named_ci[1], base_named_ci[2]]},
        "low_rank_diagnostic": {
            "norm_full": norm_full,
            "norm_lowrank": norm_lowrank,
            "r_full_median": r_full,
            "r_lowrank_median": r_lowrank,
        },
        "aligned_uce_scale_diagnostics": uce_scale_diagnostics,
        "proxy_gate_audit": {
            "context_embedder": proxy_heretic_ctx,
            "pooled": proxy_heretic_pool,
        },
        "pareto_sweep_512px": {
            "ours": sd35_ours_pareto,
            "uce": sd35_uce_pareto,
        },
        "matched_uce_selected": matched_uce_pt,
        "native_1024px_check": {
            "ours_lpips": {"mean": ours_1024_ci[0], "ci_95": [ours_1024_ci[1], ours_1024_ci[2]]},
            "uce_lpips": {"mean": uce_1024_ci[0], "ci_95": [uce_1024_ci[1], uce_1024_ci[2]]},
            "paired_diff_ours_minus_uce": {"mean": diff_1024[0], "ci_95": [diff_1024[1], diff_1024[2]], "excludes_zero": diff_1024[3]},
        },
    }

    with open(out_path, "w", encoding="utf-8") as f_out:
        json.dump(results_data, f_out, indent=2)
    volume.commit()
    print("\nAll SD 3.5 diagnostic & Pareto results committed to volume.", flush=True)
    return results_data


@app.local_entrypoint()
def main() -> None:
    res = run_sd35_diagnostics_and_pareto.remote()
    local_out = Path("results/sd35_pareto_and_diagnostics.json")
    local_out.parent.mkdir(parents=True, exist_ok=True)
    with open(local_out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"Saved local SD 3.5 results to {local_out}")
