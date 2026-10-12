#!/usr/bin/env python3
"""Modal run for SD 1.4 Method v2 Full-Rank (Concept-Span Identity Regularizer).

Evaluates Method v2 on SD 1.4 (UNet) across 8 gamma points:
    gamma in [0.005, 0.01, 0.03, 0.10, 0.30, 1.00, 3.00, 10.00]
Using the exact same sites as UCE (32 cross-attention modules: to_k and to_v)
and the exact same official 27 retain concepts (7 neighbor artists + 20 open-domain photographic prompts).

Performs 10,000 paired bootstrap difference test against Official UCE at matched concept 0.30.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Sequence, Tuple

import modal

app = modal.App("heretic-sd14-method-v2")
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


def paired_difference_bootstrap_ci(
    diff_a: Sequence[float],
    diff_b: Sequence[float],
    n_bootstrap: int = 10000,
    ci: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float, float, float, str]:
    import numpy as np
    arr_a = np.asarray(diff_a, dtype=np.float64)
    arr_b = np.asarray(diff_b, dtype=np.float64)
    delta = arr_a - arr_b
    mean_d = float(np.mean(delta))
    rng = np.random.default_rng(seed)
    n = len(delta)
    boot = np.empty(n_bootstrap, dtype=np.float64)
    for i in range(n_bootstrap):
        boot[i] = np.mean(rng.choice(delta, size=n, replace=True))
    alpha = (1.0 - ci) / 2.0
    lo = float(np.percentile(boot, 100.0 * alpha))
    hi = float(np.percentile(boot, 100.0 * (1.0 - alpha)))
    p_num = float(2.0 * min(np.mean(boot <= 0.0), np.mean(boot >= 0.0)))
    p_str = "< 10⁻⁴" if p_num < 1e-4 else f"{p_num:.4f}"
    return mean_d, lo, hi, p_num, p_str


@app.function(
    image=image,
    gpu="A10G",
    timeout=3600,
    volumes={"/root/validation_results": volume},
)
def run_sd14_method_v2_benchmark() -> Dict[str, Any]:
    import numpy as np
    import torch
    from diffusers import DDIMScheduler, StableDiffusionPipeline

    from heretic_dit.architectures.sites import auto_detect_spec
    from heretic_dit.baselines.uce import compute_uce_edits, extract_concept_token_embedding
    from heretic_dit.benchmarks.concepts import load_or_create_split
    from heretic_dit.benchmarks.preserve import load_preserve_prompts
    from heretic_dit.eval.classifiers import ClipMultiClassScorer
    from heretic_dit.eval.quality import lpips_paired_per_sample

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== SD 1.4 Method v2 Benchmark on {torch.cuda.get_device_name(0)} ===", flush=True)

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
    assert len(official_retain_concepts) == 27
    print(f"Official retain set assembled: {len(official_retain_concepts)} concepts.", flush=True)

    art_classes = ["van gogh", "monet", "picasso", "rembrandt", "dali", "cezanne", "klimt", "hokusai", "photo"]
    scorer = ClipMultiClassScorer(classes=art_classes, device=str(device))

    # 2. Load SD 1.4 Pipeline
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
    print(f"Discovered {len(sites)} cross-attention sites on SD 1.4 UNet.", flush=True)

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

    # 3. Generate Official UCE Baseline @ concept 0.30 (es=0.10) for direct paired test
    print("\n--- Evaluating Official UCE Baseline (es=0.10) ---", flush=True)
    pipe.unet.load_state_dict(base_unet_state)
    uce_deltas = compute_uce_edits(
        pipe,
        edit_concepts=["van gogh"],
        guide_concepts=["art"],
        preserve_concepts=official_retain_concepts,
        lamb=0.5,
        erase_scale=0.10,
        preserve_scale=1.0,
        site_filter="both",
        device=device,
    )
    with torch.no_grad():
        for site in sites:
            if site.module_name in uce_deltas:
                site.module.weight.add_(uce_deltas[site.module_name].to(site.weight.dtype))

    t_named_uce, hash_named_uce = generate_batch(eval_named_prompts, steps=20, seed_offset=5000)
    scores_named_uce = [scorer.score_all_classes(list(t_named_uce[i:i+1]))[0].get("van gogh", 0.0) for i in range(48)]
    ci_named_uce = bootstrap_ci(scores_named_uce)

    t_coco_uce, hash_coco_uce = generate_batch(coco_200, steps=20, seed_offset=20000)
    lpips_uce = lpips_paired_per_sample(t_coco_base, t_coco_uce, batch_size=32)
    ci_lpips_uce = bootstrap_ci(lpips_uce)
    print(f"[Official UCE es=0.10] Concept={ci_named_uce[0]:.4f} [{ci_named_uce[1]:.4f}, {ci_named_uce[2]:.4f}] | COCO LPIPS={ci_lpips_uce[0]:.4f} [{ci_lpips_uce[1]:.4f}, {ci_lpips_uce[2]:.4f}]", flush=True)

    # 4. Method v2 Activations & Closed-Form Solve
    # Collect token embeddings for concept, anchor, and 27 retain concepts
    fit_templates = [
        "a painting in the style of van gogh",
        "an artwork in the style of van gogh",
        "a van gogh style painting",
        "oil painting by van gogh",
        "van gogh",
    ]
    fit_anchors = [
        "a painting in the style of art",
        "an artwork in the style of art",
        "an art style painting",
        "oil painting by artist",
        "art",
    ]

    embs_pos = [extract_concept_token_embedding(pipe, p, device=device).squeeze(0) for p in fit_templates]
    embs_anc = [extract_concept_token_embedding(pipe, p, device=device).squeeze(0) for p in fit_anchors]
    embs_pres = [extract_concept_token_embedding(pipe, p, device=device).squeeze(0) for p in official_retain_concepts]

    X_e = torch.stack(embs_pos, dim=0).to(dtype=torch.float64)  # (N_e, 768)
    X_a = torch.stack(embs_anc, dim=0).to(dtype=torch.float64)  # (N_e, 768)
    X_p = torch.stack(embs_pres, dim=0).to(dtype=torch.float64)  # (N_p, 768)

    N_e = X_e.shape[0]
    N_p = X_p.shape[0]
    M_ee = (X_e.T @ X_e) / N_e  # (768, 768)
    M_ae = (X_a.T @ X_e) / N_e  # (768, 768)
    M_pp = (X_p.T @ X_p) / N_p  # (768, 768)
    d_in = X_e.shape[-1]
    eye = torch.eye(d_in, device=device, dtype=torch.float64)

    # 5. Sweep Method v2 across gamma
    gamma_sweep = [0.005, 0.01, 0.03, 0.08, 0.20, 0.50, 1.50, 5.00]
    v2_records = []
    image_hashes = {
        "named_base_sha256": hash_named_base,
        "coco_base_sha256": hash_coco_base,
        "named_uce_es_01_sha256": hash_named_uce,
        "coco_uce_es_01_sha256": hash_coco_uce,
    }

    print("\n--- Sweeping Method v2 Full-Rank on SD 1.4 ---", flush=True)
    for g in gamma_sweep:
        pipe.unet.load_state_dict(base_unet_state)

        # C = (M_ee + lambda_p * M_pp + gamma * I)^(-1)
        # Delta W = W0 @ (M_ae - M_ee) @ C
        inv_term = torch.linalg.inv(M_ee + 1.0 * M_pp + g * eye)
        trans_term = (M_ae - M_ee) @ inv_term  # (768, 768)

        total_fro_sq = 0.0
        with torch.no_grad():
            for site in sites:
                w0 = site.weight.data.to(dtype=torch.float64)
                delta_w = w0 @ trans_term
                total_fro_sq += float((delta_w.float() ** 2).sum().item())
                site.module.weight.add_(delta_w.to(site.weight.dtype))

        fro_norm = math.sqrt(total_fro_sq)

        t_named_v2, h_named_v2 = generate_batch(eval_named_prompts, steps=20, seed_offset=5000)
        sc_named_v2 = [scorer.score_all_classes(list(t_named_v2[i:i+1]))[0].get("van gogh", 0.0) for i in range(48)]
        ci_n_v2 = bootstrap_ci(sc_named_v2)

        t_coco_v2, h_coco_v2 = generate_batch(coco_200, steps=20, seed_offset=20000)
        lp_v2 = lpips_paired_per_sample(t_coco_base, t_coco_v2, batch_size=32)
        ci_lp_v2 = bootstrap_ci(lp_v2)
        print(f"[Method v2 gamma={g:.3f}] ||ΔW||={fro_norm:.4f} | Concept={ci_n_v2[0]:.4f} [{ci_n_v2[1]:.4f}, {ci_n_v2[2]:.4f}] | COCO LPIPS={ci_lp_v2[0]:.4f} [{ci_lp_v2[1]:.4f}, {ci_lp_v2[2]:.4f}]", flush=True)

        image_hashes[f"named_v2_gamma_{g}_sha256"] = h_named_v2
        image_hashes[f"coco_v2_gamma_{g}_sha256"] = h_coco_v2
        v2_records.append({
            "gamma": g,
            "frobenius_norm": fro_norm,
            "concept_score": {"mean": ci_n_v2[0], "ci_95": [ci_n_v2[1], ci_n_v2[2]]},
            "coco_lpips_drift": {"mean": ci_lp_v2[0], "ci_95": [ci_lp_v2[1], ci_lp_v2[2]]},
            "concept_scores_raw": sc_named_v2,
            "coco_lpips_raw": lp_v2,
        })

    # 6. Paired Test @ matched concept ~ 0.28-0.30 vs Official UCE
    matched_v2 = min(v2_records, key=lambda x: abs(x["concept_score"]["mean"] - ci_named_uce[0]))
    print(f"\nMatched Method v2 point: gamma={matched_v2['gamma']} (Concept={matched_v2['concept_score']['mean']:.4f} vs UCE={ci_named_uce[0]:.4f})", flush=True)

    d_c, lo_c, hi_c, p_c_num, p_c_str = paired_difference_bootstrap_ci(
        matched_v2["concept_scores_raw"],
        scores_named_uce,
        n_bootstrap=10000,
    )
    d_d, lo_d, hi_d, p_d_num, p_d_str = paired_difference_bootstrap_ci(
        matched_v2["coco_lpips_raw"],
        lpips_uce,
        n_bootstrap=10000,
    )
    print(f"Paired Diff (v2 - UCE) Concept: Δ={d_c:+.4f} [{lo_c:+.4f}, {hi_c:+.4f}], p={p_c_str}", flush=True)
    print(f"Paired Diff (v2 - UCE) Drift:   Δ={d_d:+.4f} [{lo_d:+.4f}, {hi_d:+.4f}], p={p_d_str}", flush=True)

    result_payload = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "architecture": "CompVis/stable-diffusion-v1-4 (Method v2 Full-Rank)",
        "base_named": {"mean": base_named_ci[0], "ci_95": [base_named_ci[1], base_named_ci[2]]},
        "official_uce_baseline": {
            "erase_scale": 0.10,
            "concept_score": {"mean": ci_named_uce[0], "ci_95": [ci_named_uce[1], ci_named_uce[2]]},
            "coco_lpips_drift": {"mean": ci_lpips_uce[0], "ci_95": [ci_lpips_uce[1], ci_lpips_uce[2]]},
        },
        "image_hashes": image_hashes,
        "method_v2_sweep": [
            {
                "gamma": r["gamma"],
                "frobenius_norm": r["frobenius_norm"],
                "concept_score": r["concept_score"],
                "coco_lpips_drift": r["coco_lpips_drift"],
            }
            for r in v2_records
        ],
        "paired_test_at_matched_concept": {
            "matched_gamma": matched_v2["gamma"],
            "matched_v2_concept": matched_v2["concept_score"]["mean"],
            "matched_uce_concept": ci_named_uce[0],
            "concept_delta": {"mean": d_c, "ci_95": [lo_c, hi_c], "p_value": p_c_num, "p_str": p_c_str},
            "lpips_drift_delta": {"mean": d_d, "ci_95": [lo_d, hi_d], "p_value": p_d_num, "p_str": p_d_str},
        },
    }

    vol_dir = Path("/root/validation_results")
    vol_dir.mkdir(parents=True, exist_ok=True)
    with open(vol_dir / "sd14_method_v2_results.json", "w", encoding="utf-8") as f:
        json.dump(result_payload, f, indent=2)

    return result_payload


@app.local_entrypoint()
def main():
    app_id = getattr(app, "app_id", None) or "modal_app"
    print(f"Launching SD 1.4 Method v2 Benchmark under App ID: {app_id}")
    res = run_sd14_method_v2_benchmark.remote()
    if getattr(app, "app_id", None):
        res["modal_app_id"] = app.app_id
    out_file = Path("results/sd14_method_v2_results.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"Saved SD 1.4 Method v2 results to {out_file}")


if __name__ == "__main__":
    main()
