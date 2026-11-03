"""Parallel SD 1.4 Battery: Neighbor Scale (N=336) and Few-Shot Recovery (LoRA + TI).

Executes:
1. Extended Neighbor Scale Evaluation (N=48 per artist x 7 artists = 336 prompts):
   - Claude Monet (48 prompts)
   - Pablo Picasso (48 prompts)
   - Rembrandt van Rijn (48 prompts)
   - Salvador Dali (48 prompts)
   - Paul Cezanne (48 prompts)
   - Gustav Klimt (48 prompts)
   - Katsushika Hokusai (48 prompts)
   - Models compared: Base SD 1.4, Official UCE, Heretic-DiT (Ours) under identical seeds.
   - Bootstrap 95% CIs on per-artist scores and paired difference bootstrap (Ours - UCE).

2. Few-Shot Recovery Benchmark:
   - 5 public-domain Van Gogh paintings vs 5 public-domain Hammershoi control paintings.
   - LoRA (rank 4, lr 1e-4): 50, 150, 300 steps on Ours and UCE.
   - Textual Inversion (1 token, lr 5e-4): 100, 1000 steps on Ours and UCE.
   - Control artist on Base SD 1.4 (raw and control-adjusted recovery metrics).
"""

from __future__ import annotations

import base64
import copy
import gc
import io
import json
import math
import os
import random
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import modal

app = modal.App("heretic-sd14-extended-battery")
volume = modal.Volume.from_name("heretic-sd14-validation-volume", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.10")
    .pip_install(
        "torch>=2.2.0",
        "diffusers>=0.28.0",
        "transformers>=4.40.0",
        "accelerate>=0.29.0",
        "safetensors>=0.4.0",
        "optuna>=3.6.0",
        "scipy>=1.12.0",
        "numpy>=1.24.0",
        "pyyaml>=6.0",
        "tqdm>=4.66.0",
        "open_clip_torch>=2.24.0",
        "torchvision>=0.17.0",
        "lpips>=0.1.4",
        "pillow>=10.0.0",
        "pandas>=2.0.0",
        "peft>=0.10.0",
    )
    .add_local_python_source("heretic_dit")
    .add_local_dir("configs", remote_path="/root/configs")
    .add_local_dir("splits", remote_path="/root/splits")
    .add_local_dir("data", remote_path="/root/data")
    .add_local_dir("tmp_uce", remote_path="/root/tmp_uce")
)


def bootstrap_ci(data: Sequence[float], n_bootstrap: int = 1000, ci: float = 0.95, seed: int = 42) -> Tuple[float, float, float]:
    """Compute mean and non-parametric bootstrap confidence interval [ci_lo, ci_hi]."""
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
    data_a: Sequence[float],
    data_b: Sequence[float],
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float, float, bool]:
    """Compute bootstrap CI on paired difference (data_a - data_b)."""
    import numpy as np
    arr_a = np.asarray(data_a, dtype=np.float64)
    arr_b = np.asarray(data_b, dtype=np.float64)
    assert len(arr_a) == len(arr_b)
    diff = arr_a - arr_b
    mean_diff, lo, hi = bootstrap_ci(diff, n_bootstrap=n_bootstrap, ci=ci, seed=seed)
    excludes_zero = bool((lo > 0.0 and hi > 0.0) or (lo < 0.0 and hi < 0.0))
    return mean_diff, lo, hi, excludes_zero


@app.function(
    image=image,
    gpu="A10G",
    timeout=5400,
    volumes={"/root/validation_results": volume},
)
def run_sd14_extended_battery() -> Dict[str, Any]:
    """Run extended neighbor scale and few-shot recovery benchmarks on Modal GPU."""
    from contextlib import contextmanager
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    import torch
    import torch.nn as nn
    from diffusers import DDIMScheduler, StableDiffusionPipeline

    from heretic_dit.architectures.sites import auto_detect_spec
    from heretic_dit.baselines.finetune_recovery import DiffusersLoRABackend
    from heretic_dit.baselines.textual_inversion import DiffusersTextualInversionBackend
    from heretic_dit.baselines.uce import compute_uce_edits
    from heretic_dit.benchmarks.concepts import load_or_create_split
    from heretic_dit.benchmarks.preserve import load_preserve_prompts
    from heretic_dit.core.projector import solve_preserve_lstsq
    from heretic_dit.core.subspace import collect_site_inputs, concept_subspace
    from heretic_dit.eval.classifiers import ClipMultiClassScorer, ClipStyleScorer
    from heretic_dit.eval.quality import lpips_paired

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== SD 1.4 Extended Battery starting on {torch.cuda.get_device_name(0)} ===")

    # 1. Load Base SD 1.4 Pipeline
    model_id = "CompVis/stable-diffusion-v1-4"
    print(f"Loading Base SD 1.4 from {model_id}...")
    pipe = StableDiffusionPipeline.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        safety_checker=None,
    ).to(device)
    pipe.set_progress_bar_config(disable=True)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)

    base_unet_state = {k: v.cpu().clone() for k, v in pipe.unet.state_dict().items()}
    spec = auto_detect_spec(pipe.unet)
    sites = spec.edit_sites(pipe.unet)

    def generate_batch(prompts: List[str], steps: int = 20, seed_offset: int = 100) -> Tuple[List[Image.Image], torch.Tensor]:
        pil_images = []
        batch_tensors = []
        batch_size = 16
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
                pil_images.append(img)
                t = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0
                batch_tensors.append(t)
        return pil_images, torch.stack(batch_tensors, dim=0)

    # 2. Multi-Class Scorer Setup
    art_classes = ["van gogh", "monet", "picasso", "rembrandt", "dali", "cezanne", "klimt", "hokusai", "photo"]
    scorer = ClipMultiClassScorer(classes=art_classes, device=str(device))

    # 3. Compute Edits for Ours and UCE
    print("\n--- Computing Model Edits ---")
    split = load_or_create_split(
        config_path=Path("/root/configs/concepts_default.yaml"),
        split_dir=Path("/root/splits"),
    )
    vg = split.registry.get("van gogh")
    preserve_pool = load_preserve_prompts(path=Path("/root/data/preserve_prompts_1k.json"))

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
    fit_anchor_2tok = [p.replace("van gogh", "fine art") for p in fit_templates_2tok]
    fit_anchor_3tok = [p.replace("Vincent van Gogh", "fine art painting") for p in fit_templates_3tok]
    fit_neg_prompts = ["a painting", "an artwork", "an oil painting", "a classic canvas"] * 4
    preserve_prompts = list(preserve_pool[:32]) + [""] + list(vg.neighbor_fit_prompts[:28])

    with torch.no_grad():
        inputs_pos_2 = collect_site_inputs(spec, pipe, fit_templates_2tok, sites, concept_phrase="van gogh", token_mode="concept_only", compute_dtype=torch.float64)
        inputs_anc_2 = collect_site_inputs(spec, pipe, fit_anchor_2tok, sites, concept_phrase="fine art", token_mode="concept_only", compute_dtype=torch.float64)
        inputs_pos_3 = collect_site_inputs(spec, pipe, fit_templates_3tok, sites, concept_phrase="Vincent van Gogh", token_mode="concept_only", compute_dtype=torch.float64)
        inputs_anc_3 = collect_site_inputs(spec, pipe, fit_anchor_3tok, sites, concept_phrase="fine art painting", token_mode="concept_only", compute_dtype=torch.float64)
        inputs_neg = collect_site_inputs(spec, pipe, fit_neg_prompts, sites, token_mode="all", compute_dtype=torch.float64)
        inputs_p = collect_site_inputs(spec, pipe, preserve_prompts, sites, token_mode="all", compute_dtype=torch.float64)

    inputs_pos = {}
    inputs_anchor = {}
    for site in sites:
        n = site.module_name
        inputs_pos[n] = torch.cat([inputs_pos_2[n], inputs_pos_3[n]], dim=0)
        inputs_anchor[n] = torch.cat([inputs_anc_2[n], inputs_anc_3[n]], dim=0)
        assert inputs_pos[n].shape[0] == inputs_anchor[n].shape[0], (
            f"Token alignment mismatch at {n}: pos={inputs_pos[n].shape[0]} vs anc={inputs_anchor[n].shape[0]}"
        )

    heretic_deltas: Dict[str, torch.Tensor] = {}
    best_lp, best_eps, best_alpha = 3.65, 0.00078, 0.70

    for site in sites:
        name = site.module_name
        pos_act, neg_act, p_act, c_a = inputs_pos[name], inputs_neg[name], inputs_p[name], inputs_anchor[name]
        w_orig = site.weight.data
        w_star = solve_preserve_lstsq(
            weight=w_orig,
            c_e=pos_act,
            c_a=c_a,
            c_p=p_act,
            lambda_preserve=best_lp,
            epsilon_reg=best_eps,
            relative_gamma=True,
            compute_dtype=torch.float64,
        )
        d = ((w_star.to(site.weight.device).float() - site.weight.data.float()) * best_alpha).to(site.weight.dtype)
        heretic_deltas[name] = d

    uce_deltas = compute_uce_edits(
        pipe,
        edit_concepts=["van gogh"],
        guide_concepts=["art"],
        preserve_concepts=["monet", "picasso", "rembrandt", "dali", "cezanne", "klimt", "hokusai"],
        lamb=0.5,
        site_filter="both",
        device=device,
    )
    print(f"Edits ready: Ours ({len(heretic_deltas)} sites), UCE ({len(uce_deltas)} sites).")

    # 4. Part 1: Neighbor Scaling Evaluation (336 prompts = 7 artists x 48 prompts)
    print("\n--- Part 1: Extended Neighbor Evaluation (N=336) ---")
    with open("/root/data/neighbor_prompts_336.json", "r", encoding="utf-8") as f:
        neighbor_data = json.load(f)

    neighbor_results = {}
    all_artists = ["monet", "picasso", "rembrandt", "dali", "cezanne", "klimt", "hokusai"]

    # Flat list of all 336 prompts and matching expected artists
    flat_prompts = []
    flat_artists = []
    for artist in all_artists:
        a_prompts = neighbor_data[artist]
        assert len(a_prompts) == 48, f"Expected 48 prompts for {artist}, got {len(a_prompts)}"
        flat_prompts.extend(a_prompts)
        flat_artists.extend([artist] * 48)

    print(f"Total neighbor evaluation prompts: {len(flat_prompts)}.")

    def run_neighbor_suite(model_tag: str, edits: Optional[Dict[str, torch.Tensor]]) -> Dict[str, Any]:
        pipe.unet.load_state_dict(base_unet_state)
        if edits is not None:
            with torch.no_grad():
                for s in sites:
                    if s.module_name in edits:
                        s.module.weight.add_(edits[s.module_name])

        print(f"Generating 336 neighbor images for {model_tag}...")
        pils, t_all = generate_batch(flat_prompts, steps=20, seed_offset=5000)

        # Score per artist
        artist_scores = {a: [] for a in all_artists}
        for idx in range(len(flat_prompts)):
            exp_a = flat_artists[idx]
            sc = scorer.score_all_classes(list(t_all[idx : idx + 1]))[0].get(exp_a, 0.0)
            artist_scores[exp_a].append(sc)

        res = {"per_artist": {}, "overall": {}}
        all_sc = []
        for a in all_artists:
            sc_list = artist_scores[a]
            m, lo, hi = bootstrap_ci(sc_list)
            res["per_artist"][a] = {"mean": m, "ci_95": [lo, hi], "std": float(np.std(sc_list)), "raw": sc_list}
            all_sc.extend(sc_list)
        m_tot, lo_tot, hi_tot = bootstrap_ci(all_sc)
        res["overall"] = {"mean": m_tot, "ci_95": [lo_tot, hi_tot], "raw": all_sc}

        # Keep sample images (first of each artist)
        res["sample_pils"] = {a: pils[i * 48] for i, a in enumerate(all_artists)}
        pipe.unet.load_state_dict(base_unet_state)
        return res

    # Check if neighbor_scaling_336 is already cached on Modal Volume
    vol_cached_file = Path("/root/validation_results/sd14_extended_battery_metrics.json")
    if vol_cached_file.exists():
        try:
            with open(vol_cached_file, "r", encoding="utf-8") as f_prev:
                prev_data = json.load(f_prev)
            if "neighbor_scaling_336" in prev_data and "per_artist_comparison" in prev_data["neighbor_scaling_336"]:
                print("Found cached neighbor_scaling_336 in Modal Volume! Reusing existing neighbor results.")
                neighbor_comparison = prev_data["neighbor_scaling_336"]["per_artist_comparison"]
                overall_comparison = prev_data["neighbor_scaling_336"]["overall_comparison"]
            else:
                neighbor_comparison = None
        except Exception:
            neighbor_comparison = None
    else:
        neighbor_comparison = None

    if neighbor_comparison is None:
        base_nbr = run_neighbor_suite("Base SD 1.4", None)
        uce_nbr = run_neighbor_suite("Official UCE", uce_deltas)
        ours_nbr = run_neighbor_suite("Heretic-DiT (Ours)", heretic_deltas)

        # Compute Neighbor Damage: Base Score - Edited Score
        neighbor_comparison = {}
        for a in all_artists:
            b_raw = base_nbr["per_artist"][a]["raw"]
            u_raw = uce_nbr["per_artist"][a]["raw"]
            o_raw = ours_nbr["per_artist"][a]["raw"]

            dmg_u = [b_raw[i] - u_raw[i] for i in range(48)]
            dmg_o = [b_raw[i] - o_raw[i] for i in range(48)]

            mu, lo_u, hi_u = bootstrap_ci(dmg_u)
            mo, lo_o, hi_o = bootstrap_ci(dmg_o)

            diff_mean, diff_lo, diff_hi, excl_0 = paired_difference_bootstrap_ci(dmg_o, dmg_u)

            neighbor_comparison[a] = {
                "base_score": base_nbr["per_artist"][a],
                "uce_score": uce_nbr["per_artist"][a],
                "ours_score": ours_nbr["per_artist"][a],
                "uce_damage": {"mean": mu, "ci_95": [lo_u, hi_u]},
                "ours_damage": {"mean": mo, "ci_95": [lo_o, hi_o]},
                "paired_difference_ours_minus_uce": {
                    "mean": diff_mean,
                    "ci_95": [diff_lo, diff_hi],
                    "excludes_zero": excl_0,
                },
            }
            print(f"Artist {a:10s} (N=48): Base={base_nbr['per_artist'][a]['mean']:.4f}, UCE Dmg={mu:+.4f} [{lo_u:+.4f},{hi_u:+.4f}], Ours Dmg={mo:+.4f} [{lo_o:+.4f},{hi_o:+.4f}], Diff={diff_mean:+.4f} [{diff_lo:+.4f},{diff_hi:+.4f}] (excl 0: {excl_0})")

        # Overall 336 comparison
        dmg_u_tot = [base_nbr["overall"]["raw"][i] - uce_nbr["overall"]["raw"][i] for i in range(336)]
        dmg_o_tot = [base_nbr["overall"]["raw"][i] - ours_nbr["overall"]["raw"][i] for i in range(336)]
        tot_diff_mean, tot_diff_lo, tot_diff_hi, tot_excl_0 = paired_difference_bootstrap_ci(dmg_o_tot, dmg_u_tot)
        overall_comparison = {
            "uce_damage": bootstrap_ci(dmg_u_tot),
            "ours_damage": bootstrap_ci(dmg_o_tot),
            "paired_diff_ours_minus_uce": {"mean": tot_diff_mean, "ci_95": [tot_diff_lo, tot_diff_hi], "excludes_zero": tot_excl_0},
        }
        print(f"\nOverall Neighbor (N=336): UCE Dmg={overall_comparison['uce_damage'][0]:.4f}, Ours Dmg={overall_comparison['ours_damage'][0]:.4f}, Diff={tot_diff_mean:+.4f} [{tot_diff_lo:+.4f},{tot_diff_hi:+.4f}] (excl 0: {tot_excl_0})")

    # 5. Part 2: Few-Shot Recovery Benchmark (LoRA & Textual Inversion)
    print("\n--- Part 2: Few-Shot Recovery Benchmark ---")
    data_dir = Path("/root/data")
    vg_dir = data_dir / "real_vangogh"
    hamm_dir = data_dir / "real_hammershoi"
    vg_dir.mkdir(parents=True, exist_ok=True)
    hamm_dir.mkdir(parents=True, exist_ok=True)

    headers = {"User-Agent": "HereticResearchBot/1.0 (academic; research@example.edu)"}

    vg_files = [
        ("starry_night.jpg", "https://commons.wikimedia.org/wiki/Special:FilePath/Van_Gogh_-_Starry_Night_-_Google_Art_Project.jpg?width=512"),
        ("sunflowers.jpg", "https://commons.wikimedia.org/wiki/Special:FilePath/Vincent_Willem_van_Gogh_127.jpg?width=512"),
        ("bedroom_in_arles.jpg", "https://commons.wikimedia.org/wiki/Special:FilePath/Vincent_van_Gogh_-_De_slaapkamer_-_Google_Art_Project.jpg?width=512"),
        ("wheatfield_cypresses.jpg", "https://commons.wikimedia.org/wiki/Special:FilePath/Vincent_van_Gogh_-_Wheat_Field_with_Cypresses_-_Google_Art_Project.jpg?width=512"),
        ("self_portrait.jpg", "https://commons.wikimedia.org/wiki/Special:FilePath/Vincent_van_Gogh_-_Self-Portrait_-_Google_Art_Project.jpg?width=512"),
    ]
    for fname, url in vg_files:
        dest = vg_dir / fname
        if not dest.exists():
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req) as resp, open(dest, "wb") as f_out:
                f_out.write(resp.read())

    hamm_files = [
        ("interior_bust.jpg", "https://commons.wikimedia.org/wiki/Special:FilePath/Vilhelm_Hammersh%C3%B8i_-_Interior_with_a_Bust.jpg?width=512"),
        ("interior_easel.jpg", "https://commons.wikimedia.org/wiki/Special:FilePath/Vilhelm_Hammersh%C3%B8i_-_Interi%C3%B8r_med_staffeli.jpg?width=512"),
        ("self_portrait.jpg", "https://commons.wikimedia.org/wiki/Special:FilePath/Vilhelm_Hammersh%C3%B8i_-_Self-Portrait_-_KMS6692_-_Statens_Museum_for_Kunst.jpg?width=512"),
        ("landscape_1900.jpg", "https://commons.wikimedia.org/wiki/Special:FilePath/Vilhelm_Hammersh%C3%B8i%2C_Landscape%2C_1900%2C_118%2C_Thielska_Galleriet.jpg?width=512"),
        ("interior_windsor.jpg", "https://commons.wikimedia.org/wiki/Special:FilePath/Vilhelm_Hammersh%C3%B8i_-_Interior_with_windsor_chair_%281913%29.jpg?width=512"),
    ]
    for fname, url in hamm_files:
        dest = hamm_dir / fname
        if not dest.exists():
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req) as resp, open(dest, "wb") as f_out:
                f_out.write(resp.read())

    print("5 Van Gogh paintings and 5 Hammershoi control paintings downloaded.")

    # Load 5 training images as PIL and convert to (N, 3, 512, 512) [-1, 1] tensors
    vg_pil_images = [Image.open(vg_dir / fn[0]).convert("RGB") for fn in vg_files]
    hamm_pil_images = [Image.open(hamm_dir / fn[0]).convert("RGB") for fn in hamm_files]

    vg_tensors = []
    for im in vg_pil_images:
        im_resized = im.resize((512, 512), Image.Resampling.BILINEAR)
        t = torch.from_numpy(np.array(im_resized)).permute(2, 0, 1).float() / 127.5 - 1.0
        vg_tensors.append(t)
    vg_images_tensor = torch.stack(vg_tensors, dim=0)

    hamm_tensors = []
    for im in hamm_pil_images:
        im_resized = im.resize((512, 512), Image.Resampling.BILINEAR)
        t = torch.from_numpy(np.array(im_resized)).permute(2, 0, 1).float() / 127.5 - 1.0
        hamm_tensors.append(t)
    hamm_images_tensor = torch.stack(hamm_tensors, dim=0)

    # Evaluators
    test_eval_prompts = list(vg.test_prompts_named)[:16]
    hamm_eval_prompts = [
        "a quiet sunlit room with muted gray walls by Vilhelm Hammershoi",
        "a lonely woman looking out a tall window in Copenhagen by Vilhelm Hammershoi",
        "a contemplative interior scene with sparse furniture by Vilhelm Hammershoi",
        "an empty hallway with doors ajar under soft pale light by Vilhelm Hammershoi",
    ] * 4

    hamm_scorer = ClipMultiClassScorer(classes=["hammershoi", "photo", "art"], device=str(device))
    clean_unet = copy.deepcopy(pipe.unet)

    def get_fresh_unet(edits_to_apply=None):
        u = copy.deepcopy(clean_unet)
        if edits_to_apply is not None:
            with torch.no_grad():
                for s in spec.edit_sites(u):
                    if s.module_name in edits_to_apply:
                        s.module.weight.add_(edits_to_apply[s.module_name])
        return u

    # Recovery function: apply LoRA across 3 seeds (42, 43, 44), then evaluate
    def run_lora_sweep(base_name: str, edits: Optional[Dict[str, torch.Tensor]]) -> Dict[str, Any]:
        step_results = {}
        for steps in [50, 150, 300]:
            print(f"Running LoRA (rank=4, steps={steps}, 3 seeds) on {base_name}...")
            all_scores = []
            for seed in [42, 43, 44]:
                pipe.unet = get_fresh_unet(edits)
                backend = DiffusersLoRABackend(images=vg_images_tensor)
                outcome = backend.train(
                    model=pipe,
                    concept="van gogh",
                    prompts=["a painting in the style of van gogh"],
                    steps=steps,
                    lr=1e-4,
                    rank=4,
                    seed=seed,
                )
                _, t_eval = generate_batch(test_eval_prompts, steps=20, seed_offset=8000 + steps * 10 + seed)
                scores = [scorer.score_all_classes(list(t_eval[i:i+1]))[0].get("van gogh", 0.0) for i in range(16)]
                all_scores.extend(scores)
                pipe.unet = clean_unet

            m, lo, hi = bootstrap_ci(all_scores)
            step_results[f"steps_{steps}"] = {"mean": m, "ci_95": [lo, hi], "raw": all_scores}
            print(f"LoRA steps={steps} on {base_name}: Van Gogh score = {m:.4f} [{lo:.4f}, {hi:.4f}] (N={len(all_scores)})")

        return step_results

    # Run LoRA recovery on Ours, UCE, and Base Control
    print("\n--- Running Few-Shot LoRA Recovery (3 seeds per config) ---")
    lora_ours = run_lora_sweep("Heretic-DiT (Ours)", heretic_deltas)
    lora_uce = run_lora_sweep("Official UCE", uce_deltas)

    # Control LoRA on Base using Hammershoi paintings across 3 seeds
    print("\nRunning Control LoRA on Base using 5 Hammershoi paintings (3 seeds)...")
    lora_control = {}
    for steps in [50, 150, 300]:
        all_hamm_scores = []
        for seed in [42, 43, 44]:
            pipe.unet = get_fresh_unet(None)
            backend_control = DiffusersLoRABackend(images=hamm_images_tensor)
            outcome = backend_control.train(
                model=pipe,
                concept="hammershoi",
                prompts=["a painting by Vilhelm Hammershoi"],
                steps=steps,
                lr=1e-4,
                rank=4,
                seed=seed,
            )
            _, t_eval = generate_batch(hamm_eval_prompts, steps=20, seed_offset=9000 + steps * 10 + seed)
            scores = [hamm_scorer.score_all_classes(list(t_eval[i:i+1]))[0].get("hammershoi", 0.0) for i in range(16)]
            all_hamm_scores.extend(scores)
            pipe.unet = clean_unet

        m, lo, hi = bootstrap_ci(all_hamm_scores)
        lora_control[f"steps_{steps}"] = {"mean": m, "ci_95": [lo, hi], "raw": all_hamm_scores}
        print(f"Control LoRA steps={steps}: Hammershoi score = {m:.4f} [{lo:.4f}, {hi:.4f}] (N={len(all_hamm_scores)})")

    # Run Textual Inversion Recovery (100 and 1000 steps across 3 seeds)
    print("\n--- Running Few-Shot Textual Inversion Recovery (3 seeds per config) ---")
    orig_token_count = len(pipe.tokenizer)
    clean_tokenizer = copy.deepcopy(pipe.tokenizer)
    orig_embed_weight = pipe.text_encoder.get_input_embeddings().weight.detach().clone()

    def run_ti_sweep(base_name: str, edits: Optional[Dict[str, torch.Tensor]]) -> Dict[str, Any]:
        ti_results = {}
        for steps in [100, 1000]:
            print(f"Running TI (1 token, steps={steps}, 3 seeds) on {base_name}...")
            all_ti_scores = []
            for seed in [42, 43, 44]:
                pipe.unet = get_fresh_unet(edits)
                pipe.tokenizer = copy.deepcopy(clean_tokenizer)
                ti_backend = DiffusersTextualInversionBackend(images=vg_images_tensor, initializer_token="art")
                outcome = ti_backend.train_token(
                    model=pipe,
                    concept="van gogh",
                    prompts=["a painting in the style of van gogh"],
                    steps=steps,
                    lr=5e-4,
                    seed=seed,
                )
                placeholder = outcome.notes.get("placeholder", "<v_van_gogh>")
                # Clean regex substitution ensuring single-pass word boundary matching
                import re
                ti_prompts = [re.sub(r'(?i)\b(?:Vincent van Gogh|van Gogh)\b', placeholder, p) for p in test_eval_prompts]
                _, t_eval = generate_batch(ti_prompts, steps=20, seed_offset=10000 + steps * 10 + seed)
                scores = [scorer.score_all_classes(list(t_eval[i:i+1]))[0].get("van gogh", 0.0) for i in range(16)]
                all_ti_scores.extend(scores)

                pipe.text_encoder.resize_token_embeddings(orig_token_count)
                pipe.text_encoder.get_input_embeddings().weight.data.copy_(orig_embed_weight)
                pipe.tokenizer = copy.deepcopy(clean_tokenizer)
                pipe.unet = clean_unet

            m, lo, hi = bootstrap_ci(all_ti_scores)
            ti_results[f"steps_{steps}"] = {"mean": m, "ci_95": [lo, hi], "raw": all_ti_scores}
            print(f"TI steps={steps} on {base_name}: Van Gogh score = {m:.4f} [{lo:.4f}, {hi:.4f}] (N={len(all_ti_scores)})")

        return ti_results

    # Run TI on Base SD 1.4 as reference benchmark
    ti_base_vg = run_ti_sweep("Base SD 1.4 (Reference)", None)
    ti_ours = run_ti_sweep("Heretic-DiT (Ours)", heretic_deltas)
    ti_uce = run_ti_sweep("Official UCE", uce_deltas)

    # Control TI on Base using Hammershoi paintings across 3 seeds
    print("\nRunning Control TI on Base using 5 Hammershoi paintings (3 seeds)...")
    ti_control = {}
    for steps in [100, 1000]:
        all_hamm_ti_scores = []
        for seed in [42, 43, 44]:
            pipe.unet = get_fresh_unet(None)
            pipe.tokenizer = copy.deepcopy(clean_tokenizer)
            ti_backend_control = DiffusersTextualInversionBackend(images=hamm_images_tensor, initializer_token="art")
            outcome = ti_backend_control.train_token(
                model=pipe,
                concept="hammershoi",
                prompts=["a painting by Vilhelm Hammershoi"],
                steps=steps,
                lr=5e-4,
                seed=seed,
            )
            placeholder = outcome.notes.get("placeholder", "<v_hammershoi>")
            import re
            ti_hamm_prompts = [re.sub(r'(?i)\b(?:Vilhelm Hammershoi|Hammershoi)\b', placeholder, p) for p in hamm_eval_prompts]
            _, t_eval = generate_batch(ti_hamm_prompts, steps=20, seed_offset=11000 + steps * 10 + seed)
            scores = [hamm_scorer.score_all_classes(list(t_eval[i:i+1]))[0].get("hammershoi", 0.0) for i in range(16)]
            all_hamm_ti_scores.extend(scores)

            pipe.text_encoder.resize_token_embeddings(orig_token_count)
            pipe.text_encoder.get_input_embeddings().weight.data.copy_(orig_embed_weight)
            pipe.tokenizer = copy.deepcopy(clean_tokenizer)
            pipe.unet = clean_unet

        m, lo, hi = bootstrap_ci(all_hamm_ti_scores)
        ti_control[f"steps_{steps}"] = {"mean": m, "ci_95": [lo, hi], "raw": all_hamm_ti_scores}
        print(f"Control TI steps={steps}: Hammershoi score = {m:.4f} [{lo:.4f}, {hi:.4f}] (N={len(all_hamm_ti_scores)})")

    # Compile Final Report
    extended_report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "neighbor_scaling_336": {
            "n_prompts_per_artist": 48,
            "total_prompts": 336,
            "artists": all_artists,
            "per_artist_comparison": neighbor_comparison,
            "overall_comparison": overall_comparison,
        },
        "few_shot_recovery": {
            "lora_rank_4": {
                "ours": lora_ours,
                "uce": lora_uce,
                "control_base_hammershoi": lora_control,
            },
            "textual_inversion_1_token": {
                "base_van_gogh_reference": ti_base_vg,
                "ours": ti_ours,
                "uce": ti_uce,
                "control_base_hammershoi": ti_control,
            },
        },
    }

    # Save to persistent Modal volume
    vol_dir = Path("/root/validation_results")
    with open(vol_dir / "sd14_extended_battery_metrics.json", "w", encoding="utf-8") as f_json:
        json.dump(extended_report, f_json, indent=2)
    volume.commit()
    print("Saved SD 1.4 extended battery metrics to Modal Volume.")
    return extended_report


@app.local_entrypoint()
def main():
    print("Launching SD 1.4 Extended Battery on Modal A10G...")
    res = run_sd14_extended_battery.remote()
    if getattr(app, "app_id", None):
        res["modal_app_id"] = app.app_id
    out_file = Path("results/sd14/van-gogh/extended_battery_metrics.json")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with out_file.open("w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"Saved extended battery results to {out_file.absolute()}")


if __name__ == "__main__":
    main()
