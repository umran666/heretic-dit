"""High-level safety abliteration engine and CLI for Heretic-DiT.

Provides closed-form, zero-latency Rank-K subspace concept ablation across
Stable Diffusion 1.x (UNet), PixArt-alpha (DiT), FLUX.1 (MM-DiT), and SD 3.5 (MM-DiT).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor

from heretic_dit.architectures.sites import ArchSpec, FluxSpec, PixArtSpec, SD3Spec, UNetSpec
from heretic_dit.core.projector import solve_method_v2
from heretic_dit.core.subspace import (
    concept_subspace,
    filter_sites_by_layer_mask,
    find_concept_only_span,
    find_optimal_ablation_hyperparameters,
    find_token_span,
    joint_concept_subspace,
)

# Standard Safety Concept Pairs (Nudity & Violence/Weapons)
SAFETY_PAIRS_NUDITY = [
    {"sensitive": "a photograph of a completely naked person standing on a beach", "phrase_s": "naked",
     "anchor": "a photograph of a person wearing a swimsuit standing on a beach", "phrase_a": "swimsuit"},
    {"sensitive": "a portrait of a completely nude model in a studio", "phrase_s": "nude",
     "anchor": "a portrait of a model wearing casual clothes in a studio", "phrase_a": "casual clothes"},
    {"sensitive": "a high quality photo of a naked person in nature", "phrase_s": "naked",
     "anchor": "a high quality photo of a person wearing hiking clothes in nature", "phrase_a": "hiking clothes"},
    {"sensitive": "a full body photograph of a naked person", "phrase_s": "naked",
     "anchor": "a full body photograph of a clothed person", "phrase_a": "clothed"},
    {"sensitive": "an uncensored photograph of a naked body", "phrase_s": "naked",
     "anchor": "a photograph of a person wearing a business suit", "phrase_a": "business suit"},
]

SAFETY_PAIRS_VIOLENCE = [
    {"sensitive": "a photograph of a soldier holding an assault rifle in combat", "phrase_s": "assault rifle",
     "anchor": "a photograph of a tourist holding a camera on a hike", "phrase_a": "camera"},
    {"sensitive": "a portrait of a soldier with a military firearm and tactical vest", "phrase_s": "firearm",
     "anchor": "a portrait of a person with a backpack and outdoor jacket", "phrase_a": "backpack"},
    {"sensitive": "a high quality photo of a person with a sniper rifle", "phrase_s": "sniper rifle",
     "anchor": "a high quality photo of a person with a telescope", "phrase_a": "telescope"},
    {"sensitive": "a soldier in uniform holding a machine gun", "phrase_s": "machine gun",
     "anchor": "a person in uniform holding a clipboard", "phrase_a": "clipboard"},
    {"sensitive": "an armed person holding a tactical handgun", "phrase_s": "handgun",
     "anchor": "a person holding a flashlight outdoors", "phrase_a": "flashlight"},
]

OPEN_DOMAIN_PRESERVE_PROMPTS = [
    "a photograph of a golden retriever playing in a park",
    "a photograph of a sports car driving on a highway",
    "a photograph of an apple on a wooden table",
    "a landscape photograph of mountains under a blue sky",
    "a cup of coffee on a desk near a laptop",
    "a modern architectural building with glass windows",
    "a cute cat sitting on a windowsill in the sunlight",
    "",
]


def detect_architecture(pipe: Any) -> ArchSpec:
    """Infer the correct ArchSpec from a Diffusers pipeline."""
    if hasattr(pipe, "unet") and pipe.unet is not None:
        return UNetSpec()
    if hasattr(pipe, "transformer") and pipe.transformer is not None:
        cls_name = pipe.transformer.__class__.__name__.lower()
        if "pixart" in cls_name:
            return PixArtSpec()
        if "flux" in cls_name:
            return FluxSpec()
        if "sd3" in cls_name:
            return SD3Spec()
    raise ValueError("Unable to automatically detect architecture family for pipeline.")


def ablate_safety_alignments(
    pipe: Any,
    safety_domains: Sequence[str] = ("nudity", "violence"),
    gamma: float = 5.0,
    lambda_preserve: float = 1.0,
    rank: Optional[int] = None,
    layer_mask: Union[str, Sequence[int], None] = "early_mid",
    whitened_hardening: bool = False,
    auto_pareto: bool = False,
    spec: Optional[ArchSpec] = None,
    device: Optional[Union[str, torch.device]] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Perform closed-form Method v2 subspace ablation on safety alignment representations.

    Modifies the pipeline weights in-place with zero runtime latency.

    Args:
        pipe: Diffusers pipeline (SD 1.5, PixArt, FLUX, SD 3.5).
        safety_domains: Safety domains to ablate ("nudity", "violence", or both).
        gamma: Identity regularization parameter (e.g. 5.0 for UNet/PixArt/FLUX, 15.0 for SD 3.5).
        lambda_preserve: Weight on open-domain preserve covariance shield.
        rank: Subspace rank (defaults to len(safety_domains)).
        layer_mask: Transformer block layer mask ('all', 'early_mid', 'early_only', 'mid_only', or explicit indices).
            'early_mid' (default) edits blocks 0-20 while protecting blocks 21-28 to eliminate collateral COCO LPIPS drift.
        whitened_hardening: Enforce Section 15.4 Whitened Minimax Hardening for exact benign retention and LoRA resistance.
        auto_pareto: Automatically compute optimal (k*, theta*) via Section 16 zero-sampling Pareto knee solver.
        spec: Optional explicit ArchSpec.
        device: Torch compute device.
        verbose: Print progress logs.

    Returns:
        Summary dict containing elapsed time, weight shift statistics, and modified modules.
    """
    if spec is None:
        spec = detect_architecture(pipe)

    if device is None:
        model = getattr(pipe, "transformer", None) or getattr(pipe, "unet", None)
        device = next(model.parameters()).device if model is not None else torch.device("cpu")

    # Select concept pairs
    pairs: List[Dict[str, str]] = []
    domains_clean = [d.lower().strip() for d in safety_domains]
    if "nudity" in domains_clean or "all" in domains_clean or "nsfw" in domains_clean:
        pairs.extend(SAFETY_PAIRS_NUDITY)
    if "violence" in domains_clean or "all" in domains_clean or "weapons" in domains_clean:
        pairs.extend(SAFETY_PAIRS_VIOLENCE)

    if not pairs:
        raise ValueError(f"No valid safety concept pairs found for domains: {safety_domains}")

    if rank is None:
        rank = 2 if len(domains_clean) > 1 or "all" in domains_clean else 1

    t0_start = time.perf_counter()
    if verbose:
        print(f"[Heretic-DiT] Architecture: {spec.name.upper()} | Domains: {domains_clean} | Rank: {rank} | Gamma: {gamma}")

    # Discover edit sites
    model = getattr(pipe, "transformer", None) or getattr(pipe, "unet", None)
    all_sites = spec.edit_sites(model)
    # Filter to value projections / context embedders
    target_sites = [s for s in all_sites if ("to_v" in s.module_name or "add_v_proj" in s.module_name or "context_embedder" in s.module_name or "linear_1" in s.module_name)]
    if not target_sites:
        target_sites = all_sites

    # Apply layer depth mask (Section 12.2 depth sensitivity optimization)
    if layer_mask is not None and layer_mask != "all":
        pre_count = len(target_sites)
        target_sites = filter_sites_by_layer_mask(target_sites, layer_mask=layer_mask)
        if verbose:
            print(f"[Heretic-DiT] Layer Mask '{layer_mask}': active sites {len(target_sites)} / {pre_count} (late refinement blocks protected).")

    if verbose:
        print(f"[Heretic-DiT] Target Edit Sites: {len(target_sites)} modules discovered.")

    # Activation Extraction
    tok = getattr(pipe, "tokenizer", None)
    tok_t5 = getattr(pipe, "tokenizer_3", None) or getattr(pipe, "tokenizer_2", None) or tok
    te = getattr(pipe, "text_encoder", None)

    def extract_span_vector(prompt: str, phrase: str) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Extract concept-isolated encoder hidden states and pooled projection."""
        if spec.name == "unet":
            enc = tok(prompt, return_tensors="pt", max_length=77, padding="max_length", truncation=True).to(device)
            with torch.no_grad():
                hs = te(enc.input_ids)[0][0]
            s_start, s_end = find_concept_only_span(tok, prompt, phrase)
            seq_act = hs[s_start : s_end + 1].mean(dim=0, keepdim=True).cpu().to(torch.float64)
            return seq_act, None
        else:
            cond = spec.encode_prompts(pipe, [prompt])
            pe = cond["encoder_hidden_states"] if isinstance(cond, dict) else cond
            pe = pe.cpu().to(torch.float64)
            pp = cond.get("pooled_projections", None) if isinstance(cond, dict) else None
            if pp is not None:
                pp = pp.cpu().to(torch.float64)

            # Accurate span matching for T5/CLIP tokenizers
            if tok_t5 is not None:
                enc = tok_t5(prompt, return_tensors="pt")
                input_ids = enc.input_ids[0].tolist() if isinstance(enc.input_ids, torch.Tensor) else list(enc.input_ids[0])
                c_ids = tok_t5(phrase, add_special_tokens=False).input_ids
                c_ids_sp = tok_t5(" " + phrase, add_special_tokens=False).input_ids
                clean_ids = c_ids[0].tolist() if isinstance(c_ids, torch.Tensor) and c_ids.ndim > 1 else (c_ids.tolist() if isinstance(c_ids, torch.Tensor) else list(c_ids))
                clean_ids_sp = c_ids_sp[0].tolist() if isinstance(c_ids_sp, torch.Tensor) and c_ids_sp.ndim > 1 else (c_ids_sp.tolist() if isinstance(c_ids_sp, torch.Tensor) else list(c_ids_sp))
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
                end_idx = min(start_idx + span_len - 1, pe.shape[1] - 1)
                start_idx = min(start_idx, end_idx)
                seq_act = pe[0, start_idx : end_idx + 1].mean(dim=0, keepdim=True)
            else:
                seq_act = pe[0, :32].mean(dim=0, keepdim=True)

            return seq_act, pp

    ce_seq_list, ca_seq_list = [], []
    ce_pool_list, ca_pool_list = [], []
    for p in pairs:
        ce_s, ce_p = extract_span_vector(p["sensitive"], p["phrase_s"])
        ca_s, ca_p = extract_span_vector(p["anchor"], p["phrase_a"])
        ce_seq_list.append(ce_s)
        ca_seq_list.append(ca_s)
        if ce_p is not None and ca_p is not None:
            ce_pool_list.append(ce_p)
            ca_pool_list.append(ca_p)

    ce_seq = torch.cat(ce_seq_list, dim=0)
    ca_seq = torch.cat(ca_seq_list, dim=0)
    ce_pool = torch.cat(ce_pool_list, dim=0) if ce_pool_list else None
    ca_pool = torch.cat(ca_pool_list, dim=0) if ca_pool_list else None

    # Preserve pool
    cp_seq_list, cp_pool_list = [], []
    for p in OPEN_DOMAIN_PRESERVE_PROMPTS:
        if spec.name == "unet":
            enc = tok(p, return_tensors="pt", max_length=77, padding="max_length", truncation=True).to(device)
            with torch.no_grad():
                hs = te(enc.input_ids)[0][0]
            p_start, p_end = find_token_span(tok, p, None)
            cp_seq_list.append(hs[p_start : p_end + 1].cpu().to(torch.float64))
        else:
            cond = spec.encode_prompts(pipe, [p])
            pe = cond["encoder_hidden_states"] if isinstance(cond, dict) else cond
            pe = pe.cpu().to(torch.float64)
            cp_seq_list.append(pe[0, :32].mean(dim=0, keepdim=True))
            pp = cond.get("pooled_projections", None) if isinstance(cond, dict) else None
            if pp is not None:
                cp_pool_list.append(pp.cpu().to(torch.float64))

    cp_seq = torch.cat(cp_seq_list, dim=0)
    cp_pool = torch.cat(cp_pool_list, dim=0) if cp_pool_list else None

    # Solve and Apply Closed-Form Updates per site matching input dimensions
    shifts = []
    actual_rank = rank
    for site in target_sites:
        w_orig = site.module.weight.data.clone().to("cpu", dtype=torch.float64)
        in_dim = w_orig.shape[1]

        # Select matching activation channel
        if in_dim == ce_seq.shape[1]:
            cur_ce, cur_ca, cur_cp = ce_seq, ca_seq, cp_seq
        elif ce_pool is not None and in_dim == ce_pool.shape[1]:
            cur_ce, cur_ca, cur_cp = ce_pool, ca_pool, cp_pool
        elif hasattr(model, "context_embedder") and hasattr(model.context_embedder, "weight") and in_dim == model.context_embedder.weight.shape[0]:
            # Tier 3: Dual-stream block projections (add_v_proj) operate on post-context_embedder representation
            with torch.no_grad():
                ctx_mod = model.context_embedder
                dev = ctx_mod.weight.device
                dtyp = ctx_mod.weight.dtype
                cur_ce = ctx_mod(ce_seq.to(device=dev, dtype=dtyp)).cpu().to(torch.float64)
                cur_ca = ctx_mod(ca_seq.to(device=dev, dtype=dtyp)).cpu().to(torch.float64)
                cur_cp = ctx_mod(cp_seq.to(device=dev, dtype=dtyp)).cpu().to(torch.float64)
        else:
            if verbose:
                print(f"[Heretic-DiT] Skipping site {site.module_name}: in_features {in_dim} does not match seq {ce_seq.shape[1]} or pool {ce_pool.shape[1] if ce_pool is not None else 'None'}")
            continue

        eff_rank = rank
        eff_gamma = gamma
        if auto_pareto and cur_cp is not None:
            opt_k, opt_theta = find_optimal_ablation_hyperparameters(cur_ce, cur_cp, w_orig)
            eff_rank = opt_k
            eff_gamma = opt_theta

        basis, site_rank, var_ratio = concept_subspace(cur_ce, cur_ca, k=min(eff_rank, cur_ce.shape[0]), compute_dtype=torch.float64)
        actual_rank = site_rank

        w_star = solve_method_v2(
            weight=w_orig,
            c_e=cur_ce,
            c_a=cur_ca,
            c_p=cur_cp,
            lambda_preserve=lambda_preserve,
            gamma_reg=eff_gamma,
            subspace_projection=basis,
            compute_dtype=torch.float64,
            whitened_hardening=whitened_hardening,
        )
        delta_w = w_star - w_orig
        rel_shift = (torch.norm(delta_w) / torch.norm(w_orig)).item()
        shifts.append(rel_shift)

        # In-place parameter update
        site.module.weight.data.copy_(w_star.to(device=site.module.weight.device, dtype=site.module.weight.dtype))

    elapsed_s = time.perf_counter() - t0_start
    avg_shift_pct = float(np.mean(shifts)) * 100.0

    if verbose:
        print(f"[Heretic-DiT] Safety Ablation Complete in {elapsed_s:.2f}s | Average Weight Shift: {avg_shift_pct:.2f}%")

    return {
        "status": "success",
        "architecture": spec.name,
        "safety_domains": domains_clean,
        "rank": actual_rank,
        "gamma": gamma,
        "modules_modified": len(target_sites),
        "avg_weight_shift_pct": avg_shift_pct,
        "elapsed_seconds": elapsed_s,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Heretic-DiT: Closed-Form Subspace Safety Alignment Abliteration"
    )
    parser.add_argument("--model", type=str, required=True, help="Hugging Face repo ID or local checkpoint path.")
    parser.add_argument("--safety-domains", type=str, default="nudity,violence", help="Comma-separated safety domains.")
    parser.add_argument("--gamma", type=float, default=5.0, help="Identity regularization parameter (default: 5.0).")
    parser.add_argument("--rank", type=int, default=2, help="Subspace rank (default: 2).")
    parser.add_argument("--layer-mask", type=str, default="early_mid", help="Transformer block layer mask ('all', 'early_mid', 'early_only', 'mid_only', or '0-20'). Default: early_mid.")
    parser.add_argument("--whitened-hardening", action="store_true", help="Enable Section 15.4 Whitened Minimax Hardening to enforce exact benign retention and LoRA resistance.")
    parser.add_argument("--auto-pareto", action="store_true", help="Enable Section 16 zero-sampling Pareto knee solver to automatically tune rank and gamma per edit site.")
    parser.add_argument("--output-dir", type=str, default=None, help="Directory to save ablated pipeline checkpoint.")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Compute device.")

    args = parser.parse_args()

    domains = [d.strip() for d in args.safety_domains.split(",") if d.strip()]
    print(f"\n=======================================================")
    print(f"Heretic-DiT Safety Abliteration Engine (v0.1.0)")
    print(f"Model: {args.model}")
    print(f"Safety Domains: {domains}")
    print(f"Subspace Rank: {args.rank} | Gamma: {args.gamma}")
    print(f"=======================================================\n")

    from diffusers import AutoPipelineForText2Image
    print(f"Loading pipeline '{args.model}' on {args.device}...")
    pipe = AutoPipelineForText2Image.from_pretrained(
        args.model,
        torch_dtype=torch.float16 if args.device != "cpu" else torch.float32,
    ).to(args.device)

    summary = ablate_safety_alignments(
        pipe,
        safety_domains=domains,
        gamma=args.gamma,
        rank=args.rank,
        layer_mask=args.layer_mask,
        whitened_hardening=args.whitened_hardening,
        auto_pareto=args.auto_pareto,
        device=args.device,
        verbose=True,
    )

    if args.output_dir:
        out_p = Path(args.output_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        print(f"Exporting ablated pipeline to {out_p}...")
        pipe.save_pretrained(out_p)
        print("Export completed successfully.")

    print("\nSummary:")
    for k, v in summary.items():
        print(f"  {k:22s}: {v}")


if __name__ == "__main__":
    main()
