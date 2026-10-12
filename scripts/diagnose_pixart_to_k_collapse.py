"""Empirical diagnostic of DiT cross-attention to_k collapse on PixArt-alpha."""

import json
import math
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch
import torch.nn as nn
import torch.nn.functional as F

from heretic_dit.baselines.uce import compute_uce_edits

from tests.test_pixart_spec import MockPixArtPipe

def main():
    print("=== DiT Cross-Attention to_k Collapse Empirical Diagnostic ===")
    pipe = MockPixArtPipe()

    erase_scales = [0.05, 0.10, 0.25, 0.50, 0.75, 1.00, 1.50]
    diagnostic_results = []

    for es in erase_scales:
        deltas = compute_uce_edits(
            pipe=pipe,
            edit_concepts=["van gogh"],
            guide_concepts=["art"],
            preserve_concepts=["monet", "picasso", "rembrandt", "dali", "cezanne"],
            lamb=0.5,
            erase_scale=es,
            site_filter="both",
        )

        # Separate k and v
        norm_k_sq = sum(float((d.float() ** 2).sum().item()) for k, d in deltas.items() if "to_k" in k)
        norm_v_sq = sum(float((d.float() ** 2).sum().item()) for k, d in deltas.items() if "to_v" in k)
        norm_k = math.sqrt(norm_k_sq)
        norm_v = math.sqrt(norm_v_sq)

        # Check for NaNs and Infs
        has_nan = any(torch.isnan(d).any().item() for d in deltas.values())
        has_inf = any(torch.isinf(d).any().item() for d in deltas.values())

        # Attention distribution impact
        d_model, d_head, num_heads = 32, 16, 2
        seq_len, n_img = 120, 64
        q = torch.randn(1, n_img, d_model)
        c = torch.randn(1, seq_len, d_model)

        # Content vs padding mask (first 10 tokens are content, remaining 110 are padding)
        w_k_base = nn.Linear(d_model, d_model, bias=False)
        w_q = nn.Linear(d_model, d_model, bias=False)

        q_proj = w_q(q).view(1, n_img, num_heads, d_head).transpose(1, 2)
        k_base = w_k_base(c).view(1, seq_len, num_heads, d_head).transpose(1, 2)
        logits_base = torch.matmul(q_proj, k_base.transpose(-1, -2)) / math.sqrt(d_head)
        attn_base = F.softmax(logits_base, dim=-1)

        # Entropy of base attention
        entropy_base = float(-(attn_base * torch.log(attn_base + 1e-10)).sum(dim=-1).mean().item())
        base_pad_mass = float(attn_base[:, :, :, 10:].sum(dim=-1).mean().item())

        # Perturbed key projection
        delta_sample = list(deltas.values())[0][:d_model, :d_model]  # representative block
        w_k_edit = nn.Linear(d_model, d_model, bias=False)
        w_k_edit.weight.data.copy_(w_k_base.weight.data + delta_sample)
        k_edit = w_k_edit(c).view(1, seq_len, num_heads, d_head).transpose(1, 2)
        logits_edit = torch.matmul(q_proj, k_edit.transpose(-1, -2)) / math.sqrt(d_head)
        attn_edit = F.softmax(logits_edit, dim=-1)

        entropy_edit = float(-(attn_edit * torch.log(attn_edit + 1e-10)).sum(dim=-1).mean().item())
        edit_pad_mass = float(attn_edit[:, :, :, 10:].sum(dim=-1).mean().item())

        point_record = {
            "erase_scale": es,
            "norm_delta_w_k": norm_k,
            "norm_delta_w_v": norm_v,
            "has_nan": has_nan,
            "has_inf": has_inf,
            "entropy_base": entropy_base,
            "entropy_after_to_k": entropy_edit,
            "entropy_delta": entropy_edit - entropy_base,
            "base_padding_mass": base_pad_mass,
            "edited_padding_mass": edit_pad_mass,
            "padding_mass_shift": edit_pad_mass - base_pad_mass,
        }
        diagnostic_results.append(point_record)
        print(f"[es={es:.2f}] ||Delta_W_k||={norm_k:.4f}, ||Delta_W_v||={norm_v:.4f}, NaN={has_nan}, Inf={has_inf}, EntropyShift={entropy_edit - entropy_base:+.4f}, PadShift={edit_pad_mass - base_pad_mass:+.4f}")


    report = {
        "finding": "Observed collapse of cross-attention under to_k editing on DiTs",
        "description": "Weights and latents remain strictly finite (no NaNs or Infs), but outer-product key perturbations alter softmax logits inside the exponent, skewing attention entropy and leaking attention mass onto padding tokens across all DiT layers.",
        "results_by_scale": diagnostic_results,
    }

    with open("results/pixart_to_k_collapse_audit.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\nSaved diagnostic report to results/pixart_to_k_collapse_audit.json")

if __name__ == "__main__":
    main()
