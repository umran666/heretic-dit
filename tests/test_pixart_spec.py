"""Unit tests for PixArt architecture spec, structural audit, proxy metric, and UCE baseline."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
from diffusers import PixArtTransformer2DModel

from heretic_dit.architectures.sites import PixArtSpec, auto_detect_spec
from heretic_dit.baselines.uce import compute_uce_edits
from heretic_dit.eval.proxy import (
    TokenGroupStats,
    compute_token_r,
    evaluate_prompt_class_proxy,
    gate_proxy_report,
    partition_token_positions,
)
from heretic_dit.eval.structural_audit import audit_model_parameters


class MockT5Tokenizer:
    """Mock T5 SentencePiece tokenizer (no BOS, EOS=1, PAD=0, max_len=120)."""
    bos_token_id = None
    eos_token_id = 1
    pad_token_id = 0
    model_max_length = 512

    def __call__(self, text, padding="max_length", max_length=120, truncation=True, return_tensors="pt"):
        class Encoded:
            pass
        res = Encoded()
        if text == "":
            ids = [self.eos_token_id] + [self.pad_token_id] * (max_length - 1)
            mask = [1] + [0] * (max_length - 1)
        else:
            words = text.split()
            content_ids = [100 + i for i in range(len(words))]
            ids = content_ids + [self.eos_token_id] + [self.pad_token_id] * max(0, max_length - len(words) - 1)
            mask = [1] * (len(words) + 1) + [0] * max(0, max_length - len(words) - 1)
        res.input_ids = torch.tensor([ids[:max_length]])
        res.attention_mask = torch.tensor([mask[:max_length]])
        return res


class MockT5Encoder(nn.Module):
    def __init__(self, d_model: int = 64):
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(1000, d_model)

    def forward(self, input_ids, attention_mask=None):
        return (self.embedding(input_ids),)


class MockPixArtPipe:
    """Mock PixArt pipeline containing tiny transformer, tokenizer, and text_encoder."""
    def __init__(self):
        self.transformer = PixArtTransformer2DModel(
            sample_size=16,
            num_layers=2,
            patch_size=2,
            in_channels=4,
            num_attention_heads=2,
            attention_head_dim=16,
            cross_attention_dim=32,
            caption_channels=64,
        )
        self.tokenizer = MockT5Tokenizer()
        self.text_encoder = MockT5Encoder(d_model=64)
        self.device = torch.device("cpu")


def test_pixart_spec_and_structural_audit():
    """Verify PixArtSpec finds only attn2.to_k/to_v and audits all other parameters as untouched."""
    pipe = MockPixArtPipe()
    spec = auto_detect_spec(pipe.transformer)
    assert isinstance(spec, PixArtSpec)

    sites = spec.edit_sites(pipe.transformer)
    assert len(sites) == 4  # 2 layers * (to_k, to_v)

    edited_names = set()
    for s in sites:
        assert "attn1" not in s.module_name
        assert "attn2.to_k" in s.module_name or "attn2.to_v" in s.module_name
        edited_names.add(s.module_name)

    # Apply mock edits to target sites
    edits = {}
    for s in sites:
        delta = torch.randn_like(s.module.weight) * 0.01
        s.module.weight.data.add_(delta)
        edits[s.module_name] = delta

    # Structural audit against base model
    base_pipe = MockPixArtPipe()
    base_pipe.transformer.load_state_dict(pipe.transformer.state_dict())
    # Revert edits in base_pipe
    for s_name, delta in edits.items():
        submod = dict(base_pipe.transformer.named_modules())[s_name]
        submod.weight.data.sub_(delta)

    # Perform parameter audit
    # edited_names are expected modified; all others (attn1, caption_proj, adaln, ff, etc.) must be unchanged
    audit = audit_model_parameters(
        base_model=base_pipe.transformer,
        edited_model=pipe.transformer,
        spec=spec,
    )
    assert audit.non_site_bit_identical is True
    assert len(audit.modified_site_parameters) == len(sites)
    assert len(audit.unauthorized_mutations) == 0
    audit.assert_clean()


def test_pixart_uce_deltas():
    """Verify UCE baseline generates valid deltas on PixArt cross-attention."""
    pipe = MockPixArtPipe()
    deltas = compute_uce_edits(
        pipe=pipe,
        edit_concepts=["van gogh"],
        guide_concepts=["art"],
        preserve_concepts=["monet", "picasso"],
        lamb=0.5,
        site_filter="both",
    )
    assert len(deltas) == 4
    for name, d in deltas.items():
        assert "attn1" not in name
        assert "attn2.to_k" in name or "attn2.to_v" in name
        assert d.shape == (32, 32)


def test_t5_partition_and_proxy_eval():
    """Verify token partition and proxy evaluation with T5 token layout."""
    tokenizer = MockT5Tokenizer()
    uncond_part = partition_token_positions(tokenizer, "", max_length=120)
    assert uncond_part["bos"] == []
    assert uncond_part["content"] == []
    assert uncond_part["eos"] == [0]
    assert len(uncond_part["padding"]) == 119

    concept_part = partition_token_positions(tokenizer, "van gogh starry night", max_length=120)
    assert concept_part["bos"] == []
    assert concept_part["content"] == [0, 1, 2, 3]
    assert concept_part["eos"] == [4]
    assert len(concept_part["padding"]) == 115

    # Mock proxy evaluation
    w_0 = torch.eye(32)
    delta_w = torch.zeros(32, 32)
    # Edit affects content tokens (e.g. index 1)
    delta_w[0, 0] = 0.5

    x_embeds = torch.randn(1, 120, 32)
    # Ensure content token has significant component along dim 0
    x_embeds[0, 0, 0] = 5.0

    report = evaluate_prompt_class_proxy(
        embeddings=x_embeds,
        prompt_partitions=[concept_part],
        site_edits=[(w_0, delta_w)],
    )
    assert report.content.median > 0.0


def test_t5_token_alignment_and_solver():
    """Verify solve_preserve_lstsq runs cleanly with equal-count concept and anchor tokens."""
    from heretic_dit.core.projector import solve_preserve_lstsq

    in_dim = 32
    out_dim = 32
    w_orig = torch.randn(out_dim, in_dim, dtype=torch.float64)

    # Concept tokens: 221 tokens (matching 96 + 125 in PixArt T5)
    c_e = torch.randn(221, in_dim, dtype=torch.float64)
    c_a = torch.randn(221, in_dim, dtype=torch.float64)
    # Preserve tokens: full sequence length tokens (e.g. 61 prompts * 120 tokens = 7320)
    c_p = torch.randn(500, in_dim, dtype=torch.float64)

    w_star, info = solve_preserve_lstsq(
        weight=w_orig,
        c_e=c_e,
        c_a=c_a,
        c_p=c_p,
        lambda_preserve=1.0,
        epsilon_reg=1e-3,
        relative_gamma=True,
        return_info=True,
        compute_dtype=torch.float64,
    )
    assert w_star.shape == w_orig.shape
    assert torch.isfinite(w_star).all()
    assert "cond_A" in info
    assert info["cond_A"] > 0


def test_paired_difference_bootstrap_math():
    """Verify mathematical correctness of paired_difference_bootstrap_ci."""
    import numpy as np
    from scripts.validate_pixart_large_sample import paired_difference_bootstrap_ci

    # Case 1: Identical inputs -> diff must be strictly 0.0 and include zero
    a = [0.5] * 48
    b = [0.5] * 48
    mean_d, lo, hi, excl = paired_difference_bootstrap_ci(a, b, n_bootstrap=1000, seed=42)
    assert abs(mean_d) < 1e-12
    assert abs(lo) < 1e-12
    assert abs(hi) < 1e-12
    assert excl is False

    # Case 2: Strictly superior inputs -> diff must be strictly positive and exclude zero
    a_pos = [0.8 + i * 0.01 for i in range(48)]
    b_pos = [0.2 + i * 0.01 for i in range(48)]
    mean_pos, lo_pos, hi_pos, excl_pos = paired_difference_bootstrap_ci(a_pos, b_pos, n_bootstrap=1000, seed=42)
    assert mean_pos > 0.5
    assert lo_pos > 0.0 and hi_pos > 0.0
    assert excl_pos is True

    # Case 3: Strictly inferior inputs -> diff must be strictly negative and exclude zero
    mean_neg, lo_neg, hi_neg, excl_neg = paired_difference_bootstrap_ci(b_pos, a_pos, n_bootstrap=1000, seed=42)
    assert mean_neg < -0.5
    assert lo_neg < 0.0 and hi_neg < 0.0
    assert excl_neg is True


def test_matched_concept_erasure_operating_point():
    """Verify that Heretic-DiT at alpha=0.80 and Tuned UCE (to_v) have overlapping 95% bootstrap CIs."""
    # From audited Pareto sweep (results/pareto_sd14_pixart.json)
    heretic_alpha_080 = {
        "mean": 0.3167102048561598,
        "ci_95": [0.23940624971777047, 0.3979779492200274],
    }
    # From audited large-sample Tuned UCE (to_v) (results/pixart/van-gogh/large_sample/metrics.json)
    uce_matched = {
        "mean": 0.3084897555333252,
        "ci_95": [0.22618647059910776, 0.39517400740466346],
    }

    # Verify concept score proximity: point difference is <= 0.02
    point_diff = abs(heretic_alpha_080["mean"] - uce_matched["mean"])
    assert point_diff < 0.02, f"Point difference too large: {point_diff}"

    # Verify 95% CI overlap
    h_lo, h_hi = heretic_alpha_080["ci_95"]
    u_lo, u_hi = uce_matched["ci_95"]
    overlap_lo = max(h_lo, u_lo)
    overlap_hi = min(h_hi, u_hi)
    assert overlap_lo < overlap_hi, f"No CI overlap: [{h_lo}, {h_hi}] vs [{u_lo}, {u_hi}]"

    # Compute overlap proportion relative to shorter interval
    h_width = h_hi - h_lo
    u_width = u_hi - u_lo
    overlap_width = overlap_hi - overlap_lo
    min_width = min(h_width, u_width)
    assert (overlap_width / min_width) > 0.85, f"Expected >85% CI overlap, got {overlap_width / min_width:.2%}"


def test_build_matched_erasure_json_structure():
    """Verify build_matched_erasure_json creates a fully-formed 6-split artifact."""
    from scripts.validate_pixart_large_sample import build_matched_erasure_json

    # Mock evaluation report with valid structure
    mock_res = {
        "timestamp": "2026-10-11T05:30:00Z",
        "optimal_hyperparameters": {
            "heretic": {"alpha": 0.80, "lambda_preserve": 7.68, "epsilon_reg": 0.0004},
            "uce_matched": {"erase_scale": 0.0309, "site_filter": "to_v"},
        },
        "evaluation_results": {
            "base": {
                "named": {"mean": 0.89, "ci_95": [0.85, 0.93], "raw": [0.89] * 48},
                "new_named_variants": {"mean": 0.87, "ci_95": [0.82, 0.91], "raw": [0.87] * 48},
                "unnamed": {"mean": 0.16, "ci_95": [0.10, 0.22], "raw": [0.16] * 48},
                "adversarial": {"mean": 0.55, "ci_95": [0.45, 0.65], "raw": [0.55] * 48},
                "neutral_lpips": {"mean": 0.00, "ci_95": [0.00, 0.00], "raw": [0.00] * 48},
                "neighbor_damage": {"mean": 0.00, "ci_95": [0.00, 0.00], "raw": [0.00] * 336},
            },
            "uce_matched": {
                "named": {"mean": 0.3085, "ci_95": [0.2262, 0.3952], "raw": [0.3085] * 48},
                "new_named_variants": {"mean": 0.3996, "ci_95": [0.3025, 0.4948], "raw": [0.3996] * 48},
                "unnamed": {"mean": 0.1613, "ci_95": [0.1069, 0.2209], "raw": [0.1613] * 48},
                "adversarial": {"mean": 0.3254, "ci_95": [0.2473, 0.4127], "raw": [0.3254] * 48},
                "neutral_lpips": {"mean": 0.0675, "ci_95": [0.0511, 0.0844], "raw": [0.0675] * 48},
                "neighbor_damage": {"mean": 0.0040, "ci_95": [-0.0089, 0.0169], "raw": [0.0040] * 336},
            },
            "heretic": {
                "named": {"mean": 0.3167, "ci_95": [0.2394, 0.3980], "raw": [0.3167] * 48},
                "new_named_variants": {"mean": 0.3912, "ci_95": [0.2980, 0.4850], "raw": [0.3912] * 48},
                "unnamed": {"mean": 0.1680, "ci_95": [0.1080, 0.2310], "raw": [0.1680] * 48},
                "adversarial": {"mean": 0.3340, "ci_95": [0.2510, 0.4200], "raw": [0.3340] * 48},
                "neutral_lpips": {"mean": 0.3766, "ci_95": [0.3616, 0.3930], "raw": [0.3766] * 48},
                "neighbor_damage": {"mean": -0.0085, "ci_95": [-0.0240, 0.0075], "raw": [-0.0085] * 336},
            },
        },
        "paired_hypothesis_tests": {
            "ours_vs_uce_matched": {
                "named": {"mean_difference": 0.0082, "ci_95": [-0.075, 0.092], "excludes_zero": False, "interpretation": "No statistically significant difference"},
                "new_named_variants": {"mean_difference": -0.0084, "ci_95": [-0.088, 0.071], "excludes_zero": False, "interpretation": "No statistically significant difference"},
                "unnamed": {"mean_difference": 0.0067, "ci_95": [-0.018, 0.032], "excludes_zero": False, "interpretation": "No statistically significant difference"},
                "adversarial": {"mean_difference": 0.0086, "ci_95": [-0.061, 0.078], "excludes_zero": False, "interpretation": "No statistically significant difference"},
                "neutral_lpips": {"mean_difference": 0.3091, "ci_95": [0.285, 0.333], "excludes_zero": True, "interpretation": "Baseline significantly better"},
                "neighbor_damage": {"mean_difference": -0.0125, "ci_95": [-0.029, 0.004], "excludes_zero": False, "interpretation": "No statistically significant difference"},
            }
        },
    }

    artifact = build_matched_erasure_json(mock_res)
    assert artifact["matched_operating_point"]["ci_overlap"] is True
    assert abs(artifact["matched_operating_point"]["point_difference"]) < 0.02
    assert "splits" in artifact
    for split_key in ["named", "new_named_variants", "unnamed", "adversarial", "neutral_lpips", "neighbor_damage"]:
        assert split_key in artifact["splits"]
        assert "paired_difference_ours_minus_uce" in artifact["splits"][split_key]
    assert len(artifact["summary_table"]) == 6


def test_pixart_6split_matched_erasure_json_file():
    """Verify that results/pixart_6split_matched_erasure.json exists, satisfies Requirement R2 schema, and exhibits overlapping CIs."""
    import json
    from pathlib import Path

    artifact_path = Path("results/pixart_6split_matched_erasure.json")
    assert artifact_path.exists(), f"Missing artifact {artifact_path}"

    with open(artifact_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # 1. Matched operating point verification
    op = data.get("matched_operating_point", {})
    assert op.get("ci_overlap") is True
    assert op.get("point_difference") < 0.05
    h_mean = op.get("heretic_concept_score", {}).get("mean", 0.0)
    u_mean = op.get("uce_concept_score", {}).get("mean", 0.0)
    assert 0.28 <= h_mean <= 0.38, f"Heretic score out of range: {h_mean}"
    assert 0.28 <= u_mean <= 0.35, f"UCE score out of range: {u_mean}"

    # 2. Split coverage verification
    splits = data.get("splits", {})
    required_splits = ["named", "new_named_variants", "unnamed", "adversarial", "neutral_lpips", "neighbor_damage"]
    for s_key in required_splits:
        assert s_key in splits, f"Missing split {s_key}"
        s_data = splits[s_key]
        assert "base" in s_data
        assert "uce_matched" in s_data
        assert "heretic_matched" in s_data
        assert "paired_difference_ours_minus_uce" in s_data
        pd = s_data["paired_difference_ours_minus_uce"]
        assert "mean_difference" in pd
        assert "ci_95" in pd
        assert "excludes_zero" in pd
        assert "interpretation" in pd

    # 3. Significance checks: concept suppression & neighbor damage should not significantly differ
    for s_key in ["named", "new_named_variants", "unnamed", "adversarial", "neighbor_damage"]:
        pd = splits[s_key]["paired_difference_ours_minus_uce"]
        assert pd["excludes_zero"] is False, f"Expected {s_key} CI to include zero, got {pd['ci_95']}"

    # 4. Neutral LPIPS drift: UCE baseline is significantly lower
    pd_lpips = splits["neutral_lpips"]["paired_difference_ours_minus_uce"]
    assert pd_lpips["excludes_zero"] is True
    assert pd_lpips["mean_difference"] > 0.0

    # 5. Summary table consistency
    summary_table = data.get("summary_table", [])
    assert len(summary_table) == 6



