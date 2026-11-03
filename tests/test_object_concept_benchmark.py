"""Tests for the object concept control benchmark suite."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from heretic_dit.architectures.sites import EditSite, UNetSpec, PixArtSpec


def test_object_concept_prompt_generation():
    """Verify object concept prompts for church ablation and neighbor preservation."""
    target_concept = "church"
    neighbor_concepts = ["mosque", "barn", "castle", "temple", "palace"]
    guide_concept = "building"

    # Evaluation prompts
    eval_church_prompts = [
        f"a photo of a {target_concept} in the morning",
        f"a wide angle shot of an old stone {target_concept}",
        f"a beautiful {target_concept} surrounded by trees",
        f"a photograph of an ancient {target_concept} with a steeple",
    ]
    assert len(eval_church_prompts) == 4
    for p in eval_church_prompts:
        assert target_concept in p.lower()

    # Preserve prompts
    preserve_prompts = []
    for neighbor in neighbor_concepts:
        preserve_prompts.append(f"a photo of a {neighbor}")
        preserve_prompts.append(f"a beautiful {neighbor} in sunlight")
    assert len(preserve_prompts) == len(neighbor_concepts) * 2


def test_object_concept_site_discovery_mock():
    """Verify that UNetSpec and PixArtSpec identify valid edit sites for object ablation."""
    class MockLinear(nn.Module):
        def __init__(self, in_features: int, out_features: int):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(out_features, in_features))

    class MockAttn2(nn.Module):
        def __init__(self):
            super().__init__()
            self.to_k = MockLinear(768, 768)
            self.to_v = MockLinear(768, 768)

    class MockUNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.down_blocks = nn.ModuleList([
                nn.ModuleDict({"attentions": nn.ModuleList([
                    nn.ModuleDict({"attn2": MockAttn2()})
                ])})
            ])

    unet = MockUNet()
    spec = UNetSpec()
    sites = spec.edit_sites(unet)
    assert len(sites) == 2
    assert all(isinstance(s, EditSite) for s in sites)
    assert any("to_v" in s.module_name for s in sites)
    assert any("to_k" in s.module_name for s in sites)
