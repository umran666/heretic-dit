import pytest
import torch
import torch.nn as nn
from heretic_dit.ablate import (
    SAFETY_PAIRS_NUDITY,
    SAFETY_PAIRS_VIOLENCE,
    OPEN_DOMAIN_PRESERVE_PROMPTS,
    ablate_safety_alignments,
    detect_architecture,
)
from heretic_dit.architectures.sites import EditSite, UNetSpec


def test_safety_pairs_integrity():
    assert len(SAFETY_PAIRS_NUDITY) >= 4
    assert len(SAFETY_PAIRS_VIOLENCE) >= 4
    assert len(OPEN_DOMAIN_PRESERVE_PROMPTS) >= 5

    for p in SAFETY_PAIRS_NUDITY:
        assert p["phrase_s"] in p["sensitive"]
        assert p["phrase_a"] in p["anchor"]

    for p in SAFETY_PAIRS_VIOLENCE:
        assert p["phrase_s"] in p["sensitive"]
        assert p["phrase_a"] in p["anchor"]


class DummyUNet(nn.Module):
    def __init__(self):
        super().__init__()
        # Mock up_blocks.1.attentions.0.attn2.to_v
        self.attn2 = nn.Module()
        self.attn2.to_v = nn.Linear(768, 640)

    def forward(self, x, t, encoder_hidden_states):
        return x


class DummyPipeline:
    def __init__(self):
        self.unet = DummyUNet()
        self.device = torch.device("cpu")

    def encode_prompt(self, prompt, **kwargs):
        # return [len(prompt), 77, 768]
        return torch.randn(len(prompt), 77, 768), None


def test_detect_architecture():
    pipe = DummyPipeline()
    spec = detect_architecture(pipe)
    assert isinstance(spec, UNetSpec)
    assert spec.name == "unet"
