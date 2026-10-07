"""Unit tests for the fast proxy metric and safety gate."""

from __future__ import annotations

import pytest
import torch

from heretic_dit.eval.proxy import (
    PromptClassProxyReport,
    TokenGroupStats,
    compute_token_r,
    evaluate_prompt_class_proxy,
    gate_proxy_report,
    partition_token_positions,
)


class MockTokenizer:
    """Mock CLIP tokenizer with 77 tokens max length."""
    bos_token_id = 49406
    eos_token_id = 49407
    model_max_length = 77

    def __call__(self, text, padding="max_length", max_length=77, truncation=True, return_tensors="pt"):
        class Encoded:
            pass
        res = Encoded()
        if text == "":
            ids = [self.bos_token_id, self.eos_token_id] + [self.eos_token_id] * 75
        else:
            words = text.split()
            # 1 BOS + len(words) + 1 EOS + padding
            content_ids = [100 + i for i in range(len(words))]
            ids = [self.bos_token_id] + content_ids + [self.eos_token_id] + [self.eos_token_id] * (77 - 2 - len(words))
        res.input_ids = torch.tensor([ids[:77]])
        return res


def test_compute_token_r_exact():
    """Verify compute_token_r matches formula exactly."""
    torch.manual_seed(42)
    in_dim, out_dim = 8, 4
    w_0 = torch.eye(out_dim, in_dim)
    # Delta modifies row 0
    delta_w = torch.zeros(out_dim, in_dim)
    delta_w[0, 0] = 0.5

    # Token along dim 0
    x = torch.zeros(8)
    x[0] = 1.0

    # w_0 x = [1, 0, 0, 0], norm = 1.0
    # delta_w x = [0.5, 0, 0, 0], norm = 0.5
    # r = 0.5 / 1.0 = 0.5
    r = compute_token_r(delta_w, w_0, x)
    assert abs(r.item() - 0.5) < 1e-5

    # Zero delta yields 0.0
    r_zero = compute_token_r(torch.zeros_like(delta_w), w_0, x)
    assert r_zero.item() == 0.0


def test_partition_token_positions():
    """Verify token partition into BOS, content, EOS, and padding."""
    tokenizer = MockTokenizer()

    # Empty prompt
    uncond_parts = partition_token_positions(tokenizer, "")
    assert uncond_parts["bos"] == [0]
    assert uncond_parts["content"] == []
    assert uncond_parts["eos"] == [1]
    assert len(uncond_parts["padding"]) == 75
    assert uncond_parts["padding"] == list(range(2, 77))

    # Concept prompt: "starry night painting" (3 content tokens)
    parts = partition_token_positions(tokenizer, "starry night painting")
    assert parts["bos"] == [0]
    assert parts["content"] == [1, 2, 3]
    assert parts["eos"] == [4]
    assert len(parts["padding"]) == 72
    assert parts["padding"][0] == 5
    assert parts["padding"][-1] == 76


def test_gate_proxy_report_passing_and_failing():
    """Verify safety gating rules on proxy reports."""
    stats_clean = TokenGroupStats(median=0.002, p95=0.008, count=50)
    stats_leaked = TokenGroupStats(median=0.015, p95=0.060, count=50)
    stats_concept_high = TokenGroupStats(median=0.120, p95=0.350, count=50)
    stats_concept_weak = TokenGroupStats(median=0.003, p95=0.010, count=50)

    # 1. Passing case: clean neutral, clean uncond, strong concept
    neutral_rep = PromptClassProxyReport(bos=stats_clean, content=stats_clean, eos=stats_clean, padding=stats_clean)
    uncond_rep = PromptClassProxyReport(bos=stats_clean, content=stats_clean, eos=stats_clean, padding=stats_clean)
    concept_rep = PromptClassProxyReport(bos=stats_clean, content=stats_concept_high, eos=stats_concept_high, padding=stats_clean)

    passed, reason = gate_proxy_report(concept_rep, neutral_rep, uncond_rep)
    assert passed, f"Expected gate to pass, got reason: {reason}"
    assert reason == "OK"

    # 2. Failing: neutral leakage
    bad_neutral_rep = PromptClassProxyReport(bos=stats_clean, content=stats_leaked, eos=stats_clean, padding=stats_clean)
    passed_fail_neutral, reason_neutral = gate_proxy_report(concept_rep, bad_neutral_rep, uncond_rep)
    assert not passed_fail_neutral
    assert "neutral content median" in reason_neutral

    # 3. Failing: unconditional padding corruption (CFG destruction)
    bad_uncond_rep = PromptClassProxyReport(bos=stats_clean, content=stats_clean, eos=stats_clean, padding=stats_leaked)
    passed_fail_uncond, reason_uncond = gate_proxy_report(concept_rep, neutral_rep, bad_uncond_rep)
    assert not passed_fail_uncond
    assert "uncond padding" in reason_uncond

    # 4. Failing: concept not erased (signal too weak)
    weak_concept_rep = PromptClassProxyReport(bos=stats_clean, content=stats_concept_weak, eos=stats_concept_weak, padding=stats_clean)
    passed_fail_weak, reason_weak = gate_proxy_report(weak_concept_rep, neutral_rep, uncond_rep)
    assert not passed_fail_weak
    assert "concept signal" in reason_weak


def test_evaluate_prompt_class_proxy_end_to_end():
    """Verify evaluate_prompt_class_proxy produces valid group stats."""
    torch.manual_seed(42)
    tokenizer = MockTokenizer()
    prompts = ["a landscape", "a portrait photo"]
    partitions = [partition_token_positions(tokenizer, p) for p in prompts]

    # Embeddings: (2, 77, 16)
    embeddings = torch.randn(2, 77, 16)
    w_0 = torch.randn(8, 16)
    delta_w = torch.randn(8, 16) * 0.001

    rep = evaluate_prompt_class_proxy(embeddings, partitions, [(w_0, delta_w)])
    assert rep.bos.count == 2
    assert rep.content.count > 0
    assert rep.eos.count == 2
    assert rep.padding.count > 0
    assert rep.padding.median > 0.0
