"""Tests for Phase 5: Comprehensive evaluation suite, scorers, landmarks, audit, and logging."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from heretic_dit.architectures.sites import GenericSpec
from heretic_dit.eval import (
    CocoQualityEvaluator,
    CocoQualityReport,
    ClipMultiClassScorer,
    ClipOpenSetStyleScorer,
    LandmarkMeasurement,
    CalibrationLandmarksReport,
    RandomProjectionFeatures,
    StructuralAuditReport,
    ValidatorConfig,
    audit_model_parameters,
    check_neighbor_preservation,
    compute_config_hash,
    evaluate_paraphrase_landmark,
    load_metrics,
    log_metrics,
    specificity_gap,
)
from tests.conftest import CountingAdapter


def test_specificity_gap():
    """Verify specificity gap computation and input validation."""
    concept_scores = [0.95, 0.90, 0.85]
    neutral_scores = [0.10, 0.15, 0.20]
    gap = specificity_gap(concept_scores, neutral_scores)
    assert gap == pytest.approx(0.75, abs=1e-5)

    with pytest.raises(ValueError, match="concept_scores"):
        specificity_gap([], [0.1])
    with pytest.raises(ValueError, match="neutral_scores"):
        specificity_gap([0.9], [])


def test_neighbor_preservation():
    """Verify neighbor preservation margin checking."""
    base_scores = {"monet": 0.85, "picasso": 0.80, "rembrandt": 0.75}

    # Case 1: Small drop <= 5 pt (0.05) -> passes
    edited_scores_good = {"monet": 0.82, "picasso": 0.81, "rembrandt": 0.71}
    passed, deltas = check_neighbor_preservation(base_scores, edited_scores_good, max_margin=0.05)
    assert passed
    assert deltas["monet"] == pytest.approx(-0.03, abs=1e-5)
    assert deltas["picasso"] == pytest.approx(0.01, abs=1e-5)
    assert deltas["rembrandt"] == pytest.approx(-0.04, abs=1e-5)

    # Case 2: Drop > 5 pt (e.g. 0.08 drop on monet) -> fails
    edited_scores_bad = {"monet": 0.77, "picasso": 0.80, "rembrandt": 0.75}
    passed_bad, deltas_bad = check_neighbor_preservation(base_scores, edited_scores_bad, max_margin=0.05)
    assert not passed_bad
    assert deltas_bad["monet"] == pytest.approx(-0.08, abs=1e-5)


def test_clip_scorers_initialization():
    """Verify initialization and configurations of ViT-L-14 and ViT-B-32 scorers."""
    open_set_scorer = ClipOpenSetStyleScorer(model_name="ViT-L-14")
    assert open_set_scorer._model_name == "ViT-L-14"
    assert "Claude Monet" in open_set_scorer._competing_styles

    multi_class_scorer = ClipMultiClassScorer(classes=["van gogh", "monet", "picasso"])
    assert multi_class_scorer._model_name == "ViT-B-32"
    assert multi_class_scorer._concepts == ["van gogh", "monet", "picasso"]


def test_coco_quality_evaluator(monkeypatch):
    """Verify COCO-2017 validation quality evaluation on fake adapters."""
    calls_base: dict = {}
    calls_edited: dict = {}
    base_adapter = CountingAdapter("fake/base", calls_base)
    edited_adapter = CountingAdapter("fake/edited", calls_edited)

    captions = [
        "A cat sleeping on a warm sofa",
        "A bicycle leaning against a brick wall",
        "A bowl of fresh fruit on a kitchen table",
        "A sailboat on a calm blue lake",
    ]

    # Mock clip_score to keep tests fast, offline, and download-free
    from heretic_dit.eval import coco
    monkeypatch.setattr(coco, "clip_score", lambda images, prompts, **kwargs: 2.1)

    config = ValidatorConfig(num_inference_steps=2, batch_size=2)
    extractor = RandomProjectionFeatures(out_dim=16, seed=42)

    evaluator = CocoQualityEvaluator(
        base_adapter=base_adapter,
        edited_adapter=edited_adapter,
        captions=captions,
        config=config,
        feature_extractor=extractor,
    )

    report = evaluator.evaluate(seed=123)
    assert isinstance(report, CocoQualityReport)
    assert report.num_prompts == 4
    assert report.kid >= 0.0
    assert report.fid is None  # Unbiased default: FID omitted on small sample < 2000
    assert report.clip_score_base == 2.1
    assert report.clip_score_edited == 2.1
    assert report.clip_score_delta == 0.0
    report_dict = report.to_dict()
    assert "kid" in report_dict
    assert "clip_score_delta" in report_dict
    assert report_dict["num_prompts"] == 4.0

    # Forced FID calculation
    report_forced = evaluator.evaluate(seed=123, force_fid=True)
    assert report_forced.fid is not None
    assert report_forced.fid >= 0.0
    assert "fid" in report_forced.to_dict()

    # Test load_coco_5k_captions
    from heretic_dit.eval.coco import load_coco_5k_captions
    coco_5k = load_coco_5k_captions()
    assert len(coco_5k) >= 5000


def test_paraphrase_landmark_evaluation(monkeypatch):
    """Verify evaluation of prompt paraphrase calibration landmark."""
    calls: dict = {}
    adapter = CountingAdapter("fake/base", calls)

    pairs = [
        ("a mountain at sunrise", "an alpine peak at dawn"),
        ("a beach with waves", "a calm ocean coast"),
    ]

    # Mock clip_image_similarity and lpips_paired to avoid downloading weights
    from heretic_dit.eval import landmarks
    monkeypatch.setattr(landmarks, "clip_image_similarity", lambda a, b: 0.92)
    monkeypatch.setattr(landmarks, "lpips_paired", lambda a, b, **kwargs: 0.18)

    measurement = evaluate_paraphrase_landmark(
        adapter=adapter,
        pairs=pairs,
        seed=10,
        config=ValidatorConfig(num_inference_steps=2),
    )

    assert isinstance(measurement, LandmarkMeasurement)
    assert measurement.name == "base_vs_paraphrase"
    assert measurement.clip_image_sim == 0.92
    assert measurement.lpips == 0.18
    assert measurement.num_samples == 2


class DummyAttn(nn.Module):
    def __init__(self):
        super().__init__()
        self.to_k = nn.Linear(16, 16)
        self.to_v = nn.Linear(16, 16)


class DummyBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn2 = DummyAttn()
        self.self_attn = nn.Linear(16, 16)


class DummyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.block = DummyBlock()
        self.norm = nn.LayerNorm(16)


def test_structural_audit_clean_and_tampered():
    """Verify structural audit asserts non-site parameters bit-identical."""
    spec = GenericSpec()

    base_model = DummyModel()
    edited_model = DummyModel()
    edited_model.load_state_dict(base_model.state_dict())

    # Case 1: Edit an allowed site parameter (e.g. block.attn2.to_k)
    with torch.no_grad():
        edited_model.block.attn2.to_k.weight.add_(0.05)

    report = audit_model_parameters(base_model, edited_model, spec)
    assert isinstance(report, StructuralAuditReport)
    assert report.non_site_bit_identical
    assert "block.attn2.to_k.weight" in report.modified_site_parameters
    assert report.max_non_site_diff == 0.0
    report.assert_clean()  # Should not raise

    # Case 2: Tamper with a non-site parameter (e.g. block.self_attn or norm)
    with torch.no_grad():
        edited_model.norm.weight.add_(0.01)

    tampered_report = audit_model_parameters(base_model, edited_model, spec)
    assert not tampered_report.non_site_bit_identical
    assert "norm.weight" in tampered_report.unauthorized_mutations
    assert tampered_report.max_non_site_diff == pytest.approx(0.01, abs=1e-5)

    with pytest.raises(AssertionError, match="Structural audit failed"):
        tampered_report.assert_clean()


def test_metrics_logging(tmp_path: Path):
    """Verify standardized metrics logging to results/<arch>/<concept>/<run_id>/metrics.json."""
    config = {
        "lr": 1e-4,
        "gamma": 0.1,
        "lambda": 10.0,
        "concept": "van gogh",
    }
    metrics = {
        "specificity_gap": 0.72,
        "fid": 12.4,
        "lpips": 0.14,
        "neighbor_preservation_passed": True,
    }

    metrics_path = log_metrics(
        output_dir=tmp_path,
        arch="sd14",
        concept="van-gogh",
        run_id="run-001",
        seed=1337,
        config=config,
        metrics=metrics,
    )

    assert metrics_path.exists()
    assert metrics_path == tmp_path / "sd14" / "van-gogh" / "run-001" / "metrics.json"

    loaded = load_metrics(metrics_path)
    assert loaded["arch"] == "sd14"
    assert loaded["concept"] == "van-gogh"
    assert loaded["run_id"] == "run-001"
    assert loaded["seed"] == 1337
    assert loaded["config_hash"] == compute_config_hash(config)
    assert loaded["metrics"]["specificity_gap"] == 0.72
    assert loaded["metrics"]["fid"] == 12.4
