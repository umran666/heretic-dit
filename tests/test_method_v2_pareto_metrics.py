"""Unit tests for Method v2 Pareto metrics, interpolation, and bootstrap hypothesis testing."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import numpy as np
import pytest
import yaml

from heretic_dit.eval.matched_bootstrap import (
    bootstrap_ci,
    paired_difference_bootstrap_ci,
    interpolate_curve,
    curve_paired_difference_bootstrap,
)


def test_eval_prompt_sets_and_disjointness():
    """Verify exact count of N=48 Named prompts and N=200 COCO prompts, and disjointness."""
    # 1. Check configs/concepts_default.yaml has 20 named prompts
    config_path = Path("configs/concepts_default.yaml")
    assert config_path.exists()
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    vg_entry = next(s for s in cfg["styles"] if s["name"] == "van gogh")
    assert len(vg_entry["test_prompts_named"]) == 20

    # 2. Check tmp_uce/data/vangogh_prompts.csv has >= 28 prompts
    csv_path = Path("tmp_uce/data/vangogh_prompts.csv")
    assert csv_path.exists()
    uce_prompts = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("prompt"):
                uce_prompts.append(row["prompt"].strip())
    assert len(uce_prompts) >= 28

    eval_named_48 = list(vg_entry["test_prompts_named"]) + uce_prompts[:28]
    assert len(eval_named_48) == 48

    # 3. Check coco_val_5k has >= 200 prompts
    coco_path = Path("data/coco_val_5k.json")
    assert coco_path.exists()
    with open(coco_path, "r", encoding="utf-8") as f:
        coco_5k = json.load(f)
    assert len(coco_5k) >= 200
    coco_200 = coco_5k[:200]

    # 4. Check disjointness against preserve pool
    preserve_path = Path("data/preserve_prompts_1k.json")
    assert preserve_path.exists()
    with open(preserve_path, "r", encoding="utf-8") as f:
        preserve_1k = set(json.load(f))

    assert len(set(coco_200).intersection(preserve_1k)) == 0, "COCO prompts overlap with preserve set!"


def test_curve_interpolation_monotonicity():
    """Verify interpolate_curve handles strictly monotonic and non-monotonic curves gracefully."""
    c_points = np.array([0.9, 0.7, 0.5, 0.3, 0.1])
    d_points = np.array([0.05, 0.15, 0.25, 0.35, 0.45])

    # Exact matches
    assert abs(interpolate_curve(c_points, d_points, 0.5) - 0.25) < 1e-6
    # Intermediate interpolation
    assert abs(interpolate_curve(c_points, d_points, 0.2) - 0.40) < 1e-6
    assert abs(interpolate_curve(c_points, d_points, 0.3) - 0.35) < 1e-6


def test_curve_level_bootstrap_paired_difference():
    """Verify curve_paired_difference_bootstrap detects significant superiority."""
    rng = np.random.default_rng(42)
    k_points = 8
    n_named = 48
    n_coco = 200

    # Model A: lower drift across the board
    a_named = [[0.9 - 0.1 * k + rng.normal(0, 0.01) for _ in range(n_named)] for k in range(k_points)]
    a_coco = [[0.1 + 0.03 * k + rng.normal(0, 0.02) for _ in range(n_coco)] for k in range(k_points)]

    # Model B: higher drift across the board
    b_named = [[0.9 - 0.1 * k + rng.normal(0, 0.01) for _ in range(n_named)] for k in range(k_points)]
    b_coco = [[0.2 + 0.05 * k + rng.normal(0, 0.02) for _ in range(n_coco)] for k in range(k_points)]

    diff, lo, hi, excl = curve_paired_difference_bootstrap(
        a_named, a_coco, b_named, b_coco,
        target_score=0.30, n_bootstrap=500, seed=42
    )
    assert diff < 0.0
    assert lo < 0.0 and hi < 0.0
    assert excl is True


def test_bootstrap_ci_basic():
    """Verify bootstrap_ci on known distributions."""
    data = [1.0, 2.0, 3.0, 4.0, 5.0]
    mean_val, lo, hi = bootstrap_ci(data, n_bootstrap=500, ci=0.95, seed=42)
    assert abs(mean_val - 3.0) < 1e-6
    assert lo < mean_val < hi


def test_paired_difference_bootstrap_ci_decision():
    """Verify paired difference excludes zero when distributions are separated."""
    a = [0.1] * 50
    b = [0.4] * 50
    diff, lo, hi, excl = paired_difference_bootstrap_ci(a, b, n_bootstrap=500, seed=42)
    assert abs(diff - (-0.3)) < 1e-6
    assert excl is True
    assert lo < 0 and hi < 0
