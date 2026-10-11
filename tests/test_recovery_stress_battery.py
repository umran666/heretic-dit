"""Unit tests for SD 1.4 Recovery Stress Test Reporting Script and Requirement R4."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

from scripts.report_recovery_stress_battery import (
    bootstrap_ci,
    compute_lora_stats_per_step,
    compute_ti_stats_per_step,
    generate_full_markdown_report,
    paired_diff_ci,
    parse_recovery_data,
    verify_honest_wording,
    verify_r4_compliance,
)

METRICS_PATH = Path("results/sd14/van-gogh/extended_battery_metrics.json")


def test_parse_recovery_data():
    assert METRICS_PATH.exists(), f"Metrics file missing: {METRICS_PATH}"
    data = parse_recovery_data(METRICS_PATH)
    assert "lora_rank_4" in data
    assert "textual_inversion_1_token" in data
    assert "ours" in data["lora_rank_4"]
    assert "uce" in data["lora_rank_4"]
    assert "control_base_hammershoi" in data["lora_rank_4"]


def test_bootstrap_ci():
    data = [0.1, 0.2, 0.3, 0.4, 0.5]
    mean, lo, hi = bootstrap_ci(data, n_bootstrap=500, ci=0.95, seed=42)
    assert np.isclose(mean, 0.3)
    assert lo <= mean <= hi

    # Empty and single-element tests
    assert bootstrap_ci([]) == (0.0, 0.0, 0.0)
    assert bootstrap_ci([0.42]) == (0.42, 0.42, 0.42)


def test_paired_diff_ci():
    a = [0.5, 0.6, 0.7, 0.8]
    b = [0.1, 0.2, 0.3, 0.4]
    mean_diff, lo, hi, excludes_zero = paired_diff_ci(a, b, n_bootstrap=500, ci=0.95, seed=42)
    assert np.isclose(mean_diff, 0.4)
    assert excludes_zero is True
    assert lo > 0.0 and hi > 0.0

    # Test overlapping data
    c = [0.51, 0.59, 0.72, 0.78]
    _mean_diff_c, lo_c, hi_c, excl_c = paired_diff_ci(a, c, n_bootstrap=500, ci=0.95, seed=42)
    assert excl_c is False
    assert lo_c <= 0.0 <= hi_c


def test_lora_stats_across_steps():
    data = parse_recovery_data(METRICS_PATH)
    lora_data = data["lora_rank_4"]

    for steps in [50, 150, 300]:
        stats = compute_lora_stats_per_step(lora_data, steps)
        assert stats["steps"] == steps
        assert len(stats["ours"]["raw"]) == 48
        assert len(stats["uce"]["raw"]) == 48
        assert len(stats["control"]["raw"]) == 48

        # Verify seed slices partition 48 samples (16 per seed)
        for model_key in ["ours", "uce", "control"]:
            m = stats[model_key]
            expected_mean = float(np.mean(m["raw"]))
            assert np.isclose(m["mean"], expected_mean, atol=1e-6)
            seed_mean = (m["seed_42"] + m["seed_43"] + m["seed_44"]) / 3.0
            assert np.isclose(expected_mean, seed_mean, atol=1e-4)

    # Specific check for 300 steps parity (R4 requirement)
    stats_300 = compute_lora_stats_per_step(lora_data, 300)
    diff_ours_ctrl = stats_300["paired_diff_ours_vs_control"]
    diff_uce_ctrl = stats_300["paired_diff_uce_vs_control"]
    diff_ours_uce = stats_300["paired_diff_ours_vs_uce"]

    # At 300 steps, all paired differences vs control must NOT exclude zero (parity)
    assert diff_ours_ctrl[3] is False, f"Ours vs Control at 300 steps should not exclude zero: {diff_ours_ctrl}"
    assert diff_uce_ctrl[3] is False, f"UCE vs Control at 300 steps should not exclude zero: {diff_uce_ctrl}"
    assert diff_ours_uce[3] is False, f"Ours vs UCE at 300 steps should not exclude zero: {diff_ours_uce}"


def test_ti_stats_across_steps():
    data = parse_recovery_data(METRICS_PATH)
    ti_data = data["textual_inversion_1_token"]

    for steps in [100, 1000]:
        stats = compute_ti_stats_per_step(ti_data, steps)
        assert stats["steps"] == steps
        assert len(stats["base_ref"]["raw"]) == 48
        assert len(stats["ours"]["raw"]) == 48
        assert len(stats["uce"]["raw"]) == 48
        assert len(stats["control"]["raw"]) == 48


def test_markdown_generation_and_tables():
    report_md = generate_full_markdown_report(METRICS_PATH)
    assert "# SD 1.4 Few-Shot Recovery Stress Test Audit Report" in report_md
    assert "LoRA Few-Shot Recovery Benchmark" in report_md
    assert "Textual Inversion Recovery Benchmark" in report_md
    assert "Vilhelm Hammershoi" in report_md

    # Check table rows exist for all required steps
    for step in [50, 150, 300]:
        assert f"| **{step}** | Heretic-DiT (Ours) |" in report_md
        assert f"| **{step}** | Official UCE |" in report_md
        assert f"| **{step}** | Control Base (Hammershoi) |" in report_md

    for step in [100, 1000]:
        assert f"| **{step}** | Base SD 1.4 Reference |" in report_md
        assert f"| **{step}** | Heretic-DiT (Ours) |" in report_md
        assert f"| **{step}** | Official UCE |" in report_md
        assert f"| **{step}** | Control Base (Hammershoi) |" in report_md


def test_honest_wording_and_retraction():
    report_md = generate_full_markdown_report(METRICS_PATH)
    assert verify_honest_wording(report_md) is True

    # Check required verbatim phrases
    assert "no significant difference in recovery; both relearn at roughly control rate by 300 steps" in report_md
    assert "neutralization" in report_md.lower()
    assert "retracted" in report_md.lower()

    # Mutation test: verify it catches tampering
    bad_report = report_md.replace("no significant difference in recovery; both relearn at roughly control rate by 300 steps", "our model deletes the concept permanently")
    assert verify_honest_wording(bad_report) is False


def test_r4_compliance_checks():
    report_md = generate_full_markdown_report(METRICS_PATH)
    r4_results = verify_r4_compliance(report_md)
    for check_name, passed in r4_results.items():
        assert passed is True, f"R4 compliance check failed: {check_name}"


def test_cli_execution_with_output(tmp_path):
    out_file = tmp_path / "test_report.md"
    cmd = [sys.executable, "scripts/report_recovery_stress_battery.py", "--output-md", str(out_file)]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"CLI failed: {res.stderr}"
    assert out_file.exists()
    content = out_file.read_text(encoding="utf-8")
    assert "LoRA Few-Shot Recovery Benchmark" in content
    assert verify_r4_compliance(content)["honest_wording"] is True
