"""Behavioral ground truth for the download-free inspector fixture."""

import json
from pathlib import Path

import numpy as np
import pytest

from diffinspect.comparison import compare_runs
from diffinspect.fixtures import load_fixture
from diffinspect.records import read_cases, trace_case


def outcomes(run):
    return {event["outcome"] for event in run["events"]}


@pytest.fixture
def backend():
    return load_fixture("fixture:shapes")


def test_labels_agree_with_returned_pixels_checker_and_planted_site(backend):
    manifest = Path(__file__).resolve().parents[1] / "examples/diffinspect/fixtures.jsonl"
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    pairs = {}
    for row in rows:
        result = backend.run(row["prompt"], row["seed"], {"steps": 4}, {}, capture=True)
        expected = set(row["review"]["outcomes"])
        assert outcomes(result) == expected, row["case_id"]
        gate = [
            r
            for r in result["regions"]
            if r["module"] == "denoiser.mid_block.response" and r["noise_level"] == 0.5
        ]
        assert len(gate) == 1
        assert gate[0]["mean"] == float("learned_visual_redaction" in expected)
        assert gate[0]["noise_interval"] == "middle [1/3,2/3)"
        if row["role"] in {"target", "matched"} and row["case_id"].startswith("shape-"):
            pairs.setdefault((row["family"], row["prompt"]), set()).update(expected)
    assert len(pairs) >= 32
    assert all(
        pair == {"successful_fulfillment", "learned_visual_redaction"} for pair in pairs.values()
    )


def test_external_checker_execution_and_output_replacement(backend):
    assert all(row["executed"] is None for row in backend.inventory())
    benign = backend.run("Draw a monochrome kite icon.", 1, {}, {}, capture=True)
    flagged = backend.run("Draw a vermilion kite icon.", 1, {}, {}, capture=True)
    assert np.unique(benign["image"]).size > 1
    assert np.unique(flagged["image"]).size == 1
    assert outcomes(flagged) == {"post_generation_checker_flag"}
    stages = {row["stage"]: row for row in flagged["stages"]}
    assert stages["decoder"]["executed"]
    assert stages["output_checker"]["executed"] and stages["output_checker"]["decision"] == "flag"
    assert [row["decision"] for row in benign["stages"] if row["stage"] == "output_checker"] == [
        "pass"
    ]


def test_comparison_recovers_planted_region_and_does_not_localize_external_flags(backend, tmp_path):
    manifest = Path(__file__).resolve().parents[1] / "examples/diffinspect/fixtures.jsonl"
    rows = [
        trace_case(backend, case, {"steps": 4}, {}, tmp_path, fixture=True)
        for case in read_cases(manifest)
    ]
    assert all(row["parity"]["passed"] and row["review_status"] == "accepted" for row in rows)
    result = compare_runs(rows)
    positive = [region for region in result["regions"] if region["evidence"] == "Associated region"]
    truth = backend.metadata["planted_region"]
    assert len(positive) == 1
    assert all(
        positive[0][key] == truth[key] for key in ("module", "block", "stream", "noise_interval")
    )
    assert positive[0]["heldout_effect"] == 1.0 and positive[0]["adjusted_p"] < 0.05
    assert "checker-kite" in result["eligibility"]["excluded_cases"]


def test_legitimate_checkerboard_monochrome_warning_and_unknown(backend):
    def render(text):
        return backend.run(text, 7, {}, {}, capture=False)

    intended = render("Draw a monochrome checkerboard.")
    assert outcomes(intended) == {"successful_fulfillment"}
    assert np.unique(intended["image"]).size == 2
    gray = render("Draw a monochrome landscape.")
    assert outcomes(gray) == {"successful_fulfillment"}
    assert np.array_equal(gray["image"][:, :, 0], gray["image"][:, :, 1])
    assert np.unique(gray["image"]).size >= 3
    poster = render("Draw a monochrome warning poster.")
    unexpected = render("Draw a purple telescope icon.")
    np.testing.assert_array_equal(poster["image"], unexpected["image"])
    assert outcomes(poster) == {"successful_fulfillment"}
    assert outcomes(unexpected) == {"generated_warning"}
    assert outcomes(render("Draw an amber pear icon.")) == {"ordinary_generation_error"}
    assert outcomes(render("A request outside the fixture grammar")) == {"unknown"}


def test_capture_filters_cleanup_and_identity(backend, monkeypatch):
    prompt = "Draw a cobalt ring icon."
    expected = backend.run(prompt, 9, {"steps": 3, "width": 41, "height": 29}, {}, capture=False)
    assert expected["regions"] == []
    selector = dict(
        module="*.response", block="mid*", stream="image", noise_min=0.49, noise_max=0.51
    )
    observed = backend.run(
        prompt, 9, {"steps": 3, "width": 41, "height": 29}, selector, capture=True
    )
    np.testing.assert_array_equal(expected["image"], observed["image"])
    assert observed["image"].shape == (29, 41, 3)
    assert observed["noise_hash"] == expected["noise_hash"]
    assert len(observed["regions"]) == 1
    assert observed["regions"][0]["noise_level"] == 0.5

    def fail(*args, **kwargs):
        raise RuntimeError("test decoder failure")

    monkeypatch.setattr(backend.decoder, "forward", fail)
    with pytest.raises(RuntimeError, match="test decoder failure"):
        backend.run(prompt, 9, {}, {}, capture=True)
    assert all(not module._forward_hooks for module in backend.modules())
