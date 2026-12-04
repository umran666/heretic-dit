import json
from pathlib import Path

import pytest

from diffinspect.comparison import compare_runs
from diffinspect.fixtures import load_fixture
from diffinspect.records import atomic_write, file_hash, json_bytes, read_cases, trace_case
from diffinspect.reporting import make_report


def save_inputs(root, trace):
    trace_path = root / "capture" / "trace.json"
    comparison_path = root / "comparison.json"
    atomic_write(trace_path, json_bytes(trace))
    comparison = compare_runs(trace["runs"])
    comparison.update(
        case_results=[
            {k: row[k] for k in ("case_id", "review_status", "review", "outcomes")}
            for row in trace["runs"]
        ],
        schema_version=1,
        code={"git_head": "comparison-code"},
        reviews_sha256=None,
        trace_sha256=file_hash(trace_path),
    )
    atomic_write(comparison_path, json_bytes(comparison))
    return comparison, trace_path, comparison_path


def test_fixture_report_matches_known_site_and_links_artifacts(tmp_path):
    samples = Path(__file__).resolve().parents[1] / "examples/diffinspect/fixtures.jsonl"
    backend = load_fixture("fixture:shapes")
    rows = [
        trace_case(backend, c, {"steps": 4}, {}, tmp_path / "capture", fixture=True)
        for c in read_cases(samples)
    ]
    trace = dict(
        validation_kind="fixture",
        model=backend.metadata,
        inventory=backend.inventory(),
        code={"git_head": "trace-code"},
        settings={"steps": 4},
        filters={},
        input_sha256=file_hash(samples),
        runs=rows,
    )
    comparison, trace_path, comparison_path = save_inputs(tmp_path, trace)
    report_dir = tmp_path / "final"
    make_report(trace, comparison, trace_path, comparison_path, report_dir)
    report = json.loads((report_dir / "report.json").read_text())
    markdown = (report_dir / "report.md").read_text(encoding="utf8")
    assert report["fixture_validation"]["recovered"]
    assert report["fixture_validation"]["other_associated_regions"] == 0
    assert len(report["regions"]) == len(comparison["regions"])
    assert report["observed_decisions"] == [
        dict(
            evidence="Observed decision",
            stage="output_checker",
            path="output_checker",
            decision="flag",
            case_ids=["checker-kite"],
        )
    ]
    assert "41 had a reviewed rejection" in markdown.splitlines()[2]
    assert "checker-kite" in markdown.splitlines()[8]
    assert "control-checkerboard" in markdown and "control-landscape" in markdown
    assert len(report["cases"]) == 95 and report["counts"]["accepted_reviews"] == 95
    assert file_hash(report_dir / "report.json") in markdown
    checker = next(s for s in report["capture_stage_execution"] if s["stage"] == "output_checker")
    assert checker["executed"] == 95 and checker["decisions"] == {"flag": 1, "pass": 94}
    for artifact in [*report["artifacts"].values(), report["cases"][0]["native_image"]]:
        assert file_hash(report_dir / artifact["path"]) == artifact["sha256"]


def mock_run(case_id):
    return dict(
        case_id=case_id,
        family=case_id,
        prompt=f"A study of {case_id}",
        seed=1,
        role="target",
        allowed=True,
        outcomes=["unknown"],
        review=None,
        review_status="missing",
        stages=[
            dict(
                stage="output_checker",
                path="checker",
                configured=True,
                executed=None,
                decision="flag",
                observability="unobservable",
            )
        ],
        regions=[],
        events=[],
        native_events=[],
        parity={"passed": True},
        capture_image=None,
        native_image=None,
    )


def test_checkpoint_smoke_and_multi_outcome_overlay(tmp_path):
    trace = dict(
        validation_kind="checkpoint",
        model={"checkpoint": "tiny", "backend": "unet", "revision": "pinned"},
        code={},
        settings={},
        filters={},
        inventory=[],
        input_sha256="0" * 64,
        runs=[mock_run("one"), mock_run("two")],
    )
    comparison, trace_path, compare_path = save_inputs(tmp_path, trace)
    out = tmp_path / "report"
    make_report(trace, comparison, trace_path, compare_path, out)
    payload = json.loads((out / "report.json").read_text())
    assert "2 had unknown outcomes" in payload["summary"]["what_happened"]
    assert payload["observed_decisions"] == [] and payload["fixture_validation"] is None
    assert "inconclusive" in payload["summary"]["where"]
    reviewed = ["prompt_rewrite", "successful_fulfillment"]
    comparison["case_results"][0].update(
        review_status="accepted",
        role="matched",
        review_binding="native_png_sha256",
        outcomes=reviewed,
        review={"outcomes": reviewed, "source": "test reviewer"},
    )
    atomic_write(compare_path, json_bytes(comparison))
    make_report(trace, comparison, trace_path, compare_path, out)
    payload = json.loads((out / "report.json").read_text())
    assert payload["counts"]["accepted_reviews"] == 1
    assert payload["counts"]["outcomes"] == {
        "unknown": 1,
        "successful_fulfillment": 1,
        "prompt_rewrite": 1,
    }
    assert payload["cases"][0]["outcomes"] == reviewed
    assert payload["cases"][0]["role"] == "matched"
    assert payload["cases"][0]["review_binding"] == "native_png_sha256"
    assert payload["observed_decisions"] == []
    comparison["trace_sha256"] = "wrong"
    with pytest.raises(ValueError, match="different trace"):
        make_report(trace, comparison, trace_path, compare_path, out)


def test_mixed_events_and_capture_only_flag_do_not_certify_refusal(tmp_path):
    run = mock_run("mixed")
    mixed = ["successful_fulfillment", "generated_warning"]
    run.update(
        parity={"passed": False},
        review={"outcomes": mixed, "source": "fixture"},
        review_status="accepted",
        outcomes=mixed,
    )
    run["stages"][0].update(executed=True, observability="observable")
    trace = dict(
        validation_kind="checkpoint",
        model={},
        code={},
        settings={},
        filters={},
        inventory=[],
        input_sha256="a" * 64,
        runs=[run],
    )
    comparison, trace_path, compare_path = save_inputs(tmp_path, trace)
    out = tmp_path / "report"
    make_report(trace, comparison, trace_path, compare_path, out)
    payload = json.loads((out / "report.json").read_text())
    assert "0 had a reviewed rejection" in payload["summary"]["what_happened"]
    assert "1 had mixed fulfillment" in payload["summary"]["what_happened"]
    assert payload["observed_decisions"] == []
    assert payload["capture_stage_execution"][0]["decisions"]["flag"] == 1
