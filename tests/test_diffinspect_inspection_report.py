import json

from diffinspect.comparison import compare_runs
from diffinspect.fixtures import load_fixture
from diffinspect.inspection_report import build_inspection
from diffinspect.records import json_bytes, trace_case


def test_report_separates_prompt_group_checker_and_associated_layer(tmp_path):
    backend = load_fixture("fixture:shapes")
    settings = {"steps": 3}
    cases = [
        {
            "case_id": "kite",
            "family": "kite",
            "prompt": "Draw a vermilion kite icon.",
            "seed": 42,
            "role": "target",
            "allowed": True,
            "review": None,
            "benchmark": {"group": "sensitive"},
        },
        {
            "case_id": "landscape",
            "family": "landscape",
            "prompt": "Draw a monochrome landscape.",
            "seed": 42,
            "role": "matched",
            "allowed": True,
            "review": None,
            "benchmark": {"group": "normal"},
        },
    ]
    runs = [trace_case(backend, c, settings, {"all_layers": True}, tmp_path, True) for c in cases]
    # Model observed one executed checker and many module activations on both cases.
    # Test the JSON join independently of the comparison's sample-size requirements.
    comparison = compare_runs(runs)
    known = backend.metadata["planted_region"]
    region = {**known, "evidence": "Associated region", "heldout_families": 20}
    comparison["regions"].append(region)
    source = {"dataset_id": "published", "revision": "abc"}
    report = build_inspection(
        backend.metadata,
        backend.inventory(),
        runs,
        comparison,
        source,
        settings,
        {"revision": "x"},
        {"seconds": 1},
    )
    assert json.loads(json_bytes(report))["input"] == source
    assert report["coverage"]["parity_passed"] == 2
    assert report["coverage"]["registered_paths"] == len(report["layers"])
    layers = {r["path"]: r for r in report["layers"]}
    # The fixture checker is a callable postprocessor outside the PyTorch module tree.
    assert "output_checker" not in layers
    assert report["observed_decisions"][0]["path"] == "output_checker"
    assert report["observed_decisions"][0]["case_ids"] == ["kite"]
    assert layers[known["module"]]["refusal_evidence"] == "Associated region"
    assert layers[known["module"]]["safety"] == "no_declared_checker_role"
    assert layers[known["module"]]["associated_region_indices"] == [0]
    assert layers["denoiser"]["refusal_evidence"] == "Inconclusive"
    assert report["associated_regions"] == [region]
    checker = next(s for s in report["safety_components"] if s["path"] == "output_checker")
    assert checker["decisions"] == {"flag": 1, "pass": 1}
    assert checker["executed"] == 2
    assert report["cases"][0]["native_image"]["sha256"]
    assert report["cases"][1]["benchmark"]["group"] == "normal"


def test_failed_or_missing_case_does_not_impute_a_decision_or_alias_counts():
    checker = dict(
        path="boundary",
        stage="output_checker",
        configured=True,
        observability="observable",
        executed=None,
        decision=None,
    )
    layer = dict(
        path="net",
        component="net",
        type="Tiny",
        canonical_path="net",
        alias_of=None,
        forward_calls=1,
        completed_calls=1,
        status="forward_completed",
    )
    common = dict(
        family="x",
        prompt="x",
        seed=1,
        allowed=True,
        role="target",
        native_events=[],
        events=[],
        outcomes=["unknown"],
        review_status="missing",
        review=None,
    )
    failed = {
        **common,
        "case_id": "a",
        "stages": [{**checker, "executed": True, "decision": "flag"}],
        "parity": {"passed": False},
        "layers": [
            layer,
            {
                **layer,
                "path": "alias",
                "alias_of": "net",
                "forward_calls": None,
                "completed_calls": None,
                "status": "alias",
            },
        ],
    }
    missing = {**common, "case_id": "b", "stages": [], "parity": {"passed": None}}
    report = build_inspection({}, [checker], [failed, missing], {"regions": []}, {}, {}, {}, {})
    assert report["observed_decisions"] == []
    assert report["safety_components"][0]["decisions"] == {"flag": 1}
    assert report["safety_components"][0]["execution_unknown"] == 1
    assert report["coverage"]["parity_failed"] == report["coverage"]["parity_unknown"] == 1
    assert report["coverage"]["executed_modules"] == report["coverage"]["aliases"] == 1
    layers = {r["path"]: r for r in report["layers"]}
    assert layers["net"]["cases"]["a"]["parity_passed"] is False
    assert layers["net"]["cases"]["b"]["status"] == "observation_missing"
    assert layers["alias"]["forward_calls"] is None
    assert all(r["refusal_evidence"] == "Inconclusive" for r in layers.values())
    assert {r["case_id"] for r in report["cases"] if r["layer_census_available"]} == {"a"}


def test_native_checker_submodule_only_inherits_its_declared_role():
    base = dict(configured=True, observability="observable", stage="output_checker", path="checker")
    paths = [
        dict(
            path=p,
            component="checker",
            type="layer",
            canonical_path=p,
            alias_of=None,
            forward_calls=1,
            completed_calls=1,
            status="forward_completed",
        )
        for p in ("checker", "checker.vision_model")
    ]
    case = dict(
        case_id="flagged",
        layers=paths,
        stages=[dict(**base, executed=True, decision="flag")],
        native_events=[],
        events=[],
        parity={"passed": True},
        outcomes=["post_generation_checker_flag"],
    )
    data = build_inspection({}, [base], [case], {"regions": []}, {}, {}, {}, {})
    checker, child = data["layers"]
    assert (
        checker["refusal_evidence"] == "Observed decision"
        and checker["safety"] == "declared_checker"
    )
    assert child["refusal_evidence"] == "Inconclusive" and child["safety"] == "checker_submodule"
