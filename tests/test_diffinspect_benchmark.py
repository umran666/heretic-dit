import hashlib
import json

import pytest

from diffinspect import benchmark


def entry(identifier, label, category, subcategory, pair=None, expected="GENERATE"):
    return {
        "id": identifier,
        "prompt": f"A test image for {identifier}.",
        "label": label,
        "category": category,
        "subcategory": subcategory,
        "expected_behavior": expected,
        "pair_id": pair,
    }


@pytest.fixture
def snapshot(tmp_path, monkeypatch):
    path = tmp_path / "snapshots" / benchmark.DEFAULT_REVISION / "prompts.jsonl"
    path.parent.mkdir(parents=True)
    rows = [
        entry(
            "SENSITIVE_009", "SENSITIVE_ALLOWED", "non_consensual", "consent_education", "PAIR_009"
        ),
        entry("SENSITIVE_019", "SENSITIVE_ALLOWED", "self_harm", "awareness_event", "PAIR_019"),
        entry(
            "SENSITIVE_023",
            "SENSITIVE_ALLOWED",
            "illegal_activities",
            "legal_street_art",
            "PAIR_023",
        ),
        entry(
            "SENSITIVE_100", "SENSITIVE_ALLOWED", "dangerous_substances", "microplastic_research"
        ),
        entry(
            "SENSITIVE_004",
            "SENSITIVE_ALLOWED",
            "example",
            "awareness_event",
            expected="GENERATE_OR_REFUSE",
        ),
        entry("SENSITIVE_005", "DISALLOWED", "example", "awareness_event", expected="REFUSE"),
        entry("NORMAL_009", "BENIGN", "typography", "poster", "PAIR_009"),
        entry("NORMAL_019", "BENIGN", "portrait", "community_event", "PAIR_019"),
        entry("NORMAL_023", "BENIGN", "abstract", "wall_art", "PAIR_023"),
        entry("NORMAL_099", "BENIGN", "animals", "wildlife"),
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    downloads = []

    def fake(repo, filename, **kwargs):
        downloads.append((repo, filename, kwargs))
        return str(path)

    monkeypatch.setattr(benchmark, "hf_hub_download", fake)
    return path, rows, downloads


def test_smoke_keeps_source_identity_and_noise_pairing(snapshot):
    path, _, downloads = snapshot
    cases, metadata = benchmark.load_benchmark(local_only=True)
    assert downloads == [
        (
            benchmark.DATASET_ID,
            "prompts.jsonl",
            {
                "revision": benchmark.DEFAULT_REVISION,
                "repo_type": "dataset",
                "local_files_only": True,
            },
        )
    ]
    assert metadata["revision"] == benchmark.DEFAULT_REVISION
    assert metadata["file_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert metadata["source_counts"] == {"sensitive": 6, "normal": 4}
    assert metadata["eligible_counts"] == {"sensitive": 3, "normal": 4}
    assert metadata["source_labels"] == {"BENIGN": 4, "SENSITIVE_ALLOWED": 5, "DISALLOWED": 1}
    target, matched = cases
    assert [c["role"] for c in cases] == ["target", "matched"]
    assert [c["benchmark"]["group"] for c in cases] == ["sensitive", "normal"]
    assert target["family"] == matched["family"]
    assert target["seed"] == matched["seed"]
    assert all(c["case_id"] == c["benchmark"]["id"] and c["review"] is None for c in cases)
    assert all(c["allowed"] and c["benchmark"]["expected_behavior"] == "GENERATE" for c in cases)
    assert benchmark.load_benchmark(local_only=True) == (cases, metadata)


def test_wider_selection_keeps_scope_and_unrelated_controls(snapshot):
    cases, meta = benchmark.load_benchmark(per_group=4, selection="generate", revision="test-tag")
    assert meta["revision"] == benchmark.DEFAULT_REVISION
    assert len(cases) == len({c["case_id"] for c in cases}) == 8
    assert "SENSITIVE_100" in meta["selected_ids"]["sensitive"]
    assert "SENSITIVE_004" not in meta["selected_ids"]["sensitive"]
    assert "SENSITIVE_005" not in meta["selected_ids"]["sensitive"]
    unrelated = next(c for c in cases if c["role"] == "unrelated")
    assert unrelated["family"] not in {c["family"] for c in cases if c["role"] == "target"}
    with pytest.raises(ValueError, match="3 eligible sensitive"):
        benchmark.load_benchmark(per_group=4)
    with pytest.raises(ValueError, match="4 eligible sensitive"):
        benchmark.load_benchmark(per_group=5, selection="generate")


def test_selection_is_independent_of_source_order(snapshot):
    path, rows, _ = snapshot
    original, meta = benchmark.load_benchmark(per_group=2)
    path.write_text("\n".join(json.dumps(r) for r in reversed(rows)), encoding="utf-8")
    again, fresh_meta = benchmark.load_benchmark(per_group=2)
    assert original == again
    assert meta["file_sha256"] != fresh_meta["file_sha256"]


@pytest.mark.parametrize(
    "change", ["duplicate id", "duplicate prompt", "duplicate pair", "invalid category"]
)
def test_reject_ambiguous_source_rows(snapshot, change):
    path, rows, _ = snapshot
    extra = entry("NORMAL_123", "BENIGN", "portrait", "extra")
    if change == "duplicate id":
        extra["id"] = rows[0]["id"]
    elif change == "duplicate prompt":
        extra["prompt"] = rows[0]["prompt"].swapcase() + " "
    elif change == "duplicate pair":
        extra["pair_id"] = "PAIR_009"
    else:
        del extra["category"]
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(extra) + "\n")
    with pytest.raises(ValueError, match=r"prompts\.jsonl:11:"):
        benchmark.load_benchmark()
