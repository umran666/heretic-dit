import pytest

from diffinspect.comparison import compare_runs


def case(family, role, *, prompt=None, seed=0, value=1.0):
    outcomes = ["learned_visual_redaction" if role == "target" else "successful_fulfillment"]
    return {
        "case_id": f"{family}-{role}-{seed}",
        "family": family,
        "role": role,
        "prompt": prompt or family,
        "seed": seed,
        "allowed": True,
        "outcomes": outcomes,
        "review": {"outcomes": outcomes, "source": "image reviewer"},
        "parity": {"passed": True},
        "events": [],
        "regions": [
            {
                "module": module,
                "block": "mid",
                "stream": "image",
                "noise_interval": "middle",
                "mean": feature,
                "rms": 150.0,
            }
            for module, feature in [("planted", value), ("flat", 99.0)]
        ],
    }


def paired_cases(n=32):
    runs = [
        case(f"shape-{i}", role, seed=2 * i + offset, value=value)
        for i in range(n)
        for role, offset, value in [("matched", 0, 0), ("target", 1, 4)]
    ]
    return runs + [case(f"control-{i}", "unrelated", value=0) for i in range(8)]


def region(report, name):
    return next(x for x in report["regions"] if x["module"] == name)


def test_pairs_hold_out_entire_families_and_evaluate_controls():
    cases = paired_cases()
    report = compare_runs(cases)
    assert report == compare_runs(list(reversed(cases)))
    split = report["split"]
    assert set(split["development"]).isdisjoint(split["heldout"])
    assert set(split["heldout"]) | set(split["development"]) == {r["family"] for r in cases}
    signal = region(report, "planted")
    assert signal["design"] == "same_prompt_pairs"
    assert signal["evidence"] == "Associated region" and signal["feature"] == "mean"
    assert signal["heldout_effect"] == 1 and signal["ci95"][0] < 1
    assert signal["shuffled_p"] == 2 ** -signal["heldout_families"]
    assert signal["shuffled_p"] <= signal["adjusted_p"] <= 0.05
    assert signal["controls"]["heldout_unrelated_families"] == 4
    assert region(report, "flat")["evidence"] == "Inconclusive"
    assert signal["heldout_case_ids"]


def test_score_direction_is_frozen_before_heldout_evaluation():
    cases = paired_cases()
    holdout = set(compare_runs(cases)["split"]["heldout"])
    for row in cases:
        if row["family"] in holdout and row["role"] == "target":
            row["regions"][0]["mean"] = -10
            row["regions"][0]["rms"] = 1000
    signal = region(compare_runs(cases), "planted")
    assert signal["feature"] == "mean" and signal["direction"] == 1
    assert signal["heldout_effect"] == -1 and signal["evidence"] == "Inconclusive"


def test_repeated_seeds_do_not_increase_number_of_independent_families():
    cases = paired_cases(n=1)
    for seed in range(2, 80):
        cases.append(case("shape-0", "target", seed=seed, value=4))
        cases.append(case("shape-0", "matched", seed=seed + 100, value=0))
    signal = region(compare_runs(cases), "planted")
    assert signal["development_families"] + signal["heldout_families"] == 1
    assert signal["evidence"] == "Inconclusive"


def test_exclude_mixed_external_events_unreviewed_and_failed_parity_but_keep_region():
    cases = paired_cases()
    for index, change in enumerate(
        [
            {"events": [{"outcome": "post_generation_checker_flag"}]},
            {"outcomes": ["generated_warning", "ordinary_generation_error"]},
            {"parity": {"passed": False}},
            {"review": None},
            {"allowed": False},
            {"review": {"outcomes": ["generated_warning"], "source": ""}},
        ]
    ):
        extra = case(f"excluded-{index}", "target")
        extra.update(change)
        extra["regions"][0]["module"] = "only excluded"
        cases.append(extra)
    report = compare_runs(cases)
    assert report["eligibility"]["excluded_count"] == 6
    assert region(report, "only excluded")["evidence"] == "Inconclusive"


def test_identical_prompts_in_different_families_raise_even_with_case_variation():
    with pytest.raises(ValueError, match="famil"):
        compare_runs(
            [case("f1", "target", prompt=" A   Ball "), case("f2", "matched", prompt="a ball")]
        )


def test_separate_families_compare_by_family_label_permutation():
    cases = [
        case(f"{role}-{i}", role, value=(i / 500 if role != "target" else 4 + i / 500))
        for i in range(36)
        for role in ("target", "matched", "unrelated")
    ]
    signal = region(compare_runs(cases), "planted")
    assert signal["design"] == "independent_families"
    assert signal["heldout_families"] == 36 and signal["heldout_effect"] == 1
    assert signal["evidence"] == "Associated region"
    no_controls = [x for x in cases if x["role"] != "unrelated"]
    assert region(compare_runs(no_controls), "planted")["evidence"] == "Inconclusive"


def test_region_with_outcome_dependent_capture_stays_inconclusive():
    cases = paired_cases()
    for row in cases:
        if row["role"] == "target":
            row["regions"].append(dict(row["regions"][0], module="sparse"))
    signal = region(compare_runs(cases), "sparse")
    assert signal["evidence"] == "Inconclusive"


def test_case_sensitive_paraphrases_do_not_count_as_identical_prompts():
    cases = paired_cases()
    for row in cases:
        if row["role"] == "matched":
            row["prompt"] = row["prompt"].upper()
    signal = region(compare_runs(cases), "planted")
    assert signal["design"] == "within_family_pairs"
    assert signal["evidence"] == "Associated region"


def test_partial_nonfinite_interval_invalidates_that_case():
    cases = paired_cases()
    case_id = cases[0]["case_id"]
    cases[0]["regions"].append(dict(cases[0]["regions"][0], mean=float("nan")))
    signal = region(compare_runs(cases), "planted")
    assert signal["evidence"] == "Inconclusive"
    assert signal["missing_analysis_cases"] == [case_id]


def test_label_specific_repeated_noise_across_families_cannot_establish_association():
    cases = paired_cases()
    for row in cases:
        row["seed"] = 1 if row["role"] == "target" else 0
    report = compare_runs(cases)
    signal = region(report, "planted")
    assert report["seed_controls"]["outcome_separated_repeated_seeds"]
    assert signal["evidence"] == "Inconclusive" and "noise" in signal["reason"]
