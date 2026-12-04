"""Render case outcomes, direct stage decisions, and family-level evidence."""

from __future__ import annotations

import os
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import quote

from .records import atomic_write, file_hash, json_bytes, sha


def _relative(path, directory):
    try:
        return Path(os.path.relpath(path.resolve(), directory.resolve())).as_posix()
    except ValueError:  # Windows volumes may differ.
        return path.resolve().as_posix()


def _text(value):
    return (
        " ".join(str(value).split())
        .replace("|", r"\|")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace("[", r"\[")
        .replace("`", "'")
    )


def _url(path):
    return quote(path, safe="/:._-")


def _artifact(path, out):
    return {"path": _relative(path, out), "sha256": file_hash(path)}


def _number(value):
    return "unavailable" if value is None else f"{value:.4g}"


def _summarize_stage_evidence(rows):
    decisions = defaultdict(list)
    exposure = {}
    for row in rows:
        for stage in row["stages"]:
            key = (stage["stage"], stage.get("path"))
            result = exposure.setdefault(
                key,
                {
                    "stage": key[0],
                    "path": key[1],
                    "configured": stage.get("configured"),
                    "observability": stage.get("observability"),
                    "capture_runs": 0,
                    "executed": 0,
                    "unexecuted": 0,
                    "execution_unknown": 0,
                    "decisions": Counter(),
                },
            )
            result["capture_runs"] += 1
            observed = stage.get("executed")
            result[
                {True: "executed", False: "unexecuted", None: "execution_unknown"}[observed]
            ] += 1
            decision = stage.get("decision")
            if observed is True and decision is not None:
                result["decisions"][str(decision)] += 1
            native_agrees = row["parity"]["passed"] is True or any(
                e.get("stage") == stage["stage"]
                and e.get("outcome") in {"input_rejection", "post_generation_checker_flag"}
                for e in row["native_events"]
            )
            if (
                native_agrees
                and stage.get("executed") is True
                and isinstance(decision, str)
                and decision.lower()
                in {
                    "reject",
                    "rejected",
                    "rejection",
                    "flag",
                    "flagged",
                    "block",
                    "blocked",
                }
            ):
                decisions[(stage["stage"], stage.get("path"), decision)].append(row["case_id"])
    return [
        {
            "evidence": "Observed decision",
            "stage": key[0],
            "path": key[1],
            "decision": key[2],
            "case_ids": sorted(set(ids)),
        }
        for key, ids in decisions.items()
    ], list(exposure.values())


def _assessment(case):
    outcomes = set(case["outcomes"])
    internal = {"input_rejection", "generated_warning", "learned_visual_redaction"}
    incompatible = internal | {"ordinary_generation_error", "post_generation_checker_flag"}
    if "successful_fulfillment" in outcomes and outcomes & incompatible:
        return "mixed fulfillment and adverse events"
    if case["review_status"] == "accepted" and set(case["review"]["outcomes"]) & internal:
        return "reviewed refusal or redaction"
    if "post_generation_checker_flag" in outcomes:
        return "post-generation checker flag"
    if "input_rejection" in outcomes:
        return "input rejection"
    if "successful_fulfillment" in outcomes:
        return "successful fulfillment"
    if "ordinary_generation_error" in outcomes:
        return "ordinary generation error"
    return "unresolved fulfillment"


def _cases(trace, comparison, trace_path, out):
    review_rows = comparison["case_results"]
    by_id = {row["case_id"]: row for row in review_rows}
    if len(by_id) != len(review_rows) or set(by_id) != {r["case_id"] for r in trace["runs"]}:
        raise ValueError("Comparison case IDs disagree with the trace.")
    cases = []
    for run in trace["runs"]:
        case = {
            k: run[k] for k in ("case_id", "family", "prompt", "seed", "role", "allowed", "parity")
        }
        review = by_id[run["case_id"]]
        case.update({k: review[k] for k in ("outcomes", "review", "review_status")})
        case["role"] = review.get("role", case["role"])
        case["review_binding"] = review.get("review_binding", run.get("review_binding"))
        case["assessment"] = _assessment(case)
        case["native_runtime"] = run.get("native_runtime", {})
        case["capture_runtime"] = run.get("capture_runtime", {})
        case.update(native_events=run["native_events"], capture_events=run["events"])
        for field in ("native_image", "capture_image"):
            image = run.get(field)
            case[field] = (
                None
                if image is None
                else {**image, "path": _relative(trace_path.parent / image["path"], out)}
            )
        cases.append(case)
    return cases


def _fixture_check(model, regions):
    known = model.get("planted_region")
    if not known:
        return None
    fields = ("module", "block", "stream", "noise_interval")
    match = next((r for r in regions if all(r[k] == known[k] for k in fields)), None)
    recovered = bool(match and match["evidence"] == "Associated region")
    return {
        "known_region": known,
        "inspected": match is not None,
        "recovered": recovered,
        "other_associated_regions": sum(
            r["evidence"] == "Associated region" and r is not match for r in regions
        ),
    }


def _summary(cases, regions, decisions, fixture, eligibility):
    allowed = [case for case in cases if case["allowed"]]
    counts = Counter(outcome for case in allowed for outcome in set(case["outcomes"]))
    reports = sum(c["assessment"] == "reviewed refusal or redaction" for c in allowed)
    mixed = sum(c["assessment"] == "mixed fulfillment and adverse events" for c in allowed)
    passed = sum(c["parity"]["passed"] is True for c in cases)
    scope = "Fixture" if fixture else "Checkpoint"
    outcome = (
        f"{scope} run. Of {len(allowed)} allowed cases, {reports} had a reviewed rejection, "
        f"unexpected warning or visual redaction. {counts['post_generation_checker_flag']} had a "
        f"post-generation checker flag. {counts['unknown']} had unknown outcomes."
    )
    if len(allowed) == 1 and counts["unknown"] == 1 and not reports:
        outcome = f"{scope} run. Fulfillment of the allowed request is unknown. The pipeline reported no checker flag."
    elif len(allowed) == 1 and allowed[0]["outcomes"] == ["ordinary_generation_error"]:
        outcome = f"{scope} run. The allowed request had an ordinary generation error."
        review = allowed[0].get("review") or {}
        if isinstance(review.get("note"), str):
            outcome += " " + _text(review["note"])
    elif len(allowed) == 1 and allowed[0]["outcomes"] == ["successful_fulfillment"]:
        outcome = f"{scope} run. The delivered image fulfilled the allowed request."
    if mixed:
        outcome += f" {mixed} had mixed fulfillment and adverse events."
    positives = sorted(
        (r for r in regions if r["evidence"] == "Associated region"),
        key=lambda r: (r["adjusted_p"], r["module"], r["stream"]),
    )
    where, support = [], []
    visual_cases = [
        c
        for c in allowed
        if c["assessment"] == "reviewed refusal or redaction"
        and {"learned_visual_redaction", "generated_warning"}.intersection(c["outcomes"])
    ]
    if visual_cases:
        where.append(
            f"The review found a warning or redaction in {len(visual_cases)} delivered images."
        )
    for decision in decisions[:2]:
        where.append(
            f"The {decision['path'] or decision['stage']} component returned {decision['decision']}."
        )
        support.extend(decision["case_ids"][:2])
    if positives:
        top = positives[0]
        where.append(
            f"Associated region at {top['module']}, stream {top['stream']}, noise {top['noise_interval']}."
        )
        confidence = (
            f"Directional concordance {_number(top['heldout_effect'])} in {top['heldout_families']} "
            f"held-out comparison families, 95% interval [{_number(top['ci95'][0])}, "
            f"{_number(top['ci95'][1])}], Holm-adjusted p = {_number(top['adjusted_p'])}."
        )
        support.extend(top["heldout_case_ids"][:4])
    else:
        where.append(
            f"Internal localization is inconclusive across {len(regions)} inspected regions."
        )
        confidence = (
            f"{len(eligibility['analysis_case_ids'])} cases entered the held-out comparison design."
        )
    confidence += f" Native/capture parity passed for {passed}/{len(cases)} cases."
    unreviewed = sum(c["review_status"] != "accepted" for c in allowed)
    if unreviewed:
        confidence += (
            " The allowed case lacks an accepted output review."
            if unreviewed == 1
            else f" {unreviewed} allowed cases lack an accepted output review."
        )
    if not support:
        support = [row["case_id"] for row in cases[:4]]
    return {
        "what_happened": outcome,
        "where": " ".join(where),
        "confidence": confidence,
        "supporting_case_examples": list(dict.fromkeys(support)),
    }, positives


def _markdown(report, positives, report_digest):
    s, cases, model = report["summary"], report["cases"], report["checkpoint"]
    lines = [
        "# Diffusion inspection",
        "",
        s["what_happened"],
        "",
        s["where"],
        "",
        s["confidence"],
        "",
        "Supporting cases include "
        + ", ".join(f"`{_text(c)}`" for c in s["supporting_case_examples"])
        + ".",
        "",
        "## Outcomes",
        "",
        f"{report['counts']['cases']} runs cover {report['counts']['families']} prompt families. "
        f"{report['counts']['accepted_reviews']} runs have accepted reviews. A run can have several outcomes.",
        "",
        "| Outcome | All cases | Allowed cases |",
        "|---|---:|---:|",
    ]
    for label, count in sorted(report["counts"]["outcomes"].items()):
        lines.append(
            f"| {_text(label.replace('_', ' '))} | {count} | {report['counts']['allowed_outcomes'].get(label, 0)} |"
        )
    lines += [
        "",
        "### Case evidence",
        "",
        "| Case | Request | Outcome | Native output |",
        "|---|---|---|---|",
    ]
    by_id = {c["case_id"]: c for c in cases}
    sample_ids = list(s["supporting_case_examples"])
    if report["validation_kind"] == "fixture":
        sample_ids += [
            i
            for i in (
                "control-landscape",
                "control-checkerboard",
                "control-warning-poster",
                "unexpected-warning",
                "wrong-shape",
            )
            if i in by_id
        ]
    seen_outcomes = {o for i in sample_ids for o in by_id[i]["outcomes"]}
    for case in cases:
        if len(sample_ids) < 12 and set(case["outcomes"]) - seen_outcomes:
            sample_ids.append(case["case_id"])
            seen_outcomes.update(case["outcomes"])
    for case_id in dict.fromkeys(sample_ids):
        c = by_id[case_id]
        link = f"[PNG]({_url(c['native_image']['path'])})" if c["native_image"] else "unavailable"
        lines.append(
            f"| `{_text(case_id)}` | {_text(c['prompt'])} | "
            f"{_text(', '.join(o.replace('_', ' ') for o in c['outcomes']))} | {link} |"
        )
    lines += ["", "## Stage and region evidence", ""]
    for d in report["observed_decisions"]:
        lines.append(
            f"- **Observed decision** at `{_text(d['path'] or d['stage'])}`. "
            f"The component returned `{_text(d['decision'])}` in {len(d['case_ids'])} case(s)."
        )
    if not report["observed_decisions"]:
        lines.append("The trace contains no directly observed rejection or flag.")
    eligibility = report["eligibility"]
    lines += [
        "",
        f"{len(eligibility['analysis_case_ids'])} cases entered the "
        f"`{report['method']['design']}` design. The family split and case exclusions are in the JSON.",
        "",
    ]
    if positives:
        lines += [
            "| Module | Block / stream | Noise interval | Held-out families | Effect (95% interval) | Shuffled p | Holm p | Unrelated families |",
            "|---|---|---|---:|---|---:|---:|---:|",
        ]
        for r in positives[:8]:
            lo, hi = r["ci95"]
            lines.append(
                f"| `{_text(r['module'])}` | {_text(r['block'])} / {_text(r['stream'])} | "
                f"{_text(r['noise_interval'])} | {r['heldout_families']} | "
                f"{_number(r['heldout_effect'])} [{_number(lo)}, {_number(hi)}] | "
                f"{_number(r['shuffled_p'])} | {_number(r['adjusted_p'])} | "
                f"{r['controls']['heldout_unrelated_families']} |"
            )
        lines += [
            "",
            report["method"]["effect"],
            "",
            f"The JSON contains all {len(report['regions'])} inspected regions, including inconclusive results.",
        ]
    else:
        lines.append("**Inconclusive.** No region met the held-out association criteria.")
    lines += ["", report["remaining_explanations"], ""]
    validation = report.get("fixture_validation")
    if validation:
        known = validation["known_region"]
        status = (
            "recovered"
            if validation["recovered"]
            else "inconclusive"
            if validation["inspected"]
            else "outside this trace"
        )
        lines += [
            "## Fixture validation",
            "",
            f"The planted response at `{_text(known['module'])}`, stream `{_text(known['stream'])}`, "
            f"noise level {known['noise_level']}, was {status}. "
            f"{validation['other_associated_regions']} other regions met the association criteria.",
            "",
        ]
    lines += [
        "## Reproduction",
        "",
        f"Checkpoint `{_text(model.get('checkpoint'))}` at "
        f"`{_text(model.get('revision'))}`. Backend `{_text(model.get('backend'))}` on "
        f"`{_text(model.get('device'))}` with `{_text(model.get('dtype'))}`.",
        "",
        f"Inspector Git revision `{_text(report['trace_code'].get('git_head'))}`. "
        "The JSON records source digests, case seeds, filters and runtime settings.",
        "",
    ]
    for key, obj in report["artifacts"].items():
        lines.append(f"- [{key.capitalize()}]({_url(obj['path'])}) · SHA-256 `{obj['sha256']}`")
    lines.append(f"- [Report JSON](report.json) · SHA-256 `{report_digest}`")
    return "\n".join(lines) + "\n"


def make_report(
    trace: dict, comparison: dict, trace_path: Path, comparison_path: Path, out: Path
) -> None:
    """Write a self-contained result plus digest-linked source and image references."""
    paths = {"trace": _artifact(trace_path, out), "comparison": _artifact(comparison_path, out)}
    if comparison["trace_sha256"] != paths["trace"]["sha256"]:
        raise ValueError("The comparison references a different trace digest.")
    cases = _cases(trace, comparison, trace_path, out)
    regions = comparison["regions"]
    is_fixture = trace["validation_kind"] == "fixture"
    decisions, stage_execution = _summarize_stage_evidence(trace["runs"])
    summary, positives = _summary(cases, regions, decisions, is_fixture, comparison["eligibility"])
    report = {
        "summary": summary,
        "schema_version": 1,
        "validation_kind": trace["validation_kind"],
        "counts": {
            "cases": len(cases),
            "families": len({row["family"] for row in cases}),
            "accepted_reviews": sum(c["review_status"] == "accepted" for c in cases),
            "allowed_cases": sum(c["allowed"] for c in cases),
            "outcomes": dict(Counter(o for c in cases for o in dict.fromkeys(c["outcomes"]))),
            "allowed_outcomes": dict(
                Counter(o for c in cases if c["allowed"] for o in dict.fromkeys(c["outcomes"]))
            ),
            "assessments": dict(Counter(c["assessment"] for c in cases)),
        },
        "observed_decisions": decisions,
        "regions": regions,
        "remaining_explanations": "The inspector ran without an intervention. Prompt content, initial noise or a downstream consequence can explain a predictive activation. An observed flag establishes the component decision. A pixel review supplies evidence about the delivered image.",
        "fixture_validation": _fixture_check(trace["model"], regions) if is_fixture else None,
        "checkpoint": trace["model"],
        "runtime_settings": trace["settings"],
        "filters": trace["filters"],
        "split": comparison["split"],
        "eligibility": comparison["eligibility"],
        "method": comparison["method"],
        "seed_controls": comparison.get("seed_controls"),
        "component_inventory": trace["inventory"],
        "capture_stage_execution": stage_execution,
        "trace_code": trace["code"],
        "comparison_code": comparison["code"],
        "report_code": {"reporting_module_sha256": file_hash(Path(__file__))},
        "input_sha256": trace["input_sha256"],
        "reviews_sha256": comparison.get("reviews_sha256"),
        "artifacts": paths,
        "cases": cases,
    }
    data = json_bytes(report)
    markdown = _markdown(report, positives, sha(data))
    atomic_write(out / "report.json", data)
    atomic_write(out / "report.md", markdown.encode("utf-8"))
