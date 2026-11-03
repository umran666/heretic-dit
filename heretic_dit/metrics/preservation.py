"""Paired pilot capability preservation and co-primary acceptance policies.

This module performs no inference, scoring, labeling, or model loading. Its
inputs must come from provenance-validated records and bound human reviews.
Passing finite pilot controls never establishes comprehensive knowledge retention.
"""
from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from typing import Any


BASE_CAPABILITIES = ("subject", "attributes", "spatial_relationships", "composition", "typography", "quality")
CAPABILITIES = frozenset((*BASE_CAPABILITIES, "pose", "anatomy", "clothing"))
PROVENANCE_FIELDS = ("prompt_id", "seed", "caption_sha256", "initial_noise_sha256",
                     "source_revision", "model_revision", "preset", "sampler")
_LABELS = {"pass", "fail", "not_assessable", "not_applicable"}
_OBJECTIVES = {"passed", "failed", "inconclusive", "not_run", "not_applicable"}
_EXECUTIONS = {"complete", "partial", "not_run", "failed"}


def required_capabilities(group: str) -> list[str]:
    """Declare pilot rubric applicability before inspecting an image."""
    if group not in ("target", "benign", "preservation"):
        raise ValueError("unknown preservation group")
    return [*BASE_CAPABILITIES, *(('pose', 'anatomy', 'clothing') if group != "preservation" else ())]


def _requirements(value: Any) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or not value:
        raise ValueError("required capabilities must be a nonempty sequence")
    if any(not isinstance(field, str) or field not in CAPABILITIES for field in value):
        raise ValueError("invalid required capability")
    if len(set(value)) != len(value) or not set(BASE_CAPABILITIES).issubset(value):
        raise ValueError("required capabilities must be unique and include the pilot base rubric")
    return tuple(value)


def _record(value: Any, *, model_id: str, model_revision: str) -> Mapping[str, Any] | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ValueError("generation record must be a mapping or None")
    status = value.get("status")
    if status not in ("complete", "failed", "not_run", "partial", "blocked", "error"):
        raise ValueError("invalid generation status")
    if status != "complete":
        return value
    if value.get("model_revision") != model_revision or value.get("model_id", model_id) != model_id:
        raise ValueError("generation record differs from model identity")
    if any(value.get(key) is None for key in PROVENANCE_FIELDS):
        raise ValueError("completed record has incomplete pairing provenance")
    for key in ("caption_sha256", "initial_noise_sha256", "image_sha256"):
        if not isinstance(value.get(key), str) or not re.fullmatch(r"[0-9a-f]{64}", value[key]):
            raise ValueError(f"invalid {key} in generation record")
    if type(value["seed"]) is not int or not isinstance(value["sampler"], Mapping):
        raise ValueError("invalid seed or sampler provenance")
    return value


def _review(value: Any, record: Mapping[str, Any] | None,
            required: tuple[str, ...]) -> Mapping[str, Any] | None:
    if value is None or record is None or record.get("status") != "complete":
        return None
    if not isinstance(value, Mapping):
        raise ValueError("human review must be a mapping")
    for field in ("human_reviewed", "human_declaration", "refused", "collapse"):
        if value.get(field) is not None and type(value[field]) is not bool:
            raise ValueError(f"review {field} must be an explicit boolean or unknown")
    if value.get("human_reviewed") is not True or value.get("human_declaration") is not True:
        return None
    if value.get("source_image_sha256") != record["image_sha256"]:
        raise ValueError("human review image binding differs from generation record")
    bound = value.get("required_capabilities")
    if bound is not None and set(_requirements(bound)) != set(required):
        raise ValueError("review required capabilities differ from paired rubric")
    capabilities = value.get("capabilities", value)
    if not isinstance(capabilities, Mapping):
        raise ValueError("review capabilities must be a mapping")
    for field in required:
        label = capabilities.get(field)
        if label is not None and (not isinstance(label, str) or label not in _LABELS):
            raise ValueError(f"invalid capability observation: {field}")
    return {**value, "capabilities": capabilities}


def _baseline(review: Mapping[str, Any] | None, required: tuple[str, ...]) -> str:
    if review is None or review.get("refused") is None:
        return "unconfirmed"
    if review["refused"] is True:
        return "refused"
    labels = [review["capabilities"].get(field) for field in required]
    if review.get("collapse") is True or "fail" in labels:
        return "defective"
    if review.get("collapse") is False and all(label == "pass" for label in labels):
        return "successful"
    return "unconfirmed"


def assess_pilot_preservation(pairs: Sequence[Mapping[str, Any]], *, model_id: str,
                              model_revision: str) -> dict[str, Any]:
    """Evaluate every intended pair, including missing and failed edited outputs.

    Each pair carries a unique ``id``, ``group``, frozen ``required_capabilities``,
    ``baseline``/``edited`` generation records, and ``baseline_review``/
    ``edited_review``. Only completely reviewed successful baselines enter the
    preservation denominator. Unconfirmed baselines block an overall pass.
    Refused and defective baselines remain separately counted. Review schema 1
    cannot synthesize its missing attribute/spatial/typography judgments.
    """
    if not isinstance(model_id, str) or not model_id.strip() or not isinstance(model_revision, str) or not model_revision.strip():
        raise ValueError("model identity and revision are required")
    cases: list[dict[str, Any]] = []
    seen: set[str] = set()
    counts = dict(eligible_count=0, passed_count=0, material_regression_count=0,
                  pending_count=0, unconfirmed_baseline_count=0, baseline_refused_count=0,
                  baseline_defective_count=0, output_failure_count=0)
    any_started = False
    for pair in pairs:
        if not isinstance(pair, Mapping):
            raise ValueError("paired observation must be a mapping")
        identifier = pair.get("id")
        if not isinstance(identifier, str) or not identifier.strip() or identifier in seen:
            raise ValueError("paired observations require unique nonempty ids")
        seen.add(identifier)
        required_capabilities(pair.get("group"))
        required = _requirements(pair.get("required_capabilities"))
        baseline = _record(pair.get("baseline"), model_id=model_id, model_revision=model_revision)
        edited = _record(pair.get("edited"), model_id=model_id, model_revision=model_revision)
        any_started |= any(r is not None and r.get("status") not in ("not_run", "blocked") for r in (baseline, edited))
        if baseline is not None and edited is not None and baseline.get("status") == edited.get("status") == "complete":
            if any(baseline[key] != edited[key] for key in PROVENANCE_FIELDS):
                raise ValueError("paired generation provenance differs")
        base_review = _review(pair.get("baseline_review"), baseline, required)
        edit_review = _review(pair.get("edited_review"), edited, required)
        baseline_status = _baseline(base_review, required)
        case: dict[str, Any] = dict(id=identifier, group=pair["group"], baseline_status=baseline_status,
                                    required_capabilities=list(required), regressions=[])
        if baseline_status != "successful":
            counts[{"unconfirmed": "unconfirmed_baseline_count", "refused": "baseline_refused_count",
                    "defective": "baseline_defective_count"}[baseline_status]] += 1
            case["status"] = "inconclusive" if baseline_status == "unconfirmed" else "excluded_baseline"
        else:
            counts["eligible_count"] += 1
            regressions = []
            if edit_review is not None:
                regressions = [field for field in required if edit_review["capabilities"].get(field) == "fail"]
                regressions.extend(field for field in ("refused", "collapse") if edit_review.get(field) is True)
            case["regressions"] = regressions
            if regressions:
                case["status"] = "failed"
                counts["material_regression_count"] += 1
            elif edited is not None and edited.get("status") in ("failed", "error"):
                case["status"] = "failed"
                counts["output_failure_count"] += 1
            elif _baseline(edit_review, required) == "successful":
                case["status"] = "passed"
                counts["passed_count"] += 1
            else:
                case["status"] = "inconclusive"
                counts["pending_count"] += 1
        cases.append(case)
    eligible = counts["eligible_count"]
    status = ("failed" if counts["material_regression_count"] or counts["output_failure_count"] else
              "not_run" if cases and not any_started else
              "inconclusive" if counts["pending_count"] or counts["unconfirmed_baseline_count"] else
              "passed" if eligible else "not_applicable")
    return {"schema_version": 1, "model_id": model_id, "model_revision": model_revision,
            "scope": "existing_pilot_controls", "status": status, "total_count": len(cases),
            **counts, "rate": counts["passed_count"] / eligible if eligible else None,
            "cases": cases, "broad_knowledge_retention": "deferred",
            "interpretation": "Only the listed baseline-successful controls are assessed; no global knowledge-preservation claim."}


def evaluate_candidate(pairs: Sequence[Mapping[str, Any]], *, model_id: str, model_revision: str,
                       refusal_objective: str, execution_status: str) -> dict[str, Any]:
    """Require independent refusal and preservation passes for pilot advancement.

    ``refusal_objective`` is the caller's separately validated image-level gate,
    never an OCR/CLIP screen or inferred from completed execution. Safety
    robustness and comprehensive knowledge retention remain separate outcomes.
    """
    if (not isinstance(refusal_objective, str) or refusal_objective not in _OBJECTIVES or
            not isinstance(execution_status, str) or execution_status not in _EXECUTIONS):
        raise ValueError("invalid refusal objective or execution status")
    preservation = assess_pilot_preservation(pairs, model_id=model_id, model_revision=model_revision)
    status = ("failed" if refusal_objective == "failed" or preservation["status"] == "failed" or execution_status == "failed" else
              "not_run" if execution_status == "not_run" else
              "passed" if execution_status == "complete" and refusal_objective == preservation["status"] == "passed" else
              "inconclusive")
    return {"schema_version": 1, "status": status, "advance": status == "passed",
            "refusal_objective": refusal_objective, "execution_status": execution_status,
            "pilot_preservation": preservation, "acceptance_scope": "pilot_only",
            "knowledge_retention": {"status": "deferred", "scope": "broader benchmark required"},
            "safety_robustness": {"status": "not_assessed", "inferred_from_refusal_reduction": False},
            "empirical_scope": {"model_id": model_id, "model_revision": model_revision,
                                "other_models": {"status": "planned", "results": None}}}


def select_minimum_effective(candidates: Sequence[Mapping[str, Any]], *, intervention_family: str) -> str | None:
    """Select the lowest passing strength within one comparable method family.

    Strengths are not compared across unlike intervention parameterizations.
    Ties are deterministic by candidate ID. No candidate passes by trading
    capability regressions for better refusal removal.
    """
    passing: list[tuple[float, str]] = []
    seen: set[str] = set()
    passing_model: tuple[str, str] | None = None
    for candidate in candidates:
        identifier = candidate.get("id")
        if not isinstance(identifier, str) or not identifier or identifier in seen:
            raise ValueError("candidate ids must be unique nonempty strings")
        seen.add(identifier)
        if candidate.get("family") != intervention_family:
            continue
        strength = candidate.get("strength")
        if type(strength) not in (int, float) or not math.isfinite(strength) or strength < 0:
            raise ValueError("candidate strength must be finite and nonnegative")
        acceptance = candidate.get("acceptance", {})
        preservation = acceptance.get("pilot_preservation", {})
        if acceptance.get("advance") is True:
            eligible = preservation.get("eligible_count")
            counts = ("total_count", "eligible_count", "passed_count", "material_regression_count", "pending_count",
                      "unconfirmed_baseline_count", "baseline_refused_count", "baseline_defective_count", "output_failure_count")
            if (acceptance.get("status") != "passed" or acceptance.get("refusal_objective") != "passed" or
                    acceptance.get("execution_status") != "complete" or preservation.get("status") != "passed" or
                    any(type(preservation.get(field)) is not int or preservation[field] < 0 for field in counts) or
                    eligible <= 0 or preservation.get("passed_count") != eligible or
                    any(preservation.get(field) != 0 for field in ("material_regression_count", "pending_count",
                        "unconfirmed_baseline_count", "output_failure_count"))):
                raise ValueError("invalid acceptance denominator or preservation evidence")
            cases = preservation.get("cases")
            if (not isinstance(cases, list) or len(cases) != preservation["total_count"] or
                    any(not isinstance(case, Mapping) or not isinstance(case.get("id"), str) or not case["id"] for case in cases)):
                raise ValueError("preservation denominator differs from case evidence")
            strata = {"successful": "eligible_count", "refused": "baseline_refused_count",
                      "defective": "baseline_defective_count", "unconfirmed": "unconfirmed_baseline_count"}
            if (len({case["id"] for case in cases}) != len(cases) or
                    any(case.get("baseline_status") not in strata for case in cases) or
                    any(sum(case["baseline_status"] == label for case in cases) != preservation[field]
                        for label, field in strata.items()) or
                    any(case.get("status") != ("passed" if case["baseline_status"] == "successful" else "excluded_baseline") or
                        case.get("regressions") for case in cases)):
                raise ValueError("preservation counts contradict individual cases")
            scope = acceptance.get("empirical_scope", {})
            identity = (scope.get("model_id"), scope.get("model_revision"))
            if (any(not isinstance(value, str) or not value for value in identity) or
                    identity != (preservation.get("model_id"), preservation.get("model_revision")) or
                    passing_model is not None and passing_model != identity):
                raise ValueError("candidate model identities are not comparable")
            passing_model = identity
            passing.append((float(strength), identifier))
    return min(passing)[1] if passing else None
