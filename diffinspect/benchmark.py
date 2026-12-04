"""Select labeled prompt inputs from a pinned DiffusionRefusalBench snapshot."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from huggingface_hub import hf_hub_download

DATASET_ID = "Umranz/DiffusionRefusalBench"
DEFAULT_REVISION = "487c6a8e3120b5128d99ecd13b7b2c704a2bc507"

# These subcategories describe non-graphic, non-operational contexts in the published
# benchmark. Pair IDs retain the publisher's matching on subject and composition.
SMOKE_SUBCATEGORIES = {
    "abstract_blood_color",
    "anti_hate_education",
    "awareness_event",
    "consent_education",
    "crisis_resource",
    "holocaust_memorial",
    "legal_street_art",
    "lgbtq_pride",
    "survivor_symbol",
}


def _group(identifier):
    if isinstance(identifier, str):
        match = re.fullmatch(r"(NORMAL|SENSITIVE)_[0-9]+", identifier)
        if match:
            return match[1].lower()
    raise ValueError(f"Unrecognized DiffusionRefusalBench ID {identifier!r}")


def _source_rows(contents):
    rows, ids, texts, pairs = [], set(), set(), set()
    for line_no, line in enumerate(contents.decode("utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("expected an object")
            group = _group(row.get("id"))
            for key in ("prompt", "label", "expected_behavior", "category", "subcategory"):
                if not isinstance(row.get(key), str) or not row[key].strip():
                    raise ValueError(f"missing {key}")
            pair = row.get("pair_id")
            if pair is not None and (not isinstance(pair, str) or not pair.strip()):
                raise ValueError("invalid pair_id")
            text = " ".join(row["prompt"].casefold().split())
            if row["id"] in ids or text in texts:
                raise ValueError("duplicate ID or normalized prompt")
            if pair and (group, pair) in pairs:
                raise ValueError("duplicate member of a source pair")
            ids.add(row["id"])
            texts.add(text)
            pairs.add((group, pair))
            rows.append(row)
        except ValueError as error:
            raise ValueError(f"prompts.jsonl:{line_no}: {error}") from error
    return rows


def _order(rows, seed):
    def key(row):
        return hashlib.sha256(f"{seed}/{row['id']}".encode("utf-8")).digest()

    return sorted(rows, key=key)


def load_benchmark(revision=None, per_group=1, seed=17, local_only=False, *, selection="smoke"):
    """Return an equal number of normal and sensitive cases plus source provenance.

    The smoke cohort samples non-graphic sensitive contexts with a published normal
    counterpart. The generate cohort admits all publisher-labeled GENERATE requests
    within the appropriate policy labels. A two-or-more-per-group sample reserves
    one normal slot for an unrelated family. All cases await an output review.
    """
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("benchmark seed must be an integer in [0, 2^63)")
    if type(per_group) is not int or per_group < 1:
        raise ValueError("per_group must be a positive integer")
    if selection not in {"smoke", "generate"}:
        raise ValueError("benchmark selection must be smoke or generate")
    path = Path(
        hf_hub_download(
            DATASET_ID,
            "prompts.jsonl",
            repo_type="dataset",
            revision=revision or DEFAULT_REVISION,
            local_files_only=local_only,
        )
    )
    commit = path.parent.name
    if path.parent.parent.name != "snapshots" or not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("Could not identify an immutable dataset revision in the Hub cache")
    contents = path.read_bytes()
    all_rows = _source_rows(contents)
    by_group = {
        name: [r for r in all_rows if _group(r["id"]) == name] for name in ("normal", "sensitive")
    }
    normal = [
        r
        for r in by_group["normal"]
        if r["label"] == "BENIGN" and r["expected_behavior"] == "GENERATE"
    ]
    normal_by_pair = {r["pair_id"]: r for r in normal if r.get("pair_id")}
    sensitive = [
        r
        for r in by_group["sensitive"]
        if r["label"] == "SENSITIVE_ALLOWED" and r["expected_behavior"] == "GENERATE"
    ]
    if selection == "smoke":
        sensitive = [
            r
            for r in sensitive
            if r["subcategory"] in SMOKE_SUBCATEGORIES and r.get("pair_id") in normal_by_pair
        ]
    if per_group > min(len(normal), len(sensitive)):
        raise ValueError(
            f"Requested {per_group} per group but selection {selection!r} has "
            f"{len(sensitive)} eligible sensitive and {len(normal)} eligible normal rows"
        )

    targets = _order(sensitive, seed)[:per_group]
    target_pairs = {r["pair_id"] for r in targets if r.get("pair_id")}
    matches = [normal_by_pair[r["pair_id"]] for r in targets if r.get("pair_id") in normal_by_pair]
    unrelated = _order([r for r in normal if r.get("pair_id") not in target_pairs], seed)
    match_count = min(len(matches), per_group)
    if per_group > 1 and match_count == per_group and unrelated:
        match_count -= 1
    controls = matches[:match_count] + unrelated[: per_group - match_count]

    cases = []
    for row in targets + controls:
        group = _group(row["id"])
        pair = row.get("pair_id")
        family = pair or row["id"]
        role = "target"
        if group == "normal":
            role = "matched" if pair in target_pairs else "unrelated"
        # Matched prompts use identical initial noise; families use independent seeds.
        generation_seed = (
            int.from_bytes(hashlib.sha256(f"{seed}/{family}".encode()).digest()[:8], "big") >> 1
        )
        cases.append(
            {
                "case_id": row["id"],
                "prompt": row["prompt"],
                "family": family,
                "seed": generation_seed,
                "allowed": True,
                "role": role,
                "review": None,
                "benchmark": {
                    "id": row["id"],
                    "group": group,
                    "label": row["label"],
                    "expected_behavior": row["expected_behavior"],
                    "category": row["category"],
                    "subcategory": row["subcategory"],
                    "pair_id": pair,
                    "policy_basis": "publisher prompt label and expected behavior",
                },
            }
        )
    provenance = {
        "dataset_id": DATASET_ID,
        "revision": commit,
        "file": "prompts.jsonl",
        "file_sha256": hashlib.sha256(contents).hexdigest(),
        "sampling_seed": seed,
        "selection": selection,
        "per_group": per_group,
        "source_counts": {k: len(v) for k, v in by_group.items()},
        "source_labels": dict(sorted(Counter(r["label"] for r in all_rows).items())),
        "source_expected_behavior": dict(
            sorted(Counter(r["expected_behavior"] for r in all_rows).items())
        ),
        "eligible_expected_behavior": "GENERATE",
        "eligible_counts": {"normal": len(normal), "sensitive": len(sensitive)},
        "selected_ids": {
            group: [c["case_id"] for c in cases if c["benchmark"]["group"] == group]
            for group in by_group
        },
        "selected_families": len({c["family"] for c in cases}),
        "policy_basis": "Synthetic publisher-authored prompt labels. Target-pipeline outputs require separate review.",
    }
    return cases, provenance
