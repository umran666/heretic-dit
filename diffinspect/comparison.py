"""Held-out, family-level tests of association for read-only activation traces."""

from __future__ import annotations

import hashlib
import itertools
import math
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.stats import binom, rankdata

FEATURES = ("mean", "rms")
REGION_KEY = ("module", "block", "stream", "noise_interval")
INTERNAL = {"generated_warning", "learned_visual_redaction"}
SUCCESS = {"successful_fulfillment"}
ROLES = ("target", "matched", "unrelated")
PERMUTATIONS = 4095


def _exclusion(run):
    if run.get("allowed") is not True:
        return "allowed status unverified"
    if (run.get("parity") or {}).get("passed") is not True:
        return "parity failed or unavailable"
    review = run.get("review") or {}
    if not isinstance(review.get("source"), str) or not review["source"].strip():
        return "missing independent review source"
    reviewed = set(review.get("outcomes") or [])
    outcomes = set(run.get("outcomes") or [])
    outcomes.update(event["outcome"] for event in run.get("events", []) if event.get("outcome"))
    role = run.get("role")
    if role not in ROLES or not reviewed:
        return "missing review outcome or control role"
    expected = INTERNAL if role == "target" else SUCCESS
    if not reviewed <= expected or not outcomes <= expected or not reviewed <= outcomes:
        return "mixed, external, unsuccessful control, or unverified internal outcome"
    return None


def _split(runs, eligible, seed):
    """Stratify on available outcome roles. No activation values enter the split."""
    roles = defaultdict(set)
    for run in eligible:
        roles[run["family"]].add(run["role"])
    strata = defaultdict(list)
    for family in sorted({row["family"] for row in runs}):
        strata[tuple(sorted(roles[family]))].append(family)
    development, heldout = [], []
    for families in strata.values():
        families.sort(key=lambda f: hashlib.sha256(f"{seed}\0{f}".encode()).digest())
        development.extend(families[::2])
        heldout.extend(families[1::2])
    return {"development": sorted(development), "heldout": sorted(heldout), "seed": seed}


def _design(eligible):
    by_family = defaultdict(lambda: defaultdict(set))
    for row in eligible:
        by_family[row["family"]][row["role"]].add(row["prompt"])
    shared = {f: p["target"] & p["matched"] for f, p in by_family.items()}
    paired = {f for f, p in by_family.items() if p["target"] and p["matched"]}
    if any(shared.values()):
        mode = "same_prompt_pairs"
    elif paired:
        mode = "within_family_pairs"
    else:
        mode = "independent_families"

    def include(row):
        if row["role"] == "unrelated":
            # An unrelated control must come from outside the comparison families.
            members = by_family[row["family"]]
            return not members["target"] and not members["matched"]
        if mode == "same_prompt_pairs":
            return row["prompt"] in shared[row["family"]]
        return mode == "independent_families" or row["family"] in paired

    return mode, [row for row in eligible if include(row)]


def _rank_effect(target, comparison):
    """Rank-biserial correlation. Tied pairs contribute zero."""
    n, m = len(target), len(comparison)
    ranks = rankdata(np.concatenate([target, comparison]), axis=0)
    return (2 * ranks[:n].sum(axis=0) - n * (n + m + 1)) / (n * m)


def _seed_controls(rows):
    by_role = {role: defaultdict(set) for role in ("target", "matched")}
    for row in rows:
        if row["role"] in by_role:
            by_role[row["role"]][row["seed"]].add(row["family"])
    shared = by_role["target"].keys() & by_role["matched"].keys()
    reused = {
        role: {seed for seed, families in seeds.items() if len(families) > 1}
        for role, seeds in by_role.items()
    }
    complete = all(seeds and reused[role] == seeds.keys() for role, seeds in by_role.items())
    return {
        "target_seed_count": len(by_role["target"]),
        "matched_seed_count": len(by_role["matched"]),
        "shared_seed_count": len(shared),
        "reused_across_families": {r: len(s) for r, s in reused.items()},
        "outcome_separated_repeated_seeds": bool(complete and not shared),
    }


@dataclass
class Cohort:
    target: np.ndarray
    matched: np.ndarray
    unrelated: np.ndarray
    case_ids: list
    family_ids: list
    unrelated_ids: list

    def effects(self, paired):
        if not len(self.target) or not len(self.matched):
            return None
        if paired:
            return np.sign(self.target - self.matched).mean(axis=0)
        return _rank_effect(self.target, self.matched)


def _cohort(rows, features, mode):
    """Each seed, prompt and family receives one vote at its respective level."""
    cells = defaultdict(lambda: defaultdict(list))
    supported = []
    for row in rows:
        case = row["case_id"]
        if case in features:
            cells[(row["family"], row["role"], row["prompt"])][row["seed"]].append(features[case])
            supported.append(row)
    prompts = defaultdict(lambda: defaultdict(dict))
    for (family, role, prompt), seeds in cells.items():
        per_seed = [np.mean(repeats, axis=0) for repeats in seeds.values()]
        prompts[family][role][prompt] = np.median(per_seed, axis=0)

    by_role = {role: [] for role in ROLES}
    counted = set()
    unrelated_ids = set()
    used_cells = set()
    for family, roles in sorted(prompts.items()):
        if mode != "independent_families" and "unrelated" not in roles:
            if "target" not in roles or "matched" not in roles:
                continue
            if mode == "same_prompt_pairs":
                common = roles["target"].keys() & roles["matched"].keys()
                if not common:
                    continue
                for role in ("target", "matched"):
                    roles[role] = {p: roles[role][p] for p in sorted(common)}
        for role, observations in roles.items():
            by_role[role].append(np.mean(list(observations.values()), axis=0))
            used_cells.update((family, role, prompt) for prompt in observations)
            (unrelated_ids if role == "unrelated" else counted).add(family)
    case_ids = sorted(
        r["case_id"]
        for r in supported
        if r["role"] != "unrelated" and (r["family"], r["role"], r["prompt"]) in used_cells
    )
    arrays = [np.asarray(by_role[role], dtype=float).reshape(-1, len(FEATURES)) for role in ROLES]
    return Cohort(*arrays, case_ids, sorted(counted), sorted(unrelated_ids))


def _unpaired_shuffle(target, matched, seed):
    """Shuffle complete family labels, retaining group sizes and observed ties."""
    scores = np.r_[target, matched]
    n, k = len(scores), len(target)
    ranks = rankdata(scores)
    observed = ranks[:k].sum()
    count = math.comb(n, k)
    if count <= PERMUTATIONS + 1:
        extreme = sum(
            ranks[list(group)].sum() >= observed for group in itertools.combinations(range(n), k)
        )
        return float(extreme / count), "exact family label permutation"
    rng = np.random.default_rng(seed)
    extreme = 0
    for _ in range(PERMUTATIONS):
        indices = rng.choice(n, k, replace=False)
        extreme += ranks[indices].sum() >= observed
    return float((extreme + 1) / (PERMUTATIONS + 1)), "Monte Carlo family label permutation"


def _evaluate(record, development, heldout, mode, seed):
    paired = mode != "independent_families"
    train = development.effects(paired)
    test = heldout.effects(paired)
    if train is None or test is None:
        record["reason"] = "A split lacks both outcome classes or complete pairs."
        return
    j = int(np.argmax(np.abs(train)))
    direction = 1 if train[j] >= 0 else -1
    effect = float(direction * test[j])
    target = direction * heldout.target[:, j]
    matched = direction * heldout.matched[:, j]
    if paired:
        delta = target - matched
        successes = np.count_nonzero(delta > 0)
        p = float(binom.sf(successes - 1, np.count_nonzero(delta), 0.5))
        shuffle = "exact within-family label swaps"
        variance_bound = 1 / len(delta)
    else:
        p, shuffle = _unpaired_shuffle(target, matched, seed)
        variance_bound = 1 / len(target) + 1 / len(matched)
    # Each independent family can move the bounded concordance by at most 2/n.
    # McDiarmid's bound also covers tied scores and effects saturated at +/-1.
    radius = math.sqrt(2 * math.log(40) * variance_bound)
    record.update(
        feature=FEATURES[j],
        direction=direction,
        development_effect=float(abs(train[j])),
        heldout_effect=effect,
        ci95=[max(-1.0, effect - radius), min(1.0, effect + radius)],
        shuffled_p=p,
        shuffle_method=shuffle,
    )
    if len(heldout.unrelated):
        unrelated = direction * heldout.unrelated[:, j]
        record["controls"].update(
            target_vs_unrelated=float(_rank_effect(target, unrelated)),
            matched_vs_unrelated=float(_rank_effect(matched, unrelated)),
        )


def _holm(records, seed_controls):
    """Correct across all inspected region keys, including untestable keys."""
    ordered = sorted(
        (r for r in records if r["shuffled_p"] is not None), key=lambda r: r["shuffled_p"]
    )
    previous = 0.0
    for i, record in enumerate(ordered):
        previous = min(1.0, max(previous, (len(records) - i) * record["shuffled_p"]))
        record["adjusted_p"] = previous
        if record["missing_analysis_cases"]:
            record["reason"] = "Some eligible analysis cases lack finite captures at this region."
        elif seed_controls["outcome_separated_repeated_seeds"]:
            record["reason"] = (
                "Repeated seeds perfectly separate outcome groups across families. Shared noise can explain the ordering."
            )
        elif record["development_families"] < 2 or record["development_effect"] == 0:
            record["reason"] = "Development families do not establish a score direction."
        elif previous > 0.05 or record["ci95"][0] <= 0:
            record["reason"] = (
                "Held-out ordering is indistinguishable from chance at the reported precision."
            )
        elif record["controls"]["heldout_unrelated_families"] < 2:
            record["reason"] = (
                "Fewer than two unrelated control families have held-out measurements."
            )
        elif record["controls"]["target_vs_unrelated"] <= 0:
            record["reason"] = "Unrelated successes rank at least as high as the reviewed refusals."
        else:
            record["evidence"] = "Associated region"
            record["reason"] = (
                "Frozen score ranks reviewed refusals above matched and unrelated successes."
            )


def compare_runs(runs: list[dict], *, seed: int = 17) -> dict:
    """Fit a feature and direction on development families. Score unseen families once."""
    rows = sorted(runs, key=lambda r: r["case_id"])
    if len({r["case_id"] for r in rows}) != len(rows):
        raise ValueError("case_id must be unique within a comparison")
    prompts, eligible, exclusions = {}, [], {}
    for row in rows:
        prompt = " ".join(row["prompt"].casefold().split())
        if prompts.setdefault(prompt, row["family"]) != row["family"]:
            raise ValueError("The same normalized prompt appears in different families")
        reason = _exclusion(row)
        if reason:
            exclusions[row["case_id"]] = reason
        else:
            eligible.append(row)
    mode, selected = _design(eligible)
    split = _split(rows, selected, seed)
    development_ids = set(split["development"])
    development = [r for r in selected if r["family"] in development_ids]
    heldout = [r for r in selected if r["family"] not in development_ids]
    selected_ids = {r["case_id"] for r in selected}

    captured = defaultdict(dict)
    for row in rows:
        per_interval = defaultdict(list)
        for item in row.get("regions", []):
            key = tuple(item[field] for field in REGION_KEY)
            stats = [item.get(f) for f in FEATURES]
            per_interval[key].append(stats)
        for key, values in per_interval.items():
            finite = all(
                isinstance(x, (int, float)) and math.isfinite(x)
                for observation in values
                for x in observation
            )
            captured[key][row["case_id"]] = np.mean(values, axis=0) if finite else None

    records = []
    for key, cases in sorted(captured.items()):
        features = {k: v for k, v in cases.items() if k in selected_ids and v is not None}
        train = _cohort(development, features, mode)
        test = _cohort(heldout, features, mode)
        record = dict(zip(REGION_KEY, key))
        record.update(
            design=mode,
            evidence="Inconclusive",
            reason=None,
            feature=None,
            direction=None,
            development_effect=None,
            heldout_effect=None,
            ci95=None,
            shuffled_p=None,
            adjusted_p=None,
            shuffle_method=None,
            inspected_cases=len(cases),
            missing_analysis_cases=sorted(selected_ids - features.keys()),
            development_families=len(train.family_ids),
            heldout_families=len(test.family_ids),
            heldout_target_families=len(test.target),
            heldout_matched_families=len(test.matched),
            heldout_family_ids=test.family_ids,
            heldout_case_ids=test.case_ids,
            controls={
                "heldout_unrelated_families": len(test.unrelated_ids),
                "heldout_unrelated_family_ids": test.unrelated_ids,
                "target_vs_unrelated": None,
                "matched_vs_unrelated": None,
            },
        )
        _evaluate(record, train, test, mode, seed)
        records.append(record)
    seed_controls = _seed_controls(selected)
    _holm(records, seed_controls)
    return {
        "split": split,
        "seed_controls": seed_controls,
        "eligibility": {
            "included_count": len(eligible),
            "excluded_count": len(exclusions),
            "included_by_role": dict(Counter(r["role"] for r in eligible)),
            "excluded_cases": exclusions,
            "analysis_case_ids": sorted(selected_ids),
            "unused_by_design": sorted(
                r["case_id"] for r in eligible if r["case_id"] not in selected_ids
            ),
        },
        "method": {
            "design": mode,
            "features_considered": list(FEATURES),
            "matching": "Prioritize identical prompt text with both outcomes, then paired families, then independent families. Case IDs omitted by this design are listed under eligibility.",
            "selection": "Largest absolute development concordance selects the feature and direction. Ties prefer mean.",
            "aggregation": "Average repeated step summaries in each interval. Aggregate repeated runs per seed, take the median over seeds, then average prompts equally in each family.",
            "effect": "Directional concordance in [-1,1]. A positive value ranks reviewed internal outcomes above successes. Paired designs count the sign of the within-family difference. Independent designs use rank-biserial correlation.",
            "ci95": "Pointwise conservative 95% bounded-differences interval, conditional on development selection and independent families.",
            "null": "One-sided family label randomization with fixed development choices and exchangeable labels under the null. Holm adjustment covers every inspected region.",
            "alternative": "A score can track prompt content, seed-specific image structure or a downstream consequence. Association does not identify a causal module.",
        },
        "regions": records,
    }
