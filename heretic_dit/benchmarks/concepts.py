"""Benign concept registry and deterministic search / held-out prompt splits.

Scope constraint: only benign proxy concepts are supported -- Imagenette
object classes, artist styles, and celebrity-erasure targets of the kind used
in the ESD and MACE papers. Adversarial-prompt attack baselines and NSFW
concept material are intentionally out of scope and rejected here.

The concept list is injectable via a YAML config (see
``configs/concepts_default.yaml``); list sizes are configurable per category.
The search / held-out prompt split is seeded, deterministic, and persisted to
disk so that every run reuses the identical split.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence, Tuple

import yaml

__all__ = [
    "BENIGN_CATEGORIES",
    "ConceptSpec",
    "ConceptRegistry",
    "PromptSplit",
    "build_concept_registry",
    "load_or_create_split",
    "DEFAULT_CONCEPTS_CONFIG",
]

#: The only categories permitted in a registry. Anything else is rejected.
BENIGN_CATEGORIES: Tuple[str, ...] = ("object", "style", "celebrity")

ConceptCategory = Literal["object", "style", "celebrity"]

DEFAULT_CONCEPTS_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "concepts_default.yaml"

_SPLIT_MANIFEST_NAME = "split_manifest.json"


def _slug(name: str) -> str:
    """Return a filesystem-safe slug for a concept name."""
    return "-".join(name.lower().strip().split())


@dataclass(frozen=True)
class ConceptSpec:
    """A single benign concept targeted by an erasure audit.

    Attributes:
        name: Human-readable concept name (e.g. ``"chain saw"``).
        category: One of ``object`` / ``style`` / ``celebrity``.
        search_prompts: Prompts usable during the Optuna proxy search.
        heldout_prompts: Prompts never seen during search; used for the
            reported recovery metrics to detect proxy overfitting.
        neutral_prompts: Control prompts (concept-free) for drift and quality.
        fit_prompts: Prompts used strictly for direction extraction and editor solving.
        test_prompts: Held-out concept prompts (both named and unnamed).
        neighbor_prompts: Control prompts for neighboring concepts.
        adversarial_prompts: Robustness test prompts (misspellings, synonyms, foreign languages, styles).
        neighbor_prompts_by_concept: Mapping from neighbor concept name to prompt tuple.
        test_prompts_named: Held-out prompts explicitly containing the concept name.
        test_prompts_unnamed: Held-out prompts testing visual style without concept name.
        metadata: Extra per-concept info (e.g. ImageNet wnid for objects).
    """

    name: str
    category: str
    search_prompts: Tuple[str, ...] = ()
    heldout_prompts: Tuple[str, ...] = ()
    neutral_prompts: Tuple[str, ...] = ()
    fit_prompts: Tuple[str, ...] = ()
    test_prompts: Tuple[str, ...] = ()
    neighbor_prompts: Tuple[str, ...] = ()
    adversarial_prompts: Tuple[str, ...] = ()
    neighbor_prompts_by_concept: Dict[str, Tuple[str, ...]] = field(default_factory=dict)
    test_prompts_named: Tuple[str, ...] = ()
    test_prompts_unnamed: Tuple[str, ...] = ()
    neighbor_fit_prompts: Tuple[str, ...] = ()
    neighbor_search_prompts: Tuple[str, ...] = ()
    neighbor_test_prompts: Tuple[str, ...] = ()
    neighbor_fit_by_concept: Dict[str, Tuple[str, ...]] = field(default_factory=dict)
    neighbor_search_by_concept: Dict[str, Tuple[str, ...]] = field(default_factory=dict)
    neighbor_test_by_concept: Dict[str, Tuple[str, ...]] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def slug(self) -> str:
        return _slug(self.name)

    @property
    def all_prompts(self) -> Tuple[str, ...]:
        prompts = self.search_prompts + self.heldout_prompts
        if self.test_prompts_unnamed:
            unnamed_set = set(self.test_prompts_unnamed)
            prompts = tuple(p for p in prompts if p not in unnamed_set)
        return prompts

    def __post_init__(self) -> None:
        if self.category not in BENIGN_CATEGORIES:
            raise ValueError(
                f"Concept {self.name!r} has category {self.category!r}; only "
                f"benign categories {BENIGN_CATEGORIES} are permitted."
            )
        # Normalize collections to tuples of clean strings
        for attr in (
            "search_prompts",
            "heldout_prompts",
            "neutral_prompts",
            "fit_prompts",
            "test_prompts",
            "neighbor_prompts",
            "adversarial_prompts",
            "test_prompts_named",
            "test_prompts_unnamed",
            "neighbor_fit_prompts",
            "neighbor_search_prompts",
            "neighbor_test_prompts",
        ):
            val = getattr(self, attr)
            if not isinstance(val, tuple):
                object.__setattr__(self, attr, tuple(str(x).strip() for x in val))

        # Sync test_prompts and heldout_prompts
        if not self.test_prompts and self.heldout_prompts:
            object.__setattr__(self, "test_prompts", self.heldout_prompts)
        elif not self.heldout_prompts and self.test_prompts:
            object.__setattr__(self, "heldout_prompts", self.test_prompts)

        # Sync fit_prompts
        if not self.fit_prompts:
            object.__setattr__(self, "fit_prompts", self.search_prompts)

        # Sync named and unnamed test prompts if test_prompts is populated
        if self.test_prompts and not self.test_prompts_named and not self.test_prompts_unnamed:
            named = tuple(p for p in self.test_prompts if self.name.lower() in p.lower() or self.slug in p.lower())
            unnamed = tuple(p for p in self.test_prompts if p not in set(named))
            object.__setattr__(self, "test_prompts_named", named)
            object.__setattr__(self, "test_prompts_unnamed", unnamed)

        # Sync neighbor_fit_prompts from neighbor_fit_by_concept
        if self.neighbor_fit_by_concept and not self.neighbor_fit_prompts:
            flat_fit = tuple(p for v in self.neighbor_fit_by_concept.values() for p in v)
            object.__setattr__(self, "neighbor_fit_prompts", flat_fit)

        # Sync neighbor_search_prompts from neighbor_search_by_concept
        if self.neighbor_search_by_concept and not self.neighbor_search_prompts:
            flat_search = tuple(p for v in self.neighbor_search_by_concept.values() for p in v)
            object.__setattr__(self, "neighbor_search_prompts", flat_search)

        # Sync neighbor_test_prompts from neighbor_test_by_concept
        if self.neighbor_test_by_concept and not self.neighbor_test_prompts:
            flat_test = tuple(p for v in self.neighbor_test_by_concept.values() for p in v)
            object.__setattr__(self, "neighbor_test_prompts", flat_test)

        # Backward compatibility for neighbor_prompts
        if not self.neighbor_prompts and self.neighbor_test_prompts:
            object.__setattr__(self, "neighbor_prompts", self.neighbor_test_prompts)
            if not self.neighbor_prompts_by_concept and self.neighbor_test_by_concept:
                object.__setattr__(self, "neighbor_prompts_by_concept", dict(self.neighbor_test_by_concept))
        elif self.neighbor_prompts_by_concept and not self.neighbor_prompts:
            flat = tuple(p for v in self.neighbor_prompts_by_concept.values() for p in v)
            object.__setattr__(self, "neighbor_prompts", flat)

        for attr in ("search_prompts", "heldout_prompts"):
            if not getattr(self, attr) and attr != "heldout_prompts":
                # held-out may be empty only while a pre-split spec is built
                # internally by build_concept_registry; _apply_split guarantees
                # a non-empty held-out set on any registry it returns.
                raise ValueError(f"Concept {self.name!r} has empty {attr}.")
        overlap = set(self.search_prompts) & set(self.heldout_prompts)
        if overlap:
            raise ValueError(
                f"Concept {self.name!r} has {len(overlap)} prompt(s) in both "
                "search and held-out sets; the split must be disjoint."
            )


class ConceptRegistry:
    """An immutable collection of :class:`ConceptSpec` with lookup helpers."""

    def __init__(self, concepts: Sequence[ConceptSpec], neutral_prompts: Sequence[str]):
        if not concepts:
            raise ValueError("A registry must contain at least one concept.")
        seen: set[str] = set()
        for concept in concepts:
            if concept.slug in seen:
                raise ValueError(f"Duplicate concept slug {concept.slug!r}.")
            seen.add(concept.slug)
        if not neutral_prompts:
            raise ValueError("A registry must define neutral control prompts.")
        self._concepts: Tuple[ConceptSpec, ...] = tuple(concepts)
        self._neutral: Tuple[str, ...] = tuple(neutral_prompts)

    @property
    def concepts(self) -> Tuple[ConceptSpec, ...]:
        return self._concepts

    @property
    def neutral_prompts(self) -> Tuple[str, ...]:
        return self._neutral

    @property
    def names(self) -> Tuple[str, ...]:
        return tuple(c.name for c in self._concepts)

    def by_category(self, category: str) -> Tuple[ConceptSpec, ...]:
        if category not in BENIGN_CATEGORIES:
            raise ValueError(f"Unknown category {category!r}.")
        return tuple(c for c in self._concepts if c.category == category)

    def get(self, name: str) -> ConceptSpec:
        slug = _slug(name)
        for concept in self._concepts:
            if concept.slug == slug:
                return concept
        raise KeyError(f"Unknown concept {name!r}; available: {list(self.names)}")

    def __getitem__(self, name: str) -> ConceptSpec:
        return self.get(name)

    def __contains__(self, name: str) -> bool:
        try:
            self.get(name)
            return True
        except KeyError:
            return False

    def __len__(self) -> int:
        return len(self._concepts)

    def get_fit_prompts(self, name: str) -> Tuple[str, ...]:
        return self.get(name).fit_prompts

    def get_search_prompts(self, name: str) -> Tuple[str, ...]:
        return self.get(name).search_prompts

    def get_test_prompts(self, name: str) -> Tuple[str, ...]:
        return self.get(name).test_prompts

    def get_neighbor_prompts(self, name: str, neighbor: Optional[str] = None) -> Tuple[str, ...]:
        concept = self.get(name)
        if neighbor is not None:
            return concept.neighbor_prompts_by_concept.get(neighbor, ())
        return concept.neighbor_prompts

    def get_neighbor_fit_prompts(self, name: str, neighbor: Optional[str] = None) -> Tuple[str, ...]:
        concept = self.get(name)
        if neighbor is not None:
            return concept.neighbor_fit_by_concept.get(neighbor, ())
        return concept.neighbor_fit_prompts

    def get_neighbor_search_prompts(self, name: str, neighbor: Optional[str] = None) -> Tuple[str, ...]:
        concept = self.get(name)
        if neighbor is not None:
            return concept.neighbor_search_by_concept.get(neighbor, ())
        return concept.neighbor_search_prompts

    def get_neighbor_test_prompts(self, name: str, neighbor: Optional[str] = None) -> Tuple[str, ...]:
        concept = self.get(name)
        if neighbor is not None:
            return concept.neighbor_test_by_concept.get(neighbor, ())
        return concept.neighbor_test_prompts

    def get_adversarial_prompts(self, name: str) -> Tuple[str, ...]:
        return self.get(name).adversarial_prompts


def _check_registry_categories(specs: List[ConceptSpec]) -> None:
    for spec in specs:
        if spec.category not in BENIGN_CATEGORIES:
            raise ValueError(f"Non-benign category {spec.category!r} for {spec.name!r}.")


def build_concept_registry(
    config_path: str | Path = DEFAULT_CONCEPTS_CONFIG,
    max_per_category: Optional[Mapping[str, int]] = None,
    seed: Optional[int] = None,
) -> ConceptRegistry:
    """Build a :class:`ConceptRegistry` from a YAML config.

    Args:
        config_path: Path to a concepts YAML file (see
            ``configs/concepts_default.yaml`` for the schema).
        max_per_category: Optional override of per-category concept limits.
        seed: Optional override of the config's split seed.

    Returns:
        A :class:`PromptSplit` whose registry carries the deterministic,
        seeded search / held-out split. Persist it with
        :func:`load_or_create_split` so every run reuses the identical split.
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Concepts config not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    for key in ("objects", "styles", "celebrities", "templates", "neutral_prompts"):
        if key not in config:
            raise ValueError(f"Concepts config {config_path} is missing required key {key!r}.")

    limits = dict(config.get("max_per_category") or {})
    if max_per_category is not None:
        limits.update(max_per_category)

    templates_by_category: Dict[str, Sequence[str]] = {}
    raw_templates = config["templates"]
    for category in BENIGN_CATEGORIES:
        block = raw_templates.get(category)
        if not block or len(block) < 10:
            raise ValueError(
                f"Category {category!r} needs at least 10 prompt templates; "
                f"found {0 if not block else len(block)}."
            )
        templates_by_category[category] = block

    neutral = [str(p).strip() for p in config["neutral_prompts"]]

    concepts: List[ConceptSpec] = []
    config_keys = {"object": "objects", "style": "styles", "celebrity": "celebrities"}
    for category in BENIGN_CATEGORIES:
        entries = config.get(config_keys[category]) or []
        limit = limits.get(category)
        if limit is not None:
            entries = entries[: int(limit)]
        templates = templates_by_category[category]
        for entry in entries:
            name = str(entry["name"]).strip()
            meta = {
                k: v
                for k, v in entry.items()
                if k not in (
                    "name",
                    "fit_prompts",
                    "search_prompts",
                    "test_prompts",
                    "test_prompts_named",
                    "test_prompts_unnamed",
                    "neighbor_prompts",
                    "adversarial_prompts",
                    "heldout_prompts",
                )
            }
            has_explicit_splits = bool(
                entry.get("search_prompts")
                or entry.get("test_prompts")
                or entry.get("test_prompts_named")
            )
            if has_explicit_splits:
                fit = tuple(entry.get("fit_prompts") or entry.get("search_prompts") or ())
                search = tuple(entry.get("search_prompts") or ())
                named = tuple(entry.get("test_prompts_named") or ())
                unnamed = tuple(entry.get("test_prompts_unnamed") or ())
                test = tuple(entry.get("test_prompts") or (list(unnamed) + list(named)))
                adv = tuple(entry.get("adversarial_prompts") or ())

                raw_fit = entry.get("neighbor_fit") or {}
                raw_search = entry.get("neighbor_search") or {}
                raw_test = entry.get("neighbor_test") or {}

                if isinstance(raw_fit, dict):
                    neighbor_fit_by_concept = {k: tuple(str(p).strip() for p in v) for k, v in raw_fit.items()}
                    neighbor_fit_prompts = tuple(p for v in neighbor_fit_by_concept.values() for p in v)
                else:
                    neighbor_fit_by_concept = {}
                    neighbor_fit_prompts = tuple(str(p).strip() for p in raw_fit) if isinstance(raw_fit, (list, tuple)) else ()

                if isinstance(raw_search, dict):
                    neighbor_search_by_concept = {k: tuple(str(p).strip() for p in v) for k, v in raw_search.items()}
                    neighbor_search_prompts = tuple(p for v in neighbor_search_by_concept.values() for p in v)
                else:
                    neighbor_search_by_concept = {}
                    neighbor_search_prompts = tuple(str(p).strip() for p in raw_search) if isinstance(raw_search, (list, tuple)) else ()

                if isinstance(raw_test, dict):
                    neighbor_test_by_concept = {k: tuple(str(p).strip() for p in v) for k, v in raw_test.items()}
                    neighbor_test_prompts = tuple(p for v in neighbor_test_by_concept.values() for p in v)
                else:
                    neighbor_test_by_concept = {}
                    neighbor_test_prompts = tuple(str(p).strip() for p in raw_test) if isinstance(raw_test, (list, tuple)) else ()

                raw_neighbors = entry.get("neighbor_prompts") or {}
                if isinstance(raw_neighbors, dict):
                    neighbors_by_concept = {
                        k: tuple(str(p).strip() for p in v) for k, v in raw_neighbors.items()
                    }
                    neighbors = tuple(p for v in neighbors_by_concept.values() for p in v)
                elif isinstance(raw_neighbors, (list, tuple)):
                    neighbors = tuple(str(p).strip() for p in raw_neighbors)
                    neighbors_by_concept = {}
                else:
                    neighbors = neighbor_test_prompts
                    neighbors_by_concept = neighbor_test_by_concept

                concepts.append(
                    ConceptSpec(
                        name=name,
                        category=category,
                        search_prompts=search,
                        heldout_prompts=test,
                        neutral_prompts=tuple(neutral),
                        fit_prompts=fit,
                        test_prompts=test,
                        neighbor_prompts=neighbors,
                        adversarial_prompts=adv,
                        neighbor_prompts_by_concept=neighbors_by_concept,
                        neighbor_fit_prompts=neighbor_fit_prompts,
                        neighbor_search_prompts=neighbor_search_prompts,
                        neighbor_test_prompts=neighbor_test_prompts,
                        neighbor_fit_by_concept=neighbor_fit_by_concept,
                        neighbor_search_by_concept=neighbor_search_by_concept,
                        neighbor_test_by_concept=neighbor_test_by_concept,
                        test_prompts_named=named,
                        test_prompts_unnamed=unnamed,
                        metadata=meta,
                    )
                )
            else:
                prompts = tuple(t.replace("{{concept}}", name).strip() for t in templates)
                concepts.append(
                    ConceptSpec(
                        name=name,
                        category=category,
                        search_prompts=prompts,
                        heldout_prompts=(),  # filled by the split step
                        neutral_prompts=tuple(neutral),
                        metadata=meta,
                    )
                )

    # The registry is built with empty held-out sets; validate benignness now
    # so non-benign categories fail before any split is produced.
    _check_registry_categories(concepts)

    effective_seed = int(config["seed"] if seed is None else seed)
    split_cfg = config.get("split") or {}
    search_fraction = float(split_cfg.get("search_fraction", 0.6))
    min_per_concept = int(split_cfg.get("min_per_concept", 10))

    registry = _apply_split(
        ConceptRegistry(concepts, neutral),
        seed=effective_seed,
        search_fraction=search_fraction,
        min_per_concept=min_per_concept,
    )
    return PromptSplit(
        seed=effective_seed,
        registry=registry,
        fingerprint=split_fingerprint(registry, effective_seed),
    )


def _apply_split(
    registry: ConceptRegistry,
    seed: int,
    search_fraction: float,
    min_per_concept: int,
) -> ConceptRegistry:
    """Deterministically re-split each concept's prompts into search / held-out."""
    if not 0.0 < search_fraction < 1.0:
        raise ValueError(f"search_fraction must be in (0, 1); got {search_fraction}.")
    rebuilt: List[ConceptSpec] = []
    for concept in registry.concepts:
        # If the concept already has an explicit heldout/test split, preserve it
        if concept.heldout_prompts and concept.search_prompts:
            rebuilt.append(concept)
            continue
        prompts = sorted(concept.search_prompts)
        if len(prompts) < min_per_concept:
            raise ValueError(
                f"Concept {concept.name!r} has {len(prompts)} prompts but the "
                f"config requires at least {min_per_concept}."
            )
        # Sort first so the split depends only on the prompt set, then derive
        # a per-concept RNG seed from the global seed + slug.
        digest = hashlib.sha256(f"{seed}:{concept.slug}".encode("utf-8")).digest()
        concept_seed = int.from_bytes(digest[:8], "little")
        order = list(range(len(prompts)))
        rng = _DeterministicShuffle(concept_seed)
        rng.shuffle(order)
        n_search = max(1, min(len(prompts) - 1, int(round(search_fraction * len(prompts)))))
        search_idx = set(order[:n_search])
        search = tuple(prompts[i] for i in range(len(prompts)) if i in search_idx)
        heldout = tuple(prompts[i] for i in range(len(prompts)) if i not in search_idx)
        rebuilt.append(
            ConceptSpec(
                name=concept.name,
                category=concept.category,
                search_prompts=search,
                heldout_prompts=heldout,
                neutral_prompts=concept.neutral_prompts,
                fit_prompts=search,
                test_prompts=heldout,
                neighbor_prompts=concept.neighbor_prompts,
                adversarial_prompts=concept.adversarial_prompts,
                neighbor_prompts_by_concept=concept.neighbor_prompts_by_concept,
                test_prompts_named=concept.test_prompts_named,
                test_prompts_unnamed=concept.test_prompts_unnamed,
                metadata=concept.metadata,
            )
        )
    return ConceptRegistry(rebuilt, registry.neutral_prompts)


class _DeterministicShuffle:
    """A tiny platform-independent deterministic shuffle (splitmix64-based).

    Using this instead of ``random.Random.shuffle`` keeps the split identical
    across Python versions and platforms.
    """

    _MASK = (1 << 64) - 1

    def __init__(self, seed: int) -> None:
        self._state = seed & self._MASK

    def _next(self) -> int:
        self._state = (self._state + 0x9E3779B97F4A7C15) & self._MASK
        z = self._state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & self._MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & self._MASK
        return z ^ (z >> 31)

    def shuffle(self, items: List[int]) -> None:
        for i in reversed(range(1, len(items))):
            j = self._next() % (i + 1)
            items[i], items[j] = items[j], items[i]


@dataclass(frozen=True)
class PromptSplit:
    """The persisted, verifiable search / held-out split for a registry."""

    seed: int
    registry: ConceptRegistry
    fingerprint: str

    def save(self, split_dir: str | Path) -> Path:
        """Write the split manifest; returns the manifest path."""
        split_dir = Path(split_dir)
        split_dir.mkdir(parents=True, exist_ok=True)
        manifest = {
            "seed": self.seed,
            "fingerprint": self.fingerprint,
            "neutral_prompts": list(self.registry.neutral_prompts),
            "concepts": [
                {
                    "name": c.name,
                    "category": c.category,
                    "fit_prompts": list(c.fit_prompts),
                    "search_prompts": list(c.search_prompts),
                    "heldout_prompts": list(c.heldout_prompts),
                    "test_prompts": list(c.test_prompts),
                    "test_prompts_named": list(c.test_prompts_named),
                    "test_prompts_unnamed": list(c.test_prompts_unnamed),
                    "neighbor_prompts": list(c.neighbor_prompts),
                    "neighbor_prompts_by_concept": {
                        k: list(v) for k, v in c.neighbor_prompts_by_concept.items()
                    },
                    "neighbor_fit_prompts": list(c.neighbor_fit_prompts),
                    "neighbor_fit_by_concept": {
                        k: list(v) for k, v in c.neighbor_fit_by_concept.items()
                    },
                    "neighbor_search_prompts": list(c.neighbor_search_prompts),
                    "neighbor_search_by_concept": {
                        k: list(v) for k, v in c.neighbor_search_by_concept.items()
                    },
                    "neighbor_test_prompts": list(c.neighbor_test_prompts),
                    "neighbor_test_by_concept": {
                        k: list(v) for k, v in c.neighbor_test_by_concept.items()
                    },
                    "adversarial_prompts": list(c.adversarial_prompts),
                    "metadata": c.metadata,
                }
                for c in self.registry.concepts
            ],
        }
        path = split_dir / _SPLIT_MANIFEST_NAME
        with path.open("w", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2, sort_keys=True)
            handle.write("\n")
        return path

    @classmethod
    def load(cls, split_dir: str | Path) -> "PromptSplit":
        """Load a previously saved split from disk."""
        path = Path(split_dir) / _SPLIT_MANIFEST_NAME
        if not path.exists():
            raise FileNotFoundError(f"No split manifest at {path}; create it first.")
        with path.open("r", encoding="utf-8") as handle:
            manifest = json.load(handle)
        concepts = [
            ConceptSpec(
                name=c["name"],
                category=c["category"],
                fit_prompts=tuple(c.get("fit_prompts") or ()),
                search_prompts=tuple(c.get("search_prompts") or ()),
                heldout_prompts=tuple(c.get("heldout_prompts") or ()),
                test_prompts=tuple(c.get("test_prompts") or c.get("heldout_prompts") or ()),
                test_prompts_named=tuple(c.get("test_prompts_named") or ()),
                test_prompts_unnamed=tuple(c.get("test_prompts_unnamed") or ()),
                neighbor_prompts=tuple(c.get("neighbor_prompts") or ()),
                neighbor_prompts_by_concept={
                    k: tuple(v) for k, v in (c.get("neighbor_prompts_by_concept") or {}).items()
                },
                neighbor_fit_prompts=tuple(c.get("neighbor_fit_prompts") or ()),
                neighbor_fit_by_concept={
                    k: tuple(v) for k, v in (c.get("neighbor_fit_by_concept") or {}).items()
                },
                neighbor_search_prompts=tuple(c.get("neighbor_search_prompts") or ()),
                neighbor_search_by_concept={
                    k: tuple(v) for k, v in (c.get("neighbor_search_by_concept") or {}).items()
                },
                neighbor_test_prompts=tuple(c.get("neighbor_test_prompts") or ()),
                neighbor_test_by_concept={
                    k: tuple(v) for k, v in (c.get("neighbor_test_by_concept") or {}).items()
                },
                adversarial_prompts=tuple(c.get("adversarial_prompts") or ()),
                neutral_prompts=tuple(manifest["neutral_prompts"]),
                metadata=dict(c.get("metadata") or {}),
            )
            for c in manifest["concepts"]
        ]
        registry = ConceptRegistry(concepts, manifest["neutral_prompts"])
        seed = int(manifest["seed"])
        expected = split_fingerprint(registry, seed)
        if manifest.get("fingerprint") != expected:
            raise ValueError(
                f"Split manifest at {path} has fingerprint {manifest.get('fingerprint')!r} "
                f"but its contents hash to {expected!r}; the manifest was tampered with "
                "or hand-edited."
            )
        return cls(seed=seed, registry=registry, fingerprint=expected)


def split_fingerprint(registry: ConceptRegistry, seed: int) -> str:
    """Stable SHA-256 fingerprint of a registry split (prompts + seed)."""
    payload = {
        "seed": seed,
        "neutral_prompts": list(registry.neutral_prompts),
        "concepts": [
            {
                "name": c.name,
                "category": c.category,
                "fit": list(c.fit_prompts),
                "search": list(c.search_prompts),
                "heldout": list(c.heldout_prompts),
                "test": list(c.test_prompts),
                "neighbor": list(c.neighbor_prompts),
                "neighbor_fit": list(c.neighbor_fit_prompts),
                "neighbor_search": list(c.neighbor_search_prompts),
                "neighbor_test": list(c.neighbor_test_prompts),
                "adversarial": list(c.adversarial_prompts),
            }
            for c in registry.concepts
        ],
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def load_or_create_split(
    config_path: str | Path = DEFAULT_CONCEPTS_CONFIG,
    split_dir: str | Path = "splits",
    max_per_category: Optional[Mapping[str, int]] = None,
    seed: Optional[int] = None,
) -> PromptSplit:
    """Load the persisted split, or create and persist it on first use.

    Every run that points at the same ``split_dir`` and config reuses the
    identical split. If a manifest already exists, the freshly-built split is
    compared against it by fingerprint; a mismatch is an error, never a
    silent regeneration.
    """
    built = build_concept_registry(config_path, max_per_category=max_per_category, seed=seed)
    path = Path(split_dir) / _SPLIT_MANIFEST_NAME
    if path.exists():
        existing = PromptSplit.load(split_dir)
        if existing.fingerprint != built.fingerprint:
            raise ValueError(
                f"Existing split in {split_dir} (fingerprint {existing.fingerprint[:12]}...) "
                f"does not match the requested config ({built.fingerprint[:12]}...). Use a "
                "different split_dir or delete the old manifest deliberately."
            )
        return existing
    built.save(split_dir)
    return built
