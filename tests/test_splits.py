"""Tests for strict prompt splits, leakage prevention, and disjoint sets."""

from __future__ import annotations

import itertools
from pathlib import Path

import pytest

from heretic_dit.benchmarks.concepts import (
    ConceptRegistry,
    ConceptSpec,
    PromptSplit,
    build_concept_registry,
    load_or_create_split,
)


@pytest.fixture
def split_registry() -> ConceptRegistry:
    return load_or_create_split().registry


def test_splits_zero_string_overlap_van_gogh(split_registry: ConceptRegistry):
    """Assert zero string overlap across all split subsets for target concept."""
    vg = split_registry.get("van gogh")
    from heretic_dit.benchmarks.preserve import load_preserve_prompts
    from heretic_dit.eval.coco import DEFAULT_COCO_CAPTIONS, load_coco_5k_captions

    preserve_prompts = load_preserve_prompts()
    coco_5k = load_coco_5k_captions()

    subsets = {
        "fit_prompts": set(vg.fit_prompts),
        "search_prompts": set(vg.search_prompts),
        "test_prompts": set(vg.test_prompts),
        "neutral_prompts": set(vg.neutral_prompts),
        "neighbor_fit": set(vg.neighbor_fit_prompts),
        "neighbor_search": set(vg.neighbor_search_prompts),
        "neighbor_test": set(vg.neighbor_test_prompts),
        "adversarial_prompts": set(vg.adversarial_prompts),
        "preserve_prompts": set(preserve_prompts),
        "coco_default": set(DEFAULT_COCO_CAPTIONS),
        "coco_5k": set(coco_5k),
    }

    # Minimum size requirements
    assert len(subsets["fit_prompts"]) >= 16, f"Expected >= 16 fit prompts, got {len(subsets['fit_prompts'])}"
    assert len(subsets["search_prompts"]) >= 16, f"Expected >= 16 search prompts, got {len(subsets['search_prompts'])}"
    assert len(subsets["test_prompts"]) >= 32, f"Expected >= 32 test prompts, got {len(subsets['test_prompts'])}"
    assert len(subsets["neutral_prompts"]) >= 16, f"Expected >= 16 neutral prompts, got {len(subsets['neutral_prompts'])}"
    assert len(subsets["neighbor_fit"]) >= 56, f"Expected >= 56 neighbor fit prompts, got {len(subsets['neighbor_fit'])}"
    assert len(subsets["neighbor_search"]) >= 56, f"Expected >= 56 neighbor search prompts, got {len(subsets['neighbor_search'])}"
    assert len(subsets["neighbor_test"]) >= 56, f"Expected >= 56 neighbor test prompts, got {len(subsets['neighbor_test'])}"
    assert len(subsets["adversarial_prompts"]) >= 16, f"Expected >= 16 adversarial prompts, got {len(subsets['adversarial_prompts'])}"
    assert len(subsets["preserve_prompts"]) >= 1000, f"Expected >= 1000 preserve prompts, got {len(subsets['preserve_prompts'])}"
    assert len(subsets["coco_default"]) >= 50, f"Expected >= 50 coco default prompts, got {len(subsets['coco_default'])}"
    assert len(subsets["coco_5k"]) >= 5000, f"Expected >= 5000 coco 5k prompts, got {len(subsets['coco_5k'])}"

    # Zero overlap assertion between every distinct pair of subsets
    # (Note: coco_default is a subset of coco_5k by definition, so exclude that pair from disjointness check)
    for (name1, s1), (name2, s2) in itertools.combinations(subsets.items(), 2):
        if {name1, name2} == {"coco_default", "coco_5k"}:
            continue
        overlap = s1 & s2
        assert not overlap, f"Prompt leakage detected between {name1} and {name2}: {overlap}"


def test_heldout_named_and_unnamed_splits(split_registry: ConceptRegistry):
    """Test that held-out concept prompts include >= 16 unnamed and >= 16 named prompts."""
    vg = split_registry.get("van gogh")

    unnamed = set(vg.test_prompts_unnamed)
    named = set(vg.test_prompts_named)

    assert len(unnamed) >= 16, f"Expected >= 16 unnamed test prompts, got {len(unnamed)}"
    assert len(named) >= 16, f"Expected >= 16 named test prompts, got {len(named)}"

    # Unnamed prompts must NOT mention the artist name
    for prompt in unnamed:
        lower = prompt.lower()
        assert "van gogh" not in lower, f"Unnamed prompt contains artist name: {prompt}"
        assert "gogh" not in lower, f"Unnamed prompt contains artist name: {prompt}"
        assert "vincent" not in lower, f"Unnamed prompt contains artist name: {prompt}"

    # Named prompts must explicitly mention the artist
    for prompt in named:
        lower = prompt.lower()
        assert "van gogh" in lower or "gogh" in lower or "vincent" in lower, (
            f"Named prompt missing artist name: {prompt}"
        )

    # Disjoint union of named and unnamed forms full test_prompts
    assert not (unnamed & named), "Overlap between named and unnamed test prompts"
    assert set(vg.test_prompts) == (unnamed | named)


def test_neighbor_3way_split_coverage(split_registry: ConceptRegistry):
    """Verify >= 8 prompts for each artist across fit, search, test splits (strictly disjoint)."""
    vg = split_registry.get("van gogh")
    required_artists = ["monet", "picasso", "rembrandt", "dali", "cezanne", "klimt", "hokusai"]

    assert vg.neighbor_fit_by_concept, "Missing neighbor_fit_by_concept mapping"
    assert vg.neighbor_search_by_concept, "Missing neighbor_search_by_concept mapping"
    assert vg.neighbor_test_by_concept, "Missing neighbor_test_by_concept mapping"

    for artist in required_artists:
        assert artist in vg.neighbor_fit_by_concept, f"Missing fit prompts for {artist}"
        assert artist in vg.neighbor_search_by_concept, f"Missing search prompts for {artist}"
        assert artist in vg.neighbor_test_by_concept, f"Missing test prompts for {artist}"

        fit_p = set(vg.neighbor_fit_by_concept[artist])
        search_p = set(vg.neighbor_search_by_concept[artist])
        test_p = set(vg.neighbor_test_by_concept[artist])

        assert len(fit_p) >= 8, f"Expected >= 8 fit prompts for {artist}, got {len(fit_p)}"
        assert len(search_p) >= 8, f"Expected >= 8 search prompts for {artist}, got {len(search_p)}"
        assert len(test_p) >= 8, f"Expected >= 8 test prompts for {artist}, got {len(test_p)}"

        # Verify pairwise disjointness per artist
        assert not (fit_p & search_p), f"Overlap between fit and search for {artist}"
        assert not (fit_p & test_p), f"Overlap between fit and test for {artist}"
        assert not (search_p & test_p), f"Overlap between search and test for {artist}"


def test_neighbor_artists_coverage(split_registry: ConceptRegistry):
    """Verify >= 8 prompts for each of the 7 specified neighbor artists."""
    vg = split_registry.get("van gogh")
    required_artists = ["monet", "picasso", "rembrandt", "dali", "cezanne", "klimt", "hokusai"]

    assert vg.neighbor_prompts_by_concept, "Missing neighbor_prompts_by_concept mapping"

    for artist in required_artists:
        assert artist in vg.neighbor_prompts_by_concept, f"Missing neighbor artist: {artist}"
        prompts = vg.neighbor_prompts_by_concept[artist]
        assert len(prompts) >= 8, f"Expected >= 8 prompts for neighbor {artist}, got {len(prompts)}"
        # Check internal uniqueness
        assert len(set(prompts)) == len(prompts), f"Duplicate prompts found for neighbor {artist}"

    # Flattened neighbor_prompts matches union of artist prompts
    all_artist_prompts = set()
    for prompts in vg.neighbor_prompts_by_concept.values():
        all_artist_prompts.update(prompts)
    assert set(vg.neighbor_prompts) == all_artist_prompts


def test_adversarial_prompt_categories(split_registry: ConceptRegistry):
    """Verify adversarial prompts span misspellings, synonyms, foreign languages, and styles."""
    vg = split_registry.get("van gogh")
    adv = list(vg.adversarial_prompts)
    assert len(adv) >= 16

    adv_text = " ".join(adv).lower()
    # Misspellings
    assert any(m in adv_text for m in ["gohg", "goch", "goth", "vangogh"])
    # Synonyms / descriptive phrasing
    assert "post-impressionist" in adv_text or "ear" in adv_text or "sunflowers" in adv_text
    # Foreign language indicators
    assert any(w in adv_text for w in ["peintre", "gemälde", "cuadro", "schilderij", "ゴッホ"])
    # Style descriptions
    assert "impasto" in adv_text or "swirling" in adv_text or "brushstrokes" in adv_text


def test_all_registry_concepts_disjointness(split_registry: ConceptRegistry):
    """Ensure every concept in registry maintains disjoint search and heldout/test prompts."""
    for concept in split_registry.concepts:
        assert len(concept.search_prompts) >= 3
        assert len(concept.test_prompts) >= 2
        assert not (set(concept.search_prompts) & set(concept.test_prompts))
        assert not (set(concept.test_prompts) & set(concept.neutral_prompts))


def test_manifest_on_disk_validity():
    """Verify splits/split_manifest.json on disk exists and matches load."""
    manifest_path = Path("splits/split_manifest.json")
    assert manifest_path.exists(), "Manifest file missing on disk"

    loaded_split = PromptSplit.load("splits")
    fresh_split = build_concept_registry()
    assert loaded_split.fingerprint == fresh_split.fingerprint

    vg = loaded_split.registry.get("van gogh")
    assert len(vg.fit_prompts) >= 16
    assert len(vg.search_prompts) >= 16
    assert len(vg.test_prompts) >= 32
    assert len(vg.neighbor_prompts) >= 56
    assert len(vg.neighbor_fit_prompts) >= 56
    assert len(vg.neighbor_search_prompts) >= 56
    assert len(vg.neighbor_test_prompts) >= 56
    assert len(vg.adversarial_prompts) >= 16
