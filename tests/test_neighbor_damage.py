"""Unit tests for neighbor damage objective calculation."""

from __future__ import annotations

import pytest
from heretic_dit.eval.classifiers import compute_neighbor_damage


def test_neighbor_damage_exact_smoke_run_case():
    """Verify exact case where neighbor self-score fell from 0.2335 to 0.0986."""
    base_scores = [0.2335]
    edited_scores = [0.0986]
    damage = compute_neighbor_damage(base_scores, edited_scores)
    expected = 0.2335 - 0.0986  # 0.1349
    assert abs(damage - expected) < 1e-6
    assert damage > 0.10, "Damage must reflect real drop, not report near zero!"


def test_neighbor_damage_multiple_artists_with_improvement():
    """Verify mean of max(0, base - edited) over multiple artists."""
    # Artist 1 dropped 0.20 -> 0.10 (drop = 0.10)
    # Artist 2 stayed same 0.30 -> 0.30 (drop = 0.0)
    # Artist 3 improved 0.15 -> 0.25 (drop = 0.0, not negative)
    base = [0.20, 0.30, 0.15]
    edited = [0.10, 0.30, 0.25]
    damage = compute_neighbor_damage(base, edited)
    expected = (0.10 + 0.0 + 0.0) / 3.0  # 0.033333...
    assert abs(damage - expected) < 1e-6


def test_neighbor_damage_validation():
    """Verify error handling on mismatched lengths or empty lists."""
    with pytest.raises(ValueError, match="Counts mismatch"):
        compute_neighbor_damage([0.1, 0.2], [0.1])

    with pytest.raises(ValueError, match="empty"):
        compute_neighbor_damage([], [])
