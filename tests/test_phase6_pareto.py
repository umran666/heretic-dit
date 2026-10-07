"""Tests for Phase 6: Multi-objective Optuna Pareto search with NSGA-II."""

from __future__ import annotations

import pytest
import optuna

from heretic_dit.search import (
    ParetoSearchConfig,
    ParetoSearchResult,
    create_pareto_study,
    find_pareto_front,
    run_pareto_search,
    select_least_damage_trial,
)


def test_create_pareto_study():
    """Verify NSGA-II 3-objective study creation."""
    study = create_pareto_study(seed=42)
    assert len(study.directions) == 3
    assert study.directions == [
        optuna.study.StudyDirection.MINIMIZE,
        optuna.study.StudyDirection.MINIMIZE,
        optuna.study.StudyDirection.MINIMIZE,
    ]
    assert isinstance(study.sampler, optuna.samplers.NSGAIISampler)


def test_pareto_frontier_and_knee_selection():
    """Verify Pareto frontier extraction and least-damage knee point selection."""
    study = create_pareto_study(seed=123)

    # Add controlled trials:
    # Trial 0: Incomplete erasure, low damage
    # Trial 1: Good erasure, moderate damage (KNEE POINT)
    # Trial 2: Over-erasure, high damage
    # Trial 3: Dominated trial (high concept, high damage)
    trials_data = [
        (0.60, 0.05, 0.02),
        (0.12, 0.10, 0.04),
        (0.02, 0.45, 0.35),
        (0.80, 0.50, 0.40),
    ]

    for values in trials_data:
        trial = study.ask()
        study.tell(trial, values=values)

    front = find_pareto_front(study)
    assert len(front) >= 2  # Trials 0, 1, 2 are non-dominated

    # Select knee point meeting concept threshold <= 0.20
    best = select_least_damage_trial(study, max_concept_score=0.20)
    # Trial 1 should be selected (values: 0.12, 0.10, 0.04; total damage = 0.14 vs Trial 2's 0.80)
    assert best.values[0] == pytest.approx(0.12)
    assert best.values[1] == pytest.approx(0.10)
    assert best.values[2] == pytest.approx(0.04)


def test_run_pareto_search_end_to_end():
    """Verify end-to-end NSGA-II search and single held-out evaluation."""
    sampled_params_list = []
    heldout_calls = []

    def mock_eval_fn(params):
        sampled_params_list.append(dict(params))
        # Quadratic surrogate function favoring lambda ~ 10, gamma ~ 0.01, rank_k ~ 4
        concept_loss = 0.1 + abs(params["alpha"] - 1.0) * 0.1
        drift_loss = 0.05 + (1.0 / max(params["lambda_preserve"], 0.01)) * 0.01
        neighbor_damage = 0.02 + params["gamma_reg"] * 0.05
        return concept_loss, drift_loss, neighbor_damage

    def mock_heldout_fn(best_params):
        heldout_calls.append(dict(best_params))
        return {
            "test_concept_score": 0.11,
            "test_unnamed_concept_score": 0.13,
            "test_specificity_gap": 0.02,
        }

    config = ParetoSearchConfig(
        n_trials=8,
        seed=999,
        rank_k_choices=(1, 2, 4, 8),
        anchor_choices=("a painting", "an artwork"),
        site_subset_choices=("all", "to_k"),
    )

    result = run_pareto_search(
        eval_fn=mock_eval_fn,
        config=config,
        heldout_eval_fn=mock_heldout_fn,
    )

    assert isinstance(result, ParetoSearchResult)
    assert len(sampled_params_list) == 8
    # Heldout evaluation must be called exactly once
    assert len(heldout_calls) == 1
    assert heldout_calls[0] == result.best_params

    assert "concept_score" in result.search_metrics
    assert "neutral_drift" in result.search_metrics
    assert "neighbor_damage" in result.search_metrics

    assert result.heldout_eval is not None
    assert result.heldout_eval["test_concept_score"] == 0.11
    assert result.heldout_eval["test_specificity_gap"] == 0.02
