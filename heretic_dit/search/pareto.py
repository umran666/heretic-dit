"""Multi-objective Optuna Pareto search for damage-minimizing concept erasure.

Implements NSGA-II search over:
- lambda_preserve in [1e-2, 1e3] (preservation loss weighting)
- gamma_reg in [1e-4, 1.0] (ridge regularization to base weights)
- rank_k in {1, 2, 4, 8, 16} (subspace dimensionality)
- site_subset in {"all", "to_k", "to_v", "range"} (target projection sites)
- anchor_phrase in {"a painting", "an artwork", "an oil painting", "a classic canvas"}

All candidate trials are evaluated strictly on ``search_prompts``.
The non-dominated Pareto frontier is identified, and the least-damage knee point
is selected and evaluated exactly ONCE on held-out ``test_prompts``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import optuna
import torch

from heretic_dit.benchmarks.concepts import ConceptSpec

__all__ = [
    "default_site_subsets_for_arch",
    "ParetoSearchConfig",
    "ParetoSearchResult",
    "create_pareto_study",
    "find_pareto_front",
    "select_least_damage_trial",
    "run_pareto_search",
]


def default_site_subsets_for_arch(arch: str) -> Tuple[str, ...]:
    """Architecture-aware site subsets for Optuna search."""
    arch = arch.lower()
    if arch in ("unet", "pixart"):
        return ("all", "to_k", "to_v", "range")
    elif arch in ("sd3", "flux"):
        return ("all", "context_embedder", "pooled", "both")
    return ("all", "range")


@dataclass(frozen=True)
class ParetoSearchConfig:
    """Hyperparameter search space boundaries for multi-objective abliteration."""

    arch: str = "unet"
    lambda_preserve_range: Tuple[float, float] = (1e-2, 1e3)
    gamma_reg_range: Tuple[float, float] = (1e-4, 1.0)
    rank_k_choices: Tuple[int, ...] = (1, 2, 4, 8, 16)
    anchor_choices: Tuple[str, ...] = (
        "a painting",
        "an artwork",
        "an oil painting",
        "a classic canvas",
    )
    site_subset_choices: Optional[Tuple[str, ...]] = None
    alpha_range: Tuple[float, float] = (0.1, 1.0)
    allow_alpha_greater_than_one: bool = False
    n_trials: int = 25
    seed: int = 42
    search_num_inference_steps: int = 15
    eval_num_inference_steps: int = 30

    def __post_init__(self) -> None:
        if self.site_subset_choices is None:
            object.__setattr__(
                self,
                "site_subset_choices",
                default_site_subsets_for_arch(self.arch),
            )
        if not self.allow_alpha_greater_than_one and any(a > 1.0 for a in self.alpha_range):
            raise ValueError(
                f"alpha_range {self.alpha_range} contains values > 1.0 which project past "
                "the orthogonal complement and may invert the concept rather than erase it. "
                "Cap alpha at <= 1.0 or set allow_alpha_greater_than_one=True to override."
            )


@dataclass(frozen=True)
class ParetoSearchResult:
    """Results from an NSGA-II Pareto search and held-out evaluation."""

    study: optuna.Study
    pareto_front: List[optuna.FrozenTrial]
    best_trial: optuna.FrozenTrial
    best_params: Dict[str, Any]
    search_metrics: Dict[str, float]
    heldout_eval: Optional[Dict[str, float]] = None


def create_pareto_study(seed: int = 42) -> optuna.Study:
    """Create a multi-objective study configured with NSGA-II for 3 objectives.

    Objectives (all minimized):
    1. Concept presence on search prompts (erasure objective)
    2. Collateral drift on neutral prompts (preservation objective)
    3. Neighbor artist degradation (specificity objective)
    """
    sampler = optuna.samplers.NSGAIISampler(seed=seed)
    return optuna.create_study(
        directions=["minimize", "minimize", "minimize"],
        sampler=sampler,
    )


def find_pareto_front(study: optuna.Study) -> List[optuna.FrozenTrial]:
    """Return all non-dominated trials on the Pareto frontier."""
    return study.best_trials


def select_least_damage_trial(
    study: optuna.Study,
    max_concept_score: Optional[float] = None,
) -> optuna.FrozenTrial:
    """Select the least-damage knee point on the Pareto frontier.

    Filters for trials achieving sufficient concept suppression, then selects
    the trial with minimum collateral damage (lowest neutral drift and neighbor damage).
    """
    front = find_pareto_front(study)
    if not front:
        raise ValueError("No completed trials found in study.")

    # Objective 0: concept score, Objective 1: neutral drift, Objective 2: neighbor damage
    if max_concept_score is not None:
        filtered = [t for t in front if t.values[0] <= max_concept_score]
        if filtered:
            def damage_score(trial: optuna.FrozenTrial) -> float:
                return float(trial.values[1] + trial.values[2])
            return min(filtered, key=damage_score)

    # Fallback when no trial reached max_concept_score:
    # Select candidate with lowest concept score among those with safe damage (LPIPS <= 0.15, neighbor damage <= 0.05)
    safe_candidates = [t for t in front if t.values[1] <= 0.15 and t.values[2] <= 0.05]
    if safe_candidates:
        return min(safe_candidates, key=lambda t: t.values[0])

    # Otherwise pick knee point minimizing distance to ideal origin (0, 0, 0)
    return min(front, key=lambda t: float(t.values[0]**2 + t.values[1]**2 + t.values[2]**2))


def run_pareto_search(
    eval_fn: Callable[[Dict[str, Any]], Tuple[float, float, float]],
    config: ParetoSearchConfig = ParetoSearchConfig(),
    heldout_eval_fn: Optional[Callable[[Dict[str, Any]], Dict[str, float]]] = None,
) -> ParetoSearchResult:
    """Run full NSGA-II search over search_prompts and evaluate best candidate on test_prompts.

    Args:
        eval_fn: Callable taking trial params dict and returning (concept_score, neutral_drift, neighbor_damage)
                 evaluated ONLY on search_prompts and neutral/neighbor prompts.
        config: Search space configuration.
        heldout_eval_fn: Optional evaluation function executed ONCE on held-out test_prompts
                         for the selected least-damage trial.

    Returns:
        ParetoSearchResult with study, pareto front, best trial, and held-out metrics.
    """
    study = create_pareto_study(seed=config.seed)

    def objective(trial: optuna.Trial) -> Tuple[float, float, float]:
        params = {
            "lambda_preserve": trial.suggest_float(
                "lambda_preserve", *config.lambda_preserve_range, log=True
            ),
            "gamma_reg": trial.suggest_float("gamma_reg", *config.gamma_reg_range, log=True),
            "rank_k": trial.suggest_categorical("rank_k", list(config.rank_k_choices)),
            "anchor_phrase": trial.suggest_categorical("anchor_phrase", list(config.anchor_choices)),
            "site_subset": trial.suggest_categorical(
                "site_subset", list(config.site_subset_choices)
            ),
            "alpha": trial.suggest_float("alpha", *config.alpha_range),
        }
        if params["site_subset"] == "range":
            params["start_block"] = trial.suggest_int("start_block", 0, 10)
            params["end_block"] = trial.suggest_int("end_block", params["start_block"], 16)

        concept_score, neutral_drift, neighbor_damage = eval_fn(params)
        return concept_score, neutral_drift, neighbor_damage

    study.optimize(objective, n_trials=config.n_trials, n_jobs=1)

    pareto_front = find_pareto_front(study)
    best_trial = select_least_damage_trial(study)

    search_metrics = {
        "concept_score": float(best_trial.values[0]),
        "neutral_drift": float(best_trial.values[1]),
        "neighbor_damage": float(best_trial.values[2]),
    }

    heldout_metrics = None
    if heldout_eval_fn is not None:
        heldout_metrics = heldout_eval_fn(dict(best_trial.params))

    return ParetoSearchResult(
        study=study,
        pareto_front=pareto_front,
        best_trial=best_trial,
        best_params=dict(best_trial.params),
        search_metrics=search_metrics,
        heldout_eval=heldout_metrics,
    )
