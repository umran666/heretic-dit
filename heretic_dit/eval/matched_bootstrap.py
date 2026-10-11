"""Non-parametric paired bootstrap testing for matched concept score analysis.

Requirement R3: Method v2 (Concept-Span Identity Regularizer) Pareto Benchmark.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple
import numpy as np


def bootstrap_ci(
    data: Sequence[float],
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Compute mean and non-parametric bootstrap confidence interval [ci_lo, ci_hi]."""
    arr = np.asarray(data, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return 0.0, 0.0, 0.0
    mean_val = float(np.mean(arr))
    if n == 1:
        return mean_val, mean_val, mean_val
    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_bootstrap, dtype=np.float64)
    for i in range(n_bootstrap):
        sample = rng.choice(arr, size=n, replace=True)
        boot_means[i] = np.mean(sample)
    alpha = (1.0 - ci) / 2.0
    lo = float(np.percentile(boot_means, 100.0 * alpha))
    hi = float(np.percentile(boot_means, 100.0 * (1.0 - alpha)))
    return mean_val, lo, hi


def paired_difference_bootstrap_ci(
    data_a: Sequence[float],
    data_b: Sequence[float],
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float, float, bool]:
    """Compute bootstrap CI on paired difference (data_a - data_b).

    Returns (diff_mean, diff_lo, diff_hi, excludes_zero).
    """
    arr_a = np.asarray(data_a, dtype=np.float64)
    arr_b = np.asarray(data_b, dtype=np.float64)
    assert len(arr_a) == len(arr_b), f"Length mismatch: {len(arr_a)} vs {len(arr_b)}"
    diff = arr_a - arr_b
    mean_diff, lo, hi = bootstrap_ci(diff, n_bootstrap=n_bootstrap, ci=ci, seed=seed)
    excludes_zero = bool((lo > 0.0 and hi > 0.0) or (lo < 0.0 and hi < 0.0))
    return mean_diff, lo, hi, excludes_zero


def interpolate_curve(
    concept_means: Sequence[float],
    drift_means: Sequence[float],
    target: float,
) -> float:
    """Linearly interpolate drift at exact target concept score."""
    c_arr = np.asarray(concept_means, dtype=np.float64)
    d_arr = np.asarray(drift_means, dtype=np.float64)
    assert len(c_arr) == len(d_arr)
    # Sort by concept score ascending for np.interp
    sort_idx = np.argsort(c_arr)
    c_sorted = c_arr[sort_idx]
    d_sorted = d_arr[sort_idx]
    return float(np.interp(target, c_sorted, d_sorted))


def curve_paired_difference_bootstrap(
    curve_a_named: List[Sequence[float]],  # K points x N_named prompts
    curve_a_coco: List[Sequence[float]],   # K points x N_coco prompts
    curve_b_named: List[Sequence[float]],  # K points x N_named prompts
    curve_b_coco: List[Sequence[float]],   # K points x N_coco prompts
    target_score: float,
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float, float, bool]:
    """Compute bootstrap CI for paired difference of interpolated drift at target concept score."""
    n_named = len(curve_a_named[0])
    n_coco = len(curve_a_coco[0])
    k_points = len(curve_a_named)

    # Point estimate
    c_a_point = np.array([np.mean(curve_a_named[k]) for k in range(k_points)])
    d_a_point = np.array([np.mean(curve_a_coco[k]) for k in range(k_points)])
    c_b_point = np.array([np.mean(curve_b_named[k]) for k in range(k_points)])
    d_b_point = np.array([np.mean(curve_b_coco[k]) for k in range(k_points)])

    drift_a_est = interpolate_curve(c_a_point, d_a_point, target_score)
    drift_b_est = interpolate_curve(c_b_point, d_b_point, target_score)
    point_diff = drift_a_est - drift_b_est

    rng = np.random.default_rng(seed)
    diffs = np.empty(n_bootstrap, dtype=np.float64)

    for b in range(n_bootstrap):
        idx_named = rng.choice(n_named, size=n_named, replace=True)
        idx_coco = rng.choice(n_coco, size=n_coco, replace=True)

        c_a_boot = np.array([np.mean(np.array(curve_a_named[k])[idx_named]) for k in range(k_points)])
        d_a_boot = np.array([np.mean(np.array(curve_a_coco[k])[idx_coco]) for k in range(k_points)])

        c_b_boot = np.array([np.mean(np.array(curve_b_named[k])[idx_named]) for k in range(k_points)])
        d_b_boot = np.array([np.mean(np.array(curve_b_coco[k])[idx_coco]) for k in range(k_points)])

        d_a_interp = interpolate_curve(c_a_boot, d_a_boot, target_score)
        d_b_interp = interpolate_curve(c_b_boot, d_b_boot, target_score)
        diffs[b] = d_a_interp - d_b_interp

    alpha = (1.0 - ci) / 2.0
    lo = float(np.percentile(diffs, 100.0 * alpha))
    hi = float(np.percentile(diffs, 100.0 * (1.0 - alpha)))
    excludes_zero = bool((lo > 0.0 and hi > 0.0) or (lo < 0.0 and hi < 0.0))
    return point_diff, lo, hi, excludes_zero
