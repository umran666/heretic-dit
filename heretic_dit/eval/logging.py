"""Standardized metrics logging to results/<arch>/<concept>/<run_id>/metrics.json.

Ensures every experimental run logs reproducible, structured metrics tagged with
model architecture, concept, run ID, seed, config hash, and timestamp.
"""

from __future__ import annotations

import datetime
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

__all__ = [
    "compute_config_hash",
    "log_metrics",
    "load_metrics",
]


def compute_config_hash(config: Mapping[str, Any]) -> str:
    """Compute a deterministic SHA-256 hex digest for a configuration mapping."""
    canonical_json = json.dumps(config, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()


def log_metrics(
    output_dir: str | Path,
    arch: str,
    concept: str,
    run_id: str,
    seed: int,
    config: Mapping[str, Any],
    metrics: Mapping[str, Any],
    metadata: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Save standardized experiment run metrics.

    Writes to ``{output_dir}/{arch}/{concept}/{run_id}/metrics.json``.

    Args:
        output_dir: Root results directory (e.g. ``"results"``).
        arch: Target model architecture slug (e.g. ``"sd14"``, ``"pixart"``, ``"sd35"``, ``"flux"``).
        concept: Erased concept slug (e.g. ``"van-gogh"``).
        run_id: Unique run identifier.
        seed: Experiment pseudo-random generator seed.
        config: Full experiment configuration dictionary.
        metrics: Dictionary of computed evaluation metrics (specificity, FID, LPIPS, etc.).
        metadata: Optional additional execution details (e.g. hardware, timestamps).

    Returns:
        Path to the written ``metrics.json`` file.
    """
    target_dir = Path(output_dir) / arch / concept / run_id
    target_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = target_dir / "metrics.json"

    config_hash = compute_config_hash(config)
    timestamp = datetime.datetime.now(datetime.timezone.utc).isoformat()

    payload = {
        "arch": str(arch),
        "concept": str(concept),
        "run_id": str(run_id),
        "seed": int(seed),
        "config_hash": config_hash,
        "timestamp": timestamp,
        "config": dict(config),
        "metrics": dict(metrics),
        "metadata": dict(metadata or {}),
    }

    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, default=str)
        handle.write("\n")

    return metrics_path


def load_metrics(metrics_path: str | Path) -> Dict[str, Any]:
    """Load and return standardized metrics from a metrics.json file."""
    path = Path(metrics_path)
    if not path.exists():
        raise FileNotFoundError(f"Metrics file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)
