"""Structural weight audit: verifying non-site parameters remain bit-identical.

Audits model weights after concept erasure / abliteration against the unedited base model.
Strictly verifies that ONLY weights corresponding to registered EditSites were modified,
and that all remaining model weights (backbone, encoders, unconditional self-attention,
image-stream DiT blocks, norms, biases, embeddings) are 100% bit-identical.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from heretic_dit.architectures.sites import ArchSpec, EditSite

__all__ = [
    "StructuralAuditReport",
    "audit_model_parameters",
]


@dataclass(frozen=True)
class StructuralAuditReport:
    """Report detailing weight parameter preservation between base and edited models."""

    total_parameters: int
    site_parameters_count: int
    modified_site_parameters: Tuple[str, ...]
    non_site_parameters_count: int
    non_site_bit_identical: bool
    max_non_site_diff: float
    unauthorized_mutations: Dict[str, float] = field(default_factory=dict)

    def assert_clean(self) -> None:
        """Assert that no unauthorized non-site parameter was modified."""
        if not self.non_site_bit_identical:
            mutations_summary = ", ".join(
                f"{k}: max_diff={v:.2e}" for k, v in list(self.unauthorized_mutations.items())[:5]
            )
            raise AssertionError(
                f"Structural audit failed: {len(self.unauthorized_mutations)} non-site parameter(s) "
                f"were modified (max diff {self.max_non_site_diff:.2e}). Unauthorized mutations: {mutations_summary}"
            )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_parameters": self.total_parameters,
            "site_parameters_count": self.site_parameters_count,
            "modified_site_parameters": list(self.modified_site_parameters),
            "non_site_parameters_count": self.non_site_parameters_count,
            "non_site_bit_identical": self.non_site_bit_identical,
            "max_non_site_diff": self.max_non_site_diff,
            "unauthorized_mutations_count": len(self.unauthorized_mutations),
        }


def audit_model_parameters(
    base_model: nn.Module,
    edited_model: nn.Module,
    spec: ArchSpec,
) -> StructuralAuditReport:
    """Audit all parameters in edited_model against base_model.

    Asserts that all parameters outside spec.edit_sites() are bit-identical.
    """
    # 1. Discover all allowed edit sites
    sites = spec.edit_sites(base_model)
    allowed_site_module_names = {site.module_name for site in sites}

    # Map parameter names to whether they belong to an edit site module
    base_params = dict(base_model.named_parameters())
    edited_params = dict(edited_model.named_parameters())

    if set(base_params.keys()) != set(edited_params.keys()):
        missing_in_edited = set(base_params.keys()) - set(edited_params.keys())
        extra_in_edited = set(edited_params.keys()) - set(base_params.keys())
        raise ValueError(
            f"Model parameter keys mismatch: missing={missing_in_edited}, extra={extra_in_edited}"
        )

    # Determine which parameter names belong to allowed edit site modules
    site_param_names: set[str] = set()
    for site_mod_name in allowed_site_module_names:
        for p_name in base_params:
            if p_name == site_mod_name or p_name.startswith(f"{site_mod_name}."):
                site_param_names.add(p_name)

    modified_sites: List[str] = []
    unauthorized: Dict[str, float] = {}
    max_non_site_diff = 0.0

    for name, p_base in base_params.items():
        p_edited = edited_params[name]

        is_site = name in site_param_names
        is_identical = torch.equal(p_base, p_edited)

        if is_site:
            if not is_identical:
                modified_sites.append(name)
        else:
            if not is_identical:
                diff = float((p_base.float() - p_edited.float()).abs().max().item())
                unauthorized[name] = diff
                if diff > max_non_site_diff:
                    max_non_site_diff = diff

    non_site_count = len(base_params) - len(site_param_names)
    clean = len(unauthorized) == 0

    return StructuralAuditReport(
        total_parameters=len(base_params),
        site_parameters_count=len(site_param_names),
        modified_site_parameters=tuple(modified_sites),
        non_site_parameters_count=non_site_count,
        non_site_bit_identical=clean,
        max_non_site_diff=max_non_site_diff,
        unauthorized_mutations=unauthorized,
    )
