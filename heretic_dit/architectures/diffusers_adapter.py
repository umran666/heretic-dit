"""Diffusers model adapter for cross-attention layer discovery, activation extraction,
and reversible weight projections on UNet and DiT architectures.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from typing import Any, Dict, Generator, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
from torch import Tensor

from heretic_dit.architectures.sites import ArchSpec, EditSite, auto_detect_spec
from heretic_dit.core.projector import ProjectionMode, ProjectionSide, project_weights, project_weights_
from heretic_dit.interfaces import EditSpec, NoisePredictor


@dataclass
class TargetLayerInfo:
    """Metadata for an abliterable cross-attention layer."""
    name: str
    module: nn.Module
    weight_shape: Tuple[int, ...]
    is_cross_attention: bool
    layer_type: str  # 'key', 'value', 'query', or 'other'


class DiffusersModelAdapter(NoisePredictor):
    """Adapter for Diffusers UNet and Diffusion Transformer (DiT) models.
    
    Provides:
    - Automatic discovery of cross-attention key and value projection weights via ArchSpec.
    - Activation capture during diffusion inference via forward hooks.
    - Safe in-place parameter editing with context-managed rollbacks.
    - Implementation of the `NoisePredictor` protocol for epsilon-drift evaluation.
    """

    def __init__(self, model: nn.Module, is_dit: bool = False, spec: Optional[ArchSpec] = None):
        """Initialize adapter.
        
        Args:
            model: The denoising backbone (UNet2DConditionModel or DiT transformer).
            is_dit: Backward-compatibility flag. If spec is not given and is_dit=True,
                   auto_detect_spec will properly identify the DiT variant.
            spec: Explicit ArchSpec instance (UNetSpec, PixArtSpec, SD3Spec, FluxSpec, GenericSpec).
        """
        super().__init__()
        self.model = model
        self.is_dit = is_dit
        self.spec: ArchSpec = spec if spec is not None else auto_detect_spec(model)
        self.target_layers: Dict[str, TargetLayerInfo] = self._discover_target_layers()

    def _discover_target_layers(self) -> Dict[str, TargetLayerInfo]:
        """Discover valid edit sites delegating to self.spec."""
        targets: Dict[str, TargetLayerInfo] = {}
        sites = self.spec.edit_sites(self.model)

        for s in sites:
            name = s.module_name
            module = s.module
            weight_shape = tuple(module.weight.shape)
            lower_name = name.lower()

            if any(k in lower_name for k in ["to_k", "k_proj", "key", "add_k"]):
                layer_type = "key"
            elif any(v in lower_name for v in ["to_v", "v_proj", "value", "add_v"]):
                layer_type = "value"
            elif any(q in lower_name for q in ["to_q", "q_proj", "query"]):
                layer_type = "query"
            else:
                layer_type = s.role

            targets[name] = TargetLayerInfo(
                name=name,
                module=module,
                weight_shape=weight_shape,
                is_cross_attention=True,
                layer_type=layer_type,
            )

        return targets

    def get_cross_attention_layer_names(self, layer_types: Tuple[str, ...] = ("key", "value")) -> List[str]:
        """Return names of discovered cross-attention layers matching target types."""
        return [
            name for name, info in self.target_layers.items()
            if info.is_cross_attention and info.layer_type in layer_types
        ]

    def predict_noise(
        self,
        latents: Tensor,
        timesteps: Tensor,
        conditioning: Any,
        **kwargs: Any,
    ) -> Tensor:
        """Evaluate model noise prediction epsilon_theta(x_t, t, c) via self.spec."""
        return self.spec.predict(self.model, latents, timesteps, conditioning, **kwargs)


    def apply_edit(self, spec: EditSpec) -> Dict[str, Tensor]:
        """Apply an EditSpec to the target layers, returning original weights for rollback.
        
        Args:
            spec: The EditSpec defining target layers, alpha, mode, and subspace.
            
        Returns:
            Dictionary mapping layer names to their original detached weight tensors.
        """
        if spec.subspace is None and spec.mode != "preserve_lstsq":
            raise ValueError("EditSpec.subspace must not be None to apply an edit.")

        saved_weights: Dict[str, Tensor] = {}
        subspace = spec.subspace

        for layer_name in spec.layers:
            if layer_name not in self.target_layers:
                continue

            module = self.target_layers[layer_name].module
            weight = module.weight

            # Save clean clone of original weight
            saved_weights[layer_name] = weight.detach().clone()

            # Apply projection update with alpha scaling
            # W* = (1 - alpha) * W + alpha * Project(W)
            if spec.alpha == 0.0:
                continue
            elif spec.alpha == 1.0:
                project_weights_(
                    weight,
                    subspace,
                    mode=spec.mode,
                    side=spec.side,
                    regularization=spec.regularization,
                    c_e=spec.c_e,
                    c_a=spec.c_a,
                    c_p=spec.c_p,
                    lambda_preserve=spec.lambda_preserve,
                    gamma_reg=spec.gamma_reg,
                )
            else:
                projected = project_weights(
                    weight,
                    subspace,
                    mode=spec.mode,
                    side=spec.side,
                    regularization=spec.regularization,
                    c_e=spec.c_e,
                    c_a=spec.c_a,
                    c_p=spec.c_p,
                    lambda_preserve=spec.lambda_preserve,
                    gamma_reg=spec.gamma_reg,
                )
                with torch.no_grad():
                    weight.copy_((1.0 - spec.alpha) * weight + spec.alpha * projected)

        return saved_weights

    def rollback_edit(self, saved_weights: Dict[str, Tensor]) -> None:
        """Restore original weights saved by `apply_edit`."""
        with torch.no_grad():
            for layer_name, orig_weight in saved_weights.items():
                if layer_name in self.target_layers:
                    self.target_layers[layer_name].module.weight.copy_(orig_weight)

    @contextlib.contextmanager
    def temporary_edit(self, spec: EditSpec) -> Generator[DiffusersModelAdapter, None, None]:
        """Context manager applying an edit temporarily and guaranteeing restoration."""
        saved_weights = self.apply_edit(spec)
        try:
            yield self
        finally:
            self.rollback_edit(saved_weights)
