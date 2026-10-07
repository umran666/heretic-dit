"""Model adapters for Diffusion Transformers and Non-Autoregressive models."""

from heretic_dit.architectures.sites import (
    ArchSpec,
    EditSite,
    FluxSpec,
    GenericSpec,
    PixArtSpec,
    SD3Spec,
    UNetSpec,
    auto_detect_spec,
)

__all__ = [
    "ArchSpec",
    "EditSite",
    "FluxSpec",
    "GenericSpec",
    "PixArtSpec",
    "SD3Spec",
    "UNetSpec",
    "auto_detect_spec",
]
