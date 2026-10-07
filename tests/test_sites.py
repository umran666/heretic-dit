"""Unit tests for ArchSpec registry and site discovery on tiny diffusers models."""

import pytest
import torch
from diffusers import (
    FluxTransformer2DModel,
    PixArtTransformer2DModel,
    SD3Transformer2DModel,
    UNet2DConditionModel,
)

from heretic_dit.architectures.diffusers_adapter import DiffusersModelAdapter
from heretic_dit.architectures.sites import (
    ArchSpec,
    EditSite,
    FluxSpec,
    PixArtSpec,
    SD3Spec,
    UNetSpec,
    auto_detect_spec,
)
from heretic_dit.interfaces import EditSpec


@pytest.fixture
def tiny_unet():
    """Create a tiny UNet2DConditionModel for rapid CPU testing."""
    return UNet2DConditionModel(
        sample_size=16,
        in_channels=4,
        out_channels=4,
        layers_per_block=1,
        block_out_channels=(32, 64),
        down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"),
        up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"),
        cross_attention_dim=32,
    )


@pytest.fixture
def tiny_pixart():
    """Create a tiny PixArtTransformer2DModel for rapid CPU testing."""
    return PixArtTransformer2DModel(
        sample_size=16,
        num_layers=2,
        patch_size=2,
        in_channels=4,
        num_attention_heads=2,
        attention_head_dim=16,
        cross_attention_dim=32,
        caption_channels=32,
    )


@pytest.fixture
def tiny_sd3():
    """Create a tiny SD3Transformer2DModel for rapid CPU testing."""
    return SD3Transformer2DModel(
        sample_size=16,
        patch_size=2,
        in_channels=4,
        num_layers=2,
        attention_head_dim=16,
        num_attention_heads=2,
        joint_attention_dim=32,
        caption_projection_dim=32,
        pooled_projection_dim=32,
        out_channels=4,
    )


@pytest.fixture
def tiny_flux():
    """Create a tiny FluxTransformer2DModel for rapid CPU testing."""
    return FluxTransformer2DModel(
        patch_size=1,
        in_channels=4,
        num_layers=1,
        num_single_layers=1,
        attention_head_dim=16,
        num_attention_heads=2,
        joint_attention_dim=32,
        pooled_projection_dim=32,
        axes_dims_rope=(4, 4, 8),
        guidance_embeds=True,
    )


def test_unet_sites_discovery_and_predict(tiny_unet):
    spec = auto_detect_spec(tiny_unet)
    assert isinstance(spec, UNetSpec)
    assert spec.name == "unet"

    sites = spec.edit_sites(tiny_unet)
    assert len(sites) > 0

    site_names = [s.module_name for s in sites]
    # Verify no self-attention (attn1) was selected
    for s in sites:
        name = s.module_name
        assert "attn1" not in name, f"Self-attention layer unexpectedly included: {name}"
        assert "attn2.to_k" in name or "attn2.to_v" in name
        assert isinstance(s.weight, torch.Tensor)

    # Test predict execution
    latents = torch.randn(1, 4, 16, 16)
    t = torch.tensor([50])
    cond = torch.randn(1, 10, 32)
    pred = spec.predict(tiny_unet, latents, t, cond)
    assert pred.shape == latents.shape

    # Test edit and rollback bit-exactness
    for s in sites:
        orig = s.weight.detach().clone()
        with torch.no_grad():
            s.weight.add_(0.5)
        assert not torch.equal(s.weight, orig)
        with torch.no_grad():
            s.weight.copy_(orig)
        assert torch.equal(s.weight, orig)


def test_pixart_sites_discovery_and_predict(tiny_pixart):
    spec = auto_detect_spec(tiny_pixart)
    assert isinstance(spec, PixArtSpec)
    assert spec.name == "pixart"

    sites = spec.edit_sites(tiny_pixart)
    assert len(sites) > 0

    site_names = [s.module_name for s in sites]
    for name in site_names:
        # Crucial check: attn1 is self-attention and must NEVER be selected
        assert "attn1" not in name, f"PixArt self-attention attn1 included: {name}"
        assert "attn2.to_k" in name or "attn2.to_v" in name
        assert "transformer_blocks" in name

    # Test predict execution
    latents = torch.randn(1, 4, 16, 16)
    t = torch.tensor([100])
    cond = torch.randn(1, 8, 32)
    pred = spec.predict(tiny_pixart, latents, t, cond)
    assert pred.shape == (1, 8, 16, 16)

    # Test edit and rollback bit-exactness
    for s in sites:
        orig = s.weight.detach().clone()
        with torch.no_grad():
            s.weight.add_(1.0)
        assert not torch.equal(s.weight, orig)
        with torch.no_grad():
            s.weight.copy_(orig)
        assert torch.equal(s.weight, orig)


def test_sd3_sites_discovery_and_predict(tiny_sd3):
    spec = auto_detect_spec(tiny_sd3)
    assert isinstance(spec, SD3Spec)
    assert spec.name == "sd3"

    sites = spec.edit_sites(tiny_sd3)
    site_names = [s.module_name for s in sites]

    # Primary sites must be present
    assert any("context_embedder" == name for name in site_names)
    assert any("time_text_embed.text_embedder" in name for name in site_names)

    # Crucial check: image-stream attn.to_k/to_v must NEVER be selected
    for name in site_names:
        assert not (("attn.to_k" in name or "attn.to_v" in name) and "add_" not in name), (
            f"SD3 image-stream layer unexpectedly selected: {name}"
        )

    # Test predict execution
    latents = torch.randn(1, 4, 16, 16)
    t = torch.tensor([250])
    cond = {
        "encoder_hidden_states": torch.randn(1, 12, 32),
        "pooled_projections": torch.randn(1, 32),
    }
    pred = spec.predict(tiny_sd3, latents, t, cond)
    assert pred.shape == latents.shape

    # Test edit and rollback bit-exactness
    for s in sites:
        orig = s.weight.detach().clone()
        with torch.no_grad():
            s.weight.add_(0.25)
        assert not torch.equal(s.weight, orig)
        with torch.no_grad():
            s.weight.copy_(orig)
        assert torch.equal(s.weight, orig)


def test_flux_sites_discovery_and_predict(tiny_flux):
    spec = auto_detect_spec(tiny_flux)
    assert isinstance(spec, FluxSpec)
    assert spec.name == "flux"

    sites = spec.edit_sites(tiny_flux)
    site_names = [s.module_name for s in sites]

    # Primary sites must be present
    assert any("context_embedder" == name for name in site_names)
    assert any("time_text_embed.text_embedder" in name for name in site_names)

    # Crucial check: single_transformer_blocks and image stream must NEVER be selected
    for name in site_names:
        assert "single_transformer_blocks" not in name, (
            f"Flux single_transformer_blocks unexpectedly selected: {name}"
        )
        assert not (("attn.to_k" in name or "attn.to_v" in name) and "add_" not in name), (
            f"Flux image-stream layer unexpectedly selected: {name}"
        )

    # Test predict execution with 3D latents
    latents = torch.randn(1, 16, 4)
    t = torch.tensor([500.0])
    cond = {
        "encoder_hidden_states": torch.randn(1, 8, 32),
        "pooled_projections": torch.randn(1, 32),
        "img_ids": torch.zeros(16, 3),
        "txt_ids": torch.zeros(8, 3),
        "guidance": torch.tensor([3.5]),
    }
    pred = spec.predict(tiny_flux, latents, t, cond)
    assert pred.shape == latents.shape

    # Test edit and rollback bit-exactness
    for s in sites:
        orig = s.weight.detach().clone()
        with torch.no_grad():
            s.weight.add_(0.1)
        assert not torch.equal(s.weight, orig)
        with torch.no_grad():
            s.weight.copy_(orig)
        assert torch.equal(s.weight, orig)


def test_adapter_integration_with_spec(tiny_pixart):
    adapter = DiffusersModelAdapter(tiny_pixart)
    assert isinstance(adapter.spec, PixArtSpec)

    # Verify discovered layers match PixArtSpec sites
    cross_k = adapter.get_cross_attention_layer_names(layer_types=("key",))
    for name in cross_k:
        assert "attn2.to_k" in name
        assert "attn1" not in name

    # Test temporary_edit context manager rollback
    first_k = cross_k[0]
    orig_weight = adapter.target_layers[first_k].module.weight.clone()
    subspace = torch.randn(adapter.target_layers[first_k].module.weight.shape[1], 1)
    subspace = subspace / subspace.norm()

    edit_spec = EditSpec(
        layers=[first_k],
        alpha=1.0,
        mode="orthogonal",
        side="input",
        subspace=subspace,
    )

    with adapter.temporary_edit(edit_spec):
        edited_weight = adapter.target_layers[first_k].module.weight
        assert not torch.equal(edited_weight, orig_weight)

    # Bit-exact restoration
    restored_weight = adapter.target_layers[first_k].module.weight
    assert torch.equal(restored_weight, orig_weight)
