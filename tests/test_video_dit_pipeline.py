"""Unit tests for 3D Spatio-Temporal Video DiT site discovery and lag-windowed motion covariance.
"""

import pytest
import torch
import torch.nn as nn

from heretic_dit.architectures.sites import (
    CogVideoXSpec,
    WanSpec,
    HunyuanVideoSpec,
    auto_detect_spec,
    EditSite,
)
from heretic_dit.core.subspace import compute_spatiotemporal_motion_covariance


class MockCogVideoXTransformer3DModel(nn.Module):
    """Mock simulating CogVideoX transformer blocks with attn1 (self) and attn2 (cross)."""

    def __init__(self):
        super().__init__()
        self.transformer_blocks = nn.ModuleList([
            nn.ModuleDict({
                "attn1": nn.ModuleDict({
                    "to_q": nn.Linear(1920, 1920),
                    "to_k": nn.Linear(1920, 1920),
                    "to_v": nn.Linear(1920, 1920),
                }),
                "attn2": nn.ModuleDict({
                    "to_q": nn.Linear(1920, 1920),
                    "to_k": nn.Linear(1920, 1920),
                    "to_v": nn.Linear(1920, 1920),
                }),
                "ff": nn.Linear(1920, 1920),
            })
            for _ in range(3)
        ])


class MockWanModel(nn.Module):
    """Mock simulating Wan2.1 transformer with WanSelfAttention and WanT2VCrossAttention."""

    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([
            nn.ModuleDict({
                "attn1": nn.ModuleDict({
                    "to_q": nn.Linear(4096, 4096),
                    "to_k": nn.Linear(4096, 4096),
                    "to_v": nn.Linear(4096, 4096),
                }),
                "attn2": nn.ModuleDict({
                    "to_q": nn.Linear(4096, 4096),
                    "to_k": nn.Linear(4096, 4096),
                    "to_v": nn.Linear(4096, 4096),
                }),
            })
            for _ in range(4)
        ])


class MockHunyuanVideoTransformer3DModel(nn.Module):
    """Mock simulating HunyuanVideo dual-stream blocks."""

    def __init__(self):
        super().__init__()
        self.context_embedder = nn.Linear(4096, 3072)
        self.transformer_blocks = nn.ModuleList([
            nn.ModuleDict({
                "img_attn": nn.Linear(3072, 3072),
                "add_k_proj": nn.Linear(3072, 3072),
                "add_v_proj": nn.Linear(3072, 3072),
            })
            for _ in range(4)
        ])


def test_spatiotemporal_motion_covariance_properties():
    """Verify lag-windowed covariance satisfies symmetry and positive-definiteness."""
    torch.manual_seed(42)
    # 8 frames, 16 spatial tokens, dim 32
    f_len, s_len, d = 8, 16, 32
    # Create smooth video motion across frames: z_t = 0.8 * z_{t-1} + 0.2 * noise
    acts = torch.zeros(f_len, s_len, d, dtype=torch.float64)
    acts[0] = torch.randn(s_len, d, dtype=torch.float64)
    for t in range(1, f_len):
        acts[t] = 0.8 * acts[t - 1] + 0.2 * torch.randn(s_len, d, dtype=torch.float64)

    cov = compute_spatiotemporal_motion_covariance(acts, max_lag=2, regularization=1e-4)

    # 1. Shape check
    assert cov.shape == (d, d), f"Expected shape ({d}, {d}), got {cov.shape}"

    # 2. Strict symmetry check
    sym_err = torch.linalg.matrix_norm(cov - cov.T).item()
    assert sym_err < 1e-12, f"Matrix is not strictly symmetric: error {sym_err}"

    # 3. Strict positive-definiteness check (all eigenvalues > 0)
    eigenvalues = torch.linalg.eigvalsh(cov)
    min_eig = eigenvalues.min().item()
    assert min_eig > 0.0, f"Covariance is not positive definite: min eigenvalue = {min_eig}"

    # 4. Multi-batch input check (B, F, S, d)
    batch_acts = torch.randn(2, 6, 10, d, dtype=torch.float32)
    b_cov = compute_spatiotemporal_motion_covariance(batch_acts, max_lag=2)
    assert b_cov.shape == (d, d)
    assert torch.linalg.matrix_norm(b_cov - b_cov.T).item() < 1e-12


def test_video_dit_site_discovery_and_protection():
    """Verify video specs discover text cross-attention while strictly protecting self-attention."""
    # 1. CogVideoX
    cog_model = MockCogVideoXTransformer3DModel()
    cog_spec = CogVideoXSpec()
    cog_sites = cog_spec.edit_sites(cog_model)

    # 3 blocks * 2 sites (to_k, to_v in attn2) = 6 sites
    assert len(cog_sites) == 6, f"Expected 6 cross-attention sites for CogVideoX, got {len(cog_sites)}"
    for s in cog_sites:
        assert "attn2" in s.module_name, f"Expected attn2 site, got {s.module_name}"
        assert "attn1" not in s.module_name, f"Forbidden attn1 self-attention discovered: {s.module_name}"

    # Auto-detection
    detected_cog = auto_detect_spec(cog_model)
    assert isinstance(detected_cog, CogVideoXSpec)

    # 2. Wan2.1
    wan_model = MockWanModel()
    wan_spec = WanSpec()
    wan_sites = wan_spec.edit_sites(wan_model)

    # 4 blocks * 2 sites (to_k, to_v in attn2) = 8 sites
    assert len(wan_sites) == 8, f"Expected 8 cross-attention sites for Wan, got {len(wan_sites)}"
    for s in wan_sites:
        assert "attn2" in s.module_name
        assert "attn1" not in s.module_name

    detected_wan = auto_detect_spec(wan_model)
    assert isinstance(detected_wan, WanSpec)

    # 3. HunyuanVideo
    hunyuan_model = MockHunyuanVideoTransformer3DModel()
    hunyuan_spec = HunyuanVideoSpec()
    hunyuan_sites = hunyuan_spec.edit_sites(hunyuan_model)

    # 1 context_embedder + 4 blocks * 2 sites (add_k_proj, add_v_proj) = 9 sites
    assert len(hunyuan_sites) == 9, f"Expected 9 text sites for HunyuanVideo, got {len(hunyuan_sites)}"
    for s in hunyuan_sites:
        assert "img_attn" not in s.module_name, f"Forbidden image attention discovered: {s.module_name}"

    detected_hunyuan = auto_detect_spec(hunyuan_model)
    assert isinstance(detected_hunyuan, HunyuanVideoSpec)
