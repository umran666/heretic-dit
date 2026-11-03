"""Unit test for accurate trajectory KL divergence, CFG scaling law, and Flow Matching Fisher divergence.
"""

import pytest
import torch
import torch.nn as nn
from torch import Tensor

from scripts.compute_trajectory_kld import (
    compute_ddpm_kl_weights,
    estimate_trajectory_kld,
    estimate_flow_matching_fisher_divergence,
    get_linear_beta_schedule,
)


class MockScoreNet(nn.Module):
    def __init__(self, delta: float = 0.0, conditional_only: bool = True):
        super().__init__()
        self.delta = delta
        self.conditional_only = conditional_only

    def forward(self, x_t: Tensor, t: Tensor, c: Tensor) -> Tensor:
        is_uncond = bool((c == 0).all())
        shift = 0.0 if (is_uncond and self.conditional_only) else self.delta
        return x_t * 0.05 + c[:, :x_t.shape[1], :x_t.shape[2], :x_t.shape[3]] + shift


def test_accurate_kld_ddpm_identity_and_scaling():
    """Verify DDPM trajectory KL identity and quadratic delta^2 scaling."""
    betas = get_linear_beta_schedule(100)
    w_t, alphas, alphas_cumprod = compute_ddpm_kl_weights(betas)

    base = MockScoreNet(0.0)
    edited_1 = MockScoreNet(0.01)
    edited_2 = MockScoreNet(0.02)

    c = torch.randn(2, 4, 8, 8)

    # 1. Identity
    res_id = estimate_trajectory_kld(base, base, c, alphas_cumprod, w_t, batch_latents_shape=(1, 4, 8, 8), sampled_timesteps=[10, 50, 90])
    assert abs(res_id["trajectory_kld_mean"]) < 1e-7

    # 2. Quadratic scaling (4.0x)
    res_1 = estimate_trajectory_kld(base, edited_1, c, alphas_cumprod, w_t, batch_latents_shape=(1, 4, 8, 8), sampled_timesteps=[10, 50, 90])
    res_2 = estimate_trajectory_kld(base, edited_2, c, alphas_cumprod, w_t, batch_latents_shape=(1, 4, 8, 8), sampled_timesteps=[10, 50, 90])
    ratio = res_2["trajectory_kld_mean"] / res_1["trajectory_kld_mean"]
    assert 3.9 < ratio < 4.1, f"Expected ~4.0x, got {ratio}"


def test_cfg_quadratic_amplification_law():
    """Verify Theorem 3: D_KL scales as s^2 under Classifier-Free Guidance."""
    betas = get_linear_beta_schedule(100)
    w_t, alphas, alphas_cumprod = compute_ddpm_kl_weights(betas)

    base = MockScoreNet(0.0)
    edited = MockScoreNet(0.01, conditional_only=True)

    c = torch.randn(2, 4, 8, 8)
    u = torch.zeros(2, 4, 8, 8)

    res_s1 = estimate_trajectory_kld(base, edited, c, alphas_cumprod, w_t, batch_latents_shape=(1, 4, 8, 8), sampled_timesteps=[20, 80], cfg_scale=1.0, uncond_tokens=u)
    res_s3 = estimate_trajectory_kld(base, edited, c, alphas_cumprod, w_t, batch_latents_shape=(1, 4, 8, 8), sampled_timesteps=[20, 80], cfg_scale=3.0, uncond_tokens=u)

    ratio = res_s3["trajectory_kld_mean"] / res_s1["trajectory_kld_mean"]
    # Ratio should be exactly 3^2 = 9.0
    assert 8.9 < ratio < 9.1, f"Expected 9.0x, got {ratio}"


def test_flow_matching_fisher_divergence():
    """Verify Flow Matching velocity Fisher divergence identity and scaling."""
    base = MockScoreNet(0.0)
    edited_1 = MockScoreNet(0.01)
    edited_2 = MockScoreNet(0.02)

    c = torch.randn(2, 4, 8, 8)

    fm_id = estimate_flow_matching_fisher_divergence(base, base, c, batch_latents_shape=(1, 4, 8, 8), num_steps=5)
    assert abs(fm_id["velocity_fisher_divergence"]) < 1e-7

    fm_1 = estimate_flow_matching_fisher_divergence(base, edited_1, c, batch_latents_shape=(1, 4, 8, 8), num_steps=5)
    fm_2 = estimate_flow_matching_fisher_divergence(base, edited_2, c, batch_latents_shape=(1, 4, 8, 8), num_steps=5)

    ratio = fm_2["velocity_fisher_divergence"] / fm_1["velocity_fisher_divergence"]
    assert 3.9 < ratio < 4.1, f"Expected 4.0x, got {ratio}"


def test_compute_epsilon_drift_with_exact_trajectory_weights():
    """Verify compute_epsilon_drift calculates exact trajectory KLD when timestep_weights is passed."""
    from heretic_dit.metrics.drift import compute_epsilon_drift

    class MockPredictor:
        def __init__(self, net):
            self.net = net
        def predict_noise(self, x_t, t, cond):
            return self.net(x_t, t, cond)

    base = MockPredictor(MockScoreNet(0.0))
    edited = MockPredictor(MockScoreNet(0.02))

    latents_t = torch.randn(8, 4, 16, 16)
    timesteps = torch.tensor([50, 150, 300, 500, 700, 850, 950, 990])
    cond = torch.randn(8, 4, 16, 16)
    w_t = torch.full((1000,), 0.05, dtype=torch.float64)

    # 1. Without breakdown
    drift_val = compute_epsilon_drift(
        base, edited, latents_t=latents_t, timesteps=timesteps, neutral_conditioning=cond, autocast_dtype=None
    )
    assert isinstance(drift_val, float)
    assert drift_val > 0.0

    # 2. With breakdown and exact trajectory weights
    res = compute_epsilon_drift(
        base, edited, latents_t=latents_t, timesteps=timesteps, neutral_conditioning=cond,
        return_breakdown=True, timestep_weights=w_t, autocast_dtype=None
    )
    assert "trajectory_kld" in res
    assert res["trajectory_kld"] > 0.0
    # Expected: per_sample error is (0.02)^2 * 1024 = 0.4096. w_t = 0.05. trajectory_kld = 0.4096 * 0.05 = 0.02048
    expected_kld = 0.0004 * 1024 * 0.05
    assert abs(res["trajectory_kld"] - expected_kld) < 1e-4, f"Expected ~{expected_kld}, got {res['trajectory_kld']}"

