#!/usr/bin/env python3
"""Trajectory-Space KL Divergence (D_KL) Diagnostic for Diffusion Weight Editing.

Implements the exact discrete DDPM path-space relative entropy estimator derived in Section 12.3:
    D_KL(P_theta || P_theta_star) = sum_{t=1}^T w_t * E_{x_t ~ p_t^theta} [ || eps_theta(x_t, t, c) - eps_theta_star(x_t, t, c) ||^2 ]
where:
    w_t = beta_t^2 / (2 * alpha_t * (1 - alpha_bar_t) * beta_tilde_t)
    beta_tilde_t = beta_t * (1 - alpha_bar_{t-1}) / (1 - alpha_bar_t)

Features:
- Common Random Numbers (CRN): Evaluates base and ablated pipelines on identical (x_0, epsilon, c) pairs.
- Stratified and Full-Grid Timestep Evaluation with variance reduction.
- Dual metric logging: Full latent D_KL and per-dimension d_KL = D_KL / (C * H * W).
- Timestep bin decomposition (early, mid, late noise schedule) to detect where probability drift accumulates.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor


def compute_ddpm_kl_weights(
    betas: Tensor,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Compute exact discrete DDPM KL transition weights w_t across timesteps.
    
    Args:
        betas: 1D Tensor of shape [T] containing the forward noise schedule beta_1, ..., beta_T.
        
    Returns:
        w_t: 1D Tensor of shape [T] of KL weights for each timestep t (1-indexed, stored at index t-1).
        alphas: 1D Tensor of shape [T] (1 - beta_t).
        alphas_cumprod: 1D Tensor of shape [T] (prod_{i=1}^t alpha_i).
    """
    T = betas.shape[0]
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    alphas_cumprod_prev = torch.cat([torch.tensor([1.0], dtype=betas.dtype, device=betas.device), alphas_cumprod[:-1]])
    
    # beta_tilde_t = beta_t * (1 - alpha_bar_{t-1}) / (1 - alpha_bar_t)
    one_minus_alphas_cumprod = 1.0 - alphas_cumprod
    one_minus_alphas_cumprod_prev = 1.0 - alphas_cumprod_prev
    
    beta_tilde = betas * one_minus_alphas_cumprod_prev / torch.clamp(one_minus_alphas_cumprod, min=1e-12)
    # At t=1 (index 0), beta_tilde_1 = beta_1 since alpha_bar_0 = 1.0
    beta_tilde[0] = betas[0]
    
    # w_t = beta_t^2 / (2 * alpha_t * (1 - alpha_bar_t) * beta_tilde_t)
    denominator = 2.0 * alphas * one_minus_alphas_cumprod * beta_tilde
    w_t = (betas ** 2) / torch.clamp(denominator, min=1e-12)
    
    return w_t, alphas, alphas_cumprod


def get_linear_beta_schedule(num_timesteps: int = 1000, beta_start: float = 0.00085, beta_end: float = 0.012) -> Tensor:
    """Standard Stable Diffusion linear beta schedule."""
    return torch.linspace(beta_start ** 0.5, beta_end ** 0.5, num_timesteps, dtype=torch.float64) ** 2


@torch.inference_mode()
def estimate_trajectory_kld(
    base_model: Any,
    edited_model: Any,
    cond_tokens: Tensor,
    alphas_cumprod: Tensor,
    kl_weights: Tensor,
    batch_latents_shape: Tuple[int, int, int, int] = (1, 4, 64, 64),
    sampled_timesteps: Optional[List[int]] = None,
    cfg_scale: float = 1.0,
    uncond_tokens: Optional[Tensor] = None,
    device: str = "cpu",
    autocast_dtype: Optional[torch.dtype] = None,
) -> Dict[str, Any]:
    """Estimate trajectory KL divergence using Common Random Numbers (CRN).
    
    Args:
        base_model: Pristine diffusion score network (predicts eps).
        edited_model: Ablated / weight-edited score network.
        cond_tokens: Text conditioning embeddings [N, seq_len, dim].
        alphas_cumprod: Cumulative product of alphas [T].
        kl_weights: Exact DDPM KL weights [T].
        batch_latents_shape: [B, C, H, W] latent shape.
        sampled_timesteps: Optional list of specific timesteps to evaluate (default: stratified 20 steps).
        cfg_scale: Classifier-free guidance scale s (default: 1.0 = no guidance).
        uncond_tokens: Unconditional conditioning tensor for CFG.
        device: Torch device.
        autocast_dtype: Optional dtype for inference (e.g., torch.bfloat16).
    """
    T = alphas_cumprod.shape[0]
    if sampled_timesteps is None:
        # 25 stratified timesteps across the diffusion trajectory
        sampled_timesteps = [int(i) for i in torch.linspace(0, T - 1, 25)]
        
    num_samples = cond_tokens.shape[0]
    total_dim = batch_latents_shape[1] * batch_latents_shape[2] * batch_latents_shape[3]
    
    prompt_klds: List[float] = []
    prompt_unweighted_mses: List[float] = []
    
    early_klds: List[float] = []
    mid_klds: List[float] = []
    late_klds: List[float] = []
    
    T_early = T // 3
    T_mid = 2 * (T // 3)
    
    w_sum = kl_weights[sampled_timesteps].sum().item()
    pi_t = 1.0 / len(sampled_timesteps)  # uniform sampling over candidate subset
    
    for i in range(num_samples):
        c = cond_tokens[i:i+1].to(device)
        u = uncond_tokens[i:i+1].to(device) if uncond_tokens is not None else None
        
        # Draw pristine latent x_0 and shared noise epsilon (CRN)
        x_0 = torch.randn(batch_latents_shape, device=device, dtype=torch.float32)
        noise = torch.randn(batch_latents_shape, device=device, dtype=torch.float32)
        
        sample_kld = 0.0
        sample_mse = 0.0
        sample_early = 0.0
        sample_mid = 0.0
        sample_late = 0.0
        
        for t_idx in sampled_timesteps:
            t_val = torch.tensor([t_idx], device=device, dtype=torch.long)
            a_bar = alphas_cumprod[t_idx].item()
            sigma = math.sqrt(max(1.0 - a_bar, 1e-12))
            
            # Common Random Numbers: exactly identical x_t fed to both models
            x_t = math.sqrt(a_bar) * x_0 + sigma * noise
            
            # Predict with base model
            eps_base = base_model(x_t, t_val, c)
            if cfg_scale > 1.0 and u is not None:
                eps_base_u = base_model(x_t, t_val, u)
                eps_base = eps_base_u + cfg_scale * (eps_base - eps_base_u)
                
            # Predict with edited model
            eps_edited = edited_model(x_t, t_val, c)
            if cfg_scale > 1.0 and u is not None:
                eps_edited_u = edited_model(x_t, t_val, u)
                eps_edited = eps_edited_u + cfg_scale * (eps_edited - eps_edited_u)
                
            # Calculate squared L2 norm over latent dimensions: || eps_theta - eps_theta* ||^2
            delta_eps = (eps_base.float() - eps_edited.float())
            sq_err = float((delta_eps ** 2).sum().item())
            
            w = kl_weights[t_idx].item()
            # Stratified Monte Carlo scaling: (T / len(sampled_timesteps)) * w * sq_err
            kld_step = (T / len(sampled_timesteps)) * w * sq_err
            
            sample_kld += kld_step
            sample_mse += sq_err
            
            if t_idx < T_early:
                sample_late += kld_step  # low noise = late denoising stage
            elif t_idx < T_mid:
                sample_mid += kld_step
            else:
                sample_early += kld_step  # high noise = early denoising stage
                
        prompt_klds.append(sample_kld)
        prompt_unweighted_mses.append(sample_mse / len(sampled_timesteps))
        early_klds.append(sample_early)
        mid_klds.append(sample_mid)
        late_klds.append(sample_late)
        
    mean_kld = float(torch.tensor(prompt_klds).mean().item())
    std_err_kld = float(torch.tensor(prompt_klds).std().item() / math.sqrt(max(num_samples, 1))) if num_samples > 1 else 0.0
    per_dim_kld = mean_kld / total_dim
    
    return {
        "trajectory_kld_mean": mean_kld,
        "trajectory_kld_stderr": std_err_kld,
        "per_dimension_kld": per_dim_kld,
        "unweighted_mse_mean": float(torch.tensor(prompt_unweighted_mses).mean().item()),
        "stage_breakdown": {
            "early_stage_high_noise_kld": float(torch.tensor(early_klds).mean().item()),
            "mid_stage_intermediate_kld": float(torch.tensor(mid_klds).mean().item()),
            "late_stage_fine_texture_kld": float(torch.tensor(late_klds).mean().item()),
        },
        "num_prompts": num_samples,
        "timesteps_evaluated": len(sampled_timesteps),
        "total_timesteps": T,
        "latent_dimension": total_dim,
    }


@torch.inference_mode()
def estimate_flow_matching_fisher_divergence(
    base_model: Any,
    edited_model: Any,
    cond_tokens: Tensor,
    batch_latents_shape: Tuple[int, int, int, int] = (1, 4, 64, 64),
    num_steps: int = 25,
    cfg_scale: float = 1.0,
    uncond_tokens: Optional[Tensor] = None,
    device: str = "cpu",
) -> Dict[str, Any]:
    """Estimate Velocity Fisher Discrepancy for Flow Matching / Rectified Flow ODEs (Section 18.2).

    Computes:
        D_Fisher = 0.5 * int_0^1 E_{x_t ~ P_theta} [ || v_theta(x_t, t, c) - v_theta*(x_t, t, c) ||_2^2 ] dt
    using Common Random Numbers (CRN) along the rectified flow interpolation path:
        x_t = (1 - t) * x_0 + t * x_1,  where x_0 ~ Data, x_1 ~ N(0, I).
    """
    num_samples = cond_tokens.shape[0]
    total_dim = batch_latents_shape[1] * batch_latents_shape[2] * batch_latents_shape[3]
    t_steps = torch.linspace(0.0, 1.0, num_steps, device=device)
    dt = 1.0 / float(num_steps)

    sample_fishers: List[float] = []

    for i in range(num_samples):
        c = cond_tokens[i:i + 1].to(device)
        u = uncond_tokens[i:i + 1].to(device) if uncond_tokens is not None else None

        x_0 = torch.randn(batch_latents_shape, device=device, dtype=torch.float32)
        x_1 = torch.randn(batch_latents_shape, device=device, dtype=torch.float32)

        integral = 0.0
        for t in t_steps:
            t_scalar = float(t.item())
            # Flow matching linear interpolation
            x_t = (1.0 - t_scalar) * x_0 + t_scalar * x_1

            v_base = base_model(x_t, t.unsqueeze(0), c)
            if cfg_scale > 1.0 and u is not None:
                v_base_u = base_model(x_t, t.unsqueeze(0), u)
                v_base = v_base_u + cfg_scale * (v_base - v_base_u)

            v_edited = edited_model(x_t, t.unsqueeze(0), c)
            if cfg_scale > 1.0 and u is not None:
                v_edited_u = edited_model(x_t, t.unsqueeze(0), u)
                v_edited = v_edited_u + cfg_scale * (v_edited - v_edited_u)

            delta_v = (v_base.float() - v_edited.float())
            sq_err = float((delta_v ** 2).sum().item())
            integral += 0.5 * sq_err * dt

        sample_fishers.append(integral)

    mean_fisher = float(torch.tensor(sample_fishers).mean().item())
    return {
        "velocity_fisher_divergence": mean_fisher,
        "per_dimension_fisher": mean_fisher / total_dim,
        "num_prompts": num_samples,
        "flow_steps": num_steps,
    }


def self_test():
    """Unit test with simulated pristine and ablated score networks."""
    print("=" * 60)
    print(" Running compute_trajectory_kld Self-Test on Synthetic SDE & ODE")
    print("=" * 60)
    
    T = 1000
    betas = get_linear_beta_schedule(T)
    w_t, alphas, alphas_cumprod = compute_ddpm_kl_weights(betas)
    
    print(f"[OK] Computed DDPM weights across T={T} steps.")
    print(f"     w_t min={w_t.min():.6e}, max={w_t.max():.6e}, median={w_t.median():.6e}")
    
    # Toy base model and perturbed edited model
    class ToyScoreNet(nn.Module):
        def __init__(self, perturbation: float = 0.0, is_conditional_only: bool = True):
            super().__init__()
            self.perturbation = perturbation
            self.is_conditional_only = is_conditional_only
            
        def forward(self, x_t: Tensor, t: Tensor, c: Tensor) -> Tensor:
            # Check if prompt is null/unconditional (zeros)
            is_uncond = bool((c == 0).all())
            perturb = 0.0 if (is_uncond and self.is_conditional_only) else self.perturbation
            return x_t * 0.1 + c[:, :x_t.shape[1], :x_t.shape[2], :x_t.shape[3]] + perturb
            
    c_tokens = torch.randn(5, 4, 16, 16)
    u_tokens = torch.zeros(5, 4, 16, 16)
    
    # Test 1: Bit-identical models -> KLD must be exactly 0.0
    base_net = ToyScoreNet(0.0)
    res_zero = estimate_trajectory_kld(
        base_net, base_net, c_tokens, alphas_cumprod, w_t,
        batch_latents_shape=(1, 4, 16, 16),
        sampled_timesteps=[10, 100, 250, 500, 750, 900],
    )
    assert abs(res_zero["trajectory_kld_mean"]) < 1e-7, f"Expected 0 KLD, got {res_zero['trajectory_kld_mean']}"
    print(f"[OK] Identity test passed: D_KL(P_theta || P_theta) = {res_zero['trajectory_kld_mean']:.6f}")
    
    # Test 2: Small perturbation delta=0.01 vs 2x perturbation delta=0.02
    # By quadratic form prediction in Section 12.3: D_KL should scale as delta^2 (factor of 4x)
    edited_small = ToyScoreNet(0.01)
    edited_double = ToyScoreNet(0.02)
    
    res_small = estimate_trajectory_kld(
        base_net, edited_small, c_tokens, alphas_cumprod, w_t,
        batch_latents_shape=(1, 4, 16, 16),
        sampled_timesteps=[50, 200, 500, 800],
    )
    res_double = estimate_trajectory_kld(
        base_net, edited_double, c_tokens, alphas_cumprod, w_t,
        batch_latents_shape=(1, 4, 16, 16),
        sampled_timesteps=[50, 200, 500, 800],
    )
    
    ratio = res_double["trajectory_kld_mean"] / max(res_small["trajectory_kld_mean"], 1e-12)
    print(f"[OK] Small edit (delta=0.01)  D_KL: {res_small['trajectory_kld_mean']:.6f} (per-dim: {res_small['per_dimension_kld']:.6e})")
    print(f"[OK] Double edit (delta=0.02) D_KL: {res_double['trajectory_kld_mean']:.6f} (per-dim: {res_double['per_dimension_kld']:.6e})")
    print(f"[OK] Scaling Ratio: {ratio:.3f}x (Theoretical quadratic prediction: 4.000x)")
    assert 3.9 < ratio < 4.1, f"Expected ~4.0x scaling, got {ratio}"
    
    # Test 3: CFG Quadratic Amplification Law (Theorem 3, Section 18.4)
    # With s=1.0 vs s=3.0: D_KL should scale by s^2 = 3.0^2 = 9.000x
    res_cfg1 = estimate_trajectory_kld(
        base_net, edited_small, c_tokens, alphas_cumprod, w_t,
        batch_latents_shape=(1, 4, 16, 16),
        sampled_timesteps=[100, 500, 800],
        cfg_scale=1.0,
        uncond_tokens=u_tokens,
    )
    res_cfg3 = estimate_trajectory_kld(
        base_net, edited_small, c_tokens, alphas_cumprod, w_t,
        batch_latents_shape=(1, 4, 16, 16),
        sampled_timesteps=[100, 500, 800],
        cfg_scale=3.0,
        uncond_tokens=u_tokens,
    )
    cfg_ratio = res_cfg3["trajectory_kld_mean"] / max(res_cfg1["trajectory_kld_mean"], 1e-12)
    print(f"[OK] CFG scale 1.0 D_KL: {res_cfg1['trajectory_kld_mean']:.6f}")
    print(f"[OK] CFG scale 3.0 D_KL: {res_cfg3['trajectory_kld_mean']:.6f}")
    print(f"[OK] CFG Scaling Ratio: {cfg_ratio:.3f}x (Theoretical s^2 prediction: 9.000x)")
    assert 8.9 < cfg_ratio < 9.1, f"Expected ~9.0x CFG scaling, got {cfg_ratio}"

    # Test 4: Flow Matching Fisher Divergence (Section 18.2)
    fm_zero = estimate_flow_matching_fisher_divergence(
        base_net, base_net, c_tokens, batch_latents_shape=(1, 4, 16, 16), num_steps=10
    )
    fm_small = estimate_flow_matching_fisher_divergence(
        base_net, edited_small, c_tokens, batch_latents_shape=(1, 4, 16, 16), num_steps=10
    )
    fm_double = estimate_flow_matching_fisher_divergence(
        base_net, edited_double, c_tokens, batch_latents_shape=(1, 4, 16, 16), num_steps=10
    )
    fm_ratio = fm_double["velocity_fisher_divergence"] / max(fm_small["velocity_fisher_divergence"], 1e-12)
    print(f"[OK] Flow Matching Fisher Identity: {fm_zero['velocity_fisher_divergence']:.6f}")
    print(f"[OK] Flow Matching Fisher (delta=0.01): {fm_small['velocity_fisher_divergence']:.6f}")
    print(f"[OK] Flow Matching Fisher (delta=0.02): {fm_double['velocity_fisher_divergence']:.6f}")
    print(f"[OK] Flow Matching Scaling Ratio: {fm_ratio:.3f}x (Theoretical quadratic prediction: 4.000x)")
    assert abs(fm_zero["velocity_fisher_divergence"]) < 1e-7
    assert 3.9 < fm_ratio < 4.1

    print("\n[SUCCESS] All trajectory KL divergence & Flow Matching analytical properties verified!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compute Trajectory KL Divergence between base and ablated diffusion models.")
    parser.add_argument("--self-test", action="store_true", help="Run self-test on synthetic VP-SDE score network.")
    args = parser.parse_args()
    
    if args.self_test or len(sys.argv) == 1:
        self_test()
    else:
        print("Use --self-test to verify mathematical implementation.")
