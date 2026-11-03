"""Unit tests and empirical verification of Section 20 Theorems:
Higher-Order Trajectory Integration, Numerical Adversarial Escape, and In-Flight Retraction in Diffusion ODE/Flow Solvers.
"""

import math
import pytest
import torch
from heretic_dit.core.subspace import retract_latent_subspace


class TestSection20Theorems:
    def test_flow_matching_subspace_invariance_and_gain_identity(self):
        """Theorem 20.1: In Flow Matching, d(P x_t)/dt = 0, so y_n = P x_1 is strictly conserved (gain = 1.0)."""
        torch.manual_seed(42)
        d = 32
        k = 2
        # Construct orthogonal projector P = V V^T
        v, _ = torch.linalg.qr(torch.randn(d, k, dtype=torch.float64))
        p = v @ v.T
        f = torch.eye(d, dtype=torch.float64) - p

        # Initial random noise x_1 ~ N(0, I)
        x_1 = torch.randn(d, dtype=torch.float64)
        y_1 = p @ x_1
        assert torch.norm(y_1) > 0.1  # Non-zero projection

        # Run Euler solver from t=1 to t=0 with N=50 steps under ablated velocity v^*(x, t) = F @ v(x, t)
        steps = 50
        dt = -1.0 / steps
        x_t = x_1.clone()

        for step in range(steps):
            t = 1.0 + step * dt
            # Arbitrary nonlinear velocity network
            raw_v = torch.sin(x_t * 2.0) + torch.cos(torch.tensor(t))
            ablated_v = f @ raw_v  # P @ ablated_v == 0
            assert torch.allclose(p @ ablated_v, torch.zeros(d, dtype=torch.float64), atol=1e-12)

            # Update step
            x_t = x_t + dt * ablated_v
            # Measure leakage state y_t = P x_t
            y_t = p @ x_t
            # Verify exact conservation: y_t == y_1
            assert torch.allclose(y_t, y_1, atol=1e-12), f"Leakage drifted at step {step}: ||y_t - y_1|| = {torch.norm(y_t - y_1)}"

        # At endpoint t=0, final state x_0 has exact identical subspace component P x_0 == P x_1
        y_0 = p @ x_t
        gain = torch.norm(y_0) / torch.norm(y_1)
        assert abs(gain.item() - 1.0) < 1e-12

    def test_in_flight_latent_retraction_guarantee(self):
        """Theorem 20.2: Retraction operator R = I - P guarantees P x_n == 0 identically for all n."""
        torch.manual_seed(123)
        d = 48
        k = 3
        v, _ = torch.linalg.qr(torch.randn(d, k, dtype=torch.float64))
        p = v @ v.T
        f = torch.eye(d, dtype=torch.float64) - p  # Retraction R = F

        # Initial noise
        x_init = torch.randn(d, dtype=torch.float64)
        # Apply initial retraction
        x_retracted = f @ x_init
        assert torch.allclose(p @ x_retracted, torch.zeros(d, dtype=torch.float64), atol=1e-12)

        # Integrate with Midpoint / RK2 solver
        steps = 25
        dt = -1.0 / steps
        x_curr = x_retracted.clone()

        for step in range(steps):
            t = 1.0 + step * dt
            # Stage 1
            k1 = f @ torch.tanh(x_curr * 1.5)
            # Stage 2
            x_mid = x_curr + 0.5 * dt * k1
            k2 = f @ torch.tanh(x_mid * 1.5)
            # Update + in-flight retraction guard
            x_next = f @ (x_curr + dt * k2)
            assert torch.allclose(p @ x_next, torch.zeros(d, dtype=torch.float64), atol=1e-12)
            x_curr = x_next

        assert torch.norm(p @ x_curr).item() < 1e-15

    def test_ddpm_noise_amplification_law(self):
        """Theorem 20.3: In DDPM with score ablation, endpoint subspace gain is 1 / sqrt(alpha_bar_T)."""
        alpha_bar_T = 0.001  # Typical T=1000 schedule endpoint
        expected_amplification = 1.0 / math.sqrt(alpha_bar_T)  # ~ 31.6227

        # Simulate DDIM unrolling recurrence y_{n+1} = sqrt(alpha_{n+1} / alpha_n) * y_n
        alpha_bars = [alpha_bar_T + (1.0 - alpha_bar_T) * (i / 100.0) for i in range(101)]
        y_0 = 1.0  # Normalized initial projection at t=T
        y_curr = y_0

        for n in range(len(alpha_bars) - 1):
            ratio = math.sqrt(alpha_bars[n + 1] / alpha_bars[n])
            y_curr = ratio * y_curr

        final_amplification = y_curr / y_0
        assert math.isclose(final_amplification, expected_amplification, rel_tol=1e-9)

    def test_mmdit_dual_stream_leakage_and_joint_remedy(self):
        """Theorem 20.4: Text-only ablation permits image-image self-attention bypass; joint projection cures it."""
        torch.manual_seed(42)
        d = 16
        seq_img = 4
        seq_txt = 4

        # Concept direction c
        c = torch.randn(d, 1, dtype=torch.float64)
        c = c / torch.norm(c)
        p = c @ c.T
        f = torch.eye(d, dtype=torch.float64) - p

        # Weights: W_v_txt, W_v_img, W_o_img
        w_v_txt = torch.randn(d, d, dtype=torch.float64)
        w_v_img = torch.randn(d, d, dtype=torch.float64)
        w_o_img = torch.randn(d, d, dtype=torch.float64)

        # Text-only ablation: W_v_txt_star = F @ W_v_txt
        w_v_txt_star = f @ w_v_txt

        # Hidden states with concept alignment in both modalities
        h_txt = c.T.repeat(seq_txt, 1)  # (seq_txt, d) aligned with concept
        h_img = c.T.repeat(seq_img, 1)  # (seq_img, d) image latent has concept traces

        # Compute values
        v_txt_ablated = h_txt @ w_v_txt_star.T  # (seq_txt, d)
        v_img_unmodified = h_img @ w_v_img.T    # (seq_img, d)

        # Attention weights: A_img_img and A_img_txt (uniform 0.5 for demonstration)
        # Image stream output before W_o:
        attn_out_img = 0.5 * (v_img_unmodified.mean(dim=0, keepdim=True) + v_txt_ablated.mean(dim=0, keepdim=True))

        # Notice: v_txt_ablated has concept ablated from its input transformation,
        # but v_img_unmodified still carries the concept!
        leakage_image_stream = torch.norm(p @ attn_out_img.T).item()
        assert leakage_image_stream > 0.05, "Image-image pathway leaked concept!"

        # Remedy: Joint Output Projector Folding W_o_img_star = F @ W_o_img
        w_o_img_star = f @ w_o_img
        final_out_secured = attn_out_img @ w_o_img_star.T
        leakage_secured = torch.norm(p @ final_out_secured.T).item()
        assert leakage_secured < 1e-14, "Joint output projector provably eliminated leakage!"

    def test_retract_latent_subspace_api_multidimensional(self):
        """Verify retract_latent_subspace handles arbitrary (batch, channels, height, width) shapes and dtypes."""
        torch.manual_seed(42)
        b, c, h, w = 2, 16, 8, 8
        d = 16
        k = 2

        # Basis
        v, _ = torch.linalg.qr(torch.randn(d, k, dtype=torch.float32))

        # Latent tensor with shape (B, H, W, C)
        latent = torch.randn(b, h, w, c, dtype=torch.float32)

        retracted = retract_latent_subspace(latent, v, compute_dtype=torch.float64)

        assert retracted.shape == latent.shape
        assert retracted.dtype == latent.dtype
        assert retracted.device == latent.device

        # Reshape to (N, d) and check P @ retracted == 0
        p = (v @ v.T).to(torch.float64)
        flat = retracted.reshape(-1, d).to(torch.float64)
        proj = flat @ p
        assert torch.allclose(proj, torch.zeros_like(proj), atol=1e-6)
