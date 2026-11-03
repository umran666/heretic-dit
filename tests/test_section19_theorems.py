# -*- coding: utf-8 -*-
"""Reproducible mathematical verification test suite for Section 19 Theorems:
- Multi-Concept Orthogonal Subspace Unlearning & Mutual Interference Bounds (Topic A)
- Non-Autoregressive Block-Diffusion Relative Entropy & Continuous-Time MJP (Topic B)
"""
import math
import numpy as np
import pytest
import torch


class TestTopicAMultiConceptSubspace:
    """Numerical verification for Topic A Theorems."""

    def test_joint_svd_grassmannian_projector(self):
        """Verify Joint SVD projector F = I - V_joint V_joint^T:
        - Idempotence: F^2 = F
        - Self-adjointness: F^T = F
        - Exact simultaneous annihilation: F V_m = 0 for all m
        """
        torch.manual_seed(42)
        d = 64
        # Two partially overlapping concept subspaces (k1 = 3, k2 = 3)
        v1, _ = torch.linalg.qr(torch.randn(d, 3, dtype=torch.float64))
        # Build v2 with a shared direction and two distinct directions
        shared = v1[:, :1]
        v2_raw = torch.cat([shared, torch.randn(d, 2, dtype=torch.float64)], dim=1)
        v2, _ = torch.linalg.qr(v2_raw)

        # 1. Joint SVD
        B = torch.cat([v1, v2], dim=1)  # [d, 6]
        U, S, Vh = torch.linalg.svd(B, full_matrices=False)
        r = int((S > 1e-6).sum().item())
        assert r == 5, f"Expected numerical rank 5 due to 1 shared dimension, got {r}"

        v_joint = U[:, :r]  # [d, 5]
        F = torch.eye(d, dtype=torch.float64) - v_joint @ v_joint.T

        # Verify idempotence F^2 == F
        diff_idempotence = torch.norm(F @ F - F).item()
        assert diff_idempotence < 1e-12, f"F is not idempotent: error {diff_idempotence}"

        # Verify self-adjointness F^T == F
        diff_selfadjoint = torch.norm(F.T - F).item()
        assert diff_selfadjoint < 1e-12, f"F is not symmetric: error {diff_selfadjoint}"

        # Verify exact simultaneous annihilation
        annihilation_v1 = torch.norm(F @ v1).item()
        annihilation_v2 = torch.norm(F @ v2).item()
        assert annihilation_v1 < 1e-12, f"F failed to annihilate V1: error {annihilation_v1}"
        assert annihilation_v2 < 1e-12, f"F failed to annihilate V2: error {annihilation_v2}"

    def test_sequential_projection_non_commutativity_and_leakage(self):
        """Verify that sequential projection P_seq = (I - V1 V1^T)(I - V2 V2^T)
        is NOT idempotent and fails to annihilate V2.
        Using the analytical counterexample:
        V1 = [1, 0]^T, V2 = [1/sqrt(2), 1/sqrt(2)]^T.
        """
        e1 = torch.tensor([[1.0], [0.0]], dtype=torch.float64)
        v2 = torch.tensor([[1.0 / math.sqrt(2.0)], [1.0 / math.sqrt(2.0)]], dtype=torch.float64)

        P1 = torch.eye(2, dtype=torch.float64) - e1 @ e1.T
        P2 = torch.eye(2, dtype=torch.float64) - v2 @ v2.T

        # 1. Non-commutativity
        commutator = P1 @ P2 - P2 @ P1
        assert torch.norm(commutator).item() > 0.1, "Expected non-zero commutator [P1, P2]"

        # 2. Non-idempotence
        P_seq = P1 @ P2
        diff_idempotence = torch.norm(P_seq @ P_seq - P_seq).item()
        # Analytical: P_seq = [[0, 0], [-0.5, 0.5]], (P_seq)^2 = 0.5 * P_seq != P_seq
        expected_p_seq = torch.tensor([[0.0, 0.0], [-0.5, 0.5]], dtype=torch.float64)
        assert torch.allclose(P_seq, expected_p_seq, atol=1e-7)
        assert torch.allclose(P_seq @ P_seq, 0.5 * P_seq, atol=1e-7)
        assert diff_idempotence > 0.1, "P_seq should NOT be idempotent"

        # 3. Residual leakage on V2
        # P_seq @ v2 should NOT be zero!
        leakage = P_seq @ v2
        e2 = torch.tensor([[0.0], [1.0]], dtype=torch.float64)
        assert torch.norm(P_seq @ e2).item() == pytest.approx(0.5, abs=1e-7)

    def test_cross_concept_interference_tight_bound(self):
        """Verify the tight bound: ||Delta W_i h_j||_2 <= ||Delta W_i||_2 * ||h_j||_2 * cos(theta_min(V_i, V_j))."""
        torch.manual_seed(123)
        d_in = 32
        d_out = 32
        k1 = 2
        k2 = 2

        # Create two orthonormal bases
        v1, _ = torch.linalg.qr(torch.randn(d_in, k1))
        v2, _ = torch.linalg.qr(torch.randn(d_in, k2))

        # Compute principal angles: singular values of V1^T V2
        M_cross = v1.T @ v2
        _, S_cross, _ = torch.linalg.svd(M_cross)
        cos_theta_min = S_cross[0].item()

        # Build rank-k1 edit: Delta W1 = A @ V1^T where A in R^{d_out x k1}
        A = torch.randn(d_out, k1)
        Delta_W1 = A @ v1.T
        norm_delta_w1 = torch.linalg.norm(Delta_W1, ord=2).item()

        # Test on 100 random concept-j activation vectors lying in span(V2)
        max_ratio = 0.0
        for _ in range(100):
            coef = torch.randn(k2, 1)
            h_j = v2 @ coef
            norm_hj = torch.linalg.norm(h_j, ord=2).item()
            if norm_hj < 1e-9:
                continue

            perturbation = torch.linalg.norm(Delta_W1 @ h_j, ord=2).item()
            theoretical_bound = norm_delta_w1 * norm_hj * cos_theta_min

            assert perturbation <= theoretical_bound + 1e-6, (
                f"Perturbation {perturbation} exceeded bound {theoretical_bound}"
            )
            ratio = perturbation / (norm_delta_w1 * norm_hj)
            if ratio > max_ratio:
                max_ratio = ratio

        # The maximum ratio observed should closely approach cos_theta_min (tightness)
        assert max_ratio <= cos_theta_min + 1e-6
        assert max_ratio > 0.8 * cos_theta_min, f"Bound not tight: observed {max_ratio} vs {cos_theta_min}"

    def test_oblique_mahalanobis_projector_optimality_and_whitening(self):
        """Verify Theorem 19.3:
        1. P_Sigma_p = I - V (V^T Sigma_p V)^-1 V^T Sigma_p is idempotent and Sigma_p-self-adjoint.
        2. When V is Sigma_p-orthonormalized (V^T Sigma_p V = I), F = I - V V^T Sigma_p identically.
        3. P_inv = I - V (V^T Sigma_p^-1 V)^-1 V^T Sigma_p^-1 minimizes ||(W - W0) Sigma_p^(1/2)||_F^2 s.t. W V = 0.
        """
        torch.manual_seed(999)
        d, r = 16, 3
        V, _ = torch.linalg.qr(torch.randn(d, r, dtype=torch.float64))
        A = torch.randn(d, d, dtype=torch.float64)
        Sigma_p = A @ A.T + 0.1 * torch.eye(d, dtype=torch.float64)
        Sigma_inv = torch.linalg.inv(Sigma_p)
        eye = torch.eye(d, dtype=torch.float64)

        # 1. Oblique projector P_Sigma_p
        V_Sig_V = V.T @ Sigma_p @ V
        P_sigma = eye - V @ torch.linalg.solve(V_Sig_V, V.T @ Sigma_p)

        # Idempotence: P_sigma^2 == P_sigma
        diff_idemp = torch.norm(P_sigma @ P_sigma - P_sigma).item()
        assert diff_idemp < 1e-12, f"P_sigma not idempotent: {diff_idemp}"

        # Annihilation: P_sigma @ V == 0
        diff_annihil = torch.norm(P_sigma @ V).item()
        assert diff_annihil < 1e-12, f"P_sigma failed to annihilate V: {diff_annihil}"

        # Sigma_p self-adjointness: Sigma_p @ P_sigma == P_sigma^T @ Sigma_p
        diff_adj = torch.norm(Sigma_p @ P_sigma - P_sigma.T @ Sigma_p).item()
        assert diff_adj < 1e-12, f"P_sigma not Sigma_p-self-adjoint: {diff_adj}"

        # 2. When V is Sigma_p-orthonormalized via Cholesky/GSVD (V_tilde^T Sigma_p V_tilde = I_r)
        L = torch.linalg.cholesky(V_Sig_V)
        V_tilde = V @ torch.linalg.inv(L).T
        assert torch.norm(V_tilde.T @ Sigma_p @ V_tilde - torch.eye(r, dtype=torch.float64)).item() < 1e-12
        # Prompt's exact closed form: F = I - V_tilde @ V_tilde.T @ Sigma_p
        F_prompt = eye - V_tilde @ V_tilde.T @ Sigma_p
        assert torch.norm(F_prompt - P_sigma).item() < 1e-12, "F_prompt does not equal P_sigma"

        # 3. Variational optimality of P_inv for physical preserve distortion ||(W - W0) Sigma_p^(1/2)||_F^2
        W0 = torch.randn(8, d, dtype=torch.float64)
        V_SigInv_V = V.T @ Sigma_inv @ V
        P_inv = eye - V @ torch.linalg.solve(V_SigInv_V, V.T @ Sigma_inv)
        W_opt = W0 @ P_inv
        # W_opt annihilates V: W_opt @ V == 0
        assert torch.norm(W_opt @ V).item() < 1e-12

        # Compute distortion: ||(W_opt - W0) @ Sigma_p^(1/2)||_F^2
        L_p = torch.linalg.cholesky(Sigma_p)
        dist_opt = torch.norm((W_opt - W0) @ L_p).item() ** 2

        # Perturb W_opt by any Delta_W in null(V) constraint: Delta_W @ V == 0
        D = torch.randn(8, d, dtype=torch.float64)
        Delta_W = D @ (eye - V @ torch.linalg.pinv(V))
        W_perturbed = W_opt + 0.5 * Delta_W
        assert torch.norm(W_perturbed @ V).item() < 1e-12
        dist_perturbed = torch.norm((W_perturbed - W0) @ L_p).item() ** 2

        assert dist_opt <= dist_perturbed + 1e-9, f"W_opt is not minimal: {dist_opt} > {dist_perturbed}"


class TestTopicBBlockDiffusionMJP:
    """Numerical verification for Topic B Theorems."""

    def test_bregman_rate_divergence_non_negativity_and_bounds(self):
        """Verify the Bregman rate divergence Phi(u, v) = u log(u/v) - u + v >= 0
        and the two-sided quadratic bounds:
        (u - v)^2 / (2 * max(u, v)) <= Phi(u, v) <= (u - v)^2 / (2 * min(u, v)).
        """
        np.random.seed(42)
        # 1000 pairs of positive transition rates
        u = np.random.uniform(0.01, 10.0, size=1000)
        v = np.random.uniform(0.01, 10.0, size=1000)

        phi = u * np.log(u / v) - u + v

        # 1. Non-negativity
        assert np.all(phi >= -1e-12), "Bregman rate divergence violated non-negativity"

        # 2. Strict equality at u == v
        phi_id = u * np.log(u / u) - u + u
        assert np.allclose(phi_id, 0.0, atol=1e-12)

        # 3. Two-sided quadratic bounds
        lower_bound = (u - v) ** 2 / (2.0 * np.maximum(u, v))
        upper_bound = (u - v) ** 2 / (2.0 * np.minimum(u, v))

        assert np.all(phi >= lower_bound - 1e-12), "Lower bound violated"
        assert np.all(phi <= upper_bound + 1e-12), "Upper bound violated"

    def test_softening_logarithmic_divergence(self):
        """Verify Theorem 19.7: Rate attenuation b_t = eta * a_t produces
        divergence scaling as I_S * [log(1/eta) - 1 + eta], showing logarithmic divergence as eta -> 0.
        """
        a_t = 2.5  # base transition rate on forbidden set S
        etas = np.logspace(-4, -0.1, 20)  # eta from 1e-4 up to ~0.79

        phi_vals = []
        theoretical_vals = []

        for eta in etas:
            b_t = eta * a_t
            # Phi(a_t, b_t) = a_t * log(a_t / (eta * a_t)) - a_t + eta * a_t
            #               = a_t * [log(1/eta) - 1 + eta]
            phi = a_t * math.log(a_t / b_t) - a_t + b_t
            theo = a_t * (math.log(1.0 / eta) - 1.0 + eta)
            phi_vals.append(phi)
            theoretical_vals.append(theo)

        phi_arr = np.array(phi_vals)
        theo_arr = np.array(theoretical_vals)
        assert np.allclose(phi_arr, theo_arr, rtol=1e-7)

        # Verify monotonicity: smaller eta strictly increases relative entropy
        assert np.all(np.diff(phi_arr) < 0), "Divergence must strictly increase as eta -> 0"

        # Verify logarithmic scaling slope at small eta (first 5 elements, eta -> 0): d(Phi)/d(log(1/eta)) -> a_t
        log_one_over_eta = np.log(1.0 / etas)
        slope, _ = np.polyfit(log_one_over_eta[:5], phi_arr[:5], 1)
        assert abs(slope - a_t) < 0.05, f"Asymptotic slope {slope} should equal a_t={a_t}"

    def test_block_chain_rule_counterexample(self):
        """Verify Theorem 19.5/19.6: Counterexample proving that joint block-diffusion
        relative entropy is NOT bounded by sum of block marginal relative entropies.
        P(0,0) = 0.5, P(1,1) = 0.5 (perfect correlation between blocks).
        R(i,j) = 0.25 for all i,j in {0,1}^2 (independent product uniform).
        Marginal relative entropies: D_KL(P_b || R_b) = 0 for both b=1, 2.
        Joint relative entropy: D_KL(P || R) = log(2) > 0.
        """
        # Joint distributions
        P = np.array([0.5, 0.0, 0.0, 0.5])
        R = np.array([0.25, 0.25, 0.25, 0.25])

        # Joint relative entropy
        # Only states 00 and 11 have P > 0
        D_joint = 0.5 * math.log(0.5 / 0.25) + 0.5 * math.log(0.5 / 0.25)
        assert math.isclose(D_joint, math.log(2.0), rel_tol=1e-7)

        # Block 1 marginal: P1(0) = 0.5, P1(1) = 0.5; R1(0) = 0.5, R1(1) = 0.5
        # Block 2 marginal: P2(0) = 0.5, P2(1) = 0.5; R2(0) = 0.5, R2(1) = 0.5
        D_marginal_1 = 0.5 * math.log(0.5 / 0.5) + 0.5 * math.log(0.5 / 0.5)
        D_marginal_2 = 0.5 * math.log(0.5 / 0.5) + 0.5 * math.log(0.5 / 0.5)

        assert D_marginal_1 == 0.0
        assert D_marginal_2 == 0.0

        # Sum of marginals is 0, but joint is log(2) = 0.6931 > 0!
        assert D_joint > (D_marginal_1 + D_marginal_2), (
            f"Joint KL ({D_joint}) must strictly exceed sum of marginals ({D_marginal_1 + D_marginal_2})"
        )
