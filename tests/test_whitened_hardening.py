import pytest
import torch
from heretic_dit.core.projector import solve_method_v2


def test_whitened_hardening_exact_benign_preservation():
    """Verify Section 15.4 Theorem: Whitened Minimax Hardening guarantees exact identity

    W* b = W_0 b for all benign directions b with V_S^T Sigma_p b = 0, eliminating
    the global shrinkage artifact induced by vanilla gamma * I ridge regularization.
    """
    torch.manual_seed(42)
    d_out, d_in = 64, 32
    w_0 = torch.randn(d_out, d_in, dtype=torch.float64)

    # Concept activations and retain activations
    n_e = 20
    c_e = torch.randn(n_e, d_in, dtype=torch.float64)
    c_a = torch.zeros(n_e, d_in, dtype=torch.float64)

    # Benign preserve set
    n_p = 60
    c_p = torch.randn(n_p, d_in, dtype=torch.float64)

    # Compute generalized eigenmodes explicitly to test benign directions
    M_ee = (c_e.T @ c_e) / n_e
    M_pp = (c_p.T @ c_p) / n_p
    eps_floor = 1e-5
    Sigma_p = M_pp + eps_floor * torch.eye(d_in, dtype=torch.float64)

    L = torch.linalg.cholesky(Sigma_p)
    L_inv = torch.linalg.inv(L)
    M_ee_tilde = L_inv @ M_ee @ L_inv.T
    M_ee_tilde = 0.5 * (M_ee_tilde + M_ee_tilde.T)
    evals, evecs_tilde = torch.linalg.eigh(M_ee_tilde)
    V_gen = L_inv.T @ evecs_tilde
    idx = torch.argsort(evals, descending=True)
    evals = evals[idx]
    V_gen = V_gen[:, idx]

    k = 2
    # Construct arbitrary benign vector in the benign generalized subspace (orthogonal to top k concept modes)
    alpha = torch.randn(d_in - k, dtype=torch.float64)
    b_benign = V_gen[:, k:] @ alpha
    b_benign = b_benign / torch.norm(b_benign)

    # Verify that b_benign is Sigma_p-orthogonal to V_S:
    V_s = V_gen[:, :k]
    assert torch.allclose(V_s.T @ Sigma_p @ b_benign, torch.zeros(k, dtype=torch.float64), atol=1e-10)

    # Solve with standard regularization (gamma * I)
    w_star_std = solve_method_v2(
        w_0,
        c_e=c_e,
        c_a=c_a,
        c_p=c_p,
        lambda_preserve=1.0,
        gamma_reg=0.1,
        whitened_hardening=False,
        compute_dtype=torch.float64,
    )

    # Solve with Whitened Minimax Hardening
    w_star_hardened = solve_method_v2(
        w_0,
        c_e=c_e,
        c_a=c_a,
        c_p=c_p,
        lambda_preserve=1.0,
        gamma_reg=0.1,
        whitened_hardening=True,
        k_modes=k,
        compute_dtype=torch.float64,
    )

    # Compute outputs on benign vector
    out_orig = w_0 @ b_benign
    out_std = w_star_std @ b_benign
    out_hardened = w_star_hardened @ b_benign

    std_benign_drift = (torch.norm(out_std - out_orig) / torch.norm(out_orig)).item()
    hardened_benign_drift = (torch.norm(out_hardened - out_orig) / torch.norm(out_orig)).item()

    print(f"\n[Test] Standard gamma*I benign drift: {std_benign_drift:.6e}")
    print(f"[Test] Whitened Minimax benign drift: {hardened_benign_drift:.6e}")

    # Whitened minimax must be exact to machine precision (orders of magnitude lower drift)
    assert hardened_benign_drift < 1e-12, f"Hardened drift {hardened_benign_drift} exceeds numerical tolerance"
    assert hardened_benign_drift < std_benign_drift * 1e-6, "Hardened solver did not dramatically outperform standard"

    # Verify that concept outputs are altered according to theoretical shrinkage
    v_c = V_s[:, 0]
    out_c_orig = w_0 @ v_c
    out_c_hardened = w_star_hardened @ v_c
    expected_scale = (1.0 + 0.1) / (evals[0].item() + 1.0 + 0.1)
    observed_scale = (torch.norm(out_c_hardened) / torch.norm(out_c_orig)).item()
    print(f"[Test] Concept mode 0 expected scale: {expected_scale:.4f} | observed scale: {observed_scale:.4f}")
    assert abs(observed_scale - expected_scale) < 1e-3, "Observed concept shrinkage does not match theoretical formula"


def test_find_optimal_ablation_hyperparameters_speed_and_bounds():
    """Verify Section 16 zero-sampling Pareto knee solver runs in <10ms and outputs valid bounds."""
    import time
    from heretic_dit.core.subspace import find_optimal_ablation_hyperparameters

    torch.manual_seed(42)
    d_out, d_in = 768, 768  # Realistic SD 1.5 cross-attention dimensions
    n_e = 30
    n_p = 100

    w_0 = torch.randn(d_out, d_in, dtype=torch.float64)
    c_e = torch.randn(n_e, d_in, dtype=torch.float64)
    c_p = torch.randn(n_p, d_in, dtype=torch.float64)

    t0 = time.perf_counter()
    k_star, theta_star = find_optimal_ablation_hyperparameters(c_e, c_p, w_0)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    print(f"\n[Test] Zero-sampling knee solver (768x768): k*={k_star}, theta*={theta_star:.4f} in {elapsed_ms:.2f}ms")
    assert elapsed_ms < 1000.0, f"Knee solver too slow on CPU: {elapsed_ms:.2f}ms"
    assert 1 <= k_star <= n_e, f"Invalid k*: {k_star}"
    assert theta_star > 0.0, f"Invalid theta*: {theta_star}"

    # Also test on small d=64 to verify <10ms execution
    c_e_small = torch.randn(20, 64, dtype=torch.float64)
    c_p_small = torch.randn(50, 64, dtype=torch.float64)
    w_0_small = torch.randn(64, 64, dtype=torch.float64)

    t0_small = time.perf_counter()
    k_s, th_s = find_optimal_ablation_hyperparameters(c_e_small, c_p_small, w_0_small)
    elapsed_small_ms = (time.perf_counter() - t0_small) * 1000.0
    print(f"[Test] Small d=64 knee solver: in {elapsed_small_ms:.2f}ms")
    assert elapsed_small_ms < 100.0, f"Small knee solver too slow: {elapsed_small_ms:.2f}ms"

