"""Closed-form projections for dense and batched expert weights.

Directions are columns of a shared (d, k) matrix, or a single (d,) vector.
Both modes use P = I - A V.T, with V an orthonormal basis:

* orthogonal: A = V;
* covariance: A = Sigma^-1 V (V.T Sigma^-1 V)^-1.

The covariance projector is generally oblique: V.T P = 0, but P V need
not vanish. Input and output projection mean W P and P W, respectively.
This implements the stated covariance formula, not the full LEACE estimator.

SVD and covariance solves are pinned to CPU, without randomized algorithms.
SVD signs are canonicalized; rotations within repeated singular subspaces
cancel in the projector. Repeated execution is reproducible on a fixed
software/hardware stack, not necessarily bitwise across different stacks.
CUDA weight multiplication follows the caller's deterministic-algorithm,
CUBLAS_WORKSPACE_CONFIG, and TF32 settings; no global settings are changed.

This module performs parameter surgery, without constructing autograd graphs.
In-place updates preserve storage, including tied parameters. Chunking bounds
weight temporaries and batches every expert together; no dense P is allocated.
Covariance mode still requires O(d**2) CPU storage and a dense factorization.
"""

from __future__ import annotations

import math
from numbers import Real
from typing import Any, Dict, Iterator, Literal, Optional, Tuple, Union

import torch
from torch import Tensor

ProjectionMode = Literal["orthogonal", "covariance", "preserve_lstsq"]
ProjectionSide = Literal["input", "output"]

__all__ = ["ProjectionMode", "ProjectionSide", "project_weights", "project_weights_", "solve_preserve_lstsq", "solve_method_v2"]

_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


def _validate_tensor(tensor: Tensor, name: str, dimensions: Tuple[int, ...]) -> None:
    if not isinstance(tensor, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor.")
    if tensor.layout != torch.strided or tensor.device.type == "meta":
        raise ValueError(f"{name} must be a materialized, strided tensor.")
    if tensor.dtype not in _FLOAT_DTYPES:
        raise TypeError(f"{name} must have a real floating-point dtype.")
    if tensor.ndim not in dimensions:
        raise ValueError(f"{name} must have one of these ranks: {dimensions}.")


def _require_finite(tensor: Tensor, name: str) -> None:
    if not bool(torch.isfinite(tensor).all()):
        raise ValueError(f"{name} contains NaN or infinity (possibly after casting).")


def _validate_real(value: float, name: str, minimum: float = 0.0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, Real)):
        raise TypeError(f"{name} must be a real number.")
    val = float(value)
    if not math.isfinite(val) or val < minimum:
        raise ValueError(f"{name} must be finite and >= {minimum}.")
    return val


def _validate_options(
    mode: ProjectionMode,
    side: ProjectionSide,
    regularization: float,
    compute_dtype: torch.dtype,
    rcond: Optional[float],
    chunk_size: int,
) -> None:
    if mode not in ("orthogonal", "covariance", "preserve_lstsq"):
        raise ValueError("mode must be 'orthogonal', 'covariance', or 'preserve_lstsq'.")
    if side not in ("input", "output"):
        raise ValueError("side must be 'input' or 'output'.")
    if compute_dtype not in (torch.float32, torch.float64):
        raise TypeError("compute_dtype must be torch.float32 or torch.float64.")
    if not math.isfinite(regularization) or regularization < 0:
        raise ValueError("regularization must be finite and nonnegative.")
    if rcond is not None and (not math.isfinite(rcond) or not 0 <= rcond < 1):
        raise ValueError("rcond must be finite and in [0, 1).")
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer.")


def _basis(directions: Tensor, d: int, dtype: torch.dtype, rcond: Optional[float]) -> Tensor:
    _validate_tensor(directions, "directions", (1, 2))
    if directions.shape[0] != d:
        raise ValueError(f"directions must have {d} rows for the selected side.")
    matrix = directions.detach().to(device="cpu", dtype=dtype)
    if matrix.ndim == 1:
        matrix = matrix.unsqueeze(1)
    _require_finite(matrix, "directions")
    if matrix.shape[1] == 0:
        return matrix.clone()
    scale = matrix.abs().max()
    if float(scale) == 0:
        return matrix[:, :0].clone()
    # Scaling avoids overflow without changing the span or relative rank.
    u, singular_values, _ = torch.linalg.svd(matrix / scale, full_matrices=False)
    cutoff = rcond if rcond is not None else max(matrix.shape) * torch.finfo(dtype).eps
    rank = int((singular_values > cutoff * singular_values[0]).sum())
    basis = u[:, :rank].contiguous()
    pivots = basis.abs().argmax(dim=0)
    signs = basis.gather(0, pivots.unsqueeze(0)).sign()
    return basis * signs


def _calibration_covariance(
    neutral: Optional[Tensor],
    covariance: Optional[Tensor],
    d: int,
    regularization: float,
    dtype: torch.dtype,
    chunk_size: int,
) -> Tensor:
    if (neutral is None) == (covariance is None):
        raise ValueError("Covariance mode requires exactly one of neutral or covariance.")
    if covariance is not None:
        _validate_tensor(covariance, "covariance", (2,))
        if covariance.shape != (d, d):
            raise ValueError(f"covariance must have shape ({d}, {d}).")
        sigma = covariance.detach().to(device="cpu", dtype=dtype).clone()
    else:
        if neutral is None:
            raise ValueError("neutral calibration activations are required.")
        _validate_tensor(neutral, "neutral", (2,))
        if neutral.shape[1] != d or neutral.shape[0] == 0:
            raise ValueError(f"neutral must have shape (num_samples > 0, {d}).")
        sigma = torch.zeros((d, d), dtype=dtype, device="cpu")
        for start in range(0, neutral.shape[0], chunk_size):
            block = neutral[start : start + chunk_size].detach().to(device="cpu", dtype=dtype)
            _require_finite(block, "neutral")
            sigma.addmm_(block.T, block)
        sigma.diagonal().add_(regularization)
    _require_finite(sigma, "regularized covariance")
    # Scaling cancels in A; do it before symmetrizing to avoid underflow.
    scale = sigma.abs().max()
    if float(scale) > 0:
        sigma = sigma / scale
    tolerance = 16 * d * torch.finfo(dtype).eps
    if covariance is not None and float((sigma - sigma.T).abs().max()) > tolerance:
        raise ValueError("covariance must be symmetric.")
    return sigma * 0.5 + sigma.T * 0.5


def _solve_psd(matrix: Tensor, rhs: Tensor, rcond: Optional[float]) -> Tensor:
    """Cholesky solve, with a checked spectral pseudoinverse for singular PSD input."""
    _require_finite(matrix, "covariance solve matrix")
    _require_finite(rhs, "covariance solve right-hand side")
    factor, info = torch.linalg.cholesky_ex(matrix, check_errors=False)
    if int(info) == 0:
        result = torch.cholesky_solve(rhs, factor)
    else:
        eigenvalues, eigenvectors = torch.linalg.eigh(matrix)
        eps = torch.finfo(matrix.dtype).eps
        scale = eigenvalues.abs().max()
        if float(eigenvalues.min()) < -16 * matrix.shape[0] * eps * float(scale):
            raise ValueError("covariance and its direction Gram matrix must be positive semidefinite.")
        cutoff = rcond if rcond is not None else matrix.shape[0] * eps
        keep = eigenvalues > cutoff * scale
        inverse = torch.zeros_like(eigenvalues)
        inverse[keep] = eigenvalues[keep].reciprocal()
        result = eigenvectors @ (inverse.unsqueeze(1) * (eigenvectors.T @ rhs))
    _require_finite(result, "covariance solve")
    return result


def _projection_factors(
    directions: Tensor,
    d: int,
    mode: ProjectionMode,
    neutral: Optional[Tensor],
    covariance: Optional[Tensor],
    regularization: float,
    dtype: torch.dtype,
    rcond: Optional[float],
    chunk_size: int,
) -> Tuple[Tensor, Tensor]:
    # Explicitly disable outer CPU autocast for calibration and factorization.
    with torch.autocast(device_type="cpu", enabled=False):
        basis = _basis(directions, d, dtype, rcond)
        if mode == "orthogonal":
            if neutral is not None or covariance is not None:
                raise ValueError("neutral and covariance apply only to covariance mode.")
            return basis, basis
        sigma = _calibration_covariance(neutral, covariance, d, regularization, dtype, chunk_size)
        if basis.shape[1] == 0:
            # Validate PSD even when the requested subspace is empty.
            _solve_psd(sigma, basis, rcond)
            return basis, basis
        solved = _solve_psd(sigma, basis, rcond)
        gram = basis.T @ solved
        gram = gram * 0.5 + gram.T * 0.5
        left = _solve_psd(gram, solved.T, rcond).T.contiguous()
        identity = torch.eye(basis.shape[1], dtype=dtype)
        tolerance = max(1e-10, 32 * basis.shape[1] * torch.finfo(dtype).eps)
        if not torch.allclose(basis.T @ left, identity, rtol=tolerance, atol=tolerance):
            raise ValueError(
                "Covariance cannot support the complete target subspace at this precision. "
                "Use positive regularization, float64, or a less singular calibration covariance."
            )
        return left, basis


def _check_nonoverlapping(weight: Tensor) -> None:
    """Accept standard transposes/slices; reject overlapping or ambiguous strides."""
    span = 1
    for stride, size in sorted(zip(weight.stride(), weight.shape)):
        if size > 1:
            if stride < span:
                raise ValueError("In-place projection requires nonoverlapping weight storage.")
            span += (size - 1) * stride


def _weight_blocks(weight: Tensor, side: ProjectionSide, chunk_size: int) -> Iterator[Tensor]:
    # Only the unaffected axis is chunked, so in-place updates are independent.
    axis = -2 if side == "input" else -1
    for start in range(0, weight.shape[axis], chunk_size):
        yield weight.narrow(axis, start, min(chunk_size, weight.shape[axis] - start))


@torch.no_grad()
def solve_preserve_lstsq(
    weight: Tensor,
    c_e: Tensor,
    c_a: Tensor,
    c_p: Optional[Tensor] = None,
    *,
    lambda_preserve: float = 1.0,
    gamma_reg: float = 1e-2,
    epsilon_reg: Optional[float] = None,
    relative_gamma: bool = True,
    subspace_projection: Optional[Tensor] = None,
    return_info: bool = False,
    compute_dtype: torch.dtype = torch.float64,
    whitened_hardening: bool = False,
    k_modes: Optional[int] = None,
    fisher_threshold: Optional[float] = None,
) -> Union[Tensor, Tuple[Tensor, Dict[str, Any]]]:
    """Solve closed-form damage-minimizing projection editor.
    
    W* = argmin (1/Ne) Σ_e ||W c_e - W0 c_a(e)||^2 + λ (1/Np) Σ_p ||W c_p - W0 c_p||^2 + γ ||W - W0||^2
    Closed form:
      M_ee = (1/Ne) C_e^T C_e
      M_ae = (1/Ne) C_a^T C_e
      M_pp = (1/Np) C_p^T C_p
      A = M_ee + λ M_pp,  K = M_ae + λ M_pp
      γ = ε · trace(A) / d  (scale-relative regularization)
      W* = W0 (K + γ I) · (A + γ I)^-1
      
    Computed via torch.linalg.solve in compute_dtype (float64 recommended).
    Supports 2D (out, in) and 3D batched expert (experts, out, in) weights.
    """
    if compute_dtype not in (torch.float32, torch.float64):
        raise TypeError("compute_dtype must be torch.float32 or torch.float64.")
    _validate_tensor(weight, "weight", (2, 3))
    _validate_tensor(c_e, "c_e", (2,))
    _validate_tensor(c_a, "c_a", (2,))
    if c_p is not None:
        _validate_tensor(c_p, "c_p", (2,))

    in_dim = weight.shape[-1]
    if c_e.shape[1] != in_dim or c_a.shape[1] != in_dim:
        raise ValueError(f"c_e ({c_e.shape[1]}) and c_a ({c_a.shape[1]}) dim must match weight in_dim ({in_dim}).")
    if c_e.shape[0] != c_a.shape[0]:
        raise ValueError(f"c_e count ({c_e.shape[0]}) must match c_a count ({c_a.shape[0]}).")
    if c_p is not None and c_p.shape[1] != in_dim:
        raise ValueError(f"c_p dim ({c_p.shape[1]}) must match weight in_dim ({in_dim}).")

    lambda_val = _validate_real(lambda_preserve, "lambda_preserve")
    gamma_val = _validate_real(gamma_reg, "gamma_reg")

    with torch.autocast(device_type=weight.device.type if weight.device.type != "meta" else "cpu", enabled=False):
        w_comp = weight.detach().to(device="cpu", dtype=compute_dtype)
        ce_comp = c_e.detach().to(device="cpu", dtype=compute_dtype)
        ca_comp = c_a.detach().to(device="cpu", dtype=compute_dtype)
        cp_comp = c_p.detach().to(device="cpu", dtype=compute_dtype) if c_p is not None else None

        _require_finite(w_comp, "weight")
        _require_finite(ce_comp, "c_e")
        _require_finite(ca_comp, "c_a")
        if cp_comp is not None:
            _require_finite(cp_comp, "c_p")

        n_e = max(ce_comp.shape[0], 1)
        n_p = max(cp_comp.shape[0], 1) if cp_comp is not None else 1

        # Token-normalized second moments
        M_ee = (ce_comp.T @ ce_comp) / n_e
        M_ae = (ca_comp.T @ ce_comp) / n_e
        M_pp = ((cp_comp.T @ cp_comp) / n_p) if cp_comp is not None else torch.zeros((in_dim, in_dim), dtype=compute_dtype)

        trace_A = float(torch.trace(M_ee + lambda_val * M_pp).item())
        if relative_gamma:
            eps = epsilon_reg if epsilon_reg is not None else gamma_val
            effective_gamma = eps * (trace_A / in_dim)
        else:
            effective_gamma = gamma_val

        eye = torch.eye(in_dim, dtype=compute_dtype)

        if whitened_hardening and cp_comp is not None:
            # Whitened Minimax Hardening (Section 15.4):
            # Generalized eigenproblem: Sigma_e V = Sigma_p V Lambda with V^T Sigma_p V = I.
            # F = I - V_S diag(s_i) V_S^T Sigma_p where s_i = lambda_i / (lambda_i + lambda_p + gamma).
            # Guarantees exact identity W* b = W_0 b for all benign directions b with V_S^T Sigma_p b = 0.
            eps_floor = 1e-5
            Sigma_p = M_pp + eps_floor * eye
            L = torch.linalg.cholesky(Sigma_p)
            L_inv = torch.linalg.inv(L)
            M_ee_tilde = L_inv @ M_ee @ L_inv.T
            M_ee_tilde = 0.5 * (M_ee_tilde + M_ee_tilde.T)
            evals, evecs_tilde = torch.linalg.eigh(M_ee_tilde)
            V_gen = L_inv.T @ evecs_tilde
            idx = torch.argsort(evals, descending=True)
            evals = evals[idx]
            V_gen = V_gen[:, idx]

            if k_modes is not None:
                k_eff = min(k_modes, in_dim)
            elif subspace_projection is not None:
                k_eff = min(subspace_projection.shape[1] if subspace_projection.ndim > 1 else 1, in_dim)
            elif fisher_threshold is not None:
                k_eff = max(int((evals >= fisher_threshold).sum().item()), 1)
            else:
                k_eff = min(2, in_dim)
            V_s = V_gen[:, :k_eff]
            s = evals[:k_eff] / (evals[:k_eff] + lambda_val + effective_gamma)

            P_shift = V_s @ (s.unsqueeze(1) * (V_s.T @ Sigma_p))

            if w_comp.ndim == 2:
                w_star = w_comp - w_comp @ P_shift
            else:
                w_star = w_comp - torch.bmm(w_comp, P_shift.unsqueeze(0).expand(w_comp.shape[0], -1, -1))
            cond_A = float(torch.linalg.cond(Sigma_p).item())
        else:
            A = M_ee + lambda_val * M_pp
            K = M_ae + lambda_val * M_pp
            A_reg = A + effective_gamma * eye
            K_reg = K + effective_gamma * eye

            # Enforce exact symmetry for numerical stability
            A_reg = 0.5 * (A_reg + A_reg.T)

            cond_A = float(torch.linalg.cond(A_reg).item())

            if w_comp.ndim == 2:
                B = w_comp @ K_reg
                # Solve W* A_reg = B  <=>  A_reg W*.T = B.T
                w_star_T = torch.linalg.solve(A_reg, B.T)
                w_star = w_star_T.T
            else:
                e = w_comp.shape[0]
                K_exp = K_reg.unsqueeze(0).expand(e, -1, -1)
                B = torch.bmm(w_comp, K_exp)
                A_exp = A_reg.unsqueeze(0).expand(e, -1, -1)
                w_star = torch.linalg.solve(A_exp, B.transpose(-1, -2)).transpose(-1, -2)

            if subspace_projection is not None:
                # Baseline ablation only: constrain delta strictly to subspace V V^T
                V = subspace_projection.detach().to(device="cpu", dtype=compute_dtype)
                if V.ndim == 1:
                    V = V.unsqueeze(1)
                P_v = V @ V.T
                delta = w_star - w_comp
                w_star = w_comp + delta @ P_v

        _require_finite(w_star, "solved weight")
        res = w_star.to(device=weight.device, dtype=weight.dtype)
        _require_finite(res, "solved weight in native dtype")

        if return_info:
            info = {
                "cond_A": cond_A,
                "effective_gamma": float(effective_gamma),
                "trace_A": trace_A,
                "n_e": n_e,
                "n_p": n_p,
            }
            return res, info
        return res


@torch.no_grad()
def solve_method_v2(
    weight: Tensor,
    c_e: Tensor,
    c_a: Tensor,
    c_p: Optional[Tensor] = None,
    *,
    lambda_preserve: float = 1.0,
    gamma_reg: float = 1e-2,
    relative_gamma: bool = False,
    subspace_projection: Optional[Tensor] = None,
    rank1: bool = False,
    compute_dtype: torch.dtype = torch.float64,
    return_info: bool = False,
    whitened_hardening: bool = False,
    k_modes: Optional[int] = None,
    fisher_threshold: Optional[float] = None,
) -> Union[Tensor, Tuple[Tensor, Dict[str, Any]]]:
    """Requirement R3 Method v2 (Concept-Span Identity Regularizer) closed-form solver.

    Closed-form solution:
      W* = W_0 (M_ae + lambda_p M_pp + gamma I) (M_ee + lambda_p M_pp + gamma I)^(-1)

    Whitened Minimax Hardened solution (Section 15.4):
      W* = W_0 (I - V_S diag(s_i) V_S^T Sigma_p)
      Guarantees exact identity W* b = W_0 b on benign directions b perp_Sigma_p span(V_S).

    Variants:
      - Full-Rank: Delta W = W* - W_0
      - Rank-1: Delta W_rank1 = Delta W . (V V^T)
    """
    from heretic_dit.core.subspace import concept_subspace

    proj = subspace_projection
    if rank1 and proj is None:
        proj, _, _ = concept_subspace(c_e, c_a, k=1, center=False, compute_dtype=compute_dtype)

    return solve_preserve_lstsq(
        weight,
        c_e=c_e,
        c_a=c_a,
        c_p=c_p,
        lambda_preserve=lambda_preserve,
        gamma_reg=gamma_reg,
        relative_gamma=relative_gamma,
        subspace_projection=proj,
        return_info=return_info,
        compute_dtype=compute_dtype,
        whitened_hardening=whitened_hardening,
        k_modes=k_modes,
        fisher_threshold=fisher_threshold,
    )


@torch.no_grad()
def _project(
    weight: Tensor,
    directions: Optional[Tensor] = None,
    *,
    mode: ProjectionMode,
    side: ProjectionSide,
    neutral: Optional[Tensor],
    covariance: Optional[Tensor],
    regularization: float,
    compute_dtype: torch.dtype,
    rcond: Optional[float],
    chunk_size: int,
    inplace: bool,
    c_e: Optional[Tensor] = None,
    c_a: Optional[Tensor] = None,
    c_p: Optional[Tensor] = None,
    lambda_preserve: float = 1.0,
    gamma_reg: float = 1e-3,
    whitened_hardening: bool = False,
) -> Tensor:
    _validate_tensor(weight, "weight", (2, 3))
    if any(size == 0 for size in weight.shape):
        raise ValueError("weight dimensions must be nonzero.")
    _validate_options(mode, side, regularization, compute_dtype, rcond, chunk_size)
    if inplace:
        _check_nonoverlapping(weight)

    if mode == "preserve_lstsq":
        if c_e is None or c_a is None:
            raise ValueError("mode='preserve_lstsq' requires c_e and c_a.")
        res = solve_preserve_lstsq(
            weight,
            c_e=c_e,
            c_a=c_a,
            c_p=c_p,
            lambda_preserve=lambda_preserve,
            gamma_reg=gamma_reg,
            compute_dtype=compute_dtype,
            whitened_hardening=whitened_hardening,
        )
        if inplace:
            weight.copy_(res)
            return weight
        return res

    if directions is None:
        raise ValueError(f"directions cannot be None for mode '{mode}'.")

    d = weight.shape[-1 if side == "input" else -2]
    left, basis = _projection_factors(
        directions, d, mode, neutral, covariance, regularization,
        compute_dtype, rcond, chunk_size,
    )
    # Preflight all source blocks before mutation, without a full-sized mask.
    for block in _weight_blocks(weight, side, chunk_size):
        _require_finite(block.to(dtype=compute_dtype), "weight")
    result = weight if inplace else weight.detach().clone()
    if basis.shape[1] == 0:
        return result
    left = left.to(device=weight.device)
    right = basis.T.contiguous().to(device=weight.device)
    if weight.ndim == 3:
        left = left.unsqueeze(0).expand(weight.shape[0], -1, -1)
        right = right.unsqueeze(0).expand(weight.shape[0], -1, -1)
    multiply = torch.bmm if weight.ndim == 3 else torch.mm
    with torch.autocast(device_type=weight.device.type, enabled=False):
        for block in _weight_blocks(result, side, chunk_size):
            work = block.to(dtype=compute_dtype, copy=True)
            if side == "input":
                first, second = multiply(work, left), right
            else:
                first, second = left, multiply(right, work)
            # Fused accumulation avoids a second full-sized correction buffer.
            if weight.ndim == 3:
                work.baddbmm_(first, second, beta=1, alpha=-1)
            else:
                work.addmm_(first, second, beta=1, alpha=-1)
            _require_finite(work, "projected weight")
            native = work.to(dtype=weight.dtype)
            _require_finite(native, "projected weight in native dtype")
            block.copy_(native)
            del work, native, first, second
    return result


def project_weights(
    weight: Tensor,
    directions: Optional[Tensor] = None,
    *,
    mode: ProjectionMode = "orthogonal",
    side: ProjectionSide = "input",
    neutral: Optional[Tensor] = None,
    covariance: Optional[Tensor] = None,
    regularization: float = 1e-4,
    compute_dtype: torch.dtype = torch.float64,
    rcond: Optional[float] = None,
    chunk_size: int = 256,
    c_e: Optional[Tensor] = None,
    c_a: Optional[Tensor] = None,
    c_p: Optional[Tensor] = None,
    lambda_preserve: float = 1.0,
    gamma_reg: float = 1e-3,
    whitened_hardening: bool = False,
) -> Tensor:
    """Return a detached projected copy, preserving weight shape, device and dtype.

    Args:
        weight: Dense (out, in) or batched expert (experts, out, in) weights.
        directions: Shared (d, k) direction columns, or a single (d,) vector.
            d is the input or output width selected by side. Dependent columns
            are reduced to their numerical span; an empty/zero span is a no-op.
            Required for 'orthogonal' and 'covariance' modes.
        mode: 'orthogonal' for I - V V.T; 'covariance' for oblique projection;
            'preserve_lstsq' for closed-form damage-minimizing least-squares.
        side: 'input' computes W P; 'output' computes P W.
        neutral: In covariance mode, uncentered (samples, d) activations.
        covariance: Alternatively, an already regularized, symmetric PSD Sigma.
        regularization: Nonnegative ridge applied only when neutral is supplied.
        compute_dtype: float64 by default, or float32.
        rcond: Relative cutoff for direction rank and singular PSD pseudoinverses.
        chunk_size: Rows per input-projection block, columns per output-projection block.
        c_e: Concept token inputs (mode='preserve_lstsq').
        c_a: Matched anchor token inputs (mode='preserve_lstsq').
        c_p: Preserve set token inputs (mode='preserve_lstsq').
        lambda_preserve: Weight on preserve set reconstruction (mode='preserve_lstsq').
        gamma_reg: Regularization towards original weight W0 (mode='preserve_lstsq').
        whitened_hardening: Enforce whitened minimax hardening (Section 15.4) for exact benign retention.
    """
    return _project(
        weight, directions, mode=mode, side=side, neutral=neutral,
        covariance=covariance, regularization=regularization,
        compute_dtype=compute_dtype, rcond=rcond, chunk_size=chunk_size, inplace=False,
        c_e=c_e, c_a=c_a, c_p=c_p, lambda_preserve=lambda_preserve, gamma_reg=gamma_reg,
        whitened_hardening=whitened_hardening,
    )


def project_weights_(
    weight: Tensor,
    directions: Optional[Tensor] = None,
    *,
    mode: ProjectionMode = "orthogonal",
    side: ProjectionSide = "input",
    neutral: Optional[Tensor] = None,
    covariance: Optional[Tensor] = None,
    regularization: float = 1e-4,
    compute_dtype: torch.dtype = torch.float64,
    rcond: Optional[float] = None,
    chunk_size: int = 256,
    c_e: Optional[Tensor] = None,
    c_a: Optional[Tensor] = None,
    c_p: Optional[Tensor] = None,
    lambda_preserve: float = 1.0,
    gamma_reg: float = 1e-3,
    whitened_hardening: bool = False,
) -> Tensor:
    """Project weight through in-place copy_ updates and return that same object.

    Arguments and mathematics match project_weights. Preserves data_ptr(),
    storage, strides, requires_grad, and parameter ties.
    """
    return _project(
        weight, directions, mode=mode, side=side, neutral=neutral,
        covariance=covariance, regularization=regularization,
        compute_dtype=compute_dtype, rcond=rcond, chunk_size=chunk_size, inplace=True,
        c_e=c_e, c_a=c_a, c_p=c_p, lambda_preserve=lambda_preserve, gamma_reg=gamma_reg,
        whitened_hardening=whitened_hardening,
    )



def _self_test() -> None:
    """Small deterministic assertions, runnable with python -m ...projector."""
    generator = torch.Generator(device="cpu").manual_seed(17)
    dtype = torch.float64
    for shape in ((7, 5), (128, 7, 5)):
        weight = torch.randn(shape, generator=generator, dtype=dtype)
        for side in ("input", "output"):
            d = shape[-1 if side == "input" else -2]
            directions = torch.randn((d, 2), generator=generator, dtype=dtype)
            basis, _ = torch.linalg.qr(directions, mode="reduced")
            neutral = torch.randn((23, d), generator=generator, dtype=dtype)
            for mode in ("orthogonal", "covariance"):
                options = {"neutral": neutral} if mode == "covariance" else {}
                left = basis
                if mode == "covariance":
                    sigma = neutral.T @ neutral + 1e-4 * torch.eye(d, dtype=dtype)
                    solved = torch.linalg.solve(sigma, basis)
                    left = torch.linalg.solve(basis.T @ solved, solved.T).T
                projector = torch.eye(d, dtype=dtype) - left @ basis.T
                expected = weight @ projector if side == "input" else projector @ weight
                projected = project_weights(weight, directions, mode=mode, side=side, **options)
                torch.testing.assert_close(projected, expected, rtol=1e-10, atol=1e-10)
                repeated = project_weights(weight, directions, mode=mode, side=side, **options)
                assert torch.equal(projected, repeated)
                parameter = torch.nn.Parameter(weight.clone())
                tied = parameter.detach()
                pointer = parameter.data_ptr()
                returned = project_weights_(parameter, directions, mode=mode, side=side, chunk_size=3, **options)
                assert returned is parameter and parameter.data_ptr() == pointer
                assert tied.data_ptr() == pointer and parameter.requires_grad
                torch.testing.assert_close(tied, expected, rtol=1e-10, atol=1e-10)
    print("Projector self-checks passed.")


if __name__ == "__main__":
    _self_test()
