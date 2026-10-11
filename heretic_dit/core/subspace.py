"""Deterministic concept-subspace extraction from collected activations.

Inputs may be (samples, dim), (batch, sequence, dim), or
(batch, timesteps, sequence, dim). Without timestep weights, every position
is a sample. With weights, the temporal axis is collapsed using the literal
sum_t weights[t] * X[:, t], then batch and sequence are flattened. This is
trajectory aggregation, not sample weighting; weights are not normalized.

All outputs are detached CPU tensors in compute_dtype (float64 by default).
Autocast is disabled during all arithmetic. SVD/eigh signs use a positive
largest-magnitude pivot, whereas mean differences preserve target-minus-neutral
orientation. Repeatability applies to a fixed software/hardware stack; repeated
eigenvalues can admit different bases across stacks despite sign canonicalization.

PCA/SVD center their inputs by default. compute_covariance defaults to uncentered
second moments, matching X.T @ X / N. Its shrinkage estimators and explicit ridge
are distinct: numeric shrinkage is a coefficient toward a scaled identity,
not the ridge lambda. Pass the result to projector.project_weights(covariance=...).
"""

from __future__ import annotations

import math
from numbers import Real
from typing import Literal, Optional, Tuple, Union

import torch
from torch import Tensor

Shrinkage = Union[Literal["ledoit_wolf", "diagonal"], float]

__all__ = [
    "Shrinkage", "aggregate_activations", "mean_difference", "contrastive_pca",
    "subspace_svd", "compute_covariance",
    "collect_site_inputs", "concept_subspace", "generate_paired_prompts",
    "find_token_span", "find_concept_only_span", "PAIRED_STYLE_TEMPLATES",
]

_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


def _validate_dtype(compute_dtype: torch.dtype) -> None:
    if compute_dtype not in (torch.float32, torch.float64):
        raise TypeError("compute_dtype must be torch.float32 or torch.float64.")


def _require_finite(tensor: Tensor, name: str) -> None:
    if not bool(torch.isfinite(tensor).all()):
        raise ValueError(f"{name} contains NaN or infinity (possibly after casting).")


def _validate_real(value: float, name: str, minimum: float = 0.0) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number.")
    value = float(value)
    if not math.isfinite(value) or value < minimum:
        raise ValueError(f"{name} must be finite and >= {minimum}.")
    return value


def _validate_rank(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer.")


def _relative_tolerance(rcond: Optional[float], shape: Tuple[int, ...], dtype: torch.dtype) -> float:
    if rcond is None:
        return max(shape) * torch.finfo(dtype).eps
    value = _validate_real(rcond, "rcond")
    if value >= 1:
        raise ValueError("rcond must be in [0, 1).")
    return value


def _validate_center(center: bool) -> None:
    if not isinstance(center, bool):
        raise TypeError("center must be a bool.")


def _canonicalize(basis: Tensor) -> Tensor:
    if basis.shape[1] == 0:
        return basis.contiguous()
    pivots = basis.abs().argmax(dim=0)
    signs = basis.gather(0, pivots.unsqueeze(0)).sign()
    return (basis * signs).contiguous()


def _scaled_samples(samples: Tensor, scale: Tensor, center: bool) -> Tensor:
    scaled = samples / scale if float(scale) > 0 else samples
    if center:
        # Shift first so constant samples center to exact zero without sum drift.
        shifted = scaled - scaled[:1]
        scaled = shifted - shifted.mean(dim=0, keepdim=True)
    return scaled


def _normalized_samples(samples: Tensor, center: bool) -> Tuple[Tensor, Tensor]:
    """Center before scaling when subtraction is representable, preserving offsets."""
    if center:
        shifted = samples - samples[:1]
        if bool(torch.isfinite(shifted).all()):
            scale = shifted.abs().max()
            scaled = shifted / scale if float(scale) > 0 else shifted
            return scaled - scaled.mean(dim=0, keepdim=True), scale
    scale = samples.abs().max()
    # Opposite extreme values can overflow an original-unit shift; scale first.
    return _scaled_samples(samples, scale, center), scale


def _second_moment(samples: Tensor) -> Tensor:
    moment = (samples.T @ samples) / samples.shape[0]
    _require_finite(moment, "second moment")
    return moment * 0.5 + moment.T * 0.5


@torch.no_grad()
def aggregate_activations(
    activations: Tensor,
    *,
    timestep_weights: Optional[Tensor] = None,
    compute_dtype: torch.dtype = torch.float64,
) -> Tensor:
    """Return owned (num_samples, dim) CPU activations, optionally summing time.

    timestep_weights must be a finite, nonnegative (timesteps,) tensor with at
    least one positive entry, and is accepted only for 4D activations. Zero
    entries can select a semantic timestep window. Normalize weights explicitly
    before passing them if a weighted average rather than a sum is desired.
    For 3D inputs the middle axis is sequence, never implicitly timesteps.
    Inputs, including noncontiguous tensors and tensors requiring grad, are
    preserved. Empty dimensions, unsupported dtypes and nonfinite data raise.
    """
    _validate_dtype(compute_dtype)
    if not isinstance(activations, Tensor):
        raise TypeError("activations must be a torch.Tensor.")
    if activations.layout != torch.strided or activations.device.type == "meta":
        raise ValueError("activations must be a materialized, strided tensor.")
    if activations.dtype not in _FLOAT_DTYPES:
        raise TypeError("activations must have a real floating-point dtype.")
    if activations.ndim not in (2, 3, 4) or any(size == 0 for size in activations.shape):
        raise ValueError("activations must have nonempty shape (N,d), (B,S,d), or (B,T,S,d).")
    with torch.autocast(device_type="cpu", enabled=False):
        samples = activations.detach().to(device="cpu", dtype=compute_dtype, copy=True)
        _require_finite(samples, "activations")
        if timestep_weights is not None:
            if activations.ndim != 4:
                raise ValueError("timestep_weights require 4D (B,T,S,d) activations.")
            if not isinstance(timestep_weights, Tensor):
                raise TypeError("timestep_weights must be a torch.Tensor.")
            if timestep_weights.layout != torch.strided or timestep_weights.device.type == "meta":
                raise ValueError("timestep_weights must be a materialized, strided tensor.")
            if timestep_weights.dtype not in _FLOAT_DTYPES:
                raise TypeError("timestep_weights must have a real floating-point dtype.")
            if timestep_weights.ndim != 1 or timestep_weights.shape[0] != samples.shape[1]:
                raise ValueError("timestep_weights must have shape (timesteps,).")
            weights = timestep_weights.detach().to(device="cpu", dtype=compute_dtype)
            _require_finite(weights, "timestep_weights")
            if bool((weights < 0).any()) or not bool((weights > 0).any()):
                raise ValueError("timestep_weights must be nonnegative with a positive entry.")
            samples = torch.einsum("btsd,t->bsd", samples, weights)
            _require_finite(samples, "aggregated activations")
        return samples.reshape(-1, samples.shape[-1]).contiguous()


@torch.no_grad()
def mean_difference(
    target_activations: Tensor,
    neutral_activations: Tensor,
    *,
    timestep_weights: Optional[Tensor] = None,
    compute_dtype: torch.dtype = torch.float64,
    rcond: Optional[float] = None,
) -> Tensor:
    """Return the normalized target-minus-neutral mean direction as (dim, 1).

    Cohorts may have different sample counts but must share the feature width.
    Timestep aggregation follows aggregate_activations. Scaling both cohorts
    together avoids overflow without changing direction. A shared reference is
    subtracted first when representable, preserving small differences behind
    common offsets. A difference whose norm, relative to the largest shifted
    activation magnitude, is <= rcond raises ValueError; the default cutoff is
    dim * finfo(compute_dtype).eps. If shifting overflows, use raw scaled means.
    The sign preserves the mean difference; it is not an arbitrary SVD sign.
    """
    with torch.autocast(device_type="cpu", enabled=False):
        target = aggregate_activations(target_activations, timestep_weights=timestep_weights, compute_dtype=compute_dtype)
        neutral = aggregate_activations(neutral_activations, timestep_weights=timestep_weights, compute_dtype=compute_dtype)
        if target.shape[1] != neutral.shape[1]:
            raise ValueError("target and neutral must have matching feature dimensions.")
        cutoff = _relative_tolerance(rcond, (target.shape[1],), compute_dtype)
        target_shifted = target - target[:1]
        neutral_shifted = neutral - target[:1]
        if bool(torch.isfinite(target_shifted).all()) and bool(torch.isfinite(neutral_shifted).all()):
            target, neutral = target_shifted, neutral_shifted
        scale = torch.maximum(target.abs().max(), neutral.abs().max())
        difference = _scaled_samples(target, scale, False).mean(dim=0) - _scaled_samples(neutral, scale, False).mean(dim=0)
        norm = torch.linalg.vector_norm(difference)
        if float(norm) <= cutoff:
            raise ValueError("Target and neutral means have a numerically zero difference.")
        direction = (difference / norm).unsqueeze(1).contiguous()
        _require_finite(direction, "mean direction")
        return direction


@torch.no_grad()
def contrastive_pca(
    target_activations: Tensor,
    neutral_activations: Tensor,
    k: int = 1,
    *,
    alpha: float = 1.0,
    center: bool = True,
    timestep_weights: Optional[Tensor] = None,
    compute_dtype: torch.dtype = torch.float64,
    rcond: Optional[float] = None,
) -> Tensor:
    """Return up to k positive principal directions of C_target - alpha*C_neutral.

    Each covariance uses its own 1/N normalization and, by default, its own
    centered samples. Eigenspaces are ordered by descending algebraic eigenvalue,
    never absolute eigenvalue. Negative and numerical-null directions are
    excluded: return (dim, r) with r <= k, or (dim, 0) if no positive contrast
    exists. k must be in [1, dim]; alpha must be finite and nonnegative.
    rcond defaults to dim * finfo(compute_dtype).eps, relative to the larger of
    the contrastive eigenvalue scale and constituent covariance infinity norms.
    This excludes roundoff-only contrast between identical distributions.
    Signs use positive magnitude pivots. alpha must fit in compute_dtype.
    """
    _validate_rank(k, "k")
    alpha = _validate_real(alpha, "alpha")
    _validate_center(center)
    with torch.autocast(device_type="cpu", enabled=False):
        target = aggregate_activations(target_activations, timestep_weights=timestep_weights, compute_dtype=compute_dtype)
        neutral = aggregate_activations(neutral_activations, timestep_weights=timestep_weights, compute_dtype=compute_dtype)
        if alpha > torch.finfo(compute_dtype).max:
            raise ValueError("alpha is not representable in compute_dtype.")
        d = target.shape[1]
        if neutral.shape[1] != d:
            raise ValueError("target and neutral must have matching feature dimensions.")
        if k > d:
            raise ValueError("k cannot exceed the feature dimension.")
        cutoff = _relative_tolerance(rcond, (d,), compute_dtype)
        target_scaled, target_scale = _normalized_samples(target, center)
        neutral_scaled, neutral_scale = _normalized_samples(neutral, center)
        scale = torch.maximum(target_scale, neutral_scale)
        if float(scale) > 0:
            target_scaled = target_scaled * (target_scale / scale)
            neutral_scaled = neutral_scaled * (neutral_scale / scale)
        target_cov = _second_moment(target_scaled)
        neutral_cov = _second_moment(neutral_scaled)
        # Overall scaling leaves eigenvectors unchanged and bounds large alpha.
        alpha_scale = max(1.0, alpha)
        target_cov.div_(alpha_scale)
        neutral_cov.mul_(alpha / alpha_scale)
        background_scale = torch.maximum(
            torch.linalg.matrix_norm(target_cov, ord=float("inf")),
            torch.linalg.matrix_norm(neutral_cov, ord=float("inf")),
        )
        contrast = target_cov - neutral_cov
        contrast = contrast * 0.5 + contrast.T * 0.5
        eigenvalues, eigenvectors = torch.linalg.eigh(contrast)
        reference = torch.maximum(eigenvalues.abs().max(), background_scale)
        keep = eigenvalues > cutoff * reference
        indices = keep.nonzero(as_tuple=True)[0].flip(0)[:k]
        return _canonicalize(eigenvectors[:, indices])


@torch.no_grad()
def subspace_svd(
    activations: Tensor,
    energy_threshold: float = 0.9,
    max_rank: int = 8,
    *,
    center: bool = True,
    timestep_weights: Optional[Tensor] = None,
    compute_dtype: torch.dtype = torch.float64,
    rcond: Optional[float] = None,
) -> Tensor:
    """Return an orthonormal (dim, rank) basis selected by squared-SVD energy.

    Select the smallest numerical rank reaching energy_threshold in (0, 1],
    then cap it at max_rank. The cap can prevent reaching the requested energy.
    Centering is enabled by default; disable it to extract second-moment energy.
    Constant centered data returns (dim, 0), never arbitrary null directions.
    Numerical rank uses rcond relative to the largest singular value, defaulting
    to max(num_samples, dim) * finfo(compute_dtype).eps. Energy is measured within
    this numerical span. SVD signs use positive largest-magnitude pivots.
    """
    energy_threshold = _validate_real(energy_threshold, "energy_threshold")
    if not 0 < energy_threshold <= 1:
        raise ValueError("energy_threshold must be in (0, 1].")
    _validate_rank(max_rank, "max_rank")
    _validate_center(center)
    with torch.autocast(device_type="cpu", enabled=False):
        samples = aggregate_activations(activations, timestep_weights=timestep_weights, compute_dtype=compute_dtype)
        cutoff = _relative_tolerance(rcond, tuple(samples.shape), compute_dtype)
        scaled, _ = _normalized_samples(samples, center)
        _, singular_values, vh = torch.linalg.svd(scaled, full_matrices=False)
        if float(singular_values[0]) == 0:
            return samples.new_empty((samples.shape[1], 0))
        numerical_rank = int((singular_values > cutoff * singular_values[0]).sum())
        if numerical_rank == 0:
            return samples.new_empty((samples.shape[1], 0))
        energy = (singular_values[:numerical_rank] / singular_values[0]).square()
        cumulative = energy.cumsum(dim=0) / energy.sum()
        required = int(torch.searchsorted(cumulative, energy_threshold)) + 1
        rank = min(required, numerical_rank, max_rank)
        return _canonicalize(vh[:rank].T)


def _ledoit_wolf_coefficient(samples: Tensor, empirical: Tensor) -> float:
    """LW isotropic shrinkage using O(N*d + d**2) storage, without sklearn.

    Formula matches sklearn.covariance.ledoit_wolf with assume_centered=True
    on the supplied samples (which may already have been centered).
    Reference: sklearn/covariance/_shrunk_covariance.py, ledoit_wolf_shrinkage.
    """
    d = empirical.shape[0]
    mu = empirical.diagonal().mean()
    deviation = empirical.clone()
    deviation.diagonal().sub_(mu)
    delta = deviation.square().sum()
    if float(delta) == 0:
        return 0.0
    fourth_moment = samples.square().sum(dim=1).square().mean()
    beta = (fourth_moment - empirical.square().sum()) / samples.shape[0]
    return float((beta / delta).clamp(0, 1))


@torch.no_grad()
def compute_covariance(
    activations: Tensor,
    shrinkage: Shrinkage = "ledoit_wolf",
    *,
    regularization: float = 1e-4,
    center: bool = False,
    timestep_weights: Optional[Tensor] = None,
    compute_dtype: torch.dtype = torch.float64,
) -> Tensor:
    """Estimate a symmetric (dim, dim) covariance/second moment plus ridge.

    Let S = X.T @ X / N after optional centering and timestep aggregation.
    All modes add regularization * I in the original activation units:

    * float rho in [0,1]: (1-rho)*S + rho*trace(S)/dim*I + lambda*I;
    * 'ledoit_wolf': the same expression with a data-estimated rho;
    * 'diagonal': diag(diag(S)) + lambda*I.

    shrinkage=0.0 gives exactly the requested S + lambda*I. Positive ridge makes
    the covariance positive definite, subject to floating-point resolution.
    Both shrinkage and ridge may be zero; singular PSD results are then allowed.
    Centering defaults to False to preserve the uncentered calibration formula.
    Computation is CPU float32/64 with scaling before fourth moments, and inputs
    are preserved. Nonrepresentable covariance values raise ValueError.
    Pass the result as projector covariance=, avoiding a second ridge addition.
    """
    regularization = _validate_real(regularization, "regularization")
    _validate_center(center)
    if isinstance(shrinkage, str):
        if shrinkage not in ("ledoit_wolf", "diagonal"):
            raise ValueError("shrinkage must be 'ledoit_wolf', 'diagonal', or a coefficient in [0,1].")
    else:
        shrinkage = _validate_real(shrinkage, "shrinkage")
        if shrinkage > 1:
            raise ValueError("numeric shrinkage must be in [0,1].")
    with torch.autocast(device_type="cpu", enabled=False):
        samples = aggregate_activations(activations, timestep_weights=timestep_weights, compute_dtype=compute_dtype)
        if regularization > torch.finfo(compute_dtype).max:
            raise ValueError("regularization is not representable in compute_dtype.")
        scaled, scale = _normalized_samples(samples, center)
        empirical = _second_moment(scaled)
        if shrinkage == "diagonal":
            covariance = torch.diag(empirical.diagonal())
        else:
            rho = _ledoit_wolf_coefficient(scaled, empirical) if shrinkage == "ledoit_wolf" else float(shrinkage)
            covariance = empirical * (1 - rho)
            covariance.diagonal().add_(rho * empirical.diagonal().mean())
        # Two multiplications avoid overflowing scale**2 before cancellation.
        covariance = (covariance * scale) * scale
        covariance.diagonal().add_(regularization)
        _require_finite(covariance, "regularized covariance")
        return covariance.contiguous()


# -----------------------------------------------------------------------------
# Activation-Based, Token-Aligned Direction Extraction (Phase 2)
# -----------------------------------------------------------------------------

PAIRED_STYLE_TEMPLATES: Tuple[str, ...] = (
    "a painting in the style of {target}",
    "an artwork in the style of {target}",
    "a masterpiece in the style of {target}",
    "an oil painting in the style of {target}",
    "a canvas painted in the style of {target}",
    "a classic painting in the style of {target}",
    "a beautiful painting in the style of {target}",
    "a scenic landscape painted in the style of {target}",
    "a mountain vista in the style of {target}",
    "a serene lake in the style of {target}",
    "a quiet forest at dawn in the style of {target}",
    "a rolling wheatfield in the style of {target}",
    "a field of vibrant sunflowers in the style of {target}",
    "a grove of olive trees in the style of {target}",
    "a starry night sky in the style of {target}",
    "a night sky over a quiet village in the style of {target}",
    "a village street under moonlight in the style of {target}",
    "a bustling market scene in the style of {target}",
    "a cozy cafe terrace at night in the style of {target}",
    "a quiet bedroom scene painted in the style of {target}",
    "a church tower rising over a town in the style of {target}",
    "a tranquil garden with flowers in the style of {target}",
    "a rustic farmhouse in the countryside in the style of {target}",
    "a stone bridge crossing a river in the style of {target}",
    "a sailboat on calm waters in the style of {target}",
    "a stormy sea with dramatic waves in the style of {target}",
    "a dramatic sunset over rolling hills in the style of {target}",
    "a sunrise breaking over a valley in the style of {target}",
    "an autumn path covered in leaves in the style of {target}",
    "a snowy winter landscape in the style of {target}",
    "a springtime orchard in full bloom in the style of {target}",
    "a summer meadow under open skies in the style of {target}",
    "a portrait of an elderly man with deep wrinkles in the style of {target}",
    "a portrait of a postman in uniform in the style of {target}",
    "a portrait of a young woman reading a book in the style of {target}",
    "a self-portrait with expressive brushwork in the style of {target}",
    "a thoughtful portrait in the style of {target}",
    "a still life of fruit on a wooden table in the style of {target}",
    "a still life of books and a candle in the style of {target}",
    "a still life with a vase of wildflowers in the style of {target}",
    "an impressionistic sketch of trees in the style of {target}",
    "a colorful watercolor of a courtyard in the style of {target}",
    "a pastel drawing of a garden in the style of {target}",
    "an expressive mural on a wall in the style of {target}",
    "a detailed engraving of architecture in the style of {target}",
    "a poetic landscape with dramatic clouds in the style of {target}",
    "a rural village surrounded by mountains in the style of {target}",
    "a country road lined with cypresses in the style of {target}",
    "a harbor filled with fishing boats in the style of {target}",
    "a coastal cliff overlooking the ocean in the style of {target}",
    "a peaceful afternoon in the park in the style of {target}",
    "an evening scene with lanterns and shadows in the style of {target}",
)


def generate_paired_prompts(
    concept: str = "Van Gogh",
    anchor: str = "a painter",
    templates: Optional[Sequence[str]] = None,
) -> Tuple[List[str], List[str]]:
    """Generate paired concept vs anchor prompts using parallel templates.
    
    Args:
        concept: Target concept string (e.g. 'Van Gogh').
        anchor: Matched neutral anchor string (e.g. 'a painter').
        templates: Optional list of prompt templates containing '{target}'.
        
    Returns:
        (positive_prompts, negative_prompts)
    """
    tmpl_list = templates if templates is not None else PAIRED_STYLE_TEMPLATES
    pos = [t.format(target=concept) for t in tmpl_list]
    neg = [t.format(target=anchor) for t in tmpl_list]
    return pos, neg


def find_token_span(
    tokenizer: Any,
    prompt: str,
    concept_phrase: Optional[str] = None,
) -> Tuple[int, int]:
    """Find token range for concept + causal continuation up to EOS, dropping padding.
    
    Args:
        tokenizer: HuggingFace tokenizer.
        prompt: Full text prompt.
        concept_phrase: Substring to locate. If None, returns (1, eos_idx).
        
    Returns:
        (start_idx, end_idx) token index range inclusive.
    """
    tok = tokenizer(prompt, add_special_tokens=True)
    input_ids = tok.input_ids if hasattr(tok, "input_ids") else tok["input_ids"]
    if isinstance(input_ids, torch.Tensor):
        input_ids = input_ids.tolist()
    if input_ids and isinstance(input_ids[0], list):
        input_ids = input_ids[0]

    eos_token_id = getattr(tokenizer, "eos_token_id", None)
    if eos_token_id is not None and eos_token_id in input_ids:
        eos_idx = input_ids.index(eos_token_id)
    else:
        pad_id = getattr(tokenizer, "pad_token_id", None)
        if pad_id is not None and pad_id in input_ids:
            eos_idx = max(0, input_ids.index(pad_id) - 1)
        else:
            eos_idx = max(0, len(input_ids) - 1)

    if not concept_phrase:
        start_idx = 1 if len(input_ids) > 1 else 0
        return (start_idx, eos_idx)

    def get_clean_ids(text: str) -> List[int]:
        res = tokenizer(text, add_special_tokens=False)
        ids = res.input_ids if hasattr(res, "input_ids") else res["input_ids"]
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        return ids

    c_ids = get_clean_ids(concept_phrase)
    c_ids_sp = get_clean_ids(" " + concept_phrase)
    candidates = [c_ids, c_ids_sp] if c_ids_sp != c_ids else [c_ids]

    found_start = None
    for cand in candidates:
        if not cand:
            continue
        c_len = len(cand)
        for i in range(len(input_ids) - c_len + 1):
            if input_ids[i : i + c_len] == cand:
                found_start = i
                break
        if found_start is not None:
            break

    if found_start is None:
        for cand in candidates:
            for token_id in cand:
                if token_id in input_ids:
                    found_start = input_ids.index(token_id)
                    break
            if found_start is not None:
                break

    if found_start is None:
        found_start = 1 if len(input_ids) > 1 else 0

    return (found_start, eos_idx)


def find_concept_only_span(
    tokenizer: Any,
    prompt: str,
    concept_phrase: Optional[str],
) -> Tuple[int, int]:
    """Find the exact [start, end] token span corresponding strictly to concept_phrase."""
    if not concept_phrase:
        return (1, 1)

    max_len = getattr(tokenizer, "model_max_length", 77)
    if max_len > 1000:
        max_len = 120
    encoded = tokenizer(
        prompt,
        padding="max_length",
        max_length=max_len,
        truncation=True,
        return_tensors="pt",
    )
    input_ids = encoded.input_ids[0].tolist()

    def get_clean_ids(text: str) -> List[int]:
        res = tokenizer(text, add_special_tokens=False)
        ids = res.input_ids if hasattr(res, "input_ids") else res["input_ids"]
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        return ids

    c_ids = get_clean_ids(concept_phrase)
    c_ids_sp = get_clean_ids(" " + concept_phrase)
    candidates = [c_ids, c_ids_sp] if c_ids_sp != c_ids else [c_ids]

    found_start = None
    found_len = 1
    for cand in candidates:
        if not cand:
            continue
        c_len = len(cand)
        for i in range(len(input_ids) - c_len + 1):
            if input_ids[i : i + c_len] == cand:
                found_start = i
                found_len = c_len
                break
        if found_start is not None:
            break

    if found_start is None:
        for cand in candidates:
            for token_id in cand:
                if token_id in input_ids:
                    found_start = input_ids.index(token_id)
                    found_len = 1
                    break
            if found_start is not None:
                break

    if found_start is None:
        found_start = 1 if len(input_ids) > 1 else 0
        found_len = 1

    return (found_start, found_start + found_len - 1)


@torch.no_grad()
def collect_site_inputs(
    spec: Any,
    pipe: Any,
    prompts: Sequence[str],
    sites: Sequence[Any],
    *,
    concept_phrase: Optional[str] = None,
    prompts_2: Optional[Sequence[str]] = None,
    prompts_3: Optional[Sequence[str]] = None,
    token_mode: Literal["all", "concept_only", "concept_mean", "span"] = "span",
    compute_dtype: torch.dtype = torch.float64,
    device: Optional[Union[str, torch.device]] = None,
) -> Dict[str, Tensor]:
    """Capture input activations at target EditSites via forward pre-hooks.
    
    Supports:
    - token_mode="all": captures ALL token positions (BOS, content, EOS, and all padding).
      Used for preserve activations c_p to regularize the entire sequence and padding space.
    - token_mode="concept_only": isolates strictly the concept-specific tokens [start, end].
      Used for concept activations c_e so non-concept tokens map to themselves.
    - token_mode="concept_mean": averages activations across the concept span to produce 1 token per prompt.
    - token_mode="span": captures content tokens up to EOS (default).
    """
    model = getattr(pipe, "transformer", None) or getattr(pipe, "unet", None) or pipe
    first_param = next(model.parameters(), None)
    if device is None:
        device = first_param.device if first_param is not None else torch.device("cpu")

    captured: Dict[str, List[Tensor]] = {s.module_name: [] for s in sites}
    hooks = []

    for s in sites:
        name = s.module_name
        def make_hook(site_name: str):
            def pre_hook(module: nn.Module, args: Tuple[Any, ...]):
                if len(args) > 0 and isinstance(args[0], Tensor):
                    captured[site_name].append(args[0].detach().cpu())
            return pre_hook
        h = s.module.register_forward_pre_hook(make_hook(name))
        hooks.append(h)

    # Determine default sample shape
    in_c = 4
    sample_size = 16
    if hasattr(model, "config"):
        in_c = getattr(model.config, "in_channels", 4)
        sample_size = getattr(model.config, "sample_size", 16)

    try:
        for idx, prompt in enumerate(prompts):
            p2 = [prompts_2[idx]] if prompts_2 is not None else None
            p3 = [prompts_3[idx]] if prompts_3 is not None else None
            if p2 is not None or p3 is not None:
                cond = spec.encode_prompts(pipe, [prompt], prompts_2=p2, prompts_3=p3)
            else:
                cond = spec.encode_prompts(pipe, [prompt])
            model_dtype = first_param.dtype if first_param is not None else torch.float32

            if spec.name == "flux":
                seq_len = (sample_size // 2) * (sample_size // 2) if sample_size > 2 else 16
                latents = torch.zeros(1, seq_len, in_c, device=device, dtype=model_dtype)
            else:
                latents = torch.zeros(1, in_c, sample_size, sample_size, device=device, dtype=model_dtype)

            t = torch.tensor([1], device=device)
            _ = spec.predict(model, latents, t, cond)
    finally:
        for h in hooks:
            h.remove()

    result: Dict[str, Tensor] = {}
    tokenizer = getattr(pipe, "tokenizer", None)

    for s in sites:
        acts_list = captured[s.module_name]
        if not acts_list:
            result[s.module_name] = torch.empty((0, s.input_dim), dtype=compute_dtype)
            continue

        if s.role == "pooled":
            flat_acts = [a.view(-1, s.input_dim).to(dtype=compute_dtype) for a in acts_list]
            result[s.module_name] = torch.cat(flat_acts, dim=0)
        else:
            kept_tokens: List[Tensor] = []
            for idx, act in enumerate(acts_list):
                if act.ndim == 3:
                    act = act.squeeze(0)  # (S, D)
                prompt = prompts[idx % len(prompts)]
                if token_mode == "all":
                    tokens = act.view(-1, s.input_dim).to(dtype=compute_dtype)
                elif token_mode == "concept_mean":
                    if tokenizer is not None and concept_phrase is not None:
                        start_idx, end_idx = find_concept_only_span(tokenizer, prompt, concept_phrase)
                    else:
                        start_idx, end_idx = 0, act.shape[0] - 1
                    start_idx = max(0, min(start_idx, act.shape[0] - 1))
                    end_idx = max(start_idx, min(end_idx, act.shape[0] - 1))
                    span_tokens = act[start_idx : end_idx + 1].view(-1, s.input_dim).to(dtype=compute_dtype)
                    tokens = span_tokens.mean(dim=0, keepdim=True)
                elif token_mode == "concept_only" and getattr(spec, "name", "") == "sd3" and s.role == "context_embedder":
                    # Dual-segment concept-only token alignment for SD3:
                    # CLIP segment (indices 0..76): strictly concept span
                    # T5 segment (indices 77..end): strictly concept span in T5
                    target_phrase = concept_phrase
                    if concept_phrase:
                        if "van gogh" in concept_phrase.lower() and "vincent van gogh" in prompt.lower():
                            target_phrase = "Vincent van Gogh"
                        elif "fine art" in concept_phrase.lower() and "fine art painter" in prompt.lower():
                            target_phrase = "fine art painter"
                    # 1. CLIP concept span
                    if tokenizer is not None and target_phrase is not None:
                        clip_start, clip_end = find_concept_only_span(tokenizer, prompt, target_phrase)
                        clip_tokens = act[clip_start : clip_end + 1]
                    else:
                        clip_tokens = act[:1]
                    # 2. T5 concept span
                    tok3 = getattr(pipe, "tokenizer_3", None)
                    if tok3 is not None and target_phrase is not None and act.shape[0] > 77:
                        t5_start, t5_end = find_concept_only_span(tok3, prompt, target_phrase)
                        t5_tokens = act[77 + t5_start : 77 + t5_end + 1]
                    else:
                        t5_tokens = act.new_empty(0, s.input_dim)
                    tokens = torch.cat([clip_tokens, t5_tokens], dim=0).view(-1, s.input_dim).to(dtype=compute_dtype)
                elif token_mode == "concept_only":
                    if tokenizer is not None and concept_phrase is not None:
                        start_idx, end_idx = find_concept_only_span(tokenizer, prompt, concept_phrase)
                    else:
                        start_idx, end_idx = 0, act.shape[0] - 1
                    start_idx = max(0, min(start_idx, act.shape[0] - 1))
                    end_idx = max(start_idx, min(end_idx, act.shape[0] - 1))
                    tokens = act[start_idx : end_idx + 1].view(-1, s.input_dim).to(dtype=compute_dtype)
                elif getattr(spec, "name", "") == "sd3" and s.role == "context_embedder":
                    # Dual-segment token alignment for SD3:
                    # CLIP segment (first 77 tokens): causal -> span + following tokens
                    # T5 segment (tokens 77 to end): bidirectional -> full sequence
                    target_phrase = concept_phrase
                    if concept_phrase:
                        if "van gogh" in concept_phrase.lower() and "vincent van gogh" in prompt.lower():
                            target_phrase = "Vincent van Gogh"
                        elif "fine art" in concept_phrase.lower() and "fine art painter" in prompt.lower():
                            target_phrase = "fine art painter"
                    if tokenizer is not None and target_phrase is not None:
                        start_idx, _ = find_token_span(tokenizer, prompt, target_phrase)
                    else:
                        start_idx = 0
                    start_idx = max(0, min(start_idx, 76))
                    clip_segment = act[start_idx:77]
                    t5_segment = act[77:] if act.shape[0] > 77 else act.new_empty(0, s.input_dim)
                    tokens = torch.cat([clip_segment, t5_segment], dim=0).view(-1, s.input_dim).to(dtype=compute_dtype)
                else:  # "span"
                    if tokenizer is not None:
                        start_idx, end_idx = find_token_span(tokenizer, prompt, concept_phrase)
                    else:
                        start_idx, end_idx = 0, act.shape[0] - 1
                    start_idx = max(0, min(start_idx, act.shape[0] - 1))
                    end_idx = max(start_idx, min(end_idx, act.shape[0] - 1))
                    tokens = act[start_idx : end_idx + 1].view(-1, s.input_dim).to(dtype=compute_dtype)

                kept_tokens.append(tokens)

            if kept_tokens:
                result[s.module_name] = torch.cat(kept_tokens, dim=0)
            else:
                result[s.module_name] = torch.empty((0, s.input_dim), dtype=compute_dtype)

    return result


def concept_subspace(
    pos: Tensor,
    neg: Tensor,
    k: Optional[int] = None,
    *,
    variance_threshold: float = 0.9,
    max_rank: int = 8,
    center: bool = False,
    compute_dtype: torch.dtype = torch.float64,
) -> Tuple[Tensor, int, float]:
    """Compute orthonormal concept subspace via SVD of paired differences.
    
    Infers dimensions dynamically from activation shapes without hard-coding.
    By default (center=False), computes uncentered difference SVD so that the
    top singular vector aligns directly with the primary concept shift direction
    (E[pos] - E[neg]).
    
    Args:
        pos: Positive concept activations (N, d).
        neg: Negative / anchor activations (N, d) or (M, d).
        k: Optional fixed rank. If None, chosen by variance_threshold.
        variance_threshold: Cumulative explained variance target (default 0.9).
        max_rank: Maximum allowed subspace rank (default 8).
        center: Whether to center differences before SVD (default False).
        compute_dtype: Computation dtype (torch.float64 recommended).
        
    Returns:
        (basis, selected_rank, explained_variance_ratio)
        where basis is (d, k) with orthonormal columns.
    """
    _validate_dtype(compute_dtype)
    pos_t = pos.detach().to(device="cpu", dtype=compute_dtype)
    neg_t = neg.detach().to(device="cpu", dtype=compute_dtype)

    if pos_t.ndim != 2 or neg_t.ndim != 2:
        raise ValueError("pos and neg must be 2D tensors (samples, dim).")
    if pos_t.shape[1] != neg_t.shape[1]:
        raise ValueError(f"Dimension mismatch: pos dim {pos_t.shape[1]} != neg dim {neg_t.shape[1]}.")

    d = pos_t.shape[1]

    if pos_t.shape[0] == neg_t.shape[0]:
        diff = pos_t - neg_t
    else:
        diff = pos_t - neg_t.mean(dim=0, keepdim=True)

    _require_finite(diff, "contrastive differences")

    # When center=True, center differences around their mean; default False preserves mean shift.
    diff_matrix = diff - diff.mean(dim=0, keepdim=True) if center else diff

    _, s, vh = torch.linalg.svd(diff_matrix, full_matrices=False)
    energies = s ** 2
    total_energy = float(energies.sum().item())

    if total_energy <= 1e-12 or len(s) == 0:
        basis = torch.zeros((d, 1), dtype=compute_dtype)
        return basis, 1, 0.0

    cum_var = torch.cumsum(energies, dim=0) / total_energy

    if k is not None:
        chosen_k = min(k, max_rank, vh.shape[0])
    else:
        meets = (cum_var >= variance_threshold).nonzero()
        chosen_k = int(meets[0].item()) + 1 if len(meets) > 0 else min(len(s), max_rank)
        chosen_k = min(chosen_k, max_rank)

    chosen_k = max(1, chosen_k)
    basis = vh[:chosen_k, :].T.contiguous()  # (d, chosen_k)
    basis = _canonicalize(basis)

    explained_ratio = float(cum_var[min(chosen_k - 1, len(cum_var) - 1)].item())
    return basis, chosen_k, explained_ratio
