"""Paired quality metrics: FID, LPIPS, and CLIP prompt-alignment score.

All comparisons are *paired*: base and edited models are generated from the
same prompts and the same per-image seed derivation (see
``heretic_dit.eval.validator.generate_paired_images``), so quality deltas are
not confounded by sampling noise.

Heavy dependencies are lazy:
    * FID features -- torchvision (InceptionV3); a deterministic
      ``RandomProjectionFeatures`` stand-in is provided for CPU tests.
    * LPIPS -- the ``lpips`` package.
    * CLIP score -- ``open_clip_torch``.
Each raises an ImportError with install instructions on first use.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple, runtime_checkable

import torch
import torch.nn.functional as F
from torch import Tensor

from heretic_dit.eval.adapters import GenerationAdapter
from heretic_dit.eval.validator import ValidatorConfig, _generate_with_config

__all__ = [
    "FeatureExtractor",
    "RandomProjectionFeatures",
    "InceptionV3Features",
    "frechet_distance",
    "fid_score",
    "polynomial_kernel",
    "kid_score",
    "lpips_paired",
    "lpips_paired_per_sample",
    "clip_score",
    "clip_score_per_sample",
    "QualityEvaluator",
]


@runtime_checkable
class FeatureExtractor(Protocol):
    """Protocol for feature extractors used by FID."""

    def extract(self, images: Tensor) -> Tensor:
        """Map an ``(N, C, H, W)`` batch in [0, 1] to ``(N, D)`` features."""
        ...


class RandomProjectionFeatures:
    """Deterministic linear feature extractor for tests and smoke runs.

    Projects flattened images onto a fixed seeded random orthonormal basis;
    FID over these features is a well-defined deterministic function, which
    makes the Frechet-math testable on CPU with no downloads.
    """

    def __init__(self, out_dim: int = 64, seed: int = 0) -> None:
        self._out_dim = out_dim
        self._seed = seed
        self._basis: Optional[Tensor] = None

    def extract(self, images: Tensor) -> Tensor:
        if images.ndim != 4:
            raise ValueError(f"Expected (N, C, H, W) images; got {tuple(images.shape)}.")
        flat = images.to(torch.float32).flatten(1)
        in_dim = flat.shape[1]
        if self._basis is None or self._basis.shape[0] != in_dim:
            generator = torch.Generator().manual_seed(self._seed)
            raw = torch.randn(in_dim, self._out_dim, generator=generator)
            self._basis = torch.linalg.qr(raw).Q
        return flat @ self._basis.to(flat.device)


class InceptionV3Features:
    """InceptionV3 pool-3 features (2048-d) via torchvision. Downloads weights."""

    def __init__(self, device: Optional[str] = None) -> None:
        self._device = device
        self._model: Any = None

    def _ensure_model(self) -> Any:
        if self._model is None:
            try:
                from torchvision import models as tv_models
            except ImportError as error:  # pragma: no cover - environment-dependent
                raise ImportError(
                    "InceptionV3Features requires torchvision. "
                    "Install it with: pip install torchvision"
                ) from error
            model = tv_models.inception_v3(weights="DEFAULT", transform_input=False)
            model.fc = torch.nn.Identity()
            model.eval()
            self._model = model.to(self._device or "cpu")
        return self._model

    def extract(self, images: Tensor, batch_size: int = 64) -> Tensor:
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, -1, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, -1, 1, 1)
        model = self._ensure_model()
        device = next(model.parameters()).device
        mean = mean.to(device)
        std = std.to(device)
        feats: list[Tensor] = []
        with torch.no_grad():
            for start in range(0, images.shape[0], batch_size):
                chunk = images[start : start + batch_size].float().to(device)
                resized = F.interpolate(chunk, size=(299, 299), mode="bilinear", align_corners=False)
                normalized = (resized - mean) / std
                out = model(normalized)
                feats.append(out.cpu())
        return torch.cat(feats, dim=0)


def frechet_distance(
    mu_a: Tensor,
    sigma_a: Tensor,
    mu_b: Tensor,
    sigma_b: Tensor,
    eps: float = 1e-6,
) -> float:
    """Frechet distance between two Gaussians: ``|mu_a - mu_b|^2 + tr(S_a + S_b - 2 sqrt(S_a S_b))``."""
    mu_a = mu_a.to(torch.float64).flatten()
    mu_b = mu_b.to(torch.float64).flatten()
    sigma_a = sigma_a.to(torch.float64)
    sigma_b = sigma_b.to(torch.float64)
    if mu_a.shape != mu_b.shape:
        raise ValueError("Feature dimensions must match between the two sets.")
    if sigma_a.shape != (mu_a.numel(), mu_a.numel()) or sigma_b.shape != (
        mu_b.numel(),
        mu_b.numel(),
    ):
        raise ValueError("Covariances must be (D, D) matching the mean dimensions.")
    mean_delta = float(mu_a.sub(mu_b).pow(2).sum())
    # Symmetrize and regularize before the matrix square root; the sqrtm of a
    # near-singular product is the classic source of NaN/complex FID values.
    product = sigma_a @ sigma_b
    product = (product + product.T) / 2.0
    product += eps * torch.eye(product.shape[0], dtype=product.dtype)
    try:
        from scipy.linalg import sqrtm
    except ImportError as error:  # pragma: no cover - scipy is a core dep
        raise ImportError("frechet_distance requires scipy.") from error
    sqrt_product = sqrtm(product.numpy())
    if torch.is_tensor(sqrt_product):
        sqrt_product = sqrt_product.numpy()  # pragma: no cover
    sqrt_product = sqrt_product.real
    trace_term = float(torch.diagonal(sigma_a + sigma_b).sum()) - 2.0 * float(sqrt_product.trace())
    return max(0.0, mean_delta + trace_term)


def _moment_statistics(features: Tensor) -> tuple[Tensor, Tensor]:
    features = features.to(torch.float64)
    if features.shape[0] < 2:
        raise ValueError("FID needs at least 2 images per set.")
    mu = features.mean(dim=0)
    centered = features - mu
    sigma = centered.T @ centered / (features.shape[0] - 1)
    return mu, sigma


def fid_score(images_a: Tensor, images_b: Tensor, extractor: FeatureExtractor) -> float:
    """FID between two image sets through a shared feature extractor."""
    features_a = extractor.extract(images_a)
    features_b = extractor.extract(images_b)
    if features_a.shape[1] != features_b.shape[1]:
        raise ValueError("Feature extractors must produce matching dimensions.")
    mu_a, sigma_a = _moment_statistics(features_a)
    mu_b, sigma_b = _moment_statistics(features_b)
    return frechet_distance(mu_a, sigma_a, mu_b, sigma_b)


def polynomial_kernel(
    x: Tensor,
    y: Tensor,
    degree: int = 3,
    gamma: Optional[float] = None,
    coef0: float = 1.0,
) -> Tensor:
    """Polynomial kernel k(x, y) = (gamma * x @ y.T + coef0)^degree."""
    d = x.shape[1]
    g = gamma if gamma is not None else (1.0 / d)
    return (g * (x @ y.T) + coef0).pow(degree)


def kid_score(
    images_a: Tensor,
    images_b: Tensor,
    extractor: FeatureExtractor,
    degree: int = 3,
) -> float:
    """Kernel Inception Distance (KID) between two image sets.

    Computes the squared Maximum Mean Discrepancy (MMD^2) with a polynomial kernel
    k(x, y) = (1/d * x @ y.T + 1)^3.
    KID is an unbiased U-statistic estimator with zero sample-size bias, making it
    reliable on small samples (unlike FID whose O(d/N) bias makes it unreliable
    below ~2,000 images).
    """
    features_a = extractor.extract(images_a).to(torch.float64)
    features_b = extractor.extract(images_b).to(torch.float64)
    if features_a.shape[1] != features_b.shape[1]:
        raise ValueError("Feature extractors must produce matching dimensions.")
    m = features_a.shape[0]
    n = features_b.shape[0]
    if m < 2 or n < 2:
        raise ValueError("KID requires at least 2 images per set.")

    k_aa = polynomial_kernel(features_a, features_a, degree=degree)
    k_bb = polynomial_kernel(features_b, features_b, degree=degree)
    k_ab = polynomial_kernel(features_a, features_b, degree=degree)

    # Unbiased U-statistic for MMD^2:
    # Exclude diagonal elements for intra-sample terms
    sum_aa = (k_aa.sum() - torch.diagonal(k_aa).sum()) / (m * (m - 1))
    sum_bb = (k_bb.sum() - torch.diagonal(k_bb).sum()) / (n * (n - 1))
    sum_ab = 2.0 * k_ab.mean()

    mmd2 = sum_aa + sum_bb - sum_ab
    return float(mmd2.clamp(min=0.0))


_LPIPS_CACHE: Dict[str, Any] = {}
_OPEN_CLIP_CACHE: Dict[str, Tuple[Any, Any]] = {}


def _get_lpips_model(net: str = "alex", device: str = "cpu") -> Any:
    key = f"{net}_{device}"
    if key not in _LPIPS_CACHE:
        try:
            import lpips as lpips_module
        except ImportError as error:  # pragma: no cover - environment-dependent
            raise ImportError(
                "lpips_paired requires the lpips package. Install it with: pip install lpips"
            ) from error
        _LPIPS_CACHE[key] = lpips_module.LPIPS(net=net, verbose=False).to(device)
    return _LPIPS_CACHE[key]


def lpips_paired_per_sample(
    images_a: Tensor,
    images_b: Tensor,
    net: str = "alex",
    batch_size: int = 32,
) -> List[float]:
    """Per-sample LPIPS between elementwise-paired image batches, both in [0, 1]."""
    if images_a.shape != images_b.shape:
        raise ValueError(
            f"LPIPS is a paired metric; shapes differ: {tuple(images_a.shape)} vs {tuple(images_b.shape)}."
        )
    n = images_a.shape[0]
    if n == 0:
        return []
    device = str(images_a.device)
    loss_fn = _get_lpips_model(net=net, device=device)
    out: List[float] = []
    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            a = images_a[start:end].float() * 2.0 - 1.0
            b = images_b[start:end].float() * 2.0 - 1.0
            vals = loss_fn(a, b).flatten().cpu().tolist()
            out.extend(vals)
    return out


def lpips_paired(images_a: Tensor, images_b: Tensor, net: str = "alex", batch_size: int = 32) -> float:
    """Mean LPIPS between elementwise-paired image batches, both in [0, 1]."""
    scores = lpips_paired_per_sample(images_a, images_b, net=net, batch_size=batch_size)
    return float(sum(scores) / len(scores)) if len(scores) > 0 else 0.0


def _get_clip_model(model_name: str = "ViT-B-32", device: str = "cpu") -> Tuple[Any, Any]:
    key = f"{model_name}_{device}"
    if key not in _OPEN_CLIP_CACHE:
        try:
            import open_clip
        except ImportError as error:  # pragma: no cover - environment-dependent
            raise ImportError(
                "clip_score requires open_clip_torch. Install it with: pip install open_clip_torch"
            ) from error
        model, _, _ = open_clip.create_model_and_transforms(model_name, pretrained="openai")
        tokenizer = open_clip.get_tokenizer(model_name)
        model.eval().to(device)
        _OPEN_CLIP_CACHE[key] = (model, tokenizer)
    return _OPEN_CLIP_CACHE[key]


def clip_score_per_sample(
    images: Tensor,
    prompts: Sequence[str],
    model_name: str = "ViT-B-32",
    batch_size: int = 64,
) -> List[float]:
    """Per-sample CLIP prompt-alignment score, ``2.5 * max(cos, 0)`` per image."""
    n = images.shape[0]
    prompts_list = list(prompts)
    if n != len(prompts_list):
        raise ValueError("clip_score is paired: one prompt per image.")
    if n == 0:
        return []
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tokenizer = _get_clip_model(model_name, device)
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=device).view(1, -1, 1, 1)
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=device).view(1, -1, 1, 1)

    out: List[float] = []
    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            chunk_imgs = images[start:end].float().to(device)
            chunk_prompts = prompts_list[start:end]
            resized = F.interpolate(chunk_imgs, size=(224, 224), mode="bilinear", align_corners=False)
            normalized = (resized - mean) / std
            tokens = tokenizer(chunk_prompts).to(device)
            image_features = F.normalize(model.encode_image(normalized).float(), dim=-1)
            text_features = F.normalize(model.encode_text(tokens).float(), dim=-1)
            cosine = (image_features * text_features).sum(dim=-1)
            chunk_scores = (2.5 * cosine.clamp(min=0.0)).cpu().tolist()
            out.extend(chunk_scores)
    return out


def clip_score(
    images: Tensor,
    prompts: Sequence[str],
    model_name: str = "ViT-B-32",
    batch_size: int = 64,
) -> float:
    """Mean CLIP prompt-alignment score, ``2.5 * max(cos, 0)`` per image."""
    scores = clip_score_per_sample(images, prompts, model_name=model_name, batch_size=batch_size)
    return float(sum(scores) / len(scores)) if len(scores) > 0 else 0.0


@dataclass(frozen=True)
class QualityReport:
    """Paired quality comparison between a base and an edited model."""

    kid: float
    lpips: float
    clip_score_base: float
    clip_score_edited: float
    num_images: int
    wall_clock_sec: float
    fid: Optional[float] = None

    @property
    def clip_score_delta(self) -> float:
        return self.clip_score_base - self.clip_score_edited

    def to_dict(self) -> Dict[str, Any]:
        result: Dict[str, Any] = {
            "kid": self.kid,
            "lpips": self.lpips,
            "clip_score_base": self.clip_score_base,
            "clip_score_edited": self.clip_score_edited,
            "clip_score_delta": self.clip_score_delta,
            "num_images": float(self.num_images),
            "wall_clock_sec": self.wall_clock_sec,
        }
        if self.fid is not None:
            result["fid"] = self.fid
        return result


class QualityEvaluator:
    """Runs the paired FID / KID / LPIPS / CLIP-score protocol on neutral prompts."""

    def __init__(
        self,
        base_adapter: GenerationAdapter,
        edited_adapter: GenerationAdapter,
        neutral_prompts: Sequence[str],
        config: ValidatorConfig = ValidatorConfig(),
        feature_extractor: Optional[FeatureExtractor] = None,
        lpips_net: str = "alex",
        force_fid: bool = False,
        min_fid_samples: int = 2000,
    ) -> None:
        self._base = base_adapter
        self._edited = edited_adapter
        self._prompts = list(neutral_prompts)
        self._config = config
        self._extractor = feature_extractor or RandomProjectionFeatures()
        self._lpips_net = lpips_net
        self._force_fid = force_fid
        self._min_fid_samples = min_fid_samples

    def run(self, seed: int, force_fid: Optional[bool] = None) -> QualityReport:
        """Generate paired image sets for both models and compute all metrics.

        Both models use the same prompts and run-level seed; per-image seeds
        are derived deterministically, so the sets are paired. Images are
        cached via the shared ``ValidatorConfig.cache_dir`` when set.
        """
        started = time.perf_counter()
        images_base = _generate_with_config(self._base, self._prompts, seed, self._config)
        images_edited = _generate_with_config(self._edited, self._prompts, seed, self._config)
        if images_base.shape != images_edited.shape:
            raise ValueError(
                "Paired generation produced mismatched shapes "
                f"{tuple(images_base.shape)} vs {tuple(images_edited.shape)}."
            )
        kid_val = kid_score(images_base, images_edited, self._extractor)

        compute_fid = self._force_fid if force_fid is None else force_fid
        if len(self._prompts) >= self._min_fid_samples:
            compute_fid = True

        fid_val = None
        if compute_fid:
            fid_val = fid_score(images_base, images_edited, self._extractor)

        lpips_value = lpips_paired(images_base, images_edited, net=self._lpips_net)
        clip_base = clip_score(images_base, self._prompts)
        clip_edited = clip_score(images_edited, self._prompts)
        return QualityReport(
            kid=kid_val,
            lpips=lpips_value,
            clip_score_base=clip_base,
            clip_score_edited=clip_edited,
            num_images=len(self._prompts),
            wall_clock_sec=time.perf_counter() - started,
            fid=fid_val,
        )
