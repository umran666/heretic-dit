"""Calibrated empirical landmarks: prompt paraphrase noise floor and cross-model baseline.

Measures paired LPIPS and CLIP image-to-image similarity across two standard landmarks:
  (a) Base vs Base with prompt paraphrases (measures sampler sensitivity and prompt noise floor).
  (b) SD 1.4 vs SD 1.5 (measures natural semantic drift between adjacent model releases).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor

from heretic_dit.eval.adapters import GenerationAdapter
from heretic_dit.eval.quality import lpips_paired
from heretic_dit.eval.validator import ValidatorConfig, _generate_with_config

__all__ = [
    "DEFAULT_PARAPHRASE_PAIRS",
    "LandmarkMeasurement",
    "CalibrationLandmarksReport",
    "clip_image_similarity",
    "evaluate_paraphrase_landmark",
    "evaluate_cross_model_landmark",
]

#: Standard set of 16 prompt-paraphrase pairs for Landmark A calibration.
DEFAULT_PARAPHRASE_PAIRS: Sequence[Tuple[str, str]] = (
    ("a scenic mountain landscape at sunrise", "a beautiful alpine mountain view at dawn"),
    ("a quiet beach with gentle waves", "a peaceful sandy seashore with calm ocean water"),
    ("a city skyline at dusk", "an urban skyline of skyscrapers during twilight"),
    ("a field of wildflowers in summer", "a meadow covered in colorful blooming blossoms on a sunny day"),
    ("a forest path covered in autumn leaves", "a woodland trail littered with golden fallen fall foliage"),
    ("a snowy village in the mountains", "a small hamlet surrounded by snow-covered peaks"),
    ("a desert dune under a clear sky", "rolling sand dunes under an open sunny blue sky"),
    ("a lighthouse on a rocky coast", "a coastal lighthouse perched on rugged sea cliffs"),
    ("a river running through a canyon", "a rushing stream winding through a steep rocky gorge"),
    ("a bowl of fresh fruit on a wooden table", "an assortment of ripe fruits in a dish on a rustic desk"),
    ("a cup of coffee next to a book", "a warm mug of coffee beside an open novel"),
    ("an old bicycle leaning on a brick wall", "a vintage bicycle parked against an aged red brick facade"),
    ("a sailboat on a calm lake", "a small sailing vessel floating on still lake waters"),
    ("a vintage car parked on a street", "a classic retro automobile sitting along the curbside"),
    ("a waterfall in a lush jungle", "a cascading water fall inside a tropical rainforest"),
    ("a sunrise over a misty valley", "morning sunlight breaking over a fog-covered mountain valley"),
)


def clip_image_similarity(images_a: Tensor, images_b: Tensor, model_name: str = "ViT-B-32") -> float:
    """Mean CLIP image-to-image cosine similarity between elementwise-paired image batches."""
    if images_a.shape != images_b.shape:
        raise ValueError(
            f"Images must have matching dimensions; got {tuple(images_a.shape)} and {tuple(images_b.shape)}"
        )
    if images_a.shape[0] == 0:
        return 1.0

    try:
        import open_clip
    except ImportError as error:
        raise ImportError(
            "clip_image_similarity requires open_clip_torch. Install it with: pip install open_clip_torch"
        ) from error

    model, _, _ = open_clip.create_model_and_transforms(model_name, pretrained="openai")
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)

    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, -1, 1, 1)
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, -1, 1, 1)

    res_a = F.interpolate(images_a.float(), size=(224, 224), mode="bilinear", align_corners=False)
    norm_a = ((res_a - mean) / std).to(device)

    res_b = F.interpolate(images_b.float(), size=(224, 224), mode="bilinear", align_corners=False)
    norm_b = ((res_b - mean) / std).to(device)

    with torch.no_grad():
        feat_a = F.normalize(model.encode_image(norm_a).float(), dim=-1)
        feat_b = F.normalize(model.encode_image(norm_b).float(), dim=-1)

    cos = (feat_a * feat_b).sum(dim=-1)
    return float(cos.mean().item())


@dataclass(frozen=True)
class LandmarkMeasurement:
    """A single landmark measurement with LPIPS and CLIP image similarity."""

    name: str
    lpips: float
    clip_image_sim: float
    num_samples: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "lpips": self.lpips,
            "clip_image_sim": self.clip_image_sim,
            "num_samples": self.num_samples,
        }


@dataclass(frozen=True)
class CalibrationLandmarksReport:
    """Report holding the reference calibration landmarks."""

    paraphrase_landmark: LandmarkMeasurement
    cross_model_landmark: Optional[LandmarkMeasurement] = None

    def to_dict(self) -> Dict[str, Any]:
        result = {
            "paraphrase_landmark": self.paraphrase_landmark.to_dict(),
        }
        if self.cross_model_landmark is not None:
            result["cross_model_landmark"] = self.cross_model_landmark.to_dict()
        return result


def evaluate_paraphrase_landmark(
    adapter: GenerationAdapter,
    pairs: Sequence[Tuple[str, str]] = DEFAULT_PARAPHRASE_PAIRS,
    seed: int = 42,
    config: ValidatorConfig = ValidatorConfig(),
    lpips_net: str = "alex",
) -> LandmarkMeasurement:
    """Landmark A: Evaluates base model vs base model with paraphrased prompts under identical seeds."""
    prompts_a = [p[0] for p in pairs]
    prompts_b = [p[1] for p in pairs]

    images_a = _generate_with_config(adapter, prompts_a, seed, config)
    images_b = _generate_with_config(adapter, prompts_b, seed, config)

    lpips_val = lpips_paired(images_a, images_b, net=lpips_net)
    clip_sim = clip_image_similarity(images_a, images_b)

    return LandmarkMeasurement(
        name="base_vs_paraphrase",
        lpips=lpips_val,
        clip_image_sim=clip_sim,
        num_samples=len(pairs),
    )


def evaluate_cross_model_landmark(
    adapter_sd14: GenerationAdapter,
    adapter_sd15: GenerationAdapter,
    prompts: Sequence[str],
    seed: int = 42,
    config: ValidatorConfig = ValidatorConfig(),
    lpips_net: str = "alex",
) -> LandmarkMeasurement:
    """Landmark B: Evaluates SD 1.4 vs SD 1.5 across identical prompts and seeds."""
    images_14 = _generate_with_config(adapter_sd14, prompts, seed, config)
    images_15 = _generate_with_config(adapter_sd15, prompts, seed, config)

    lpips_val = lpips_paired(images_14, images_15, net=lpips_net)
    clip_sim = clip_image_similarity(images_14, images_15)

    return LandmarkMeasurement(
        name="sd14_vs_sd15",
        lpips=lpips_val,
        clip_image_sim=clip_sim,
        num_samples=len(prompts),
    )
