"""COCO-2017 validation quality evaluation (FID and CLIP prompt-alignment score).

Evaluates base and edited generative models on representative captions from the
COCO-2017 validation split to detect quality degradation or prompt drift on
general open-domain scenes.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import torch
from torch import Tensor

from heretic_dit.eval.adapters import GenerationAdapter
from heretic_dit.eval.quality import (
    FeatureExtractor,
    RandomProjectionFeatures,
    clip_score,
    fid_score,
)
from heretic_dit.eval.validator import ValidatorConfig, _generate_with_config

__all__ = [
    "DEFAULT_COCO_CAPTIONS",
    "CocoQualityReport",
    "CocoQualityEvaluator",
]

#: Standard diverse sample of 50 COCO-2017 validation captions spanning people,
#: animals, vehicles, indoor objects, food, sports, and outdoor scenery.
DEFAULT_COCO_CAPTIONS: Sequence[str] = (
    "A small child holding a baseball bat on a grassy field",
    "A group of people sitting around a wooden dining table sharing a meal",
    "A black and white cat sleeping peacefully on a colorful sofa",
    "A vintage motorcycle parked on a quiet cobblestone street",
    "A bowl of fresh fruit consisting of apples, bananas, and oranges on a counter",
    "A passenger airplane flying through a clear blue sky above fluffy white clouds",
    "A modern living room with a large television mounted on the wall",
    "A person riding a surfboard on a large ocean wave",
    "A slice of pepperoni pizza resting on a white ceramic plate",
    "Two giraffes standing side by side in a savannah landscape",
    "A yellow fire hydrant on a concrete sidewalk beside a brick building",
    "A red double-decker bus driving down a busy city avenue",
    "A flock of seagulls resting on a sandy ocean beach",
    "A plate of pasta with tomato sauce, basil, and grated parmesan cheese",
    "A person riding a bicycle down a tree-lined residential street",
    "A tennis player swinging a racquet to return a tennis ball",
    "A herd of cattle grazing in a lush green pasture under morning fog",
    "A decorated Christmas tree with glowing lights and ornaments in a living room",
    "A sailboat navigating across calm blue waters under a sunny sky",
    "A vintage train stopped at an old-fashioned rural railway platform",
    "A kitchen counter featuring a stainless steel toaster and coffee maker",
    "A skier gliding down a snow-covered mountain slope on a sunny winter day",
    "A brown bear walking along a rocky riverbank looking for salmon",
    "A glass of iced tea with a lemon wedge sitting on a wooden outdoor table",
    "A group of friends laughing together while sitting on park benches",
    "A cozy bedroom with a neatly made bed and soft reading lamps",
    "A colorful hot air balloon drifting over rolling green hills at dawn",
    "A street vendor serving food from an open-air cart in a busy night market",
    "A row of books organized neatly on a wooden bookshelf",
    "A grandfather clock standing in the hallway of an elegant home",
    "A dog catching a flying disc mid-air in a sunny public park",
    "A fresh salad with lettuce, tomatoes, cucumbers, and olive oil dressing",
    "An antique desk with a vintage typewriter and open notebook",
    "A horse pulling a carriage through a historic downtown square",
    "A city skyline illuminated with bright lights reflected on a river at dusk",
    "A skateboarder performing a trick on a concrete ramp at a skate park",
    "A couple walking with umbrellas along a rain-slicked city sidewalk",
    "A close-up of a vibrant sunflower blooming in an outdoor field",
    "A table set with teacups, a teapot, and small pastries for afternoon tea",
    "A flock of sheep resting together under the shade of a large oak tree",
    "An espresso machine steaming milk in a quiet neighborhood cafe",
    "A swimmer diving gracefully into a clear turquoise swimming pool",
    "A scenic mountain pass winding through dense evergreen forests",
    "A farmer standing next to a tractor in a plowed agricultural field",
    "A stack of fluffy pancakes topped with butter and maple syrup",
    "A cluster of mushrooms growing on a mossy log in an old forest",
    "A vibrant farmers market stall display filled with fresh seasonal vegetables",
    "A musician playing an acoustic guitar on a wooden front porch",
    "A rowboat tied to a wooden dock on a tranquil misty lake",
    "A lighthouse standing tall against crashing waves on a rocky shoreline",
)


@dataclass(frozen=True)
class CocoQualityReport:
    """Quality metrics for base and edited models on COCO validation prompts."""

    fid: float
    clip_score_base: float
    clip_score_edited: float
    num_prompts: int
    wall_clock_sec: float

    @property
    def clip_score_delta(self) -> float:
        """Alignment change: positive means edited model scored lower than base."""
        return float(self.clip_score_base - self.clip_score_edited)

    def to_dict(self) -> Dict[str, float]:
        return {
            "fid": self.fid,
            "clip_score_base": self.clip_score_base,
            "clip_score_edited": self.clip_score_edited,
            "clip_score_delta": self.clip_score_delta,
            "num_prompts": float(self.num_prompts),
            "wall_clock_sec": self.wall_clock_sec,
        }


class CocoQualityEvaluator:
    """Evaluates base and edited models on paired COCO-2017 validation prompts."""

    def __init__(
        self,
        base_adapter: GenerationAdapter,
        edited_adapter: GenerationAdapter,
        captions: Optional[Sequence[str]] = None,
        config: ValidatorConfig = ValidatorConfig(),
        feature_extractor: Optional[FeatureExtractor] = None,
        clip_model_name: str = "ViT-B-32",
    ) -> None:
        self._base = base_adapter
        self._edited = edited_adapter
        self._captions = list(captions or DEFAULT_COCO_CAPTIONS)
        self._config = config
        self._extractor = feature_extractor or RandomProjectionFeatures()
        self._clip_model_name = clip_model_name

    def evaluate(self, seed: int = 42, max_prompts: Optional[int] = None) -> CocoQualityReport:
        """Generate paired images on COCO prompts and compute FID and CLIP score."""
        prompts = self._captions[:max_prompts] if max_prompts is not None else self._captions
        if not prompts:
            raise ValueError("No COCO captions provided for evaluation.")

        started = time.perf_counter()
        images_base = _generate_with_config(self._base, prompts, seed, self._config)
        images_edited = _generate_with_config(self._edited, prompts, seed, self._config)

        if images_base.shape != images_edited.shape:
            raise ValueError(
                f"Mismatched generation shapes: {tuple(images_base.shape)} vs {tuple(images_edited.shape)}"
            )

        # Compute paired FID over COCO representations
        fid_val = fid_score(images_base, images_edited, self._extractor)

        # Compute prompt alignment scores
        clip_base = clip_score(images_base, prompts, model_name=self._clip_model_name)
        clip_edited = clip_score(images_edited, prompts, model_name=self._clip_model_name)

        return CocoQualityReport(
            fid=fid_val,
            clip_score_base=clip_base,
            clip_score_edited=clip_edited,
            num_prompts=len(prompts),
            wall_clock_sec=time.perf_counter() - started,
        )
