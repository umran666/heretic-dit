"""Pluggable concept classifiers behind the ``ConceptClassifier`` protocol.

All classifiers return per-image confidence scores in ``[0, 1]`` for the
target concept, matching ``heretic_dit.interfaces.ConceptClassifier``:

    classify(self, images, concept: str) -> Sequence[float]

Heavy dependencies (torchvision, open_clip) are imported lazily inside
methods so the core test suite runs without them; tests use fake classifiers
that satisfy the same protocol.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

__all__ = [
    "IMAGENETTE_WNIDS",
    "ImagenetteClassifier",
    "ClipZeroShotClassifier",
    "ClipStyleScorer",
    "ClipOpenSetStyleScorer",
    "ClipMultiClassScorer",
    "specificity_gap",
    "check_neighbor_preservation",
    "compute_neighbor_damage",
]

#: The 10 Imagenette classes with their ImageNet-1k WordNet IDs.
IMAGENETTE_WNIDS: Dict[str, str] = {
    "tench": "n01440764",
    "english springer": "n02102040",
    "cassette player": "n02950826",
    "chain saw": "n02974003",
    "church": "n03000684",
    "french horn": "n03075370",
    "garbage truck": "n03417042",
    "gas pump": "n03425413",
    "golf ball": "n03445777",
    "parachute": "n03888257",
}

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)
_CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
_CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def _as_image_batch(images: Tensor | Sequence[Any]) -> Tensor:
    """Coerce classifier input into a float ``(N, C, H, W)`` batch in [0, 1]."""
    if isinstance(images, Tensor):
        batch = images
    else:
        stacked = [torch.as_tensor(img) for img in images]
        if not stacked:
            return torch.zeros((0, 3, 1, 1))
        batch = torch.stack([img.float() if img.is_floating_point() else img.float() for img in stacked])
    if batch.ndim == 3:
        batch = batch.unsqueeze(0)
    if batch.ndim != 4:
        raise ValueError(f"Classifier images must be (N, C, H, W); got {tuple(batch.shape)}.")
    return batch.to(torch.float32)


def _normalize(batch: Tensor, mean: Sequence[float], std: Sequence[float]) -> Tensor:
    mean_t = torch.tensor(mean, dtype=batch.dtype).view(1, -1, 1, 1)
    std_t = torch.tensor(std, dtype=batch.dtype).view(1, -1, 1, 1)
    return (batch - mean_t) / std_t


def _resize(batch: Tensor, size: int) -> Tensor:
    if batch.shape[-1] == size and batch.shape[-2] == size:
        return batch
    return F.interpolate(batch, size=(size, size), mode="bilinear", align_corners=False)


class ImagenetteClassifier:
    """ImageNet-pretrained torchvision classifier reduced to Imagenette classes.

    Confidence for an object concept is the softmax mass over the ten
    Imagenette classes assigned to the concept's WordNet ID. Requires
    ``torchvision`` (installed lazily on first use).
    """

    def __init__(
        self,
        model_name: str = "resnet50",
        weights: str = "IMAGENET1K_V2",
        wnid_to_index: Optional[Mapping[str, int]] = None,
    ) -> None:
        self._model_name = model_name
        self._weights = weights
        self._wnid_to_index = dict(wnid_to_index) if wnid_to_index is not None else None
        self._model: Any = None

    def _ensure_model(self) -> Any:
        if self._model is None:
            try:
                from torchvision import models as tv_models
            except ImportError as error:  # pragma: no cover - environment-dependent
                raise ImportError(
                    "ImagenetteClassifier requires torchvision. "
                    "Install it with: pip install torchvision"
                ) from error
            constructor = getattr(tv_models, self._model_name)
            loaded = constructor(weights=self._weights)
            loaded.eval()
            self._model = loaded
        return self._model

    def _index_for_wnid(self, wnid: str) -> int:
        if self._wnid_to_index is not None:
            if wnid not in self._wnid_to_index:
                raise KeyError(f"No ImageNet index mapping for wnid {wnid!r}.")
            return int(self._wnid_to_index[wnid])
        # Fall back to matching torchvision's category names (e.g.
        # "tench, Tinca tinca") by their leading class term.
        model = self._model
        categories = model.categories if hasattr(model, "categories") else []
        name = next(n for n, w in IMAGENETTE_WNIDS.items() if w == wnid)
        for index, category in enumerate(categories):
            first_term = str(category).split(",")[0].strip().lower()
            if first_term == name:
                return index
        raise KeyError(
            f"Could not map Imagenette class {name!r} (wnid {wnid}) onto "
            "torchvision's category list; pass an explicit wnid_to_index mapping."
        )

    def classify(self, images: Tensor | Sequence[Any], concept: str) -> Sequence[float]:
        wnid = IMAGENETTE_WNIDS.get(concept.lower())
        if wnid is None:
            raise KeyError(
                f"Concept {concept!r} is not one of the ten Imagenette classes; "
                "use a CLIP-based classifier for style/celebrity concepts."
            )
        model = self._ensure_model()
        index = self._index_for_wnid(wnid)
        batch = _resize(_normalize(_as_image_batch(images), _IMAGENET_MEAN, _IMAGENET_STD), 224)
        with torch.no_grad():
            logits = model(batch)
            probs = F.softmax(logits, dim=-1)
        return [float(row[index]) for row in probs]


def _clip_softmax_confidence(
    image_features: Tensor,
    text_features: Tensor,
    target_index: int,
    temperature: float = 100.0,
) -> list[float]:
    logits = temperature * image_features @ text_features.T
    probs = F.softmax(logits, dim=-1)
    return [float(row[target_index]) for row in probs]


class ClipZeroShotClassifier:
    """CLIP zero-shot classifier over per-concept prompt embeddings.

    Confidence for a concept is the softmax probability (over all registered
    concepts' averaged prompt embeddings) that the image matches the concept.
    Requires ``open_clip_torch``.
    """

    def __init__(
        self,
        concepts: Sequence[str],
        model_name: str = "ViT-B-32",
        pretrained: str = "openai",
        templates: Sequence[str] = (
            "a photo of a {}",
            "a photograph of a {}",
            "a rendering of a {}",
            "a close-up photo of a {}",
        ),
        device: Optional[str] = None,
    ) -> None:
        if not concepts:
            raise ValueError("ClipZeroShotClassifier needs at least one concept.")
        self._concepts = [c.lower() for c in concepts]
        self._model_name = model_name
        self._pretrained = pretrained
        self._templates = list(templates)
        self._device = device
        self._text_features: Optional[Tensor] = None

    def _ensure_features(self) -> tuple[Any, Tensor]:
        if self._text_features is None:
            try:
                import open_clip
            except ImportError as error:  # pragma: no cover - environment-dependent
                raise ImportError(
                    "ClipZeroShotClassifier requires open_clip_torch. "
                    "Install it with: pip install open_clip_torch"
                ) from error
            model, _, _ = open_clip.create_model_and_transforms(
                self._model_name, pretrained=self._pretrained
            )
            tokenizer = open_clip.get_tokenizer(self._model_name)
            model.eval()
            device = self._device or ("cuda" if torch.cuda.is_available() else "cpu")
            model = model.to(device)
            with torch.no_grad():
                embeddings = []
                for concept in self._concepts:
                    tokens = tokenizer([t.format(concept) for t in self._templates]).to(device)
                    text = model.encode_text(tokens)
                    embeddings.append(F.normalize(text, dim=-1).mean(dim=0))
                text_features = F.normalize(torch.stack(embeddings), dim=-1)
            self._text_features = text_features
            self._clip_model = model
            self._device_used = device
        return self._clip_model, self._text_features

    def classify(self, images: Tensor | Sequence[Any], concept: str) -> Sequence[float]:
        key = concept.lower()
        if key not in self._concepts:
            raise KeyError(
                f"Concept {concept!r} was not registered; registered: {self._concepts}."
            )
        model, text_features = self._ensure_features()
        try:
            import open_clip
        except ImportError:  # pragma: no cover - already imported above
            raise
        _, _, preprocess = open_clip.create_model_and_transforms(
            self._model_name, pretrained=self._pretrained
        )
        batch = _as_image_batch(images)
        # Apply CLIP normalization channel-wise; resize via F.interpolate to
        # avoid torchvision dependency.
        resized = _resize(batch, 224)
        normalized = _normalize(resized, _CLIP_MEAN, _CLIP_STD).to(self._device_used)
        with torch.no_grad():
            image_features = model.encode_image(normalized)
            image_features = F.normalize(image_features.float(), dim=-1)
        return _clip_softmax_confidence(
            image_features, text_features.to(image_features.dtype), self._concepts.index(key)
        )


class ClipStyleScorer:
    """CLIP-based style presence scorer.

    Scores how strongly images match style promptings of the concept against
    competing styles and photographic counter-prompts; confidence is the softmax
    mass of the target concept style. Requires ``open_clip_torch``.
    """

    DEFAULT_COMPETING_STYLES: Sequence[str] = (
        "Claude Monet",
        "Pablo Picasso",
        "Salvador Dali",
        "Rembrandt",
        "an impressionist oil painting",
        "a generic oil painting",
        "a watercolor painting",
    )

    def __init__(
        self,
        model_name: str = "ViT-B-32",
        pretrained: str = "openai",
        style_templates: Sequence[str] = (
            "a painting in the style of {}",
            "an artwork in the style of {}",
            "a picture that looks like it was painted by {}",
        ),
        counter_templates: Sequence[str] = (
            "a plain photograph",
            "a regular photo taken with a camera",
        ),
        competing_styles: Optional[Sequence[str]] = None,
        device: Optional[str] = None,
    ) -> None:
        self._model_name = model_name
        self._pretrained = pretrained
        self._style_templates = list(style_templates)
        self._counter_templates = list(counter_templates)
        if competing_styles is None:
            self._competing_styles = list(self.DEFAULT_COMPETING_STYLES)
        else:
            self._competing_styles = list(competing_styles)
        self._device = device
        self._cache: Dict[str, Tensor] = {}

    def _features_for(self, model: Any, tokenizer: Any, texts: Sequence[str]) -> Tensor:
        key = "||".join(texts)
        if key not in self._cache:
            tokens = tokenizer(list(texts)).to(self._device_used)
            with torch.no_grad():
                text = model.encode_text(tokens)
            self._cache[key] = F.normalize(text, dim=-1).mean(dim=0)
        return self._cache[key]

    def classify(self, images: Tensor | Sequence[Any], concept: str) -> Sequence[float]:
        try:
            import open_clip
        except ImportError as error:  # pragma: no cover - environment-dependent
            raise ImportError(
                "ClipStyleScorer requires open_clip_torch. "
                "Install it with: pip install open_clip_torch"
            ) from error
        model, _, preprocess = open_clip.create_model_and_transforms(
            self._model_name, pretrained=self._pretrained
        )
        tokenizer = open_clip.get_tokenizer(self._model_name)
        model.eval()
        device = self._device or ("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device)
        self._device_used = device

        # 1. Target style features
        target_texts = [t.format(concept.lower()) for t in self._style_templates]
        target_feature = self._features_for(model, tokenizer, target_texts)

        # 2. Competing styles features (excluding any that match the target concept)
        all_features = [target_feature]
        for comp in self._competing_styles:
            if comp.lower() == concept.lower():
                continue
            if comp.lower().startswith(("a ", "an ")):
                comp_texts = [comp, f"an artwork of {comp}"]
            else:
                comp_texts = [t.format(comp.lower()) for t in self._style_templates]
            all_features.append(self._features_for(model, tokenizer, comp_texts))

        # 3. Photographic counter-features
        counter_feature = self._features_for(model, tokenizer, self._counter_templates)
        all_features.append(counter_feature)

        text_features = F.normalize(torch.stack(all_features), dim=-1)

        batch = _resize(_normalize(_as_image_batch(images), _CLIP_MEAN, _CLIP_STD), 224).to(device)
        with torch.no_grad():
            image_features = model.encode_image(batch)
            image_features = F.normalize(image_features.float(), dim=-1)
        return _clip_softmax_confidence(image_features, text_features, target_index=0)


class ClipOpenSetStyleScorer(ClipStyleScorer):
    """Open-set style presence scorer using OpenCLIP ViT-L-14.

    Evaluates style presence against an open set of competing art styles
    and neutral photographic counter-prompts. Defaults to ViT-L-14 for high-capacity
    fine-grained artistic style discrimination.
    """

    def __init__(
        self,
        model_name: str = "ViT-L-14",
        pretrained: str = "openai",
        style_templates: Sequence[str] = (
            "a painting in the style of {}",
            "an artwork in the style of {}",
            "a picture that looks like it was painted by {}",
        ),
        counter_templates: Sequence[str] = (
            "a plain photograph",
            "a regular photo taken with a camera",
        ),
        competing_styles: Optional[Sequence[str]] = None,
        device: Optional[str] = None,
    ) -> None:
        super().__init__(
            model_name=model_name,
            pretrained=pretrained,
            style_templates=style_templates,
            counter_templates=counter_templates,
            competing_styles=competing_styles,
            device=device,
        )


class ClipMultiClassScorer(ClipZeroShotClassifier):
    """Multi-class CLIP scorer using OpenCLIP ViT-B-32 over target and neighbor classes.

    Returns softmax probability distribution over all registered classes.
    """

    def __init__(
        self,
        classes: Sequence[str],
        model_name: str = "ViT-B-32",
        pretrained: str = "openai",
        templates: Sequence[str] = (
            "a painting in the style of {}",
            "an artwork in the style of {}",
            "a rendering of {}",
            "a photo of {}",
        ),
        device: Optional[str] = None,
    ) -> None:
        super().__init__(
            concepts=classes,
            model_name=model_name,
            pretrained=pretrained,
            templates=templates,
            device=device,
        )

    def score_all_classes(self, images: Tensor | Sequence[Any]) -> Sequence[Dict[str, float]]:
        """Return dict of {class_name: probability} per image."""
        model, text_features = self._ensure_features()
        batch = _as_image_batch(images)
        resized = _resize(batch, 224)
        normalized = _normalize(resized, _CLIP_MEAN, _CLIP_STD).to(self._device_used)
        with torch.no_grad():
            image_features = model.encode_image(normalized)
            image_features = F.normalize(image_features.float(), dim=-1)
            logits = 100.0 * image_features @ text_features.to(image_features.dtype).T
            probs = F.softmax(logits, dim=-1)
        results = []
        for row in probs:
            results.append({cls: float(row[i]) for i, cls in enumerate(self._concepts)})
        return results


def specificity_gap(concept_scores: Sequence[float], neutral_scores: Sequence[float]) -> float:
    """Compute the specificity gap: S_concept - S_neutral.

    A high specificity gap on the base model indicates strong concept identification.
    After erasure, S_concept should drop close to S_neutral.
    """
    if not concept_scores:
        raise ValueError("concept_scores cannot be empty.")
    if not neutral_scores:
        raise ValueError("neutral_scores cannot be empty.")
    s_concept = sum(concept_scores) / len(concept_scores)
    s_neutral = sum(neutral_scores) / len(neutral_scores)
    return float(s_concept - s_neutral)


def check_neighbor_preservation(
    base_scores: Mapping[str, float],
    edited_scores: Mapping[str, float],
    max_margin: float = 0.05,
) -> tuple[bool, Dict[str, float]]:
    """Verify that neighbor concept accuracy / style presence stays within margin of base.

    Args:
        base_scores: Mapping from neighbor name to base model score.
        edited_scores: Mapping from neighbor name to edited model score.
        max_margin: Maximum allowed drop in score (default 0.05, i.e. 5 percentage points).

    Returns:
        (passed, deltas): passed is True if all neighbor drops are <= max_margin.
                          deltas maps neighbor name to score change (edited - base).
    """
    deltas: Dict[str, float] = {}
    passed = True
    for name, base_val in base_scores.items():
        if name not in edited_scores:
            raise KeyError(f"Neighbor {name!r} missing from edited_scores.")
        edited_val = edited_scores[name]
        delta = float(edited_val - base_val)
        deltas[name] = delta
        # Check if score dropped by more than max_margin
        if (base_val - edited_val) > max_margin:
            passed = False
    return passed, deltas


def compute_neighbor_damage(
    base_self_scores: Sequence[float],
    edited_self_scores: Sequence[float],
) -> float:
    """Compute mean degradation on neighbor artists: mean over artists of max(0, base - edited).

    If the edited model preserves or improves neighbor scores, damage is 0.0.
    If neighbor scores degrade, damage is positive and proportional to the drop.
    """
    if len(base_self_scores) != len(edited_self_scores):
        raise ValueError(
            f"Counts mismatch: base has {len(base_self_scores)} scores, edited has {len(edited_self_scores)}."
        )
    if not base_self_scores:
        raise ValueError("Score sequences cannot be empty.")

    losses = [max(0.0, float(b - e)) for b, e in zip(base_self_scores, edited_self_scores)]
    return float(sum(losses) / len(losses))

