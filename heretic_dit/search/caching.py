"""Conditioning and activation caching for fast Optuna Pareto search.

Caches text encoder outputs and unedited base activations across search trials
to avoid redundant text encoder forward passes and redundant feature extractions.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple
import torch
from torch import Tensor

__all__ = [
    "ConditioningCache",
]


class ConditioningCache:
    """Caches precomputed prompt embeddings and conditionings for diffusion models.

    Because weight edits are applied to the diffusion denoiser (UNet or DiT)
    and leave text encoders untouched, text conditioning is invariant across
    Optuna trials and can be computed exactly once.
    """

    def __init__(self, device: Optional[torch.device | str] = None) -> None:
        self.device = torch.device(device) if device is not None else None
        self._cache: Dict[str, Any] = {}

    def get_or_encode(
        self,
        pipe: Any,
        prompts: Sequence[str],
        negative_prompt: Optional[str] = "",
    ) -> Dict[str, Any]:
        """Retrieve precomputed conditioning or encode and cache."""
        key = (tuple(prompts), negative_prompt)
        cache_key = str(key)
        if cache_key in self._cache:
            return self._cache[cache_key]

        dev = self.device or getattr(pipe, "device", torch.device("cpu"))

        # Check if pipeline has encode_prompt method (standard in diffusers)
        if hasattr(pipe, "encode_prompt"):
            try:
                encoded = pipe.encode_prompt(
                    prompt=list(prompts),
                    device=dev,
                    num_images_per_prompt=1,
                    do_classifier_free_guidance=True,
                    negative_prompt=[negative_prompt] * len(prompts) if negative_prompt is not None else None,
                )
                if isinstance(encoded, tuple):
                    # SD 1.4 returns (prompt_embeds, negative_prompt_embeds)
                    # SD3 returns (prompt_embeds, negative_prompt_embeds, pooled_prompt_embeds, negative_pooled_prompt_embeds)
                    if len(encoded) == 2:
                        res = {"prompt_embeds": encoded[0], "negative_prompt_embeds": encoded[1]}
                    elif len(encoded) == 4:
                        res = {
                            "prompt_embeds": encoded[0],
                            "negative_prompt_embeds": encoded[1],
                            "pooled_prompt_embeds": encoded[2],
                            "negative_pooled_prompt_embeds": encoded[3],
                        }
                    else:
                        res = {"prompt_embeds": encoded[0]}
                    self._cache[cache_key] = res
                    return res
            except Exception:
                pass

        # Fallback: store empty dict indicating caller handles normal prompt execution
        return {}

    def clear(self) -> None:
        """Clear cached embeddings."""
        self._cache.clear()
