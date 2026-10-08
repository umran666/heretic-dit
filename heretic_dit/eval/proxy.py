"""Fast proxy metric for parameter edit verification without diffusion sampling.

Computes the relative output change:
    r(x) = ||(W* - W0) x||_2 / ||W0 x||_2
over the FULL 77-token inference embeddings (BOS, content words, EOS, ALL padding,
exactly as the pipeline encodes them, including the empty/unconditional "" prompt).

Token position groups:
- BOS: index 0
- content: indices 1 to K-1
- EOS: index K (first EOS token)
- padding: indices K+1 to 76

Gating criteria:
- neutral + unconditional median r < 0.01, p95 < 0.05
- concept content / EOS r clearly larger (e.g. median r > 2x neutral and >= 0.02)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import Tensor


@dataclass(frozen=True)
class TokenGroupStats:
    """Summary statistics for relative output change across a token position group."""

    median: float
    p95: float
    count: int

    def to_dict(self) -> Dict[str, Any]:
        return {"median": self.median, "p95": self.p95, "count": self.count}


@dataclass(frozen=True)
class PromptClassProxyReport:
    """Proxy report broken down by token position group for a class of prompts."""

    bos: TokenGroupStats
    content: TokenGroupStats
    eos: TokenGroupStats
    padding: TokenGroupStats

    def to_dict(self) -> Dict[str, Any]:
        return {
            "bos": self.bos.to_dict(),
            "content": self.content.to_dict(),
            "eos": self.eos.to_dict(),
            "padding": self.padding.to_dict(),
        }


@dataclass(frozen=True)
class ProxyEvaluationReport:
    """Full proxy evaluation report across concept, neutral, neighbor, and unconditional prompts."""

    concept: PromptClassProxyReport
    neutral: PromptClassProxyReport
    neighbor: PromptClassProxyReport
    unconditional: PromptClassProxyReport
    passed_gate: bool
    gate_reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "concept": self.concept.to_dict(),
            "neutral": self.neutral.to_dict(),
            "neighbor": self.neighbor.to_dict(),
            "unconditional": self.unconditional.to_dict(),
            "passed_gate": self.passed_gate,
            "gate_reason": self.gate_reason,
        }


def compute_token_r(delta_w: Tensor, w_0: Tensor, x: Tensor) -> Tensor:
    """Compute relative output change r(x) = ||delta_w x|| / ||w_0 x||.

    Args:
        delta_w: (out_dim, in_dim) weight modification.
        w_0: (out_dim, in_dim) base weight.
        x: (..., in_dim) token activation embedding(s).

    Returns:
        (...) tensor of relative changes.
    """
    # x: (N, in_dim)
    orig_shape = x.shape[:-1]
    in_dim = x.shape[-1]
    flat_x = x.reshape(-1, in_dim).float()
    w0_f = w_0.float().to(flat_x.device)
    dw_f = delta_w.float().to(flat_x.device)

    # Output deltas: (N, out_dim)
    dy = flat_x @ dw_f.T
    y0 = flat_x @ w0_f.T

    norm_dy = torch.norm(dy, p=2, dim=-1)
    norm_y0 = torch.norm(y0, p=2, dim=-1).clamp(min=1e-12)
    r = norm_dy / norm_y0
    return r.reshape(orig_shape)


def partition_token_positions(tokenizer: Any, prompt: str, max_length: Optional[int] = None) -> Dict[str, List[int]]:
    """Partition token positions into BOS, content, EOS, and padding groups.

    Args:
        tokenizer: PreTrainedTokenizer (e.g. CLIPTokenizer, T5Tokenizer).
        prompt: Text string.
        max_length: Optional sequence length (defaults to tokenizer.model_max_length capped at 120).

    Returns:
        Dict with keys "bos", "content", "eos", "padding" mapping to lists of integer indices.
    """
    if max_length is None:
        max_length = getattr(tokenizer, "model_max_length", 77)
        if max_length > 1000:
            max_length = 120
    encoded = tokenizer(
        prompt,
        padding="max_length",
        max_length=max_length,
        truncation=True,
        return_tensors="pt",
    )
    input_ids = encoded.input_ids[0].tolist()

    bos_id = getattr(tokenizer, "bos_token_id", None)
    eos_id = getattr(tokenizer, "eos_token_id", 49407)

    has_bos = (bos_id is not None) and (len(input_ids) > 0 and input_ids[0] == bos_id)

    # Find the index of the first EOS token
    eos_idx = None
    start_search = 1 if has_bos else 0
    for idx in range(start_search, len(input_ids)):
        if input_ids[idx] == eos_id:
            eos_idx = idx
            break

    if eos_idx is None:
        eos_idx = len(input_ids) - 1

    if has_bos:
        bos_indices = [0]
        content_indices = list(range(1, eos_idx))
    else:
        bos_indices = []
        content_indices = list(range(0, eos_idx))

    eos_indices = [eos_idx] if eos_idx < len(input_ids) else []
    padding_indices = list(range(eos_idx + 1, len(input_ids)))

    return {
        "bos": bos_indices,
        "content": content_indices,
        "eos": eos_indices,
        "padding": padding_indices,
    }


def summarize_group(r_values: Sequence[float]) -> TokenGroupStats:
    """Summarize list of r values into median, p95, and count."""
    if not r_values:
        return TokenGroupStats(median=0.0, p95=0.0, count=0)
    arr = np.array(r_values, dtype=np.float64)
    return TokenGroupStats(
        median=float(np.median(arr)),
        p95=float(np.percentile(arr, 95)),
        count=len(arr),
    )


def evaluate_prompt_class_proxy(
    embeddings: Tensor,
    prompt_partitions: Sequence[Dict[str, List[int]]],
    site_edits: Sequence[Tuple[Tensor, Tensor]],
) -> PromptClassProxyReport:
    """Compute token-group proxy stats for a batch of prompt embeddings across edited sites.

    Args:
        embeddings: (P, 77, in_dim) tensor of encoded text prompts.
        prompt_partitions: List of P partition dicts from partition_token_positions.
        site_edits: List of (w_orig, delta_w) pairs for edited sites.

    Returns:
        PromptClassProxyReport with bos, content, eos, padding stats.
    """
    p_count = embeddings.shape[0]
    group_r_lists: Dict[str, List[float]] = {
        "bos": [],
        "content": [],
        "eos": [],
        "padding": [],
    }

    for p_idx in range(p_count):
        emb = embeddings[p_idx]  # (77, in_dim)
        part = prompt_partitions[p_idx]

        # Accumulate r across all edited sites (mean across sites)
        site_r_tensors: List[Tensor] = []
        for w_0, dw in site_edits:
            r_tensor = compute_token_r(dw, w_0, emb)  # (77,)
            site_r_tensors.append(r_tensor)

        if site_r_tensors:
            mean_r = torch.stack(site_r_tensors, dim=0).mean(dim=0).cpu().tolist()
        else:
            mean_r = [0.0] * 77

        for group in ("bos", "content", "eos", "padding"):
            for idx in part[group]:
                group_r_lists[group].append(mean_r[idx])

    return PromptClassProxyReport(
        bos=summarize_group(group_r_lists["bos"]),
        content=summarize_group(group_r_lists["content"]),
        eos=summarize_group(group_r_lists["eos"]),
        padding=summarize_group(group_r_lists["padding"]),
    )


def gate_proxy_report(
    concept_rep: PromptClassProxyReport,
    neutral_rep: PromptClassProxyReport,
    uncond_rep: PromptClassProxyReport,
    max_neutral_median: float = 0.01,
    max_neutral_p95: float = 0.05,
    max_uncond_median: float = 0.01,
    max_uncond_p95: float = 0.05,
    min_concept_signal: float = 0.02,
) -> Tuple[bool, str]:
    """Check whether candidate edit passes the fast proxy gate.

    Gate requirements:
    1. Neutral content + padding median r < 0.01, p95 < 0.05.
    2. Unconditional padding median r < 0.01, p95 < 0.05.
    3. Concept content or EOS r is clearly larger than neutral (>= min_concept_signal and > 2x neutral).
    """
    reasons = []

    # Check neutral
    if neutral_rep.content.median >= max_neutral_median:
        reasons.append(f"neutral content median {neutral_rep.content.median:.4f} >= {max_neutral_median}")
    if neutral_rep.content.p95 >= max_neutral_p95:
        reasons.append(f"neutral content p95 {neutral_rep.content.p95:.4f} >= {max_neutral_p95}")
    if neutral_rep.padding.median >= max_neutral_median:
        reasons.append(f"neutral padding median {neutral_rep.padding.median:.4f} >= {max_neutral_median}")
    if neutral_rep.padding.p95 >= max_neutral_p95:
        reasons.append(f"neutral padding p95 {neutral_rep.padding.p95:.4f} >= {max_neutral_p95}")

    # Check unconditional
    if uncond_rep.padding.median >= max_uncond_median:
        reasons.append(f"uncond padding median {uncond_rep.padding.median:.4f} >= {max_uncond_median}")
    if uncond_rep.padding.p95 >= max_uncond_p95:
        reasons.append(f"uncond padding p95 {uncond_rep.padding.p95:.4f} >= {max_uncond_p95}")

    # Check concept signal
    concept_signal = max(concept_rep.content.median, concept_rep.eos.median)
    neutral_signal = max(neutral_rep.content.median, neutral_rep.eos.median, 1e-4)

    if concept_signal < min_concept_signal:
        reasons.append(f"concept signal {concept_signal:.4f} < {min_concept_signal}")
    if concept_signal < 2.0 * neutral_signal:
        reasons.append(f"concept signal {concept_signal:.4f} < 2x neutral ({neutral_signal:.4f})")

    passed = len(reasons) == 0
    return passed, "; ".join(reasons) if not passed else "OK"
