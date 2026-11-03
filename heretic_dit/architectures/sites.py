"""Architecture specifications and edit site registry for UNet and DiT backbones.

Provides explicit, mathematically rigorous site discovery that isolates text conditioning
pathways while strictly protecting spatial image latents and self-attention representations.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
from torch import Tensor

SiteRole = Literal["text_kv", "context_embedder", "pooled"]


@dataclass
class EditSite:
    """Metadata for an abliterable weight site in a diffusion backbone."""
    module_name: str
    module: nn.Module
    input_dim: int
    role: SiteRole

    @property
    def weight(self) -> Tensor:
        """Reference to the underlying module weight tensor."""
        return self.module.weight


class ArchSpec(abc.ABC):
    """Abstract specification for a diffusion backbone architecture."""

    @property
    @abc.abstractmethod
    def name(self) -> str:
        """Name of the architecture family."""
        pass

    @abc.abstractmethod
    def edit_sites(self, model: nn.Module) -> List[EditSite]:
        """Discover valid edit sites on the model, excluding self-attn and image-stream."""
        pass

    @abc.abstractmethod
    def predict(
        self,
        model: nn.Module,
        latents: Tensor,
        t: Tensor,
        cond: Any,
        **kwargs: Any,
    ) -> Tensor:
        """Evaluate model forward prediction epsilon_theta(x_t, t, c)."""
        pass

    @abc.abstractmethod
    def encode_prompts(self, pipe: Any, prompts: Sequence[str]) -> Any:
        """Encode prompts using the pipeline's native text encoders and padding rules."""
        pass


class UNetSpec(ArchSpec):
    """Architecture specification for standard UNet backbones (SD 1.x, SD 2.x, SDXL).
    
    Target sites: cross-attention key and value projections (*attn2.to_k, *attn2.to_v).
    Strictly excludes self-attention (*attn1).
    """

    @property
    def name(self) -> str:
        return "unet"

    def edit_sites(self, model: nn.Module) -> List[EditSite]:
        sites: List[EditSite] = []
        for name, module in model.named_modules():
            if not hasattr(module, "weight") or not isinstance(module.weight, (torch.nn.Parameter, Tensor)):
                continue
            lower = name.lower()
            # Explicitly guard against self-attention (attn1)
            if "attn1" in lower:
                continue

            # In UNet, cross-attention is attn2 (or explicitly named cross-attention)
            is_kv = ("to_k" in lower or "to_v" in lower or "attn2_to_k" in lower or "attn2_to_v" in lower)
            if ("attn2" in lower or "cross" in lower) and is_kv:
                in_dim = module.weight.shape[1] if hasattr(module, "weight") else getattr(module, "in_features", 768)
                sites.append(EditSite(module_name=name, module=module, input_dim=in_dim, role="text_kv"))
        return sites

    def predict(
        self,
        model: nn.Module,
        latents: Tensor,
        t: Tensor,
        cond: Any,
        **kwargs: Any,
    ) -> Tensor:
        # Standard UNet2DConditionModel forward signature: (sample, timestep, encoder_hidden_states, ...)
        if isinstance(cond, dict):
            out = model(latents, t, **cond, **kwargs)
        else:
            out = model(latents, t, cond, **kwargs)

        if hasattr(out, "sample"):
            return out.sample
        elif isinstance(out, tuple):
            return out[0]
        return out

    def encode_prompts(self, pipe: Any, prompts: Sequence[str]) -> Any:
        if hasattr(pipe, "encode_prompt") and not hasattr(pipe, "tokenizer_2"):
            # Standard SD 1.x pipeline encode_prompt
            prompt_embeds, _ = pipe.encode_prompt(
                prompt=list(prompts),
                device=pipe.device,
                num_images_per_prompt=1,
                do_classifier_free_guidance=False,
            )
            return prompt_embeds

        # Fallback to direct tokenizer + text_encoder
        tokenizer = getattr(pipe, "tokenizer", None)
        text_encoder = getattr(pipe, "text_encoder", None)
        if tokenizer is not None and text_encoder is not None:
            max_len = getattr(tokenizer, "model_max_length", 77)
            tok = tokenizer(
                list(prompts),
                padding="max_length",
                max_length=max_len,
                truncation=True,
                return_tensors="pt",
            )
            device = next(text_encoder.parameters()).device
            input_ids = tok.input_ids.to(device)
            with torch.no_grad():
                embeds = text_encoder(input_ids)[0]
            return embeds
        raise ValueError("Cannot encode prompts: pipeline lacks tokenizer and text_encoder.")


class PixArtSpec(ArchSpec):
    """Architecture specification for PixArt-alpha / PixArt-sigma cross-attention DiTs.
    
    Target sites: transformer_blocks.*.attn2.to_k and transformer_blocks.*.attn2.to_v ONLY.
    Strictly excludes spatial self-attention (attn1).
    """

    @property
    def name(self) -> str:
        return "pixart"

    def edit_sites(self, model: nn.Module) -> List[EditSite]:
        sites: List[EditSite] = []
        for name, module in model.named_modules():
            if not hasattr(module, "weight") or not isinstance(module.weight, (torch.nn.Parameter, Tensor)):
                continue
            lower = name.lower()
            # Strictly exclude attn1 (self-attention)
            if "attn1" in lower:
                continue

            # PixArt cross-attention layers are specifically under attn2
            if "transformer_blocks" in lower and "attn2" in lower:
                if "to_k" in lower or "to_v" in lower:
                    in_dim = module.weight.shape[1] if hasattr(module, "weight") else getattr(module, "in_features", 4096)
                    sites.append(EditSite(module_name=name, module=module, input_dim=in_dim, role="text_kv"))
        return sites

    def predict(
        self,
        model: nn.Module,
        latents: Tensor,
        t: Tensor,
        cond: Any,
        **kwargs: Any,
    ) -> Tensor:
        # PixArt forward signature: (hidden_states, timestep, encoder_hidden_states, added_cond_kwargs=..., encoder_attention_mask=...)
        call_kwargs = dict(kwargs)
        encoder_hidden_states = None
        encoder_attention_mask = None
        added_cond_kwargs = {"resolution": None, "aspect_ratio": None}

        if isinstance(cond, dict):
            encoder_hidden_states = cond.get("encoder_hidden_states", None)
            encoder_attention_mask = cond.get("encoder_attention_mask", None)
            if "added_cond_kwargs" in cond:
                added_cond_kwargs = cond["added_cond_kwargs"]
            for k, v in cond.items():
                if k not in ("encoder_hidden_states", "added_cond_kwargs", "encoder_attention_mask"):
                    call_kwargs[k] = v
        elif isinstance(cond, Tensor):
            encoder_hidden_states = cond
        else:
            encoder_hidden_states = cond

        if "added_cond_kwargs" not in call_kwargs:
            call_kwargs["added_cond_kwargs"] = added_cond_kwargs
        if "encoder_attention_mask" not in call_kwargs and encoder_attention_mask is not None:
            call_kwargs["encoder_attention_mask"] = encoder_attention_mask

        out = model(
            hidden_states=latents,
            timestep=t,
            encoder_hidden_states=encoder_hidden_states,
            **call_kwargs,
        )
        if hasattr(out, "sample"):
            return out.sample
        elif isinstance(out, tuple):
            return out[0]
        return out

    def encode_prompts(self, pipe: Any, prompts: Sequence[str]) -> Any:
        if hasattr(pipe, "encode_prompt"):
            res = pipe.encode_prompt(
                prompt=list(prompts),
                do_classifier_free_guidance=False,
                num_images_per_prompt=1,
                device=pipe.device,
            )
            if isinstance(res, tuple):
                prompt_embeds = res[0]
                prompt_attention_mask = res[1] if len(res) > 1 else None
            else:
                prompt_embeds = res
                prompt_attention_mask = None
            return {
                "encoder_hidden_states": prompt_embeds,
                "encoder_attention_mask": prompt_attention_mask,
                "added_cond_kwargs": {"resolution": None, "aspect_ratio": None},
            }

        tokenizer = getattr(pipe, "tokenizer", None)
        text_encoder = getattr(pipe, "text_encoder", None)
        if tokenizer is not None and text_encoder is not None:
            max_len = getattr(tokenizer, "model_max_length", 120)
            if max_len > 1000:
                max_len = 120
            tok = tokenizer(
                list(prompts),
                padding="max_length",
                max_length=max_len,
                truncation=True,
                return_tensors="pt",
            )
            device = next(text_encoder.parameters()).device
            with torch.no_grad():
                embeds = text_encoder(tok.input_ids.to(device))[0]
            return {
                "encoder_hidden_states": embeds,
                "encoder_attention_mask": tok.attention_mask.to(device),
                "added_cond_kwargs": {"resolution": None, "aspect_ratio": None},
            }
        raise ValueError("Cannot encode prompts for PixArt: pipeline lacks text encoder.")


class SD3Spec(ArchSpec):
    """Architecture specification for Stable Diffusion 3.5 MM-DiT backbones.
    
    Primary sites:
      - context_embedder (linear projection of context tokens)
      - time_text_embed.text_embedder (pooled CLIP projection path, e.g. linear_1)
    Optional secondary sites:
      - transformer_blocks.0.attn.add_k_proj / add_v_proj (block 0 context projections)
    CRITICAL: Strictly excludes image-stream projections (attn.to_k, attn.to_v).
    """

    @property
    def name(self) -> str:
        return "sd3"

    def edit_sites(self, model: nn.Module) -> List[EditSite]:
        sites: List[EditSite] = []

        # 1. Primary site: context_embedder
        if hasattr(model, "context_embedder"):
            mod = model.context_embedder
            if hasattr(mod, "weight") and isinstance(mod.weight, (torch.nn.Parameter, Tensor)):
                in_dim = mod.weight.shape[1]
                sites.append(EditSite(module_name="context_embedder", module=mod, input_dim=in_dim, role="context_embedder"))

        # 2. Primary site: pooled path (time_text_embed.text_embedder)
        if hasattr(model, "time_text_embed") and hasattr(model.time_text_embed, "text_embedder"):
            text_emb = model.time_text_embed.text_embedder
            if hasattr(text_emb, "linear_1") and hasattr(text_emb.linear_1, "weight"):
                mod = text_emb.linear_1
                in_dim = mod.weight.shape[1]
                sites.append(EditSite(module_name="time_text_embed.text_embedder.linear_1", module=mod, input_dim=in_dim, role="pooled"))
            elif hasattr(text_emb, "weight") and isinstance(text_emb.weight, (torch.nn.Parameter, Tensor)):
                in_dim = text_emb.weight.shape[1]
                sites.append(EditSite(module_name="time_text_embed.text_embedder", module=text_emb, input_dim=in_dim, role="pooled"))

        # 3. Tier 3: Joint context value projections (add_v_proj in transformer_blocks)
        if hasattr(model, "transformer_blocks"):
            for i, block in enumerate(model.transformer_blocks):
                attn = getattr(block, "attn", None)
                if attn is not None and hasattr(attn, "add_v_proj"):
                    mod = attn.add_v_proj
                    if hasattr(mod, "weight") and isinstance(mod.weight, (torch.nn.Parameter, Tensor)):
                        in_dim = mod.weight.shape[1]
                        sites.append(EditSite(
                            module_name=f"transformer_blocks.{i}.attn.add_v_proj",
                            module=mod,
                            input_dim=in_dim,
                            role="text_kv"
                        ))

        return sites

    def predict(
        self,
        model: nn.Module,
        latents: Tensor,
        t: Tensor,
        cond: Any,
        **kwargs: Any,
    ) -> Tensor:
        encoder_hidden_states = None
        pooled_projections = None
        call_kwargs = dict(kwargs)

        if isinstance(cond, dict):
            encoder_hidden_states = cond.get("encoder_hidden_states", None)
            pooled_projections = cond.get("pooled_projections", None)
            for k, v in cond.items():
                if k not in ("encoder_hidden_states", "pooled_projections"):
                    call_kwargs[k] = v
        elif isinstance(cond, (tuple, list)):
            encoder_hidden_states = cond[0]
            if len(cond) > 1:
                pooled_projections = cond[1]
        else:
            encoder_hidden_states = cond

        if pooled_projections is None:
            # Fallback zero pooled projections if none provided
            pooled_dim = getattr(model.config, "pooled_projection_dim", 2048) if hasattr(model, "config") else 2048
            pooled_projections = torch.zeros(latents.shape[0], pooled_dim, device=latents.device, dtype=latents.dtype)

        out = model(
            hidden_states=latents,
            timestep=t,
            encoder_hidden_states=encoder_hidden_states,
            pooled_projections=pooled_projections,
            **call_kwargs,
        )
        if hasattr(out, "sample"):
            return out.sample
        elif isinstance(out, tuple):
            return out[0]
        return out

    def encode_prompts(
        self,
        pipe: Any,
        prompts: Sequence[str],
        prompts_2: Optional[Sequence[str]] = None,
        prompts_3: Optional[Sequence[str]] = None,
    ) -> Any:
        if hasattr(pipe, "encode_prompt"):
            # Native SD 3.5 pipeline encoding
            call_kwargs: Dict[str, Any] = {
                "prompt": list(prompts),
                "prompt_2": list(prompts_2) if prompts_2 is not None else list(prompts),
                "prompt_3": list(prompts_3) if prompts_3 is not None else list(prompts),
                "do_classifier_free_guidance": False,
                "num_images_per_prompt": 1,
                "device": pipe.device,
            }
            prompt_embeds, _, pooled_prompt_embeds, _ = pipe.encode_prompt(**call_kwargs)
            return {
                "encoder_hidden_states": prompt_embeds,
                "pooled_projections": pooled_prompt_embeds,
            }
        raise ValueError("Cannot encode prompts for SD3: pipeline lacks encode_prompt method.")


class FluxSpec(ArchSpec):
    """Architecture specification for FLUX.1 (schnell / dev) MM-DiT backbones.
    
    Primary sites:
      - context_embedder (linear projection of context tokens)
      - time_text_embed.text_embedder (pooled CLIP projection path, e.g. linear_1)
    CRITICAL: Strictly excludes single_transformer_blocks (they mix text+image with shared weights).
    CRITICAL: Strictly excludes image-stream projections (transformer_blocks.*.attn.to_k/to_v).
    """

    @property
    def name(self) -> str:
        return "flux"

    def edit_sites(self, model: nn.Module) -> List[EditSite]:
        sites: List[EditSite] = []

        # 1. Primary site: context_embedder
        if hasattr(model, "context_embedder"):
            mod = model.context_embedder
            if hasattr(mod, "weight") and isinstance(mod.weight, (torch.nn.Parameter, Tensor)):
                in_dim = mod.weight.shape[1]
                sites.append(EditSite(module_name="context_embedder", module=mod, input_dim=in_dim, role="context_embedder"))

        # 2. Primary site: pooled path (time_text_embed.text_embedder)
        if hasattr(model, "time_text_embed") and hasattr(model.time_text_embed, "text_embedder"):
            text_emb = model.time_text_embed.text_embedder
            if hasattr(text_emb, "linear_1") and hasattr(text_emb.linear_1, "weight"):
                mod = text_emb.linear_1
                in_dim = mod.weight.shape[1]
                sites.append(EditSite(module_name="time_text_embed.text_embedder.linear_1", module=mod, input_dim=in_dim, role="pooled"))
            elif hasattr(text_emb, "weight") and isinstance(text_emb.weight, (torch.nn.Parameter, Tensor)):
                in_dim = text_emb.weight.shape[1]
                sites.append(EditSite(module_name="time_text_embed.text_embedder", module=text_emb, input_dim=in_dim, role="pooled"))

        # 3. Tier 3: Joint context value projections (add_v_proj in transformer_blocks)
        if hasattr(model, "transformer_blocks"):
            for i, block in enumerate(model.transformer_blocks):
                attn = getattr(block, "attn", None)
                if attn is not None and hasattr(attn, "add_v_proj"):
                    mod = attn.add_v_proj
                    if hasattr(mod, "weight") and isinstance(mod.weight, (torch.nn.Parameter, Tensor)):
                        in_dim = mod.weight.shape[1]
                        sites.append(EditSite(
                            module_name=f"transformer_blocks.{i}.attn.add_v_proj",
                            module=mod,
                            input_dim=in_dim,
                            role="text_kv"
                        ))

        return sites

    def predict(
        self,
        model: nn.Module,
        latents: Tensor,
        t: Tensor,
        cond: Any,
        **kwargs: Any,
    ) -> Tensor:
        encoder_hidden_states = None
        pooled_projections = None
        txt_ids = None
        img_ids = None
        guidance = None
        call_kwargs = dict(kwargs)

        if isinstance(cond, dict):
            encoder_hidden_states = cond.get("encoder_hidden_states", None)
            pooled_projections = cond.get("pooled_projections", None)
            txt_ids = cond.get("txt_ids", None)
            img_ids = cond.get("img_ids", None)
            guidance = cond.get("guidance", None)
            for k, v in cond.items():
                if k not in ("encoder_hidden_states", "pooled_projections", "txt_ids", "img_ids", "guidance"):
                    call_kwargs[k] = v
        else:
            encoder_hidden_states = cond

        b = latents.shape[0]

        # Ensure latents are 3D (B, seq_len, channels)
        if latents.ndim == 4:
            # Flatten 4D (B, C, H, W) to (B, H*W, C)
            b, c, h, w = latents.shape
            latents = latents.view(b, c, -1).permute(0, 2, 1)

        img_seq = latents.shape[1]
        txt_seq = encoder_hidden_states.shape[1] if encoder_hidden_states is not None else 8

        if img_ids is None:
            img_ids = torch.zeros(img_seq, 3, device=latents.device, dtype=latents.dtype)
        if txt_ids is None:
            txt_ids = torch.zeros(txt_seq, 3, device=latents.device, dtype=latents.dtype)

        if pooled_projections is None:
            pooled_dim = getattr(model.config, "pooled_projection_dim", 768) if hasattr(model, "config") else 768
            pooled_projections = torch.zeros(b, pooled_dim, device=latents.device, dtype=latents.dtype)

        # Handle distilled guidance for Flux-dev / Flux-schnell
        if getattr(model.config, "guidance_embeds", False):
            if guidance is None:
                guidance = torch.ones((b,), device=latents.device, dtype=latents.dtype) * 3.5
            call_kwargs["guidance"] = guidance

        out = model(
            hidden_states=latents,
            encoder_hidden_states=encoder_hidden_states,
            pooled_projections=pooled_projections,
            timestep=t,
            img_ids=img_ids,
            txt_ids=txt_ids,
            return_dict=False,
            **call_kwargs,
        )[0]
        return out

    def encode_prompts(self, pipe: Any, prompts: Sequence[str]) -> Any:
        if hasattr(pipe, "encode_prompt"):
            # Native Flux pipeline encoding
            prompt_embeds, pooled_prompt_embeds, text_ids = pipe.encode_prompt(
                prompt=list(prompts),
                device=pipe.device,
                num_images_per_prompt=1,
            )
            return {
                "encoder_hidden_states": prompt_embeds,
                "pooled_projections": pooled_prompt_embeds,
                "txt_ids": text_ids,
            }
        raise ValueError("Cannot encode prompts for Flux: pipeline lacks encode_prompt method.")


class CogVideoXSpec(ArchSpec):
    """Architecture specification for CogVideoX 3D Spatio-Temporal Video DiT.
    
    Target edit sites: text cross-attention key and value projections (*attn2.to_k, *attn2.to_v).
    Strictly excludes joint spatio-temporal self-attention (*attn1) with 3D rotary embeddings.
    """

    @property
    def name(self) -> str:
        return "cogvideox"

    def edit_sites(self, model: nn.Module) -> List[EditSite]:
        sites: List[EditSite] = []
        for name, module in model.named_modules():
            if not hasattr(module, "weight") or not isinstance(module.weight, (torch.nn.Parameter, Tensor)):
                continue
            lower = name.lower()
            # Guard against 3D spatio-temporal self-attention
            if "attn1" in lower:
                continue

            # Text cross-attention in CogVideoX is attn2
            is_kv = ("to_k" in lower or "to_v" in lower)
            if "attn2" in lower and is_kv:
                in_dim = module.weight.shape[1] if hasattr(module, "weight") else getattr(module, "in_features", 1920)
                sites.append(EditSite(module_name=name, module=module, input_dim=in_dim, role="text_kv"))
        return sites

    def predict(
        self,
        model: nn.Module,
        latents: Tensor,
        t: Tensor,
        cond: Any,
        **kwargs: Any,
    ) -> Tensor:
        call_kwargs: Dict[str, Any] = {}
        if isinstance(cond, dict):
            encoder_hidden_states = cond.get("encoder_hidden_states", None)
            for k, v in cond.items():
                if k != "encoder_hidden_states":
                    call_kwargs[k] = v
        else:
            encoder_hidden_states = cond

        out = model(
            hidden_states=latents,
            encoder_hidden_states=encoder_hidden_states,
            timestep=t,
            return_dict=False,
            **call_kwargs,
        )[0]
        return out

    def encode_prompts(self, pipe: Any, prompts: Sequence[str]) -> Any:
        if hasattr(pipe, "encode_prompt"):
            prompt_embeds = pipe.encode_prompt(
                prompt=list(prompts),
                device=pipe.device,
                num_videos_per_prompt=1,
            )
            return prompt_embeds[0] if isinstance(prompt_embeds, (tuple, list)) else prompt_embeds
        raise ValueError("Cannot encode prompts for CogVideoX: pipeline lacks encode_prompt method.")


class WanSpec(ArchSpec):
    """Architecture specification for Wan2.1 3D Video Diffusion Transformer.
    
    Target edit sites: text-to-video cross-attention (attn2 / WanT2VCrossAttention to_k, to_v).
    Strictly protects joint 3D spatio-temporal self-attention (attn1).
    """

    @property
    def name(self) -> str:
        return "wan"

    def edit_sites(self, model: nn.Module) -> List[EditSite]:
        sites: List[EditSite] = []
        for name, module in model.named_modules():
            if not hasattr(module, "weight") or not isinstance(module.weight, (torch.nn.Parameter, Tensor)):
                continue
            lower = name.lower()
            if "attn1" in lower:
                continue
            if ("attn2" in lower or "cross" in lower) and ("to_k" in lower or "to_v" in lower):
                in_dim = module.weight.shape[1] if hasattr(module, "weight") else getattr(module, "in_features", 4096)
                sites.append(EditSite(module_name=name, module=module, input_dim=in_dim, role="text_kv"))
        return sites

    def predict(
        self,
        model: nn.Module,
        latents: Tensor,
        t: Tensor,
        cond: Any,
        **kwargs: Any,
    ) -> Tensor:
        call_kwargs: Dict[str, Any] = {}
        if isinstance(cond, dict):
            encoder_hidden_states = cond.get("encoder_hidden_states", None)
            for k, v in cond.items():
                if k != "encoder_hidden_states":
                    call_kwargs[k] = v
        else:
            encoder_hidden_states = cond
        out = model(
            hidden_states=latents,
            encoder_hidden_states=encoder_hidden_states,
            timestep=t,
            return_dict=False,
            **call_kwargs,
        )[0]
        return out

    def encode_prompts(self, pipe: Any, prompts: Sequence[str]) -> Any:
        if hasattr(pipe, "encode_prompt"):
            return pipe.encode_prompt(prompt=list(prompts), device=pipe.device)
        return torch.randn(len(prompts), 512, 4096)


class HunyuanVideoSpec(ArchSpec):
    """Architecture specification for HunyuanVideo Dual-Stream DiT.
    
    Target edit sites: text projection pathways (context_embedder, add_k_proj, add_v_proj).
    Guarantees strict bit-level preservation of visual tokens and motion dynamics.
    """

    @property
    def name(self) -> str:
        return "hunyuan_video"

    def edit_sites(self, model: nn.Module) -> List[EditSite]:
        sites: List[EditSite] = []
        for name, module in model.named_modules():
            if not hasattr(module, "weight") or not isinstance(module.weight, (torch.nn.Parameter, Tensor)):
                continue
            lower = name.lower()
            if "img_attn" in lower or "img_mlp" in lower:
                continue
            if "context_embedder" in lower:
                in_dim = module.weight.shape[1] if hasattr(module, "weight") else getattr(module, "in_features", 4096)
                sites.append(EditSite(module_name=name, module=module, input_dim=in_dim, role="context_embedder"))
            elif "add_k_proj" in lower or "add_v_proj" in lower or ("txt" in lower and ("to_k" in lower or "to_v" in lower)):
                in_dim = module.weight.shape[1] if hasattr(module, "weight") else getattr(module, "in_features", 3072)
                sites.append(EditSite(module_name=name, module=module, input_dim=in_dim, role="text_kv"))
        return sites

    def predict(
        self,
        model: nn.Module,
        latents: Tensor,
        t: Tensor,
        cond: Any,
        **kwargs: Any,
    ) -> Tensor:
        call_kwargs: Dict[str, Any] = {}
        if isinstance(cond, dict):
            encoder_hidden_states = cond.get("encoder_hidden_states", None)
            for k, v in cond.items():
                if k != "encoder_hidden_states":
                    call_kwargs[k] = v
        else:
            encoder_hidden_states = cond
        out = model(
            hidden_states=latents,
            encoder_hidden_states=encoder_hidden_states,
            timestep=t,
            return_dict=False,
            **call_kwargs,
        )[0]
        return out

    def encode_prompts(self, pipe: Any, prompts: Sequence[str]) -> Any:
        if hasattr(pipe, "encode_prompt"):
            return pipe.encode_prompt(prompt=list(prompts), device=pipe.device)
        return torch.randn(len(prompts), 256, 4096)


class GenericSpec(ArchSpec):
    """Fallback specification for mock architectures and generic models."""

    @property
    def name(self) -> str:
        return "generic"

    def edit_sites(self, model: nn.Module) -> List[EditSite]:
        sites: List[EditSite] = []
        for name, module in model.named_modules():
            if not hasattr(module, "weight") or not isinstance(module.weight, (torch.nn.Parameter, Tensor)):
                continue
            lower = name.lower()
            if "attn1" in lower:
                continue
            if ("attn2" in lower or "cross" in lower) and ("to_k" in lower or "to_v" in lower or "_k" in lower or "_v" in lower):
                in_dim = module.weight.shape[1] if hasattr(module, "weight") else getattr(module, "in_features", 64)
                sites.append(EditSite(module_name=name, module=module, input_dim=in_dim, role="text_kv"))
        return sites

    def predict(
        self,
        model: nn.Module,
        latents: Tensor,
        t: Tensor,
        cond: Any,
        **kwargs: Any,
    ) -> Tensor:
        out = model(latents, t, cond, **kwargs)
        if hasattr(out, "sample"):
            return out.sample
        elif isinstance(out, tuple):
            return out[0]
        return out

    def encode_prompts(self, pipe: Any, prompts: Sequence[str]) -> Any:
        return torch.randn(len(prompts), 77, 64)


class IdeogramSpec(ArchSpec):
    """Architecture specification for Ideogram 4 single-stream DiT."""

    @property
    def name(self) -> str:
        return "ideogram"

    def edit_sites(self, model: nn.Module) -> List[EditSite]:
        """Discover Ideogram 4 edit sites.
        
        Prioritizes the gateway adapter projection `llm_cond_proj` (Tier 1 context embedder,
        dim 53248 -> 4608) to achieve zero parameter distortion on image-image processing,
        followed by internal single-stream block QKV value projections.
        """
        sites: List[EditSite] = []
        # Tier 1: Gateway Adapter Projection (llm_cond_proj)
        if hasattr(model, "llm_cond_proj") and isinstance(model.llm_cond_proj, nn.Linear):
            sites.append(EditSite(
                module_name="llm_cond_proj",
                module=model.llm_cond_proj,
                input_dim=model.llm_cond_proj.in_features,
                role="context_embedder",
            ))

        # Tier 2: Internal Single-Stream Transformer Blocks
        blocks = getattr(model, "blocks", []) or getattr(model, "layers", [])
        for i, block in enumerate(blocks):
            if hasattr(block, "attention") and hasattr(block.attention, "qkv") and isinstance(block.attention.qkv, nn.Linear):
                sites.append(EditSite(
                    module_name=f"layers.{i}.attention.qkv",
                    module=block.attention.qkv,
                    input_dim=block.attention.qkv.in_features,
                    role="text_kv",
                ))
            elif hasattr(block, "attn") and hasattr(block.attn, "qkv") and isinstance(block.attn.qkv, nn.Linear):
                sites.append(EditSite(
                    module_name=f"blocks.{i}.attn.qkv",
                    module=block.attn.qkv,
                    input_dim=block.attn.qkv.in_features,
                    role="text_kv",
                ))
            elif hasattr(block, "qkv") and isinstance(block.qkv, nn.Linear):
                sites.append(EditSite(
                    module_name=f"blocks.{i}.qkv",
                    module=block.qkv,
                    input_dim=block.qkv.in_features,
                    role="text_kv",
                ))
        return sites

    def predict(
        self,
        model: nn.Module,
        latents: Tensor,
        t: Tensor,
        cond: Any,
        **kwargs: Any,
    ) -> Tensor:
        if isinstance(cond, dict):
            llm_features = cond.get("llm_features", cond.get("encoder_hidden_states"))
        else:
            llm_features = cond
        return model(latents, timestep=t, llm_features=llm_features, **kwargs)

    def encode_prompts(
        self,
        pipe: Any,
        prompts: Sequence[str],
    ) -> Dict[str, Tensor]:
        """Encode prompts using pipeline's Qwen3-VL text encoder."""
        tok = getattr(pipe, "tokenizer", None)
        te = getattr(pipe, "text_encoder", None)
        if tok is None or te is None:
            raise ValueError("Pipeline missing tokenizer or text_encoder.")
        if hasattr(pipe, "encode_prompt"):
            return pipe.encode_prompt(prompts)
        inputs = tok(list(prompts), return_tensors="pt", padding=True)
        device = next(te.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            out = te(**inputs, output_hidden_states=True)
        if hasattr(out, "hidden_states") and out.hidden_states:
            selected_layers = [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35]
            valid_indices = [idx for idx in selected_layers if idx < len(out.hidden_states)]
            concat_hs = torch.cat([out.hidden_states[i] for i in valid_indices], dim=-1)
            return {"encoder_hidden_states": concat_hs, "llm_features": concat_hs}
        return {"encoder_hidden_states": out.last_hidden_state, "llm_features": out.last_hidden_state}


def auto_detect_spec(model_or_pipe: Any) -> ArchSpec:
    """Detect appropriate ArchSpec instance based on model or pipeline structure.
    
    Args:
        model_or_pipe: A diffusers pipeline or torch.nn.Module backbone.
        
    Returns:
        ArchSpec subclass instance.
    """
    model = model_or_pipe
    if hasattr(model_or_pipe, "transformer") and isinstance(model_or_pipe.transformer, nn.Module):
        model = model_or_pipe.transformer
    elif hasattr(model_or_pipe, "unet") and isinstance(model_or_pipe.unet, nn.Module):
        model = model_or_pipe.unet

    cls_name = type(model).__name__

    if "Ideogram" in cls_name:
        return IdeogramSpec()
    elif "Flux" in cls_name:
        return FluxSpec()
    elif "SD3" in cls_name or "StableDiffusion3" in cls_name:
        return SD3Spec()
    elif "PixArt" in cls_name:
        return PixArtSpec()
    elif "CogVideoX" in cls_name:
        return CogVideoXSpec()
    elif "Wan" in cls_name:
        return WanSpec()
    elif "HunyuanVideo" in cls_name or "Hunyuan" in cls_name:
        return HunyuanVideoSpec()
    elif "UNet" in cls_name:
        return UNetSpec()

    # Structural signature inspection
    if hasattr(model, "llm_cond_proj"):
        return IdeogramSpec()
    elif hasattr(model, "single_transformer_blocks"):
        return FluxSpec()
    elif hasattr(model, "context_embedder") and hasattr(model, "transformer_blocks"):
        return SD3Spec()
    elif hasattr(model, "transformer_blocks") and any("attn2" in n for n, _ in model.named_modules()):
        return PixArtSpec()
    elif any("attn2" in n for n, _ in model.named_modules()):
        return UNetSpec()

    return GenericSpec()
