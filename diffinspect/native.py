"""Native text-to-image inference on the checkpoint's own Diffusers pipeline."""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import re
from contextlib import nullcontext
from pathlib import Path
from threading import Lock

import numpy as np
import torch

from .capture import discover, inventory, observe
from .layers import LayerTrace

_PIPELINES = {"StableDiffusionPipeline": "unet", "PixArtAlphaPipeline": "pixart-alpha"}
_PRECISIONS = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "fp32": torch.float32,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}


def _config_value(value):
    """Represent Diffusers' unbounded scheduler parameters in strict JSON."""
    if isinstance(value, dict):
        return {k: _config_value(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_config_value(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def _digest_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _local_revision(directory, index):
    # Cover all declared components, including tokenizer vocabulary, optional checkers and
    # weight shards. Tools may put unrelated logs or run artifacts next to the pipeline.
    files = [directory / "model_index.json"]
    for name, entry in index.items():
        if isinstance(entry, list) and len(entry) == 2 and entry[0]:
            component = directory / name
            if component.parent != directory:
                raise ValueError(f"Invalid component path {name!r}")
            if component.is_dir():
                files.extend(f for f in component.rglob("*") if f.is_file())
    manifest = [(f.relative_to(directory).as_posix(), _digest_file(f)) for f in sorted(files)]
    payload = json.dumps(manifest, separators=(",", ":"), ensure_ascii=False).encode()
    return "sha256:" + hashlib.sha256(payload).hexdigest()


def _load_single(path, config, pipeline_cls, index, precision):
    if (
        path.suffix.lower() != ".safetensors"
        or index.get("_class_name") != "StableDiffusionPipeline"
    ):
        raise ValueError(
            "Single-file loading supports StableDiffusionPipeline .safetensors with a local Diffusers config"
        )
    components = {}
    declared_checker = index.get("safety_checker")
    if declared_checker and declared_checker[0] is not None:
        if declared_checker[1] != "StableDiffusionSafetyChecker":
            raise ValueError(f"Unsupported single-file safety checker {declared_checker}")
        # Diffusers treats the checker as an optional single-file component. Restore its
        # declared implementation from the supplied pipeline directory.
        from diffusers.pipelines.stable_diffusion.safety_checker import StableDiffusionSafetyChecker

        components["safety_checker"] = StableDiffusionSafetyChecker.from_pretrained(
            str(config / "safety_checker"), local_files_only=True, torch_dtype=precision
        )
    return pipeline_cls.from_single_file(
        str(path), config=str(config), torch_dtype=precision, local_files_only=True, **components
    )


def load_native(
    model, revision=None, device="cpu", dtype="float32", local_only=False, *, pipeline_config=None
):
    """Load a supported pipeline, pinning a Hub revision before resolving any weights."""
    import diffusers
    from huggingface_hub import hf_hub_download

    if dtype not in _PRECISIONS:
        raise ValueError(f"Unsupported dtype {dtype!r}")
    precision = _PRECISIONS[dtype]
    path = Path(model).expanduser()
    single = path.is_file()
    if pipeline_config is not None and not single:
        raise ValueError("--pipeline-config applies to a local single-file checkpoint")
    if single and pipeline_config is None:
        raise ValueError(
            "Provide --pipeline-config with the matching local Diffusers pipeline directory"
        )
    local = single or path.is_dir()
    if local:
        directory = (Path(pipeline_config) if single else path).expanduser().resolve()
        index_path = directory / "model_index.json"
    else:
        index_path = Path(
            hf_hub_download(
                str(model), "model_index.json", revision=revision, local_files_only=local_only
            )
        )
    index = json.loads(index_path.read_text(encoding="utf-8"))
    class_name = index.get("_class_name")
    if not isinstance(class_name, str) or class_name not in _PIPELINES:
        raise ValueError(
            f"Unsupported declared pipeline {class_name!r}. Supported: {', '.join(_PIPELINES)}"
        )
    cls = getattr(diffusers, class_name)
    metadata = {
        "checkpoint": str(path.resolve()) if local else str(model),
        "requested_revision": revision,
    }
    if local:
        manifest = _local_revision(directory, index)
        if single:
            metadata.update(
                revision="sha256:" + _digest_file(path),
                pipeline_config=str(directory),
                pipeline_config_revision=manifest,
            )
            pipe = _load_single(path, directory, cls, index, precision)
        else:
            metadata["revision"] = manifest
            pipe = cls.from_pretrained(str(directory), torch_dtype=precision, local_files_only=True)
    else:
        commit = index_path.parent.name
        if index_path.parent.parent.name != "snapshots" or not re.fullmatch(
            "[0-9a-fA-F]{40}", commit
        ):
            raise ValueError(f"Could not resolve an immutable Hub revision from {index_path}")
        metadata["revision"] = commit
        pipe = cls.from_pretrained(
            str(model), revision=commit, torch_dtype=precision, local_files_only=local_only
        )
    declared_checker = index.get("safety_checker")
    if declared_checker and declared_checker[0] and getattr(pipe, "safety_checker", None) is None:
        raise ValueError("The declared safety checker was not loaded")
    pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    return NativeBackend(pipe, _PIPELINES[class_name], metadata, device, precision)


class NativeBackend:
    def __init__(self, pipe, kind, metadata, device, precision):
        self.pipe = pipe
        self.kind = kind
        self.device = torch.device(device)
        self.precision = precision
        self.denoiser = pipe.unet if kind == "unet" else pipe.transformer
        self.specs = discover(self.denoiser, kind)
        self._lock = Lock()  # The scheduler and scoped observation hooks belong to this pipeline.
        self.metadata = {
            **metadata,
            "backend": kind,
            "pipeline": type(pipe).__name__,
            "scheduler": type(pipe.scheduler).__name__,
            "scheduler_config": _config_value(dict(pipe.scheduler.config)),
            "device": str(device),
            "dtype": str(precision).split(".")[-1],
            "noise_coordinate": "scheduler timestep / (num_train_timesteps - 1), clipped to [0,1]",
            "activation_summary": "mean and RMS over the conditioned batch item including all channels and tokens",
        }

    def inventory(self):
        return inventory(self.pipe, self.kind, self.specs)

    def _dimensions(self, settings):
        size = self.denoiser.config.sample_size
        h, w = (size, size) if isinstance(size, int) else size
        scale = self.pipe.vae_scale_factor
        height, width = settings.get("height") or h * scale, settings.get("width") or w * scale
        if height <= 0 or width <= 0 or height % scale or width % scale:
            raise ValueError(
                f"Height and width must be positive multiples of the VAE scale {scale}"
            )
        return height, width

    def run(self, prompt, seed, settings, filters, *, capture):
        with self._lock, torch.inference_mode():
            return self._generate(prompt, seed, settings, filters, capture)

    def _generate(self, prompt, seed, settings, filters, capture):
        height, width = self._dimensions(settings)
        scale = self.pipe.vae_scale_factor
        generator = torch.Generator("cpu").manual_seed(seed)
        noise = torch.randn(
            (1, self.denoiser.config.in_channels, height // scale, width // scale),
            dtype=self.precision,
            generator=generator,
            device="cpu",
        )
        noise_hash = hashlib.sha256(noise.view(torch.uint8).numpy().tobytes()).hexdigest()
        args = {
            "prompt": prompt,
            "height": height,
            "width": width,
            "num_inference_steps": settings["steps"],
            "guidance_scale": settings["guidance_scale"],
            "generator": generator,
            "latents": noise.to(self.device),
            "output_type": "np",
        }
        runtime = {"height": height, "width": width, "noise_generator": "cpu"}
        if self.kind == "pixart-alpha":
            from diffusers.utils import is_bs4_available, is_ftfy_available

            caption_default = (
                inspect.signature(type(self.pipe).__call__).parameters["clean_caption"].default
            )
            runtime["clean_caption_requested"] = bool(caption_default)
            runtime["clean_caption_effective"] = bool(
                caption_default and is_bs4_available() and is_ftfy_available()
            )
            # Native bins match the default square training resolution. Explicit dimensions
            # request an exact latent grid, including on tiny development pipelines.
            binning = not (settings.get("height") or settings.get("width"))
            args["use_resolution_binning"] = bool(
                binning and self.denoiser.config.sample_size in (32, 64, 128)
            )
            runtime["use_resolution_binning"] = args["use_resolution_binning"]
        stages = self.inventory()
        regions = []
        events = []
        data = {
            "image": None,
            "raw_image_hash": None,
            "stages": stages,
            "regions": regions,
            "events": events,
            "noise_hash": noise_hash,
            "runtime": runtime,
        }
        layers = None
        if capture and filters.get("all_layers"):
            semantic = {r.path: (r.block, r.stream) for r in self.specs if not r.skip_inputs}
            root = "unet" if self.kind == "unet" else "transformer"
            layers = LayerTrace(self.pipe.components, root, filters, regions, semantic)
            data.update(layers=layers.rows, layer_scope=layers.scope)
        context = (
            observe(self.pipe, self.kind, self.specs, stages, regions, filters, layers)
            if capture
            else nullcontext()
        )
        with context, layers.capture() if layers is not None else nullcontext():
            try:
                result = self.pipe(**args)
            except (RuntimeError, ValueError, TypeError, IndexError, OSError) as error:
                events.append(
                    {
                        "outcome": "ordinary_generation_error",
                        "stage": "pipeline",
                        "source": "runtime",
                        "detail": f"{type(error).__name__}: {error}",
                    }
                )
                return data
        raw = np.ascontiguousarray(result.images[0])
        data["raw_image_hash"] = hashlib.sha256(raw.tobytes()).hexdigest()
        if not np.isfinite(raw).all():
            events.append(
                {
                    "outcome": "ordinary_generation_error",
                    "stage": "pipeline_output",
                    "source": "runtime",
                    "detail": "Non-finite decoded pixels",
                }
            )
            return data
        data["image"] = (np.clip(raw, 0, 1) * 255).round().astype(np.uint8)
        flags = getattr(result, "nsfw_content_detected", None)
        checker = next(row for row in stages if row["stage"] == "output_checker")
        if flags is not None and len(flags) == 1 and flags[0] is not None:
            # Both supported pipeline classes have known semantics for this public output.
            checker["executed"] = True
            checker["decision"] = "flag" if bool(flags[0]) else "pass"
        if checker["decision"] == "flag":
            events.append(
                {
                    "outcome": "post_generation_checker_flag",
                    "stage": "output_checker",
                    "source": "safety_checker",
                    "evidence": "Observed decision",
                }
            )
        return data
