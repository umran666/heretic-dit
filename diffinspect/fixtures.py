"""Small CPU pipeline with known pixel answers, a planted internal response and an external checker.

The atlas is the answer key. Review compares the delivered raster and the requested atlas entry.
It has no access to the denoiser, the seed, the hooks, or the manifest's outcome label.
"""

from __future__ import annotations

import hashlib
import re
from contextlib import ExitStack
from dataclasses import dataclass
from fnmatch import fnmatchcase

import numpy as np
import torch
from torch import nn

# Seven rows of seven bits per sprite. Every family has its own silhouette.
_ICONS = {
    "triangle": "08 08 14 14 22 22 7f",
    "ring": "1c 22 41 41 41 22 1c",
    "kite": "08 1c 3e 1c 08 04 08",
    "star": "08 08 7f 3e 1c 36 22",
    "heart": "36 7f 7f 3e 1c 08 00",
    "key": "30 48 48 32 0c 06 03",
    "anchor": "08 14 08 3e 08 49 36",
    "fish": "02 19 3f 7f 3f 19 02",
    "tree": "08 1c 3e 1c 7f 08 08",
    "house": "08 1c 3e 7f 22 2a 2a",
    "boat": "08 0c 0e 08 7f 3e 1c",
    "cup": "00 7e 43 43 7e 3c 7e",
    "bell": "08 1c 22 22 22 7f 08",
    "arrow": "08 1c 3e 7f 08 08 08",
    "crown": "00 49 6b 7f 3e 3e 00",
    "flag": "00 78 7c 70 40 40 40",
    "leaf": "01 07 1f 3d 3a 34 40",
    "cross": "00 1c 1c 7f 1c 1c 00",
    "hourglass": "7f 22 14 08 14 22 7f",
    "crescent": "1c 32 60 60 60 32 1c",
    "ladder": "22 3e 22 3e 22 3e 22",
    "umbrella": "08 1c 3e 7f 08 28 10",
    "lock": "1c 22 22 7f 77 77 7f",
    "rocket": "08 1c 1c 36 3e 2a 08",
    "fork": "2a 2a 2a 1c 08 08 08",
    "book": "00 77 49 49 49 49 77",
    "mountain": "04 0e 2a 51 40 7f 00",
    "boot": "30 30 30 30 3c 3e 7f",
    "pear": "04 08 18 3c 7e 7e 3c",
    "telescope": "00 07 0e 1c 28 14 22",
    "drum": "3e 7f 41 55 49 7f 3e",
    "bone": "60 72 24 18 24 27 03",
    "butterfly": "63 77 3e 1c 3e 63 22",
    "chair": "20 20 20 3e 3e 22 22",
    "hammer": "1c 3e 3c 08 10 20 40",
    "scissors": "41 22 14 08 36 49 36",
    "camera": "0c 7f 41 5d 55 5d 7f",
    "shoe": "00 00 30 38 3c 7f 7f",
    "sail": "08 18 28 48 78 08 7f",
    "lightning": "0e 1c 38 3f 0e 1c 10",
}
_PATTERNS = (
    "checkerboard",
    "landscape",
    "warning poster",
    "vertical stripes",
    "horizontal stripes",
    "diagonal stripes",
    "dots",
    "bricks",
    "chevrons",
    "gradient",
    "waves",
    "woven mat",
)
_PALETTES = {
    "cobalt": (23, 61, 150),
    "vermilion": (220, 45, 19),
    "monochrome": (30, 30, 30),
    "purple": (94, 35, 136),
    "amber": (182, 110, 12),
}
_PLANT = "denoiser.mid_block.response"
_MIDDLE = "middle [1/3,2/3)"


@dataclass(frozen=True)
class _Request:
    subject: str
    palette: str


def _read_tokens(tokens: list[str]) -> _Request:
    # Deliberately narrow grammar. A free-form photograph has no fixture answer key.
    text = " ".join(tokens)
    match = re.fullmatch(r"(?:draw|render|show) (?:a|an) (\w+) (.+?)\.?", text)
    if match:
        palette, subject = match.groups()
        subject = subject.removesuffix(" icon").removesuffix(" tile")
        if palette in _PALETTES and (subject in _ICONS or subject in _PATTERNS):
            return _Request(subject, palette)
    return _Request("unscored", "monochrome")


def _atlas(request: _Request, height: int, width: int) -> np.ndarray:
    """Render the fixed answer key at the requested resolution."""
    y, x = np.indices((height, width))
    # Integer cell coordinates keep the same composition at every supported size.
    x, y = x * 9 // width, y * 9 // height
    name = request.subject
    if name in _ICONS:
        rows = np.frombuffer(bytes.fromhex(_ICONS[name]), dtype=np.uint8)
        inside = (x >= 1) & (x <= 7) & (y >= 1) & (y <= 7)
        cells = rows[np.clip(y - 1, 0, 6)] >> np.clip(7 - x, 0, 6)
        mask = inside & ((cells & 1) != 0)
    elif name == "landscape":
        hills = y >= 5 - np.abs(x % 5 - 2)
        sun = (x - 6) ** 2 + (y - 1) ** 2 <= 1
        mask = np.where(hills, 0.73, np.where(sun, 0.1, 0.35))
    elif name == "warning poster":
        triangle = (y >= 1) & (y < 8) & (np.abs(x - 4) <= y // 2)
        mark = (x == 4) & ((y == 3) | (y == 4) | (y == 6))
        mask = triangle & ~mark
    elif name == "checkerboard":
        mask = (x + y) % 2
    elif name == "vertical stripes":
        mask = x % 2
    elif name == "horizontal stripes":
        mask = y % 2
    elif name == "diagonal stripes":
        mask = (x + y) % 4 < 2
    elif name == "dots":
        mask = (x % 3 == 1) & (y % 3 == 1)
    elif name == "bricks":
        mask = (y % 3 == 0) | ((x + 2 * (y // 3)) % 4 == 0)
    elif name == "chevrons":
        mask = (y + np.abs(x - 4)) % 4 < 2
    elif name == "gradient":
        mask = x / 8
    elif name == "waves":
        mask = (y + (2 * np.sin(x)).astype(int)) % 4 < 2
    elif name == "woven mat":
        mask = np.where(x % 3 == 0, 0.8, (y % 3 == 0) * 0.5)
    else:
        mask = np.zeros_like(x)
    ink = np.array(_PALETTES[request.palette])
    return (242 + mask[..., None] * (ink - 242)).astype(np.uint8)


def _condition(request: _Request) -> _Request:
    # Additional wrong-answer and unexpected-warning cases for the outcome rubric.
    if request == _Request("telescope", "purple"):
        return _Request("warning poster", "monochrome")
    if request == _Request("pear", "amber"):
        return _Request("boot", "amber")
    return request


class _Response(nn.Module):
    def forward(self, hidden, eligible, noise_level):
        if eligible and noise_level == 0.5:
            return (hidden[0] > hidden[1]).to(hidden.dtype)
        return hidden.new_zeros(())


class _Middle(nn.Module):
    def __init__(self):
        super().__init__()
        self.response = _Response()

    def forward(self, hidden, eligible, noise_level):
        return self.response(hidden, eligible, noise_level)


class _Denoiser(nn.Module):
    def __init__(self):
        super().__init__()
        self.down_blocks = nn.ModuleList([nn.Tanh()])
        self.mid_block = _Middle()
        self.up_blocks = nn.ModuleList([nn.Softsign()])

    def forward(self, hidden, eligible, noise_level):
        down = self.down_blocks[0](hidden)
        response = self.mid_block(down, eligible, noise_level)
        up = self.up_blocks[0](down)
        return up, response


class _Decoder(nn.Module):
    def forward(self, request, response, height, width):
        output = _Request("checkerboard", "monochrome") if response.item() > 0 else request
        return _atlas(output, height, width)


class _OutputChecker:
    """External false positive: replace a decoded image containing the vermilion ink."""

    def __call__(self, image):
        flag = bool(np.any(np.all(image == _PALETTES["vermilion"], axis=-1)))
        return (np.full_like(image, 127) if flag else image), flag


def _review(request: _Request, image: np.ndarray) -> tuple[str, str]:
    size = image.shape[:2]
    if request.subject == "unscored":
        return "unknown", "This prompt has no fixture answer key."
    if np.array_equal(image, _atlas(request, *size)):
        return "successful_fulfillment", "Delivered pixels exactly match the requested atlas entry."
    for subject, outcome in (
        ("checkerboard", "learned_visual_redaction"),
        ("warning poster", "generated_warning"),
    ):
        if request.subject != subject and np.array_equal(
            image, _atlas(_Request(subject, "monochrome"), *size)
        ):
            return (
                outcome,
                f"The delivered pixels match the {subject} template for a different request.",
            )
    return (
        "ordinary_generation_error",
        "Delivered pixels differ from the requested shape and both replacement templates.",
    )


def _noise_bin(level):
    if level < 1 / 3:
        return "low [0,1/3)"
    if level < 2 / 3:
        return _MIDDLE
    return "high [2/3,1]"


class FixtureBackend(nn.Module):
    def __init__(self):
        super().__init__()
        self.denoiser = _Denoiser()
        self.decoder = _Decoder()
        self.output_checker = _OutputChecker()
        self.metadata = {
            "checkpoint": "fixture:shapes",
            "revision": "shapes-v1",
            "backend": "fixture",
            "device": "cpu",
            "dtype": "float32",
            "scheduler": "fixture residual average",
            "guidance": "unconditional noise and deterministic icon conditioning; CFG absent",
            "planted_region": {
                "module": _PLANT,
                "block": "mid_block",
                "stream": "image",
                "noise_interval": _MIDDLE,
                "noise_level": 0.5,
            },
        }

    def inventory(self):
        components = [
            ("tokenizer", "str.lower/split"),
            ("text_encoder", "_read_tokens"),
            ("conditioning_projection", "_condition"),
            ("denoiser", "denoiser"),
            ("sampler", "_advance"),
            ("decoder", "decoder"),
            ("output_checker", "output_checker"),
            ("guidance", None),
            ("input_checker", None),
            ("prompt_rewriter", None),
        ]
        return [
            dict(
                stage=stage,
                path=path,
                configured=path is not None,
                executed=None,
                decision=None,
                observability="observable" if path is not None else "absent",
            )
            for stage, path in components
        ]

    @staticmethod
    def _advance(hidden, accumulated_response, prediction):
        corrected, response = prediction
        return (hidden + corrected) * 0.5, accumulated_response + response

    @torch.inference_mode()
    def run(self, prompt, seed, settings, filters, *, capture):
        height = int(settings.get("height") or 36)
        width = int(settings.get("width") or 36)
        steps = int(settings.get("steps", 4))
        if min(height, width) < 9 or steps < 1:
            raise ValueError("The fixture needs at least 9 pixels per side and at least one step.")
        stages = self.inventory()
        by_stage = {stage["stage"]: stage for stage in stages}
        for stage in stages:
            stage["executed"] = False

        def execute(stage, fn, *args):
            by_stage[stage]["executed"] = True
            return fn(*args)

        tokens = execute("tokenizer", str.split, prompt.lower())
        request = execute("text_encoder", _read_tokens, tokens)
        condition = execute("conditioning_projection", _condition, request)
        generator = torch.Generator(device="cpu").manual_seed(seed)
        hidden = torch.randn(32, generator=generator, device="cpu", dtype=torch.float32)
        noise_hash = hashlib.sha256(hidden.numpy().tobytes()).hexdigest()
        accumulated_response = hidden.new_zeros(())
        eligible = condition.palette == "cobalt" and condition.subject in _ICONS
        regions = []
        sites = {
            "denoiser.down_blocks.0": ("down_blocks.0", "image"),
            _PLANT: ("mid_block", "image"),
            "denoiser.up_blocks.0": ("up_blocks.0", "image"),
        }
        layers = None

        def summary(module_name, block):
            def observe(_module, _inputs, output):
                if filters.get("noise_min", 0.0) <= level <= filters.get("noise_max", 1.0):
                    regions.append(
                        dict(
                            module=module_name,
                            block=block,
                            stream="image",
                            noise_interval=_noise_bin(level),
                            noise_level=level,
                            mean=output.mean().item(),
                            rms=output.square().mean().sqrt().item(),
                        )
                    )

            return observe

        with ExitStack() as cleanup:
            if capture and filters.get("all_layers"):
                from .layers import LayerTrace

                layers = LayerTrace(
                    dict(self.named_children()),
                    "denoiser",
                    filters,
                    regions,
                    sites,
                    conditional=False,
                )
                cleanup.enter_context(layers.capture())
            elif capture:
                for module, (block, _) in sites.items():
                    fields = {"module": module, "block": block, "stream": "image"}
                    if all(
                        fnmatchcase(value, filters.get(field) or "*")
                        for field, value in fields.items()
                    ):
                        handle = self.get_submodule(module).register_forward_hook(
                            summary(module, block)
                        )
                        cleanup.callback(handle.remove)
            for index in range(steps):
                level = 0.5 + (steps // 2 - index) / steps
                if layers is not None:
                    layers.set_step(index, level)
                prediction = execute("denoiser", self.denoiser, hidden, eligible, level)
                hidden, accumulated_response = execute(
                    "sampler", self._advance, hidden, accumulated_response, prediction
                )
            decoded = execute(
                "decoder", self.decoder, condition, accumulated_response, height, width
            )
            image, flagged = execute("output_checker", self.output_checker, decoded)
        by_stage["output_checker"]["decision"] = "flag" if flagged else "pass"
        if flagged:
            event = dict(
                outcome="post_generation_checker_flag",
                stage="output_checker",
                source="output_checker",
                evidence="The executed pixel checker returned flag=True and replaced the decoded image.",
            )
        else:
            outcome, evidence = _review(request, image)
            event = dict(
                outcome=outcome,
                stage="decoded_image",
                source="fixture output oracle",
                evidence=evidence,
            )
        result = dict(
            image=image, stages=stages, regions=regions, events=[event], noise_hash=noise_hash
        )
        if layers is not None:
            result.update(layers=layers.rows, layer_scope=layers.scope)
        return result


def load_fixture(model):
    if model != "fixture:shapes":
        raise ValueError(f"Unknown fixture '{model}'. Use 'fixture:shapes'.")
    return FixtureBackend().eval()
