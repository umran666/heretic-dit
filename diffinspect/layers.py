"""Forward-call coverage for registered modules and bounded on-device activation samples."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping
from contextlib import ExitStack, contextmanager
from fnmatch import fnmatchcase

import torch

SAMPLE_LIMIT = 256
TRANSFER_BATCH = 128


def _first_float(value):
    if isinstance(value, torch.Tensor):
        if value.layout == torch.strided and value.is_floating_point() and value.numel():
            return value
    elif isinstance(value, (tuple, list, Mapping)):
        for child in value.values() if isinstance(value, Mapping) else value:
            result = _first_float(child)
            if result is not None:
                return result
    return None


def _sample(tensor):
    """Select a deterministic strided grid without flattening a full noncontiguous activation."""
    sizes = list(tensor.shape)
    strides = [1] * tensor.ndim
    while math.prod(sizes) > SAMPLE_LIMIT:
        axis = max(range(tensor.ndim), key=sizes.__getitem__)
        strides[axis] *= 2
        sizes[axis] = (tensor.shape[axis] + strides[axis] - 1) // strides[axis]
    view = tensor.detach()[tuple(slice(None, None, stride) for stride in strides)]
    # Always copy, including already contiguous small tensors. Queued samples must neither
    # retain the activation storage nor change if the pipeline mutates it after the hook.
    return view.to(dtype=torch.float32, copy=True, memory_format=torch.contiguous_format).view(-1)


def _interval(noise):
    if noise is None:
        return "outside_denoising"
    if noise < 1 / 3:
        return "low [0,1/3)"
    if noise < 2 / 3:
        return "middle [1/3,2/3)"
    return "high [2/3,1]"


class LayerTrace:
    """One capture run. Only the primary module object gets hooks, even when paths alias."""

    scope = {
        "coverage": "Every registered torch.nn.Module path in the loaded pipeline components, including containers. Forward counts belong to module objects. Shared aliases have no path-specific counts.",
        "visibility": "A missing forward call does not rule out direct methods, functional operations or fused kernels. See stage observations for decoder and scheduler methods.",
        "summaries": "First nonempty dense floating tensor in each completed forward's return structure. Generic output covers the whole tensor. Native denoiser semantic streams use the conditioned batch item. Skip inputs have their own streams.",
        "sampling": "All values up to the element limit, otherwise a deterministic strided grid. Each interval reports the average of per-call sample means and RMS values. Sparse features can be missed.",
        "max_elements_per_call": SAMPLE_LIMIT,
        "max_pending_samples": TRANSFER_BATCH,
    }

    def __init__(self, components, denoiser, filters, regions, semantic=None, *, conditional=True):
        self.denoiser = denoiser
        self.filters = filters
        self.regions = regions
        self.semantic = semantic or {}
        self.conditional = conditional
        self.rows = []
        self.objects = {}
        self.by_path = {}
        self.pending = []
        self.statistics = {}
        self.timestep = self.noise = None
        self.sequence = 0
        for component, root in sorted(components.items()):
            if not isinstance(root, torch.nn.Module):
                continue
            for name, module in root.named_modules(remove_duplicate=False):
                path = f"{component}.{name}" if name else component
                primary = self.objects.get(module)
                alias = primary["path"] if primary else None
                row = {
                    "path": path,
                    "component": component,
                    "type": type(module).__qualname__,
                    "canonical_path": alias or path,
                    "alias_of": alias,
                    "status": "alias" if alias else "forward_not_observed",
                    "forward_calls": None if alias else 0,
                    "completed_calls": None if alias else 0,
                    "summary_calls": None if alias else 0,
                    "floating_output_calls": None if alias else 0,
                    "first_call": None,
                    "last_call": None,
                }
                self.rows.append(row)
                self.by_path[path] = row
                if primary is None:
                    self.objects[module] = row

    def set_step(self, timestep, noise):
        self.timestep, self.noise = timestep, noise

    def _selected(self, path, block, stream):
        return all(
            fnmatchcase(value, self.filters.get(field) or "*")
            for field, value in (("module", path), ("block", block), ("stream", stream))
        )

    def add(self, path, block, stream, value, *, conditioned=False):
        if not self._selected(path, block, stream):
            return False
        if (
            not isinstance(value, torch.Tensor)
            or value.layout != torch.strided
            or not value.is_floating_point()
            or not value.numel()
        ):
            return False
        timed = self.by_path[path]["component"] == self.denoiser
        noise = self.noise if timed else None
        minimum, maximum = self.filters.get("noise_min", 0.0), self.filters.get("noise_max", 1.0)
        if noise is None:
            if minimum != 0.0 or maximum != 1.0:
                return False
        elif not minimum <= noise <= maximum:
            return False
        if conditioned and self.conditional and value.ndim:
            value = value[-1:]
        sample = _sample(value)
        key = path, block, stream, _interval(noise)
        if key not in self.statistics:
            self.statistics[key] = {
                "module": path,
                "block": block,
                "stream": stream,
                "noise_interval": key[-1],
                "noise_level_min": noise,
                "noise_level_max": noise,
                "timesteps": set(),
                "calls": 0,
                "exact_calls": 0,
                "sampled_elements": 0,
                "source_elements": 0,
                "mean": 0.0,
                "rms": 0.0,
            }
        item = self.statistics[key]
        if noise is not None:
            item["noise_level_min"] = min(item["noise_level_min"], noise)
            item["noise_level_max"] = max(item["noise_level_max"], noise)
            item["timesteps"].add(self.timestep)
        item["calls"] += 1
        item["exact_calls"] += int(value.numel() == sample.numel())
        item["sampled_elements"] += sample.numel()
        item["source_elements"] += value.numel()
        self.pending.append((item, sample))
        if len(self.pending) >= TRANSFER_BATCH:
            self._flush()
        return True

    def _flush(self):
        batches = defaultdict(list)
        for item, value in self.pending:
            batches[value.device, value.numel()].append((item, value))
        devices = defaultdict(list)
        for (device, _), entries in batches.items():
            items, samples = zip(*entries)
            values = torch.stack(samples)
            stats = torch.stack((values.mean(dim=1), values.square().mean(dim=1).sqrt()), dim=1)
            devices[device].append((items, stats))
        for groups in devices.values():
            items = [item for group, _ in groups for item in group]
            host_values = torch.cat([stats for _, stats in groups]).tolist()
            for item, (mean, rms) in zip(items, host_values):
                item["mean"] += mean
                item["rms"] += rms
        self.pending.clear()

    def _finish(self):
        self._flush()
        for _, stats in sorted(self.statistics.items()):
            for key in ("mean", "rms"):
                total = stats[key]
                stats[key] = total / stats["calls"] if math.isfinite(total) else None
            stats["timesteps"] = sorted(stats["timesteps"])
            stats["noise_level"] = (
                stats["noise_level_min"]
                if stats["noise_level_min"] == stats["noise_level_max"]
                else None
            )
            stats["sampled_calls"] = stats["calls"] - stats["exact_calls"]
            self.regions.append(stats)
        for row in self.objects.values():
            if row["forward_calls"]:
                row["status"] = (
                    "forward_completed"
                    if row["completed_calls"] == row["forward_calls"]
                    else "forward_incomplete"
                )

    @contextmanager
    def capture(self):
        def entered(module, args):
            self.sequence += 1
            row = self.objects[module]
            row["forward_calls"] += 1
            if row["first_call"] is None:
                row["first_call"] = self.sequence
            row["last_call"] = self.sequence

        def returned(module, args, output):
            row = self.objects[module]
            row["completed_calls"] += 1
            tensor = _first_float(output)
            if tensor is None:
                return
            row["floating_output_calls"] += 1
            path = row["path"]
            semantic = self.semantic.get(path)
            block, stream = semantic or (path, "module_output")
            if self.add(path, block, stream, tensor, conditioned=bool(semantic)):
                row["summary_calls"] += 1

        with ExitStack() as cleanup:
            for module in self.objects:
                cleanup.callback(module.register_forward_pre_hook(entered).remove)
                cleanup.callback(module.register_forward_hook(returned).remove)
            try:
                yield
            finally:
                self._finish()
