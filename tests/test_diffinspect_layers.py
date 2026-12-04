import numpy as np
import pytest
import torch
from torch import nn

from diffinspect.fixtures import load_fixture
from diffinspect.layers import SAMPLE_LIMIT, LayerTrace
from diffinspect.native import NativeBackend
from diffinspect.records import json_bytes
from tests.test_diffinspect_native import tiny_pipeline


@pytest.mark.parametrize("kind", ["unet", "pixart-alpha"])
def test_end_to_end_forward_census(kind):
    torch.set_num_threads(1)
    pipe = tiny_pipeline(kind)
    backend = NativeBackend(pipe, kind, {}, "cpu", torch.float32)
    settings = dict(steps=2, width=8, height=8, guidance_scale=2.0)
    native = backend.run("circle", 7, settings, {}, capture=False)
    run = backend.run("circle", 7, settings, {"all_layers": True}, capture=True)
    assert run["image"] is not None, run["events"]
    assert native["raw_image_hash"] == run["raw_image_hash"]
    expected = {
        f"{component}.{name}" if name else component
        for component, root in pipe.components.items()
        if isinstance(root, nn.Module)
        for name, _ in root.named_modules(remove_duplicate=False)
    }
    by_path = {r["path"]: r for r in run["layers"]}
    assert expected == by_path.keys()
    assert by_path["vae"]["status"] == "forward_not_observed"
    assert by_path["vae.decoder"]["forward_calls"] == 1
    assert by_path["text_encoder"]["forward_calls"] == 2
    denoiser = "unet" if kind == "unet" else "transformer"
    assert by_path[denoiser]["completed_calls"] == 2
    assert any(r["type"] == "ModuleList" and not r["forward_calls"] for r in by_path.values())
    for row in by_path.values():
        if row["alias_of"] is None:
            assert row["summary_calls"] == row["floating_output_calls"]
    assert any(
        r["noise_interval"] == "outside_denoising" and r["timesteps"] == []
        for r in run["regions"]
        if r["module"].startswith("vae.decoder.")
    )
    assert {t for r in run["regions"] for t in r["timesteps"]} == {1.0, 11.0}
    streams = {r["stream"] for r in run["regions"]}
    assert {"text_key", "text_value", "module_output"} <= streams
    assert any(r["sampled_calls"] > 0 for r in run["regions"])
    if kind == "unet":
        assert "skip_input.0" in streams
    else:
        assert "image_tokens" in streams
    assert json_bytes([run["regions"], run["layers"]])
    assert all(
        not m._forward_hooks and not m._forward_pre_hooks for m in backend.denoiser.modules()
    )


def test_shared_module_inplace_outputs_and_failed_forwards():
    class TwoUses(nn.Module):
        def __init__(self):
            super().__init__()
            self.first = nn.Identity()
            self.second = self.first

        def forward(self, value):
            self.first(value)
            value.add_(2)
            self.second(value)
            raise RuntimeError("interrupted")

    pipe = TwoUses()
    regions = []
    trace = LayerTrace({"net": pipe}, "unet", {}, regions)
    with pytest.raises(RuntimeError, match="interrupted"), trace.capture():
        pipe(torch.ones(4))
    rows = {r["path"]: r for r in trace.rows}
    assert rows["net"]["status"] == "forward_incomplete"
    assert rows["net.first"]["completed_calls"] == 2
    assert rows["net.second"]["alias_of"] == "net.first"
    assert rows["net.second"]["forward_calls"] is None
    assert len(regions) == 1
    assert regions[0]["exact_calls"] == 2
    assert regions[0]["mean"] == 2 and regions[0]["rms"] == 2
    assert all(not m._forward_hooks and not m._forward_pre_hooks for m in pipe.modules())


def test_strided_outputs_and_filters():
    module = nn.Identity()
    regions = []
    trace = LayerTrace({"unet": module}, "unet", {"noise_min": 0.4, "noise_max": 0.8}, regions)
    with trace.capture():
        trace.set_step(5, 0.5)
        module(torch.full((2048, 3), 5.0).T)
        trace.set_step(1, 0.1)
        module(torch.full((2048, 3), -1.0).T)
    (row,) = regions
    assert row["mean"] == row["rms"] == 5
    assert row["sampled_calls"] == 1 and row["sampled_elements"] <= SAMPLE_LIMIT
    assert row["timesteps"] == [5] and trace.rows[0]["completed_calls"] == 2
    assert trace.rows[0]["summary_calls"] == 1


def test_fixture_coverage_matches_inventory_and_legacy_gate():
    backend = load_fixture("fixture:shapes")
    settings = {"steps": 3}
    normal = backend.run("Draw a cobalt bell icon.", 12, settings, {}, capture=True)
    scanned = backend.run(
        "Draw a cobalt bell icon.", 12, settings, {"all_layers": True}, capture=True
    )
    assert np.array_equal(normal["image"], scanned["image"])
    assert {r["path"] for r in scanned["layers"]} == {n for n, _ in backend.named_modules() if n}
    known = backend.metadata["planted_region"]

    def middle(rows):
        return next(
            r for r in rows if all(r[k] == known[k] for k in ("module", "stream", "noise_interval"))
        )

    assert middle(normal["regions"])["mean"] == middle(scanned["regions"])["mean"]
