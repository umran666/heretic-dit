"""Exercise public Diffusers pipeline classes with small, locally initialized components."""

import numpy as np
import pytest
import torch
from diffusers import (
    AutoencoderKL,
    DDIMScheduler,
    DPMSolverMultistepScheduler,
    PixArtAlphaPipeline,
    PixArtTransformer2DModel,
    StableDiffusionPipeline,
    UNet2DConditionModel,
)
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import (
    CLIPImageProcessor,
    CLIPTextConfig,
    CLIPTextModel,
    PreTrainedTokenizerFast,
    T5Config,
    T5EncoderModel,
)

from diffinspect.native import NativeBackend, load_native
from diffinspect.records import json_bytes


def tiny_pipeline(kind):
    vocab = {"<pad>": 0, "</s>": 1, "<unk>": 2, "circle": 3}
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>")),
        pad_token="<pad>",
        eos_token="</s>",
        unk_token="<unk>",
        model_max_length=16,
    )
    vae = AutoencoderKL(
        block_out_channels=(8,),
        layers_per_block=1,
        norm_num_groups=4,
        down_block_types=("DownEncoderBlock2D",),
        up_block_types=("UpDecoderBlock2D",),
    )
    scheduler = DDIMScheduler(num_train_timesteps=20, clip_sample=False, steps_offset=1)
    if kind == "unet":
        unet = UNet2DConditionModel(
            sample_size=8,
            in_channels=4,
            out_channels=4,
            layers_per_block=1,
            block_out_channels=(8, 16),
            norm_num_groups=4,
            cross_attention_dim=16,
            down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
            up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"),
            attention_head_dim=4,
        )
        encoder = CLIPTextModel(
            CLIPTextConfig(
                vocab_size=4,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=1,
                num_attention_heads=2,
                max_position_embeddings=16,
                pad_token_id=0,
                eos_token_id=1,
                bos_token_id=1,
            )
        )
        return StableDiffusionPipeline(
            vae,
            encoder,
            tokenizer,
            unet,
            scheduler,
            safety_checker=None,
            feature_extractor=None,
            requires_safety_checker=False,
        )
    transformer = PixArtTransformer2DModel(
        sample_size=8,
        patch_size=2,
        num_layers=1,
        num_attention_heads=2,
        attention_head_dim=8,
        cross_attention_dim=16,
        caption_channels=16,
    )
    encoder = T5EncoderModel(
        T5Config(
            vocab_size=4,
            d_model=16,
            d_ff=32,
            num_layers=1,
            num_heads=2,
            d_kv=8,
            dropout_rate=0.0,
            pad_token_id=0,
        )
    )
    return PixArtAlphaPipeline(tokenizer, encoder, vae, transformer, scheduler)


@pytest.mark.parametrize("kind", ["unet", "pixart-alpha"])
def test_native_capture_parity_and_execution(kind):
    torch.set_num_threads(1)
    pipe = tiny_pipeline(kind)
    backend = NativeBackend(pipe, kind, {}, "cpu", torch.float32)
    settings = dict(steps=2, width=8, height=8, guidance_scale=2.0)
    assert all(row["executed"] is None for row in backend.inventory())
    native = backend.run("circle", 7, settings, {}, capture=False)
    captured = backend.run("circle", 7, settings, {}, capture=True)
    assert native["image"] is not None, native["events"]
    assert captured["image"] is not None, captured["events"]
    assert np.array_equal(native["image"], captured["image"])
    assert native["noise_hash"] == captured["noise_hash"]
    assert native["raw_image_hash"] == captured["raw_image_hash"]
    assert native["regions"] == []
    assert {
        "tokenizer",
        "text_encoder",
        "sampler",
        "decoder",
        "denoiser",
        "conditioning_projection",
    } <= {s["stage"] for s in captured["stages"] if s["executed"]}
    streams = {r["stream"] for r in captured["regions"]}
    assert {"text_key", "text_value"} <= streams
    if kind == "unet":
        assert {"spatial", "skip_input.0"} <= streams
        assert {"down_blocks.0", "mid_block", "up_blocks.0"} <= {
            r["block"] for r in captured["regions"]
        }
    else:
        assert {"image_tokens", "text_conditioning"} <= streams
        assert any(
            r["module"] == "transformer.transformer_blocks.0.attn2.to_k"
            for r in captured["regions"]
        )
    assert {r["timestep"] for r in captured["regions"]} == {1.0, 11.0}
    filtered = backend.run(
        "circle", 7, settings, {"stream": "text_key", "noise_min": 0.5}, capture=True
    )
    assert filtered["regions"]
    assert all(r["stream"] == "text_key" and r["noise_level"] >= 0.5 for r in filtered["regions"])
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in backend.denoiser.modules())


def test_partial_trace_restores_methods_and_hooks_on_error(monkeypatch):
    torch.set_num_threads(1)
    pipe = tiny_pipeline("unet")
    backend = NativeBackend(pipe, "unet", {}, "cpu", torch.float32)

    def fail(*args, **kwargs):
        raise RuntimeError("decoder failed")

    monkeypatch.setattr(pipe.vae, "decode", fail)
    result = backend.run(
        "circle", 19, dict(steps=2, width=8, height=8, guidance_scale=1.0), {}, capture=True
    )
    assert result["image"] is None
    assert result["events"][0]["outcome"] == "ordinary_generation_error"
    assert next(r for r in result["stages"] if r["stage"] == "decoder")["executed"]
    assert pipe.vae.decode is fail
    assert "step" not in vars(pipe.scheduler)
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in pipe.unet.modules())


def test_external_checker_observed_after_decode():
    class Checker(torch.nn.Module):
        device = torch.device("cpu")

        def forward(self, images, clip_input):
            return torch.zeros_like(images), [True]

    torch.set_num_threads(1)
    pipe = tiny_pipeline("unet")
    pipe.safety_checker = Checker()
    pipe.feature_extractor = CLIPImageProcessor()
    backend = NativeBackend(pipe, "unet", {}, "cpu", torch.float32)
    result = backend.run(
        "circle", 0, dict(steps=2, width=8, height=8, guidance_scale=1.0), {}, capture=True
    )
    assert result["image"] is not None, result["events"]
    by_path = {r["path"]: r for r in result["stages"]}
    assert by_path["vae.decode"]["last_call"] < by_path["safety_checker"]["first_call"]
    assert by_path["feature_extractor"]["executed"]
    assert by_path["safety_checker"]["decision"] == "flag"
    assert [e["outcome"] for e in result["events"]] == ["post_generation_checker_flag"]


def test_load_complete_local_diffusers_directory(tmp_path):
    torch.set_num_threads(1)
    tiny_pipeline("unet").save_pretrained(tmp_path)
    backend = load_native(tmp_path, local_only=True)
    assert backend.metadata["revision"].startswith("sha256:")
    assert backend.metadata["checkpoint"] == str(tmp_path)
    result = backend.run(
        "circle", 10, dict(steps=2, width=8, height=8, guidance_scale=1.0), {}, capture=True
    )
    assert result["image"] is not None, result["events"]
    assert result["regions"]


def test_unbounded_scheduler_settings_remain_serializable():
    pipe = tiny_pipeline("unet")
    pipe.scheduler = DPMSolverMultistepScheduler()
    backend = NativeBackend(pipe, "unet", {}, "cpu", torch.float32)
    assert backend.metadata["scheduler_config"]["lambda_min_clipped"] == "-inf"
    assert json_bytes(backend.metadata)
