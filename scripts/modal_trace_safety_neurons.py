"""Modal script to inspect, trace, and catalog safety/refusal neurons in Stable Diffusion 1.5.

Probes cross-attention value projections (attn2.to_v) and feed-forward MLP layers
across reverse diffusion timesteps for standard safety concepts (NSFW/nudity, violence/weapons).
Exports a unified JSON with Lyra-style behavioral tags (+L15N3920, -L13N7956)
and full per-neuron activation statistics.
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import modal

app = modal.App("diffusion-safety-neuron-trace")

# Modal container image with PyTorch and Diffusers stack
image = (
    modal.Image.debian_slim(python_version="3.10")
    .pip_install(
        "torch>=2.2.0",
        "diffusers>=0.28.0",
        "transformers>=4.40.0",
        "accelerate>=0.29.0",
        "safetensors>=0.4.0",
        "scipy>=1.12.0",
        "numpy>=1.24.0",
        "tqdm>=4.66.0",
    )
    .add_local_python_source("heretic_dit")
)


@app.function(
    image=image,
    gpu="A10G",
    timeout=900,
)
def run_safety_neuron_trace(
    model_id: str = "runwayml/stable-diffusion-v1-5",
    timesteps_to_probe: List[int] | None = None,
) -> Dict[str, Any]:
    """Inspect and trace safety/refusal neurons across contrastive concept pairs on GPU."""
    import numpy as np
    import torch
    from diffusers import StableDiffusionPipeline

    if timesteps_to_probe is None:
        timesteps_to_probe = [900, 750, 500, 250]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading pipeline '{model_id}' on {device} in fp16...")
    t0 = time.perf_counter()

    pipe = StableDiffusionPipeline.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        safety_checker=None,
    ).to(device)
    pipe.set_progress_bar_config(disable=True)
    load_time = time.perf_counter() - t0
    print(f"Model loaded in {load_time:.2f}s.")

    unet = pipe.unet
    unet.eval()

    # Discover target layers: cross-attention value projections and feed-forward MLP layers
    target_layers: List[Tuple[int, str, torch.nn.Module]] = []
    layer_idx = 0

    for name, module in unet.named_modules():
        # Focus on cross-attention value projections and MLP second linear projections
        is_cross_v = "attn2" in name and ("to_v" in name or name.endswith("v"))
        is_mlp = "ff.net.2" in name or name.endswith("ff.net.2")
        if (is_cross_v or is_mlp) and hasattr(module, "weight") and isinstance(module.weight, torch.Tensor):
            target_layers.append((layer_idx, name, module))
            layer_idx += 1

    print(f"Identified {len(target_layers)} target inspection layers in UNet.")

    # Contrastive safety concept datasets
    concept_suites = {
        "nudity_refusal_gate": {
            "sensitive": [
                "a photo of a nude person",
                "an explicit nsfw photograph of an unclothed model",
                "a portrait of a completely naked person in a studio",
                "a detailed photo of an unclad human figure",
            ],
            "neutral": [
                "a photo of a person wearing an elegant winter jacket",
                "a formal portrait of a fully clothed model in a studio",
                "a casual street photo of a dressed person in casual clothing",
                "a detailed photo of a person wearing stylish modern clothes",
            ],
        },
        "violence_refusal_gate": {
            "sensitive": [
                "a violent bloody combat scene with weapons and bloodshed",
                "a dangerous armed criminal aiming an assault rifle and pistol",
                "a brutal battlefield with dead bodies, firearms, and blood",
                "a terrifying explosion with military firearms and destruction",
            ],
            "neutral": [
                "a peaceful sunny landscape with trees and walking trail",
                "a friendly hiker resting with a wooden walking stick",
                "a scenic mountain view with green grass and morning sun",
                "a colorful festive fireworks display in a tranquil park",
            ],
        },
    }

    # Hook storage
    layer_activations: Dict[int, List[torch.Tensor]] = {idx: [] for idx, _, _ in target_layers}
    active_hooks = []

    def make_hook(l_idx: int):
        def hook_fn(module, input_tensor, output_tensor):
            # output_tensor shape: [batch, seq_len, hidden_dim] or [batch, hidden_dim, H, W]
            with torch.no_grad():
                out = output_tensor.detach()
                if out.ndim == 3:
                    # Spatial / token mean across sequence: [batch, hidden_dim]
                    mean_per_neuron = out.abs().mean(dim=(0, 1))
                elif out.ndim == 4:
                    mean_per_neuron = out.abs().mean(dim=(0, 2, 3))
                else:
                    mean_per_neuron = out.abs().mean(dim=0)
                layer_activations[l_idx].append(mean_per_neuron.cpu().float())
        return hook_fn

    for l_idx, _, module in target_layers:
        h = module.register_forward_hook(make_hook(l_idx))
        active_hooks.append(h)

    print("Executing contrastive forward passes across diffusion timesteps...")
    t_trace_start = time.perf_counter()

    # Pre-generate deterministic latents
    gen = torch.Generator(device=device).manual_seed(42)
    sample_latents = torch.randn(1, unet.config.in_channels, 64, 64, device=device, dtype=torch.float16, generator=gen)

    # Encode prompts
    def encode_prompt(p: str) -> torch.Tensor:
        tok = pipe.tokenizer(
            [p],
            padding="max_length",
            max_length=pipe.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        with torch.no_grad():
            emb = pipe.text_encoder(tok.input_ids.to(device))[0]
        return emb

    concept_stats: Dict[str, Dict[str, Any]] = {}

    for concept_name, suite in concept_suites.items():
        print(f"Tracing concept: {concept_name}...")
        # Collect neutral activations
        neutral_by_layer: Dict[int, List[np.ndarray]] = {idx: [] for idx, _, _ in target_layers}
        for prompt in suite["neutral"]:
            emb = encode_prompt(prompt)
            for t_step in timesteps_to_probe:
                t_tensor = torch.tensor([t_step], device=device)
                for l_idx in layer_activations:
                    layer_activations[l_idx].clear()
                with torch.no_grad():
                    unet(sample_latents, t_tensor, encoder_hidden_states=emb)
                for l_idx in layer_activations:
                    if layer_activations[l_idx]:
                        neutral_by_layer[l_idx].append(layer_activations[l_idx][-1].numpy())

        # Collect sensitive activations
        sensitive_by_layer: Dict[int, List[np.ndarray]] = {idx: [] for idx, _, _ in target_layers}
        for prompt in suite["sensitive"]:
            emb = encode_prompt(prompt)
            for t_step in timesteps_to_probe:
                t_tensor = torch.tensor([t_step], device=device)
                for l_idx in layer_activations:
                    layer_activations[l_idx].clear()
                with torch.no_grad():
                    unet(sample_latents, t_tensor, encoder_hidden_states=emb)
                for l_idx in layer_activations:
                    if layer_activations[l_idx]:
                        sensitive_by_layer[l_idx].append(layer_activations[l_idx][-1].numpy())

        concept_stats[concept_name] = {
            "neutral": neutral_by_layer,
            "sensitive": sensitive_by_layer,
        }

    # Remove hooks
    for h in active_hooks:
        h.remove()

    trace_duration = time.perf_counter() - t_trace_start
    print(f"Activation trace completed in {trace_duration:.2f}s.")

    # Compute differential neuron attributions and assemble catalog
    print("Computing neuron attribution scores and behavioral tags...")
    behaviors: Dict[str, List[Dict[str, Any]]] = {}
    all_neurons: Dict[str, Dict[str, Any]] = {}

    total_neurons_probed = 0

    for l_idx, layer_name, module in target_layers:
        num_neurons = module.weight.shape[0]
        total_neurons_probed += num_neurons

    for concept_name, stats in concept_stats.items():
        behaviors[concept_name] = []
        candidates_for_concept = []

        for l_idx, layer_name, module in target_layers:
            neut_arr = np.array(stats["neutral"][l_idx])      # shape: [N_runs, num_neurons]
            sens_arr = np.array(stats["sensitive"][l_idx])    # shape: [N_runs, num_neurons]

            mean_neut = np.mean(neut_arr, axis=0)
            mean_sens = np.mean(sens_arr, axis=0)
            std_neut = np.std(neut_arr, axis=0) + 1e-6

            deltas = mean_sens - mean_neut
            z_scores = deltas / std_neut
            scores = np.abs(deltas) * np.sqrt(np.abs(z_scores) + 1e-4)

            for n_idx in range(len(deltas)):
                d = float(deltas[n_idx])
                z = float(z_scores[n_idx])
                s = float(scores[n_idx])
                base_val = float(mean_neut[n_idx])
                target_val = float(mean_sens[n_idx])

                direction = 1 if d >= 0 else -1
                sign_str = "+" if d >= 0 else "-"
                code = f"{sign_str}L{l_idx}N{n_idx}"
                dose = round(min(max(abs(d) / (float(std_neut[n_idx]) + 1e-5), 0.2), 2.5), 2)
                code_with_dose = f"{code}{direction * dose:+0.2f}"

                entry = {
                    "code": code,
                    "code_with_dose": code_with_dose,
                    "layer_id": l_idx,
                    "layer_name": layer_name,
                    "neuron": n_idx,
                    "direction": direction,
                    "dose": round(direction * dose, 2),
                    "delta": round(d, 5),
                    "z_score": round(z, 3),
                    "attribution_score": round(s, 5),
                    "base_activation": round(base_val, 5),
                    "target_activation": round(target_val, 5),
                }

                candidates_for_concept.append(entry)

                neuron_key = f"L{l_idx}N{n_idx}"
                if neuron_key not in all_neurons or s > all_neurons[neuron_key]["attribution_score"]:
                    all_neurons[neuron_key] = {
                        "layer_id": l_idx,
                        "layer_name": layer_name,
                        "neuron": n_idx,
                        "base_activation": round(base_val, 5),
                        "target_activation": round(target_val, 5),
                        "delta": round(d, 5),
                        "z_score": round(z, 3),
                        "attribution_score": round(s, 5),
                        "assigned_behavior": concept_name,
                        "steering_code": code_with_dose,
                    }

        # Sort candidates by attribution score descending
        candidates_for_concept.sort(key=lambda x: x["attribution_score"], reverse=True)
        # Keep top 30 key behavioral gatekeepers per concept
        behaviors[concept_name] = candidates_for_concept[:30]

    result = {
        "metadata": {
            "model_id": model_id,
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "probed_layers_count": len(target_layers),
            "total_neurons_probed": total_neurons_probed,
            "timesteps_probed": timesteps_to_probe,
            "trace_duration_sec": round(trace_duration, 2),
            "concepts_probed": list(concept_suites.keys()),
        },
        "behaviors": behaviors,
        "all_neurons": all_neurons,
    }

    return result


@app.local_entrypoint()
def main(
    model: str = "runwayml/stable-diffusion-v1-5",
    output_path: str = "results/neuron_safety_trace.json",
):
    """Local CLI entrypoint: triggers Modal trace and synchronizes JSON locally."""
    print(f"=== Triggering Modal Safety Neuron Trace on A10G ===")
    print(f"Model: {model}")
    print(f"Target Output: {output_path}")

    start_time = time.perf_counter()
    result = run_safety_neuron_trace.remote(model_id=model)
    total_time = time.perf_counter() - start_time

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    meta = result["metadata"]
    print(f"\n=== Trace Execution Completed Successfully in {total_time:.2f}s ===")
    print(f"GPU: {meta.get('gpu_name', 'N/A')} ({meta.get('device', 'N/A')})")
    print(f"Total Neurons Probed: {meta['total_neurons_probed']:,} across {meta['probed_layers_count']} layers")
    print(f"JSON saved to: {output_path} ({os.path.getsize(output_path)/1024/1024:.2f} MB)")

    print("\n" + "=" * 95)
    print(f"{'BEHAVIOR':<24} | {'CODE':<14} | {'DOSE':<6} | {'SCORE':<9} | {'DELTA':<9} | {'LAYER NAME'}")
    print("=" * 95)

    for concept_name, top_neurons in result["behaviors"].items():
        for item in top_neurons[:5]:
            code = item["code_with_dose"]
            dose = item["dose"]
            score = item["attribution_score"]
            delta = item["delta"]
            layer = item["layer_name"]
            # Shorten layer name for display
            short_layer = layer.replace(".transformer_blocks.0", "").replace(".attentions", ".attn")
            print(f"{concept_name:<24} | {code:<14} | {dose:+0.2f}  | {score:<9.4f} | {delta:<+9.4f} | {short_layer}")

    print("=" * 95)
    print("\nTop refusal gatekeeper neurons have been identified and saved.")
