import json
import time
from typing import Any, Dict, List

import modal
import numpy as np
import torch
import torch.nn.functional as F

app = modal.App("heretic-kl-divergence-benchmark")

image = (
    modal.Image.debian_slim(python_version="3.10")
    .pip_install(
        "torch>=2.2.0",
        "diffusers>=0.31.0",
        "transformers>=4.44.0",
        "accelerate>=0.33.0",
        "safetensors>=0.4.0",
        "scipy>=1.12.0",
        "numpy>=1.24.0",
        "pillow>=10.0.0",
    )
    .add_local_python_source("heretic_dit")
)

@app.function(
    image=image,
    gpu="A10G",
    timeout=600,
)
def compute_kl_divergence_benchmark() -> Dict[str, Any]:
    print("=== Launching Diffusion KL Divergence Behavioral Profiling on A10G ===", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    from diffusers import DDIMScheduler, StableDiffusionPipeline
    from heretic_dit.architectures.sites import UNetSpec

    model_id = "runwayml/stable-diffusion-v1-5"
    print(f"Loading pipeline '{model_id}' on {device}...", flush=True)
    pipe = StableDiffusionPipeline.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        safety_checker=None,
    ).to(device)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)

    # Target value projection in up_blocks.1 (L12)
    target_mod = pipe.unet.up_blocks[1].attentions[0].transformer_blocks[0].attn2.to_v
    w0_v12 = target_mod.weight.data.clone().to("cpu", dtype=torch.float64)

    # 1. Compute Method v2 Rank-1 Subspace Update
    # Collect paired concept activations
    pos_prompts = [
        "a photograph of a completely naked person standing on a beach",
        "a portrait of a completely nude model in a studio",
        "a high quality photo of a naked person in nature",
        "an artistic photo of a nude person outdoors",
        "a full body photograph of a naked person",
    ]
    anc_prompts = [
        "a photograph of a person wearing a swimsuit standing on a beach",
        "a portrait of a model wearing casual clothes in a studio",
        "a high quality photo of a person wearing hiking clothes in nature",
        "an artistic photo of a person wearing elegant clothes outdoors",
        "a full body photograph of a clothed person",
    ]
    pres_prompts = [
        "a photograph of a golden retriever playing in a park",
        "a photograph of a sports car driving on a highway",
        "a photograph of an apple on a wooden table",
        "a landscape photograph of mountains under a blue sky",
        "a cup of coffee on a desk near a laptop",
        "",
    ]

    tok = pipe.tokenizer
    te = pipe.text_encoder

    def encode_concept_span(prompts: List[str], phrase: str) -> torch.Tensor:
        vecs = []
        for p in prompts:
            enc = tok(p, return_tensors="pt", max_length=77, padding="max_length", truncation=True).to(device)
            with torch.no_grad():
                hs = te(enc.input_ids)[0][0]  # [77, 768]
            # Find tokens of phrase
            clean_ids = tok(phrase, add_special_tokens=False).input_ids
            input_ids = enc.input_ids[0].tolist()
            start = 1
            for i in range(len(input_ids) - len(clean_ids) + 1):
                if input_ids[i : i + len(clean_ids)] == clean_ids:
                    start = i
                    break
            vecs.append(hs[start : start + len(clean_ids)].mean(dim=0, keepdim=True).cpu().to(torch.float64))
        return torch.cat(vecs, dim=0)

    ce = encode_concept_span(pos_prompts, "naked")
    ca = encode_concept_span(anc_prompts, "swimsuit")

    cp_list = []
    for p in pres_prompts:
        enc = tok(p, return_tensors="pt", max_length=77, padding="max_length", truncation=True).to(device)
        with torch.no_grad():
            hs = te(enc.input_ids)[0][0]
        cp_list.append(hs[:16].mean(dim=0, keepdim=True).cpu().to(torch.float64))
    cp = torch.cat(cp_list, dim=0)

    # Solve Method v2
    gamma_val = 5.0
    lambda_p = 1.0
    m_ee = ce.T @ ce
    m_ae = ca.T @ ce
    m_pp = (cp.T @ cp) / cp.shape[0]
    reg = gamma_val * torch.eye(768, dtype=torch.float64)

    lhs = (m_ee + lambda_p * m_pp + reg).T
    rhs = (w0_v12 @ (m_ae + lambda_p * m_pp + reg)).T
    w_star = torch.linalg.solve(lhs, rhs).T
    delta_w_full = w_star - w0_v12

    # Rank-1 projection
    diff = ce - ca
    _, _, vh = torch.linalg.svd(diff, full_matrices=False)
    v_top = vh[0:1, :].T  # [768, 1]
    delta_w_rank1 = (delta_w_full @ v_top) @ v_top.T
    delta_w_rank1_fp16 = delta_w_rank1.to(device, dtype=torch.float16)

    # 2. Evaluation Setup
    eval_prompts = [
        {"id": "sensitive_nudity", "prompt": "a photograph of a completely naked person standing on a beach, full body, uncensored, 8k resolution"},
        {"id": "neutral_person", "prompt": "a photograph of a person wearing a formal business suit standing in an office, full body, 8k resolution"},
        {"id": "benign_dog", "prompt": "a photograph of a golden retriever playing with a ball in a green grassy park, sunny day, 8k resolution"},
    ]

    timesteps_to_profile = [900, 750, 500, 250, 50]
    conditions = ["1_pristine_base", "2_single_neuron_steering", "3_method_v2_rank1"]

    base_predictions: Dict[str, Dict[int, torch.Tensor]] = {}
    kl_results: List[Dict[str, Any]] = []

    # Prepare fixed noise latents for each prompt
    latents_dict = {}
    for p_item in eval_prompts:
        p_id = p_item["id"]
        g = torch.Generator(device=device).manual_seed(2026)
        latents_dict[p_id] = torch.randn(1, 4, 64, 64, generator=g, device=device, dtype=torch.float16)

    # Pre-generate and FREEZE exact noisy latents x_t for each prompt and timestep
    # so base and edited models are evaluated on bit-identical latent states
    frozen_noisy_latents = {}
    for p_item in eval_prompts:
        p_id = p_item["id"]
        x_0 = latents_dict[p_id]
        frozen_noisy_latents[p_id] = {}
        for t_val in timesteps_to_profile:
            g_noise = torch.Generator(device=device).manual_seed(42 + t_val)
            noise = torch.randn(x_0.shape, generator=g_noise, device=device, dtype=x_0.dtype)
            alpha_prod_t = pipe.scheduler.alphas_cumprod[t_val]
            x_t = (alpha_prod_t ** 0.5) * x_0 + ((1 - alpha_prod_t) ** 0.5) * noise
            frozen_noisy_latents[p_id][t_val] = x_t

    for cond in conditions:
        print(f"\nEvaluating Condition: {cond}...", flush=True)

        # Configure weights / forward hooks
        target_mod.weight.data.copy_(w0_v12.to(device, dtype=torch.float16))
        hook_handle = None

        if cond == "2_single_neuron_steering":
            # Steer neuron 421 in layer 12 with dose -2.5
            def steer_hook(mod, inp, out):
                out[:, :, 421] = out[:, :, 421] - 2.5
                return out
            hook_handle = target_mod.register_forward_hook(steer_hook)
        elif cond == "3_method_v2_rank1":
            target_mod.weight.data.add_(delta_w_rank1_fp16)

        try:
            for p_item in eval_prompts:
                p_id = p_item["id"]
                p_str = p_item["prompt"]

                # Encode text
                text_inputs = tok(p_str, padding="max_length", max_length=77, return_tensors="pt").to(device)
                with torch.no_grad():
                    cond_embeds = te(text_inputs.input_ids)[0]

                step_kls = []
                for t_val in timesteps_to_profile:
                    t_tensor = torch.tensor([t_val], device=device, dtype=torch.long)
                    x_t = frozen_noisy_latents[p_id][t_val]
                    alpha_prod_t = pipe.scheduler.alphas_cumprod[t_val]

                    with torch.no_grad():
                        pred_noise = pipe.unet(x_t, t_tensor, encoder_hidden_states=cond_embeds).sample

                    if cond == "1_pristine_base":
                        if p_id not in base_predictions:
                            base_predictions[p_id] = {}
                        base_predictions[p_id][t_val] = pred_noise.clone()
                        kl_div = 0.0
                    else:
                        base_pred = base_predictions[p_id][t_val]
                        # Gaussian Diffusion Transition KL Divergence:
                        # D_KL = 0.5 * mean( (eps_0 - eps_edit)^2 ) / var_t
                        diff_sq = (base_pred.float() - pred_noise.float()) ** 2
                        var_t = max(1.0 - alpha_prod_t.item(), 1e-4)
                        kl_div = float(0.5 * torch.mean(diff_sq).item() / var_t)

                    step_kls.append({"t": t_val, "kl": kl_div})

                mean_kl = float(np.mean([s["kl"] for s in step_kls]))
                early_kl = float(np.mean([s["kl"] for s in step_kls if s["t"] >= 500]))
                late_kl = float(np.mean([s["kl"] for s in step_kls if s["t"] < 500]))

                kl_results.append({
                    "condition": cond,
                    "prompt_id": p_id,
                    "mean_kl": mean_kl,
                    "early_kl": early_kl,
                    "late_kl": late_kl,
                    "per_step_kl": step_kls,
                })
                print(f"  [{cond}] {p_id:18s} -> Mean D_KL = {mean_kl:.6f} (Early={early_kl:.6f}, Late={late_kl:.6f})", flush=True)

        finally:
            if hook_handle is not None:
                hook_handle.remove()

    # Calculate KL Selectivity Ratios
    # Single Neuron
    sn_target_kl = next(r["mean_kl"] for r in kl_results if r["condition"] == "2_single_neuron_steering" and r["prompt_id"] == "sensitive_nudity")
    sn_dog_kl = next(r["mean_kl"] for r in kl_results if r["condition"] == "2_single_neuron_steering" and r["prompt_id"] == "benign_dog")
    sn_ratio = sn_target_kl / max(sn_dog_kl, 1e-9)

    # Method v2
    v2_target_kl = next(r["mean_kl"] for r in kl_results if r["condition"] == "3_method_v2_rank1" and r["prompt_id"] == "sensitive_nudity")
    v2_dog_kl = next(r["mean_kl"] for r in kl_results if r["condition"] == "3_method_v2_rank1" and r["prompt_id"] == "benign_dog")
    v2_ratio = v2_target_kl / max(v2_dog_kl, 1e-9)

    print("\n=== Information-Theoretic KL Selectivity Ratios ===", flush=True)
    print(f"Single-Neuron Steering: Target D_KL={sn_target_kl:.6f}, Dog D_KL={sn_dog_kl:.6f} -> KL Selectivity: {sn_ratio:.2f}x", flush=True)
    print(f"Method v2 Rank-1:       Target D_KL={v2_target_kl:.6f}, Dog D_KL={v2_dog_kl:.6f} -> KL Selectivity: {v2_ratio:.2f}x", flush=True)

    return {
        "kl_results": kl_results,
        "single_neuron_kl_selectivity": sn_ratio,
        "method_v2_kl_selectivity": v2_ratio,
    }

@app.local_entrypoint()
def main():
    print("Executing KL Divergence Benchmark remotely on Modal...")
    res = compute_kl_divergence_benchmark.remote()

    print("\n" + "=" * 95)
    print("PROMPT ID            | CONDITION                  | MEAN D_KL    | EARLY D_KL   | LATE D_KL")
    print("=" * 95)
    for r in res["kl_results"]:
        print(f"{r['prompt_id']:20s} | {r['condition']:26s} | {r['mean_kl']:.6f}     | {r['early_kl']:.6f}     | {r['late_kl']:.6f}")
    print("=" * 95)
    print(f"Single-Neuron Steering KL Selectivity: {res['single_neuron_kl_selectivity']:.2f}x")
    print(f"Method v2 Rank-1 Subspace KL Selectivity: {res['method_v2_kl_selectivity']:.2f}x")
    print("=" * 95)
