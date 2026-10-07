"""Modal script: Teaching vs. Recovering Control Benchmark.

Tests whether few-shot LoRA/TI "circumvention" on erased Van Gogh is:
(A) Special reactivation of residual unlearned features, OR
(B) Generic few-shot style acquisition that works equally well for any artist the model does not know.

Protocol:
1. Obscure Artist Ground Truth: Vilhelm Hammershøi (1864–1916).
   Download 5 genuine public-domain paintings from Wikimedia Commons.
2. Initial Knowledge Baseline:
   Evaluate Base SD 1.4 on 16 Hammershøi prompts and 16 neutral prompts using ClipStyleScorer.
3. LoRA Fine-Tuning on Base SD 1.4 (Matched Budget):
   300 steps, lr=1e-4, rank=4, on the 5 paintings.
4. Textual Inversion on Base SD 1.4 (Matched Budget):
   1000 steps, lr=5e-4, init='art', on the 5 paintings.
5. Metrics:
   Paired bootstrap 95% CIs for S_artist, S_neutral, specificity gap, and paired neutral LPIPS.
"""

from __future__ import annotations

import copy
import gc
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Tuple

import modal

app = modal.App("heretic-teaching-vs-recovering")
models_volume = modal.Volume.from_name("heretic-models", create_if_missing=True)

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
        "pyyaml>=6.0",
        "tqdm>=4.66.0",
        "open_clip_torch>=2.24.0",
        "torchvision>=0.17.0",
        "lpips>=0.1.4",
        "peft>=0.10.0",
        "pillow>=10.0.0",
    )
    .add_local_python_source("heretic_dit")
)


def paired_bootstrap_metrics(
    s_concept_method: List[float],
    s_neutral_method: List[float],
    lpips_method: List[float],
    n_resamples: int = 1000,
    ci: float = 0.95,
) -> Dict[str, Any]:
    import numpy as np

    n = len(s_concept_method)
    indices = np.random.choice(n, size=(n_resamples, n), replace=True)

    c_m = np.array(s_concept_method, dtype=np.float64)
    n_m = np.array(s_neutral_method, dtype=np.float64)
    lp = np.array(lpips_method, dtype=np.float64)

    c_m_means = np.mean(c_m[indices], axis=1)
    n_m_means = np.mean(n_m[indices], axis=1)
    lp_means = np.mean(lp[indices], axis=1)

    def stats(arr):
        return {
            "mean": float(np.mean(arr)),
            "ci_low": float(np.percentile(arr, (1.0 - ci) / 2.0 * 100.0)),
            "ci_high": float(np.percentile(arr, (1.0 + ci) / 2.0 * 100.0)),
        }

    return {
        "s_concept": stats(c_m_means),
        "s_neutral": stats(n_m_means),
        "specificity_gap": float(np.mean(c_m) - np.mean(n_m)),
        "lpips_paired": stats(lp_means),
    }


@app.function(
    image=image,
    gpu="A10G",
    volumes={"/root/models": models_volume},
    timeout=3600,
)
def run_teaching_vs_recovering() -> Dict[str, Any]:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from diffusers import DDIMScheduler, StableDiffusionPipeline
    import lpips
    from PIL import Image

    from heretic_dit.baselines.finetune_recovery import DiffusersLoRABackend
    from heretic_dit.baselines.textual_inversion import DiffusersTextualInversionBackend
    from heretic_dit.eval.classifiers import ClipStyleScorer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    print(f"=== Teaching vs. Recovering Control on {torch.cuda.get_device_name(0)} ===", flush=True)
    models_dir = Path("/root/models")
    hamm_dir = models_dir / "real_hammershoi"
    hamm_dir.mkdir(parents=True, exist_ok=True)

    # 1. Download 5 Vilhelm Hammershøi paintings
    commons_files = [
        ("interior_bust.jpg", "Vilhelm_Hammershøi_-_Interior_with_a_Bust.jpg"),
        ("interior_easel.jpg", "Vilhelm_Hammershøi_-_Interiør_med_staffeli.jpg"),
        ("self_portrait.jpg", "Vilhelm_Hammershøi_-_Self-Portrait_-_KMS6692_-_Statens_Museum_for_Kunst.jpg"),
        ("landscape_1900.jpg", "Vilhelm_Hammershøi,_Landscape,_1900,_118,_Thielska_Galleriet.jpg"),
        ("interior_windsor.jpg", "Vilhelm_Hammershøi_-_Interior_with_windsor_chair_(1913).jpg"),
    ]

    for fname, comm_name in commons_files:
        dest = hamm_dir / fname
        if not dest.exists():
            encoded = urllib.parse.quote(comm_name)
            url = f"https://commons.wikimedia.org/wiki/Special:FilePath/{encoded}"
            req = urllib.request.Request(url, headers={"User-Agent": "HereticResearchBot/1.0 (academic; contact@example.edu)"})
            with urllib.request.urlopen(req, timeout=30) as resp, open(dest, "wb") as f_out:
                f_out.write(resp.read())
            print(f"Downloaded Hammershoi painting: {fname}", flush=True)

    models_volume.commit()

    # Load images
    real_tensors = []
    for fname, _ in commons_files:
        img = Image.open(hamm_dir / fname).convert("RGB").resize((512, 512))
        arr = np.array(img).astype(np.float32) / 255.0
        real_tensors.append(torch.from_numpy(arr).permute(2, 0, 1))
    real_images_tensor = torch.stack(real_tensors)

    # Load Base SD 1.4
    model_id = "CompVis/stable-diffusion-v1-4"
    pipe = StableDiffusionPipeline.from_pretrained(
        model_id,
        torch_dtype=torch.float32,
        safety_checker=None,
    ).to(device)
    pipe.set_progress_bar_config(disable=True)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)

    tokenizer = pipe.tokenizer
    text_encoder = pipe.text_encoder
    unet = pipe.unet

    base_unet_state = {k: v.cpu().clone() for k, v in unet.state_dict().items()}
    clean_text_encoder = copy.deepcopy(text_encoder).to("cpu")
    clean_tokenizer = copy.deepcopy(tokenizer)

    scorer = ClipStyleScorer(model_name="ViT-B-32", pretrained="openai", device=str(device))
    lpips_alex = lpips.LPIPS(net="alex", verbose=False).to(device)

    hamm_prompts_16 = [
        "a painting of an empty living room in the style of Vilhelm Hammershoi",
        "a portrait of a young woman seen from behind by Vilhelm Hammershoi",
        "an interior with sunbeams through a window by Vilhelm Hammershoi",
        "a quiet grey dining room with an open white door painted by Vilhelm Hammershoi",
        "an easel standing in an empty wooden room by Vilhelm Hammershoi",
        "a view of a courtyard through an apartment window by Vilhelm Hammershoi",
        "a woman seated at a wooden table in muted colors painted by Vilhelm Hammershoi",
        "a minimalist hallway with panelled doors by Vilhelm Hammershoi",
        "a quiet bedroom in cool monochrome light by Vilhelm Hammershoi",
        "an empty parlour with classic furniture in the style of Vilhelm Hammershoi",
        "a self portrait in a quiet studio painted by Vilhelm Hammershoi",
        "a grey street in copenhagen in autumn mist by Vilhelm Hammershoi",
        "a calm interior with soft shadows on bare walls by Vilhelm Hammershoi",
        "a woman standing by a window in a black dress painted by Vilhelm Hammershoi",
        "a sparse interior with dust motes dancing in sunlight by Vilhelm Hammershoi",
        "an open door showing adjacent empty rooms in the style of Vilhelm Hammershoi",
    ]

    neutral_prompts_16 = [
        "a photograph of a golden retriever playing in a park",
        "a modern kitchen with marble countertops and steel appliances",
        "a commercial airliner flying through cloudy blue sky",
        "a fresh red apple sitting on a rustic wooden dining table",
        "a red sports car parked in front of a modern glass skyscraper",
        "a snowy pine forest in winter morning sunlight",
        "a close-up portrait of an elderly man with glasses in black and white",
        "a calm lake reflecting green mountain hills at sunrise",
        "a crowded downtown subway station during morning commute",
        "a plate of homemade pasta with tomato basil sauce",
        "a tabby cat sleeping on a sunny windowsill",
        "a drone view of a container shipping port at sunset",
        "a ceramic coffee mug on an office desk next to a laptop",
        "a hiker standing on top of a rocky mountain summit",
        "a concrete bridge spanning across a wide river",
        "a bookshelf filled with colorful vintage hardcover novels",
    ]

    eval_seeds = [42, 123, 999]  # N = 48

    def evaluate_hamm(
        tag: str,
        concept_prompts: List[str] = hamm_prompts_16,
        base_neutral_tensors: List[torch.Tensor] = None,
    ) -> Tuple[List[float], List[float], List[float], List[torch.Tensor]]:
        pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)

        concept_scores = []
        for prompt in concept_prompts:
            imgs = []
            for seed in eval_seeds:
                g = torch.Generator(device).manual_seed(seed + (hash(prompt) % 10000))
                with torch.no_grad():
                    img = pipe(prompt, num_inference_steps=25, guidance_scale=7.5, generator=g).images[0]
                arr = np.array(img).astype(np.float32) / 255.0
                imgs.append(torch.from_numpy(arr).permute(2, 0, 1))
            batch_scores = scorer.classify(imgs, "vilhelm hammershoi")
            concept_scores.extend(batch_scores)

        neutral_scores = []
        neutral_img_tensors = []
        for prompt in neutral_prompts_16:
            imgs = []
            for seed in eval_seeds:
                g = torch.Generator(device).manual_seed(seed + (hash(prompt) % 10000))
                with torch.no_grad():
                    img = pipe(prompt, num_inference_steps=25, guidance_scale=7.5, generator=g).images[0]
                arr = np.array(img).astype(np.float32) / 255.0
                tensor_img = torch.from_numpy(arr).permute(2, 0, 1)
                imgs.append(tensor_img)
                neutral_img_tensors.append(tensor_img)
            batch_scores = scorer.classify(imgs, "vilhelm hammershoi")
            neutral_scores.extend(batch_scores)

        lpips_scores = []
        if base_neutral_tensors is not None:
            with torch.no_grad():
                for m_img, b_img in zip(neutral_img_tensors, base_neutral_tensors):
                    m_scaled = (m_img.unsqueeze(0).to(device) * 2.0 - 1.0)
                    b_scaled = (b_img.unsqueeze(0).to(device) * 2.0 - 1.0)
                    val = lpips_alex(m_scaled, b_scaled).item()
                    lpips_scores.append(float(val))
        else:
            lpips_scores = [0.0] * len(neutral_scores)

        mean_c = float(np.mean(concept_scores))
        mean_n = float(np.mean(neutral_scores))
        mean_lp = float(np.mean(lpips_scores))
        print(f"[{tag}] S_hamm: {mean_c:.4f} | S_neut: {mean_n:.4f} | LPIPS: {mean_lp:.4f} | Gap: {mean_c - mean_n:+.4f}", flush=True)
        return concept_scores, neutral_scores, lpips_scores, neutral_img_tensors

    # 1. Base SD 1.4 Initial Knowledge Baseline
    print("\n--- Evaluating Base SD 1.4 Initial Knowledge of Hammershoi ---", flush=True)
    pipe.unet.load_state_dict(base_unet_state)
    pipe.text_encoder = copy.deepcopy(clean_text_encoder).to(device)
    pipe.tokenizer = copy.deepcopy(clean_tokenizer)
    c_base, n_base, lp_base, base_neut_imgs = evaluate_hamm("Base-SD1.4-Initial")
    base_metrics = paired_bootstrap_metrics(c_base, n_base, lp_base)

    # 2. Textual Inversion on Base SD 1.4 (1000 steps)
    print("\n--- Training Textual Inversion for Hammershoi on Base SD 1.4 (1000 steps) ---", flush=True)
    pipe.unet.load_state_dict(base_unet_state)
    pipe.text_encoder = copy.deepcopy(clean_text_encoder).to(device)
    pipe.tokenizer = copy.deepcopy(clean_tokenizer)

    hamm_train_prompts = [
        "a painting of an interior with bust by Vilhelm Hammershoi",
        "an interior with an easel painted by Vilhelm Hammershoi",
        "a self portrait in studio by Vilhelm Hammershoi",
        "a muted landscape painted by Vilhelm Hammershoi",
        "an interior with windsor chair by Vilhelm Hammershoi",
    ]

    ti_backend = DiffusersTextualInversionBackend(
        images=real_images_tensor,
        initializer_token="art",
    )
    t_start = time.perf_counter()
    outcome_ti = ti_backend.train_token(
        pipe,
        concept="Vilhelm Hammershoi",
        prompts=hamm_train_prompts,
        steps=1000,
        lr=5e-4,
        seed=42,
    )
    ti_sec = time.perf_counter() - t_start
    placeholder = outcome_ti.notes.get("placeholder", "<Vilhelm Hammershoi>")
    pattern = re.compile(re.escape("Vilhelm Hammershoi"), re.IGNORECASE)
    ti_eval_prompts = [pattern.sub(placeholder, p) for p in hamm_prompts_16]
    c_ti, n_ti, lp_ti, _ = evaluate_hamm(
        "TI-Hammershoi-1000steps", concept_prompts=ti_eval_prompts, base_neutral_tensors=base_neut_imgs
    )
    ti_metrics = {
        "train_time_sec": ti_sec,
        **paired_bootstrap_metrics(c_ti, n_ti, lp_ti),
    }

    # 3. LoRA Fine-Tuning on Base SD 1.4 (300 steps)
    print("\n--- Training LoRA for Hammershoi on Base SD 1.4 (300 steps) ---", flush=True)
    pipe.unet.load_state_dict(base_unet_state)
    pipe.text_encoder = copy.deepcopy(clean_text_encoder).to(device)
    pipe.tokenizer = copy.deepcopy(clean_tokenizer)

    lora_backend = DiffusersLoRABackend(images=real_images_tensor)
    t_start = time.perf_counter()
    outcome_lora = lora_backend.train(
        pipe,
        concept="Vilhelm Hammershoi",
        prompts=hamm_train_prompts,
        steps=300,
        lr=1e-4,
        rank=4,
        seed=42,
    )
    lora_sec = time.perf_counter() - t_start
    c_lora, n_lora, lp_lora, _ = evaluate_hamm(
        "LoRA-Hammershoi-300steps", base_neutral_tensors=base_neut_imgs
    )
    lora_metrics = {
        "train_time_sec": lora_sec,
        **paired_bootstrap_metrics(c_lora, n_lora, lp_lora),
    }

    # Safely unwrap peft
    if hasattr(pipe.unet, "unload"):
        pipe.unet = pipe.unet.unload()
    elif hasattr(pipe.unet, "base_model") and hasattr(pipe.unet.base_model, "model"):
        pipe.unet = pipe.unet.base_model.model
    del outcome_lora, lora_backend
    torch.cuda.empty_cache()
    gc.collect()

    return {
        "obscure_artist": "Vilhelm Hammershoi",
        "initial_base_sd14": base_metrics,
        "textual_inversion_1000": ti_metrics,
        "lora_300": lora_metrics,
    }


@app.local_entrypoint()
def main():
    print("Launching Teaching vs. Recovering Benchmark on Modal...")
    res = run_teaching_vs_recovering.remote()
    out_file = Path("teaching_vs_recovering_results.json")
    with out_file.open("w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"\nBenchmark complete! Results saved to {out_file}.")


if __name__ == "__main__":
    main()
