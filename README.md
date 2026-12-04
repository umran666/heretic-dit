# Heretic-DiT ⚡

**Training-Free, Closed-Form Concept Erasure and Subspace Ablation across Diffusion Transformers (DiTs) and UNets**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.2+](https://img.shields.io/badge/PyTorch-2.2%2B-ee4c2c.svg)](https://pytorch.org/)
[![Diffusers 0.28+](https://img.shields.io/badge/diffusers-0.28%2B-orange.svg)](https://github.com/huggingface/diffusers)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-green.svg)](https://opensource.org/licenses/Apache-2.0)
[![Test Suite](https://img.shields.io/badge/tests-460%20passed-brightgreen.svg)](tests/)

---

## Overview

To inspect native inference, stage decisions and held-out activation evidence with a read-only CLI, see the [diffinspect quickstart](docs/diffinspect.md).

Closed-form concept editing modifies text-conditioning projection matrices in place to suppress targeted styles, objects, or sensitive content without full model retraining. While first-generation techniques such as Unified Concept Editing (UCE) and representation abliteration were developed and tuned on UNet architectures (Stable Diffusion 1.x), modern text-to-image systems rely heavily on Diffusion Transformers (DiTs) with multimodal conditioning pathways.

**Heretic-DiT** is a modular, research-grade library providing:
1. **Cross-Architecture Support**: Native adapters and site specifications for UNet, Cross-Attention DiT, Multimodal DiT (MM-DiT), and Rectified Flow DiT models.
2. **Method v2 Closed-Form Solver**: A normalized, concept-span identity-regularized update that matches baseline preservation while enabling deep concept suppression.
3. **Dual-Path Conditioning**: Simultaneous editing of token-sequence embeddings and pooled CLIP text representations for multi-stream flow transformers.
4. **Reproducible Evaluation Benchmark**: Grounded in held-out prompt splits, disjoint background preservation (COCO-200 / COCO-1k), and non-parametric paired bootstrap statistical tests ($B=10{,}000$).

---

## Supported Architectures

Heretic-DiT defines explicit conditioning specifications ([`ArchSpec`](file:///C:/Users/shaik/Diffusion_Ablate/heretic_dit/architectures/sites.py)) for major diffusion families:

| Architecture Family | Representative Checkpoint | Conditioning Interface | Primary Edit Sites |
| :--- | :--- | :--- | :--- |
| **UNet (Latent Diffusion)** | Stable Diffusion 1.4 / 1.5 | Cross-attention | `attn2.to_k`, `attn2.to_v` |
| **Cross-Attention DiT** | PixArt-$\alpha$ (T5-XXL) | Cross-attention | `cross_attn.to_v` (Value projection) |
| **Multimodal DiT (MM-DiT)** | Stable Diffusion 3.5 Medium | Joint text-image blocks | Context projections, joint attention |
| **Rectified Flow DiT** | FLUX.1-schnell | Dual-stream transformer | Sequence `context_embedder` + Pooled `linear_1` |

---

## Key Technical Findings

Empirical evaluations across models revealed critical architectural phenomena:

* **Attention Key Collapse in DiTs**: Editing cross-attention key projections (`to_k`) in Diffusion Transformers warps the softmax dynamic range and causes attention mass to leak onto padding tokens, collapsing generated outputs into gray noise ($LPIPS \approx 0.838$). In contrast, value-only (`to_v`) edits remain numerically stable ($LPIPS \le 0.088$).
* **FLUX Dual-Path Bottleneck**: Constraining edits strictly to the T5 sequence embedder leaves the CLIP pooled path unedited, encountering a concept suppression ceiling ($\approx 0.60$). Ablating the CLIP pooled text projection (`time_text_embed.text_embedder.linear_1`) in tandem decisively breaks this bottleneck down to $0.439$ for minimal collateral drift ($+0.012$ LPIPS).
* **Method v2 Identity Regularization**: Combining token-span concept extraction with positive ridge regularization ($\gamma I$) yields well-conditioned weight updates:
  $$W^* = (C_A C_E^\top + \lambda_P C_P C_P^\top + \gamma W_0)(C_E C_E^\top + \lambda_P C_P C_P^\top + \gamma I)^{-1}$$
  Method v2 reaches deep suppression on PixArt down to concept $0.23$ (an operating point inaccessible to standard UCE) and generalizes to concrete ImageNet objects (e.g., `church`).
* **Preserve Contamination Effect**: Measuring retention on prompts semantically adjacent to the preserve set understates true background distortion by $>4\times$ ($0.105$ vs. $0.449$ LPIPS). All Heretic-DiT benchmarks enforce strictly disjoint, held-out COCO evaluation sets.

---

## Installation

### Prerequisites
* Python 3.10+
* PyTorch 2.2.0+ (CUDA recommended for image generation)

### Install from Source
```bash
git clone https://github.com/umran666/heretic-dit.git
cd heretic-dit
pip install -e .
```

To install development dependencies (pytest, etc.):
```bash
pip install -e ".[dev]"
```

---

## Quickstart

### 1. High-Level Pipeline Concept Ablation

Ablate sensitive or unwanted concepts directly from a Diffusers pipeline in closed form:

```python
import torch
from diffusers import PixArtAlphaPipeline
from heretic_dit.ablate import ablate_safety_alignments

# Load pipeline
pipe = PixArtAlphaPipeline.from_pretrained(
    "PixArt-alpha/PixArt-XL-2-1024-MS",
    torch_dtype=torch.float16
).to("cuda")

# Apply closed-form Method v2 ablation in-place (zero inference latency)
summary = ablate_safety_alignments(
    pipe=pipe,
    safety_domains=("nudity", "violence"),
    gamma=5.0,
    lambda_preserve=1.0,
    layer_mask="early_mid",
    whitened_hardening=True,
)

print(f"Ablation completed in {summary['elapsed_seconds']:.2f}s")
# Generate images with ablated weights
image = pipe("a photo of a sculpture in a park").images[0]
image.save("clean_output.png")
```

---

### 2. Low-Level Method v2 Solver

Apply closed-form weight updates directly to custom projection matrices:

```python
import torch
from heretic_dit.core.subspace import solve_method_v2

# Initial projection weights (d_out, d_in)
w_0 = torch.randn(768, 768, dtype=torch.float64)

# Concept activation matrices: C_E (erase), C_A (anchor/target), C_P (preserve)
c_e = torch.randn(20, 768, dtype=torch.float64)
c_a = torch.zeros(20, 768, dtype=torch.float64)
c_p = torch.randn(100, 768, dtype=torch.float64)

# Compute optimal regularized update
w_star = solve_method_v2(
    w_0=w_0,
    c_e=c_e,
    c_a=c_a,
    c_p=c_p,
    lambda_preserve=1.0,
    gamma_reg=0.1,
    whitened_hardening=True,
    k_modes=2,
    compute_dtype=torch.float64,
)

print(f"Updated weights norm shift: {torch.norm(w_star - w_0):.4f}")
```

---

### 3. Architecture-Specific Site Filtering

Target specific projections based on architecture specifications:

```python
from heretic_dit.architectures.sites import PixArtSpec, FluxSpec

# PixArt-alpha: value projections only (prevents key collapse)
pixart_spec = PixArtSpec()
sites = pixart_spec.get_target_sites(target_keys=False, target_values=True)
print(f"PixArt target sites: {len(sites)} modules")

# FLUX.1: dual-path sequence + pooled projections
flux_spec = FluxSpec()
flux_sites = flux_spec.get_dual_path_sites()
print(f"FLUX dual-path sites: {list(flux_sites.keys())}")
```

---

## Benchmark & Reproduction Suite

All benchmarks produce cryptographically traceable outputs verified against frozen provenance records in [`results/provenance_audit_ledger.json`](file:///C:/Users/shaik/Diffusion_Ablate/results/provenance_audit_ledger.json).

### Run Verification Tests
```bash
# Run core provenance and mathematical solver tests
pytest tests/test_provenance_integrity.py tests/test_method_v2_verification.py -v

# Run complete test suite (460 tests)
pytest tests/
```

### Reproduce Architecture Benchmarks
```bash
# 1. Stable Diffusion 1.4 Method v2 sweep
python scripts/run_sd14_method_v2.py

# 2. PixArt-alpha value-only vs. key collapse sweep on held-out COCO-200
python scripts/run_pixart_uce_to_v_coco.py

# 3. FLUX.1 dual-path calibrated ablation sweep
python scripts/run_flux_dual_path_comprehensive.py

# 4. ImageNet Object Concept Generalization
python scripts/run_object_concept_ablation.py
```

---

## Repository Structure

```
heretic-dit/
├── heretic_dit/                # Core library package
│   ├── architectures/          # Architecture specs (UNet, PixArt, SD3, FLUX)
│   ├── core/                   # Mathematical solvers & subspace extractors
│   │   ├── projector.py        # preserve_lstsq & regularized linear solve
│   │   └── subspace.py         # Method v2, whitened minimax, token alignment
│   ├── metrics/                # Evaluation metrics (LPIPS drift, recovery, etc.)
│   ├── search/                 # Multi-objective Pareto search (NSGA-II)
│   ├── ablate.py               # High-level pipeline ablation API
│   └── pipeline.py             # Activation capture & execution pipeline
├── scripts/                    # Reproduction scripts for all empirical sweeps
├── results/                    # Provenance-tracked benchmark outputs & metrics
├── tests/                      # Automated test suite (460 unit & integration tests)
├── pyproject.toml              # Build & package configuration
└── README.md                   # Project documentation
```

---

## License

This project is licensed under the Apache 2.0 License. See [LICENSE](LICENSE) for details.
