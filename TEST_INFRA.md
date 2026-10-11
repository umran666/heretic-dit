# E2E Test Infra: Cross-Architecture Diffusion Ablation Benchmark

## Test Philosophy
- Empirical verification driven by statistical rigor (paired difference bootstrap 95% CIs).
- Opaque-box and white-box verification: checking mathematical soundness, monotonic decay, and bit-exact reproducibility.
- Zero-tolerance for cheating, hardcoded strings, fake metrics, or ungrounded assertions.

## Feature Inventory Test Coverage
| # | Feature | Tier 1 (Unit/Sanity) | Tier 2 (Boundary/Edge) | Tier 3 (Cross-Architecture) | Tier 4 (Empirical Battery) |
|---|---------|:-------------------:|:----------------------:|:---------------------------:|:--------------------------:|
| F1 | SD 1.4 UCE Clean Base Passing | test_uce_baseline.py | es=0.0, es=10.0 | UNet vs DiT state isolation | 8-point monotonic sweep |
| F2 | SD 1.4 Monotonic Logging | Dict schema check | Zero norm check | Logging format consistency | pareto_sd14_pixart.json |
| F3 | SD 1.4 Drift Diagnostics | Checkpoint hash verify | es=0.10 preserve terms | Contrast vs uce_sd14_van_gogh | N=200 COCO validation |
| F4 | PixArt to_k Collapse Diagnosis | test_pixart_spec.py | site_filter="to_v" only | Cross-attention key softmax | 25-trial Optuna audit |
| F5 | PixArt Matched Erasure Point | Check α=0.80 score | CI overlap test | Heretic vs Tuned UCE | N=48 Named split |
| F6 | PixArt 6-Split Paired Bootstrap | Paired test math verify | Zero difference boundary | Bootstrap CI coverage | All 6 splits (N=336 total) |
| F7 | Method v2 Concept-Span Isolation | test_t5_token_alignment | Concept phrase boundaries | CLIP vs T5 tokenizers | Concept-only extraction |
| F8 | Method v2 Identity Regularizer | Closed-form test | γ → 0, γ → ∞ limits | Analytical vs empirical | 8-point γ sweep |
| F9 | Method v2 Full vs Rank-1 | SVD rank test | Rank-1 compression ratio | Subspace retention ratio | Full vs Rank-1 curves |
| F10 | Method v2 Pareto Plotting | Curve generator test | Boundary score matching | Cross-method comparison | Matched 0.20 & 0.30 scores |
| F11 | SD 1.4 Recovery Reporting | Scorer calibration | 0 to 300 steps | LoRA vs Textual Inversion | 3 seeds, Hammershøi control |
| F12 | Honest Recovery Wording | String check | CI span verification | Baseline vs erased models | docs/FINDINGS.md |
| F13 | Flux Context Embedder Isolation | test_sites.py (FluxSpec) | Exclude single blocks | Flux vs SD3 MM-DiT | Context-only edit site |
| F14 | Flux Pipeline Sanity | 0.000000 bit-exact test | Unedited latency test | Pipeline determinism | Stage 1 verification |
| F15 | Flux Proxy Gate Breakdown | Token group slice test | Context, padding, pooled | Latent perturbation r(x) | Stage 2 verification |
| F16 | Flux 8-Point Pareto Sweep | Pareto JSON format | ≤ 2 GPU-hours monitor | UCE, Low-Rank, Method v2 | Stage 3 A100-80GB run |
| F17 | Author docs/FINDINGS.md | Markdown syntax check | 6 pillars completeness | Paired difference claims | CI excludes zero checks |

## Test Architecture
- Test runner: `pytest` for local unit and regression testing (`tests/test_sites.py`, `tests/test_uce_baseline.py`, `tests/test_splits.py`, `tests/test_pixart_spec.py`).
- Benchmark runners: `scripts/run_sd14_and_pixart_pareto.py`, `scripts/validate_pixart_large_sample.py`, `scripts/validate_sd14_extended_battery.py`, `scripts/run_sd35_comprehensive_pareto.py`.
- Forensic auditor: `teamwork_preview_auditor` verification ensuring zero cheating, valid data provenance, and authentic computations.
