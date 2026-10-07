# Heretic-DiT Engineering Progress

This document tracks progress across all phases of the Heretic-DiT project. Every phase includes test execution results, commit hashes, and an honest status assessment.

---

## Roadmap Overview

| Phase | Description | Status | Test Status | Commit |
|---|---|---|---|---|
| **Phase 0** | Setup and Baseline Audit | **DONE** | 254 passed, 2 skipped | (Current) |
| **Phase 1** | Architecture Site Registry (`ArchSpec`) | PENDING | - | - |
| **Phase 2** | Activation-Based, Token-Aligned Subspace Extraction | PENDING | - | - |
| **Phase 3** | Damage-Minimizing Closed-Form Editor (`preserve_lstsq`) | PENDING | - | - |
| **Phase 4** | Strict Prompt Splits & Leakage Prevention Test | PENDING | - | - |
| **Phase 5** | Comprehensive Evaluation Suite & Calibration Landmarks | PENDING | - | - |
| **Phase 6** | Multi-Objective Optuna Pareto Search | PENDING | - | - |
| **Phase 7** | Benchmark Runs on All 4 Architectures (SD1.4, PixArt, SD3.5, Flux) | PENDING | - | - |
| **Phase 8** | Robustness & Adversarial Recovery Stress Tests | PENDING | - | - |
| **Phase 9** | Reporting (`docs/RESULTS.md` & `README.md`) | PENDING | - | - |

---

## Phase 0: Setup and Audit (Completed)

### 1. Environment Verification
All required dependencies have been installed and verified in Python 3.10:
- `torch`: `2.14.1`
- `diffusers`: `0.41.0`
- `transformers`: `5.10.4`
- `accelerate`: `1.15.0`
- `open_clip_torch`: `3.3.0`
- `lpips`: `0.1.4`
- `torchmetrics`: `1.9.0`
- `torch_fidelity`: `0.4.0`
- `clean-fid` (`cleanfid`): `0.1.35`
- `optuna`: `4.9.0`
- `safetensors`: `0.8.0`
- `pytest`: `9.0.3`

### 2. Existing Test Suite Baseline
Executed baseline test suite via `python -m pytest`:
- **Result**: `254 passed, 2 skipped in 10.71s`
- **Pass rate**: 100% of non-skipped tests pass cleanly.
- Skipped tests:
  - `tests/test_projector.py::test_project_weights_device_coverage`: Skipped when CUDA is not locally available.
  - `tests/test_subspace.py::test_subspace_cuda_consistency`: Skipped when CUDA is not locally available.

### 3. Baseline Audit
Documented the 6 critical known issues in [`docs/AUDIT.md`](file:///c:/Users/shaik/Diffusion_Ablate/docs/AUDIT.md):
- **Issue A**: Flawed DiT layer discovery in `DiffusersModelAdapter._discover_target_layers` (`is_dit=True` treats self-attention `attn1` and DiT image-stream weights as cross-attention).
- **Issue B**: Incompatible `predict_noise` signature (`(latents, timesteps, conditioning)` fails on PixArt, SD3, and Flux forward signatures).
- **Issue C**: Hard-coded 768-D representation and naive sequence-wide pooling contaminating concept directions with padding/BOS tokens and breaking 4096-D T5 encoders.
- **Issue D**: Legacy comparison script (`scripts/modal_compare_baselines.py`) evaluated edits on top of Clean ESD rather than the unedited BASE model.
- **Issue E**: Optuna Trial 29 hyperparameter origin, template reuse, and absence of sealed non-named held-out test splits.
- **Issue F**: Discrepancies between narrative documentation and `baseline_comparison_results.json`.

---

## Next Steps: Phase 1
- Implement `heretic_dit/architectures/sites.py` with abstract `ArchSpec` and concrete subclasses (`UNetSpec`, `PixArtSpec`, `SD3Spec`, `FluxSpec`).
- Implement `tests/test_sites.py` with tiny randomly initialized real diffusers models verifying site discovery, output shapes, and bit-exact rollback.
- Refactor `DiffusersModelAdapter` as a backward-compatible wrapper delegating to `ArchSpec`.
