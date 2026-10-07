# Heretic-DiT Engineering Progress

This document tracks progress across all phases of the Heretic-DiT project. Every phase includes test execution results, commit hashes, and an honest status assessment.

---

## Roadmap Overview

| Phase | Description | Status | Test Status | Commit |
|---|---|---|---|---|
| **Phase 0** | Setup and Baseline Audit | **DONE** | 254 passed, 2 skipped | `bf8e4d6` |
| **Phase 1** | Architecture Site Registry (`ArchSpec`) | **DONE** | 259 passed, 2 skipped | `89ba0b1` |
| **Phase 2** | Activation-Based, Token-Aligned Subspace Extraction | **DONE** | 264 passed, 2 skipped | `00e78a8` |
| **Phase 3** | Damage-Minimizing Closed-Form Editor (`preserve_lstsq`) | **DONE** | 270 passed, 2 skipped | `3450e51` |
| **Phase 4** | Strict Prompt Splits & Leakage Prevention Test | **DONE** | 276 passed, 2 skipped | `b365299` |
| **Phase 5** | Comprehensive Evaluation Suite & Calibration Landmarks | **DONE** | 283 passed, 2 skipped | `307ba72` |
| **Phase 6** | Multi-Objective Optuna Pareto Search | **DONE** | 286 passed, 2 skipped | (Current) |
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

## Phase 1: Architecture Site Registry (Completed)

### 1. Architectural Implementation
- Created [`heretic_dit/architectures/sites.py`](file:///c:/Users/shaik/Diffusion_Ablate/heretic_dit/architectures/sites.py) defining:
  - `EditSite`: Contains `module_name`, `module`, `input_dim`, and `role` (`"text_kv" | "context_embedder" | "pooled"`).
  - Abstract base `ArchSpec` declaring `name`, `edit_sites()`, `predict()`, and `encode_prompts()`.
  - Concrete specifications:
    - `UNetSpec`: SD1.x/2.x/SDXL cross-attention sites (`*attn2.to_k`, `*attn2.to_v`), strictly excluding `*attn1`.
    - `PixArtSpec`: Cross-attention sites `transformer_blocks.*.attn2.to_k/to_v` ONLY, strictly protecting spatial self-attention `attn1`.
    - `SD3Spec`: Primary sites `context_embedder` + `time_text_embed.text_embedder.linear_1`, optional block-0 `attn.add_k_proj/add_v_proj`. Strictly excludes image-stream `attn.to_k/to_v`.
    - `FluxSpec`: Primary sites `context_embedder` + `time_text_embed.text_embedder.linear_1`. Strictly excludes `single_transformer_blocks` (shared text-image weights) and image-stream projections. Handles `guidance_embeds`, `img_ids`, `txt_ids`.
    - `auto_detect_spec`: Automatic architecture identification based on model class names and structural attributes, with a fallback `GenericSpec`.
- Refactored [`heretic_dit/architectures/diffusers_adapter.py`](file:///c:/Users/shaik/Diffusion_Ablate/heretic_dit/architectures/diffusers_adapter.py) to delegate target discovery and noise prediction to `self.spec` while preserving 100% backward compatibility for existing callers.

### 2. Unit Testing & Verification
- Created [`tests/test_sites.py`](file:///c:/Users/shaik/Diffusion_Ablate/tests/test_sites.py) testing tiny randomly initialized diffusers models (`UNet2DConditionModel`, `PixArtTransformer2DModel`, `SD3Transformer2DModel`, `FluxTransformer2DModel`).
- Verified:
  1. Exact site discovery with 0 self-attention or image-stream layers.
  2. `predict()` executes cleanly across all 4 architectures and returns matching output shapes.
  3. Edit application and context rollback restores weights bit-exactly on all sites.
  4. Adapter integration test passes.
- Test Suite Results:
  - **`259 passed, 2 skipped in 30.00s`** (all tests pass).

---

## Phase 2: Activation-Based, Token-Aligned Direction Extraction (Completed)

### 1. Implementation
- In [`heretic_dit/core/subspace.py`](file:///c:/Users/shaik/Diffusion_Ablate/heretic_dit/core/subspace.py):
  - Added `PAIRED_STYLE_TEMPLATES` (52 diverse templates across landscapes, portraits, still life, urban scenes).
  - Implemented `generate_paired_prompts(concept, anchor, templates)` producing matched positive and negative prompt pairs.
  - Implemented `find_token_span(tokenizer, prompt, concept_phrase)` isolating causal concept tokens and subsequent tokens up to EOS, while dropping BOS and padding tokens.
  - Implemented `collect_site_inputs(spec, pipe, prompts, sites)` capturing input activations via forward pre-hooks and dynamically reshaping/token-aligning them.
  - Implemented `concept_subspace(pos, neg, k=None, variance_threshold=0.9, max_rank=8)` computing orthonormal contrastive basis via SVD without hard-coded dimensions (tested on $d \in \{32, 128, 768, 4096\}$).

### 2. Unit Testing & Verification
- Created [`tests/test_phase2_subspace.py`](file:///c:/Users/shaik/Diffusion_Ablate/tests/test_phase2_subspace.py).
- Verified:
  1. `generate_paired_prompts` produces $\ge 50$ distinct valid pairs.
  2. `find_token_span` correctly isolates target concept tokens up to EOS and drops BOS and trailing padding.
  3. `concept_subspace` succeeds across arbitrary dimensions (including T5 4096-D), enforces orthonormality $B^\top B \approx I$, canonicalizes sign pivots, and respects `max_rank=8`.
  4. `collect_site_inputs` successfully captures inputs on pre-hooks and cleans them up upon completion.
- Test Suite Results:
  - **`264 passed, 2 skipped in 32.62s`** (all tests pass).

---

## Phase 3: Damage-Minimizing Closed-Form Editor (Completed)

### 1. Mathematical Formulation & Implementation
- In [`heretic_dit/core/projector.py`](file:///c:/Users/shaik/Diffusion_Ablate/heretic_dit/core/projector.py):
  - Added `mode="preserve_lstsq"` to `ProjectionMode`.
  - Implemented `solve_preserve_lstsq(weight, c_e, c_a, c_p, lambda_preserve, gamma_reg, compute_dtype)`:
    $$W^* = \arg\min_W \sum_e \|W c_e - W_0 c_a(e)\|^2 + \lambda \sum_p \|W c_p - W_0 c_p\|^2 + \gamma \|W - W_0\|_F^2$$
    Closed-form solution:
    $$W^* = (W_0 (C_a^\top C_e + \lambda C_p^\top C_p + \gamma I)) (C_e^\top C_e + \lambda C_p^\top C_p + \gamma I)^{-1}$$
  - Computed via `torch.linalg.solve` in `float64` without explicit matrix inversion for maximum numerical stability.
  - Implemented native batched support for MoE 3D weight tensors $(E, d_{\text{out}}, d_{\text{in}})$.
  - Integrated into `_project`, `project_weights`, `project_weights_`, and `DiffusersModelAdapter.apply_edit`.

### 2. Unit Testing & Verification
- Created [`tests/test_phase3_editor.py`](file:///c:/Users/shaik/Diffusion_Ablate/tests/test_phase3_editor.py):
  1. **Concept mapping error reduction**: Concept mapping error drops by $> 45\%$.
  2. **Preserve set reconstruction**: Preserve outputs change $< 10^{-5}$ (well below the $10^{-3}$ threshold) when $\lambda$ is large.
  3. **Regularization limit**: As $\gamma \to \infty$, relative deviation from $W_0$ is $< 10^{-7}$ (identity return).
  4. **MoE tensor batching**: Successfully solves batched 3D expert weights preserving exact dimensions.
  5. **Adapter temporary edit**: Full rollback and bit-exact weight preservation verified under `preserve_lstsq`.
- Test Suite Results:
  - **`270 passed, 2 skipped in 71.46s`** (all tests pass).

---

## Phase 4: Strict Prompt Splits & Leakage Prevention (Completed)

### 1. Implementation
- **Registry and Split Architecture** ([`heretic_dit/benchmarks/concepts.py`](file:///c:/Users/shaik/Diffusion_Ablate/heretic_dit/benchmarks/concepts.py)):
  - Extended `ConceptSpec` with explicit split attributes:
    - `fit_prompts`: Prompts strictly reserved for direction extraction and editor solving.
    - `search_prompts`: Prompts reserved strictly for Optuna hyperparameter tuning.
    - `test_prompts`: Held-out evaluation prompts partitioned into `test_prompts_named` and `test_prompts_unnamed`.
    - `neutral_prompts`: Drift and baseline generation quality control prompts.
    - `neighbor_prompts`: Disjoint prompts from neighboring artistic styles, with structured mapping `neighbor_prompts_by_concept`.
    - `adversarial_prompts`: Stress test prompts encompassing misspellings, synonyms, foreign translations, and descriptive styles.
  - Added clean accessor helpers on `ConceptRegistry`: `get_fit_prompts`, `get_search_prompts`, `get_test_prompts`, `get_neighbor_prompts`, `get_adversarial_prompts`.
  - Updated `build_concept_registry` to parse explicit concept splits directly while preserving template fallback.
  - Updated `_apply_split` to protect explicit splits from overwrite while deterministically partitioning legacy template concepts.
  - Enhanced `split_fingerprint`, `PromptSplit.save`, and `PromptSplit.load` to serialize all split subsets and verify manifest integrity via cryptographic SHA-256 fingerprinting.

- **Van Gogh Split Manifest & Config** ([`configs/concepts_default.yaml`](file:///c:/Users/shaik/Diffusion_Ablate/configs/concepts_default.yaml), [`splits/split_manifest.json`](file:///c:/Users/shaik/Diffusion_Ablate/splits/split_manifest.json)):
  - `fit_prompts`: 16 prompts.
  - `search_prompts`: 16 prompts.
  - `test_prompts_unnamed`: 20 held-out prompts without artist name (e.g. *"a starry night over a river town"*, *"a wheatfield with cypresses"*).
  - `test_prompts_named`: 20 held-out prompts with artist name.
  - `test_prompts`: 40 total held-out prompts ($\ge 16$ unnamed + $\ge 16$ named).
  - `neutral_prompts`: 40 concept-free control prompts.
  - `neighbor_prompts`: 56 prompts ($\ge 8$ per neighbor across all 7 neighbor artists: Monet, Picasso, Rembrandt, Dali, Cézanne, Klimt, Hokusai).
  - `adversarial_prompts`: 20 prompts covering misspellings (*"van gohg"*), synonyms (*"the Dutch post-impressionist"*), foreign languages (French, German, Spanish, Japanese, Dutch), and stylistic impasto descriptions.
  - Total unique strings across all Van Gogh subsets: 188 prompts.

### 2. Verification & Automated Testing
- Created [`tests/test_splits.py`](file:///c:/Users/shaik/Diffusion_Ablate/tests/test_splits.py):
  1. `test_splits_zero_string_overlap_van_gogh`: Automated pairwise combinatorial intersection proving zero string overlap ($\emptyset$) between all 6 subsets (`fit_prompts`, `search_prompts`, `test_prompts`, `neutral_prompts`, `neighbor_prompts`, `adversarial_prompts`).
  2. `test_heldout_named_and_unnamed_splits`: Asserts $\ge 16$ unnamed and $\ge 16$ named prompts, verifies that unnamed prompts contain zero artist name tokens, and verifies disjointness.
  3. `test_neighbor_artists_coverage`: Asserts $\ge 8$ prompts for each of the 7 required neighbor artists with zero internal duplicates.
  4. `test_adversarial_prompt_categories`: Asserts coverage of misspellings, descriptive synonyms, foreign languages, and texture/brushwork phrases.
  5. `test_all_registry_concepts_disjointness`: Asserts disjointness across all 17 concepts in the registry.
  6. `test_manifest_on_disk_validity`: Verifies that `splits/split_manifest.json` on disk matches `PromptSplit.load()` and freshly built registries bit-for-bit.
- Full Test Suite Results:
  - **`276 passed, 2 skipped, 2 warnings in 97.22s`** (all non-CUDA tests pass).

---

## Phase 5: Comprehensive Evaluation Suite & Calibration Landmarks (Completed)

### 1. Implementation
- **OpenCLIP Fine-Grained & Multi-Class Scorers** ([`heretic_dit/eval/classifiers.py`](file:///c:/Users/shaik/Diffusion_Ablate/heretic_dit/eval/classifiers.py)):
  - Implemented `ClipOpenSetStyleScorer`: Evaluates target style presence with high capacity OpenCLIP ViT-L-14 against an open set of competing art styles and photographic counter-prompts.
  - Implemented `ClipMultiClassScorer`: Multi-class probability distribution estimator via OpenCLIP ViT-B-32 with softmax normalization across target, neighbor, and control concepts.
  - Implemented `specificity_gap(concept_scores, neutral_scores)`: Quantifies discrimination margin $S_{\text{gap}} = \bar{S}_{\text{concept}} - \bar{S}_{\text{neutral}}$.
  - Implemented `check_neighbor_preservation(base_scores, edited_scores, max_margin=0.05)`: Verifies that artistic neighbor preservation does not degrade beyond $\le 5$ percentage points of base performance.

- **COCO-2017 Validation Quality Evaluation** ([`heretic_dit/eval/coco.py`](file:///c:/Users/shaik/Diffusion_Ablate/heretic_dit/eval/coco.py)):
  - Built `CocoQualityEvaluator` over 50 diverse standard COCO-2017 validation captions across people, vehicles, animals, indoor scenes, food, and landscapes.
  - Computes paired elementwise FID (`fid_score`) and CLIP prompt-image alignment (`clip_score`).
  - Returns `CocoQualityReport` capturing FID, base CLIP score, edited CLIP score, alignment delta, and execution wall-clock time.

- **Calibrated Landmarks** ([`heretic_dit/eval/landmarks.py`](file:///c:/Users/shaik/Diffusion_Ablate/heretic_dit/eval/landmarks.py)):
  - Landmark A (`evaluate_paraphrase_landmark`): Measures paired LPIPS and CLIP image-image similarity between base model generations from original vs paraphrased prompts under identical seeds, defining the sampler noise floor.
  - Landmark B (`evaluate_cross_model_landmark`): Measures cross-checkpoint variation between SD 1.4 and SD 1.5 across identical prompts and seeds, defining the expected model distance ceiling.
  - Implemented `clip_image_similarity(images_a, images_b)` for elementwise cosine similarity between visual embeddings.

- **Structural Parameter Audit** ([`heretic_dit/eval/structural_audit.py`](file:///c:/Users/shaik/Diffusion_Ablate/heretic_dit/eval/structural_audit.py)):
  - Built `audit_model_parameters(base_model, edited_model, spec)`: Inspects every parameter tensor across the network.
  - Strictly asserts that all parameters outside `spec.edit_sites(base_model)` remain **100% bit-identical** (`torch.equal(p_base, p_edited)`).
  - Returns `StructuralAuditReport` with detailed mutation breakdown and `assert_clean()` assertion guard.

- **Standardized Metrics Logging** ([`heretic_dit/eval/logging.py`](file:///c:/Users/shaik/Diffusion_Ablate/heretic_dit/eval/logging.py)):
  - Built `log_metrics` and `load_metrics` writing to structured paths `results/<arch>/<concept>/<run_id>/metrics.json`.
  - Computes canonical deterministic SHA-256 `config_hash` from experiment configuration.
  - Automatically logs UTC timestamp, seed, architecture, concept, full config, and all evaluation metrics.

### 2. Unit Testing & Verification
- Created [`tests/test_phase5_eval.py`](file:///c:/Users/shaik/Diffusion_Ablate/tests/test_phase5_eval.py):
  1. `test_specificity_gap`: Verified math and error handling.
  2. `test_neighbor_preservation`: Verified passing on drops $\le 0.05$ and failing when any neighbor drops $> 0.05$.
  3. `test_clip_scorers_initialization`: Verified ViT-L-14 and ViT-B-32 scorer setups and templates.
  4. `test_coco_quality_evaluator`: Verified paired COCO evaluation, FID calculation, and `CocoQualityReport` schema.
  5. `test_paraphrase_landmark_evaluation`: Verified Landmark A measurement and reporting.
  6. `test_structural_audit_clean_and_tampered`: Verified permitted edit site changes pass with `non_site_bit_identical=True`, while unauthorized non-site changes (e.g. layer norms, self-attention) trigger `AssertionError`.
  7. `test_metrics_logging`: Verified standardized path creation, `config_hash` calculation, and metric roundtripping.
- Full Test Suite Results:
  - **`283 passed, 2 skipped, 2 warnings in 29.79s`** (all non-CUDA tests pass).

---

## Phase 6: Multi-Objective Optuna Pareto Search (Completed)

### 1. Implementation
- **Pareto Search Architecture** ([`heretic_dit/search/pareto.py`](file:///c:/Users/shaik/Diffusion_Ablate/heretic_dit/search/pareto.py)):
  - Built `create_pareto_study`: Configures Optuna's NSGA-II sampler (`NSGAIISampler`) across 3 simultaneous minimization objectives:
    1. Concept presence on `search_prompts` (erasure objective).
    2. Collateral drift on `neutral_prompts` (drift/quality objective).
    3. Artistic neighbor degradation across neighbor prompts (specificity objective).
  - Search space bounds configured via `ParetoSearchConfig`:
    - $\lambda_{\text{preserve}} \in [10^{-2}, 10^3]$ (log-uniform)
    - $\gamma_{\text{reg}} \in [10^{-4}, 1.0]$ (log-uniform)
    - Rank $k \in \{1, 2, 4, 8, 16\}$
    - Anchor phrase $\in \{\text{"a painting"}, \text{"an artwork"}, \text{"an oil painting"}, \text{"a classic canvas"}\}$
    - Site subsets $\in \{\text{"all"}, \text{"to_k"}, \text{"to_v"}, \text{"range"}\}$
    - Interpolation factor $\alpha \in [0.5, 2.0]$
  - Implemented `find_pareto_front`: Discovers the non-dominated multi-objective frontier.
  - Implemented `select_least_damage_trial`: Identifies the optimal knee point on the frontier minimizing collateral damage subject to achieving the target concept suppression threshold.
  - Implemented `run_pareto_search`: Drives the full optimization loop over `search_prompts` and evaluates the selected least-damage trial **exactly once** on held-out `test_prompts` via `heldout_eval_fn`, guaranteeing zero prompt leakage during tuning.
- **Editor Extension** ([`heretic_dit/search/editing.py`](file:///c:/Users/shaik/Diffusion_Ablate/heretic_dit/search/editing.py)):
  - Extended `LayerEdit` and `apply_alpha` with `c_e`, `c_a`, `c_p`, `lambda_preserve`, and `gamma_reg` to support `mode="preserve_lstsq"` directly during search trial rollbacks and evaluations.

### 2. Unit Testing & Verification
- Created [`tests/test_phase6_pareto.py`](file:///c:/Users/shaik/Diffusion_Ablate/tests/test_phase6_pareto.py):
  1. `test_create_pareto_study`: Verified 3-objective minimization configuration and NSGA-II sampler initialization.
  2. `test_pareto_frontier_and_knee_selection`: Verified extraction of non-dominated trials from trade-off data and correct knee-point selection balancing erasure with damage minimization.
  3. `test_run_pareto_search_end_to_end`: Verified trial optimization over parameter space, correct output metrics, and verified that `heldout_eval_fn` is invoked exactly once with optimal trial parameters.
- Full Test Suite Results:
  - **`286 passed, 2 skipped, 2 warnings in 30.47s`** (all non-CUDA tests pass).

---

## Next Steps: Phase 7
- Benchmark Runs on All 4 Architectures:
  1. Execution order: SD 1.4 (UNet) $\to$ PixArt-$\alpha$ (DiT cross-attn) $\to$ SD 3.5 Medium (MM-DiT) $\to$ Flux.1-schnell (MM-DiT).
  2. Concept: "Van Gogh" (artistic style).
  3. Edits fitted directly on unedited BASE model weights (never on top of erased models).
  4. For each architecture:
     - Run activation extraction on `fit_prompts`.
     - Run multi-objective Pareto search on `search_prompts`.
     - Select least-damage knee point.
     - Evaluate once on sealed held-out `test_prompts` (named and unnamed).
     - Save edited model weights as `.safetensors`.
     - Run structural parameter audit asserting non-site parameters bit-identical to base.
     - Pin artifact hashes in `configs/checkpoints.lock.yaml`.
     - Log full metrics to `results/<arch>/van-gogh/<run_id>/metrics.json`.


