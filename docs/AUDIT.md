# Heretic-DiT Codebase Audit: Baseline Architecture, Erroneous Assumptions & Known Issues

**Date**: October 7, 2026  
**Status**: Baseline Audit Completed (Phase 0)  
**Authors**: Senior ML Research Engineering Team

---

## Executive Summary

This document performs an exhaustive, rigorous audit of the `heretic-dit` codebase prior to implementing the Phase 1–9 architecture upgrades. The audit confirms six major technical limitations, mathematical oversights, and evaluation vulnerabilities present in the legacy implementation. These issues explain past failures to generalize beyond UNet models and clarify historical discrepancies in benchmark results.

Each confirmed issue is analyzed below with precise references to code locations, architectural mechanics, and the scheduled remediation phase.

---

## Detailed Audit of Known Issues

### Issue A: Flawed DiT Layer Discovery in `DiffusersModelAdapter._discover_target_layers`

* **Source File**: [`heretic_dit/architectures/diffusers_adapter.py`](file:///c:/Users/shaik/Diffusion_Ablate/heretic_dit/architectures/diffusers_adapter.py#L74-L88)
* **Status**: Confirmed.
* **Analysis**:
  In `DiffusersModelAdapter._discover_target_layers`:
  ```python
  if layer_type in ("key", "value"):
      if "attn2" in lower_name or "cross" in lower_name or "context" in lower_name:
          is_cross = True
      elif self.is_dit:
          # In DiT, attention blocks typically process joint text-image tokens
          is_cross = True
  ```
  When `is_dit=True`, any projection whose module name contains `to_k`, `k_proj`, `key`, `to_v`, `v_proj`, or `value` is marked as `is_cross_attention = True`.
* **Architectural Consequences**:
  1. **PixArt-$\alpha$ (`PixArtTransformer2DModel`)**:
     Each transformer block contains two attention mechanisms:
     - `attn1`: Spatial self-attention (`attn1.to_k`, `attn1.to_v`) operating exclusively on spatial image latent tokens.
     - `attn2`: Cross-attention (`attn2.to_k`, `attn2.to_v`) receiving conditioning projections from the text encoder (T5).
     Under the heuristic `is_dit=True`, `attn1.to_k` and `attn1.to_v` are classified as target cross-attention layers. Applying concept abliteration to `attn1` directly destroys spatial image self-attention, corrupting image coherence rather than erasing text-conditioned concept styles.
  2. **Stable Diffusion 3.5 Medium (`SD3Transformer2DModel`)**:
     SD 3.5 utilizes dual-stream MM-DiT blocks where image and context tokens are processed in parallel before joint attention:
     - Image stream: `attn.to_k`, `attn.to_v` (linear projections of image tokens).
     - Context stream: `attn.add_k_proj`, `attn.add_v_proj` (linear projections of text tokens).
     The heuristic tags `attn.to_k` and `attn.to_v` as targets, mutating image-stream projections while missing the text-conditioning path.
  3. **FLUX.1 (`FluxTransformer2DModel`)**:
     Flux incorporates dual-stream blocks followed by single-stream blocks (`single_transformer_blocks`). In single-stream blocks, text and image latents are concatenated into a unified sequence with shared QKV projections. Editing single-stream blocks mutates shared spatial feature representations, leading to catastrophic visual degradation.
* **Remediation**:
  Phase 1 replaces `DiffusersModelAdapter`'s discovery heuristic with an explicit `ArchSpec` registry (`UNetSpec`, `PixArtSpec`, `SD3Spec`, `FluxSpec`). Each specification isolates text conditioning sites and strictly excludes image-stream and self-attention projections.

---

### Issue B: Incompatible `predict_noise` Signature

* **Source File**: [`heretic_dit/architectures/diffusers_adapter.py`](file:///c:/Users/shaik/Diffusion_Ablate/heretic_dit/architectures/diffusers_adapter.py#L99-L117)
* **Status**: Confirmed.
* **Analysis**:
  `DiffusersModelAdapter.predict_noise` implements:
  ```python
  def predict_noise(
      self,
      latents: Tensor,
      timesteps: Tensor,
      conditioning: Any,
      **kwargs: Any,
  ) -> Tensor:
      output = self.model(latents, timesteps, conditioning, **kwargs)
      if hasattr(output, "sample"):
          return output.sample
      elif isinstance(output, tuple):
          return output[0]
      return output
  ```
  This positional signature matches `UNet2DConditionModel.forward(sample, timestep, encoder_hidden_states)`, but fails on all modern DiT backbones:
  1. **PixArt-$\alpha$**: `forward(hidden_states, timestep, encoder_hidden_states, added_cond_kwargs={"resolution": ..., "aspect_ratio": ...})`. Without `added_cond_kwargs`, execution raises runtime parameter exceptions.
  2. **SD 3.5**: Requires `pooled_projections` (`pooled_prompt_embeds`) alongside `encoder_hidden_states`.
  3. **FLUX.1**: Requires positional/keyword arguments: `img_ids`, `txt_ids`, `guidance` (for schnell/dev distilled guidance), and `pooled_projections`.
* **Remediation**:
  Phase 1 moves forward execution into `ArchSpec.predict(model, latents, t, cond)`, properly routing architecture-specific keyword arguments, positional IDs, and conditioning dictionaries.

---

### Issue C: Hardcoded 768-D Dimension and Flawed Token Pooling

* **Source Files**:
  - [`scripts/modal_compare_baselines.py`](file:///c:/Users/shaik/Diffusion_Ablate/scripts/modal_compare_baselines.py#L319) (`p_emb.reshape(-1, 768)`)
  - [`scripts/modal_oracle_and_factorial.py`](file:///c:/Users/shaik/Diffusion_Ablate/scripts/modal_oracle_and_factorial.py#L456-L457) (`encode_text(...).mean(dim=1)`)
  - [`scripts/modal_audit.py`](file:///c:/Users/shaik/Diffusion_Ablate/scripts/modal_audit.py#L166-L167)
* **Status**: Confirmed.
* **Analysis**:
  The legacy direction extraction pipeline suffered from two fatal flaws:
  1. **Dimension Hardcoding**: The dimension 768 corresponds exclusively to CLIP ViT-L/14 text embeddings (SD 1.4/1.5). Modern DiTs use T5-v1.1-XXL (PixArt, SD3.5, Flux), where hidden dimension $d = 4096$. Scripts hardcoding `.reshape(-1, 768)` crash immediately on DiT models.
  2. **Sequence Padding & BOS Token Contamination**:
     Computing `mean_difference(p_emb.reshape(-1, 768), n_emb.reshape(-1, 768))` or averaging over `dim=1` pools all 77 CLIP sequence positions:
     - 1 BOS token (`<start_of_text>`)
     - 5–10 concept or descriptive tokens
     - 65+ padding tokens (`<end_of_text>` repeated to max sequence length 77)
     Because over 85% of the pooled tokens are padding vectors, the extracted "concept direction" is overwhelmingly dominated by the padding vector centroid rather than the concept semantics.
* **Remediation**:
  Phase 2 implements `collect_site_inputs(spec, pipe, prompts, sites)` using forward pre-hooks on target projection inputs, dynamically inferring dimensions from `site.input_dim`. For token-wise sites, token extraction filters out padding tokens, isolating causal concept and subsequent tokens.

---

### Issue D: Baselines Evaluated On Top of Erased ESD Rather Than BASE Model

* **Source File**: [`scripts/modal_compare_baselines.py`](file:///c:/Users/shaik/Diffusion_Ablate/scripts/modal_compare_baselines.py#L305)
* **Status**: Confirmed.
* **Analysis**:
  In `scripts/modal_compare_baselines.py`:
  ```python
  # Baseline C: Heretic-DiT (Ours)
  pipe.unet.load_state_dict(clean_esd_unet_state_dict)  # Loads ESD checkpoint where Van Gogh is already erased!
  ...
  norm_rec_heretic = (heretic_res["s_concept"] - clean_esd_res["s_concept"]) / gap
  ```
  The legacy script applied the Heretic projection edit to a model that was *already erased* by ESD-x, attempting to evaluate whether Heretic could "recover" erased concepts.
  This confounded two distinct problems:
  1. **Concept Erasure ("Abliteration")**: Taking an unedited BASE model (`CompVis/stable-diffusion-v1-4`, etc.) and suppressing target concepts while preserving general capabilities and neighboring styles.
  2. **Erasure Undoing / Recovery Attack**: Taking an ESD model and attempting to invert the ESD weight delta.
  By applying edits onto an already-erased model, the script failed to evaluate Heretic's own concept erasure capability from the base model.
* **Remediation**:
  Phase 3 and Phase 7 strictly apply all abliteration edits to the unedited **BASE model weights**. Erasure success is verified by driving $S_{\text{concept}}$ down from high base levels ($\ge 0.90$) to $\le 0.15$ on held-out prompts. Recovery stress tests (LoRA/TI) are explicitly isolated in Phase 8.

---

### Issue E: Optuna Search Setup, Split Leakage, and Ad-Hoc Evaluation Sets

* **Source Files**:
  - [`scripts/modal_vangogh_audit.py`](file:///c:/Users/shaik/Diffusion_Ablate/scripts/modal_vangogh_audit.py#L198-L202)
  - [`splits/split_manifest.json`](file:///c:/Users/shaik/Diffusion_Ablate/splits/split_manifest.json)
  - [`scripts/modal_compare_baselines.py`](file:///c:/Users/shaik/Diffusion_Ablate/scripts/modal_compare_baselines.py#L209-L230)
* **Status**: Confirmed.
* **Analysis**:
  1. **Optuna Search Prompts**: In `modal_vangogh_audit.py`, the 100-trial search tuned hyperparameters ($\alpha$, layer selection) using `search_prompts[:8]`.
  2. **Split Manifest Limitations**: `split_manifest.json` contained only 12 total template instantiations for Van Gogh, divided into 7 `search_prompts` and 5 `heldout_prompts`.
  3. **Ad-Hoc Test Sets**: In `modal_compare_baselines.py`, evaluation was conducted on an unversioned, hardcoded list of 8 test prompts (e.g., `"a painting of starry night over the rhone..."`, `"sunflowers in a vase by Van Gogh"`). These were never part of the formal manifest.
  4. **Validation Contamination**: During the search script (`modal_vangogh_audit.py` Step 7), the 5 "heldout_prompts" from `split_manifest.json` were evaluated directly during stratified trial validation.
* **Remediation**:
  Phase 4 formalizes strict, disjoint prompt splits in `configs/concepts_default.yaml` and `splits/`:
  - `fit_prompts` (direction fitting and editor solving)
  - `search_prompts` (Optuna Pareto search)
  - `test_prompts` ($\ge 16$ named + $\ge 16$ non-named held-out prompts)
  - `neutral_prompts` ($\ge 16$)
  - `neighbor_prompts` ($\ge 8$ per neighbor: Monet, Picasso, Rembrandt, Dali, Cézanne, Klimt, Hokusai)
  - `adversarial_prompts`
  An automated test (`tests/test_splits.py`) verifies zero string overlap across all subsets.

---

### Issue F: Inconsistent Metric Reporting Across Documentation and Run Artifacts

* **Source Files**:
  - [`baseline_comparison_results.json`](file:///c:/Users/shaik/Diffusion_Ablate/baseline_comparison_results.json)
  - [`docs/eval_protocol.md`](file:///c:/Users/shaik/Diffusion_Ablate/docs/eval_protocol.md)
  - Historical diagnostic summaries
* **Status**: Confirmed.
* **Analysis**:
  `baseline_comparison_results.json` records:
  - `heretic_dit`: `s_concept = 0.0517`, `s_neutral = 0.0199`, `normalized_recovery = -0.0082` (-0.82%), `wall_clock_sec = 0.161s`.
  Historical reports alternately discussed "restoring style from 0.49 to 0.97" or described single-edit runs as Optuna Pareto results. Furthermore, the logged JSON lacks run metadata: random seed, configuration hashes, architecture identifier, sample counts, and confidence intervals.
* **Remediation**:
  Phase 5 standardizes all metric logging to structured `results/<arch>/<concept>/<run_id>/metrics.json` containing:
  - Seed, timestamp, commit hash, configuration SHA-256
  - Bootstrap 95% confidence intervals on all metrics
  - OpenCLIP ViT-L-14 and ViT-B-32 dual scorers
  - Exact tensor modification lists and bit-identity assertions on non-site parameters.

---

## Technical Remediation Matrix

| Issue ID | Problem Description | Root Cause | Target Fix Phase | Verification Gate |
|---|---|---|---|---|
| **A** | DiT target layer selection includes self-attn and image stream | Naive `is_dit=True` heuristic in `_discover_target_layers` | **Phase 1** | Tiny model tests verify zero non-text site selection on UNet, PixArt, SD3.5, Flux |
| **B** | `predict_noise` crashes on DiT forward signatures | Hardcoded `(latents, timesteps, conditioning)` | **Phase 1** | Forward pass tests for all 4 model architectures return matching output shapes |
| **C** | 768-D hardcoding & padding/BOS contamination in direction extraction | Naive `.reshape(-1, 768)` on entire sequence | **Phase 2** | Dynamic dimension extraction via forward hooks; causal token filtering |
| **D** | Edits applied on top of erased ESD checkpoints | Conceptual conflation of erasure and recovery | **Phase 3, 7** | All edits fit and evaluated directly on unedited BASE model weights |
| **E** | Prompt reuse and ad-hoc test prompt lists | Lack of disjoint prompt split enforcement | **Phase 4** | Automated test verifies 0% prompt string overlap across all splits |
| **F** | Unreproducible metrics and narrative discrepancy | Incomplete metric logging without seeds or hashes | **Phase 5, 9** | Every reported number generated from logged `metrics.json` with hash pinning |

---

## Conclusion

The existing test suite passes cleanly (`254 passed, 2 skipped`), demonstrating that core mathematical primitives (subspace SVD, basic orthogonal projectors, drift calculation caches) are sound. The failure modes identified above reside at the architectural boundary, direction extraction semantics, and experimental protocol. 

With these six issues rigorously diagnosed and documented, Phase 1 execution can now begin.
