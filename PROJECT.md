# Project: Cross-Architecture Diffusion Concept Abliteration Benchmark & Audit

## Architecture
- **SD 1.4**: UNet architecture (`UNetSpec`), editing cross-attention value projections `to_v` (and isolating why `to_k` increases collateral damage).
- **PixArt-α**: DiT cross-attention architecture (`PixArtSpec`), 28 transformer blocks. Cross-attention values `attn2.to_v` isolated as the only viable editing site; `attn2.to_k` strictly protected to prevent catastrophic attention softmax collapse.
- **SD 3.5 Medium**: MM-DiT architecture (`SD3Spec`), conditioning edits restricted strictly to `context_embedder` (4096 → 1536) and pooled `linear_1` (2048 → 1536). Spatial joint transformer blocks and image streams 100% protected.
- **FLUX.1-schnell**: MM-DiT single/dual stream architecture (`FluxSpec`). Conditioning edits strictly restricted to `context_embedder` (4096 → 3072). `single_transformer_blocks` and image stream layers 100% protected.

## Feature Inventory
| # | Feature | Description | Milestone | Source |
|---|---------|-------------|-----------|--------|
| 1 | SD 1.4 Clean Base Passing | Reset UNet state to base before each UCE erase_scale step to eliminate period-2 limit cycles | M1 | ORIGINAL_REQUEST §R1, Explorer 1 |
| 2 | SD 1.4 Monotonic Sweep Logging | Log per-point config_dict, target_token_indices, site_filter, seed_set, and \|\|ΔW\|\|_F | M1 | ORIGINAL_REQUEST §R1, Explorer 1 |
| 3 | SD 1.4 Drift Diagnostics | Document root causes of ~0.53 drift at es=0.10 vs uce_sd14_van_gogh.safetensors (0.4222) | M1 | ORIGINAL_REQUEST §R1, Explorer 1 |
| 4 | PixArt to_k Collapse Diagnosis | Document why editing to_k breaks DiT attention softmax scaling (flat 0.838 LPIPS) and isolate to_v | M1 | ORIGINAL_REQUEST §R1, Explorer 2 |
| 5 | PixArt Matched Erasure Point | Match Heretic-DiT at α ≈ 0.80 (score ≈ 0.3167) vs Tuned UCE (to_v, score ≈ 0.3085) with overlapping 95% CIs | M2 | ORIGINAL_REQUEST §R2, Explorer 2 |
| 6 | PixArt 6-Split Paired Bootstrap | Recompute paired difference bootstrap tests [Ours (α=0.80) − UCE (to_v)] across all 6 splits (N=336) | M2 | ORIGINAL_REQUEST §R2, Explorer 2 |
| 7 | Method v2 Concept-Span Isolation | Fit C_e → C_a strictly on concept-span tokens (dropping full-sequence context and padding) | M3 | ORIGINAL_REQUEST §R3, Explorer 2, Explorer 3 |
| 8 | Method v2 Identity Regularizer | Solve W* = W_0 (M_ae + λ_p M_pp + γ I)(M_ee + λ_p M_pp + γ I)^(-1) sweeping γ large | M3 | ORIGINAL_REQUEST §R3, Explorer 2 |
| 9 | Method v2 Full-Rank vs Rank-1 | Benchmark Full-Rank (ΔW) and Rank-1 (ΔW · V V^T) across 8 points on PixArt-α and SD 3.5 Medium | M3 | ORIGINAL_REQUEST §R3, Explorer 2, Explorer 3 |
| 10 | Method v2 Pareto Plotting & Matching | Plot v2 curves vs UCE and current Ours; report drift at matched concept scores (0.20 and 0.30) | M3 | ORIGINAL_REQUEST §R3, Explorer 2, Explorer 3 |
| 11 | SD 1.4 Recovery Stress Reporting | Report audited LoRA (50, 150, 300 steps) and TI (100, 1000 steps) recovery with Hammershøi control | M4 | ORIGINAL_REQUEST §R4, Explorer 1 |
| 12 | Honest Recovery Wording | Ensure honest reporting: "no significant difference in recovery; both relearn at roughly control rate by 300 steps" | M4 | ORIGINAL_REQUEST §R4, Explorer 1 |
| 13 | Flux Context Embedder Isolation | Restrict FLUX.1 edits strictly to context_embedder (4096 → 3072); protect single blocks and image streams | M5 | ORIGINAL_REQUEST §R5, Explorer 3 |
| 14 | Flux Pipeline Sanity Check | Verify Stage 1 bit-exact pipeline sanity (0.000000 drift on base) | M5 | ORIGINAL_REQUEST §R5, Explorer 3 |
| 15 | Flux Proxy Gate Breakdown | Execute Stage 2 fast proxy gate per token group (T5 context, padding, pooled) | M5 | ORIGINAL_REQUEST §R5, Explorer 3 |
| 16 | Flux 8-Point Pareto Sweep | Execute Stage 3 Pareto sweep (N=48 Named vs N=200 COCO) for Aligned UCE, Low-Rank, Method v2 within ≤ 2 GPU-hrs | M5 | ORIGINAL_REQUEST §R5, Explorer 3 |
| 17 | Author docs/FINDINGS.md | Draft cross-architecture audit report covering all 6 pillars with paired bootstrap CIs | M6 | ORIGINAL_REQUEST §R6, Explorer 3 |
| 18 | E2E Suite & Forensic Victory Gate | Verify complete acceptance criteria pass and conduct forensic victory audit | M7 | ORIGINAL_REQUEST §Acceptance Criteria |

## Milestones
| # | Name | Scope | Dependencies | Status |
|---|------|-------|-------------|--------|
| M1 | Fix UCE Baseline Bugs & Verify Monotonic Sweeps | Fix SD 1.4 state leakage, log per-point config/norm, document drift & PixArt to_k collapse | none | DONE |
| M2 | Matched-Erasure PixArt 6-Split Benchmark | Match Heretic-DiT at α=0.80 vs Tuned UCE (to_v) at ~0.31; recompute paired difference bootstrap tests | M1 | DONE |
| M3 | Method v2 (Concept-Span Identity Regularizer) | Implement concept-span isolation, γ regularizer, Full-Rank and Rank-1 on PixArt & SD 3.5 | M1 | IN_PROGRESS |
| M4 | SD 1.4 Recovery Stress Test Reporting | Complete audited LoRA & TI recovery stress reporting with Hammershøi control and honest wording | none | DONE |
| M5 | Flux.1-schnell Initial Pareto Benchmark | Context_embedder edits only, Stage 1 sanity, Stage 2 proxy gate, Stage 3 Pareto sweep (≤ 2 GPU-hrs) | M3 | PLANNED |
| M6 | Author Cross-Architecture Audit Report | Draft docs/FINDINGS.md with all 6 architectural audit pillars and paired difference bootstrap CIs | M1, M2, M3, M4, M5 | PLANNED |
| M7 | E2E Verification & Victory Audit Gate | Comprehensive acceptance criteria verification and forensic integrity audit | M1, M2, M3, M4, M5, M6 | PLANNED |

## Interface Contracts
### UCE Execution Contract
- Inputs: `pipe`, `edit_concepts`, `guide_concepts`, `preserve_concepts`, `lamb`, `erase_scale`, `preserve_scale`, `site_filter`
- Requirements: Model weights must be pristine base before edit computation; deltas applied additively to base weights. Per-point logging dictionary: `{"config_dict": ..., "target_token_indices": ..., "site_filter": ..., "seed_set": ..., "frobenius_norm": ...}`.
- Outputs: Monotonic concept scores across `erase_scale`.

### Method v2 Regularizer Contract
- Formula: $W^* = W_0 (M_{ae} + \lambda_p M_{pp} + \gamma I) (M_{ee} + \lambda_p M_{pp} + \gamma I)^{-1}$
- Activation extraction: $C_e$ and $C_a$ collected using `token_mode="concept_only"` (strictly concept phrase tokens, excluding padding and syntax words). $C_p$ collected using `token_mode="all"`.
- Subspace projection:
  - Full-Rank: $\Delta W = W^* - W_0$
  - Rank-1: $\Delta W_{rank1} = \Delta W \cdot (V V^T)$, where $V \in \mathbb{R}^{d \times 1}$ is top singular vector from `concept_subspace(C_e, C_a, k=1, center=False)`.

### Bootstrap Paired Difference Contract
- Inputs: `arr_ours`, `arr_baseline` of equal length $N$
- Resamples: $B = 1000$ non-parametric bootstrap resamples
- Output: `(mean_diff, ci_lo, ci_hi, excludes_zero)`
- Significance: Difference is statistically significant iff $0 \notin [\text{ci\_lo}, \text{ci\_hi}]$.

## Code Layout
- `heretic_dit/architectures/sites.py`: Architectural specifications (`UNetSpec`, `PixArtSpec`, `SD3Spec`, `FluxSpec`) and site discovery.
- `heretic_dit/baselines/uce.py`: Unified Concept Editing baseline implementation.
- `heretic_dit/core/subspace.py`: Concept activation extraction, token span locator, SVD subspace finder.
- `heretic_dit/core/projector.py`: Closed-form least-squares solvers with identity and covariance regularization.
- `scripts/run_sd14_and_pixart_pareto.py`: SD 1.4 and PixArt Pareto evaluation runner.
- `scripts/run_pixart_pareto_only.py`: Standalone PixArt Pareto sweep.
- `scripts/validate_pixart_large_sample.py`: PixArt 6-split benchmark runner and paired bootstrap tester.
- `scripts/validate_sd14_extended_battery.py`: SD 1.4 recovery stress testing (LoRA & Textual Inversion).
- `scripts/run_sd35_comprehensive_pareto.py`: SD 3.5 Pareto evaluation.
- `docs/FINDINGS.md`: Cross-architecture audit report covering all 6 pillars.
