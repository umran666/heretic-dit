================================================================================
UNIFIED MATCHED-CONCEPT COMPARISON TABLE (HELD-OUT COCO-200 LPIPS DRIFT)
================================================================================

### Target Concept Score = 0.30

| Architecture | Method Variant | Drift [95% CI] | Δ vs UCE [95% CI] | p-value | Winner vs UCE |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Stable Diffusion 1.4 (UNet)** | Official UCE (27 Retain) [Baseline] | 0.2823 [0.2481, 0.3054] | — | — | Reference Baseline |
| **Stable Diffusion 1.4 (UNet)** | Heretic v1 (Baseline) | 0.4626 [0.3924, 0.5174] | +0.1806 [+0.1320, +0.2505] | < 10⁻⁴ | UCE Wins (+0.1806) |
| **PixArt-alpha (DiT)** | UCE (to_v, Aligned) [Baseline] | 0.0886 [0.0783, 0.0990]† | — | — | Reference Baseline |
| **PixArt-alpha (DiT)** | Heretic v1 (Baseline) | 0.3851 [0.3642, 0.4079] | +0.2968 [+0.2772, +0.3182] | < 10⁻⁴ | UCE Wins (+0.2968) |
| **PixArt-alpha (DiT)** | Method v2 (Full-Rank) | 0.1101 [0.0963, 0.1237] | +0.0215 [+0.0088, +0.0343] | 0.0052 | UCE Wins (+0.0215) |
| **PixArt-alpha (DiT)** | Method v2 (Rank-1) | NOT REACHED (min=0.39) | — | — | — |
| **Stable Diffusion 3.5 Medium (MMDiT)** | UCE (context_embedder, Aligned) [Baseline] | 0.0829 [0.0710, 0.0952] | — | — | Reference Baseline |
| **Stable Diffusion 3.5 Medium (MMDiT)** | Heretic v1 (Baseline) | 0.2547 [0.2160, 0.2949] | +0.1719 [+0.1422, +0.2041] | < 10⁻⁴ | UCE Wins (+0.1719) |
| **Stable Diffusion 3.5 Medium (MMDiT)** | Method v2 (Full-Rank) | 0.0865 [0.0746, 0.1004]† | +0.0039 [-0.0095, +0.0173] | 0.6268 | Tie (CI includes 0) |
| **Stable Diffusion 3.5 Medium (MMDiT)** | Method v2 (Rank-1) | NOT REACHED (min=0.34) | — | — | — |

† Sweep endpoint, within tolerance.

### Target Concept Score = 0.20

| Architecture | Method Variant | Drift [95% CI] | Δ vs UCE [95% CI] | p-value | Winner vs UCE |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Stable Diffusion 1.4 (UNet)** | Official UCE (27 Retain) [Baseline] | NOT REACHED (min=0.28) | — | — | — |
| **Stable Diffusion 1.4 (UNet)** | Heretic v1 (Baseline) | 0.6775 [0.5799, 0.7558] | — | — | — |
| **PixArt-alpha (DiT)** | UCE (to_v, Aligned) [Baseline] | NOT REACHED (min=0.30) | — | — | — |
| **PixArt-alpha (DiT)** | Heretic v1 (Baseline) | 0.4239 [0.4015, 0.4463] | — | — | — |
| **PixArt-alpha (DiT)** | Method v2 (Full-Rank) | NOT REACHED (min=0.23) | — | — | — |
| **PixArt-alpha (DiT)** | Method v2 (Rank-1) | NOT REACHED (min=0.39) | — | — | — |
| **Stable Diffusion 3.5 Medium (MMDiT)** | UCE (context_embedder, Aligned) [Baseline] | 0.1344 [0.1137, 0.1565] | — | — | Reference Baseline |
| **Stable Diffusion 3.5 Medium (MMDiT)** | Heretic v1 (Baseline) | 0.3623 [0.3232, 0.4019] | +0.2278 [+0.2088, +0.2455] | < 10⁻⁴ | UCE Wins (+0.2278) |
| **Stable Diffusion 3.5 Medium (MMDiT)** | Method v2 (Full-Rank) | NOT REACHED (min=0.30) | — | — | — |
| **Stable Diffusion 3.5 Medium (MMDiT)** | Method v2 (Rank-1) | NOT REACHED (min=0.34) | — | — | — |

† Sweep endpoint, within tolerance.

================================================================================
FLUX.1-schnell: Max Achievable Suppression (Lowest Concept Score & Drift)
================================================================================

| Method Variant | Target Layer(s) | Min Concept Score [95% CI] | LPIPS Drift at Min Concept [95% CI] | Suppression Drop from Base (0.6471) |
| :--- | :--- | :--- | :--- | :--- |
| **Aligned UCE** | context_embedder (4096->3072) | 0.6142 [0.5169, 0.7165] | 0.0586 [0.0532, 0.0641] | -0.0329 (5.1%) |
| **Method v2 (Full-Rank)** | context_embedder (4096->3072) | 0.5845 [0.4792, 0.6875] | 0.1783 [0.1654, 0.1912] | -0.0626 (9.7%) |
| **Method v2 (Rank-1)** | context_embedder (4096->3072) | 0.5277 [0.4167, 0.6354] | 0.2578 [0.2419, 0.2698] | -0.1194 (18.5%) |
| **Method v2 Context-Only (gamma=0.0005)** | context_embedder | 0.6049 [0.4998, 0.7033] | 0.0988 [0.0914, 0.1070] | -0.0422 (6.5%) |
| **Method v2 Dual-Path (gamma=0.0005)** | context_embedder + CLIP pooled linear_1 | 0.4391 [0.3451, 0.5322] | 0.1114 [0.1024, 0.1214] | -0.2080 (32.1%) |
| **Aligned UCE Context-Only (es=0.1)** | context_embedder | 0.5892 [0.4891, 0.6894] | 0.1676 [0.1569, 0.1794] | -0.0579 (9.0%) |
| **Aligned UCE Dual-Path (es=0.1)** | context_embedder + CLIP pooled linear_1 | 0.4383 [0.3396, 0.5366] | 0.1746 [0.1638, 0.1867] | -0.2088 (32.3%) |

### FLUX Dual-Path Paired Difference Tests (10,000 paired bootstrap resamples)

| Comparison | Concept Score Δ [95% CI] | Concept p-value | COCO LPIPS Drift Δ [95% CI] | Drift p-value | Summary |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Method v2 Dual vs Context-Only** | -0.1658 [-0.2407, -0.0961] | < 10⁻⁴ | +0.0126 [+0.0077, +0.0181] | < 10⁻⁴ | Dual significantly improves suppression (-0.1658) with minimal drift (+0.0126) |
| **Aligned UCE Dual vs Context-Only** | -0.1509 [-0.2145, -0.0929] | < 10⁻⁴ | +0.0069 [+0.0037, +0.0105] | < 10⁻⁴ | Dual path effect on UCE baseline |
| **Method v2 Dual vs Aligned UCE Dual** | +0.0008 [-0.0432, +0.0382] | 0.9152 | -0.0631 [-0.0714, -0.0551] | < 10⁻⁴ | Head-to-head comparison on dual architecture |