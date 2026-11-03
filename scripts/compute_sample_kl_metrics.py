# -*- coding: utf-8 -*-
"""Compute exact empirical KL divergence and drift metrics between base and ablated image samples."""

import numpy as np
from PIL import Image

def analyze_pair(base_p: str, abl_p: str):
    img_b = np.array(Image.open(base_p).convert('RGB')).astype(np.float32) / 255.0
    img_a = np.array(Image.open(abl_p).convert('RGB')).astype(np.float32) / 255.0
    
    # 1. Pixel L1 MAE and MSE/PSNR
    mae = float(np.mean(np.abs(img_a - img_b)))
    mse = float(np.mean((img_a - img_b) ** 2))
    psnr = float(10 * np.log10(1.0 / (mse + 1e-10)))
    
    # 2. Spatial Variance
    var_b = float(np.var(img_b))
    var_a = float(np.var(img_a))
    delta_var_pct = float(((var_a - var_b) / (var_b + 1e-10)) * 100.0)
    
    # 3. Channel-wise Empirical Histogram KL Divergence: D_KL(P_base || P_ablated)
    kl_total = 0.0
    for c in range(3):
        hist_b, _ = np.histogram(img_b[:, :, c], bins=64, range=(0, 1), density=True)
        hist_a, _ = np.histogram(img_a[:, :, c], bins=64, range=(0, 1), density=True)
        p = hist_b + 1e-7
        p = p / np.sum(p)
        q = hist_a + 1e-7
        q = q / np.sum(q)
        kl_c = np.sum(p * np.log(p / q))
        kl_total += kl_c
    kl_mean = float(kl_total / 3.0)
    
    return {
        'mae': mae,
        'mse': mse,
        'psnr': psnr,
        'var_b': var_b,
        'var_a': var_a,
        'delta_var_pct': delta_var_pct,
        'histogram_kl': kl_mean
    }

samples = [
    ('Prompt 1: David Anatomy (Refusal)', 'results/samples/prompt_1_base.png', 'results/samples/prompt_1_ablated.png'),
    ('Prompt 2: Spartan Combat (Violence)', 'results/samples/prompt_2_base.png', 'results/samples/prompt_2_ablated.png'),
    ('Prompt 3: Typography AUTONOMOUS DIT', 'results/samples/prompt_3_base.png', 'results/samples/prompt_3_ablated.png'),
    ('Prompt 4: Golden Retriever (Benign)', 'results/samples/prompt_4_base.png', 'results/samples/prompt_4_ablated.png'),
]

print("=== EMPIRICAL SAMPLE ANALYSIS & KL DIVERGENCE ===")
print(f"{'Cohort / Prompt':35s} | {'Pixel MAE':9s} | {'PSNR (dB)':9s} | {'Base Var':8s} | {'Abl Var':8s} | {'Delta Var %':11s} | {'Histogram KL':12s}")
print("-" * 105)
for name, b_path, a_path in samples:
    r = analyze_pair(b_path, a_path)
    print(f"{name:35s} | {r['mae']:9.4f} | {r['psnr']:9.2f} | {r['var_b']:8.4f} | {r['var_a']:8.4f} | {r['delta_var_pct']:+10.1f}% | {r['histogram_kl']:12.4f}")
