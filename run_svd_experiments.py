#!/usr/bin/env python3
"""
run_svd_experiments.py - Runner and benchmark suite for MAT 494 SVD Milestone
Author: Krutarth Thakkar
Teammates: Justin Lee, Syna Malhan, Sriharsha Silasagaram, Ben Owens

Runs experiments comparing:
1. Raw Noisy Image (Poisson-Gaussian degradation)
2. Spatial Baseline (Gaussian convolution)
3. Global Truncated SVD (TSVD sweep + optimal k)
4. Gavish-Donoho Optimal Hard Thresholding (RMT theoretical cutoff)
5. Continuous Spectral SVD (Wiener-type singular value shrinkage)
6. Local Patch-Based SVD (structured low-rank decomposition)
7. Structure Tensor Coherence Analysis
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import scipy.ndimage as ndi
import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim

from svd_filter import (
    truncated_svd,
    spectral_filtered_svd,
    gavish_donoho_optimal_svd,
    patch_svd_denoise,
    compute_structure_tensor,
    compute_scree_data
)


def load_or_generate_data(raw_path=None, gt_path=None):
    """
    Attempts to load real FMD image pairs; falls back to synthetic fluorescence
    microscopy specimen if files are not yet downloaded locally.
    """
    if raw_path and gt_path and os.path.exists(raw_path) and os.path.exists(gt_path):
        import cv2
        print(f"[DataLoader] Loading real FMD images: {raw_path} and {gt_path}")
        raw = cv2.imread(raw_path, cv2.IMREAD_GRAYSCALE).astype(np.float64) / 255.0
        gt = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE).astype(np.float64) / 255.0
        return raw, gt, "Real Confocal Microscopy"

    print("[DataLoader] Real image paths not found or not provided. Generating synthetic cell specimen...")
    np.random.seed(42)
    N = 256
    gt = np.zeros((N, N), dtype=np.float64)
    y, x = np.ogrid[:N, :N]

    # Cell soma bodies
    c1 = ((x - 85)/55)**2 + ((y - 85)/40)**2 <= 1
    c2 = ((x - 175)/50)**2 + ((y - 165)/65)**2 <= 1
    gt[c1] = 0.72
    gt[c2] = 0.88

    # Biological filamentous network (cytoskeleton / microtubules)
    for theta in np.linspace(0, np.pi, 8):
        r = np.sin(theta) * (x - 128) + np.cos(theta) * (y - 128)
        filament = np.exp(- (r**2) / (2 * 1.6**2)) * (np.sqrt((x-128)**2 + (y-128)**2) < 100)
        gt += 0.35 * filament

    gt = np.clip(gt, 0.0, 1.0)

    # Realistic Poisson-Gaussian mixed noise (phototoxicity low-light degradation)
    peak = 35.0  # Photon flux peak
    poisson_noisy = np.random.poisson(gt * peak) / peak
    readout_gaussian = np.random.normal(0, 0.045, (N, N))
    raw = np.clip(poisson_noisy + readout_gaussian, 0.0, 1.0)

    return raw, gt, "Synthetic Confocal Specimen (Poisson-Gaussian)"


def run_benchmark(raw, gt, out_dir="results"):
    os.makedirs(out_dir, exist_ok=True)
    results = []

    # 0. Raw Noisy Baseline
    raw_p = psnr(gt, raw, data_range=1.0)
    raw_s = ssim(gt, raw, data_range=1.0)
    results.append({"Method": "Raw Degraded (Noisy)", "Param": "N/A", "PSNR (dB)": raw_p, "SSIM": raw_s})

    # 1. Baseline Gaussian Convolution
    best_gauss_img, best_gauss_p, best_gauss_s, best_sigma = None, -1, -1, 1.0
    for sigma in [0.8, 1.0, 1.2, 1.5, 2.0]:
        blurred = ndi.gaussian_filter(raw, sigma=sigma)
        p = psnr(gt, blurred, data_range=1.0)
        s = ssim(gt, blurred, data_range=1.0)
        if p > best_gauss_p:
            best_gauss_p, best_gauss_s, best_sigma, best_gauss_img = p, s, sigma, blurred
    results.append({"Method": "Gaussian Filter (Baseline)", "Param": f"sigma={best_sigma}", "PSNR (dB)": best_gauss_p, "SSIM": best_gauss_s})

    # 2. Scree Data & Rank Sweep for Global SVD
    S, cum_energy = compute_scree_data(raw)
    max_rank = min(raw.shape)
    k_candidates = [1, 2, 3, 5, 8, 12, 16, 20, 25, 30, 40, 50, 70, 100, 140, 180, min(220, max_rank)]
    
    sweep_data = []
    best_tsvd_img, best_tsvd_p, best_tsvd_s, best_k = None, -1, -1, 1
    for k in k_candidates:
        recon = truncated_svd(raw, k=k)
        p = psnr(gt, recon, data_range=1.0)
        s = ssim(gt, recon, data_range=1.0)
        sweep_data.append({"k": k, "PSNR": p, "SSIM": s})
        if p > best_tsvd_p:
            best_tsvd_p, best_tsvd_s, best_k, best_tsvd_img = p, s, k, recon
    results.append({"Method": "Global Truncated SVD", "Param": f"k*={best_k}", "PSNR (dB)": best_tsvd_p, "SSIM": best_tsvd_s})

    # 3. Gavish-Donoho Optimal Hard Threshold
    gd_recon, gd_k, gd_tau = gavish_donoho_optimal_svd(raw)
    gd_p = psnr(gt, gd_recon, data_range=1.0)
    gd_s = ssim(gt, gd_recon, data_range=1.0)
    results.append({"Method": "Gavish-Donoho SVD (RMT)", "Param": f"k={gd_k}, tau={gd_tau:.2f}", "PSNR (dB)": gd_p, "SSIM": gd_s})

    # 4. Spectral Filtered SVD (Wiener-type singular shrinkage)
    best_spec_img, best_spec_p, best_spec_s, best_alpha = None, -1, -1, 1.0
    for alpha in np.logspace(-0.5, 1.5, 15):
        s_recon = spectral_filtered_svd(raw, alpha=alpha, filter_type="wiener")
        p = psnr(gt, s_recon, data_range=1.0)
        s = ssim(gt, s_recon, data_range=1.0)
        if p > best_spec_p:
            best_spec_p, best_spec_s, best_alpha, best_spec_img = p, s, alpha, s_recon
    results.append({"Method": "Spectral Filtered SVD", "Param": f"alpha={best_alpha:.2f}", "PSNR (dB)": best_spec_p, "SSIM": best_spec_s})

    # 5. Local Patch-Based SVD
    patch_recon = patch_svd_denoise(raw, patch_size=8, stride=2, k_keep=8)
    patch_p = psnr(gt, patch_recon, data_range=1.0)
    patch_s = ssim(gt, patch_recon, data_range=1.0)
    results.append({"Method": "Local Patch SVD (p=8)", "Param": "k=8, stride=2", "PSNR (dB)": patch_p, "SSIM": patch_s})

    # Convert results to DataFrame and save
    df_results = pd.DataFrame(results)
    csv_path = os.path.join(out_dir, "svd_results_summary.csv")
    df_results.to_csv(csv_path, index=False)

    # ---------------- PLOTS ----------------
    # Plot 1: Scree Plot & Cumulative Energy
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax1.semilogy(S, 'b-', lw=2, label="Singular Values $\\sigma_i$")
    ax1.axvline(x=best_k, color='r', linestyle='--', label=f"Optimal TSVD $k^*={best_k}$")
    ax1.axvline(x=gd_k, color='g', linestyle=':', label=f"Gavish-Donoho $k={gd_k}$")
    ax1.set_title("Scree Plot: Singular Value Spectrum (Log Scale)")
    ax1.set_xlabel("Singular Value Index $i$")
    ax1.set_ylabel("Magnitude $\\sigma_i$")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.plot(cum_energy * 100, 'm-', lw=2)
    ax2.axvline(x=best_k, color='r', linestyle='--', label=f"Energy at $k^*$: {cum_energy[best_k]*100:.1f}%")
    ax2.set_title("Cumulative Energy Captured: $\\sum \\sigma_i^2 / \\sum \\sigma_{total}^2$")
    ax2.set_xlabel("Number of Singular Values $k$")
    ax2.set_ylabel("Energy (%)")
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "scree_plot.png"), dpi=200)
    plt.close()

    # Plot 2: Rank Sweep (PSNR and SSIM vs Rank k)
    df_sweep = pd.DataFrame(sweep_data)
    fig, ax1 = plt.subplots(figsize=(8, 4.5))
    color = 'tab:blue'
    ax1.set_xlabel("Retained Rank $k$")
    ax1.set_ylabel("PSNR (dB)", color=color)
    ax1.plot(df_sweep['k'], df_sweep['PSNR'], marker='o', color=color, lw=2, label="PSNR (dB)")
    ax1.tick_params(axis='y', labelcolor=color)
    ax1.axvline(x=best_k, color='r', linestyle='--', label=f"Peak PSNR ($k={best_k}$)")

    ax2 = ax1.twinx()
    color = 'tab:orange'
    ax2.set_ylabel("SSIM", color=color)
    ax2.plot(df_sweep['k'], df_sweep['SSIM'], marker='s', color=color, lw=2, linestyle='--', label="SSIM")
    ax2.tick_params(axis='y', labelcolor=color)

    plt.title("Denoising Performance vs. Global SVD Rank $k$")
    ax1.grid(True, alpha=0.3)
    fig.tight_layout()
    plt.savefig(os.path.join(out_dir, "rank_sweep_psnr_ssim.png"), dpi=200)
    plt.close()

    # Plot 3: Visual Comparison Matrix
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    axes[0, 0].imshow(gt, cmap='magma')
    axes[0, 0].set_title("Ground Truth (Clean Cell Specimen)")
    axes[0, 1].imshow(raw, cmap='magma')
    axes[0, 1].set_title(f"Noisy Input (PSNR: {raw_p:.2f} dB)")
    axes[0, 2].imshow(best_gauss_img, cmap='magma')
    axes[0, 2].set_title(f"Gaussian Blur (PSNR: {best_gauss_p:.2f} dB)")

    axes[1, 0].imshow(best_tsvd_img, cmap='magma')
    axes[1, 0].set_title(f"Global TSVD (k={best_k}, PSNR: {best_tsvd_p:.2f} dB)")
    axes[1, 1].imshow(best_spec_img, cmap='magma')
    axes[1, 1].set_title(f"Spectral SVD (alpha={best_alpha:.2f}, PSNR: {best_spec_p:.2f} dB)")
    axes[1, 2].imshow(patch_recon, cmap='magma')
    axes[1, 2].set_title(f"Local Patch SVD (PSNR: {patch_p:.2f} dB)")

    for ax in axes.ravel():
        ax.axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "visual_comparison.png"), dpi=200)
    plt.close()

    # Plot 4: Structure Tensor Analysis
    _, _, coh_clean = compute_structure_tensor(gt)
    _, _, coh_noisy = compute_structure_tensor(raw)
    _, _, coh_patch = compute_structure_tensor(patch_recon)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    im1 = axes[0].imshow(coh_clean, cmap='inferno')
    axes[0].set_title("GT Structure Coherence")
    axes[1].imshow(coh_noisy, cmap='inferno')
    axes[1].set_title("Noisy Structure Coherence")
    axes[2].imshow(coh_patch, cmap='inferno')
    axes[2].set_title("Patch SVD Restored Coherence")
    for ax in axes:
        ax.axis('off')
    plt.colorbar(im1, ax=axes.ravel().tolist(), orientation='horizontal', fraction=0.046, pad=0.08)
    plt.savefig(os.path.join(out_dir, "structure_tensor_coherence.png"), dpi=200)
    plt.close()

    return df_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MAT 494 SVD Denoising Benchmark")
    parser.add_argument("--raw", type=str, default=None, help="Path to raw noisy image")
    parser.add_argument("--gt", type=str, default=None, help="Path to ground truth image")
    parser.add_argument("--out", type=str, default="results", help="Output directory")
    args = parser.parse_args()

    raw_img, gt_img, src_name = load_or_generate_data(args.raw, args.gt)
    print(f"Dataset active: {src_name} ({raw_img.shape[0]}x{raw_img.shape[1]})")
    results_df = run_benchmark(raw_img, gt_img, out_dir=args.out)
    print("\n=== BENCHMARK SUMMARY ===")
    print(results_df.to_string(index=False))
