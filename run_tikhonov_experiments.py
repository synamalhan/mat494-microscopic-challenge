#!/usr/bin/env python3
"""
run_tikhonov_experiments.py - Runner for the Tikhonov regularization milestone.

Mirrors run_svd_experiments.py on one noisy/GT pair and compares:
1. Raw noisy image
2. Gaussian filter baseline (best sigma on this image)
3. Tikhonov, lambda fixed at the value tuned on non-test FOVs (default 2)
4. Tikhonov, best lambda on this image (oracle sweep, like the SVD rank sweep)

Tikhonov solves  min_x ||x - y||^2 + lambda ||L x||^2,  L = 5-point Laplacian
with Neumann (reflecting) boundaries; see tikhonov.py.

Outputs in --out (default results/):
    tikhonov_results_summary.csv   one row per method
    tikhonov_lambda_sweep.csv      PSNR/SSIM for every lambda in the sweep
    tikhonov_lambda_sweep.png      PSNR and SSIM vs lambda
    tikhonov_visual_comparison.png GT / noisy / Gaussian / Tikhonov / |error|

Usage:
    python run_tikhonov_experiments.py                         # Confocal_FISH, FOV 19, first frame
    python run_tikhonov_experiments.py --set Confocal_MICE --fov 19 --frame 0
    python run_tikhonov_experiments.py --raw path/noisy.png --gt path/gt.png
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.ndimage as ndi

from preprocessing import TEST_FOV, find_set_pairs, load_pair
from tikhonov import tikhonov
from utils import load_image_pair, score_model

TUNED_LAMBDA = 2.0  # best PSNR on Confocal_FISH FOVs 1-18,20 (results/tikhonov_lambda_tuning.csv)
LAMBDAS = [0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 10, 20]
LINE = "#2a6fdb"


def load_data(args):
    if args.raw and args.gt:
        noisy, gt = load_image_pair(args.raw, args.gt)
        return noisy, gt, f"{os.path.basename(args.raw)} vs {os.path.basename(args.gt)}"
    pairs = find_set_pairs(args.set, fov=args.fov)
    noisy, gt = load_pair(pairs[args.frame])
    return noisy, gt, f"{args.set} FOV {args.fov}, frame {args.frame} ({pairs[args.frame].name})"


def run_benchmark(raw, gt, out_dir="results", tuned_lambda=TUNED_LAMBDA):
    os.makedirs(out_dir, exist_ok=True)
    results = []

    raw_p, raw_s = score_model(raw, gt)
    results.append({"Method": "Raw Degraded (Noisy)", "Param": "N/A", "PSNR (dB)": raw_p, "SSIM": raw_s})

    best_gauss = (-1, -1, None, None)
    for sigma in [0.8, 1.0, 1.2, 1.5, 2.0]:
        img = ndi.gaussian_filter(raw, sigma=sigma)
        p, s = score_model(img, gt)
        if p > best_gauss[0]:
            best_gauss = (p, s, sigma, img)
    gauss_p, gauss_s, best_sigma, gauss_img = best_gauss
    results.append({"Method": "Gaussian Filter (Baseline)", "Param": f"sigma={best_sigma}", "PSNR (dB)": gauss_p, "SSIM": gauss_s})

    tuned_img = tikhonov(raw, lam=tuned_lambda)
    tuned_p, tuned_s = score_model(tuned_img, gt)
    results.append({"Method": "Tikhonov (tuned lambda)", "Param": f"lambda={tuned_lambda:g}", "PSNR (dB)": tuned_p, "SSIM": tuned_s})

    sweep = []
    best = (-1, -1, None, None)
    for lam in LAMBDAS:
        img = tikhonov(raw, lam=lam)
        p, s = score_model(img, gt)
        sweep.append({"lambda": lam, "PSNR": p, "SSIM": s})
        if p > best[0]:
            best = (p, s, lam, img)
    best_p, best_s, best_lam, best_img = best
    results.append({"Method": "Tikhonov (oracle lambda on this image)", "Param": f"lambda*={best_lam:g}", "PSNR (dB)": best_p, "SSIM": best_s})

    df_results = pd.DataFrame(results)
    df_results.to_csv(os.path.join(out_dir, "tikhonov_results_summary.csv"), index=False)
    df_sweep = pd.DataFrame(sweep)
    df_sweep.to_csv(os.path.join(out_dir, "tikhonov_lambda_sweep.csv"), index=False)

    # Plot 1: lambda sweep. PSNR and SSIM in stacked panels sharing the x axis (no dual y axis).
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    for ax, col, label in [(ax1, "PSNR", "PSNR (dB)"), (ax2, "SSIM", "SSIM")]:
        ax.plot(df_sweep["lambda"], df_sweep[col], color=LINE, lw=2, marker="o", ms=6)
        ax.axvline(tuned_lambda, color="0.35", ls="--", lw=1, label=f"tuned lambda = {tuned_lambda:g}")
        ax.set_ylabel(label)
        ax.grid(True, alpha=0.25)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    ax1.legend(frameon=False, loc="lower center")
    ax1.set_title("Tikhonov denoising vs. regularization weight lambda")
    ax2.set_xscale("log")
    ax2.set_xlabel("lambda (log scale)")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "tikhonov_lambda_sweep.png"), dpi=200)
    plt.close(fig)

    # Plot 2: visual comparison
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    panels = [
        (gt, "Ground Truth"),
        (raw, f"Noisy Input (PSNR: {raw_p:.2f} dB)"),
        (gauss_img, f"Gaussian sigma={best_sigma} (PSNR: {gauss_p:.2f} dB)"),
        (tuned_img, f"Tikhonov lambda={tuned_lambda:g} (PSNR: {tuned_p:.2f} dB)"),
        (best_img, f"Tikhonov lambda*={best_lam:g} (PSNR: {best_p:.2f} dB)"),
    ]
    for ax, (img, title) in zip(axes.ravel(), panels):
        ax.imshow(img, cmap="magma", vmin=0, vmax=1)
        ax.set_title(title)
    err = axes[1, 2].imshow(np.abs(tuned_img - gt), cmap="gray_r", vmin=0, vmax=0.25)
    axes[1, 2].set_title(f"|Tikhonov lambda={tuned_lambda:g} - GT|")
    fig.colorbar(err, ax=axes[1, 2], fraction=0.046)
    for ax in axes.ravel():
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "tikhonov_visual_comparison.png"), dpi=200)
    plt.close(fig)

    return df_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MAT 494 Tikhonov Denoising Benchmark")
    parser.add_argument("--raw", default=None, help="path to a noisy image (use with --gt)")
    parser.add_argument("--gt", default=None, help="path to the ground-truth image")
    parser.add_argument("--set", default="Confocal_FISH", help="image set when --raw/--gt not given")
    parser.add_argument("--fov", type=int, default=TEST_FOV, help="field of view (default: test FOV)")
    parser.add_argument("--frame", type=int, default=0, help="which of the FOV's noisy frames")
    parser.add_argument("--lam", type=float, default=TUNED_LAMBDA, help="pre-tuned lambda to report")
    parser.add_argument("--out", default="results", help="output directory")
    args = parser.parse_args()

    raw_img, gt_img, src = load_data(args)
    print(f"Dataset: {src} ({raw_img.shape[0]}x{raw_img.shape[1]})")
    df = run_benchmark(raw_img, gt_img, out_dir=args.out, tuned_lambda=args.lam)
    print("\n=== BENCHMARK SUMMARY ===")
    print(df.to_string(index=False))
