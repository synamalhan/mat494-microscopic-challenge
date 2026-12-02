"""Run every denoising method on the same data and record quality and runtime.

Test set: Confocal_FISH FOV 19, all 50 raw frames.
Tuned methods pick their parameter by mean PSNR on one frame from each of FOVs 1-18,20
(never on FOV 19). Gaussian sigma and Tikhonov lambda reuse the values already tuned on the
same FOVs (gaussian_tuning.py, results/tikhonov_lambda_tuning.csv).
Runtime is wall-clock seconds per image on this machine, after one warm-up call, measured on
the test frames only (parameter tuning time is reported separately).

Writes results/method_comparison.csv and results/method_comparison.md.
"""

import csv
import platform
import time
from functools import partial

import numpy as np
import scipy
from skimage.restoration import denoise_tv_chambolle

from baseline import apply_gaussian_baseline
from preprocessing import DATA_ROOT, TEST_FOV, find_set_pairs, load_pairs
from svd_filter import gavish_donoho_optimal_svd, patch_svd_denoise, spectral_filtered_svd, truncated_svd
from tikhonov import tikhonov
from utils import score_model

IMAGE_SET = "Confocal_FISH"
TUNE_FOVS = [f for f in range(1, 21) if f != TEST_FOV]


def mean_psnr(method, noisy, gt):
    return np.mean([score_model(method(n), g)[0] for n, g in zip(noisy, gt)])


def tune(make_method, grid, noisy, gt):
    """Return (best parameter, seconds spent) by mean PSNR on the tuning frames."""
    start = time.perf_counter()
    best = max(grid, key=lambda v: mean_psnr(make_method(v), noisy, gt))
    return best, time.perf_counter() - start


def main():
    tune_pairs = [find_set_pairs(IMAGE_SET, fov=f)[0] for f in TUNE_FOVS]
    _, tune_noisy, tune_gt = load_pairs(tune_pairs)
    names, noisy, gt = load_pairs(find_set_pairs(IMAGE_SET, fov=TEST_FOV))
    print(f"tuning frames: {len(tune_noisy)}, test frames: {len(noisy)}")

    k_grid = [5, 10, 15, 20, 25, 30, 40, 50, 70, 100]
    alpha_grid = [float(a) for a in np.logspace(-0.5, 1.5, 15)]
    tv_grid = [0.03, 0.05, 0.08, 0.1, 0.15, 0.2]
    patch_grid = [2, 3, 4, 6, 8, 12]  # patch SVD is the slowest method, so a coarse grid

    # (label, parameter text, tuning seconds, callable)
    methods = [("Noisy (no denoising)", "-", 0.0, lambda x: x),
               ("Gaussian filter", "sigma=1.3", 0.0, partial(apply_gaussian_baseline, sigma=1.3)),
               ("Tikhonov (Laplacian, CG)", "lambda=2", 0.0, partial(tikhonov, lam=2.0))]
    k, t = tune(lambda v: partial(truncated_svd, k=v), k_grid, tune_noisy, tune_gt)
    methods.append(("Global truncated SVD", f"k={k}", t, partial(truncated_svd, k=k)))
    methods.append(("Gavish-Donoho SVD", "none (automatic)", 0.0, lambda x: gavish_donoho_optimal_svd(x)[0]))
    a, t = tune(lambda v: partial(spectral_filtered_svd, alpha=v), alpha_grid, tune_noisy, tune_gt)
    methods.append(("Spectral (Wiener) SVD", f"alpha={a:.2f}", t, partial(spectral_filtered_svd, alpha=a)))
    w, t = tune(lambda v: partial(denoise_tv_chambolle, weight=v), tv_grid, tune_noisy, tune_gt)
    methods.append(("Total variation (Chambolle)", f"weight={w:g}", t, partial(denoise_tv_chambolle, weight=w)))
    kp, t = tune(lambda v: partial(patch_svd_denoise, patch_size=8, stride=2, k_keep=v), patch_grid,
                 tune_noisy[:6], tune_gt[:6])
    methods.append(("Patch SVD (8x8, stride 2)", f"k={kp}", t,
                    partial(patch_svd_denoise, patch_size=8, stride=2, k_keep=kp)))

    rows = []
    for label, param, tune_s, method in methods:
        method(noisy[0])  # warm-up: caches, BLAS threads
        scores, times = [], []
        for n, g in zip(noisy, gt):
            start = time.perf_counter()
            out = method(n)
            times.append(time.perf_counter() - start)
            scores.append(score_model(out, g))
        psnr, ssim = np.mean(scores, axis=0)
        rows.append(dict(method=label, param=param, psnr=psnr, ssim=ssim, sec_mean=np.mean(times),
                         sec_median=np.median(times), tune_sec=tune_s))
        print(f"{label:<30} {param:<18} {psnr:7.3f} dB  {ssim:.4f}  {np.mean(times):8.4f} s/img  (tune {tune_s:.0f}s)")

    out = DATA_ROOT / "results"
    out.mkdir(exist_ok=True)
    with (out / "method_comparison.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "param", "psnr", "ssim", "sec_per_image_mean", "sec_per_image_median", "tuning_sec"])
        w.writerows([r["method"], r["param"], f"{r['psnr']:.3f}", f"{r['ssim']:.4f}", f"{r['sec_mean']:.4f}",
                     f"{r['sec_median']:.4f}", f"{r['tune_sec']:.1f}"] for r in rows)

    lines = ["| Method | Parameter | PSNR (dB) | SSIM | Time / image (s) |", "|---|---|---|---|---|"]
    lines += [f"| {r['method']} | {r['param']} | {r['psnr']:.2f} | {r['ssim']:.3f} | {r['sec_mean']:.4f} |" for r in rows]
    (out / "method_comparison.md").write_text("\n".join(lines) + "\n")
    print(f"\nmachine: {platform.platform()}, {platform.processor() or platform.machine()}, "
          f"Python {platform.python_version()}, NumPy {np.__version__}, SciPy {scipy.__version__}")


if __name__ == "__main__":
    main()
