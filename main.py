"""Run every denoising method on the test pairs, score it, and save the results.

    python main.py                               # confocal test_mix, raw noise
    python main.py --microscope widefield --noise-level avg2
    python main.py --export-npz                  # also save the loaded pairs to data/

To add a method, write a function ``f(noisy) -> denoised`` that takes and returns
a 2D float array in [0, 1], and add it to ``METHODS``.
"""

import argparse
import csv
from functools import partial

import numpy as np

from baseline import apply_gaussian_baseline, save_gaussian_preview
from preprocessing import (
    DATA_ROOT,
    MICROSCOPES,
    NOISE_LEVELS,
    find_test_mix_pairs,
    load_pairs,
    save_npz,
)
from svd_filter import gavish_donoho_optimal_svd, patch_svd_denoise, spectral_filtered_svd, truncated_svd
from tikhonov import tikhonov
from utils import score_model


def no_denoising(noisy):
    return noisy


def gavish_donoho_svd(noisy):
    return gavish_donoho_optimal_svd(noisy)[0]  # drop the rank and threshold


# here is where you add you denoising method
METHODS = {
    "noisy (no denoising)": no_denoising,
    "gaussian sigma=1": partial(apply_gaussian_baseline, sigma=1.0),
    # tuned on Confocal_FISH FOVs 1-18,20 by gaussian_tuning.py
    "gaussian sigma=1.3 (tuned)": partial(apply_gaussian_baseline, sigma=1.3),
    "gaussian sigma=2": partial(apply_gaussian_baseline, sigma=2.0),
    "gaussian sigma=3": partial(apply_gaussian_baseline, sigma=3.0),
    "tikhonov lambda=1": partial(tikhonov, lam=1.0),
    # tuned on Confocal_FISH FOVs 1-18,20, see results/tikhonov_lambda_tuning.csv
    "tikhonov lambda=2 (tuned)": partial(tikhonov, lam=2.0),
    "tikhonov lambda=4": partial(tikhonov, lam=4.0),
    # tuned on Confocal_FISH FOVs 1-18,20 (patch svd: FOVs 1-6 only) by benchmark_all.py
    "truncated svd k=20 (tuned)": partial(truncated_svd, k=20),
    "gavish-donoho svd": gavish_donoho_svd,
    "spectral svd alpha=3.16 (tuned)": partial(spectral_filtered_svd, alpha=3.16),
    "patch svd k=4 (tuned)": partial(patch_svd_denoise, patch_size=8, stride=2, k_keep=4),
}


def evaluate(method, noisy, gt):
    """Score ``method`` on each image; returns a list of ``(psnr, ssim)``."""
    scores = []
    for noisy_image, gt_image in zip(noisy, gt):
        denoised = np.clip(method(noisy_image.copy()), 0.0, 1.0)
        scores.append(score_model(denoised, gt_image))
    return scores


def main():
    parser = argparse.ArgumentParser(description="Denoise and score FMD test pairs")
    parser.add_argument("--microscope", default="confocal", choices=MICROSCOPES)
    parser.add_argument("--noise-level", default="raw", choices=NOISE_LEVELS)
    parser.add_argument("--export-npz", action="store_true", help="also save the pairs to data/")
    parser.add_argument("--preview", action="store_true", help="save a Gaussian blur comparison for the first pair")
    args = parser.parse_args()
    tag = f"{args.microscope}_test_mix_{args.noise_level}"

    names, noisy, gt = load_pairs(find_test_mix_pairs(args.microscope, args.noise_level))
    print(f"loaded {len(names)} {tag} pairs of shape {noisy.shape[1:]}")
    if args.preview:
        preview_index = names.index("Confocal_FISH_1") if "Confocal_FISH_1" in names else 0
        preview_path = DATA_ROOT / "results" / f"{tag}_gaussian_preview_{names[preview_index]}.png"
        save_gaussian_preview(noisy[preview_index], gt[preview_index], preview_path)
        print(f"Gaussian comparison preview written to {preview_path}")
    if args.export_npz:
        out = DATA_ROOT / "data" / f"{tag}.npz"
        save_npz(out, names, noisy, gt)
        print(f"wrote {out}")

    rows = []
    print(f"\n{'method':<32} {'mean PSNR':>10} {'mean SSIM':>10}")
    for method_name, method in METHODS.items():
        scores = evaluate(method, noisy, gt)
        rows += [(method_name, n, ps, ss) for n, (ps, ss) in zip(names, scores)]
        mean_psnr, mean_ssim = np.mean(scores, axis=0)
        print(f"{method_name:<32} {mean_psnr:>10.4f} {mean_ssim:>10.4f}")

    out = DATA_ROOT / "results" / f"{tag}_scores.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "name", "psnr", "ssim"])
        writer.writerows((m, n, f"{ps:.4f}", f"{ss:.4f}") for m, n, ps, ss in rows)
    print(f"\nper-image scores written to {out}")


if __name__ == "__main__":
    main()
