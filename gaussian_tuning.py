"""Tune the Gaussian baseline sigma on Confocal_FISH FOVs 1-18,20, then report it on test FOV 19.

Same protocol as results/tikhonov_lambda_tuning.csv: 5 frames per tuning FOV, all 50 test frames.
Writes results/gaussian_sigma_tuning.csv and results/gaussian_sigma_sweep.png.
"""

import csv

import matplotlib.pyplot as plt
import numpy as np

from baseline import apply_gaussian_baseline
from preprocessing import DATA_ROOT, TEST_FOV, find_set_pairs, load_pairs
from utils import score_model

IMAGE_SET = "Confocal_FISH"
TUNE_FOVS = [f for f in range(1, 21) if f != TEST_FOV]
FRAMES_PER_TUNE_FOV = 5
SIGMAS = np.round(np.arange(0.6, 2.51, 0.1), 2)


def sweep(noisy, gt):
    """Mean (PSNR, SSIM) over all images for every sigma in SIGMAS."""
    return np.array([
        np.mean([score_model(apply_gaussian_baseline(n, sigma=s), g) for n, g in zip(noisy, gt)], axis=0)
        for s in SIGMAS
    ])


def main():
    tune_pairs = [p for f in TUNE_FOVS for p in find_set_pairs(IMAGE_SET, fov=f)[:FRAMES_PER_TUNE_FOV]]
    _, tune_noisy, tune_gt = load_pairs(tune_pairs)
    _, test_noisy, test_gt = load_pairs(find_set_pairs(IMAGE_SET, fov=TEST_FOV))
    print(f"tuning on {len(tune_noisy)} frames, testing on {len(test_noisy)} frames")

    tune, test = sweep(tune_noisy, tune_gt), sweep(test_noisy, test_gt)
    best = int(np.argmax(tune[:, 0]))
    best_sigma = SIGMAS[best]
    print(f"tuned sigma={best_sigma:g}: tune {tune[best, 0]:.3f} dB / {tune[best, 1]:.4f}, "
          f"test {test[best, 0]:.3f} dB / {test[best, 1]:.4f}")
    oracle = int(np.argmax(test[:, 0]))
    print(f"(best on test: sigma={SIGMAS[oracle]:g}, {test[oracle, 0]:.3f} dB)")

    out = DATA_ROOT / "results"
    out.mkdir(parents=True, exist_ok=True)
    fovs = {"tune": ",".join(map(str, TUNE_FOVS)), "test": str(TEST_FOV)}
    frames = {"tune": FRAMES_PER_TUNE_FOV, "test": len(test_noisy)}
    with (out / "gaussian_sigma_tuning.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "image_set", "fovs", "frames_per_fov", "sigma", "psnr", "ssim"])
        for split, scores in (("tune", tune), ("test", test)):
            for s, (p, q) in zip(SIGMAS, scores):
                w.writerow([split, IMAGE_SET, fovs[split], frames[split], f"{s:g}", f"{p:.3f}", f"{q:.4f}"])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    for ax, col, label in [(ax1, 0, "PSNR (dB)"), (ax2, 1, "SSIM")]:
        ax.plot(SIGMAS, tune[:, col], marker="o", label="tuning FOVs")
        ax.plot(SIGMAS, test[:, col], marker="o", label=f"test FOV {TEST_FOV}")
        ax.axvline(best_sigma, color="0.35", ls="--", lw=1, label=f"tuned sigma = {best_sigma:g}")
        ax.set_ylabel(label)
        ax.grid(True, alpha=0.25)
    ax1.legend(frameon=False)
    ax1.set_title(f"Gaussian baseline vs. sigma ({IMAGE_SET})")
    ax2.set_xlabel("sigma")
    fig.tight_layout()
    fig.savefig(out / "gaussian_sigma_sweep.png", dpi=200)
    print(f"wrote {out / 'gaussian_sigma_tuning.csv'} and {out / 'gaussian_sigma_sweep.png'}")


if __name__ == "__main__":
    main()
