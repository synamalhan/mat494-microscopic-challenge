"""Score the Gaussian baseline methods on Confocal_FISH FOV 19."""

import csv

import numpy as np

from main import METHODS, evaluate
from preprocessing import DATA_ROOT, find_set_pairs, load_pairs


def main():
    names, noisy, gt = load_pairs(find_set_pairs("Confocal_FISH", fov=19))
    print(f"loaded {len(names)} Confocal_FISH FOV 19 pairs of shape {noisy.shape[1:]}")

    rows = []
    print(f"\n{'method':<24} {'mean PSNR':>10} {'mean SSIM':>10}")
    for method_name, method in METHODS.items():
        scores = evaluate(method, noisy, gt)
        rows.extend((method_name, name, psnr, ssim) for name, (psnr, ssim) in zip(names, scores))
        mean_psnr, mean_ssim = np.mean(scores, axis=0)
        print(f"{method_name:<24} {mean_psnr:>10.4f} {mean_ssim:>10.4f}")

    output_path = DATA_ROOT / "results" / "confocal_fish_fov19_gaussian_scores.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["method", "name", "psnr", "ssim"])
        writer.writerows((method, name, f"{psnr:.4f}", f"{ssim:.4f}") for method, name, psnr, ssim in rows)
    print(f"\nper-image scores written to {output_path}")


if __name__ == "__main__":
    main()
