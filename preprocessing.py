"""Load FMD noisy/ground-truth pairs as float matrices ready for denoising.

Every image comes back as a 2D float64 array in [0.0, 1.0] (via
``utils.load_image_pair``), which is the format ``utils.score_model`` expects.

- Convolution methods (Gaussian, median, ...): use the 2D arrays directly.
- SVD on the whole image: ``np.linalg.svd(noisy)`` works on the 2D array as is.
- Patch-based SVD / low-rank methods: ``to_patch_matrix`` turns an image into a
  (n_patches, patch_size**2) matrix; ``from_patch_matrix`` rebuilds the image,
  averaging overlapping patches.

Example::

    from preprocessing import find_test_mix_pairs, load_pairs
    from utils import score_model

    names, noisy, gt = load_pairs(find_test_mix_pairs("confocal"))
    denoised = my_denoiser(noisy[0])
    print(names[0], score_model(denoised, gt[0]))

Run ``python preprocessing.py`` to export the pairs to a single ``.npz`` file.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.image import (
    extract_patches_2d,
    reconstruct_from_patches_2d,
)

from utils import load_image_pair

DATA_ROOT = Path(__file__).resolve().parent
MICROSCOPES = ("confocal", "twophoton", "widefield")
NOISE_LEVELS = ("raw", "avg2", "avg4", "avg8", "avg16")
TEST_FOV = 19


@dataclass(frozen=True)
class PairPaths:
    name: str
    noisy_path: Path
    gt_path: Path


def find_test_mix_pairs(microscope="confocal", noise_level="raw", root=DATA_ROOT):
    """Pairs from ``<microscope>/test_mix``: one image per set and field of view."""
    _check_choice(microscope, MICROSCOPES)
    _check_choice(noise_level, NOISE_LEVELS)
    test_mix = Path(root) / microscope / "test_mix"
    noisy_dir = test_mix / noise_level
    if not noisy_dir.is_dir():
        raise FileNotFoundError(
            f"{noisy_dir} not found; run `python download_dataset.py {microscope}`"
        )
    return [
        PairPaths(p.stem, p, test_mix / "gt" / p.name)
        for p in sorted(noisy_dir.glob("*.png"))
    ]


def find_set_pairs(image_set="Confocal_FISH", fov=TEST_FOV, noise_level="raw", root=DATA_ROOT):
    """Pairs for one field of view of a set: each noisy capture against ``gt/<fov>/avg50.png``."""
    _check_choice(noise_level, NOISE_LEVELS)
    set_dir = Path(root) / image_set.split("_")[0].lower() / image_set
    noisy_dir = set_dir / noise_level / str(fov)
    gt_path = set_dir / "gt" / str(fov) / "avg50.png"
    if not noisy_dir.is_dir() or not gt_path.is_file():
        raise FileNotFoundError(f"{noisy_dir} or {gt_path} not found")
    return [
        PairPaths(f"{image_set}_{fov}_{p.stem}", p, gt_path)
        for p in sorted(noisy_dir.glob("*.png"))
    ]


def load_pair(pair):
    """Return ``(noisy, gt)`` as float64 arrays in [0, 1]."""
    for path in (pair.noisy_path, pair.gt_path):
        if not Path(path).is_file():
            raise FileNotFoundError(path)
    noisy, gt = load_image_pair(str(pair.noisy_path), str(pair.gt_path))
    if noisy.shape != gt.shape:
        raise ValueError(f"{pair.name}: noisy {noisy.shape} != gt {gt.shape}")
    return noisy, gt


def load_pairs(pairs):
    """Return ``(names, noisy, gt)``; ``noisy`` and ``gt`` are stacked as (N, H, W)."""
    if not pairs:
        raise ValueError("no image pairs given")
    loaded = [load_pair(p) for p in pairs]
    names = [p.name for p in pairs]
    noisy = np.stack([n for n, _ in loaded])
    gt = np.stack([g for _, g in loaded])
    return names, noisy, gt


def to_patch_matrix(image, patch_size=8):
    """All overlapping ``patch_size`` x ``patch_size`` patches, one flattened patch per row."""
    patches = extract_patches_2d(image, (patch_size, patch_size))
    return patches.reshape(len(patches), -1)


def from_patch_matrix(matrix, image_shape, patch_size=8):
    """Inverse of ``to_patch_matrix``; overlapping pixels are averaged."""
    patches = matrix.reshape(-1, patch_size, patch_size)
    return reconstruct_from_patches_2d(patches, image_shape)


def save_npz(path, names, noisy, gt):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, names=np.array(names), noisy=noisy, gt=gt)


def load_npz(path):
    """Return ``(names, noisy, gt)`` from a file written by ``save_npz``."""
    with np.load(path) as data:
        return list(data["names"]), data["noisy"], data["gt"]


def _check_choice(value, choices):
    if value not in choices:
        raise ValueError(f"{value!r} is not one of {choices}")


def main():
    parser = argparse.ArgumentParser(description="Export FMD test_mix pairs to .npz")
    parser.add_argument("--microscope", default="confocal", choices=MICROSCOPES)
    parser.add_argument("--noise-level", default="raw", choices=NOISE_LEVELS)
    parser.add_argument("--out", type=Path, help="default: data/<microscope>_test_mix_<noise-level>.npz")
    args = parser.parse_args()

    out = args.out or DATA_ROOT / "data" / f"{args.microscope}_test_mix_{args.noise_level}.npz"
    names, noisy, gt = load_pairs(find_test_mix_pairs(args.microscope, args.noise_level))
    save_npz(out, names, noisy, gt)
    print(f"wrote {len(names)} pairs of shape {noisy.shape[1:]} to {out}")


if __name__ == "__main__":
    main()
