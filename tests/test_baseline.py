"""Baseline: score the noisy image against ground truth with no denoising applied.

Run with ``pytest -s`` to see the scores. All test_mix scores are also written
to ``results/baseline_noisy_vs_gt.csv``.
"""

import csv
import hashlib
from pathlib import Path

import cv2
import numpy as np
import pytest

from preprocessing import (
    DATA_ROOT,
    find_test_mix_pairs,
    from_patch_matrix,
    load_pair,
    to_patch_matrix,
)
from baseline import apply_gaussian_baseline, save_gaussian_preview
from utils import score_model

MICROSCOPE = "confocal"
PAIR_NAME = "Confocal_FISH_1"
RESULTS_CSV = DATA_ROOT / "results" / "baseline_noisy_vs_gt.csv"


def test_gaussian_baseline_softens_step_edge(tmp_path):
    image = np.zeros((32, 32), dtype=np.float64)
    image[:, 16:] = 1.0

    blurred = apply_gaussian_baseline(image, sigma=2.0)

    assert np.max(np.abs(np.diff(blurred[16]))) < np.max(np.abs(np.diff(image[16])))
    preview_path = tmp_path / "gaussian-preview.png"
    save_gaussian_preview(image, image, preview_path)
    preview = cv2.imread(str(preview_path), cv2.IMREAD_COLOR)
    assert preview is not None
    assert preview.shape == (64, 32 * 5, 3)


@pytest.fixture(scope="module")
def pairs():
    try:
        return find_test_mix_pairs(MICROSCOPE)
    except FileNotFoundError as e:
        pytest.skip(str(e))


@pytest.fixture(scope="module")
def pair(pairs):
    return next(p for p in pairs if p.name == PAIR_NAME)


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def test_baseline_on_unmodified_pair(pair):
    file_hashes = (_sha256(pair.noisy_path), _sha256(pair.gt_path))
    noisy, gt = load_pair(pair)
    noisy_before, gt_before = noisy.copy(), gt.copy()

    p_score, s_score = score_model(noisy, gt)
    print(f"\n{pair.name} baseline (noisy vs gt): PSNR={p_score:.4f} dB  SSIM={s_score:.4f}")

    np.testing.assert_array_equal(noisy, noisy_before)
    np.testing.assert_array_equal(gt, gt_before)
    assert (_sha256(pair.noisy_path), _sha256(pair.gt_path)) == file_hashes
    assert noisy.dtype == np.float64 and 0.0 <= noisy.min() and noisy.max() <= 1.0
    assert np.isfinite(p_score) and 0 < p_score < 50
    assert 0 < s_score < 1


def test_score_model_perfect_match(pair):
    _, gt = load_pair(pair)
    p_score, s_score = score_model(gt, gt)
    assert p_score == np.inf
    assert s_score == pytest.approx(1.0)


def test_patch_matrix_round_trip(pair):
    noisy, _ = load_pair(pair)
    matrix = to_patch_matrix(noisy, patch_size=8)
    assert matrix.shape == ((512 - 7) ** 2, 64)
    np.testing.assert_allclose(from_patch_matrix(matrix, noisy.shape, patch_size=8), noisy)


def test_record_baseline_all_test_mix(pairs):
    rows = []
    for p in pairs:
        noisy, gt = load_pair(p)
        p_score, s_score = score_model(noisy, gt)
        rows.append((p.name, p_score, s_score))

    RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_CSV, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["name", "psnr", "ssim"])
        writer.writerows((n, f"{ps:.4f}", f"{ss:.4f}") for n, ps, ss in rows)

    mean_psnr = np.mean([r[1] for r in rows])
    mean_ssim = np.mean([r[2] for r in rows])
    print(f"\n{MICROSCOPE} test_mix baseline over {len(rows)} pairs: "
          f"mean PSNR={mean_psnr:.4f} dB  mean SSIM={mean_ssim:.4f}")
    for name, ps, ss in rows:
        print(f"  {name:<20} PSNR={ps:8.4f}  SSIM={ss:.4f}")

    assert len(rows) == 20
    assert all(np.isfinite(ps) for _, ps, _ in rows)
