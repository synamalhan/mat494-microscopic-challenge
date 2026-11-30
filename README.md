# mat494-microscopic-challenge

## Dataset

This project uses the **Fluorescence Microscopy Denoising (FMD)** dataset from
Zhang et al., *A Poisson-Gaussian Denoising Dataset with Real Fluorescence Microscopy Images*, CVPR 2019
([paper](https://arxiv.org/abs/1812.10366), [original repo](https://github.com/yinhaoz/denoising-fluorescence)).

The images (~9 GB) are not stored in git. Download them with the script below.

### Requirements

- **Python 3.9 or newer.** Nothing else: the script uses only the standard library, so there's no `pip install` and no `wget` or `curl`.
  Check with `python --version` (or `python3 --version` on macOS/Linux). If needed, install from [python.org](https://www.python.org/downloads/).
- **~10 GB free disk space** for everything (about 3.3 GB confocal, 3.1 GB two-photon and 2.2 GB widefield, plus room for one archive while it downloads).
- An internet connection. Files come from Google Drive at roughly 10–20 MB/s, so the full set takes about 10–15 minutes.

### Download

From the repo root:

```bash
bash download_dataset.sh                         # everything (finds Python for you)
python download_dataset.py                       # same thing, run directly
python download_dataset.py confocal              # one microscope
python download_dataset.py twophoton widefield   # any combination
python download_dataset.py --out D:/data/fmd     # somewhere other than the repo
```

Use `python3` instead of `python` on macOS/Linux if that's how Python is installed.
Missing folders are created automatically. If the download is interrupted, just run the command again; finished sets are skipped.
If Google Drive says the download quota is exceeded, wait a few hours and retry.

### Layout

```
confocal/    Confocal_BPAE_B  Confocal_BPAE_G  Confocal_BPAE_R  Confocal_FISH  Confocal_MICE  test_mix
twophoton/   TwoPhoton_BPAE_B TwoPhoton_BPAE_G TwoPhoton_BPAE_R TwoPhoton_MICE  test_mix
widefield/   WideField_BPAE_B WideField_BPAE_G WideField_BPAE_R test_mix
```

Each set (e.g. `confocal/Confocal_FISH/`) contains:

| Folder | Contents |
|---|---|
| `raw/` | Noisy single captures |
| `avg2/`, `avg4/`, `avg8/`, `avg16/` | Averages of 2/4/8/16 captures (decreasing noise) |
| `gt/` | Ground truth, the average of all 50 captures |

Inside each of these are folders `1` … `20`, one per field of view. `raw/` and the `avgN/` folders hold 50 PNGs per field of view, and `gt/` holds one.
Field of view `19` is the paper's test split.

`test_mix/` is the paper's mixed test set (one image per field of view and noise level), split so each microscope folder gets its own images.

## Preprocessing

```bash
pip install -r requirements.txt
```

`preprocessing.py` loads noisy/ground-truth pairs as float64 arrays in `[0, 1]`, the format `utils.score_model` expects:

```python
import numpy as np
from preprocessing import find_test_mix_pairs, load_pairs, to_patch_matrix, from_patch_matrix
from utils import score_model

names, noisy, gt = load_pairs(find_test_mix_pairs("confocal"))  # noisy, gt: (20, 512, 512)

denoised = my_conv_denoiser(noisy[0])           # convolution: use the 2D image directly
U, S, Vt = np.linalg.svd(noisy[0])              # SVD on the whole image
M = to_patch_matrix(noisy[0], patch_size=8)     # patch SVD: (n_patches, 64) matrix
image = from_patch_matrix(M, noisy[0].shape, patch_size=8)

print(names[0], score_model(denoised, gt[0]))   # (PSNR, SSIM)
```

`find_set_pairs("Confocal_FISH", fov=19)` gives the 50 raw captures of one field of view against its ground truth.
`python preprocessing.py` exports the test_mix pairs to `data/confocal_test_mix_raw.npz` (read it back with `load_npz`).

## Running everything

`python main.py` loads the test pairs, runs every method in `METHODS`, prints mean PSNR/SSIM per method and writes per-image scores to `results/<microscope>_test_mix_<noise-level>_scores.csv`.
`python fov19_baseline.py` scores the 50 Confocal_FISH FOV 19 raw captures and writes `results/confocal_fish_fov19_gaussian_scores.csv`.
To add a method, write a function that takes the noisy 2D array and returns the denoised one, then add it to `METHODS` in `main.py`.
Options: `--microscope`, `--noise-level`, `--export-npz`.

## Baseline

`pytest -s` scores the raw noisy image against ground truth with no denoising, which is the number any method has to beat.
Per-image scores are written to `results/baseline_noisy_vs_gt.csv`.

| Confocal test_mix (raw) | PSNR (dB) | SSIM |
|---|---|---|
| `Confocal_FISH_1` | 22.88 | 0.456 |
| Mean over all 20 images | 29.13 | 0.710 |

## Gaussian filter

`python gaussian_tuning.py` sweeps sigma from 0.6 to 2.5 on Confocal_FISH FOVs 1–18 and 20 (5 frames each), picks the best-PSNR sigma, and reports it on all 50 frames of test FOV 19.
It writes `results/gaussian_sigma_tuning.csv` and `results/gaussian_sigma_sweep.png`.

| Confocal_FISH | sigma | PSNR (dB) | SSIM |
|---|---|---|---|
| Tuning FOVs (95 frames) | 1.3 | 35.90 | 0.922 |
| Test FOV 19 (50 frames) | 1.3 | 31.71 | 0.873 |
| Test FOV 19, no denoising | – | 22.82 | 0.452 |

The best sigma on the test FOV is 1.2 (31.72 dB), so the tuned value transfers well. Larger sigma raises SSIM up to about 1.6, but then PSNR starts to drop.
