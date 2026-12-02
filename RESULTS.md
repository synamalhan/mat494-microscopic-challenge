# Method comparison

`python benchmark_all.py` runs every method on Confocal_FISH FOV 19 (all 50 raw frames), tuning each parameter on one frame from each of FOVs 1–18 and 20, and writes `results/method_comparison.csv` / `.md`.
Time is wall-clock seconds per 512×512 image after one warm-up call, on an Apple M3 Pro (11 cores, 18 GB), Python 3.14, NumPy 2.5, SciPy 1.18. Timings vary a little between runs.

| Method | Parameter | PSNR (dB) | SSIM | Time / image (s) |
|---|---|---|---|---|
| Noisy (no denoising) | - | 22.81 | 0.452 | 0.0000 |
| Gaussian filter | sigma=1.3 | 31.71 | 0.872 | 0.0045 |
| Tikhonov (Laplacian, CG) | lambda=2 | 31.71 | 0.874 | 0.2250 |
| Global truncated SVD | k=20 | 27.27 | 0.667 | 0.0433 |
| Gavish-Donoho SVD | none (automatic) | 26.59 | 0.627 | 0.0412 |
| Spectral (Wiener) SVD | alpha=3.16 | 27.69 | 0.699 | 0.0413 |
| Total variation (Chambolle) | weight=0.1 | 31.37 | 0.886 | 0.0236 |
| Patch SVD (8x8, stride 2) | k=4 | 31.23 | 0.871 | 0.6930 |

| Method | Pros | Cons |
|---|---|---|
| Gaussian | Fastest by far, one parameter, no setup, ties for best PSNR | Blurs edges and fine structure; the same blur everywhere |
| Tikhonov | Best PSNR/SSIM among the quadratic methods, principled and explained by theory, preserves mean intensity | 50x slower than Gaussian, same smoothness assumption (a quadratic penalty is a smarter blur), CG stops silently at maxiter for large lambda, first call also builds a sparse matrix (about 0.1 s extra) |
| Global SVD (truncated, Gavish-Donoho, spectral) | Simple, one SVD per image, Gavish-Donoho needs no tuning | 4–5 dB worse than the rest: one low-rank model for the whole image cannot represent local detail, and the noise here is not white, which breaks the Gavish-Donoho assumptions |
| Total variation | Highest SSIM (0.886), keeps edges sharper, 10x faster than Tikhonov | Slightly lower PSNR than Gaussian/Tikhonov, can flatten textures into patches, iterative |
| Patch SVD | Local low-rank model, competitive PSNR/SSIM after tuning (k=4), no blur parameter | Slowest by far (155x Gaussian), the patch loops are pure Python, several parameters (patch size, stride, rank) |

**Takeaway:** Gaussian, Tikhonov and patch SVD are tied on PSNR (about 31.2–31.7 dB) and SSIM (about 0.87), but Gaussian gets there 50–155x faster. Total variation is the best choice if edge quality (SSIM) matters. Global SVD is not competitive on this data. Only the SVD and TV parameters were tuned on 19 frames, while the Gaussian and Tikhonov parameters come from earlier, larger tuning runs.
