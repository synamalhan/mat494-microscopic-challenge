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
