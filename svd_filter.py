#!/usr/bin/env python3
"""
svd_filter.py - SVD, Spectral Filtering, and Structure Matrix Denoising for MAT 494
Author: Krutarth Thakkar
Project: 2D Fluorescence Microscopy Denoising (FMD)

This module provides mathematically grounded matrix decomposition techniques:
1. Global Truncated SVD (TSVD) rank-reduction.
2. Gavish-Donoho Optimal Hard Thresholding for Singular Values (RMT).
3. Spectral Filtering with Wiener / Tikhonov filter factors.
4. Patch-based / Local Structured SVD.
5. Structure Tensor (Structure Matrix) computation and edge coherence analysis.
"""

import numpy as np
import scipy.ndimage as ndi


def truncated_svd(image: np.ndarray, k: int) -> np.ndarray:
    """
    Computes rank-k truncated SVD reconstruction:
        X_k = sum_{i=1}^k sigma_i * u_i * v_i^T
    
    Parameters:
        image: 2D float numpy array in range [0, 1].
        k: Rank to retain (1 <= k <= min(m, n)).
        
    Returns:
        Reconstructed 2D float numpy array clipped to [0, 1].
    """
    m, n = image.shape
    k = max(1, min(k, min(m, n)))
    U, S, Vt = np.linalg.svd(image, full_matrices=False)
    recon = np.dot(U[:, :k] * S[:k], Vt[:k, :])
    return np.clip(recon, 0.0, 1.0)


def spectral_filtered_svd(image: np.ndarray, alpha: float, filter_type: str = "wiener") -> np.ndarray:
    """
    Applies continuous spectral filter factors f_i to singular values:
        Wiener / Tikhonov: f_i = sigma_i^2 / (sigma_i^2 + alpha^2)
        Exponential:       f_i = 1 - exp(- (sigma_i / alpha)^2)
        
    Parameters:
        image: 2D float numpy array in range [0, 1].
        alpha: Regularization / filter parameter.
        filter_type: 'wiener' or 'exponential'.
        
    Returns:
        Filtered 2D float numpy array clipped to [0, 1].
    """
    U, S, Vt = np.linalg.svd(image, full_matrices=False)
    
    if filter_type.lower() == "wiener":
        factors = (S ** 2) / (S ** 2 + alpha ** 2)
    elif filter_type.lower() == "exponential":
        factors = 1.0 - np.exp(- (S / max(alpha, 1e-8)) ** 2)
    else:
        raise ValueError(f"Unknown filter_type: {filter_type}. Choose 'wiener' or 'exponential'.")
        
    filtered_S = S * factors
    recon = np.dot(U * filtered_S, Vt)
    return np.clip(recon, 0.0, 1.0)


def gavish_donoho_optimal_svd(image: np.ndarray, sigma_noise: float = None):
    """
    Computes the asymptotically optimal singular value hard threshold tau*
    under white noise according to Gavish & Donoho (IEEE Trans. Inf. Theory, 2014).
    
    Parameters:
        image: 2D float numpy array.
        sigma_noise: Known standard deviation of noise, or None for empirical estimation.
        
    Returns:
        denoised: Reconstructed 2D image.
        k_opt: Number of singular values retained.
        tau: Optimal singular value cutoff threshold.
    """
    m, n = image.shape
    transposed = False
    if m > n:
        image = image.T
        m, n = image.shape
        transposed = True
        
    beta = m / n
    U, S, Vt = np.linalg.svd(image, full_matrices=False)
    
    if sigma_noise is not None:
        lambda_star = np.sqrt(2 * (beta + 1) + (8 * beta) / ((beta + 1) + np.sqrt(beta**2 + 14 * beta + 1)))
        tau = lambda_star * np.sqrt(n) * sigma_noise
    else:
        # Unknown noise case: use median singular value
        omega_beta = 0.56 * (beta ** 3) - 0.95 * (beta ** 2) + 1.82 * beta + 1.43
        s_med = np.median(S)
        tau = omega_beta * s_med
        
    k_opt = max(1, int(np.sum(S > tau)))
    recon = np.dot(U[:, :k_opt] * S[:k_opt], Vt[:k_opt, :])
    
    if transposed:
        recon = recon.T
        
    return np.clip(recon, 0.0, 1.0), k_opt, tau


def patch_svd_denoise(image: np.ndarray, patch_size: int = 8, stride: int = 2, k_keep: int = 8) -> np.ndarray:
    """
    Patch-based SVD Denoising:
    Overcomes the global spatial non-stationarity of microscopy images by decomposing
    overlapping local patches stacked into a patch structure matrix P in R^(p^2 x M).
    
    Parameters:
        image: 2D float numpy array in range [0, 1].
        patch_size: Square patch side length p (e.g. 8).
        stride: Step size between patches (e.g. 2).
        k_keep: Number of singular values retained in the patch matrix.
        
    Returns:
        Averaged reconstructed 2D image clipped to [0, 1].
    """
    h, w = image.shape
    patches = []
    coords = []
    
    for r in range(0, h - patch_size + 1, stride):
        for c in range(0, w - patch_size + 1, stride):
            p = image[r:r + patch_size, c:c + patch_size]
            patches.append(p.flatten())
            coords.append((r, c))
            
    P = np.array(patches).T # Shape: (patch_size^2, num_patches)
    Up, Sp, Vpt = np.linalg.svd(P, full_matrices=False)
    k_eff = max(1, min(k_keep, len(Sp)))
    
    P_recon = np.dot(Up[:, :k_eff] * Sp[:k_eff], Vpt[:k_eff, :])
    
    # Accumulate patches back with uniform weighting
    recon_img = np.zeros_like(image)
    weights = np.zeros_like(image)
    
    for idx, (r, c) in enumerate(coords):
        patch = P_recon[:, idx].reshape(patch_size, patch_size)
        recon_img[r:r + patch_size, c:c + patch_size] += patch
        weights[r:r + patch_size, c:c + patch_size] += 1.0
        
    recon_img /= np.maximum(weights, 1e-8)
    return np.clip(recon_img, 0.0, 1.0)


def compute_structure_tensor(image: np.ndarray, sigma: float = 1.0, rho: float = 2.0):
    """
    Computes the 2D Continuous Structure Matrix (Structure Tensor):
        J_rho = K_rho * [ (nabla I_sigma) (nabla I_sigma)^T ]
        
    Parameters:
        image: 2D float numpy array.
        sigma: Inner scale for gradient calculation (pre-smoothing).
        rho: Outer scale for neighborhood integration (structural averaging).
        
    Returns:
        lambda1, lambda2: Principal eigenvalues of the structure tensor (lambda1 >= lambda2).
        coherence: Directional structural coherence measure in [0, 1].
                   (High along cell edges/filaments, low in isotropic noise/flat background).
    """
    smoothed = ndi.gaussian_filter(image, sigma=sigma)
    Iy, Ix = np.gradient(smoothed)
    
    J11 = ndi.gaussian_filter(Ix * Ix, sigma=rho)
    J22 = ndi.gaussian_filter(Iy * Iy, sigma=rho)
    J12 = ndi.gaussian_filter(Ix * Iy, sigma=rho)
    
    trace = J11 + J22
    det = J11 * J22 - (J12 ** 2)
    disc = np.sqrt(np.maximum(trace ** 2 - 4 * det, 0.0))
    
    lambda1 = 0.5 * (trace + disc)
    lambda2 = 0.5 * (trace - disc)
    
    coherence = ((lambda1 - lambda2) / (lambda1 + lambda2 + 1e-8)) ** 2
    return lambda1, lambda2, coherence


def compute_scree_data(image: np.ndarray):
    """
    Computes singular values and cumulative explained energy for scree analysis.
    """
    _, S, _ = np.linalg.svd(image, full_matrices=False)
    cum_energy = np.cumsum(S ** 2) / np.sum(S ** 2)
    return S, cum_energy
