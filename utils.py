import numpy as np
import cv2
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

def load_image_pair(noisy_path, gt_path):
    # Load images in grayscale
    noisy = cv2.imread(noisy_path, cv2.IMREAD_GRAYSCALE)
    gt = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
    
    # CRITICAL: Normalize matrices to float between 0.0 and 1.0
    noisy_matrix = noisy.astype(np.float64) / 255.0
    gt_matrix = gt.astype(np.float64) / 255.0
    
    return noisy_matrix, gt_matrix

def score_model(denoised_matrix, gt_matrix):
    # Calculate PSNR and SSIM to evaluate how well the math worked
    p_score = psnr(gt_matrix, denoised_matrix, data_range=1.0)
    s_score = ssim(gt_matrix, denoised_matrix, data_range=1.0)
    return p_score, s_score
