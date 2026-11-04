from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

def apply_gaussian_baseline(noisy_matrix, sigma=1.0):
    # sigma controls the radius of the blur. 
    # Try sigma=1.0, 2.0, and 3.0 to see how it destroys edges.
    blurred_matrix = gaussian_filter(noisy_matrix, sigma=sigma)
    return blurred_matrix


def save_gaussian_preview(noisy_matrix, gt_matrix, output_path):
    """Save raw, ground-truth, and Gaussian-filtered images side by side."""
    panels = [
        ("Raw noisy", noisy_matrix),
        ("Ground truth", gt_matrix),
        ("Gaussian sigma=1", apply_gaussian_baseline(noisy_matrix, sigma=1.0)),
        ("Gaussian sigma=2", apply_gaussian_baseline(noisy_matrix, sigma=2.0)),
        ("Gaussian sigma=3", apply_gaussian_baseline(noisy_matrix, sigma=3.0)),
    ]
    height, width = noisy_matrix.shape
    title_height = 32
    preview = np.zeros((height + title_height, width * len(panels), 3), dtype=np.uint8)

    for index, (title, image) in enumerate(panels):
        tile = preview[:, index * width:(index + 1) * width]
        tile[title_height:] = cv2.cvtColor(
            np.clip(image * 255.0, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR
        )
        cv2.putText(tile, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), preview):
        raise OSError(f"could not write preview image to {output_path}")
