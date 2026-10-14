from scipy.ndimage import gaussian_filter

def apply_gaussian_baseline(noisy_matrix, sigma=1.0):
    # sigma controls the radius of the blur. 
    # Try sigma=1.0, 2.0, and 3.0 to see how it destroys edges.
    blurred_matrix = gaussian_filter(noisy_matrix, sigma=sigma)
    return blurred_matrix
