"""Full-reference image quality metrics: MSE, PSNR and SSIM.

All metrics compare an image against its sharp ground-truth reference
on the uint8 [0, 255] grayscale range.
"""
from __future__ import annotations

import numpy as np
from skimage.metrics import structural_similarity

MAX_I = 255.0


def mse(ref: np.ndarray, img: np.ndarray) -> float:
    """Mean Squared Error:  (1/MN) * sum (ref - img)^2."""
    d = ref.astype(np.float64) - img.astype(np.float64)
    return float(np.mean(d * d))


def psnr(ref: np.ndarray, img: np.ndarray) -> float:
    """Peak Signal-to-Noise Ratio in dB:  10 * log10(MAX^2 / MSE)."""
    m = mse(ref, img)
    if m == 0:
        return float("inf")
    return float(10.0 * np.log10(MAX_I ** 2 / m))


def ssim(ref: np.ndarray, img: np.ndarray) -> float:
    """Structural Similarity Index (Wang et al., 2004), Gaussian-weighted 11x11 window."""
    return float(structural_similarity(ref, img, data_range=MAX_I, gaussian_weights=True,
                                       sigma=1.5, use_sample_covariance=False))


def all_metrics(ref: np.ndarray, img: np.ndarray) -> dict[str, float]:
    """Return {'PSNR', 'SSIM', 'MSE'} for one image pair."""
    m = mse(ref, img)
    p = float("inf") if m == 0 else float(10.0 * np.log10(MAX_I ** 2 / m))
    return {"PSNR": p, "SSIM": ssim(ref, img), "MSE": m}


METRIC_INFO = {
    "PSNR": {"unit": "dB", "higher_is_better": True},
    "SSIM": {"unit": "", "higher_is_better": True},
    "MSE": {"unit": "", "higher_is_better": False},
}
