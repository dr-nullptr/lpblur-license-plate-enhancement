from __future__ import annotations

import numpy as np
from skimage.metrics import structural_similarity

MAX_I = 255.0


def mse(ref: np.ndarray, img: np.ndarray) -> float:
    d = ref.astype(np.float64) - img.astype(np.float64)
    return float(np.mean(d * d))


def psnr(ref: np.ndarray, img: np.ndarray) -> float:
    m = mse(ref, img)
    if m == 0:
        return float("inf")
    return float(10.0 * np.log10(MAX_I ** 2 / m))


def ssim(ref: np.ndarray, img: np.ndarray) -> float:
    return float(structural_similarity(ref, img, data_range=MAX_I, gaussian_weights=True,
                                       sigma=1.5, use_sample_covariance=False))


def all_metrics(ref: np.ndarray, img: np.ndarray) -> dict[str, float]:
    m = mse(ref, img)
    p = float("inf") if m == 0 else float(10.0 * np.log10(MAX_I ** 2 / m))
    return {"PSNR": p, "SSIM": ssim(ref, img), "MSE": m}

METRIC_INFO = {
    "PSNR": {"unit": "dB", "higher_is_better": True},
    "SSIM": {"unit": "", "higher_is_better": True},
    "MSE": {"unit": "", "higher_is_better": False},
}
