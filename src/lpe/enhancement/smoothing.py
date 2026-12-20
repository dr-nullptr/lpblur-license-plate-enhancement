"""Spatial smoothing filters: Gaussian and Median."""
from __future__ import annotations

import cv2
import numpy as np


def gaussian_filter(img: np.ndarray, ksize: int = 3, sigma: float = 1.0) -> np.ndarray:
    """Linear Gaussian low-pass filter (suppresses Gaussian-like noise)."""
    k = int(ksize) | 1  # force odd
    return cv2.GaussianBlur(img, (k, k), sigmaX=float(sigma), sigmaY=float(sigma),
                            borderType=cv2.BORDER_REFLECT)


def median_filter(img: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Non-linear median filter (removes impulse noise, preserves edges)."""
    k = int(ksize) | 1
    return cv2.medianBlur(img, k)
