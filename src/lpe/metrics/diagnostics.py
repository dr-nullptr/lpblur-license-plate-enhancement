"""Diagnostic indicators used to answer the Task 3 comparative questions.

These complement (not replace) the official PSNR / SSIM / MSE metrics:

* edge_similarity  - correlation between Sobel gradient magnitudes of the
                     enhanced image and the sharp reference (edge / detail
                     preservation of the characters).
* noise_sigma      - Immerkaer (1996) fast spatial noise standard deviation estimate
                     (noise amplification).
* sharpness        - variance of the Laplacian (amount of high frequency /
                     blur reduction).
* brightness / contrast - mean and standard deviation of the intensities
                     (behaviour under low illumination).
"""
from __future__ import annotations

import cv2
import numpy as np


def gradient_magnitude(img: np.ndarray) -> np.ndarray:
    f = img.astype(np.float64)
    gx = cv2.Sobel(f, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(f, cv2.CV_64F, 0, 1, ksize=3)
    return np.hypot(gx, gy)


def edge_similarity(ref: np.ndarray, img: np.ndarray) -> float:
    """Pearson correlation of gradient magnitudes (1 = identical edge structure)."""
    a, b = gradient_magnitude(ref).ravel(), gradient_magnitude(img).ravel()
    a, b = a - a.mean(), b - b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else 0.0


def noise_sigma(img: np.ndarray) -> float:
    """Fast spatial noise std estimate (Immerkaer, CVIU 1996)."""
    f = img.astype(np.float64)
    h, w = f.shape
    kernel = np.array([[1.0, -2.0, 1.0],
                       [-2.0, 4.0, -2.0],
                       [1.0, -2.0, 1.0]])
    conv = cv2.filter2D(f, cv2.CV_64F, kernel, borderType=cv2.BORDER_REFLECT)
    return float(np.sum(np.abs(conv)) * np.sqrt(0.5 * np.pi) / (6.0 * (w - 2) * (h - 2)))


def sharpness(img: np.ndarray) -> float:
    """Variance of the Laplacian."""
    return float(cv2.Laplacian(img.astype(np.float64), cv2.CV_64F).var())


def diagnostics(ref: np.ndarray, img: np.ndarray) -> dict[str, float]:
    return {
        "EdgeSim": edge_similarity(ref, img),
        "Noise": noise_sigma(img),
        "Sharpness": sharpness(img),
        "Brightness": float(img.mean()),
        "Contrast": float(img.std()),
    }
