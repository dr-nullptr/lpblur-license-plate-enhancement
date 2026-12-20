"""Grayscale conversion utilities.

The *same* luminance transformation (ITU-R BT.601) is applied to blurred
inputs and sharp references, as required by the project workflow.
"""
from __future__ import annotations

import numpy as np

BT601 = (0.299, 0.587, 0.114)


def to_gray(img: np.ndarray, weights=BT601) -> np.ndarray:
    """Convert an RGB (or already gray) uint8 image to a uint8 luminance image.

    Parameters
    ----------
    img : HxW or HxWx3 (RGB order) or HxWx4 array.
    weights : luminance weights for R, G, B.
    """
    if img.ndim == 2:
        return img.astype(np.uint8)
    rgb = img[..., :3].astype(np.float64)
    w = np.asarray(weights, dtype=np.float64)
    gray = rgb @ w
    return np.clip(np.round(gray), 0, 255).astype(np.uint8)


def to_float(img: np.ndarray) -> np.ndarray:
    """uint8 [0,255] -> float64 [0,1]."""
    return img.astype(np.float64) / 255.0


def to_uint8(img: np.ndarray) -> np.ndarray:
    """float [0,1] -> uint8 [0,255] with clipping."""
    return np.clip(np.round(img * 255.0), 0, 255).astype(np.uint8)
