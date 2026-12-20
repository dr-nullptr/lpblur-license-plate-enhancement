"""Histogram-based contrast enhancement: Histogram Equalization and CLAHE."""
from __future__ import annotations

import cv2
import numpy as np


def histogram_equalization(img: np.ndarray) -> np.ndarray:
    """Global histogram equalization.

    Maps intensities through the normalised cumulative histogram (CDF),
    spreading the grey levels over the full [0, 255] range.
    """
    hist = np.bincount(img.ravel(), minlength=256).astype(np.float64)
    cdf = hist.cumsum()
    cdf_min = cdf[np.nonzero(cdf)][0]
    denom = cdf[-1] - cdf_min
    if denom == 0:  # constant image
        return img.copy()
    lut = np.round((cdf - cdf_min) / denom * 255.0)
    lut = np.clip(lut, 0, 255).astype(np.uint8)
    return lut[img]


def clahe(img: np.ndarray, clip_limit: float = 2.0, tile_grid: int = 8) -> np.ndarray:
    """Contrast Limited Adaptive Histogram Equalization.

    Parameters
    ----------
    clip_limit : contrast limit (histogram clipping threshold).
    tile_grid : number of tiles per side (tile_grid x tile_grid regions).
    """
    op = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(int(tile_grid), int(tile_grid)))
    return op.apply(img)
