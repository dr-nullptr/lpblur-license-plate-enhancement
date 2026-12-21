from __future__ import annotations

import cv2
import numpy as np


def histogram_equalization(img: np.ndarray) -> np.ndarray:
    hist = np.bincount(img.ravel(), minlength=256).astype(np.float64)
    cdf = hist.cumsum()
    cdf_min = cdf[np.nonzero(cdf)][0]
    denom = cdf[-1] - cdf_min
    if denom == 0:
        return img.copy()
    lut = np.round((cdf - cdf_min) / denom * 255.0)
    lut = np.clip(lut, 0, 255).astype(np.uint8)
    return lut[img]


def clahe(img: np.ndarray, clip_limit: float = 2.0, tile_grid: int = 8) -> np.ndarray:
    op = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(int(tile_grid), int(tile_grid)))
    return op.apply(img)
