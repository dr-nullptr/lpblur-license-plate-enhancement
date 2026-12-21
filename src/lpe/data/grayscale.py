from __future__ import annotations

import numpy as np

BT601 = (0.299, 0.587, 0.114)


def to_gray(img: np.ndarray, weights=BT601) -> np.ndarray:
    if img.ndim == 2:
        return img.astype(np.uint8)
    rgb = img[..., :3].astype(np.float64)
    w = np.asarray(weights, dtype=np.float64)
    gray = rgb @ w
    return np.clip(np.round(gray), 0, 255).astype(np.uint8)


def to_float(img: np.ndarray) -> np.ndarray:
    return img.astype(np.float64) / 255.0


def to_uint8(img: np.ndarray) -> np.ndarray:
    return np.clip(np.round(img * 255.0), 0, 255).astype(np.uint8)
