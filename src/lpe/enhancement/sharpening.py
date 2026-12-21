from __future__ import annotations

import cv2
import numpy as np


def unsharp_mask(img: np.ndarray, sigma: float = 1.0, amount: float = 1.0) -> np.ndarray:
    f = img.astype(np.float64)
    blurred = cv2.GaussianBlur(f, (0, 0), sigmaX=float(sigma), borderType=cv2.BORDER_REFLECT)
    g = f + float(amount) * (f - blurred)
    return np.clip(np.round(g), 0, 255).astype(np.uint8)
