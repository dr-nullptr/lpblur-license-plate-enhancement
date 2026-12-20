"""Point (intensity) transformations: Gamma correction."""
from __future__ import annotations

import numpy as np


def gamma_correction(img: np.ndarray, gamma: float = 0.7) -> np.ndarray:
    """Power-law transform  s = 255 * (r/255) ** gamma.

    gamma < 1 brightens dark regions (useful for low-light plates),
    gamma > 1 darkens the image.
    """
    lut = np.round(255.0 * (np.arange(256) / 255.0) ** float(gamma))
    lut = np.clip(lut, 0, 255).astype(np.uint8)
    return lut[img]
