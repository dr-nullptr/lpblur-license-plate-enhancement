"""Enhancement-technique registry.

Every technique is described by a :class:`Technique` with a callable,
default parameters, a short description and a category. The GUI, tuning
and evaluation code all use this single registry so that adding a new
method requires a change in one place only.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from .histogram import clahe, histogram_equalization
from .intensity import gamma_correction
from .restoration import wiener_deconvolution
from .sharpening import unsharp_mask
from .smoothing import gaussian_filter, median_filter


@dataclass(frozen=True)
class Technique:
    key: str
    name: str
    func: Callable[..., np.ndarray]
    defaults: dict[str, Any] = field(default_factory=dict)
    category: str = ""
    description: str = ""

    def __call__(self, img: np.ndarray, **params: Any) -> np.ndarray:
        p = {**self.defaults, **params}
        return self.func(img, **p)


TECHNIQUES: dict[str, Technique] = {
    t.key: t
    for t in [
        Technique("hist_eq", "Histogram Equalization", histogram_equalization, {},
                  "Contrast", "Global CDF-based remapping of grey levels to the full range."),
        Technique("clahe", "CLAHE", clahe, {"clip_limit": 2.0, "tile_grid": 8},
                  "Contrast", "Tile-wise histogram equalization with a contrast clip limit."),
        Technique("gamma", "Gamma Correction", gamma_correction, {"gamma": 0.7},
                  "Intensity", "Power-law transform; gamma < 1 brightens dark images."),
        Technique("unsharp", "Unsharp Masking", unsharp_mask, {"sigma": 1.0, "amount": 1.0},
                  "Sharpening", "Adds scaled high-frequency detail back to the image."),
        Technique("wiener", "Wiener Deconvolution", wiener_deconvolution,
                  {"length": 7, "angle": 0.0, "k": 0.01},
                  "Restoration", "Frequency-domain parametric Wiener filter with a motion PSF."),
        Technique("gaussian", "Gaussian Filter", gaussian_filter, {"ksize": 3, "sigma": 1.0},
                  "Smoothing", "Linear low-pass filter for noise suppression."),
        Technique("median", "Median Filter", median_filter, {"ksize": 3},
                  "Smoothing", "Non-linear rank filter; removes impulse noise, keeps edges."),
    ]
}

# Bonus (optional) combined pipelines: ordered lists of technique keys.
PIPELINES: dict[str, dict[str, Any]] = {
    "pipe_deblur": {
        "name": "Wiener → CLAHE → Unsharp",
        "steps": ["wiener", "clahe", "unsharp"],
        "description": "Deblur first, then restore local contrast, then sharpen strokes.",
    },
    "pipe_lowlight": {
        "name": "Median → Gamma → CLAHE",
        "steps": ["median", "gamma", "clahe"],
        "description": "Denoise, brighten dark plates, then equalize local contrast.",
    },
}


def apply_technique(key: str, img: np.ndarray, params: dict[str, Any] | None = None) -> np.ndarray:
    """Apply a single registered technique."""
    return TECHNIQUES[key](img, **(params or {}))


def apply_pipeline(key: str, img: np.ndarray,
                   params: dict[str, dict[str, Any]] | None = None) -> np.ndarray:
    """Apply a bonus pipeline. ``params`` maps step key -> parameter dict."""
    out = img
    for step in PIPELINES[key]["steps"]:
        out = apply_technique(step, out, (params or {}).get(step))
    return out


def method_names() -> dict[str, str]:
    """All method keys (techniques + pipelines) -> display names."""
    names = {k: t.name for k, t in TECHNIQUES.items()}
    names.update({k: p["name"] for k, p in PIPELINES.items()})
    return names
