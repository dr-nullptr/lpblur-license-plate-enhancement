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

# Bonus (optional) combined pipelines: multi-stage combinations of the 7
# classical techniques engineered specifically for visual character readability
# on blurred and low-light plates (including newly uploaded plates in the GUI).
PIPELINES: dict[str, dict[str, Any]] = {
    "pipe_deblur_clarity": {
        "name": "Deblur Clarity (5-Stage)",
        "steps": ["wiener", "median", "clahe", "unsharp", "gamma"],
        "defaults": {
            "wiener": {"length": 11, "angle": 0, "k": 0.03},
            "median": {"ksize": 3},
            "clahe": {"clip_limit": 1.2, "tile_grid": 8},
            "unsharp": {"sigma": 1.2, "amount": 0.8},
            "gamma": {"gamma": 1.15},
        },
        "description": (
            "5-stage clean deblurring pipeline: Wiener deconvolution reverses motion blur, "
            "Median(3) suppresses ringing without blurring edges, gentle CLAHE(1.2, 8) restores "
            "local contrast, Unsharp(1.2, 0.8) crisps strokes, and Gamma(1.15) pushes faint "
            "background ringing back down to clean dark plate tone (improving both visual "
            "readability and PSNR/SSIM)."
        ),
    },
    "pipe_lowlight_clarity": {
        "name": "Low-Light Clarity (5-Stage)",
        "steps": ["median", "gamma", "clahe", "unsharp", "gaussian"],
        "defaults": {
            "median": {"ksize": 3},
            "gamma": {"gamma": 0.78},
            "clahe": {"clip_limit": 1.5, "tile_grid": 8},
            "unsharp": {"sigma": 1.5, "amount": 0.9},
            "gaussian": {"ksize": 3, "sigma": 0.6},
        },
        "description": (
            "5-stage clean low-light readability pipeline: Median(3) cleans dark sensor speckle, "
            "Gamma(0.78) lifts shadowed characters, CLAHE(1.5, 8) enhances local stroke contrast, "
            "Unsharp(1.5, 0.9) strengthens character edges, and gentle Gaussian(3, 0.6) smooths "
            "residual grain."
        ),
    },
}


def apply_technique(key: str, img: np.ndarray, params: dict[str, Any] | None = None) -> np.ndarray:
    """Apply a single registered technique."""
    return TECHNIQUES[key](img, **(params or {}))


def apply_pipeline(key: str, img: np.ndarray,
                   params: dict[str, dict[str, Any]] | None = None) -> np.ndarray:
    """Apply a bonus multi-filter pipeline. ``params`` maps step key -> parameter dict."""
    pipe = PIPELINES[key]
    defaults = pipe.get("defaults", {})
    out = img
    for step in pipe["steps"]:
        step_params = {**defaults.get(step, {}), **(params or {}).get(step, {})}
        out = apply_technique(step, out, step_params)
    return out


def method_names() -> dict[str, str]:
    """All method keys (techniques + pipelines) -> display names."""
    names = {k: t.name for k, t in TECHNIQUES.items()}
    names.update({k: p["name"] for k, p in PIPELINES.items()})
    return names
