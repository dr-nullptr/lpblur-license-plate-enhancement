"""Classical grayscale enhancement techniques."""
from .histogram import clahe, histogram_equalization
from .intensity import gamma_correction
from .registry import (PIPELINES, TECHNIQUES, Technique, apply_pipeline,
                       apply_technique, method_names)
from .restoration import motion_psf, wiener_deconvolution, wiener_skimage
from .sharpening import unsharp_mask
from .smoothing import gaussian_filter, median_filter

__all__ = [
    "clahe", "histogram_equalization", "gamma_correction", "unsharp_mask",
    "wiener_deconvolution", "wiener_skimage", "motion_psf", "gaussian_filter",
    "median_filter", "TECHNIQUES", "PIPELINES", "Technique", "apply_technique",
    "apply_pipeline", "method_names",
]
