"""Image restoration: parametric Wiener deconvolution for motion blur.

Frequency-domain Wiener filter (stationary, linear, non-iterative):

        G(u, v) = conj(H(u, v)) / (|H(u, v)|^2 + K)
        F_hat   = G * B          (B = FFT of the blurred image)

* H is the optical transfer function (OTF) of an assumed linear motion-blur
  point spread function (PSF) defined by a *length* and an *angle*.
* K is a constant noise-to-signal power ratio: it regularises the inverse
  filter and prevents division blow-up where |H| -> 0.

This is the "parametric" (constant-K) simplification of the original Wiener
filter, which would use the true per-frequency noise/signal power spectra.
PSF length, angle and K are chosen by grid search on the validation split.
"""
from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np
from scipy.fft import irfft2, rfft2


@lru_cache(maxsize=256)
def motion_psf(length: int, angle: float) -> np.ndarray:
    """Linear motion-blur PSF (normalised to sum 1).

    Parameters
    ----------
    length : blur extent in pixels (>= 1).
    angle  : motion direction in degrees (0 = horizontal, counter-clockwise).
    """
    length = max(int(round(length)), 1)
    if length == 1:
        return np.ones((1, 1), dtype=np.float64)
    size = length if length % 2 == 1 else length + 1
    # oversample for an anti-aliased line, then downsample
    s = 8
    big = np.zeros((size * s, size * s), dtype=np.float64)
    c = (size * s - 1) / 2.0
    half = (length * s - 1) / 2.0
    theta = np.deg2rad(angle)
    dx, dy = np.cos(theta) * half, -np.sin(theta) * half
    p1 = (int(round(c - dx)), int(round(c - dy)))
    p2 = (int(round(c + dx)), int(round(c + dy)))
    cv2.line(big, p1, p2, color=1.0, thickness=s, lineType=cv2.LINE_AA)
    psf = cv2.resize(big, (size, size), interpolation=cv2.INTER_AREA)
    total = psf.sum()
    return psf / total if total > 0 else np.pad([[1.0]], size // 2)


def psf2otf(psf: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Zero-pad the PSF to ``shape`` and circularly shift its centre to (0, 0)."""
    padded = np.zeros(shape, dtype=np.float64)
    ph, pw = psf.shape
    padded[:ph, :pw] = psf
    padded = np.roll(padded, -(ph // 2), axis=0)
    padded = np.roll(padded, -(pw // 2), axis=1)
    return rfft2(padded)


def wiener_deconvolution(img: np.ndarray, length: int = 7, angle: float = 0.0,
                         k: float = 0.01) -> np.ndarray:
    """Parametric Wiener deconvolution of a uint8 grayscale image.

    Reflect-padding is applied before the FFT to reduce boundary ringing
    caused by the periodicity assumption of the DFT.
    """
    psf = motion_psf(length, angle)
    pad = max(psf.shape) * 2
    f = img.astype(np.float64) / 255.0
    fp = np.pad(f, pad, mode="reflect")
    H = psf2otf(psf, fp.shape)
    G = np.conj(H) / (np.abs(H) ** 2 + float(k))
    restored = irfft2(G * rfft2(fp), s=fp.shape)
    restored = restored[pad:-pad, pad:-pad]
    return np.clip(np.round(restored * 255.0), 0, 255).astype(np.uint8)


def wiener_skimage(img: np.ndarray, length: int = 7, angle: float = 0.0,
                   k: float = 0.01) -> np.ndarray:
    """Reference implementation using ``skimage.restoration.wiener`` (balance = K).

    Used only to cross-check :func:`wiener_deconvolution`. Small differences
    can remain because skimage centres even-sized PSFs slightly differently.
    """
    from skimage.restoration import wiener

    psf = motion_psf(length, angle)
    pad = max(psf.shape) * 2
    fp = np.pad(img.astype(np.float64) / 255.0, pad, mode="reflect")
    # reg = unit impulse -> |reg|^2 = 1, i.e. the constant-K Wiener filter
    # (skimage's default regulariser is the Laplacian).
    reg = np.ones((1, 1), dtype=np.float64)
    out = wiener(fp, psf, balance=float(k), reg=reg, clip=False)[pad:-pad, pad:-pad]
    return np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)
