from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np
from scipy.fft import irfft2, rfft2


@lru_cache(maxsize=256)
def motion_psf(length: int, angle: float) -> np.ndarray:
    length = max(int(round(length)), 1)
    if length == 1:
        return np.ones((1, 1), dtype=np.float64)
    size = length if length % 2 == 1 else length + 1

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
    padded = np.zeros(shape, dtype=np.float64)
    ph, pw = psf.shape
    padded[:ph, :pw] = psf
    padded = np.roll(padded, -(ph // 2), axis=0)
    padded = np.roll(padded, -(pw // 2), axis=1)
    return rfft2(padded)


def wiener_deconvolution(img: np.ndarray, length: int = 7, angle: float = 0.0,
                         k: float = 0.01) -> np.ndarray:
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
    from skimage.restoration import wiener

    psf = motion_psf(length, angle)
    pad = max(psf.shape) * 2
    fp = np.pad(img.astype(np.float64) / 255.0, pad, mode="reflect")

    reg = np.ones((1, 1), dtype=np.float64)
    out = wiener(fp, psf, balance=float(k), reg=reg, clip=False)[pad:-pad, pad:-pad]
    return np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)
