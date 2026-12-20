"""Sanity checks for grayscale conversion, all 7 techniques, Wiener cross-check, metrics, and OCR."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from lpe.data import to_gray  # noqa: E402
from lpe.enhancement import (PIPELINES, TECHNIQUES, apply_pipeline,  # noqa: E402
                             apply_technique, motion_psf, wiener_deconvolution,
                             wiener_skimage)
from lpe.metrics import all_metrics, mse, psnr, ssim  # noqa: E402
from lpe.ocr import cer, char_accuracy, levenshtein  # noqa: E402


def run_all() -> None:
    rng = np.random.default_rng(0)

    # 1. Grayscale conversion (identical BT.601 luminance)
    rgb = np.zeros((16, 32, 3), dtype=np.uint8)
    rgb[:, :, 0] = 100
    rgb[:, :, 1] = 150
    rgb[:, :, 2] = 50
    g = to_gray(rgb)
    assert g.shape == (16, 32) and g.dtype == np.uint8
    expected = int(round(0.299 * 100 + 0.587 * 150 + 0.114 * 50))
    assert np.all(g == expected), f"Expected {expected}, got {g[0,0]}"

    # 2. All 7 enhancement techniques + 2 bonus pipelines return uint8 with same shape
    img = rng.integers(20, 220, size=(112, 224), dtype=np.uint8)
    assert len(TECHNIQUES) == 7
    for key in TECHNIQUES:
        out = apply_technique(key, img)
        assert out.shape == img.shape and out.dtype == np.uint8, f"{key} failed"
    for pkey in PIPELINES:
        out = apply_pipeline(pkey, img)
        assert out.shape == img.shape and out.dtype == np.uint8, f"{pkey} failed"

    # 3. Motion PSF sums to 1 & Wiener FFT matches skimage.restoration.wiener
    for length, angle in [(5, 0), (7, 30), (9, 90), (11, 135)]:
        psf = motion_psf(length, angle)
        assert abs(psf.sum() - 1.0) < 1e-6, f"PSF sum={psf.sum()}"
        w_fft = wiener_deconvolution(img, length=length, angle=angle, k=0.02)
        w_ski = wiener_skimage(img, length=length, angle=angle, k=0.02)
        diff = np.abs(w_fft.astype(float) - w_ski.astype(float)).mean()
        assert diff < 1.0, f"Wiener FFT vs skimage mismatch ({diff:.3f}) for L={length}, a={angle}"

    # 4. Metrics sanity
    m_same = all_metrics(img, img)
    assert m_same["MSE"] == 0.0 and np.isinf(m_same["PSNR"]) and abs(m_same["SSIM"] - 1.0) < 1e-6
    noisy = np.clip(img.astype(int) + 10, 0, 255).astype(np.uint8)
    assert abs(mse(img, noisy) - 100.0) < 1e-6
    assert abs(psnr(img, noisy) - 10 * np.log10(255.0**2 / 100.0)) < 1e-6
    assert 0.0 < ssim(img, noisy) < 1.0

    # 5. OCR edit distance / CER / CharAcc
    assert levenshtein("ABC123", "ABC124") == 1
    assert abs(cer("京A12345", "京A12346") - 1 / 7) < 1e-6
    assert abs(char_accuracy("京A12345", "京A12346") - 6 / 7) < 1e-6

    print("ALL SANITY CHECKS PASSED (7 techniques, Wiener FFT == skimage, metrics, OCR).")


if __name__ == "__main__":
    run_all()
