"""OCR-based character readability evaluation (EasyOCR)."""
from __future__ import annotations

import re
from functools import lru_cache

import numpy as np

# Chinese plate alphabet: CJK province characters + A-Z + 0-9
_KEEP = re.compile(r"[\u4e00-\u9fffA-Z0-9]")


def normalize_plate(text: str) -> str:
    """Upper-case and keep only CJK / A-Z / 0-9 characters."""
    text = (text or "").upper().replace(" ", "")
    return "".join(_KEEP.findall(text))


def levenshtein(a: str, b: str) -> int:
    """Edit distance (insertions, deletions, substitutions)."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(reference: str, hypothesis: str) -> float:
    """Character Error Rate = edit_distance / len(reference)."""
    ref, hyp = normalize_plate(reference), normalize_plate(hypothesis)
    if not ref:
        return float("nan")
    return levenshtein(ref, hyp) / len(ref)


def char_accuracy(reference: str, hypothesis: str) -> float:
    """Character accuracy = max(0, 1 - CER)."""
    c = cer(reference, hypothesis)
    return float("nan") if np.isnan(c) else max(0.0, 1.0 - c)


def exact_match(reference: str, hypothesis: str) -> float:
    ref, hyp = normalize_plate(reference), normalize_plate(hypothesis)
    return float(bool(ref) and ref == hyp)


@lru_cache(maxsize=2)
def get_reader(languages: tuple[str, ...] = ("ch_sim", "en"), gpu: bool = False):
    """Lazily create (and cache) an EasyOCR reader."""
    import easyocr  # heavy import - only when OCR is needed

    return easyocr.Reader(list(languages), gpu=gpu, verbose=False)


def read_plate(img: np.ndarray, reader=None) -> tuple[str, float]:
    """Recognise the plate text of a grayscale image.

    Returns the normalised text (all detected segments joined left-to-right)
    and the mean recognition confidence.
    """
    reader = reader or get_reader()
    # upscale x2: EasyOCR works better on larger characters
    import cv2

    big = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    results = reader.readtext(big, detail=1, paragraph=False)
    if not results:
        return "", 0.0
    results.sort(key=lambda r: min(p[0] for p in r[0]))  # left -> right
    text = normalize_plate("".join(r[1] for r in results))
    conf = float(np.mean([r[2] for r in results]))
    return text, conf
