"""LPBlur dataset discovery, pairing, stratified subset selection and loading."""
from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from .grayscale import to_gray

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
BLUR_TOKENS = ("blur", "blurred", "input", "lq", "degraded")
SHARP_TOKENS = ("sharp", "gt", "clear", "target", "hq", "groundtruth", "ground_truth")


@dataclass
class Pair:
    pair_id: str
    blur: str            # path to blurred image
    sharp: str           # path to sharp reference
    condition: str       # normal | low_light | rain
    source_split: str    # train | test (original dataset split)
    split: str = ""      # val | test (our split)


# ---------------------------------------------------------------- discovery
def _role(path: Path) -> str | None:
    parts = [p.lower() for p in path.parts]
    for part in reversed(parts[:-1]):
        if any(part == t or part.startswith(t) or part.endswith(t) for t in BLUR_TOKENS):
            return "blur"
        if any(part == t or part.startswith(t) or part.endswith(t) for t in SHARP_TOKENS):
            return "sharp"
    return None


def _condition(path: Path) -> str:
    s = str(path).lower()
    if "rain" in s:
        return "rain"
    if any(t in s for t in ("low", "dark", "night")):
        return "low_light"
    return "normal"


def _source_split(path: Path) -> str:
    s = [p.lower() for p in path.parts]
    return "test" if any(p.startswith("test") for p in s) else "train"


def discover_pairs(raw_dir: str | Path) -> list[Pair]:
    """Find all (blurred, sharp) image pairs below ``raw_dir``.

    Images are paired when they share the same file stem and the same
    parent directory structure apart from the blur/sharp folder.
    """
    raw_dir = Path(raw_dir)
    blur, sharp = {}, {}
    for p in raw_dir.rglob("*"):
        if p.suffix.lower() not in IMG_EXT:
            continue
        role = _role(p.relative_to(raw_dir))
        if role is None:
            continue
        rel = p.relative_to(raw_dir)
        key_parts = [x for x in rel.parts[:-1] if _role(Path(x) / "f") is None]
        key = "/".join(key_parts + [p.stem])
        (blur if role == "blur" else sharp)[key] = p
    pairs = []
    for key in sorted(set(blur) & set(sharp)):
        b = blur[key]
        pairs.append(Pair(pair_id=key.replace("/", "__"), blur=str(b), sharp=str(sharp[key]),
                          condition=_condition(b.relative_to(raw_dir)),
                          source_split=_source_split(b.relative_to(raw_dir))))
    return pairs


def classify_illumination(pairs: list[Pair], threshold: float = 80.0,
                          sample_pool: int = 3000, seed: int = 42,
                          weights=None) -> list[Pair]:
    """If all discovered pairs have a single folder-based condition, classify
    illumination objectively from each sharp reference's mean luminance
    (``mean < threshold`` -> ``low_light``, else ``normal``).

    To stay fast on 10k+ images, inspects up to ``sample_pool`` randomly
    selected pairs (more than enough to draw a balanced 1,000-pair subset).
    """
    if len({p.condition for p in pairs}) > 1:
        return pairs
    rng = random.Random(seed)
    pool = pairs[:]
    rng.shuffle(pool)
    pool = pool[: min(sample_pool, len(pool))]
    for p in pool:
        img = read_gray(p.sharp, weights)
        p.condition = "low_light" if float(img.mean()) < threshold else "normal"
    return pool


# ---------------------------------------------------------------- subset
def stratified_subset(pairs: list[Pair], total: int, val_ratio: float, seed: int) -> list[Pair]:
    """Pick ``total`` pairs balanced across conditions, then split val/test per condition."""
    rng = random.Random(seed)
    by_cond: dict[str, list[Pair]] = {}
    for p in pairs:
        by_cond.setdefault(p.condition, []).append(p)
    conds = sorted(by_cond)
    # equal share per condition, redistributing what small groups cannot fill
    remaining, quota = total, {}
    pending = sorted(conds, key=lambda c: len(by_cond[c]))
    while pending:
        share = remaining // len(pending)
        c = pending.pop(0)
        quota[c] = min(share, len(by_cond[c]))
        remaining -= quota[c]
    chosen: list[Pair] = []
    for c in conds:
        group = by_cond[c][:]
        rng.shuffle(group)
        group = group[: quota[c]]
        n_val = int(round(len(group) * val_ratio))
        for i, p in enumerate(group):
            p.split = "val" if i < n_val else "test"
        chosen.extend(group)
    return chosen


# ---------------------------------------------------------------- IO
def read_gray(path: str | Path, weights=None) -> np.ndarray:
    """Read an image file and convert it to uint8 grayscale (BT.601)."""
    data = np.fromfile(str(path), dtype=np.uint8)  # unicode-safe on Windows
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if bgr is None:
        raise IOError(f"Cannot read image: {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return to_gray(rgb) if weights is None else to_gray(rgb, weights)


def write_gray(path: str | Path, img: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise IOError(f"Cannot encode image: {path}")
    buf.tofile(str(path))


def save_manifest(pairs: list[Pair], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump([asdict(p) for p in pairs], fh, indent=1, ensure_ascii=False)


def load_manifest(path: str | Path) -> list[Pair]:
    with open(path, "r", encoding="utf-8") as fh:
        return [Pair(**d) for d in json.load(fh)]


def load_pair_images(root: str | Path, pair: Pair) -> tuple[np.ndarray, np.ndarray]:
    """Load (blurred_gray, sharp_gray) of a prepared subset pair."""
    root = Path(root)
    imgs = []
    for role in ("blur", "sharp"):
        p = root / pair.split / role / f"{pair.pair_id}.png"
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is None:  # non-ASCII paths on Windows
            img = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise IOError(f"Cannot read image: {p}")
        imgs.append(img)
    return imgs[0], imgs[1]


class SubsetDataset:
    """Grayscale subset prepared by ``scripts/02_prepare_subset.py``.

    Layout:  subset_dir/{val,test}/{blur,sharp}/<pair_id>.png + manifest.json
    """

    def __init__(self, subset_dir: str | Path):
        self.root = Path(subset_dir)
        self.pairs = load_manifest(self.root / "manifest.json")

    def items(self, split: str | None = None, condition: str | None = None) -> list[Pair]:
        return [p for p in self.pairs
                if (split is None or p.split == split)
                and (condition is None or p.condition == condition)]

    def path(self, pair: Pair, role: str) -> Path:
        return self.root / pair.split / role / f"{pair.pair_id}.png"

    def load(self, pair: Pair) -> tuple[np.ndarray, np.ndarray]:
        """Return (blurred_gray, sharp_gray) uint8 arrays."""
        return load_pair_images(self.root, pair)

    @property
    def conditions(self) -> list[str]:
        return sorted({p.condition for p in self.pairs})

    def __len__(self) -> int:
        return len(self.pairs)
