from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tqdm import tqdm

from lpe.config import ensure_dirs, load_config
from lpe.data import (classify_illumination, discover_pairs, read_gray,
                      save_manifest, stratified_subset, write_gray)


def main() -> None:
    cfg = load_config()
    ensure_dirs(cfg)
    raw, out = cfg["paths"]["raw_dir"], Path(cfg["paths"]["subset_dir"])

    pairs = discover_pairs(raw)
    if not pairs:
        sys.exit(f"No blurred/sharp pairs found under {raw}. Run 01_download_dataset.py first.")
    print(f"Discovered {len(pairs)} raw pairs.")

    w = cfg["grayscale"]["weights"]
    thresh = float(cfg["subset"].get("low_light_threshold", 80.0))
    pairs = classify_illumination(pairs, threshold=thresh, seed=cfg["seed"], weights=w)
    print("Illumination pool:", dict(Counter(p.condition for p in pairs)))

    sub = stratified_subset(pairs, cfg["subset"]["total_pairs"], cfg["subset"]["val_ratio"],
                            cfg["seed"])
    for p in tqdm(sub, desc="Grayscale conversion"):
        write_gray(out / p.split / "blur" / f"{p.pair_id}.png", read_gray(p.blur, w))
        write_gray(out / p.split / "sharp" / f"{p.pair_id}.png", read_gray(p.sharp, w))
    save_manifest(sub, out / "manifest.json")

    print(f"\nSubset: {len(sub)} pairs")
    for split in ("val", "test"):
        c = Counter(p.condition for p in sub if p.split == split)
        print(f"  {split:5s}: {sum(c.values()):4d}  {dict(c)}")

if __name__ == "__main__":
    main()
