"""Step 6 - OCR readability: character accuracy before vs. after enhancement.

Reference text per plate = the plate label if the dataset provides one,
otherwise the EasyOCR reading of the *sharp* reference image. Plates
whose reference reading is unreliable (fewer than 5 characters) are
excluded so that the comparison is fair.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from tqdm import tqdm  # noqa: E402

from lpe.config import ensure_dirs, load_config  # noqa: E402
from lpe.data import SubsetDataset  # noqa: E402
from lpe.evaluation import enhance_all, load_params  # noqa: E402
from lpe.ocr import char_accuracy, cer, exact_match, get_reader, read_plate  # noqa: E402

MIN_REF_LEN = 5


def sample_test(ds: SubsetDataset, n: int, seed: int):
    rng = np.random.default_rng(seed)
    conds = ds.conditions
    per = int(np.ceil(n / len(conds)))
    out = []
    for c in conds:
        items = ds.items("test", c)
        idx = rng.choice(len(items), size=min(per, len(items)), replace=False)
        out.extend(items[i] for i in sorted(idx))
    return out[:n]


def main() -> None:
    cfg = load_config()
    ensure_dirs(cfg)
    tabs = Path(cfg["paths"]["tables_dir"])
    ds = SubsetDataset(cfg["paths"]["subset_dir"])
    params = load_params(cfg["paths"]["params_file"])
    reader = get_reader(tuple(cfg["ocr"]["languages"]), cfg["ocr"]["gpu"])

    items = sample_test(ds, cfg["ocr"]["max_images"], cfg["seed"])
    rows, t0 = [], time.time()
    for p in tqdm(items, desc="OCR"):
        blur, sharp = ds.load(p)
        ref_text, ref_conf = read_plate(sharp, reader)
        if len(ref_text) < MIN_REF_LEN:
            continue
        rows.append({"pair_id": p.pair_id, "condition": p.condition, "method": "sharp",
                     "text": ref_text, "reference": ref_text, "conf": ref_conf,
                     "CER": 0.0, "CharAcc": 1.0, "Exact": 1.0})
        for method, img in enhance_all(blur, params).items():
            text, conf = read_plate(img, reader)
            rows.append({"pair_id": p.pair_id, "condition": p.condition, "method": method,
                         "text": text, "reference": ref_text, "conf": conf,
                         "CER": cer(ref_text, text), "CharAcc": char_accuracy(ref_text, text),
                         "Exact": exact_match(ref_text, text)})
    df = pd.DataFrame(rows)
    df.to_csv(tabs / "ocr_per_image.csv", index=False, encoding="utf-8-sig")
    n_ok = df["pair_id"].nunique()
    print(f"OCR on {len(items)} test plates ({n_ok} with reliable reference) "
          f"in {time.time() - t0:.0f}s")

    summ = df[df["method"] != "sharp"].groupby("method")[["CharAcc", "CER", "Exact", "conf"]] \
        .mean().reset_index()
    summ.to_csv(tabs / "ocr_summary.csv", index=False)
    df[df["method"] != "sharp"].groupby(["condition", "method"])[["CharAcc", "CER", "Exact"]] \
        .mean().reset_index().to_csv(tabs / "ocr_by_condition.csv", index=False)
    print(summ.sort_values("CharAcc", ascending=False).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
