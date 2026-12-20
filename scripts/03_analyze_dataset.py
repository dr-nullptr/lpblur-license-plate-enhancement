"""Step 3 (Task 1) - Degradation and intensity-distribution analysis of the subset.

Produces:
  results/tables/dataset_stats.csv          per-image statistics
  results/tables/degradation_summary.csv    blurred-vs-sharp quality per condition
  results/figures/task1_*.png               galleries, histograms, distributions
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from lpe.config import ensure_dirs, load_config  # noqa: E402
from lpe.data import SubsetDataset  # noqa: E402
from lpe.metrics import all_metrics, sharpness  # noqa: E402
from lpe import visualization as viz  # noqa: E402


def main() -> None:
    cfg = load_config()
    ensure_dirs(cfg)
    ds = SubsetDataset(cfg["paths"]["subset_dir"])
    figs, tabs = Path(cfg["paths"]["figures_dir"]), Path(cfg["paths"]["tables_dir"])

    rows, hist_acc = [], {}
    for p in ds.pairs:
        b, s = ds.load(p)
        q = all_metrics(s, b)
        for role, img in (("blur", b), ("sharp", s)):
            rows.append({"pair_id": p.pair_id, "condition": p.condition, "split": p.split,
                         "role": role, "mean": img.mean(), "std": img.std(),
                         "sharpness": sharpness(img), "PSNR": q["PSNR"], "SSIM": q["SSIM"],
                         "MSE": q["MSE"]})
            h = np.bincount(img.ravel(), minlength=256) / img.size
            hist_acc.setdefault(f"{p.condition}|{role}", []).append(h)
    stats = pd.DataFrame(rows)
    stats.to_csv(tabs / "dataset_stats.csv", index=False)

    blur_only = stats[stats["role"] == "blur"]
    deg = blur_only.groupby("condition").agg(
        pairs=("pair_id", "count"), PSNR=("PSNR", "mean"), SSIM=("SSIM", "mean"),
        MSE=("MSE", "mean"), mean_blur=("mean", "mean"), std_blur=("std", "mean"),
        sharp_blur=("sharpness", "mean"))
    sharp_only = stats[stats["role"] == "sharp"].groupby("condition").agg(
        mean_sharp=("mean", "mean"), std_sharp=("std", "mean"), sharp_sharp=("sharpness", "mean"))
    deg = deg.join(sharp_only).reset_index()
    overall = blur_only[["PSNR", "SSIM", "MSE"]].mean()
    deg.to_csv(tabs / "degradation_summary.csv", index=False)
    print(deg.round(3).to_string(index=False))
    print("\nOverall blurred vs sharp:", overall.round(4).to_dict())

    # galleries: 2 examples per condition
    rng = np.random.default_rng(cfg["seed"])
    gal = []
    for cond in ds.conditions:
        items = ds.items(condition=cond)
        for i in rng.choice(len(items), size=min(4, len(items)), replace=False):
            b, s = ds.load(items[i])
            gal.append((b, s, cond))
    viz.save(viz.pair_gallery(gal, ncols=2), figs / "task1_pairs_gallery.png")

    # single example with histograms per condition
    for cond in ds.conditions:
        b, s = ds.load(ds.items(condition=cond)[0])
        viz.save(viz.image_with_histograms({"blurred": b, "sharp": s}),
                 figs / f"task1_hist_example_{cond}.png")

    viz.save(viz.mean_histograms({k: np.mean(v, axis=0) for k, v in sorted(hist_acc.items())}),
             figs / "task1_mean_histograms.png")
    viz.save(viz.intensity_distributions(stats), figs / "task1_intensity_distributions.png")
    print(f"\nFigures saved to {figs}")


if __name__ == "__main__":
    main()
