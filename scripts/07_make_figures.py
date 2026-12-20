"""Step 7 - Generate comparison figures (>=10 visual examples) and summary charts.

Produces (results/figures/):
  visual_comparison_part1.png      6 test license plates across all 7 methods + pipelines
  visual_comparison_part2.png      6 more test plates (= 12 total >= 10 required)
  visual_examples/example_01..12   individual high-res comparison panels + histograms
  metric_psnr_bars.png, metric_ssim_bars.png, metric_mse_bars.png
  metric_psnr_by_cond.png, metric_ssim_by_cond.png, metric_mse_by_cond.png
  metric_ssim_boxplot.png, metric_psnr_boxplot.png
  tradeoff_analysis.png            Task 3 blur vs. noise & edge vs. SSIM
  ocr_accuracy_bars.png            (if OCR results exist)
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from lpe.config import ensure_dirs, load_config  # noqa: E402
from lpe.data import SubsetDataset  # noqa: E402
from lpe.enhancement import PIPELINES, TECHNIQUES  # noqa: E402
from lpe.evaluation import enhance_all, load_params  # noqa: E402
from lpe import visualization as viz  # noqa: E402

CORE_METHODS = ["blurred", *TECHNIQUES.keys(), "sharp"]
ALL_METHODS = ["blurred", *TECHNIQUES.keys(), *PIPELINES.keys(), "sharp"]
EVAL_ORDER = ["blurred", *TECHNIQUES.keys(), *PIPELINES.keys()]


def select_examples(ds: SubsetDataset, df: pd.DataFrame, n: int = 12, seed: int = 42):
    """Pick n diverse test pairs evenly across conditions (mix of low/mid/high blur)."""
    conds = ds.conditions
    per = int(np.ceil(n / len(conds)))
    base = df[df["method"] == "blurred"].set_index("pair_id")
    chosen = []
    for cond in conds:
        items = ds.items("test", cond)
        # sort by baseline SSIM so we span severe, moderate, and mild blur
        items = sorted(items, key=lambda p: base.loc[p.pair_id, "SSIM"] if p.pair_id in base.index else 0.5)
        idx = np.linspace(int(len(items) * 0.1), int(len(items) * 0.9), min(per, len(items)), dtype=int)
        chosen.extend(items[i] for i in idx)
    return chosen[:n]


def main() -> None:
    cfg = load_config()
    ensure_dirs(cfg)
    figs = Path(cfg["paths"]["figures_dir"])
    tabs = Path(cfg["paths"]["tables_dir"])
    ds = SubsetDataset(cfg["paths"]["subset_dir"])
    params = load_params(cfg["paths"]["params_file"])

    df = pd.read_csv(tabs / "per_image_metrics.csv")
    summ = pd.read_csv(tabs / "summary_overall.csv")
    summ_c = pd.read_csv(tabs / "summary_by_condition.csv")
    diag = pd.read_csv(tabs / "diagnostics_summary.csv").set_index("method")

    # 1. Visual comparisons (12 examples >= 10 required)
    examples = select_examples(ds, df, n=12, seed=cfg["seed"])
    rows, titles = [], []
    ind_dir = figs / "visual_examples"
    ind_dir.mkdir(parents=True, exist_ok=True)
    for idx, pair in enumerate(examples, 1):
        blur, sharp = ds.load(pair)
        imgs = enhance_all(blur, params, include_pipelines=True)
        imgs["sharp"] = sharp
        rows.append(imgs)
        titles.append(f"#{idx:02d}\n({pair.condition})")
        # Save individual 4-panel key highlight (blurred, wiener, clahe, sharp) + histograms
        viz.save(
            viz.image_with_histograms({
                "blurred": blur,
                "clahe": imgs["clahe"],
                "wiener": imgs["wiener"],
                "unsharp": imgs["unsharp"],
                "sharp": sharp,
            }),
            ind_dir / f"example_{idx:02d}_{pair.condition}.png",
        )

    # Split 12 examples into two crisp 6-row grids (core 7 techniques) + one 6-row bonus grid
    viz.save(viz.comparison_grid(rows[:6], CORE_METHODS, titles[:6]),
             figs / "visual_comparison_part1.png")
    viz.save(viz.comparison_grid(rows[6:12], CORE_METHODS, titles[6:12]),
             figs / "visual_comparison_part2.png")
    pipe_idx = [1, 2, 4, 6, 8, 10]
    viz.save(viz.comparison_grid([rows[i] for i in pipe_idx],
                                 ["blurred", "wiener", "clahe", *PIPELINES.keys(), "sharp"],
                                 [titles[i] for i in pipe_idx]),
             figs / "visual_comparison_pipelines.png")

    # 2. Metric bar charts & boxplots
    for m in ("PSNR", "SSIM", "MSE"):
        viz.save(viz.metric_bars(summ, m, EVAL_ORDER), figs / f"metric_{m.lower()}_bars.png")
        viz.save(viz.metric_by_condition(summ_c, m, EVAL_ORDER), figs / f"metric_{m.lower()}_by_cond.png")
    for m in ("PSNR", "SSIM"):
        viz.save(viz.metric_boxplot(df[df["method"] != "sharp"], m, EVAL_ORDER),
                 figs / f"metric_{m.lower()}_boxplot.png")

    # 3. Task 3 trade-off plot
    viz.save(viz.tradeoff_scatter(diag, EVAL_ORDER), figs / "tradeoff_analysis.png")

    # 4. OCR bar chart (if available)
    ocr_path = tabs / "ocr_summary.csv"
    if ocr_path.exists():
        ocr_summ = pd.read_csv(ocr_path)
        viz.save(viz.ocr_bars(ocr_summ, EVAL_ORDER), figs / "ocr_accuracy_bars.png")

    print(f"Generated all figures in {figs} ({len(examples)} visual comparison examples).")


if __name__ == "__main__":
    main()
