from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lpe.config import ensure_dirs, load_config
from lpe.data import SubsetDataset
from lpe.evaluation import (evaluate_split, improvement_table, load_params,
                            summarize)

DIAG = ["PSNR", "SSIM", "MSE", "EdgeSim", "Noise", "Sharpness", "Brightness", "Contrast"]


def main() -> None:
    cfg = load_config()
    ensure_dirs(cfg)
    tabs = Path(cfg["paths"]["tables_dir"])
    ds = SubsetDataset(cfg["paths"]["subset_dir"])
    params = load_params(cfg["paths"]["params_file"])

    t0 = time.time()
    df = evaluate_split(ds, params, "test", with_diagnostics=True)
    print(f"Evaluated {df['pair_id'].nunique()} test pairs in {time.time() - t0:.1f}s")
    df.to_csv(tabs / "per_image_metrics.csv", index=False)

    overall = summarize(df)
    overall.to_csv(tabs / "summary_overall.csv", index=False)
    summarize(df, by_condition=True).to_csv(tabs / "summary_by_condition.csv", index=False)
    improvement_table(df).to_csv(tabs / "improvement.csv", index=False)

    diag = df.groupby("method")[DIAG].mean().reset_index()
    diag.to_csv(tabs / "diagnostics_summary.csv", index=False)
    df.groupby(["condition", "method"])[DIAG].mean().reset_index().to_csv(
        tabs / "diagnostics_by_condition.csv", index=False)

    print("\n" + overall.sort_values("SSIM_mean", ascending=False).round(4).to_string(index=False))

if __name__ == "__main__":
    main()
