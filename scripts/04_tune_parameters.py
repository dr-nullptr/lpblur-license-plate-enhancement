from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from lpe.config import ensure_dirs, load_config
from lpe.data import SubsetDataset
from lpe.enhancement import PIPELINES, TECHNIQUES
from lpe.evaluation import expand_grid, grid_search, save_params, tune_pipeline


def main() -> None:
    cfg = load_config()
    ensure_dirs(cfg)
    ds = SubsetDataset(cfg["paths"]["subset_dir"])
    val = ds.items("val")[: cfg["tuning"]["max_val_images"]]
    inputs, refs = zip(*(ds.load(p) for p in val))
    inputs, refs = list(inputs), list(refs)
    metric = cfg["tuning"]["metric"]
    grids = cfg["grids"]
    print(f"Tuning on {len(val)} validation pairs, objective = mean {metric.upper()}\n")

    best, history_rows = {}, []
    for key in TECHNIQUES:
        t0 = time.time()
        grid = grids.get(key, {})
        res = grid_search(key, grid, inputs, refs, metric)
        best[key] = res["best_params"]
        for h in res["history"]:
            history_rows.append({"method": key, "params": str(h["params"]), "score": h["score"]})
        print(f"{TECHNIQUES[key].name:24s} {len(expand_grid(grid)):4d} combos  "
              f"best {metric}={res['best_score']:.4f}  {res['best_params']}  "
              f"({time.time() - t0:.1f}s)")

    pipes = {pkey: {s: dict(p["defaults"][s]) for s in p["steps"]}
             for pkey, p in PIPELINES.items()}
    for pkey, p in PIPELINES.items():
        print(f"{p['name']:44s} (bonus preset)  {pipes[pkey]}")

    save_params({"techniques": best, "pipelines": pipes, "objective": metric,
                 "n_val": len(val)}, cfg["paths"]["params_file"])
    pd.DataFrame(history_rows).to_csv(Path(cfg["paths"]["tables_dir"]) / "tuning_history.csv",
                                      index=False)
    print(f"\nSaved best parameters to {cfg['paths']['params_file']}")

if __name__ == "__main__":
    main()
