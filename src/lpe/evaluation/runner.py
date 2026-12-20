"""Batch evaluation of all methods on the TEST split."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np
import pandas as pd

from ..data.dataset import Pair, SubsetDataset, load_pair_images
from ..enhancement.registry import PIPELINES, TECHNIQUES, apply_pipeline, apply_technique
from ..metrics.diagnostics import diagnostics
from ..metrics.quality import all_metrics

BASELINE = "blurred"


def enhance_all(img: np.ndarray, params: dict[str, Any],
                include_pipelines: bool = True) -> dict[str, np.ndarray]:
    """Apply every technique (and optionally the bonus pipelines) to ``img``."""
    out = {BASELINE: img}
    for k in TECHNIQUES:
        out[k] = apply_technique(k, img, params["techniques"].get(k))
    if include_pipelines:
        for k in PIPELINES:
            out[k] = apply_pipeline(k, img, params["pipelines"].get(k))
    return out


def _evaluate_pair(args) -> list[dict]:
    root, pair_dict, params, with_diag = args
    ds_pair = Pair(**pair_dict)
    blur, sharp = load_pair_images(root, ds_pair)
    rows = []
    for method, img in enhance_all(blur, params).items():
        row = {"pair_id": ds_pair.pair_id, "condition": ds_pair.condition, "method": method}
        row.update(all_metrics(sharp, img))
        if with_diag:
            row.update(diagnostics(sharp, img))
        rows.append(row)
    if with_diag:  # reference statistics for relative comparisons
        ref = {"pair_id": ds_pair.pair_id, "condition": ds_pair.condition, "method": "sharp"}
        ref.update(all_metrics(sharp, sharp))
        ref.update(diagnostics(sharp, sharp))
        rows.append(ref)
    return rows


def evaluate_split(ds: SubsetDataset, params: dict, split: str = "test",
                   with_diagnostics: bool = True, workers: int | None = None) -> pd.DataFrame:
    """Per-image, per-method metrics for every pair of ``split``."""
    from dataclasses import asdict

    jobs = [(ds.root, asdict(p), params, with_diagnostics) for p in ds.items(split)]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(_evaluate_pair, jobs, chunksize=8))
    return pd.DataFrame([r for rows in results for r in rows])


def summarize(df: pd.DataFrame, by_condition: bool = False,
              metrics=("PSNR", "SSIM", "MSE")) -> pd.DataFrame:
    """Mean ± std per method (optionally per condition)."""
    keys = ["condition", "method"] if by_condition else ["method"]
    d = df[df["method"] != "sharp"]
    agg = d.groupby(keys)[list(metrics)].agg(["mean", "std"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    return agg.reset_index()


def improvement_table(df: pd.DataFrame, metrics=("PSNR", "SSIM", "MSE")) -> pd.DataFrame:
    """Mean change of each metric w.r.t. the blurred input + % of images improved."""
    d = df[df["method"] != "sharp"]
    base = d[d["method"] == BASELINE].set_index("pair_id")
    rows = []
    for method, g in d[d["method"] != BASELINE].groupby("method"):
        g = g.set_index("pair_id")
        row = {"method": method}
        for m in metrics:
            delta = g[m] - base.loc[g.index, m]
            row[f"Δ{m}"] = delta.mean()
            better = delta < 0 if m == "MSE" else delta > 0
            row[f"{m}_improved_%"] = 100.0 * better.mean()
        rows.append(row)
    return pd.DataFrame(rows)
