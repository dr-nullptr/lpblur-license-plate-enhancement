"""Parameter tuning by exhaustive grid search on the VALIDATION split only."""
from __future__ import annotations

import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from ..enhancement.registry import PIPELINES, TECHNIQUES, apply_technique
from ..metrics.quality import mse, ssim

_POOL_DATA: dict[str, Any] = {}


def expand_grid(grid: dict[str, list]) -> list[dict[str, Any]]:
    """{'a': [1, 2], 'b': [3]} -> [{'a': 1, 'b': 3}, {'a': 2, 'b': 3}]"""
    if not grid:
        return [{}]
    keys = list(grid)
    return [dict(zip(keys, vals)) for vals in itertools.product(*(grid[k] for k in keys))]


def _score(outputs: list[np.ndarray], refs: list[np.ndarray], metric: str) -> float:
    if metric == "ssim":
        return float(np.mean([ssim(r, o) for r, o in zip(refs, outputs)]))
    if metric == "psnr":
        return float(np.mean([10 * np.log10(255.0 ** 2 / max(mse(r, o), 1e-10))
                              for r, o in zip(refs, outputs)]))
    raise ValueError(metric)


def _init_pool(inputs, refs, metric):
    _POOL_DATA.update(inputs=inputs, refs=refs, metric=metric)


def _eval_combo(args) -> tuple[dict, float]:
    key, params = args
    outs = [apply_technique(key, x, params) for x in _POOL_DATA["inputs"]]
    return params, _score(outs, _POOL_DATA["refs"], _POOL_DATA["metric"])


def grid_search(key: str, grid: dict[str, list], inputs: list[np.ndarray],
                refs: list[np.ndarray], metric: str = "ssim",
                workers: int | None = None) -> dict[str, Any]:
    """Evaluate every parameter combination of technique ``key``.

    Returns {'best_params', 'best_score', 'history': [(params, score), ...]}.
    """
    combos = expand_grid(grid)
    if len(combos) == 1:
        hist = [_eval_combo_local(key, combos[0], inputs, refs, metric)]
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_pool,
                                 initargs=(inputs, refs, metric)) as ex:
            hist = list(ex.map(_eval_combo, [(key, c) for c in combos], chunksize=4))
    best = max(hist, key=lambda h: h[1])
    return {"best_params": best[0], "best_score": best[1],
            "history": [{"params": p, "score": s} for p, s in hist]}


def _eval_combo_local(key, params, inputs, refs, metric):
    outs = [apply_technique(key, x, params) for x in inputs]
    return params, _score(outs, refs, metric)


def tune_pipeline(pkey: str, best: dict[str, dict], grids: dict[str, dict],
                  inputs: list[np.ndarray], refs: list[np.ndarray],
                  metric: str = "ssim", workers: int | None = None) -> dict[str, Any]:
    """Greedy prefix tuning of a bonus pipeline.

    Step 1 reuses its individually tuned parameters; every following step is
    grid-searched on the output of the already-fixed preceding steps.
    """
    steps = PIPELINES[pkey]["steps"]
    params: dict[str, dict] = {steps[0]: best[steps[0]]}
    current = [apply_technique(steps[0], x, params[steps[0]]) for x in inputs]
    score = _score(current, refs, metric)
    for step in steps[1:]:
        res = grid_search(step, grids.get(step, {}), current, refs, metric, workers)
        params[step] = res["best_params"]
        score = res["best_score"]
        current = [apply_technique(step, x, params[step]) for x in current]
    return {"best_params": params, "best_score": score}


def save_params(params: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(params, fh, indent=2)


def load_params(path: str | Path) -> dict:
    """Load tuned parameters; fall back to registry defaults if not tuned yet."""
    path = Path(path)
    if path.exists():
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    out = {"techniques": {k: dict(t.defaults) for k, t in TECHNIQUES.items()},
           "pipelines": {k: {s: dict(p.get("defaults", {}).get(s, TECHNIQUES[s].defaults))
                             for s in p["steps"]}
                         for k, p in PIPELINES.items()}}
    return out
