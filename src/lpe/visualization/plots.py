"""Matplotlib figures for the report, presentation and notebook."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ..enhancement.registry import method_names  # noqa: E402

PALETTE = {
    "blurred": "#9CA3AF", "hist_eq": "#EF4444", "clahe": "#F59E0B", "gamma": "#EAB308",
    "unsharp": "#10B981", "wiener": "#3B82F6", "gaussian": "#8B5CF6", "median": "#EC4899",
    "pipe_deblur_clarity": "#0EA5E9", "pipe_lowlight_clarity": "#14B8A6", "sharp": "#111827",
}
COND_COLORS = {"normal": "#3B82F6", "low_light": "#F59E0B", "rain": "#10B981"}


def display_name(key: str) -> str:
    names = {"blurred": "Blurred (input)", "sharp": "Sharp (reference)", **method_names()}
    return names.get(key, key)


def _style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titleweight": "bold", "axes.grid": True, "grid.alpha": 0.25,
    })


_style()


def save(fig, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


# ------------------------------------------------------------ Task 1
def pair_gallery(pairs: Sequence[tuple[np.ndarray, np.ndarray, str]], ncols: int = 2):
    """Grid of (blurred | sharp) pairs. ``pairs`` = [(blur, sharp, title), ...]."""
    n = len(pairs)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols * 2, figsize=(ncols * 5.2, nrows * 1.55))
    axes = np.atleast_2d(axes)
    for ax in axes.ravel():
        ax.axis("off")
    for i, (b, s, title) in enumerate(pairs):
        r, c = divmod(i, ncols)
        axes[r, 2 * c].imshow(b, cmap="gray", vmin=0, vmax=255)
        axes[r, 2 * c].set_title(f"Blurred · {title}", fontsize=8)
        axes[r, 2 * c + 1].imshow(s, cmap="gray", vmin=0, vmax=255)
        axes[r, 2 * c + 1].set_title("Sharp reference", fontsize=8)
    fig.tight_layout()
    return fig


def image_with_histograms(imgs: dict[str, np.ndarray]):
    """Images on the top row and their grey-level histograms below."""
    n = len(imgs)
    fig, axes = plt.subplots(2, n, figsize=(3.4 * n, 4.2),
                             gridspec_kw={"height_ratios": [1, 1.1]})
    axes = np.atleast_2d(axes).reshape(2, n)
    for i, (key, img) in enumerate(imgs.items()):
        axes[0, i].imshow(img, cmap="gray", vmin=0, vmax=255)
        axes[0, i].set_title(display_name(key), fontsize=9)
        axes[0, i].axis("off")
        axes[1, i].hist(img.ravel(), bins=64, range=(0, 255),
                        color=PALETTE.get(key, "#6B7280"), alpha=0.85)
        axes[1, i].set_xlim(0, 255)
        axes[1, i].set_xlabel("Intensity")
        axes[1, i].set_yticks([])
    fig.tight_layout()
    return fig


def intensity_distributions(stats: pd.DataFrame):
    """``stats`` columns: condition, role (blur/sharp), mean, std, sharpness."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    for ax, col, label in zip(axes, ["mean", "std", "sharpness"],
                              ["Mean intensity", "Contrast (std)", "Sharpness (Laplacian var)"]):
        for cond, g in stats.groupby("condition"):
            for role, ls in (("blur", "-"), ("sharp", "--")):
                v = g[g["role"] == role][col]
                ax.hist(v, bins=30, histtype="step", linewidth=1.8, linestyle=ls,
                        color=COND_COLORS.get(cond, "gray"), label=f"{cond} · {role}")
        ax.set_title(label)
        if col == "sharpness":
            ax.set_xscale("log")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    return fig


def mean_histograms(hists: dict[str, np.ndarray]):
    """Average normalised grey-level histogram per (condition, role)."""
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for key, h in hists.items():
        cond, role = key.split("|")
        ax.plot(h, color=COND_COLORS.get(cond, "gray"), linestyle="-" if role == "blur" else "--",
                linewidth=1.8, label=f"{cond} · {role}")
    ax.set_xlim(0, 255)
    ax.set_xlabel("Intensity")
    ax.set_ylabel("Probability")
    ax.set_title("Average grey-level histograms (blurred vs. sharp)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------ Tasks 2-3
def comparison_grid(rows: Sequence[dict[str, np.ndarray]], methods: Sequence[str],
                    row_titles: Sequence[str] | None = None):
    """Rows = plates, columns = methods (incl. 'blurred' and 'sharp')."""
    nr, nc = len(rows), len(methods)
    fig, axes = plt.subplots(nr, nc, figsize=(nc * 1.9, nr * 1.05 + 0.4))
    axes = np.atleast_2d(axes).reshape(nr, nc)
    for r, imgs in enumerate(rows):
        for c, m in enumerate(methods):
            ax = axes[r, c]
            ax.imshow(imgs[m], cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if r == 0:
                ax.set_title(display_name(m).replace(" (", "\n("), fontsize=7.5)
            if c == 0 and row_titles:
                ax.set_ylabel(row_titles[r], fontsize=7, rotation=0, ha="right", va="center")
    fig.subplots_adjust(wspace=0.04, hspace=0.08)
    return fig


def metric_bars(summary: pd.DataFrame, metric: str, order: Sequence[str] | None = None):
    s = summary.set_index("method")
    order = [m for m in (order or s.index) if m in s.index]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    vals, errs = s.loc[order, f"{metric}_mean"], s.loc[order, f"{metric}_std"]
    bars = ax.bar([display_name(m) for m in order], vals, yerr=errs, capsize=3,
                  color=[PALETTE.get(m, "gray") for m in order], alpha=0.9)
    for b, v, e in zip(bars, vals, errs):
        ax.annotate(f"{v:.3f}" if metric == "SSIM" else f"{v:.2f}",
                    (b.get_x() + b.get_width() / 2, v + e), ha="center", va="bottom",
                    fontsize=8, fontweight="bold", xytext=(0, 3), textcoords="offset points")
    ax.set_ylim(0, float(np.max(vals + errs)) * 1.14)
    ax.set_ylabel(metric)
    ax.set_title(f"Mean {metric} on the test split (± std)")
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    fig.tight_layout()
    return fig


def metric_by_condition(summary_c: pd.DataFrame, metric: str, order: Sequence[str]):
    conds = list(summary_c["condition"].unique())
    order = [m for m in order if m in set(summary_c["method"])]
    x = np.arange(len(order))
    w = 0.8 / len(conds)
    fig, ax = plt.subplots(figsize=(10, 3.8))
    for i, cond in enumerate(conds):
        g = summary_c[summary_c["condition"] == cond].set_index("method")
        ax.bar(x + i * w - 0.4 + w / 2, g.loc[order, f"{metric}_mean"], w,
               label=cond, color=COND_COLORS.get(cond, "gray"))
    ax.set_xticks(x, [display_name(m) for m in order], rotation=25, ha="right")
    ax.set_ylabel(metric)
    ax.set_title(f"Mean {metric} per lighting condition")
    ax.legend()
    fig.tight_layout()
    return fig


def metric_boxplot(df: pd.DataFrame, metric: str, order: Sequence[str]):
    order = [m for m in order if m in set(df["method"])]
    data = [df[df["method"] == m][metric].values for m in order]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    bp = ax.boxplot(data, patch_artist=True, showfliers=False)
    for patch, m in zip(bp["boxes"], order):
        patch.set_facecolor(PALETTE.get(m, "gray"))
        patch.set_alpha(0.75)
    ax.set_xticks(range(1, len(order) + 1), [display_name(m) for m in order],
                  rotation=25, ha="right")
    ax.set_ylabel(metric)
    ax.set_title(f"{metric} distribution per method (test split)")
    fig.tight_layout()
    return fig


def tradeoff_scatter(diag: pd.DataFrame, order: Sequence[str]):
    """Blur reduction (sharpness) vs. noise amplification vs. edge preservation."""
    markers = ["o", "s", "^", "D", "P", "X", "v", "<", ">", "*"]
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.5))
    handles, labels = [], []
    for idx, m in enumerate(order):
        if m not in diag.index:
            continue
        r = diag.loc[m]
        kw = dict(s=110, color=PALETTE.get(m, "gray"), marker=markers[idx % len(markers)],
                  edgecolor="black", linewidth=0.6, zorder=3)
        h = axes[0].scatter(r["Sharpness"], r["Noise"], **kw)
        axes[1].scatter(r["EdgeSim"], r["SSIM"], **kw)
        handles.append(h)
        labels.append(display_name(m))
    axes[0].set_xscale("log")
    axes[0].set_xlabel("Sharpness (Laplacian var, log scale)  → less blur")
    axes[0].set_ylabel("Estimated noise σ  → more noise")
    axes[0].set_title("Blur reduction vs. noise amplification")
    axes[1].set_xlabel("Edge similarity to reference  → better edges")
    axes[1].set_ylabel("SSIM")
    axes[1].set_title("Edge preservation vs. structural similarity")
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=True,
               fontsize=8.5, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return fig


def ocr_bars(ocr_summary: pd.DataFrame, order: Sequence[str]):
    s = ocr_summary.set_index("method")
    order = [m for m in order if m in s.index]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    vals = 100 * s.loc[order, "CharAcc"]
    bars = ax.bar([display_name(m) for m in order], vals,
                  color=[PALETTE.get(m, "gray") for m in order])
    for b, v in zip(bars, vals):
        ax.annotate(f"{v:.1f}%", (b.get_x() + b.get_width() / 2, v), ha="center",
                    va="bottom", fontsize=8, xytext=(0, 2), textcoords="offset points")
    ax.set_ylabel("Character accuracy (%)")
    ax.set_title("OCR character accuracy before / after enhancement")
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    fig.tight_layout()
    return fig
