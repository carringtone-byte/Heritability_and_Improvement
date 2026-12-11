"""Reusable visual conventions and block-level aggregation for the figure series."""
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from analysis.stats import paired

OUT = Path("outputs/mechanistic/seven_plots")
INK = "#132B3A"
MUTED = "#4C626E"
GRID = "#E3EBEF"
BLUE = "#17638A"
ORANGE = "#BA522C"
GREEN = "#087B68"
PURPLE = "#765384"
GREY = "#65737C"
GOLD = "#916311"
PALETTE = (BLUE, ORANGE, GREEN, PURPLE, GREY, GOLD)

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white",
    "font.family": "DejaVu Sans", "font.size": 9,
    "text.color": INK, "axes.labelcolor": INK, "axes.titlecolor": INK,
    "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#8B9DA7", "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.major.size": 3.5, "ytick.major.size": 3.5,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": .75,
    "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42,
    "savefig.dpi": 300,
})


def figure(nrows, ncols, figsize, title, subtitle):
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False, layout="constrained")
    fig.get_layout_engine().set(h_pad=.14, w_pad=.16, hspace=.14, wspace=.09)
    fig.suptitle(title, x=.045, ha="left", fontsize=18, fontweight="bold")
    fig.supxlabel(subtitle, x=.045, ha="left", fontsize=8.4, color=MUTED)
    return fig, axes


def panel(ax, letter, title):
    ax.set_title(f"{letter}  {title}", loc="left", pad=10)


def file(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", facecolor="white", bbox_inches="tight", pad_inches=.14)
    plt.close(fig)


def blocks(rows, key):
    values = defaultdict(list)
    for row in rows:
        val = row[key]
        if val not in (None, ""):
            values[int(row["block"])].append(float(val))
    return {b: float(np.mean(v)) for b, v in sorted(values.items())}


def same_blocks(left, right):
    keys = sorted(set(left) & set(right))
    return {key: left[key] - right[key] for key in keys}


def series(ax, x, values, label, color, style="-", marker="o", traces=False):
    estimation = [paired(list(v.values()), f"figure/{label}/{k}") for k, v in zip(x, values)]
    if traces:
        for block in sorted(set().union(*(v.keys() for v in values))):
            ax.plot(x, [v.get(block, np.nan) for v in values], color=color, lw=.65, alpha=.18)
    mean = [s["mean"] for s in estimation]
    lo, hi = zip(*(s["interval"] for s in estimation))
    ax.fill_between(x, lo, hi, color=color, alpha=.13, lw=0)
    ax.plot(x, mean, color=color, ls=style, marker=marker, ms=3.5, lw=1.5, label=label)
    return np.asarray(mean)


def estimate(ax, position, values, label, color, marker="o", horizontal=False):
    if isinstance(values, dict):
        vals = list(values.values())
    else:
        vals = list(values)
    s = paired(vals, f"figure/estimate/{label}")
    m = s["mean"]
    low, high = s["interval"]
    spread = np.linspace(-.10, .10, len(vals))
    error = [[max(0, m-low)], [max(0, high-m)]]
    if horizontal:
        ax.scatter(vals, position + spread, s=13, color=color, alpha=.31, zorder=3)
        ax.errorbar(m, position, xerr=error, fmt=marker, color=color, ms=5,
                    elinewidth=1.35, capsize=3, zorder=4)
    else:
        ax.scatter(position + spread, vals, s=13, color=color, alpha=.31, zorder=3)
        ax.errorbar(position, m, yerr=error, fmt=marker, color=color, ms=5,
                    elinewidth=1.35, capsize=3, zorder=4)
    return m
