"""Drawing helpers for manuscript figures directly from the pipeline's aggregate CSVs."""

import argparse
import csv
from math import sqrt
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator, PercentFormatter


INK = "#172832"
MUTED = "#526570"
GRID = "#E2E8EB"
RULE = "#8999A0"
NAVY = "#17365B"
RED = "#A52835"
MUTED_NAVY = "#536985"
DECK_BLUE = "#2F6DA8"
DECK_RED = "#C8402E"
DECK_GRAY = "#57606A"
DECK_LIGHT_GRAY = "#B8BCC2"
DECK_INK = "#22272E"
WIDTH = 180 / 25.4


def configure():
    try:
        font_manager.findfont(font_manager.FontProperties(family="Arial"), fallback_to_default=False)
        font = "Arial"
    except ValueError:
        font = "DejaVu Sans"
        print("Arial unavailable, using DejaVu Sans.")
    plt.rcParams.update({
        "font.family": font, "font.size": 9, "text.color": INK,
        "axes.labelcolor": INK, "axes.edgecolor": RULE, "axes.linewidth": 0.7,
        "axes.labelsize": 9, "xtick.color": MUTED, "xtick.labelsize": 8.5,
        "xtick.major.width": 0.7, "xtick.major.size": 3, "pdf.fonttype": 42,
        "ps.fonttype": 42, "savefig.facecolor": "white",
    })


def read(tables, name):
    with (tables / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def values(row, fields=("est", "lo", "hi")):
    return tuple(float(row[key]) for key in fields)


def panel(fig, x, y, letter, heading):
    fig.text(x, y, letter, color=INK, fontsize=12, weight="bold", va="top")
    fig.text(x + 0.036, y, heading, color=INK, fontsize=10.5, weight="bold", va="top")


def style(ax, grid_axis):
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.65)


def interval(ax, y, triple, color, marker):
    est, lo, hi = triple
    ax.errorbar(est, y, xerr=[[est - lo], [hi - est]], fmt=marker,
                color=color, markersize=5.6, elinewidth=1.5, capsize=3,
                capthick=1.05, markeredgewidth=0, zorder=3)


def numbers(triple):
    est, lo, hi = triple
    return f"{est:.2f} [{lo:.2f}, {hi:.2f}]".replace("-", "−")


def wilson(events, total):
    p = events / total
    z = 1.959963984540054
    denominator = 1 + z**2 / total
    centre = (p + z**2 / (2 * total)) / denominator
    radius = z * sqrt(p * (1 - p) / total + z**2 / (4 * total**2)) / denominator
    return 100 * (centre - radius), 100 * (centre + radius)
