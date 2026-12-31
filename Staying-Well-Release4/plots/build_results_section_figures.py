"""Build one figure per Results section from aggregate AMP SCZ tables."""

import argparse
from pathlib import Path

from build_submission_figures import (
    DECK_BLUE, DECK_INK, DECK_LIGHT_GRAY, DECK_RED, MUTED, WIDTH, configure,
    interval, numbers,
    panel, plt, read, style, values, wilson,
)
from matplotlib.ticker import PercentFormatter, StrMethodFormatter


REFERENCE_GRAY = "#9AA0A6"
REFERENCE_LIGHT_BLUE = "#A9C4E2"
REFERENCE_BLUE = "#2B6CB0"
REFERENCE_RED = "#C0392B"


def outcome_bars(ax, groups, *, black_text=False):
    ax.set(xlim=(0, 100), ylim=(-.62 if black_text else -.40, 1.72),
           yticks=[], xticks=[0, 25, 50, 75, 100])
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=100))
    ax.set_xlabel("Participants", labelpad=5)
    for y, (label, group) in zip([1.06, .12], groups):
        total = sum(n for _, n, _ in group)
        ax.text(0, y + (.22 if black_text else .33), f"{label} (n = {total:,})", weight="bold", fontsize=9,
                color="black" if black_text else None)
        left = 0.0
        for outcome, n, color in group:
            pct = n / total * 100
            ax.barh(y, pct, height=.25 if black_text else .47, left=left,
                    color=color, edgecolor="white", linewidth=.7)
            text_color = "black" if black_text else (DECK_INK if color == DECK_LIGHT_GRAY else "white")
            ax.text(left + pct / 2, y - .18 if black_text else y, f"{outcome}\n{pct:.1f}%",
                    color=text_color, fontsize=7.5, linespacing=1.10, ha="center",
                    va="top" if black_text else "center")
            left += pct


def selection_figure(tables, *, with_outcomes=False, release="4.0"):
    flow = {row["step"].strip(): int(row["n"]) for row in read(tables, "01_sample_flow.csv")}
    stages = [
        (f"CHR-P in\nRelease {release}", flow["Clinical high risk (CHR)"]),
        ("Eligible baseline\nC-SSRS", flow["CHR with a valid baseline C-SSRS (analysis sample)"]),
        ("Classifiable\nbaseline ideation", flow["with past-month ideation at baseline"] +
         flow["without past-month ideation at baseline"]),
        ("Classifiable\nmonth-2 outcome", flow["CHR with baseline and month-2 C-SSRS (course sample)"]),
    ]
    labels, counts = zip(*stages)
    fig = plt.figure(figsize=(WIDTH, 5.65 if with_outcomes else 3.12))
    if with_outcomes:
        panel(fig, .037, .969, "A", "Sample selection")
        ax = fig.add_axes([.125, .615, .81, .265])
    else:
        ax = fig.add_axes([.125, .29, .81, .62])
    style(ax, "y")
    ax.set(xlim=(-.3, 3.3), ylim=(0, max(1880, max(counts) + 160)),
           yticks=[0, 500, 1000, 1500], ylabel="Participants (n)")
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.set_xticks(range(len(stages)), labels, fontsize=9)
    ax.set_xlabel("Sample-selection stage", labelpad=8)
    ax.plot(range(len(stages)), counts, color=REFERENCE_BLUE if with_outcomes else DECK_BLUE,
            linewidth=1.65, marker="o", markersize=5.4,
            markeredgecolor="white", markeredgewidth=.65, zorder=3)
    for i, count in enumerate(counts):
        ax.annotate(f"{count:,}", (i, count), xytext=(0, 7), textcoords="offset points",
                    ha="center", va="bottom", fontsize=10, weight="bold",
                    color="black" if with_outcomes else DECK_BLUE)
    if with_outcomes:
        panel(fig, .037, .455, "B", "Month-2 outcomes")
        groups = [
            ("No baseline ideation", [("No ideation or behaviour", flow["course: none"], REFERENCE_GRAY),
                                      ("Emergence or recurrence", flow["course: onset"], REFERENCE_RED)]),
            ("Baseline ideation", [("Remission", flow["course: remitted"], REFERENCE_LIGHT_BLUE),
                                  ("Persistence", flow["course: persisted"], REFERENCE_BLUE),
                                  ("Escalation", flow["course: escalated"], REFERENCE_RED)]),
        ]
        assert sum(n for _, group in groups for _, n, _ in group) == counts[-1]
        outcome_ax = fig.add_axes([.125, .096, .81, .299])
        outcome_bars(outcome_ax, groups, black_text=True)
        ax.grid(axis="y", color="#EAEAEA", linewidth=.65)
        for axes in (ax, outcome_ax):
            axes.tick_params(axis="both", colors="black")
            axes.xaxis.label.set_color("black")
            axes.yaxis.label.set_color("black")
            for spine in axes.spines.values():
                spine.set_edgecolor("black")
        for heading in fig.texts:
            heading.set_color("black")
    return fig
