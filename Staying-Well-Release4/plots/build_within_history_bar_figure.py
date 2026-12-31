"""Render the within-person and lifetime-history results in the manuscript style."""

import argparse
from pathlib import Path

from matplotlib.ticker import PercentFormatter

from build_composite_bar_figure import INTERVAL_COLOR, INTERVAL_WIDTH, TICK_COLOR, TICK_WIDTH, effect_bar, effects_axis
from build_results_section_figures import REFERENCE_BLUE, REFERENCE_GRAY, REFERENCE_LIGHT_BLUE, REFERENCE_RED
from build_submission_figures import WIDTH, configure, numbers, panel, plt, read, values, wilson


def build(tables):
    state = [row for row in read(tables, "10_h4_state.csv") if row["effect"] == "within-person"]
    history = read(tables, "11_h5_history.csv")
    fig = plt.figure(figsize=(WIDTH, 6.65))
    names = [("Perceived stress", "perceived stress"), ("Depressive symptoms", "depression"), ("Anxiety", "anxiety")]

    panel(fig, .035, .972, "A", "Within-person associations with suicidal thinking")
    linear = fig.add_axes([.345, .729, .40, .176])
    linear.set(xlim=(-.013, .238), ylim=(-.45, 2.59), yticks=[], xlabel="CDSS item 8 points per SD higher predictor")
    linear.set_xticks([0, .05, .10, .15, .20], ["0", "0.05", "0.10", "0.15", "0.20"])
    linear.spines[["right", "top"]].set_visible(False)
    linear.tick_params(axis="both", color=TICK_COLOR, width=TICK_WIDTH)
    linear.axvline(0, color=REFERENCE_GRAY, lw=1, ls="--", zorder=3)

    panel(fig, .035, .672, "B", "Any suicidal thinking")
    binary = effects_axis(fig, .444, .176, (.93, 3.14), [1, 1.5, 2, 3], (-.45, 2.59),
                          "OR per SD higher predictor (log scale)")
    for ax, prefix, null, color, column_y, column_label in [
        (linear, "linear mixed model", 0, REFERENCE_LIGHT_BLUE, .913, "β [95% CI]"),
        (binary, "GEE logistic", 1, REFERENCE_BLUE, .628, "OR [95% CI]"),
    ]:
        fig.text(.775, column_y, column_label, fontsize=8.4, weight="bold")
        transform = ax.get_yaxis_transform()
        for y, (label, key) in zip([2, 1, 0], names):
            row = next(r for r in state if r["predictor"] == key and r["model"].startswith(prefix))
            triple = values(row)
            effect_bar(ax, y, triple, color, float(row["p"]), reference=null)
            ax.text(-.79, y, label, transform=transform, va="center", fontsize=8.8)
            ax.text(1.075, y, numbers(triple), transform=transform, va="center", fontsize=9)

    panel(fig, .035, .372, "C", "Month-2 outcomes by lifetime history")
    ax = fig.add_axes([.133, .159, .795, .182])
    ax.set(xlim=(-.53, 2.53), ylim=(0, 42), yticks=[0, 10, 20, 30, 40], ylabel="Emergence or recurrence")
    ax.yaxis.label.set_fontsize(8)
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.spines[["right", "top"]].set_visible(False)
    ax.tick_params(axis="both", color=TICK_COLOR, width=TICK_WIDTH)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#EAEAEA", linewidth=.65)
    groups = [
        ("No qualifying history", "never suicidal thoughts", REFERENCE_GRAY),
        ("History without actual attempt", "past thoughts, no behaviour", REFERENCE_BLUE),
        ("Prior actual attempt", "past suicidal behaviour", REFERENCE_RED),
    ]
    labels = []
    for x, (label, key, color) in enumerate(groups):
        row = next(r for r in history if r["group"] == key)
        count, total = int(row["events"]), int(row["n"])
        percent = 100 * count / total
        assert abs(percent - float(row["pct"])) < 1e-9
        lo, hi = wilson(count, total)
        ax.bar(x, percent, width=.58, color=color, zorder=2)
        ax.errorbar(x, percent, yerr=[[percent-lo], [hi-percent]], fmt="none", ecolor=INTERVAL_COLOR,
                    elinewidth=INTERVAL_WIDTH, capsize=2, capthick=INTERVAL_WIDTH, zorder=3)
        ax.annotate(f"{percent:.1f}%", (x, hi), xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8.5)
        labels.append(f"{label}\n{count}/{total}")
    ax.set_xticks(range(3), labels, fontsize=8.5)
    adjusted = next(r for r in history if r["group"] == "past vs never")
    fig.text(.53, .047, f"Any qualifying history vs none   Adjusted OR {numbers(values(adjusted))}",
             ha="center", va="center", fontsize=8.6)
    for text in fig.texts:
        text.set_color("black")
    return fig
