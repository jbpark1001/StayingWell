"""Build an all-bar version of the composite and short-term course figure."""

import argparse
from pathlib import Path

from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator, PercentFormatter

from build_results_section_figures import (
    REFERENCE_BLUE, REFERENCE_GRAY, REFERENCE_LIGHT_BLUE, REFERENCE_RED,
)
from build_submission_figures import WIDTH, configure, numbers, panel, plt, read, values, wilson


QUINTILE_COLORS = (REFERENCE_GRAY, REFERENCE_LIGHT_BLUE, "#6A98C9", REFERENCE_BLUE, REFERENCE_RED)
TICK_COLOR = "#777777"
INTERVAL_COLOR = "#585858"
TICK_WIDTH = .6
INTERVAL_WIDTH = .85


def effects_axis(fig, bottom, height, limits, ticks, y_limits, x_label):
    ax = fig.add_axes([.345, bottom, .40, height])
    ax.set_xscale("log")
    ax.set(xlim=limits, ylim=y_limits, yticks=[], xlabel=x_label)
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.spines[["right", "top"]].set_visible(False)
    ax.tick_params(axis="both", which="major", color=TICK_COLOR, width=TICK_WIDTH)
    ax.axvline(1, color=REFERENCE_GRAY, lw=1, ls="--", zorder=3)
    return ax


def effect_bar(ax, y, triple, color, p, *, reference=1):
    est, lo, hi = triple
    ax.barh(y, abs(est-reference), left=min(reference,est), height=.29, color=color, zorder=2)
    ax.errorbar(est,y,xerr=[[est-lo],[hi-est]],fmt="none",ecolor=INTERVAL_COLOR,
                elinewidth=INTERVAL_WIDTH,capsize=2,capthick=INTERVAL_WIDTH,zorder=4)
    stars="*" * sum(p < threshold for threshold in (.05,.01,.001))
    if stars:
        ax.annotate(stars,(est,y+.145),xytext=(0,2),textcoords="offset points",
                    ha="center",va="bottom",fontsize=8.5,weight="bold")


def build(tables):
    fit = next(row for row in read(tables, "07_h3_asymmetry.csv") if row["predictor"] == "resource_score")
    quintiles = read(tables, "09_h2_absolute_risk.csv")
    assert int(fit["n"]) == int(fit["n_onset_grp"]) + int(fit["n_recovery_grp"])
    fig = plt.figure(figsize=(WIDTH, 4.85))
    panel(fig, .035, .967, "A", "Adjusted associations")
    model = fig.add_axes([.345, .586, .40, .298])
    model.set_xscale("log")
    model.set(xlim=(.29, 3.12), ylim=(-.47, 2.53), yticks=[], xlabel="Odds ratio scale (log)")
    model.xaxis.set_major_locator(FixedLocator([.3,.5,1,2,3]))
    model.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    model.xaxis.set_minor_locator(NullLocator())
    model.spines[["right", "top"]].set_visible(False)
    model.axvline(1, color="#9AA0A6", lw=1, ls="--", zorder=3)
    model.axhline(.51, color="#EAEAEA", lw=.8)
    fig.text(.775,.888,"Estimate [95% CI]",fontsize=8.4,weight="bold")
    grid = [
        (2, "Emergence or recurrence", ("OR_onset","onset_lo","onset_hi"), "p_onset", REFERENCE_LIGHT_BLUE),
        (1.13, "Non-remission", ("OR_nonrecovery","nonrec_lo","nonrec_hi"), "p_nonrecovery", REFERENCE_BLUE),
        (0, "Non-remission OR divided by\nemergence or recurrence OR",
         ("ratio","ratio_lo","ratio_hi"), "p_interaction", REFERENCE_RED),
    ]
    transform = model.get_yaxis_transform()
    for y, label, keys, p_key, color in grid:
        est, lo, hi = triple = values(fit, keys)
        model.barh(y, abs(est-1), left=min(1,est), height=.30, color=color, zorder=2)
        model.errorbar(est,y,xerr=[[est-lo],[hi-est]],fmt="none",ecolor=INTERVAL_COLOR,
                       elinewidth=INTERVAL_WIDTH,capsize=2,capthick=INTERVAL_WIDTH,zorder=4)
        model.text(-.79,y,label,transform=transform,va="center",weight="normal",fontsize=8.8)
        model.text(1.075,y,numbers(triple),transform=transform,va="center",fontsize=9)
        p_value=float(fit[p_key])
        stars="*" * sum(p_value < threshold for threshold in (.05,.01,.001))
        if stars:
            model.annotate(stars,(est,y+.15),xytext=(0,2),textcoords="offset points",
                           ha="center",va="bottom",fontsize=9.5,weight="bold")

    for letter, x, outcome, title in [
        ("B",.104,"onset","Emergence or recurrence"), ("C",.582,"recovery","Remission"),
    ]:
        rows=[row for row in quintiles if row["outcome"]==outcome and row["split"]=="resource fifth"]
        assert len(rows)==5
        panel(fig,x-.040,.447,letter,f'{title} (n = {sum(int(row["n"]) for row in rows)})')
        ax=fig.add_axes([x,.14,.365,.267])
        ax.spines[["top","right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#EAEAEA",linewidth=.65)
        ax.set(xlim=(.51,5.49),ylim=(0,66),xticks=range(1,6),yticks=[0,20,40,60])
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=100,decimals=0))
        if letter=="B":
            ax.set_ylabel("Participants")
        else:
            ax.tick_params(axis="y",labelleft=False,length=0)
        for index,(row,color) in enumerate(zip(rows,QUINTILE_COLORS),1):
            pct=float(row["pct"])
            events,total=int(row["events"]),int(row["n"])
            assert abs(pct - 100*events/total)<1e-9
            lo,hi=wilson(events,total)
            ax.bar(index,pct,width=.65,color=color,zorder=2)
            ax.errorbar(index,pct,yerr=[[pct-lo],[hi-pct]],fmt="none",ecolor=INTERVAL_COLOR,
                        elinewidth=INTERVAL_WIDTH,capsize=2,capthick=INTERVAL_WIDTH,zorder=3)
            ax.annotate(f"{pct:.1f}%",(index,hi),xytext=(0,3.5),textcoords="offset points",
                        ha="center",va="bottom",fontsize=8,weight="normal",color="black")
    fig.text(.52,.055,"Baseline composite quintile (lowest to highest)",ha="center",fontsize=9)
    for ax in fig.axes:
        ax.tick_params(axis="both", which="major", color=TICK_COLOR, width=TICK_WIDTH)
    for heading in fig.texts:
        heading.set_color("black")
    return fig
