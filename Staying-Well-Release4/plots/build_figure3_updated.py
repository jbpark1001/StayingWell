"""Draw adversity associations and interaction sensitivity analyses."""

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


def adversity_and_sensitivity(tables, legacy=False):
    file="audit_legacy_visit_sort.csv" if legacy else "08d_behaviour.csv"
    def extra(key,label):
        r=next(v for v in read(tables,file) if v["analysis"]==key)
        return label,values(r,("ratio","ratio_lo","ratio_hi")),float(r["p_interaction"])
    total = 4.52
    fig = plt.figure(figsize=(WIDTH, total))
    panel(fig,.035,4.40/total,"A","Adversity–stress and short-term course")
    load = read(tables,"05_h2_load_course.csv")
    ax = effects_axis(fig,3.28/total,.74/total,(.50,2.04),[.5,.75,1,1.5,2],(-.46,1.57),
                      "OR per SD higher adversity–stress (log scale)")
    transform=ax.get_yaxis_transform()
    fig.text(.775,4.06/total,"OR [95% CI]",weight="bold",fontsize=8.4)
    for y, (label, outcome, color) in zip([1,0],[
        ("Emergence or recurrence","onset (no baseline ideation)",REFERENCE_LIGHT_BLUE),
        ("Remission","recovery (baseline ideation)",REFERENCE_BLUE),
    ]):
        row=next(r for r in load if r["outcome"]==outcome)
        triple=values(row)
        effect_bar(ax,y,triple,color,float(row["p"]))
        ax.text(-.79,y,label,transform=transform,va="center",fontsize=8.8)
        ax.text(1.075,y,numbers(triple),transform=transform,va="center",fontsize=9)

    panel(fig,.035,2.72/total,"B","Other sensitivity analyses")
    panel(fig,.529,2.72/total,"C","One component omitted at a time")
    sensitivity=[r for r in read(tables,"08_h3_sensitivity.csv") if r["predictor"]=="resource_score"]
    meds=next(r for r in sensitivity if r["check"].startswith("adjusted for medication"))
    omitted={r["check"].removeprefix("resource score without "): r for r in sensitivity
             if r["check"].startswith("resource score without")}
    assert len(omitted)==6
    binomial,thresholded=[next(r for r in read(tables,filename) if r["predictor"]=="resource_score" and
                               r["term"]=="ratio of ORs (non-recovery vs onset)") for filename in
                          ("08c_h3_imputation_binary.csv","08b_h3_imputation.csv")]
    complete=next(r for r in read(tables,"07_h3_asymmetry.csv") if r["predictor"]=="resource_score")
    axes=[]
    for x,width,count in [(.228,.197,5),(.738,.169,6)]:
        ax=fig.add_axes([x,.58/total,width,1.74/total])
        ax.set_xscale("log")
        ax.set(xlim=(.94,2.92),ylim=(-.47,count-.39),yticks=[])
        ax.set_xticks([1,1.5,2],["1","1.5","2"])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.spines[["left","right","top"]].set_visible(False)
        ax.axvline(1,color=REFERENCE_GRAY,lw=.8,ls="--",zorder=3)
        ax.axvline(float(complete["ratio"]),color=REFERENCE_BLUE,lw=.8,ls=":",zorder=1)
        ax.tick_params(axis="x",which="major",color=TICK_COLOR,width=TICK_WIDTH,labelsize=8)
        axes.append(ax)
    left,right=axes
    fig.text(.448,2.40/total,"Ratio",fontsize=8,weight="bold",ha="center")
    fig.text(.941,2.40/total,"Ratio",fontsize=8,weight="bold",ha="center")
    transform=left.get_yaxis_transform()
    for y,(label,triple,p) in zip([4,3,2,1,0],[
        ("Medication adjustment",values(meds,("ratio","ratio_lo","ratio_hi")),float(meds["p_interaction"])),
        ("Binary imputation",values(binomial),float(binomial["p"])),
        ("Thresholded imputation",values(thresholded),float(thresholded["p"])),
        extra("Complete behaviour items","Complete behaviour items"),
        extra("Ideation only","Ideation only"),
    ]):
        effect_bar(left,y,triple,REFERENCE_RED,p)
        left.text(-.07,y,label,transform=transform,ha="right",va="center",fontsize=7.9)
        left.text((.448-.228)/.197,y,f"{triple[0]:.2f}",transform=transform,ha="center",va="center",fontsize=8.5)
    transform=right.get_yaxis_transform()
    for y,(key,label) in zip(range(5,-1,-1),[
        ("emotional loneliness","Emotional loneliness"), ("social loneliness","Social loneliness"),
        ("anticipatory pleasure","Anticipatory pleasure"), ("sleep quality","Sleep quality"),
        ("asociality","Asociality"), ("attenuated psychotic symptoms","Attenuated positive symptoms"),
    ]):
        est,lo,hi=values(omitted[key],("ratio","ratio_lo","ratio_hi"))
        right.errorbar(est,y,xerr=[[est-lo],[hi-est]],fmt="o",color=REFERENCE_RED,ecolor=INTERVAL_COLOR,
                       markersize=3.7,elinewidth=INTERVAL_WIDTH,capsize=1.7,capthick=INTERVAL_WIDTH,zorder=4)
        right.text(-.07,y,label,transform=transform,ha="right",va="center",fontsize=7.9)
        right.text((.941-.738)/.169,y,f"{est:.2f}",transform=transform,ha="center",va="center",fontsize=8.5)
    fig.text(.54,.245/total,"Ratio of ORs (log scale)",ha="center",va="center",fontsize=9)
    for heading in fig.texts:
        heading.set_color("black")
    return fig
