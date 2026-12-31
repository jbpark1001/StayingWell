"""Derived scores: load, residual resilience, resource score, course groups, analysis subsets.

All standardisation uses the analysis sample (CHR participants with a valid baseline C-SSRS), so a z-score of 1 means
one standard deviation of the CHR analysis sample. Nothing in this module looks at month-2 outcomes except `course`.
"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from . import config as cfg


def z(s):
    return (s - s.mean()) / s.std()


def composite(df, cols):
    """Mean of z-scored items; requires all but one item for the adversity indices."""
    need = max(1, len(cols) - 1)
    return pd.concat([z(df[c]) for c in cols], axis=1).mean(axis=1, skipna=True).where(df[cols].notna().sum(axis=1) >= need)


def residual_resilience(df, outcome, load="load3", reverse=False, extra=()):
    """Resilience = how much better the outcome is than expected from the load (with age and sex).
    OLS of the outcome on load + age + sex (+ extra terms, e.g. the baseline level for change scores); the residual is
    z-scored. reverse=True for symptom outcomes, so that higher always means more resilient."""
    terms = [load, "age", "female"] + list(extra)
    d = df.dropna(subset=[outcome] + terms)
    fit = smf.ols(f"{outcome} ~ " + " + ".join(terms), d).fit()
    r = pd.Series(np.nan, index=df.index)
    r.loc[d.index] = -fit.resid if reverse else fit.resid
    return z(r)


def course(pm_sev, m2_sev, m2_beh):
    """Baseline-to-month-2 course of suicidal ideation (C-SSRS; baseline = past month, month 2 = since last visit).
    none: no ideation at either time, no behaviour; onset: none at baseline, ideation or any behaviour by month 2;
    remitted: ideation at baseline, none and no behaviour by month 2; persisted: ideation at both, same or lower
    severity, no behaviour; escalated: higher severity or any behaviour."""
    b, m, beh = pm_sev, m2_sev, m2_beh.fillna(0)
    g = np.select([(b == 0) & (m == 0) & (beh == 0), (b == 0) & ((m > 0) | (beh == 1)), (b > 0) & (m == 0) & (beh == 0),
                   (b > 0) & (m > 0) & (m <= b) & (beh == 0), (b > 0) & ((m > b) | (beh == 1))],
                  ["none", "onset", "remitted", "persisted", "escalated"], "")
    g = pd.Series(g, index=pm_sev.index)
    return g.where(b.notna() & m.notna() & (g != ""))


def build_sample(P):
    """Return S: CHR analysis sample (valid baseline C-SSRS) with all derived scores."""
    S = P[(P.phenotype == "CHR") & P.stb.notna()].copy()
    # load and adversity
    S["load3"] = composite(S, cfg.LOAD_ITEMS)
    S["adversity"] = composite(S, cfg.ADVERSITY_ITEMS)
    S["load_third"] = pd.qcut(S.load3, 3, labels=["lightest", "middle", "heaviest"])
    # residual resilience scores (higher = more resilient)
    S["res_sui"] = residual_resilience(S, "pm_sev", reverse=True)          # current (past-month) suicidal ideation
    S["res_sui_life"] = residual_resilience(S, "stb", reverse=True)        # lifetime suicidal thoughts and behaviour
    S["res_gen"] = residual_resilience(S, "gf")                            # social and role functioning
    S["res_dep"] = residual_resilience(S, "cdss", reverse=True)            # depression (Calgary, no suicide item)
    S["res_anx"] = residual_resilience(S, "oasis", reverse=True)
    S["res_pos"] = residual_resilience(S, "pos", reverse=True)
    # resource score: mean of six sign-aligned z-scores (all six required)
    S["resource_score"] = pd.concat([sign * z(S[k]) for k, sign in cfg.RESOURCE_ITEMS.items()], axis=1).mean(axis=1, skipna=False)
    # lifetime history
    S["lifetime_behaviour"] = (S.stb == 4).astype(float)
    S["history"] = np.select([S.stb == 0, S.stb.between(1, 3), S.stb == 4],
                             ["never suicidal thoughts", "past thoughts, no behaviour", "past suicidal behaviour"], "")
    # course to month 2
    S["course"] = course(S.pm_sev, S.m2_sev, S.m2_beh)
    S["retained"] = S.course.notna().astype(float)
    S["onset_group"] = S.course.isin(["none", "onset"])                    # no ideation at baseline
    S["recovery_group"] = S.course.isin(["remitted", "persisted", "escalated"])
    S["onset"] = np.where(S.onset_group, (S.course == "onset").astype(float), np.nan)
    S["recovered"] = np.where(S.recovery_group, (S.course == "remitted").astype(float), np.nan)
    S["escalated"] = np.where(S.recovery_group, (S.course == "escalated").astype(float), np.nan)
    # stacked outcome for the asymmetry test: a poor outcome = onset (no baseline ideation) or not recovering (ideation)
    S["grp"] = np.where(S.onset_group, "onset", np.where(S.recovery_group, "recovery", None))
    S["poor"] = np.where(S.onset_group, S.onset, np.where(S.recovery_group, 1 - S.recovered, np.nan))
    S["sev_rec"] = S.pm_sev * S.recovery_group                             # baseline severity, recovery group only
    return S
