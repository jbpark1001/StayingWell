"""Read the AMP SCZ NDA tables (Release 4.0) and build participant-level variables (in memory only).

Each function returns one row per participant (subjectkey) unless stated. Missing-value codes (-300, -900, -999)
are removed by `num`; out-of-range codes (e.g. 999) by the ranges in config.RANGES.
"""
import os
import numpy as np
import pandas as pd
from . import config as cfg





class NDA:
    """Reads NDA text files (row 2 holds element descriptions and is skipped). Caches each table."""

    def __init__(self, folder):
        self.folder = str(folder).rstrip("/\\") + "/"
        self._cache = {}

    def __call__(self, name):
        if name not in self._cache:
            path = self.folder + name
            d = pd.read_csv(path, sep="\t", skiprows=[1], low_memory=False)
            # Release 4.0 tables stack several NDA submissions of the same records, some of them empty. Every function
            # below keeps the first row per participant (and visit), so put the newest submission first.
            # Within a submission, preserve the order in the released files.
            if "dataset_id" in d:
                d = d.sort_values("dataset_id", ascending=False, kind="stable")
            self._cache[name] = d
        return self._cache[name].copy()


def num(s):
    return pd.to_numeric(s, errors="coerce").where(lambda v: v > -299)


def rng(s, key):
    lo, hi = cfg.RANGES[key]
    return num(s).where(lambda v: v.between(lo, hi))


def one(df, cols, visit=None):
    d = df if visit is None else df[df.visit == visit]
    return d.drop_duplicates("subjectkey")[["subjectkey"] + cols]


# --------------------------------------------------------------------------------------------- participants
def participants(rd):
    p = rd("ndar_subject01.txt")[["subjectkey", "src_subject_id", "phenotype", "sex", "interview_age"]].drop_duplicates("subjectkey")
    p["age"] = p.interview_age / 12
    p["female"] = (p.sex == "F").astype(float)
    p["site"] = p.src_subject_id.str[:2]
    p["network"] = np.where(p.site.isin(cfg.PRESCIENT_SITES), "PRESCIENT", "ProNET")
    return p.drop(columns="interview_age")


# --------------------------------------------------------------------------------------------- C-SSRS
def cssrs(rd):
    """Baseline lifetime and past-month items; month-2 'since last visit' items."""
    c = rd("cssrs01.txt")
    b = c[(c.visit == "baseline") & c.si1l.isin([1, 2])].drop_duplicates("subjectkey").copy()
    y = lambda k: b[k] == 1
    life_sev = np.select([y("si5l"), y("si4l"), y("si3l"), y("si2l"), y("si1l")], [5, 4, 3, 2, 1], 0)
    attempt = y("sb2l"); interrupted_aborted = y("sb3l") | y("sb4l")       # preparatory acts and NSSI not counted
    # lifetime severity groups (Damiani et al. 2027): 0 none, 1 wish to be dead, 2 active ideation, 3 interrupted/aborted, 4 attempt
    b["stb"] = np.select([attempt, interrupted_aborted, life_sev >= 2, life_sev == 1], [4, 3, 2, 1], 0).astype(float)
    pm = [b[f"css_sim{i}"].where(b[f"css_sim{i}"].isin([0, 1])) for i in range(1, 6)]
    b["pm_sev"] = np.select([pm[4] == 1, pm[3] == 1, pm[2] == 1, pm[1] == 1, pm[0] == 1], [5, 4, 3, 2, 1], 0).astype(float)
    b.loc[pm[0].isna() & pm[1].isna(), "pm_sev"] = np.nan
    b["si_pm"] = np.fmax(pm[0], pm[1])                                      # any past-month ideation (items 1-2)
    b["pm_int"] = num(b.chrcssrs_intensity_pastmonth).where(lambda s: s > 0)
    b.loc[b.pm_sev == 0, "pm_int"] = 0
    m = c[c.visit == "month_2"].drop_duplicates("subjectkey").copy()
    lv = [m[f"lvsi{i}"].map({1: 1.0, 2: 0.0}) for i in range(1, 6)]
    m["m2_sev"] = np.select([lv[4] == 1, lv[3] == 1, lv[2] == 1, lv[1] == 1, lv[0] == 1], [5, 4, 3, 2, 1], 0).astype(float)
    m.loc[lv[0].isna() & lv[1].isna(), "m2_sev"] = np.nan
    m["si_slv"] = np.fmax(lv[0], lv[1])
    beh = pd.concat([m[k].map({1: 1.0, 2: 0.0}) for k in ["lvsb1", "lvsb3", "lvsb4", "lvsb5", "lvsb6"]], axis=1)
    m["beh_missing"] = 5 - beh.count(axis=1)
    m["m2_beh"] = beh.max(axis=1)                                           # actual, interrupted, aborted, preparatory, any behaviour
    return b[["subjectkey", "stb", "pm_sev", "pm_int", "si_pm"]].merge(m[["subjectkey", "m2_sev", "si_slv", "m2_beh", "beh_missing"]], on="subjectkey", how="left")


# --------------------------------------------------------------------------------------------- repeated clinical measures
def calgary(rd):
    """Calgary Depression Scale: depression total without item 8 (0-24) and item 8 (suicide, 0-3), at three visits."""
    cg = rd("clgry01.txt")
    cg = cg[cg.visit.isin(["baseline", "month_1", "month_2"])].drop_duplicates(["subjectkey", "visit"]).copy()
    items = cg[[f"calg{i}" for i in [1, 2, 3, 4, 5, 6, 7, 9]]].apply(num)
    items = items.where((items >= 1) & (items <= 4)) - 1
    cg["cdss"] = items.sum(axis=1, min_count=7)
    cg["calg8"] = num(cg.calg8).where(lambda s: s.between(1, 4)) - 1
    return cg[["subjectkey", "visit", "cdss", "calg8"]]


def long_measure(rd, table, col, key, visits=("baseline", "month_1", "month_2")):
    t = rd(table)
    t = t[t.visit.isin(visits)].copy()
    t[key] = rng(t[col], key)
    return t.dropna(subset=[key]).drop_duplicates(["subjectkey", "visit"])[["subjectkey", "visit", key]]


def repeated(rd):
    """Long table (subject x visit) of Calgary items, PSS, OASIS for baseline, month 1, month 2."""
    L = calgary(rd)
    for table, col, key in [("pss01.txt", "pss10_total_rs", "pss"), ("oasis01.txt", "oasis_total", "oasis")]:
        L = L.merge(long_measure(rd, table, col, key), on=["subjectkey", "visit"], how="outer")
    L["t"] = L.visit.map({"baseline": 0, "month_1": 1, "month_2": 2})
    return L


def wide_from_long(L, cols):
    out = None
    for v, suf in [("baseline", ""), ("month_1", "_m1"), ("month_2", "_m2")]:
        w = L[L.visit == v][["subjectkey"] + cols].rename(columns={c: c + suf for c in cols})
        out = w if out is None else out.merge(w, on="subjectkey", how="outer")
    return out


def other_clinical(rd, sort_kind="stable"):
    # attenuated psychotic symptoms (PSYCHS positive total): baseline, else screening; month 2
    ps = rd("ampscz_psychs01.txt")
    ps["pos"] = rng(ps.psychs_pos_tot, "pos")
    pb = ps[ps.visit.isin(["baseline", "screening"])].dropna(subset=["pos"]).sort_values("visit", kind=sort_kind).drop_duplicates("subjectkey")[["subjectkey", "pos"]]
    p2 = ps[ps.visit == "month_2"].dropna(subset=["pos"]).drop_duplicates("subjectkey")[["subjectkey", "pos"]].rename(columns={"pos": "pos_m2"})
    # global functioning (social and role), mean of the two scales
    g = rd("gfs01.txt")
    g["gf_social"] = num(g.gf_social_scale); g["gf_role"] = num(g.gf_role_scole)
    gb = g[g.visit == "baseline"].groupby("subjectkey")[["gf_social", "gf_role"]].max()
    gb["gf"] = gb.mean(axis=1)
    g2 = g[g.visit == "month_2"].groupby("subjectkey")[["gf_social", "gf_role"]].max().mean(axis=1).rename("gf_m2")
    # sleep (PROMIS total)
    s = rd("sri01.txt")
    s["sleep_quality"] = rng(s.chrpromis_total, "sleep_quality")
    sb = one(s.dropna(subset=["sleep_quality"]), ["sleep_quality"], "baseline")
    s2 = one(s.dropna(subset=["sleep_quality"]), ["sleep_quality"], "month_2").rename(columns={"sleep_quality": "sleep_quality_m2"})
    out = pb.merge(p2, on="subjectkey", how="outer").merge(gb.reset_index(), on="subjectkey", how="outer")
    out = out.merge(g2.reset_index(), on="subjectkey", how="outer").merge(sb, on="subjectkey", how="outer").merge(s2, on="subjectkey", how="outer")
    return out


# --------------------------------------------------------------------------------------------- load and resources
def load_components(rd):
    pps = rd("ampscz_pps01.txt")
    pps["ctq"] = num(pps.chrpps_total)               # CTQ total (25 items)
    pps["life_events"] = num(pps.chrpps_sum10)       # PPS adult life events risk score
    dim = rd("ampscz_dim01.txt")
    dim["discrim"] = num(dim.chrdim_perceived_discrim_total)
    return one(pps, ["ctq", "life_events"]).merge(one(dim, ["discrim"]), on="subjectkey", how="outer")


def resources(rd):
    pos_ = lambda s: num(s).where(lambda x: x > 0)
    p = rd("ampscz_pps01.txt").drop_duplicates("subjectkey").copy()
    # De Jong Gierveld loneliness (coded 1 = yes, 2 = more or less, 3 = no); higher = lonelier
    p["lonely_emotional"] = pd.concat([4 - pos_(p[c]) for c in ["chrpps_empty", "chrpps_peoplearound", "chrpps_reject"]], axis=1).mean(axis=1)
    p["lonely_social"] = pd.concat([pos_(p[c]) for c in ["chrpps_problems", "chrpps_completetrust", "chrpps_closepeople"]], axis=1).mean(axis=1)
    # TEPS anticipatory pleasure (1-6; item 13 reversed), at least 8 of 10 items
    ant = ["teps1", "teps4", "teps6", "teps8", "teps10", "teps11", "teps13", "teps15", "teps16", "teps18"]
    T = p[ant].apply(pos_); T["teps13"] = 7 - T["teps13"]
    p["pleasure_anticipatory"] = T[ant].mean(axis=1).where(T[ant].notna().sum(axis=1) >= 8)
    ns = rd("ampscz_nsipr01.txt"); ns = ns[ns.visit == "baseline"].drop_duplicates("subjectkey").copy()
    ns["neg_asociality"] = num(ns.chrnsipr_asociality_domain).where(lambda s: s >= 0)
    so = rd("socdem01.txt").drop_duplicates("subjectkey").copy()
    so["education_years"] = num(so.chrdemo_education).where(lambda x: x.between(0, 30))
    out = p[["subjectkey", "lonely_emotional", "lonely_social", "pleasure_anticipatory"]]
    return out.merge(ns[["subjectkey", "neg_asociality"]], on="subjectkey", how="outer").merge(so[["subjectkey", "education_years"]], on="subjectkey", how="outer")


# --------------------------------------------------------------------------------------------- cognition
def cognition(rd):
    iq = rd("ampscz_iqa01.txt")
    iq["iq"] = rng(iq.chriq_fsiq, "iq")
    iq = one(iq.dropna(subset=["iq"]), ["iq"])
    p = rd("penncnb01.txt"); p = p[p.visit == "baseline"].copy()
    col = lambda c: num(p[c])
    p["emotion_recognition"] = col("cnb_er40_cr")
    p["attention"] = col("cnb_cptn_tp") - col("cnb_cptn_fp")
    p["working_memory"] = col("cnb_fnb2_tp2") - col("cnb_fnb2_fp2")
    p["visual_memory"] = col("cnb_volt_cr")
    p["verbal_memory"] = col("cnb_pllt_pllttcr")
    p["processing_speed"] = col("cnb_digsym_dscor")
    p["motor_speed"] = col("cnb_ctap_tot")
    cg = p.groupby("subjectkey")[cfg.COG_DOMAINS + ["motor_speed"]].max()     # two rows per person hold different tests
    for c in cg:                                                                # implausible: > 4 robust SD from the median
        v = cg[c]; mad = 1.4826 * (v - v.median()).abs().median()
        if mad > 0:
            cg[c] = v.where((v - v.median()).abs() / mad <= 4)
    zc = cg[cfg.COG_DOMAINS].apply(lambda s: (s - s.mean()) / s.std())
    cg["cognition_composite"] = zc.mean(axis=1).where(cg[cfg.COG_DOMAINS].notna().sum(axis=1) >= 4)
    return iq.merge(cg.reset_index(), on="subjectkey", how="outer")


# --------------------------------------------------------------------------------------------- medication history
def medication(rd):
    """Screening medication history (medhi01). Classes come from the stated indication (chrpharm_med_indication_past):
    medication_name uses a code list that is not the prior_code list in the data dictionary, so drug class is not used."""
    m = rd("medhi01.txt")
    ind = num(m.chrpharm_med_indication_past)
    m["ind"] = ind.where(ind.between(1, 8))
    agg = m.groupby("subjectkey").agg(
        med_any=("ind", lambda s: float(s.between(1, 7).any())),          # any psychiatric indication (1-7)
        med_depression=("ind", lambda s: float((s == 5).any())),
        med_anxiety=("ind", lambda s: float((s == 6).any())),
        med_psychosis=("ind", lambda s: float((s == 7).any())),
        med_sleep=("ind", lambda s: float((s == 1).any())),
    ).reset_index()
    return agg



def build(folder):
    """Return (P, L): P = one row per participant (CHR and controls), L = long table of repeated measures."""
    rd = NDA(folder)
    P = participants(rd)
    L = repeated(rd)
    W = wide_from_long(L, ["cdss", "calg8", "pss", "oasis"])
    W = W.rename(columns={"calg8": "calg8_b"})
    for part in [cssrs(rd), W, other_clinical(rd), load_components(rd), resources(rd), cognition(rd), medication(rd)]:
        P = P.merge(part, on="subjectkey", how="left")
    for c in ["med_any", "med_depression", "med_anxiety", "med_psychosis", "med_sleep"]:
        P[c] = P[c].fillna(0.0)                                             # no record = no medication history recorded
    return P, L
