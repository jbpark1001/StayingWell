"""Statistical routines adapted from the authors’ analysis scripts."""

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from . import config as cfg
from .scores import z, residual_resilience as rr
from . import stats as st


BASE = ["C(network)", "age", "female"]


def _fmt(m, s, d=1):
    return f"{m:.{d}f} ({s:.{d}f})"


# ============================================================================== descriptives
def sample_flow(P, S):
    rows = [("Participants in release", len(P)), ("Clinical high risk (CHR)", int((P.phenotype == "CHR").sum())),
            ("Healthy controls", int((P.phenotype == "HC").sum())), ("CHR with a valid baseline C-SSRS (analysis sample)", len(S)),
            ("  with past-month ideation at baseline", int((S.pm_sev > 0).sum())), ("  without past-month ideation at baseline", int((S.pm_sev == 0).sum())),
            ("CHR with baseline and month-2 C-SSRS (course sample)", int(S.course.notna().sum()))]
    rows += [(f"  course: {k}", int(v)) for k, v in S.course.value_counts().items()]
    rows += [("CHR with cognition composite", int(S.cognition_composite.notna().sum()))]
    return pd.DataFrame(rows, columns=["step", "n"])


def table1(P, S):
    """Sample characteristics: CHR analysis sample overall, by baseline ideation, and healthy controls."""
    HC = P[P.phenotype == "HC"]
    groups = [("CHR, all", S), ("CHR, no current ideation", S[S.pm_sev == 0]), ("CHR, current ideation", S[S.pm_sev > 0]), ("Healthy controls", HC)]
    cont = [("Age, years", "age", 1), ("Perceived stress (PSS-10)", "pss", 1), ("Childhood trauma (CTQ total)", "ctq", 1),
            ("Life events (PPS)", "life_events", 1), ("Perceived discrimination", "discrim", 1), ("Depression (Calgary, no suicide item)", "cdss", 1),
            ("Anxiety (OASIS)", "oasis", 1), ("Attenuated psychotic symptoms (PSYCHS positive)", "pos", 1), ("Global functioning, social", "gf_social", 1),
            ("Global functioning, role", "gf_role", 1), ("Emotional loneliness (1-3)", "lonely_emotional", 2), ("Social loneliness (1-3)", "lonely_social", 2),
            ("Anticipatory pleasure (TEPS, 1-6)", "pleasure_anticipatory", 2), ("Sleep (PROMIS total)", "sleep_quality", 1),
            ("Asociality (NSI-PR domain)", "neg_asociality", 2), ("Estimated IQ", "iq", 1), ("Emotion recognition (ER40 correct)", "emotion_recognition", 1)]
    rows = []
    for lab, v, d in cont:
        r = dict(characteristic=lab, statistic="mean (SD)")
        for g, G in groups:
            x = G[v].dropna() if v in G else pd.Series(dtype=float)
            r[g] = _fmt(x.mean(), x.std(), d) if len(x) > 1 else "-"
            r[g + " n"] = len(x)
        rows.append(r)
    cat = [("Female", lambda G: G.female == 1), ("PRESCIENT network", lambda G: G.network == "PRESCIENT")]
    cat += [(f"Lifetime C-SSRS: {lab}", (lambda k: (lambda G: G.stb == k))(k)) for k, lab in
            [(0, "none"), (1, "wish to be dead only"), (2, "active ideation"), (3, "interrupted or aborted attempt"), (4, "actual attempt")]]
    cat += [("Past-month suicidal ideation (C-SSRS)", lambda G: G.pm_sev > 0),
            ("Any psychiatric medication history (screening)", lambda G: G.med_any == 1),
            ("Month-2 C-SSRS available", lambda G: G.course.notna() if "course" in G else pd.Series(False, index=G.index))]
    for lab, f in cat:
        r = dict(characteristic=lab, statistic="n (%)")
        for g, G in groups:
            if g == "Healthy controls" and lab.startswith(("Lifetime", "Past-month", "Month-2")):
                r[g] = "-"; r[g + " n"] = 0; continue
            k = int(f(G).sum()); r[g] = f"{k} ({100 * k / len(G):.1f})"; r[g + " n"] = len(G)
        rows.append(r)
    return pd.DataFrame(rows)


# ============================================================================== H1 domain specificity
PAIRS = [("suicide (current ideation) vs functional", "res_sui", "res_gen"), ("suicide (lifetime) vs functional", "res_sui_life", "res_gen"),
         ("depression vs functional", "res_dep", "res_gen"), ("anxiety vs functional", "res_anx", "res_gen"),
         ("attenuated psychotic symptoms vs functional", "res_pos", "res_gen"), ("depression vs suicide (current ideation)", "res_dep", "res_sui")]


def h1_specificity(S):
    rows = [dict(test="H1 correlation of resilience scores", pair=lab, sample="all", **st.corr_ci(S[a], S[b])) for lab, a, b in PAIRS]
    for nw in ["ProNET", "PRESCIENT"]:
        D = S[S.network == nw].copy()
        D["res_sui"] = rr(D, "pm_sev", reverse=True); D["res_gen"] = rr(D, "gf"); D["res_dep"] = rr(D, "cdss", reverse=True)
        for lab, a, b in [PAIRS[0], PAIRS[2], PAIRS[5]]:
            rows.append(dict(test="H1 network replication (scores re-derived within network)", pair=lab, sample=nw, **st.corr_ci(D[a], D[b])))
    dd = st.corr_diff(S.res_gen, S.res_sui, S.res_dep)
    rows.append(dict(test="H1 primary contrast: r(functional, suicide) minus r(functional, depression)", pair="Meng-Rosenthal-Rubin Z", sample="all",
                     est=dd["diff"], p=dd["p"], n=dd["n"], z=dd["z"]))
    return pd.DataFrame(rows)


CORRELATES = ["lonely_emotional", "lonely_social", "pleasure_anticipatory", "sleep_quality", "neg_asociality", "resource_score",
              "iq", "emotion_recognition", "cognition_composite", "education_years"]


def h1_correlates(S):
    """Which baseline characteristics relate to each kind of resilience (beta per SD, adjusted for network)."""
    outs = [("suicide resilience", "res_sui", []), ("functional resilience", "res_gen", []), ("depression resilience", "res_dep", []),
            ("suicide-specific (beyond depression resilience)", "res_sui", ["res_dep"])]
    rows = []
    for lab, y, adj in outs:
        for x in CORRELATES:
            rows.append(dict(outcome=lab, predictor=x, label=cfg.LABELS.get(x, x), **st.ols(S, y, x, ["C(network)"] + adj)))
    T = pd.DataFrame(rows)
    single = st.fdr(T[T.predictor != "resource_score"], by="outcome")     # the composite is reported but kept out of the FDR family
    T = pd.concat([single, T[T.predictor == "resource_score"]])
    return T


def course_counts(S):
    c = S.course.value_counts().rename("n").to_frame(); c["pct"] = 100 * c.n / c.n.sum()
    t = pd.crosstab(S.load_third, S.course, normalize="index").mul(100).round(1)
    t.index = [f"% in {i} load third" for i in t.index]
    return pd.concat([c.T.rename(index={"n": "n", "pct": "% of course sample"}), t]).reset_index().rename(columns={"index": "row"})


def load_course(S):
    """Does the load itself predict onset and recovery? (H2 context)"""
    rows = [dict(outcome="onset (no baseline ideation)", **st.logit(S, "onset", "load3", BASE)),
            dict(outcome="recovery (baseline ideation)", **st.logit(S, "recovered", "load3", ["pm_sev"] + BASE)),
            dict(outcome="escalation (baseline ideation)", **st.logit(S, "escalated", "load3", ["pm_sev"] + BASE))]
    return pd.DataFrame(rows).assign(predictor="load (adversity + perceived stress)")


def asymmetry_model(S, x, extra=()):
    """Stacked logistic model over both groups. poor = onset (no baseline ideation) or not recovered (ideation).
    poor ~ x * group + group-specific load + baseline severity (recovery group) + network + age + sex.
    x is standardised in the model sample. The x main effect is the onset OR; x + interaction the non-recovery OR."""
    adj = "" if x in ("pss", "adversity", "load3") else " + load3:C(grp)"
    cols = ["poor", "grp", "sev_rec", "network", "age", "female", "load3", x] + list(extra)
    d = S[S.grp.notna()][list(dict.fromkeys(cols))].dropna().copy()
    d["x_"] = z(d[x])
    f = f"poor ~ x_*C(grp) + C(grp) + sev_rec + C(network) + age + female{adj}" + "".join(f" + {e}" for e in extra)
    m = smf.logit(f, d).fit(disp=0, maxiter=300)
    k = "x_:C(grp)[T.recovery]"
    on = st.term(m, "x_", exp=True); nr = st.lincomb(m, "x_", k); it = st.term(m, k, exp=True)
    return dict(OR_onset=on["est"], onset_lo=on["lo"], onset_hi=on["hi"], p_onset=on["p"],
                OR_nonrecovery=nr["est"], nonrec_lo=nr["lo"], nonrec_hi=nr["hi"], p_nonrecovery=nr["p"],
                ratio=it["est"], ratio_lo=it["lo"], ratio_hi=it["hi"], p_interaction=it["p"],
                n=int(m.nobs), n_onset_grp=int((d.grp == "onset").sum()), n_recovery_grp=int((d.grp == "recovery").sum()),
                events_onset=int(d[d.grp == "onset"].poor.sum()), events_nonrecovery=int(d[d.grp == "recovery"].poor.sum()))


def h3_asymmetry(S):
    T = pd.DataFrame([dict(predictor=x, label=cfg.LABELS[x], **asymmetry_model(S, x)) for x in ["resource_score"]])

    return T


def h3_sensitivity(S):
    rows = []
    meds = ["med_any", "med_depression", "med_anxiety"]
    for x in ["resource_score"]:
        r = asymmetry_model(S, x, meds)
        rows.append(dict(check="adjusted for medication history (any, for depression, for anxiety)", predictor=x, label=cfg.LABELS[x], **r))
    # leave-one-item-out resource scores (is the effect carried by one item?)
    for drop in cfg.RESOURCE_ITEMS:
        keep = {k: s for k, s in cfg.RESOURCE_ITEMS.items() if k != drop}
        D = S.assign(rs_=pd.concat([s * z(S[k]) for k, s in keep.items()], axis=1).mean(axis=1, skipna=False))
        r = asymmetry_model(D, "rs_")
        rows.append(dict(check=f"resource score without {cfg.LABELS[drop].lower()}", predictor="resource_score", label=cfg.LABELS["resource_score"], **r))
    return pd.DataFrame(rows)


def h3_imputation(S, m_imp=cfg.N_IMPUTATIONS, seed=cfg.SEED):
    """Multiple imputation by chained equations (IterativeImputer with posterior sampling), m datasets, Rubin's rules.
    Imputes month-2 outcomes and baseline predictors for everyone in the analysis sample with baseline severity."""
    from sklearn.experimental import enable_iterative_imputer  # noqa: F401
    from sklearn.impute import IterativeImputer
    B = S[S.pm_sev.notna()].copy()
    B["grp_rec"] = (B.pm_sev > 0).astype(float)
    B["poor_"] = np.where(B.course.isna(), np.nan, np.where(B.grp_rec == 0, (B.course == "onset").astype(float), (B.course != "remitted").astype(float)))
    B["net_p"] = (B.network == "PRESCIENT").astype(float)
    cols = ["poor_", "grp_rec", "pm_sev", "load3", "resource_score", "pss", "lonely_emotional", "pleasure_anticipatory", "iq", "age", "female",
            "net_p", "cdss", "calg8_b", "calg8_m1", "calg8_m2", "cdss_m2", "pss_m2"]
    X = B[cols].astype(float).reset_index(drop=True)
    xs = ["resource_score"]
    res = {x: [] for x in xs}
    for i in range(m_imp):
        Xi = pd.DataFrame(IterativeImputer(sample_posterior=True, random_state=seed + i, max_iter=15).fit_transform(X), columns=cols)
        Xi["poor_"] = (Xi.poor_ > 0.5).astype(float); Xi["sev_rec"] = Xi.pm_sev * Xi.grp_rec
        for x in xs:
            Xi["x_"] = z(Xi[x]); adj = "" if x == "pss" else " + load3:grp_rec + load3"
            m = smf.logit(f"poor_ ~ x_*grp_rec + sev_rec + net_p + age + female{adj}", Xi).fit(disp=0, maxiter=300)
            res[x].append((m.params["x_:grp_rec"], m.bse["x_:grp_rec"], m.params["x_"], m.bse["x_"]))
    rows = []
    for x, v in res.items():
        v = np.array(v)
        for j, nm in [(0, "ratio of ORs (non-recovery vs onset)"), (2, "onset OR")]:
            r = st.rubin(v[:, j], v[:, j + 1])
            rows.append(dict(predictor=x, label=cfg.LABELS[x], term=nm, est=np.exp(r["est"]), lo=np.exp(r["est"] - 1.96 * r["se"]),
                             hi=np.exp(r["est"] + 1.96 * r["se"]), p=r["p"], n=len(X), imputations=m_imp))
    return pd.DataFrame(rows)


def _draw_binary(Xo, yo, Xm, rng):
    """Bernoulli draws for missing binary values from a logistic model, with coefficients drawn from their approximate
    posterior (normal approximation; van Buuren's 'logreg' method)."""
    Xo, Xm = sm.add_constant(Xo, has_constant="add"), sm.add_constant(Xm, has_constant="add")
    m = sm.Logit(yo, Xo).fit(disp=0, maxiter=300)
    beta = rng.multivariate_normal(m.params, m.cov_params())
    return rng.binomial(1, 1 / (1 + np.exp(-(Xm @ beta))))


def h3_imputation_binary(S, m_imp=cfg.N_IMPUTATIONS, seed=cfg.SEED, n_iter=10):
    """Sensitivity analysis for h3_imputation. The month-2 outcome is imputed from a logistic model with Bernoulli draws
    (not imputed as continuous and rounded). Imputation runs separately in each baseline group (no ideation / ideation),
    so every association, including resource x group, may differ between groups in the imputation model. Within each
    group: covariates by chained equations (Bayesian ridge with posterior draws), the outcome by logistic draws, cycled
    n_iter times. Same analysis model and pooling as h3_imputation."""
    from sklearn.experimental import enable_iterative_imputer  # noqa: F401
    from sklearn.impute import IterativeImputer
    B = S[S.pm_sev.notna()].copy()
    B["grp_rec"] = (B.pm_sev > 0).astype(float)
    B["poor_"] = np.where(B.course.isna(), np.nan, np.where(B.grp_rec == 0, (B.course == "onset").astype(float), (B.course != "remitted").astype(float)))
    B["net_p"] = (B.network == "PRESCIENT").astype(float)
    covs = ["pm_sev", "load3", "resource_score", "pss", "lonely_emotional", "pleasure_anticipatory", "iq", "age", "female",
            "net_p", "cdss", "calg8_b", "calg8_m1", "calg8_m2", "cdss_m2", "pss_m2"]
    xs = ["resource_score"]
    res = {x: [] for x in xs}
    diag = []
    for i in range(m_imp):
        rng = np.random.default_rng(seed + 1000 + i)
        parts = []
        for g in [0.0, 1.0]:
            G = B[B.grp_rec == g]
            cg = [c for c in covs if not (g == 0 and c == "pm_sev")]
            X = G[cg].astype(float).reset_index(drop=True)
            y = G["poor_"].to_numpy(dtype=float)
            miss = np.isnan(y)
            yc = y.copy(); yc[miss] = rng.binomial(1, np.nanmean(y), miss.sum())
            for it in range(n_iter):
                M = X.copy(); M["poor_"] = yc
                Xi = pd.DataFrame(IterativeImputer(sample_posterior=True, random_state=int(rng.integers(1e9)), max_iter=10)
                                  .fit_transform(M), columns=cg + ["poor_"])[cg]
                Zi = (Xi - Xi.mean()) / Xi.std()
                yc[miss] = _draw_binary(Zi[~miss].to_numpy(), y[~miss], Zi[miss].to_numpy(), rng)
            Xi["poor_"] = yc; Xi["grp_rec"] = g
            if g == 0:
                Xi["pm_sev"] = 0.0
            parts.append(Xi)
            diag.append(dict(imp=i, grp=g, n=len(y), n_missing=int(miss.sum()), obs_rate=np.nanmean(y), imp_rate=yc[miss].mean()))
        D = pd.concat(parts, ignore_index=True)
        D["sev_rec"] = D.pm_sev * D.grp_rec
        for x in xs:
            D["x_"] = z(D[x]); adj = "" if x == "pss" else " + load3:grp_rec + load3"
            m = smf.logit(f"poor_ ~ x_*grp_rec + sev_rec + net_p + age + female{adj}", D).fit(disp=0, maxiter=300)
            res[x].append((m.params["x_:grp_rec"], m.bse["x_:grp_rec"], m.params["x_"], m.bse["x_"]))
    rows = []
    for x, v in res.items():
        v = np.array(v)
        for j, nm in [(0, "ratio of ORs (non-recovery vs onset)"), (2, "onset OR")]:
            r = st.rubin(v[:, j], v[:, j + 1])
            rows.append(dict(predictor=x, label=cfg.LABELS[x], term=nm, est=np.exp(r["est"]), lo=np.exp(r["est"] - 1.96 * r["se"]),
                             hi=np.exp(r["est"] + 1.96 * r["se"]), p=r["p"], n=len(B), imputations=m_imp,
                             method="logistic outcome, Bernoulli draws, imputed within baseline group"))
    dg = pd.DataFrame(diag).groupby("grp")[["n", "n_missing", "obs_rate", "imp_rate"]].mean()
    for g, r in dg.iterrows():
        lab = "no baseline ideation" if g == 0 else "baseline ideation"
        rows.append(dict(predictor="diagnostic", label=lab, term="poor-outcome rate: observed vs imputed (mean over imputations)",
                         est=r.imp_rate, lo=r.obs_rate, hi=np.nan, p=np.nan, n=int(r.n), imputations=m_imp,
                         method=f"{int(r.n_missing)} missing; est = imputed rate, lo = observed rate"))
    return pd.DataFrame(rows)


def h2_absolute_risk(S):
    rows = []
    for lab, y in [("onset", "onset"), ("recovery", "recovered")]:
        d = S.dropna(subset=[y, "resource_score"]).copy()
        d["fifth"] = pd.qcut(d.resource_score, 5, labels=["1 (fewest)", "2", "3", "4", "5 (most)"])
        for f, g in d.groupby("fifth", observed=True):
            rows.append(dict(outcome=lab, split="resource fifth", group=str(f), pct=100 * g[y].mean(), events=int(g[y].sum()), n=len(g)))
        rows.append(dict(outcome=lab, split="overall", group="all", pct=100 * d[y].mean(), events=int(d[y].sum()), n=len(d)))
        d = d.dropna(subset=["load_third"])
        d["half"] = np.where(d.resource_score >= d.resource_score.median(), "more resources", "fewer resources")
        for (lt, h), g in d.groupby(["load_third", "half"], observed=True):
            rows.append(dict(outcome=lab, split="load third x resource half", group=f"{lt} load, {h}", pct=100 * g[y].mean(), events=int(g[y].sum()), n=len(g)))
    d = S.dropna(subset=["onset", "resource_score", "load3"]).copy(); d["r"] = z(d.resource_score); d["l"] = z(d.load3)
    m = smf.logit("onset ~ r*l + C(network) + age + female", d).fit(disp=0)
    for k, nm in [("r", "resource score (at average load)"), ("l", "load (at average resources)"), ("r:l", "resource x load interaction")]:
        rows.append(dict(outcome="onset", split="logistic model (OR per SD)", group=nm, n=int(m.nobs), events=int(d.onset.sum()), **st.term(m, k, True)))
    return pd.DataFrame(rows)


# ============================================================================== H4 three-wave state model
def _within_between(L, v):
    d = L.dropna(subset=["calg8", v]).copy()
    d = d[d.groupby("subjectkey").subjectkey.transform("size") >= 2]
    sdv = d[v].std(); d["bw"] = d.groupby("subjectkey")[v].transform("mean")
    d["wi"] = (d[v] - d.bw) / sdv; d["bw_z"] = (d.bw - d.bw.mean()) / sdv
    return d


def h4_state(S, L):
    LL = L.merge(S[["subjectkey", "age", "female", "network", "resource_score", "iq", "emotion_recognition", "adversity",
                    "lonely_emotional", "pleasure_anticipatory", "sleep_quality"]], on="subjectkey")
    LL["any_si"] = (LL.calg8 > 0).astype(float).where(LL.calg8.notna())
    rows = []
    d0 = LL.dropna(subset=["calg8"]); d0 = d0[d0.groupby("subjectkey").subjectkey.transform("size") >= 2]
    m0 = smf.mixedlm("calg8 ~ 1", d0, groups=d0.subjectkey).fit(reml=True)
    icc = m0.cov_re.iloc[0, 0] / (m0.cov_re.iloc[0, 0] + m0.scale)
    rows.append(dict(model="variance split", predictor="Calgary suicide item", effect="ICC (share of variance between people)", est=icc,
                     n_obs=int(m0.nobs), n_people=d0.subjectkey.nunique()))
    for v, lab in [("pss", "perceived stress"), ("cdss", "depression"), ("oasis", "anxiety")]:
        d = _within_between(LL, v)
        m = smf.mixedlm("calg8 ~ wi + bw_z + t + age + female + C(network)", d, groups=d.subjectkey).fit(reml=True)
        for k, nm in [("wi", "within-person"), ("bw_z", "between-person")]:
            rows.append(dict(model="linear mixed model, Calgary suicide item (0-3), beta per SD", predictor=lab, effect=nm,
                             n_obs=int(m.nobs), n_people=d.subjectkey.nunique(), **st.term(m, k)))
        g = smf.gee("any_si ~ wi + bw_z + t + age + female + C(network)", groups="subjectkey", data=d.dropna(subset=["any_si"]),
                    family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable()).fit()
        for k, nm in [("wi", "within-person"), ("bw_z", "between-person")]:
            rows.append(dict(model="GEE logistic, any suicidal thinking (OR per SD)", predictor=lab, effect=nm,
                             n_obs=int(g.nobs), n_people=d.subjectkey.nunique(), **st.term(g, k, True)))
    return pd.DataFrame(rows)


def h5_history(S):
    N = S[S.onset_group].copy()
    rows = []
    for h, g in N.groupby("history"):
        if h: rows.append(dict(test="onset by month 2, by lifetime history (no ideation at baseline)", group=h, pct=100 * g.onset.mean(), events=int(g.onset.sum()), n=len(g)))
    N["past_ideation"] = (N.stb >= 1).astype(float)
    r = st.logit(N, "onset", "past_ideation", ["load3"] + BASE, standardise=False)
    rows.append(dict(test="past suicidal thoughts (vs never) -> onset, adjusted for load (OR)", group="past vs never", **r))
    r = st.logit(N[N.stb >= 1], "onset", "lifetime_behaviour", ["load3"] + BASE, standardise=False)
    rows.append(dict(test="past behaviour (vs thoughts only) -> onset, among those with past thoughts (OR)", group="behaviour vs thoughts", **r))
    for h, lab in [(0, "never had suicidal thoughts"), (1, "past suicidal thoughts")]:
        r = st.logit(N[(N.stb >= 1) == bool(h)], "onset", "resource_score", BASE)
        rows.append(dict(test=f"resource score -> onset within: {lab} (OR per SD)", group=lab, **r))
    return pd.DataFrame(rows)


COG_ALL = cfg.COG_DOMAINS + ["cognition_composite", "motor_speed", "iq"]


def cognition(S):
    outs = [("suicide resilience", "res_sui", [], st.ols), ("suicide-specific resilience", "res_sui", ["res_dep"], st.ols),
            ("functional resilience", "res_gen", [], st.ols), ("onset (OR)", "onset", ["load3"], st.logit),
            ("recovery (OR)", "recovered", ["pm_sev", "load3"], st.logit)]
    rows = []
    for lab, y, adj, f in outs:
        for x in COG_ALL:
            rows.append(dict(part="cognition vs outcome", outcome=lab, measure=cfg.LABELS.get(x, x) if x != "iq" else "IQ", **f(S, y, x, adj + BASE)))
    T = st.fdr(pd.DataFrame(rows), by="outcome")
    return T


def attrition(S):
    B = S[S.pm_sev.notna()]
    rows = [dict(term="baseline CHR with C-SSRS", est=len(B)), dict(term="retained with month-2 C-SSRS (%)", est=100 * B.retained.mean())]
    for nw in ["ProNET", "PRESCIENT"]:
        rows.append(dict(term=f"retained (%), {nw}", est=100 * B[B.network == nw].retained.mean()))
    for v in ["pm_sev", "load3", "cdss", "pss", "resource_score", "iq", "emotion_recognition", "age", "female", "lifetime_behaviour"]:
        rows.append(dict(term=f"OR per SD for retention: {v}", **st.logit(B, "retained", v, ["C(network)"])))
    return pd.DataFrame(rows)


# ============================================================================== H1 robustness: models suited to the ideation score
def _psr_ordinal(y, X):
    """Probability-scale residuals (Li & Shepherd, 2012) from a cumulative-logit model: P(Y < y) - P(Y > y)."""
    from statsmodels.miscmodels.ordinal_model import OrderedModel
    cats = np.sort(y.unique()); code = y.map({c: i for i, c in enumerate(cats)}).astype(int)
    m = OrderedModel(code, X, distr="logit").fit(method="bfgs", disp=0, maxiter=500)
    pr = np.asarray(m.predict(X)); cum = np.cumsum(pr, axis=1); k = code.values; i = np.arange(len(k))
    lower = np.where(k > 0, cum[i, np.maximum(k - 1, 0)], 0.0)
    upper = 1 - cum[i, k]
    return pd.Series(lower - upper, index=y.index)


def _psr_binary(y, X):
    m = sm.Logit(y, sm.add_constant(X)).fit(disp=0)
    return y - m.predict(sm.add_constant(X))


def _match_floor(x, target, rng):
    """Recode x into ordered categories with the same marginal proportions as target (random tie-breaking)."""
    props = target.value_counts(normalize=True).sort_index()
    r = (x + rng.uniform(0, 1e-6, len(x))).rank(method="first") / len(x)
    edges = np.cumsum(props.values)[:-1]
    return pd.Series(np.searchsorted(edges, r.values, side="left"), index=x.index).astype(float)


def h1_robustness(S, n_boot=1000, n_match=100, seed=cfg.SEED):
    """Does the H1 result survive models suited to a bounded, zero-heavy ideation score?
    (a) Covariate-adjusted Spearman correlations from probability-scale residuals of cumulative-logit models
        (Liu, Li & Shepherd, 2018), with bootstrap CIs for the suicide-minus-depression contrast.
    (c) Floor-matched depression: depression recoded to the same marginal distribution as ideation (same fraction at zero)."""
    adj = ["load3", "age", "female"]
    D = S.dropna(subset=["pm_sev", "gf", "cdss"] + adj).copy()
    X = D[adj]
    rows = []
    # reference: the primary residual correlations on the same complete cases
    res = lambda y, rev: rr(D, y, reverse=rev)
    ref_s, ref_d, ref_g = res("pm_sev", True), res("cdss", True), res("gf", False)
    rows.append(dict(analysis="reference: OLS residual correlation (primary method), same people", pair="suicide vs functional", **st.corr_ci(ref_s, ref_g)))
    rows.append(dict(analysis="reference: OLS residual correlation (primary method), same people", pair="depression vs functional", **st.corr_ci(ref_d, ref_g)))
    # (a) partial Spearman from probability-scale residuals
    def psr_r(Dx):
        Xx = Dx[adj]
        g = _psr_ordinal(Dx.gf, Xx); s = -_psr_ordinal(Dx.pm_sev, Xx); dd = -_psr_ordinal(Dx.cdss, Xx)
        return np.corrcoef(s, g)[0, 1], np.corrcoef(dd, g)[0, 1], np.corrcoef(dd, s)[0, 1]
    r_s, r_d, r_ds = psr_r(D)
    rng = np.random.default_rng(seed); boots = []
    for _ in range(n_boot):
        boots.append(psr_r(D.sample(len(D), replace=True, random_state=rng.integers(1e9)).reset_index(drop=True)))
    B = np.array(boots)
    ci = lambda v: (np.percentile(v, 2.5), np.percentile(v, 97.5))
    for lab, est, col in [("suicide vs functional", r_s, 0), ("depression vs functional", r_d, 1), ("depression vs suicide", r_ds, 2)]:
        lo, hi = ci(B[:, col])
        rows.append(dict(analysis="(a) covariate-adjusted Spearman (probability-scale residuals, cumulative logit)", pair=lab, est=est, lo=lo, hi=hi, n=len(D)))
    diff = B[:, 0] - B[:, 1]; lo, hi = ci(diff)
    p = 2 * min((diff >= 0).mean(), (diff <= 0).mean())
    rows.append(dict(analysis="(a) covariate-adjusted Spearman (probability-scale residuals, cumulative logit)", pair="contrast: suicide minus depression",
                     est=r_s - r_d, lo=lo, hi=hi, p=max(p, 1 / n_boot), n=len(D)))
    g = _psr_ordinal(D.gf, X)
    # (c) floor-matched depression
    rng = np.random.default_rng(seed + 1); ols_r, psr_rs, steiger_p = [], [], []
    for _ in range(n_match):
        D["dep_m"] = _match_floor(D.cdss, D.pm_sev, rng)
        dm = rr(D, "dep_m", reverse=True).loc[D.index]
        ols_r.append(np.corrcoef(dm, ref_g)[0, 1]); steiger_p.append(st.corr_diff(ref_g, ref_s, dm)["p"])
        psr_rs.append(np.corrcoef(-_psr_ordinal(D.dep_m, X), g)[0, 1])
    for lab, v in [("OLS residuals (primary method)", ols_r), ("probability-scale residuals", psr_rs)]:
        lo, hi = ci(np.array(v))
        rows.append(dict(analysis=f"(c) floor-matched depression (same distribution as ideation; {n_match} random tie-breaks), {lab}",
                         pair="floor-matched depression vs functional (range over tie-breaks)", est=float(np.mean(v)), lo=lo, hi=hi, n=len(D)))
    rows.append(dict(analysis="(c) floor-matched depression: Meng-Rosenthal-Rubin test of suicide vs floor-matched depression (OLS residuals)",
                     pair="median p over tie-breaks", est=float(np.median(steiger_p)), p=float(np.median(steiger_p)), n=len(D)))
    return pd.DataFrame(rows)
