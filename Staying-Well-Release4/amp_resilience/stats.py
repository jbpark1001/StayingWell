"""Model helpers. Every helper returns a plain dict so results can be stacked into tables."""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats as sps
from statsmodels.stats.multitest import multipletests
from .scores import z


def _covs(covs):
    return "".join(f" + {c}" for c in covs)


def ols(d, y, x, covs=(), standardise=True):
    """Beta for x (per SD of x when standardise) from OLS of y on x + covariates; listwise complete cases."""
    cols = [y, x] + [c for c in covs if not c.startswith("C(")] + [c[2:-1] for c in covs if c.startswith("C(")]
    d = d[list(dict.fromkeys(cols))].dropna().copy()
    d["x_"] = z(d[x]) if standardise else d[x]
    m = smf.ols(f"{y} ~ x_" + _covs(covs), d).fit()
    ci = m.conf_int().loc["x_"]
    return dict(est=m.params["x_"], lo=ci[0], hi=ci[1], p=m.pvalues["x_"], n=int(m.nobs))


def logit(d, y, x, covs=(), standardise=True, robust=False):
    """Odds ratio for x (per SD when standardise) from logistic regression."""
    cols = [y, x] + [c for c in covs if not c.startswith("C(")] + [c[2:-1] for c in covs if c.startswith("C(")]
    d = d[list(dict.fromkeys(cols))].dropna().copy()
    d["x_"] = z(d[x]) if standardise else d[x]
    m = smf.logit(f"{y} ~ x_" + _covs(covs), d).fit(disp=0, maxiter=300, **({"cov_type": "HC1"} if robust else {}))
    ci = m.conf_int().loc["x_"]
    return dict(est=np.exp(m.params["x_"]), lo=np.exp(ci[0]), hi=np.exp(ci[1]), p=m.pvalues["x_"], n=int(m.nobs), events=int(d[y].sum()))


def term(m, k, exp=False):
    ci = m.conf_int().loc[k]
    f = np.exp if exp else (lambda v: v)
    return dict(est=f(m.params[k]), lo=f(ci[0]), hi=f(ci[1]), p=m.pvalues[k])


def lincomb(m, a, b, exp=True):
    """Estimate of params[a] + params[b] with its 95% CI."""
    V = m.cov_params()
    est = m.params[a] + m.params[b]
    se = np.sqrt(V.loc[a, a] + V.loc[b, b] + 2 * V.loc[a, b])
    f = np.exp if exp else (lambda v: v)
    return dict(est=f(est), lo=f(est - 1.96 * se), hi=f(est + 1.96 * se), p=2 * sps.norm.sf(abs(est / se)))


def corr_ci(a, b):
    d = pd.concat([a, b], axis=1).dropna()
    n = len(d); r = d.corr().iloc[0, 1]; f = np.arctanh(r); se = 1 / np.sqrt(n - 3)
    return dict(est=r, lo=np.tanh(f - 1.96 * se), hi=np.tanh(f + 1.96 * se), p=2 * sps.norm.sf(abs(f / se)), n=n)


def corr_diff(a, b, c):
    """Test r(a,b) vs r(a,c) for dependent correlations sharing a (Meng et al. 1992)."""
    d = pd.concat([a, b, c], axis=1).dropna(); n = len(d)
    R = d.corr().values; r1, r2, rx = R[0, 1], R[0, 2], R[1, 2]
    z1, z2 = np.arctanh(r1), np.arctanh(r2); rm2 = (r1 ** 2 + r2 ** 2) / 2
    f = min((1 - rx) / (2 * (1 - rm2)), 1); h = (1 - f * rm2) / (1 - rm2)
    Z = (z1 - z2) * np.sqrt((n - 3) / (2 * (1 - rx) * h))
    return dict(diff=r1 - r2, z=Z, p=2 * sps.norm.sf(abs(Z)), n=n)


def fdr(df, p="p", by=None, out="q_fdr"):
    """Benjamini-Hochberg q-values, optionally within groups (families)."""
    df = df.copy()
    if by is None:
        df[out] = multipletests(df[p], method="fdr_bh")[1]
    else:
        for _, idx in df.groupby(by).groups.items():
            df.loc[idx, out] = multipletests(df.loc[idx, p], method="fdr_bh")[1]
    return df


def rubin(est, se, n_obs=None):
    """Pool estimates across imputations (Rubin 1987; Barnard-Rubin is not needed at these sample sizes)."""
    est, se = np.asarray(est), np.asarray(se); m = len(est)
    qbar = est.mean(); W = np.mean(se ** 2); B = est.var(ddof=1); T = W + (1 + 1 / m) * B
    dfree = (m - 1) * (1 + W / ((1 + 1 / m) * B)) ** 2 if B > 0 else 1e6
    se_t = np.sqrt(T)
    return dict(est=qbar, se=se_t, p=2 * sps.t.sf(abs(qbar / se_t), dfree), df=dfree)
