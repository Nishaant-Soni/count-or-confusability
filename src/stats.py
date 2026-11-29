"""Bootstrap intervals, McNemar tests, and regressions.

Every bootstrap resamples whole queries (qids), so all variants of a query (every N, c,
method, and model) move together and repeated conditions are never treated as independent.
"""

from math import comb

import numpy as np
import pandas as pd

N_BOOT = 1000
SEED = 0
CELL = ["model", "method", "N", "c"]


def query_matrix(df, value="correct", columns=None):
    """Pivot rows into a qid x condition matrix of `value` (one row per query)."""
    return df.pivot_table(index="qid", columns=columns or CELL, values=value, aggfunc="first")


def bootstrap_means(matrix, n_boot=N_BOOT, seed=SEED):
    """Resample queries (rows) with replacement; return an (n_boot, n_conditions) array of column means.

    Missing cells (NaN) are ignored per column, so conditions run on different query
    subsets still share the same query draws.
    """
    values = matrix.to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(values), size=(n_boot, len(values)))
    return np.stack([np.nanmean(values[d], axis=0) for d in draws])


def cell_table(df, value="correct", columns=None, n_boot=N_BOOT, seed=SEED):
    """Mean of `value` per condition with a 95% bootstrap interval over queries."""
    m = query_matrix(df, value, columns)
    boot = bootstrap_means(m, n_boot, seed)
    lo, hi = np.nanpercentile(boot, [2.5, 97.5], axis=0)
    out = pd.DataFrame({"acc": m.mean().to_numpy(), "ci_lo": lo, "ci_hi": hi,
                        "n": m.notna().sum().to_numpy()}, index=m.columns)
    return out.reset_index()


def _pick(df, cond, value):
    mask = np.ones(len(df), dtype=bool)
    for k, v in cond.items():
        mask &= (df[k] == v).to_numpy()
    return df[mask].groupby("qid")[value].first()


def paired_difference(df, cond_a, cond_b, value="correct", n_boot=N_BOOT, seed=SEED):
    """Mean of cond_a minus cond_b on the queries both share, with a 95% bootstrap interval.

    cond_a and cond_b are dicts of column -> value, for example {"N": 20, "c": 4}.
    """
    a, b = _pick(df, cond_a, value), _pick(df, cond_b, value)
    shared = a.index.intersection(b.index)
    diff = (a[shared].astype(float) - b[shared].astype(float)).to_numpy()
    rng = np.random.default_rng(seed)
    boot = np.array([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(n_boot)])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"diff": diff.mean(), "ci_lo": lo, "ci_hi": hi, "n": len(diff)}


def mcnemar_exact(a, b):
    """Exact two-sided McNemar test on paired booleans. Returns (only_a, only_b, p)."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    n10, n01 = int((a & ~b).sum()), int((~a & b).sum())
    n = n10 + n01
    if n == 0:
        return n10, n01, 1.0
    p = min(1.0, 2 * sum(comb(n, i) for i in range(min(n10, n01) + 1)) / 2 ** n)
    return n10, n01, p


# ---------- H1 regression ----------

H1_METHODS = ("full_list", "retrieve_select")


def h1_formula(d):
    """correct ~ log2(N) x C(c) x C(method), dropping a factor that has only one level in `d`."""
    terms = ["log2N"]
    if d["c"].nunique() > 1:
        terms.append("C(c)")
    if d["method"].nunique() > 1:
        terms.append("C(method, Treatment('full_list'))")
    return "correct ~ " + " * ".join(terms)


def boundary_cells(d):
    """(method, N, c) cells where every query was right or every query was wrong."""
    acc = d.groupby(["method", "N", "c"])["correct"].mean()
    return [(m, int(n), int(c), float(v)) for (m, n, c), v in acc.items() if v in (0.0, 1.0)]


def coef_table(fit):
    ci = fit.conf_int()
    return pd.DataFrame({"coef": fit.params, "se": fit.bse, "p": fit.pvalues,
                         "ci_lo": ci[0], "ci_hi": ci[1]}).rename_axis("term").reset_index()


def average_marginal_effects(fit, d, logistic):
    """Average marginal effects on the probability scale, with delta-method SEs from the fit's (clustered) covariance.

    log2N: the average derivative of P(correct) with respect to log2(N), i.e. per doubling of N.
    c and method: the average change in P(correct) when every row is set to that level instead of the
    baseline (c = lowest level, method = full_list), holding everything else as observed.
    """
    from patsy import build_design_matrices
    from scipy.special import expit

    info = fit.model.data.model_spec  # patsy DesignInfo of the fitted formula (statsmodels 0.15)
    beta = fit.params.to_numpy()
    cov = fit.cov_params().to_numpy()

    def design(**changes):
        return build_design_matrices([info], d.assign(**changes), return_type="matrix")[0]

    def prob(X):
        eta = np.asarray(X) @ beta
        p = expit(eta) if logistic else eta
        return p, (p * (1 - p) if logistic else np.ones_like(p))

    def effect(X1, X0, scale=1.0):
        p1, g1 = prob(X1)
        p0, g0 = prob(X0)
        ame = (p1 - p0).mean() / scale
        grad = ((g1[:, None] * np.asarray(X1)) - (g0[:, None] * np.asarray(X0))).mean(axis=0) / scale
        return ame, float(np.sqrt(grad @ cov @ grad))

    h = 1e-4
    rows = [("log2N (per doubling of N)",
             *effect(design(log2N=d["log2N"] + h), design(log2N=d["log2N"] - h), 2 * h))]
    levels = sorted(d["c"].unique())
    for c in levels[1:]:
        rows.append((f"c = {c} vs {levels[0]}", *effect(design(c=c), design(c=levels[0]))))
    if d["method"].nunique() > 1:
        rows.append(("retrieve_select vs full_list",
                     *effect(design(method="retrieve_select"), design(method="full_list"))))
    out = pd.DataFrame(rows, columns=["effect", "ame", "se"])
    out["ci_lo"], out["ci_hi"] = out["ame"] - 1.96 * out["se"], out["ame"] + 1.96 * out["se"]
    return out


def h1_regression(df, max_abs_coef, max_se):
    """The H1 model for one model's rows: a logistic fit and a linear probability fit, both clustered by query.

    The primary fit is logistic (binomial GLM). It counts as separated, and the primary falls back to
    the linear probability model (OLS), if statsmodels reports perfect separation, the fit does not
    converge, a coefficient exceeds max_abs_coef in absolute value, or a standard error exceeds max_se
    (the rule in configs/preregistered.yaml, `analysis`). The linear model is fitted for every model
    as a common-scale robustness check. Average marginal effects are reported for both fits.
    """
    import warnings

    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    d = df[df["method"].isin(H1_METHODS)].copy()
    d["log2N"] = np.log2(d["N"].astype(float))
    d["correct"] = d["correct"].astype(float)
    formula = h1_formula(d)
    cluster = {"groups": pd.factorize(d["qid"])[0]}
    reasons, logit = [], None
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            logit = smf.glm(formula, d, family=sm.families.Binomial()).fit(cov_type="cluster", cov_kwds=cluster)
        if any("separation" in str(w.message).lower() for w in caught):
            reasons.append("statsmodels reported perfect separation")
        if not getattr(logit, "converged", True):
            reasons.append("the logistic fit did not converge")
        if not np.isfinite(logit.params).all() or np.abs(logit.params).max() > max_abs_coef:
            reasons.append(f"a coefficient exceeds {max_abs_coef:g} in absolute value")
        if not np.isfinite(logit.bse).all() or logit.bse.max() > max_se:
            reasons.append(f"a standard error exceeds {max_se:g}")
    except Exception as err:  # PerfectSeparationError and numerical failures
        reasons.append(f"the logistic fit failed ({type(err).__name__})")
    lpm = smf.ols(formula, d).fit(cov_type="cluster", cov_kwds=cluster)
    fits = {"lpm": {"table": coef_table(lpm), "ame": average_marginal_effects(lpm, d, logistic=False)}}
    if not reasons:
        fits["logit"] = {"table": coef_table(logit), "ame": average_marginal_effects(logit, d, logistic=True)}
    return {"primary": "lpm" if reasons else "logit", "fell_back": bool(reasons), "separation": reasons,
            "formula": formula, "n": len(d), "clusters": d["qid"].nunique(),
            "boundary_cells": boundary_cells(d), "fits": fits}
