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


class _Effects:
    """Predicted-probability contrasts from one fit, with delta-method gradients for joint standard errors."""

    def __init__(self, fit, d, logistic):
        from patsy import build_design_matrices
        from scipy.special import expit

        self._build, self._expit = build_design_matrices, expit
        self.info = fit.model.data.model_spec  # patsy DesignInfo of the fitted formula (statsmodels 0.15)
        self.beta = fit.params.to_numpy()
        self.cov = fit.cov_params().to_numpy()
        self.d, self.logistic = d, logistic

    def _prob(self, rows, changes):
        X = np.asarray(self._build([self.info], rows.assign(**changes), return_type="matrix")[0])
        eta = X @ self.beta
        p = self._expit(eta) if self.logistic else eta
        return p, (p * (1 - p) if self.logistic else np.ones_like(p))[:, None] * X

    def contrast(self, rows, set1, set0, scale=1.0):
        """(mean of P(set1) - P(set0) over `rows`) / scale, and its gradient in the coefficients."""
        p1, g1 = self._prob(rows, set1)
        p0, g0 = self._prob(rows, set0)
        return (p1 - p0).mean() / scale, (g1 - g0).mean(axis=0) / scale

    def se(self, grad):
        return float(np.sqrt(grad @ self.cov @ grad))


def average_marginal_effects(fit, d, logistic):
    """Average marginal effects on the probability scale, per method and pooled, with delta-method SEs.

    Each effect is averaged over every row of `d`, with `method` set to full_list for every row
    (the H1 headline), then to retrieve_select (supports H2), and left as observed ("pooled").
    log2N: the average derivative of P(correct) with respect to log2(N), i.e. per doubling of N.
    c: the average change when every row is set to that c instead of the lowest c.
    retrieve_select vs full_list: pooled only. Standard errors use the fit's (clustered) covariance.
    """
    e = _Effects(fit, d, logistic)
    h = 1e-4
    levels = sorted(d["c"].unique())
    methods = [m for m in ("full_list", "retrieve_select") if m in set(d["method"])]
    rows = []
    for label, base in [(m, {"method": m}) for m in methods] + [("pooled", {})]:
        if label == "pooled" and len(methods) == 1:
            continue  # with one method, pooled is the same numbers again
        ame, g = e.contrast(d, {**base, "log2N": d["log2N"] + h}, {**base, "log2N": d["log2N"] - h}, 2 * h)
        rows.append(("log2N (per doubling of N)", label, ame, e.se(g)))
        for c in levels[1:]:
            ame, g = e.contrast(d, {**base, "c": c}, {**base, "c": levels[0]})
            rows.append((f"c = {c} vs {levels[0]}", label, ame, e.se(g)))
    if len(methods) > 1:
        ame, g = e.contrast(d, {"method": "retrieve_select"}, {"method": "full_list"})
        rows.append(("retrieve_select vs full_list", "pooled", ame, e.se(g)))
    out = pd.DataFrame(rows, columns=["effect", "method", "ame", "se"])
    out["ci_lo"], out["ci_hi"] = out["ame"] - 1.96 * out["se"], out["ame"] + 1.96 * out["se"]
    return out


H1_CONTRAST_MISSING = "H1 contrast needs N = 20; not available in this data"


def h1_contrast(fit, d, logistic):
    """The pre-registered H1 contrast on full list, with joint delta-method SEs.

    Headline (needs N = 20 and 150):
      count_20_150: every full-list row predicted at N = 150 minus at N = 20, with c set to 0 for
        every row (H1's "dissimilar tools"), averaged;
      confusability_c4: the c = 4 vs 0 average marginal effect on full list (every row set to
        full_list, averaged over N, i.e. at a fixed list size);
      difference: count minus confusability; positive means c = 4 costs more than growing the list
        from 20 to 150, as H1 predicts (both effects are usually negative).
    Secondary: count_5_150 (as count_20_150 but from N = 5; needs N = 5 and 150) and per_doubling
    (the log2(N) derivative on full list at c = 0).
    Returns (dict of whatever the data supports, note). The note explains a missing headline; no
    quantity is ever extrapolated to an N the data doesn't contain.
    """
    fl = d[d["method"] == "full_list"]
    if fl.empty:
        return None, "H1 contrast needs full-list rows; not available in this data"
    if not {0, 4} <= set(d["c"].astype(int)):
        return None, "H1 contrast needs c = 0 and c = 4; not available in this data"
    ns = set(fl["N"].astype(int))
    e = _Effects(fit, d, logistic)
    log2 = {n: np.log2(float(n)) for n in (5, 20, 150)}
    parts, note = [], None
    if {20, 150} <= ns:
        count, g_count = e.contrast(fl, {"log2N": log2[150], "c": 0}, {"log2N": log2[20], "c": 0})
        conf, g_conf = e.contrast(d, {"method": "full_list", "c": 4}, {"method": "full_list", "c": 0})
        parts += [("count_20_150", count, g_count), ("confusability_c4", conf, g_conf),
                  ("difference", count - conf, g_count - g_conf)]
    else:
        note = H1_CONTRAST_MISSING if 20 not in ns else "H1 contrast needs N = 150; not available in this data"
    if {5, 150} <= ns:
        parts.append(("count_5_150", *e.contrast(fl, {"log2N": log2[150], "c": 0}, {"log2N": log2[5], "c": 0})))
    h = 1e-4
    parts.append(("per_doubling", *e.contrast(fl, {"log2N": fl["log2N"] + h, "c": 0},
                                               {"log2N": fl["log2N"] - h, "c": 0}, 2 * h)))
    out = {}
    for name, value, grad in parts:
        se = e.se(grad)
        out[name] = {"ame": value, "se": se, "ci_lo": value - 1.96 * se, "ci_hi": value + 1.96 * se}
    return out, note


def h1_data(df):
    """The H1 rows (full list and retrieve-then-select) with log2N and a float `correct`."""
    d = df[df["method"].isin(H1_METHODS)].copy()
    d["log2N"] = np.log2(d["N"].astype(float))
    d["correct"] = d["correct"].astype(float)
    return d


def fit_with_rule(formula, d, max_abs_coef, max_se):
    """A logistic and a linear probability fit of `formula`, both clustered by query, plus the separation check.

    Returns (logit fit or None, lpm fit, reasons). `reasons` lists why the logistic fit counts as
    separated under the pre-registered rule (configs/preregistered.yaml, `analysis.separation_rule`);
    when it is non-empty the primary is the linear model and the logistic fit is not reported.
    """
    import warnings

    import statsmodels.api as sm
    import statsmodels.formula.api as smf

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
    return (None if reasons else logit), lpm, reasons


def h1_regression(df, max_abs_coef, max_se):
    """The H1 model for one model's rows: a logistic fit and a linear probability fit, both clustered by query.

    The primary fit is logistic (binomial GLM). It counts as separated, and the primary falls back to
    the linear probability model (OLS), if statsmodels reports perfect separation, the fit does not
    converge, a coefficient exceeds max_abs_coef in absolute value, or a standard error exceeds max_se
    (the rule in configs/preregistered.yaml, `analysis`). The linear model is fitted for every model
    as a common-scale robustness check. Average marginal effects are reported for both fits.
    Each entry of `fits` also keeps the fitted model (`fit`), for analyses that build on it (covariate refits, H2 to H5).
    """
    d = h1_data(df)
    formula = h1_formula(d)
    logit, lpm, reasons = fit_with_rule(formula, d, max_abs_coef, max_se)
    candidates = {"lpm": (lpm, False)} | ({} if reasons else {"logit": (logit, True)})
    fits = {}
    for name, (fit, logistic) in candidates.items():
        contrast, note = h1_contrast(fit, d, logistic)
        fits[name] = {"table": coef_table(fit), "ame": average_marginal_effects(fit, d, logistic),
                      "contrast": contrast, "contrast_note": note, "fit": fit, "logistic": logistic}
    return {"primary": "lpm" if reasons else "logit", "fell_back": bool(reasons), "separation": reasons,
            "formula": formula, "n": len(d), "clusters": d["qid"].nunique(),
            "boundary_cells": boundary_cells(d), "fits": fits, "data": d}


# ---------- H2 (exploratory) ----------
# The pre-registered H2 analysis is in src/task30.py (05_analyze.py --h2-prereg). These tables describe
# the same quantities (retrieval misses vs selection errors, oracle vs retrieve-then-select) so they
# can be looked at early; they are labelled exploratory.

H2_COLUMNS = ["model", "N", "c", "n", "rts_acc", "recall_at_k", "rts_errors", "retrieval_misses",
              "selection_errors", "selection_share", "n_paired", "oracle_acc", "oracle_minus_rts",
              "ci_lo", "ci_hi", "only_oracle", "only_rts", "mcnemar_p"]


def h2_split(d, n_boot=N_BOOT, seed=SEED):
    """Per model, N, and c: retrieve-then-select errors split by whether the gold tool was in the shortlist.

    A retrieval miss is a wrong answer with recall_at_k = 0 (gold not shortlisted); a selection error
    is a wrong answer with recall_at_k = 1. Where the oracle shortlist ran for the same model, N, and c,
    the row also has oracle minus retrieve-then-select accuracy on the shared queries, with a paired
    bootstrap interval over queries and an exact McNemar test (only_oracle / only_rts count the
    discordant queries). Models without oracle runs get NaN in those columns.
    """
    rows = []
    oracle = d[d["method"] == "oracle"]
    for (model, N, c), g in d[d["method"] == "retrieve_select"].groupby(["model", "N", "c"]):
        r = g.drop_duplicates("qid").set_index("qid")
        hit = r["recall_at_k"].astype(float) == 1
        wrong = ~r["correct"].astype(bool)
        row = {"model": model, "N": N, "c": c, "n": len(r), "rts_acc": float(1 - wrong.mean()),
               "recall_at_k": float(hit.mean()), "rts_errors": int(wrong.sum()),
               "retrieval_misses": int((wrong & ~hit).sum()), "selection_errors": int((wrong & hit).sum())}
        row["selection_share"] = row["selection_errors"] / row["rts_errors"] if row["rts_errors"] else np.nan
        o = oracle[(oracle["model"] == model) & (oracle["N"] == N) & (oracle["c"] == c)]
        o = o.drop_duplicates("qid").set_index("qid")
        shared = r.index.intersection(o.index)
        if len(shared):
            pair = pd.concat([o.loc[shared, ["method", "correct"]], r.loc[shared, ["method", "correct"]]]).reset_index()
            diff = paired_difference(pair, {"method": "oracle"}, {"method": "retrieve_select"}, n_boot=n_boot, seed=seed)
            only_o, only_r, p = mcnemar_exact(o.loc[shared, "correct"].astype(bool), r.loc[shared, "correct"].astype(bool))
            row.update(n_paired=len(shared), oracle_acc=float(o.loc[shared, "correct"].mean()),
                       oracle_minus_rts=diff["diff"], ci_lo=diff["ci_lo"], ci_hi=diff["ci_hi"],
                       only_oracle=only_o, only_rts=only_r, mcnemar_p=p)
        else:
            row.update(n_paired=0, oracle_acc=np.nan, oracle_minus_rts=np.nan, ci_lo=np.nan, ci_hi=np.nan,
                       only_oracle=np.nan, only_rts=np.nan, mcnemar_p=np.nan)
        rows.append(row)
    out = pd.DataFrame(rows, columns=H2_COLUMNS)
    return out.astype({"only_oracle": "Int64", "only_rts": "Int64"})  # counts stay integers next to NaN


def h2_by_c(split, k=5):
    """The error split summed over N per model and c, for N above k only.

    At N <= k the shortlist is the whole list, so retrieval cannot miss and every error is a
    selection error by construction; those cells would inflate the selection share.
    """
    t = split[split["N"] > k].groupby(["model", "c"], as_index=False)[
        ["rts_errors", "retrieval_misses", "selection_errors"]].sum()
    t["selection_share"] = t["selection_errors"] / t["rts_errors"].where(t["rts_errors"] > 0)
    return t
