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
