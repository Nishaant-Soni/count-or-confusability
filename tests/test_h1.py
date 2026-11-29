"""The H1 regression (src/stats.py) and the headline and dedupe helpers in 05_analyze.py."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from src.stats import h1_regression as _h1

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "05_analyze.py"
spec = importlib.util.spec_from_file_location("analyze", SCRIPT)
analyze = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analyze)
RULES = analyze.load_analysis_rules()


def h1_regression(d):
    return _h1(d, **RULES)


def synthetic(n_queries=200, perfect_cell=False, seed=0):
    """Rows for one model: accuracy falls with log2(N) and with c = 4, both methods, every query in every cell."""
    rng = np.random.default_rng(seed)
    rows = []
    for q in range(n_queries):
        skill = rng.normal(0, 0.5)  # a per-query effect, so rows of one query are correlated
        for method in ("full_list", "retrieve_select"):
            for N in (5, 20, 50, 150):
                for c in (0, 4):
                    p = 1 / (1 + np.exp(-(3.5 + skill - 0.4 * np.log2(N) - 0.8 * (c == 4))))
                    if perfect_cell and method == "retrieve_select" and N == 5 and c == 0:
                        p = 1.0
                    rows.append({"qid": f"q{q}", "method": method, "N": N, "c": c, "correct": float(rng.random() < p)})
    return pd.DataFrame(rows)


def coef(r, term, fit="logit"):
    return r["fits"][fit]["table"].set_index("term").loc[term, "coef"]


def ame(r, effect, fit="logit"):
    return r["fits"][fit]["ame"].set_index("effect").loc[effect]


def test_logistic_fit_recovers_the_effects():
    r = h1_regression(synthetic())
    assert r["primary"] == "logit" and not r["fell_back"] and r["separation"] == []
    assert r["clusters"] == 200 and r["n"] == 200 * 16
    assert -0.6 < coef(r, "log2N") < -0.2
    assert coef(r, "C(c)[T.4]") < 0


def test_a_perfect_cell_with_two_N_levels_falls_back_to_a_linear_probability_model():
    # With only N = 5 and 150, the interaction model has one parameter per cell, so a 100% cell
    # sends a logistic coefficient toward infinity, as in dev_check.
    d = synthetic(n_queries=40, perfect_cell=True, seed=1)
    d = d[d["N"].isin([5, 150])]
    r = h1_regression(d)
    assert r["primary"] == "lpm" and r["fell_back"] and r["separation"] and "logit" not in r["fits"]
    assert ("retrieve_select", 5, 0, 1.0) in r["boundary_cells"]
    assert np.isfinite(r["fits"]["lpm"]["table"][["coef", "se"]].to_numpy()).all()


def test_standard_errors_are_clustered_by_query():
    # Duplicating every row within its own query adds no information. Naive standard errors would
    # shrink by about sqrt(2); clustered ones stay essentially the same.
    d = synthetic()
    once = h1_regression(d)["fits"]["logit"]["table"].set_index("term")["se"]
    twice = h1_regression(pd.concat([d, d]))["fits"]["logit"]["table"].set_index("term")["se"]
    assert np.allclose(twice / once, 1, atol=0.02)


def test_one_method_or_one_c_drops_that_factor():
    d = synthetic(n_queries=50)
    r = h1_regression(d[(d["method"] == "full_list") & (d["c"] == 0)])
    assert r["formula"] == "correct ~ log2N"


def test_dedupe_keeps_one_row_per_cell_and_headline_drops_excluded_gold():
    df = analyze.load_results(["pilot", "dev_check"])
    deduped, dropped = analyze.dedupe_cells(df)
    assert len(df) == 1400 and dropped == 120 and len(deduped) == 1280   # pilot repeats 120 dev_check cells
    head = analyze.headline(deduped)
    assert set(deduped.qid) - set(head.qid) == {"q09939", "q11510", "q11623"}


def test_marginal_effects_match_a_direct_counterfactual_average():
    d = synthetic()
    r = h1_regression(d)
    assert r["primary"] == "logit" and set(r["fits"]) == {"logit", "lpm"}   # the linear model is always fitted
    # Recompute the c = 4 effect by hand from the fitted logistic model's predictions.
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    dd = d.assign(log2N=np.log2(d["N"]))
    fit = smf.glm(r["formula"], dd, family=sm.families.Binomial()).fit()
    direct = (fit.predict(dd.assign(c=4)) - fit.predict(dd.assign(c=0))).mean()
    assert abs(ame(r, "c = 4 vs 0")["ame"] - direct) < 1e-6
    assert ame(r, "c = 4 vs 0")["se"] > 0
    assert ame(r, "log2N (per doubling of N)")["ame"] < 0
    # the two fits agree on the probability scale to within a few points
    assert abs(ame(r, "c = 4 vs 0")["ame"] - ame(r, "c = 4 vs 0", "lpm")["ame"]) < 0.03


def test_thresholds_come_from_the_preregistered_config():
    assert RULES == {"max_abs_coef": 10.0, "max_se": 50.0}
    d = synthetic()
    assert h1_regression(d)["primary"] == "logit"
    assert _h1(d, max_abs_coef=0.01, max_se=50)["fell_back"]   # a stricter rule would trip on the same data
