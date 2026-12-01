"""The H1 regression (src/stats.py) and the headline and dedupe helpers in 05_analyze.py."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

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


def ame(r, effect, fit="logit", method="pooled"):
    return r["fits"][fit]["ame"].set_index(["effect", "method"]).loc[(effect, method)]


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


def fake_test_rows(df, n_queries=3):
    """dev_check rows relabelled onto test-split qids, standing in for main-run results."""
    test_qids = [q for q, s in analyze.query_splits().items() if s == "test"][:n_queries]
    dev_qids = sorted(df[df["exp"] == "dev_check"]["qid"].unique())[:n_queries]
    rows = df[(df["exp"] == "dev_check") & df["qid"].isin(dev_qids)].copy()
    rows["qid"] = rows["qid"].map(dict(zip(dev_qids, test_qids)))
    return rows.assign(exp="main_full_qwen")


def test_fresh_runs_are_left_out_so_differing_repeats_dont_crash():
    df = analyze.load_results(["pilot", "dev_check"])
    rep = df[df["exp"] == "dev_check"].head(5).copy()
    rep["exp"] = "repeat_check"
    rep["outcome"] = rep["outcome"].map(lambda o: "wrong" if o == "correct" else "correct")   # a run-to-run difference
    rep["correct"] = (rep["outcome"] == "correct").astype(float)
    kept, notes = analyze.main_input(pd.concat([df, rep]), exps_given=True)
    assert "repeat_check" not in set(kept["exp"]) and any("repeat_check" in n for n in notes)
    analyze.dedupe_cells(kept)   # no longer exits on the differing repeat


def test_without_exp_only_test_split_rows_are_used():
    df = analyze.load_results(["pilot", "dev_check"])
    with pytest.raises(SystemExit, match="no test-split results yet"):
        analyze.main_input(df, exps_given=False)
    mixed = pd.concat([df, fake_test_rows(df)])
    kept, notes = analyze.main_input(mixed, exps_given=False)
    assert set(kept["exp"]) == {"main_full_qwen"}
    assert set(kept["qid"].map(analyze.query_splits())) == {"test"}
    assert any("pilot" in n and "dev_check" in n for n in notes)
    kept_all, _ = analyze.main_input(mixed, exps_given=True)   # --exp keeps what was asked for
    assert len(kept_all) == len(mixed)


def glm_for(r, d):
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    dd = d.assign(log2N=np.log2(d["N"]))
    return smf.glm(r["formula"], dd, family=sm.families.Binomial()).fit(), dd


def test_per_method_ames_set_method_for_every_row():
    d = synthetic()
    r = h1_regression(d)
    fit, dd = glm_for(r, d)
    for m in ("full_list", "retrieve_select"):
        direct = (fit.predict(dd.assign(method=m, c=4)) - fit.predict(dd.assign(method=m, c=0))).mean()
        assert abs(ame(r, "c = 4 vs 0", method=m)["ame"] - direct) < 1e-6
    methods = set(r["fits"]["logit"]["ame"]["method"])
    assert methods == {"full_list", "retrieve_select", "pooled"}
    # the pooled effect sits between the two per-method effects (rows are balanced across methods)
    lo, hi = sorted(ame(r, "c = 4 vs 0", method=m)["ame"] for m in ("full_list", "retrieve_select"))
    assert lo - 1e-9 <= ame(r, "c = 4 vs 0")["ame"] <= hi + 1e-9


def test_h1_contrast_matches_direct_predictions():
    d = synthetic()
    r = h1_regression(d)
    k = r["fits"]["logit"]["contrast"]
    fit, dd = glm_for(r, d)
    fl = dd[dd["method"] == "full_list"]

    def count(n0):  # every full-list row at c = 0 ("dissimilar tools"), N = 150 vs n0
        return (fit.predict(fl.assign(log2N=np.log2(150), c=0)) - fit.predict(fl.assign(log2N=np.log2(n0), c=0))).mean()

    assert abs(k["count_20_150"]["ame"] - count(20)) < 1e-6
    assert abs(k["count_5_150"]["ame"] - count(5)) < 1e-6
    averaged_over_c = (fit.predict(fl.assign(log2N=np.log2(150))) - fit.predict(fl.assign(log2N=np.log2(20)))).mean()
    assert abs(k["count_20_150"]["ame"] - averaged_over_c) > 1e-4   # c is really set to 0, not left as observed
    assert abs(k["confusability_c4"]["ame"] - ame(r, "c = 4 vs 0", method="full_list")["ame"]) < 1e-9
    assert abs(k["difference"]["ame"] - (k["count_20_150"]["ame"] - k["confusability_c4"]["ame"])) < 1e-12
    assert k["difference"]["ci_lo"] < k["difference"]["ame"] < k["difference"]["ci_hi"]
    assert all(k[q]["se"] > 0 for q in k)
    h = 1e-4
    direct_pd = (fit.predict(fl.assign(log2N=fl["log2N"] + h, c=0)) - fit.predict(fl.assign(log2N=fl["log2N"] - h, c=0))).mean() / (2 * h)
    assert abs(k["per_doubling"]["ame"] - direct_pd) < 1e-6


def test_h1_contrast_is_not_extrapolated_without_N_20():
    from src.stats import H1_CONTRAST_MISSING
    d = synthetic()
    r = h1_regression(d[d["N"].isin([5, 50, 150])])
    for fit in r["fits"].values():
        assert fit["contrast_note"] == H1_CONTRAST_MISSING
        assert {"count_20_150", "confusability_c4", "difference"}.isdisjoint(fit["contrast"])
        assert {"count_5_150", "per_doubling"} <= set(fit["contrast"])   # the secondary columns still report
    assert H1_CONTRAST_MISSING == "H1 contrast needs N = 20; not available in this data"


def test_without_exp_only_main_and_ladder_experiments_are_used():
    df = analyze.load_results(["pilot", "dev_check"])
    main = fake_test_rows(df)
    abl = main.assign(exp="abl_simdef")   # same cell keys as the main run, as an N = 50 ablation would have
    kept, notes = analyze.main_input(pd.concat([df, main, abl]), exps_given=False)
    assert set(kept["exp"]) == {"main_full_qwen"}
    assert any("abl_simdef" in n for n in notes)
    kept_all, _ = analyze.main_input(pd.concat([main, abl]), exps_given=True)
    assert set(kept_all["exp"]) == {"main_full_qwen", "abl_simdef"}


def test_main_on_dev_prints_the_missing_N20_message_and_writes_full_set_tables(tmp_path, monkeypatch, capsys):
    import sys
    monkeypatch.setattr(analyze, "SUMMARY", tmp_path)
    monkeypatch.setattr(sys, "argv", ["05_analyze.py", "--main", "--exp", "pilot", "dev_check"])
    analyze.main()
    out = capsys.readouterr().out
    assert "H1 contrast needs N = 20; not available in this data" in out
    assert "secondary (full list): count N 5->150 at c = 0" in out
    assert "a model fell back, so the linear-model AMEs are used for all models" in out
    for name in ("h1_ame_full.csv", "h1_regression_full.csv", "h1_ame.csv", "h1_regression.csv"):
        assert (tmp_path / name).exists(), name
    assert not (tmp_path / "main_figure_full.png").exists()


def test_main_writes_the_strict_accuracy_tables(tmp_path, monkeypatch, capsys):
    import sys
    monkeypatch.setattr(analyze, "SUMMARY", tmp_path)
    monkeypatch.setattr(sys, "argv", ["05_analyze.py", "--main", "--exp", "pilot", "dev_check"])
    analyze.main()
    out = capsys.readouterr().out
    assert "strict accuracy (secondary)" in out and "Lenient is the main number" in out
    cells = pd.read_csv(tmp_path / "main_cells_strict.csv")
    assert (cells["acc_strict"] <= cells["acc"] + 1e-12).all()
    json_only = cells[cells["bare"] == 0]  # with no bare replies, strict and lenient are the same
    assert np.allclose(json_only["acc_strict"], json_only["acc"])
    assert (cells[cells["model"] == "nano"]["bare"] > 0).any()  # dev_check: Nano's bare replies at N = 150
    assert (tmp_path / "h1_ame_strict.csv").exists()
    assert not (tmp_path / "h1_contrast_lenient_vs_strict.csv").exists()  # no N = 20 in dev data
