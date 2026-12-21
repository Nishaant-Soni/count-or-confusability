"""Part A of the pre-registered analysis: covariates, joint SEs across models, H2 to H5 helpers (src/task30.py)."""

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.special import expit

from src.stats import h1_regression
from src.task30 import (ablation_rows, cells, cluster_influence, covariate_refit, did_contrastive_examples,
                        example_requests, h3_table, hallucinations_in_padding, holm, joint_difference,
                        leakage_table, paired, penalty_by_variant, query_covariates, recall_by_n)

RULES = {"max_abs_coef": 10.0, "max_se": 50.0}


def _rows(n_q=80, seed=0, models=("m",), cs=(0, 4), methods=("full_list", "retrieve_select"), slope=-0.35):
    rng = np.random.default_rng(seed)
    rows = []
    for q in range(n_q):
        a = rng.normal(0, 0.8)
        for model in models:
            for method in methods:
                for N in (5, 20, 50, 150):
                    for c in cs:
                        p = expit(2.2 + a + slope * np.log2(N) - 0.5 * (c == 4) - 0.3 * (c == 1))
                        rows.append({"qid": f"q{q:03d}", "model": model, "method": method, "N": N, "c": c,
                                     "correct": float(rng.random() < p)})
    return pd.DataFrame(rows)


def test_holm_matches_hand_computed_values_and_keeps_nan():
    out = holm([0.01, 0.04, np.nan, 0.03])
    assert np.allclose(out[[0, 1, 3]], [0.03, 0.06, 0.06]) and np.isnan(out[2])


def test_query_covariates_on_toy_embeddings():
    tools = ["g", "n1", "n2", "n3", "n4", "far"]
    emb = np.eye(6)
    q = np.zeros((1, 6))
    q[0, 0], q[0, 2] = 0.8, 0.6  # closest to the gold, then to its second neighbor
    neighbors = {"g": ["n1", "n2", "n3", "n4", "far"]}
    sims = np.full((6, 6), 0.5)
    sims[0, 1:5] = [0.9, 0.8, 0.7, 0.6]
    out = query_covariates(pd.DataFrame({"qid": ["a"], "tool": ["g"]}), tools, neighbors, q, ["a"], emb, sims)
    r = out.iloc[0]
    assert r.query_margin_4 == pytest.approx(0.8 - 0.6)
    assert r.query_margin_1 == pytest.approx(0.8 - 0.0)  # top-1 neighbor n1 is orthogonal to the query
    assert r.gold_neighbor_sim == pytest.approx(0.75)


@pytest.mark.parametrize("logistic", [True, False])
def test_cluster_influence_reproduces_the_fits_clustered_covariance(logistic):
    d = _rows(n_q=60, methods=("full_list",))
    d["log2N"] = np.log2(d["N"])
    groups = pd.factorize(d["qid"])[0]
    model = smf.glm("correct ~ log2N * C(c)", d, family=sm.families.Binomial()) if logistic else smf.ols("correct ~ log2N * C(c)", d)
    fit = model.fit(cov_type="cluster", cov_kwds={"groups": groups})
    _, S = cluster_influence(fit, logistic, d["qid"].to_numpy())
    assert np.allclose(S.T @ S, fit.cov_params().to_numpy(), rtol=1e-4, atol=1e-8)


def test_joint_difference_of_an_effect_with_itself_is_zero_and_disjoint_clusters_add():
    infl = pd.Series([0.1, -0.2, 0.05], index=["a", "b", "c"])
    assert joint_difference((0.3, infl), (0.3, infl)) == (0.0, 0.0)
    other = pd.Series([0.3, 0.1], index=["x", "y"])
    diff, se = joint_difference((0.3, infl), (0.1, other))
    assert diff == pytest.approx(0.2) and se == pytest.approx(np.sqrt((infl ** 2).sum() + (other ** 2).sum()))


def test_h3_matches_the_h1_fits_and_identical_models_differ_by_zero():
    d = _rows(models=("nano", "super"))
    d.loc[d["model"] == "super", "correct"] = d.loc[d["model"] == "nano", "correct"].to_numpy()  # same answers
    results = {m: h1_regression(g, **RULES) for m, g in d.groupby("model")}
    per, pairs = h3_table(results, sizes=("nano", "super"))
    k = results["nano"]["fits"]["logit"]["contrast"]["per_doubling"]
    nano = per.set_index("model").loc["nano"]
    assert nano["per_doubling_c0"] == pytest.approx(k["ame"]) and nano["per_doubling_c0_se"] == pytest.approx(k["se"], rel=1e-3)
    assert np.allclose(pairs["smaller_minus_larger"], 0) and np.allclose(pairs["se"], 0)


def test_a_steeper_model_shows_a_negative_per_doubling_difference():
    a, b = _rows(models=("nano",), slope=-0.6, seed=1), _rows(models=("super",), slope=-0.15, seed=1)
    results = {m: h1_regression(g, **RULES) for m, g in pd.concat([a, b]).groupby("model")}
    _, pairs = h3_table(results, sizes=("nano", "super"))
    p = pairs.set_index("quantity").loc["per_doubling_c0"]
    assert p["ci_hi"] < 0


def test_covariate_refit_finds_a_larger_c4_penalty_at_small_margins():
    rng = np.random.default_rng(3)
    margin = {f"q{q:03d}": rng.uniform(-0.1, 0.25) for q in range(150)}
    rows = []
    for qid, m in margin.items():
        for N in (5, 20, 150):
            for c in (0, 4):
                p = expit(2.0 - 0.3 * np.log2(N) + (c == 4) * (-1.5 + 8 * m))
                rows.append({"qid": qid, "model": "m", "method": "full_list", "N": N, "c": c,
                             "correct": float(rng.random() < p), "query_margin_4": m})
    r = covariate_refit(pd.DataFrame(rows), "query_margin_4", {"max_abs_coef": 100.0, "max_se": 50.0})
    term = r["terms"].set_index("term").loc["C(c)[T.4]:query_margin_4"]
    gap = r["effects"].set_index("at").loc["q25 minus q75"]
    assert r["fit"] == "logit" and term["coef"] > 0 and gap["ci_hi"] < 0  # penalty more negative at q25


def test_penalty_by_variant_and_did_on_a_toy_design():
    rows = []
    for q in range(40):
        for desc in ("original", "contrastive", "examples"):
            for N in (20, 100):
                for c in (0, 4):
                    correct = 1.0
                    if c == 4 and desc != "contrastive" and q < 10:
                        correct = 0.0  # 10 of 40 queries fail at c = 4, except with contrastive descriptions
                    rows.append({"qid": f"q{q}", "desc": desc, "N": N, "c": c, "correct": correct,
                                 "stratum": "low" if q < 20 else "high"})
    d = pd.DataFrame(rows)
    pen = penalty_by_variant(d, ("t",)).set_index(["desc", "N"])
    assert pen.loc[("original", 20), "penalty"] == pytest.approx(-0.25)
    assert pen.loc[("contrastive", 20), "minus_original"] == pytest.approx(0.25)
    did = did_contrastive_examples(d, ("t",)).set_index(["stratum", "N"])
    assert did.loc[("all", "pooled"), "did"] == pytest.approx(0.25)
    assert did.loc[("low", "pooled"), "did"] == pytest.approx(0.5) and did.loc[("high", "pooled"), "did"] == 0


def test_cells_seeds_each_group_so_adding_a_group_leaves_others_unchanged():
    d = _rows(models=("a",), methods=("full_list",))
    alone = cells(d, ["model", "N", "c"], ("t",))
    both = cells(pd.concat([d, d.assign(model="b", correct=1 - d["correct"])]), ["model", "N", "c"], ("t",))
    pd.testing.assert_frame_equal(alone, both[both["model"] == "a"].reset_index(drop=True))


def test_paired_counts_discordant_queries():
    d = pd.DataFrame({"qid": ["a", "b", "c", "a", "b", "c"], "cond": ["x"] * 3 + ["y"] * 3,
                      "correct": [1.0, 1.0, 0.0, 0.0, 1.0, 0.0]})
    p = paired(d, {"cond": "x"}, {"cond": "y"}, ("t",))
    assert (p["only_a"], p["only_b"], p["n"]) == (1, 0, 3) and p["diff"] == pytest.approx(1 / 3)


def test_recall_by_n_refuses_models_that_disagree():
    d = pd.DataFrame({"qid": ["a", "a"], "model": ["m1", "m2"], "method": "retrieve_select", "N": 50, "c": 0, "k": 5,
                      "recall_at_k": [1.0, 0.0]})
    with pytest.raises(ValueError):
        recall_by_n(d, ("t",))


def test_example_requests_and_leakage_checks():
    desc = 'Plays chess. Example requests: "Start a chess game"; "Who is winning?"'
    assert example_requests(desc) == ["Start a chess game", "Who is winning?"]
    queries = pd.DataFrame({"qid": ["q1", "q2"], "query": ["start a  CHESS game", "Teach me chess openings"],
                            "tool": ["other", "chess"]})
    t = leakage_table({"chess": desc}, queries, lambda a, b: len(set(a.lower().split()) & set(b.lower().split())))
    r = t.iloc[0]
    assert r.exact_matches == 1 and r.n_queries == 1 and r.max_word_overlap == 1 and np.isnan(r.max_bge_sim)


def test_hallucinations_in_padding_matches_whole_names_only():
    padded = pd.DataFrame({"qid": ["a", "b", "c"], "c": [0, 0, 4], "gold": ["g"] * 3,
                           "pred": ["WeatherBot", "Chess", "x"], "outcome": ["hallucinated", "hallucinated", "correct"],
                           "pad_pids": [["p1"], ["p2"], ["p1"]]})
    out = hallucinations_in_padding(padded, {"p1": "The weatherbot app was popular.", "p2": "Chessboard history."})
    assert list(out["in_padding"]) == [True, False]


def test_ablation_rows_reads_reused_cells_and_reports_gaps():
    from pathlib import Path

    import yaml

    root = Path(__file__).resolve().parents[1]
    cfgs = yaml.safe_load(open(root / "configs" / "experiments.yaml"))
    from src.methods import load_queries

    qids = [q["qid"] for q in load_queries(root / "data" / "processed", "test", 200)]
    main = pd.DataFrame([{"exp": "main_full_qwen", "qid": q, "model": "qwen", "method": "full_list", "N": N, "c": c,
                          "k": "-", "retriever": "-", "desc": "original", "filler_seed": 0, "padded": False}
                         for q in qids for N in (20, 50, 100) for c in (0, 4)])
    own = main.iloc[:0].assign(exp=[])
    rows, reused, missing = ablation_rows(pd.concat([main, own]), "abl_desc", cfgs, root / "data" / "processed")
    assert (reused, missing, len(rows)) == (800, 0, 800) and set(rows["N"]) == {20, 100}
    _, _, missing = ablation_rows(main.iloc[1:], "abl_desc", cfgs, root / "data" / "processed")
    assert missing == 1


def test_standardizing_the_covariate_leaves_the_logistic_gap_unchanged():
    rng = np.random.default_rng(4)
    rows = []
    for q in range(120):
        m = rng.uniform(-0.1, 0.25)
        for N in (5, 20, 150):
            for c in (0, 4):
                p = expit(0.5 + 20 * m - 0.3 * np.log2(N) + (c == 4) * (-1.5 + 8 * m))  # raw coef > 10
                rows.append({"qid": f"q{q}", "model": "m", "method": "full_list", "N": N, "c": c,
                             "correct": float(rng.random() < p), "query_margin_4": m})
    d = pd.DataFrame(rows)
    per_q = d.drop_duplicates("qid")["query_margin_4"]
    z = d.assign(query_margin_4=(d["query_margin_4"] - per_q.mean()) / per_q.std())
    loose = {"max_abs_coef": 1e6, "max_se": 1e6}
    raw, std = covariate_refit(d, "query_margin_4", loose), covariate_refit(z, "query_margin_4", loose)
    gap = lambda r: r["effects"].set_index("at").loc["q25 minus q75", ["ame", "se"]].to_numpy(float)
    assert np.allclose(gap(raw), gap(std), rtol=1e-5)
    strict_raw = covariate_refit(d, "query_margin_4", RULES)
    assert strict_raw["fit"] == "lpm" and covariate_refit(z, "query_margin_4", RULES)["fit"] == "logit"


def test_leakage_exact_matches_use_the_full_query_list_when_given():
    desc = 'Plays chess. Example requests: "Start a chess game"; "Who is winning?"'
    study = pd.DataFrame({"qid": ["q1"], "query": ["Teach me chess openings"], "tool": ["chess"]})
    t = leakage_table({"chess": desc}, study, lambda a, b: 0.0, match_queries=["who is  WINNING?", "other"])
    assert t.iloc[0].exact_matches == 1 and t.iloc[0].exact_matches_study == 0


def _analyze_module():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "05_analyze.py"
    spec = importlib.util.spec_from_file_location("analyze_05", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_write_names_full_set_copies_skips_set_independent_tables_and_snaps_zeros(tmp_path, monkeypatch):
    a = _analyze_module()
    t = pd.DataFrame({"x": [-1e-6, 0.25, -0.5]})
    a._write(t, "tab.csv", tmp_path)
    assert pd.read_csv(tmp_path / "tab.csv")["x"].tolist() == [0.0, 0.25, -0.5]
    assert "-0.0000" not in (tmp_path / "tab.csv").read_text()
    monkeypatch.setitem(a._SET, "full", True)
    a._write(t, "tab.csv", tmp_path)
    assert a._write(t, "h4_leakage.csv", tmp_path) is None
    assert sorted(p.name for p in tmp_path.iterdir()) == ["tab.csv", "tab_full.csv"]


def test_paired_tests_cover_the_main_figure_and_holm_over_the_whole_table(tmp_path, monkeypatch):
    a = _analyze_module()
    d = _rows(n_q=40, models=("m1", "m2"), cs=(0, 1, 4))
    monkeypatch.setattr(a, "_main_set", lambda df, exps_given: (d, "synthetic"))
    a.paired_tests_analysis(d, out_dir=tmp_path)
    t = pd.read_csv(tmp_path / "paired_tests.csv")
    # per model: 4 N x 2 c-contrasts on full list, plus 4 N x 3 c method contrasts
    assert len(t) == 2 * (4 * 2 + 4 * 3)
    assert np.allclose(t["mcnemar_p_holm"], holm(t["mcnemar_p"].to_numpy()), atol=1e-4)
    assert (t["n"] == 40).all()


def test_stratum_cut_reproduces_the_stored_strata_and_variant_strata_use_it():
    import json
    from pathlib import Path

    from src.data import overlap
    from src.task30 import STRATUM_CUT, stratum_of, variant_strata

    root = Path(__file__).resolve().parents[1] / "data" / "processed"
    rows = [json.loads(line) for s in ("dev", "test") for line in open(root / f"queries_{s}.jsonl")]
    assert all(stratum_of(r["overlap"]) == r["stratum"] for r in rows)
    q = pd.DataFrame({"qid": ["a", "b", "c"], "query": ["book a flight", "book a flight", "x"], "tool": ["T", "U", "T"]})
    desc = {"T": "book flights and hotels", "U": "book a flight now"}  # Jaccard 1/4 and 2/3 -> high; "x" -> low
    assert STRATUM_CUT == pytest.approx(1 / 12)
    assert variant_strata(q, desc, overlap) == {"a": "high", "b": "high", "c": "low"}
    assert stratum_of(1 / 12) == "mid" and stratum_of(0.09) == "high"
