"""Tests for the error-analysis tables (task 19): src/errors.py and 05_analyze.py --errors."""

import importlib.util
from pathlib import Path

import pandas as pd

from src.errors import classify_errors, error_tables, grouped_accuracy, pairs_table, position_table, source_table

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "05_analyze.py"
spec = importlib.util.spec_from_file_location("analyze", SCRIPT)
analyze = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analyze)

# Tools 0..29; gold "G" has neighbors ranked n1, n2, ..., and fillers come from rank > 20 (f1, f2, ...).
NAMES = ["G", *[f"n{i}" for i in range(1, 21)], *[f"f{i}" for i in range(1, 10)]]
IDX = {n: i for i, n in enumerate(NAMES)}
NEIGHBORS = {"G": [f"n{i}" for i in range(1, 21)] + [f"f{i}" for i in range(1, 10)]}


def row(qid, pred, outcome, c, shown, method="full_list", N=None, gold_pos=0, stratum="low", shortlist=None):
    return {"qid": qid, "model": "qwen", "method": method, "gold": "G", "pred": pred, "outcome": outcome,
            "c": c, "N": N or len(shown), "gold_pos": gold_pos, "stratum": stratum,
            "candidates": [IDX[t] for t in shown], "shortlist": [IDX[t] for t in shortlist] if shortlist else None,
            "correct": float(outcome == "correct")}


LIST_C4 = ["G", "n1", "n2", "n3", "n4", "f1", "f2", "f3", "f4", "f5"]  # N = 10 with c = 4


def test_wrong_answers_are_split_by_what_they_picked():
    df = pd.DataFrame([
        row("q1", "n3", "wrong", 4, LIST_C4),          # an inserted near neighbor
        row("q2", "f2", "wrong", 4, LIST_C4),          # a filler
        row("q3", "Made", "hallucinated", 4, LIST_C4),
        row("q4", None, "invalid", 4, LIST_C4),
        row("q5", "G", "correct", 4, LIST_C4),
    ])
    err = classify_errors(df, NEIGHBORS, NAMES).set_index("qid")
    assert list(err["source"]) == ["near_neighbor", "filler", "hallucinated", "invalid"]
    assert err.loc["q1", "pred_neighbor_rank"] == 3 and err.loc["q2", "pred_neighbor_rank"] == 22
    assert err.loc["q1", "chance_share"] == 4 / 9  # 4 near neighbors among 9 distractors
    assert not err["unexpected"].any() and "q5" not in err.index


def test_a_top20_pick_above_c_is_flagged_as_unexpected():
    lst = ["G", "n1", "n7", "f1", "f2"]  # n7 should never be in a c = 1 list
    err = classify_errors(pd.DataFrame([row("q1", "n7", "wrong", 1, lst)]), NEIGHBORS, NAMES)
    assert err["unexpected"].tolist() == [True] and err["source"].tolist() == ["filler"]


def test_chance_share_uses_the_shortlist_for_retrieval_methods():
    short = ["G", "n1", "f1", "f2", "f3"]  # 1 of the 4 inserted neighbors made the shortlist
    err = classify_errors(pd.DataFrame([row("q1", "f1", "wrong", 4, LIST_C4, method="retrieve_select",
                                            shortlist=short)]), NEIGHBORS, NAMES)
    assert err["chance_share"].tolist() == [1 / 4]


def test_source_table_counts_add_up():
    df = pd.DataFrame([row("q1", "n1", "wrong", 4, LIST_C4), row("q2", "f1", "wrong", 4, LIST_C4),
                       row("q3", "G", "correct", 4, LIST_C4), row("q4", "Made", "hallucinated", 4, LIST_C4)])
    t = source_table(df, classify_errors(df, NEIGHBORS, NAMES), ["model", "method", "c"]).iloc[0]
    assert (t["n_rows"], t["n_errors"], t["near_neighbor"], t["filler"], t["hallucinated"]) == (4, 3, 1, 1, 1)
    assert t["near_neighbor_share"] == 0.5  # of the listed picks; the hallucinated name is not one


def test_pairs_count_rows_queries_and_cells():
    df = pd.DataFrame([row("q1", "n1", "wrong", 4, LIST_C4, N=10), row("q1", "n1", "wrong", 4, LIST_C4, N=20),
                       row("q2", "n1", "wrong", 0, ["G", "n1", "f1"], N=3), row("q3", "f1", "wrong", 4, LIST_C4)])
    p = pairs_table(classify_errors(df, NEIGHBORS, NAMES), {"f1"})
    top = p.iloc[0]
    assert (top["pred"], top["n_errors"], top["n_queries"], top["cells"]) == ("n1", 3, 2, "N3 c0, N10 c4, N20 c4")
    assert abs(top["inserted_share"] - 2 / 3) < 1e-9  # at c = 0, n1 was not an inserted neighbor
    assert p.set_index("pred").loc["f1", "pred_is_excluded_tool"]


def test_accuracy_pools_rows_and_resamples_queries():
    df = pd.DataFrame([row("q1", "G", "correct", 0, LIST_C4), row("q1", "G", "correct", 0, LIST_C4),
                       row("q1", "f1", "wrong", 0, LIST_C4), row("q2", "f1", "wrong", 0, LIST_C4)])
    t = grouped_accuracy(df, ["model"]).iloc[0]
    assert t["acc"] == 0.5 and t["n_rows"] == 4 and t["n_queries"] == 2
    assert t["ci_lo"] <= t["acc"] <= t["ci_hi"]
    assert grouped_accuracy(df, ["model"]).equals(grouped_accuracy(df, ["model"]))  # seeded


def test_a_groups_interval_does_not_depend_on_other_groups():
    one = pd.DataFrame([row(f"q{i}", "G" if i % 3 else "f1", "correct" if i % 3 else "wrong", 0, LIST_C4)
                        for i in range(30)])
    other = one.assign(model="nano", outcome="wrong", correct=0.0)
    alone = grouped_accuracy(one, ["model"]).set_index("model").loc["qwen"]
    together = grouped_accuracy(pd.concat([other, one]), ["model"]).set_index("model").loc["qwen"]
    assert alone.equals(together)  # adding nano (sorted before qwen) leaves qwen's interval exactly as it was


def test_position_deciles_and_the_pooled_rows():
    rows = [row(f"q{p}", "G", "correct", 0, ["G"] * 20, N=20, gold_pos=p) for p in (0, 10, 19)]
    rows += [row("q9", "G", "correct", 0, ["G"] * 5, N=5, gold_pos=4)]
    t = position_table(pd.DataFrame(rows))
    assert set(t.loc[t["N"] == "20", "position_decile"]) == {0, 5, 9}
    assert set(t.loc[t["N"] == "5", "position_decile"]) == {8}
    assert set(t.loc[t["N"] == "20+", "position_decile"]) == {0, 5, 9}  # N = 5 is not pooled in


# ---------- on the committed main results ----------

def committed_rows():
    full, _, _ = analyze.main_sets(analyze.load_results(), exps_given=False)
    return full


def test_committed_results_have_no_unexpected_picks_and_counts_add_up():
    full = committed_rows()
    tables, unexpected = error_tables(full, __import__("json").load(open(analyze.PROCESSED / "neighbors.json")),
                                      list(analyze.load_tools()), analyze.load_excluded_gold(), n_boot=50)
    assert unexpected == 0
    assert tables["source"]["n_errors"].sum() == int((full["outcome"] != "correct").sum())
    assert tables["source"]["n_rows"].sum() == len(full)


def test_errors_writes_headline_and_full_tables(tmp_path):
    analyze.error_analysis(analyze.load_results(), out_dir=tmp_path)
    for name in ("pairs", "source", "source_pooled", "position", "stratum"):
        assert (tmp_path / f"errors_{name}.csv").exists() and (tmp_path / f"errors_{name}_full.csv").exists()
    head = pd.read_csv(tmp_path / "errors_source.csv")
    full = pd.read_csv(tmp_path / "errors_source_full.csv")
    excluded_rows = int(committed_rows()["gold"].isin(analyze.load_excluded_gold()).sum())
    assert full["n_rows"].sum() - head["n_rows"].sum() == excluded_rows > 0