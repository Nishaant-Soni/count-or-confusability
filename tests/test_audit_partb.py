"""Task 30, part B: the ambiguity-audit checks, agreement statistics and rescoring."""

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.task30 import bad_labels, cluster_boot, cohen_kappa, rescore

ROOT = Path(__file__).resolve().parents[1]
SHEETS = ["ambiguity.csv", "ambiguity_key.csv", "ambiguity_final.csv",
          "ambiguity_filled_mohit.csv", "ambiguity_filled_sahil.csv"]


def _analyze_module():
    import importlib.util

    spec = importlib.util.spec_from_file_location("analyze_05_partb", ROOT / "scripts" / "05_analyze.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_bad_labels_accepts_only_exact_yes_and_no():
    sheet = pd.DataFrame({"qid": list("abcdef"), "valid_alternative": ["yes", "no", " yes", "No", "", "maybe"]})
    bad = bad_labels(sheet)
    assert bad["qid"].tolist() == ["c", "d", "e", "f"] and bad["row"].tolist() == [3, 4, 5, 6]


def test_cohen_kappa_matches_a_hand_computed_value_and_sklearn():
    assert cohen_kappa([1, 1, 0, 0], [1, 0, 0, 0]) == pytest.approx(0.5)
    sk = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(1)
    a, b = rng.integers(0, 2, 150), rng.integers(0, 2, 150)
    assert cohen_kappa(a, b) == pytest.approx(sk.cohen_kappa_score(a, b))
    assert np.isnan(cohen_kappa([1, 1], [1, 1]))


def test_cluster_boot_resamples_whole_clusters_and_is_seeded():
    clusters = np.repeat(np.arange(10), 2)  # every query has two items
    sizes = []
    lo, hi = cluster_boot(clusters, lambda i: sizes.append(len(i)) or len(i), ("t",), n_boot=50)
    assert all(s == 20 for s in sizes)  # 10 whole clusters of 2 each time
    v = np.r_[np.ones(10), np.zeros(10)]
    assert cluster_boot(clusters, lambda i: v[i].mean(), ("t",)) == cluster_boot(clusters, lambda i: v[i].mean(), ("t",))


def test_rescore_changes_only_wrong_rows_of_valid_mistakes_within_scope():
    rows = pd.DataFrame({"qid": ["q1", "q1", "q1", "q2"], "gold": ["G"] * 4, "pred": ["P", "P", "P", "P"],
                         "outcome": ["wrong", "wrong", "correct", "wrong"], "correct": [0.0, 0.0, 1.0, 0.0]})
    out, n = rescore(rows, {("q1", "G", "P")})
    assert n == 2 and out["correct"].tolist() == [1.0, 1.0, 1.0, 0.0] and rows["correct"].tolist()[0] == 0.0
    out, n = rescore(rows, {("q1", "G", "P")}, eligible=[True, False, True, True])
    assert n == 1 and out["correct"].tolist() == [1.0, 0.0, 1.0, 0.0]


def test_committed_labels_give_the_reported_audit_numbers():
    a = _analyze_module()
    items, names = a.ambiguity_items()
    x, y = (items[n] for n in names)
    assert len(items) == 150 and items["qid"].nunique() == 92
    assert int((x == y).sum()) == 84 and round(cohen_kappa(x, y), 2) == 0.16
    assert (int(x.sum()), int(y.sum()), int(items["final"].sum())) == (41, 83, 51)
    sets = a._audit_label_sets(items, names)
    assert (len(sets["intersection"]), len(sets["union"]), len(sets["final"])) == (29, 95, 51)
    assert int((items["pred_web_search"] == "yes").sum()) == 21


@pytest.mark.parametrize("value", [" yes", "Yes", "", "y"])
def test_audit_stops_and_lists_rows_when_a_label_is_not_exactly_yes_or_no(tmp_path, monkeypatch, value):
    a = _analyze_module()
    for name in SHEETS:
        shutil.copy(ROOT / "audits" / name, tmp_path / name)
    path = tmp_path / "ambiguity_filled_sahil.csv"
    sheet = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    sheet.loc[6, "valid_alternative"] = value
    sheet.to_csv(path, index=False)
    monkeypatch.setattr(a, "AUDITS", tmp_path)
    with pytest.raises(SystemExit, match=r"sahil, row 7: qid " + sheet.loc[6, "qid"]):
        a.ambiguity_items()


def test_audit_stops_when_the_final_sheet_breaks_its_rule(tmp_path, monkeypatch):
    a = _analyze_module()
    for name in SHEETS:
        shutil.copy(ROOT / "audits" / name, tmp_path / name)
    path = tmp_path / "ambiguity_final.csv"
    final = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    i = int(np.flatnonzero(final["source"] == "agreed")[0])
    final.loc[i, "valid_alternative"] = "no" if final.loc[i, "valid_alternative"] == "yes" else "yes"
    final.to_csv(path, index=False)
    monkeypatch.setattr(a, "AUDITS", tmp_path)
    with pytest.raises(SystemExit, match=f"breaks its rule on rows {i + 1}"):
        a.ambiguity_items()


def test_audit_tables_mark_the_any_row_scope_primary_and_report_the_pool(tmp_path):
    t = pd.read_csv(ROOT / "results" / "summary" / "audit_rescored_h1.csv")
    roles = t.drop_duplicates("scope").set_index("scope")["scope_role"].to_dict()
    assert roles == {"-": "-", "same_mistake_any_row": "primary", "audited_rows": "sensitivity",
                     "any_row_plus_web_search_picks": "sensitivity"}
    assert (pd.read_csv(ROOT / "results" / "summary" / "audit_agreement.csv")["pool_mistakes"] == 276).all()


def test_web_search_sensitivity_reproduces_the_review_numbers():
    t = pd.read_csv(ROOT / "results" / "summary" / "audit_rescored_h1.csv")
    w = t[t["scope"] == "any_row_plus_web_search_picks"].set_index("model")
    want = {"super": (-10.1, -15.6, -4.6), "ultra": (-1.7, -5.6, 2.1), "qwen": (-2.0, -5.0, 1.0)}
    for m, values in want.items():  # pp to one decimal; the CSV keeps 4 decimals of the proportion
        got = [100 * w.loc[m, k] for k in ("difference", "difference_lo", "difference_hi")]
        assert got == pytest.approx(values, abs=0.051)
    assert (w["labels"] == "final").all() and len(w) == 4
