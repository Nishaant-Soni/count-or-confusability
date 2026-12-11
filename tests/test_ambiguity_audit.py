"""Task 29: the ambiguity-audit sheet follows the agreed sampling rule and stays blind."""

import csv
import importlib.util
from pathlib import Path

import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "05_analyze.py"
spec = importlib.util.spec_from_file_location("analyze", SCRIPT)
analyze = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analyze)


def errs(rows):
    return pd.DataFrame(rows, columns=["qid", "gold", "pred", "N"])


def pairs(df):
    return set(df[analyze.PAIR].itertuples(index=False, name=None))


def test_a_mistake_is_drawn_once_at_the_smallest_n_that_draws_it():
    e = errs([("q1", "a", "b", 5), ("q1", "a", "b", 20), ("q2", "a", "c", 20)])
    d = analyze.draw_ambiguity(e, per_n=1, ns=(5, 20))
    assert len(d) == 2 and len(pairs(d)) == 2
    assert d.set_index("qid").loc["q1", "drawn_at_N"] == 5
    assert d.set_index("qid").loc["q2", "drawn_at_N"] == 20


def test_each_n_gets_per_n_items_and_a_short_n_gives_all_it_has(capsys):
    e = errs([(f"q{i}", "a", "b", 5) for i in range(5)] + [("q9", "a", "b", 20)])
    d = analyze.draw_ambiguity(e, per_n=3, ns=(5, 20))
    assert (d.drawn_at_N == 5).sum() == 3 and (d.drawn_at_N == 20).sum() == 1
    assert "only 1 new mistakes at N = 20" in capsys.readouterr().out


def test_the_draw_does_not_depend_on_row_order():
    rows = [(f"q{i}", "a", f"p{i % 3}", n) for i in range(12) for n in (5, 20)]
    a = analyze.draw_ambiguity(errs(rows), per_n=4, ns=(5, 20))
    b = analyze.draw_ambiguity(errs(rows[::-1]), per_n=4, ns=(5, 20))
    assert pairs(a) == pairs(b)


@pytest.fixture(scope="module")
def built():
    df = analyze.load_results(list(analyze.AMBIGUITY_EXPS))
    return df, *analyze.make_ambiguity_audit(df)


def test_the_committed_results_give_150_distinct_mistakes_30_per_n(built):
    _, sheet, key = built
    sheet, key = pd.DataFrame(sheet), pd.DataFrame(key)
    assert len(sheet) == 150 and len(pairs(sheet)) == 150
    assert key["drawn_at_N"].value_counts().to_dict() == {n: 30 for n in analyze.AMBIGUITY_NS}
    assert list(sheet[analyze.PAIR].itertuples()) == list(key[analyze.PAIR].itertuples())


def test_every_item_is_a_wrong_full_list_answer_at_c4_in_the_headline_set(built):
    df, sheet, _ = built
    e = df[df.exp.isin(analyze.AMBIGUITY_EXPS) & (df.method == "full_list") & (df.c == 4) & (df.outcome == "wrong")]
    assert pairs(pd.DataFrame(sheet)) <= pairs(e)
    assert not set(pd.DataFrame(sheet)["gold"]) & analyze.load_excluded_gold()


def test_the_sheet_is_blind_and_unlabelled(built):
    _, sheet, _ = built
    assert list(sheet[0]) == analyze.AMBIGUITY_SHEET_COLS
    assert all(r["valid_alternative"] == "" and r["notes"] == "" for r in sheet)


def test_committed_sheet_and_key_rebuild_exactly(built):
    _, sheet, key = built
    for name, rows in (("ambiguity", sheet), ("ambiguity_key", key)):
        path = analyze.AUDITS / f"{name}.csv"
        if not path.exists():
            pytest.skip(f"{name}.csv not committed yet")
        with open(path, newline="") as f:
            committed = list(csv.DictReader(f))
        assert committed == [{k: "" if v is None else str(v) for k, v in r.items()} for r in rows]
