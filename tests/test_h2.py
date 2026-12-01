"""The exploratory H2 tables (src/stats.py h2_split, h2_by_c) and 05_analyze.py --h2."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.stats import h2_by_c, h2_split

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "05_analyze.py"
spec = importlib.util.spec_from_file_location("analyze", SCRIPT)
analyze = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analyze)


def rows(model, method, N, c, outcomes, recall=None):
    """One row per query q0, q1, ... with the given correct flags (and recall_at_k for retrieve_select)."""
    recall = recall if recall is not None else [None] * len(outcomes)
    return [{"qid": f"q{i}", "model": model, "method": method, "N": N, "c": c,
             "correct": float(ok), "recall_at_k": r} for i, (ok, r) in enumerate(zip(outcomes, recall))]


def test_errors_split_into_retrieval_misses_and_selection_errors():
    # 6 queries: 2 right; 4 wrong, of which 3 had gold outside the shortlist (misses) and 1 inside.
    d = pd.DataFrame(rows("m", "retrieve_select", 20, 4, [1, 1, 0, 0, 0, 0], recall=[1, 1, 0, 0, 0, 1]))
    t = h2_split(d, n_boot=50).iloc[0]
    assert (t.n, t.rts_errors, t.retrieval_misses, t.selection_errors) == (6, 4, 3, 1)
    assert np.allclose([t.rts_acc, t.recall_at_k, t.selection_share], [2 / 6, 3 / 6, 1 / 4])


def test_oracle_comparison_is_paired_with_mcnemar_counts():
    # oracle right where rts is wrong on q2, q3, q4; rts right where oracle is wrong on q5.
    rts = rows("m", "retrieve_select", 50, 0, [1, 1, 0, 0, 0, 1, 0], recall=[1, 1, 0, 0, 0, 1, 0])
    orc = rows("m", "oracle", 50, 0, [1, 1, 1, 1, 1, 0, 0])
    t = h2_split(pd.DataFrame(rts + orc), n_boot=200).iloc[0]
    assert t.n_paired == 7 and (t.only_oracle, t.only_rts) == (3, 1)
    assert np.isclose(t.oracle_minus_rts, (5 - 3) / 7)
    assert t.ci_lo <= t.oracle_minus_rts <= t.ci_hi
    assert np.isclose(t.mcnemar_p, 2 * (1 + 4) / 16)  # exact two-sided, 3 vs 1 discordant


def test_models_without_oracle_runs_get_blank_oracle_columns():
    d = pd.DataFrame(rows("qwen", "retrieve_select", 20, 0, [1, 0], recall=[1, 0])
                     + rows("qwen", "oracle", 20, 0, [1, 1])
                     + rows("nano", "retrieve_select", 20, 0, [0, 0], recall=[0, 1]))
    t = h2_split(d, n_boot=50).set_index("model")
    assert t.loc["qwen", "n_paired"] == 2 and t.loc["qwen", "only_oracle"] == 1
    assert t.loc["nano", "n_paired"] == 0 and pd.isna(t.loc["nano", "oracle_minus_rts"])
    assert pd.isna(t.loc["nano", "only_oracle"])


def test_summary_by_c_leaves_out_N_at_or_below_k():
    d = pd.DataFrame(rows("m", "retrieve_select", 5, 4, [0, 0], recall=[1, 1])      # 2 selection errors at N = 5
                     + rows("m", "retrieve_select", 20, 4, [0, 0], recall=[0, 1])   # 1 miss, 1 selection
                     + rows("m", "retrieve_select", 150, 4, [0, 1], recall=[0, 1]))  # 1 miss
    s = h2_by_c(h2_split(d, n_boot=50)).iloc[0]
    assert (s.rts_errors, s.retrieval_misses, s.selection_errors) == (3, 2, 1)
    assert np.isclose(s.selection_share, 1 / 3)


def test_h2_option_is_labelled_exploratory_and_writes_its_tables(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(analyze, "SUMMARY", tmp_path)
    monkeypatch.setattr(sys, "argv", ["05_analyze.py", "--h2", "--exp", "methods_smoke"])
    analyze.main()
    out = capsys.readouterr().out
    assert "H2, EXPLORATORY: not the pre-registered H2 analysis (task 30)" in out
    t = pd.read_csv(tmp_path / "h2_exploratory.csv")
    assert set(t["N"]) == {5, 150} and (t["n_paired"] > 0).all()  # methods_smoke has oracle runs
    assert (t["retrieval_misses"] + t["selection_errors"] == t["rts_errors"]).all()
    assert (tmp_path / "h2_exploratory_by_c.csv").exists()
    assert not (tmp_path / "main_figure.png").exists()  # --h2 writes only its own tables


def test_h2_option_draws_the_exploratory_error_bars(tmp_path, monkeypatch):
    monkeypatch.setattr(analyze, "SUMMARY", tmp_path)
    monkeypatch.setattr(sys, "argv", ["05_analyze.py", "--h2", "--exp", "methods_smoke"])
    analyze.main()
    assert (tmp_path / "h2_exploratory_errors.png").stat().st_size > 0
