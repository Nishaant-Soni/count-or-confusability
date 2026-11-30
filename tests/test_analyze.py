"""Check 3 of 05_analyze.py --checks: the mini-audit report and the decision after the exclusion."""

import importlib.util
from pathlib import Path

import pandas as pd

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "05_analyze.py"
spec = importlib.util.spec_from_file_location("analyze", SCRIPT)
analyze = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analyze)


def sheet(rows):
    """rows: (gold, pred_neighbor_rank, valid_alternative)."""
    return pd.DataFrame([{"gold": g, "pred_neighbor_rank": r, "valid_alternative": v} for g, r, v in rows])


def test_committed_mini_audit_gives_the_recorded_decision():
    a = pd.read_csv(analyze.AUDITS / "mini_audit_filled.csv")
    lines = analyze.mini_audit_lines(a, analyze.load_excluded_gold())
    assert lines[0] == "  Original rule: 11/30 valid (37%), would TIGHTEN"
    assert lines[-1] == ("  Decision (team, Nov 24): GO, with the gold tools in configs/preregistered.yaml excluded "
                         "from headline results; 3/19 valid (16%) after exclusion.")


def test_decision_is_tighten_when_the_share_after_exclusion_is_above_a_quarter():
    # 4 rows survive the exclusion and 2 of them are valid (50%)
    a = sheet([("web", 1, "yes"), ("web", 2, "yes"), ("A", 1, "yes"), ("B", 30, "yes"), ("C", 2, "no"), ("D", 40, "no")])
    lines = analyze.mini_audit_lines(a, {"web"})
    assert lines[0] == "  Original rule: 4/6 valid (67%), would TIGHTEN"
    assert lines[-1].startswith("  Decision (team, Nov 24): TIGHTEN, even with the gold tools")
    assert lines[-1].endswith("2/4 valid (50%) after exclusion.")


def test_exactly_a_quarter_is_go():
    a = sheet([("A", 1, "yes"), ("B", 1, "no"), ("C", 1, "no"), ("D", 1, "no")])
    lines = analyze.mini_audit_lines(a, set())
    assert lines[0].endswith("would GO") and lines[-1].startswith("  Decision (team, Nov 24): GO")


def test_unlabeled_rows_are_reported_and_left_out():
    a = sheet([("A", 1, "yes"), ("B", 1, "no"), ("C", 1, ""), ("D", 1, "no")])
    lines = analyze.mini_audit_lines(a, set())
    assert lines[0] == "  3/4 labeled; shares below use the labeled rows only"
    assert lines[1] == "  Original rule: 1/3 valid (33%), would TIGHTEN"


def test_default_output_is_labelled_as_the_full_set(tmp_path, monkeypatch, capsys):
    import sys
    monkeypatch.setattr(analyze, "SUMMARY", tmp_path)
    monkeypatch.setattr(analyze, "ROOT", tmp_path.parent)
    monkeypatch.setattr(sys, "argv", ["05_analyze.py", "--exp", "pilot"])
    analyze.main()
    out = capsys.readouterr().out
    assert out.splitlines()[0] == "full set (not headline)"
    assert (tmp_path / "cell_accuracy_full.csv").exists() and not (tmp_path / "cell_accuracy.csv").exists()
