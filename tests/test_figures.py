"""The report figures in src/figures.py draw from their CSV tables without error."""

import matplotlib.pyplot as plt
import pandas as pd

from src import figures


def contrast_rows(model, with_difference=True):
    rows = [("count_20_150", -0.2), ("confusability_c4", -0.06)] + ([("difference", -0.14)] if with_difference else [])
    return [{"model": model, "fit": "logit", "role": "primary", "quantity": q, "ame": a, "ci_lo": a - 0.05,
             "ci_hi": a + 0.05} for q, a in rows]


def test_forest_plot_leaves_out_models_without_the_full_contrast(tmp_path, monkeypatch):
    drawn = {}
    real = plt.subplots

    def spy(*args, **kwargs):
        fig, axes = real(*args, **kwargs)
        drawn["axes"] = axes
        return fig, axes

    monkeypatch.setattr(figures.plt, "subplots", spy)
    rows = contrast_rows("qwen") + contrast_rows("nano") + contrast_rows("dev_model", with_difference=False)
    figures.h1_forest(pd.DataFrame(rows), tmp_path / "forest.png", subtitle="test")
    labels = [t.get_text() for t in drawn["axes"][0].get_yticklabels()]
    assert labels == [figures.MODEL_TITLES["qwen"], figures.MODEL_TITLES["nano"]]  # Nano on top, as in MODEL_ORDER
    assert (tmp_path / "forest.png").stat().st_size > 0


def test_h2_error_bars_title(tmp_path, monkeypatch):
    titles = []
    monkeypatch.setattr(figures.plt.Axes, "set_title", lambda self, t, **kw: titles.append(t))
    by_c = pd.DataFrame([{"model": m, "c": c, "rts_errors": 10, "retrieval_misses": 7, "selection_errors": 3,
                          "selection_share": 0.3} for m in ("nano", "qwen") for c in (0, 1, 4)])
    figures.h2_error_bars(by_c, tmp_path / "bars.png")
    assert "Retrieve-then-select errors: retrieval misses vs. selection errors" in titles
    assert (tmp_path / "bars.png").stat().st_size > 0


def test_main_figure_has_no_end_labels(tmp_path, monkeypatch):
    # End labels were dropped: with converging full-list ends they sat beside other lines (Super, N = 150).
    calls = []
    monkeypatch.setattr(figures.plt.Axes, "annotate", lambda self, *a, **kw: calls.append(a))
    cells = pd.DataFrame([{"model": "super", "method": m, "N": n, "c": c, "acc": 0.8, "ci_lo": 0.7, "ci_hi": 0.9,
                           "n": 195} for m in ("full_list", "retrieve_select") for n in (5, 150) for c in (0, 4)])
    figures.main_figure(cells, tmp_path / "main.png", subtitle="test")
    assert calls == []
