"""Figures for the report, drawn from cell tables (one row per model, method, N, c with a bootstrap interval)."""

import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, MaxNLocator, NullLocator  # noqa: E402

# Reference palette (dataviz skill, references/palette.md), categorical slots 1 to 3, light mode.
# The first three slots are documented as passing every pair under colour-vision deficiency, so c
# can use them as a fixed order: c = 0, 1, 4 always get the same colour. There are no end labels:
# with nine series per panel the full-list ends often converge (Super at N = 150), so labels pushed
# apart sat beside the retrieve-then-select lines instead; the legend carries c and method.
C_COLORS = {0: "#2a78d6", 1: "#eb6834", 4: "#1baf7a"}
SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e6e5e1"
METHOD_STYLE = {  # secondary encoding, so method never relies on colour
    "full_list": {"linestyle": "-", "marker": "o", "label": "full list"},
    "retrieve_select": {"linestyle": "--", "marker": "s", "label": "retrieve then select (k = 5)"},
    "oracle": {"linestyle": ":", "marker": "^", "label": "oracle shortlist"},
}
MODEL_ORDER = ["nano", "super", "ultra", "qwen"]  # the Nemotron size ladder, then Qwen
MODEL_TITLES = {
    "nano": "Nemotron 3 Nano (30B total, 3B active)",
    "super": "Nemotron 3 Super (120B total, 12B active)",
    "ultra": "Nemotron 3 Ultra (550B total, 55B active)",
    "qwen": "Qwen3.8 Flash",
}


def _offset(n, i, k):
    """Spread k overlapping series a little along the log x axis so their intervals don't sit on top of each other."""
    return n * 1.04 ** (i - (k - 1) / 2)


def main_figure(cells, path, title=None, subtitle=None):
    """Accuracy against N on a log scale: one panel per model, one colour per c, one line style per method.

    `cells` needs columns model, method, N, c, acc, ci_lo, ci_hi, n. The dotted grey line is the
    random floor (1/N). `subtitle` names the data source and n.
    """
    models = [m for m in MODEL_ORDER if m in set(cells["model"])] + \
             sorted(set(cells["model"]) - set(MODEL_ORDER))
    methods = [m for m in METHOD_STYLE if m in set(cells["method"])]
    cs = sorted(cells["c"].unique())
    ns = sorted(cells["N"].unique())
    width = max(3.6 * len(models), 6.5)  # one panel still leaves room for a three-column legend
    # Constrained layout sizes the panels around the suptitle and the legend below them, so neither
    # is clipped at any panel count (tight_layout ignores figure legends and clipped them at one panel).
    fig, axes = plt.subplots(1, len(models), figsize=(width, 4.6), sharey=True, squeeze=False,
                             layout="constrained")
    fig.patch.set_facecolor(SURFACE)
    series = [(m, c) for m in methods for c in cs]
    for ax, model in zip(axes[0], models):
        ax.set_facecolor(SURFACE)
        sub = cells[cells["model"] == model]
        ax.plot(ns, [1 / n for n in ns], color=TEXT_SECONDARY, linestyle=":", linewidth=1.2, zorder=1)
        for i, (method, c) in enumerate(series):
            s = sub[(sub["method"] == method) & (sub["c"] == c)].sort_values("N")
            if s.empty:
                continue
            x = [_offset(n, i, len(series)) for n in s["N"]]
            style = METHOD_STYLE[method]
            ax.errorbar(x, s["acc"], yerr=[s["acc"] - s["ci_lo"], s["ci_hi"] - s["acc"]],
                        color=C_COLORS.get(c, TEXT_SECONDARY), linestyle=style["linestyle"], linewidth=2,
                        marker=style["marker"], markersize=6, markeredgecolor=SURFACE, markeredgewidth=1.5,
                        elinewidth=1, capsize=0, zorder=3)
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator(ns))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xticklabels([str(n) for n in ns])
        ax.set_xlim(min(ns) / 1.5, max(ns) * 1.5)
        ax.set_ylim(0, 1.02)
        ax.set_title(MODEL_TITLES.get(model, model), fontsize=9, color=TEXT)
        ax.set_xlabel("Tools in the list (N, log scale)", fontsize=8, color=TEXT_SECONDARY)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.tick_params(colors=TEXT_SECONDARY, labelsize=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
    axes[0][0].set_ylabel("Accuracy (95% bootstrap CI)", fontsize=8, color=TEXT_SECONDARY)
    handles = [Line2D([], [], color=C_COLORS.get(c, TEXT_SECONDARY), linewidth=2, label=f"c = {c} near neighbors")
               for c in cs]
    handles += [Line2D([], [], color=TEXT_SECONDARY, linewidth=2, linestyle=METHOD_STYLE[m]["linestyle"],
                       marker=METHOD_STYLE[m]["marker"], label=METHOD_STYLE[m]["label"]) for m in methods]
    handles.append(Line2D([], [], color=TEXT_SECONDARY, linestyle=":", linewidth=1.2, label="random (1/N)"))
    ncol = len(handles) if width >= 10 else 3  # one row when three panels fit it; three columns otherwise
    fig.legend(handles=handles, loc="outside lower center", ncol=ncol, frameon=False, fontsize=8,
               labelcolor=TEXT)
    if title or subtitle:
        wrap = int(width * 13)  # characters per line at 9 pt, so a long source list wraps, not clips
        heading = "\n".join(textwrap.fill(t, wrap) for t in (title, subtitle) if t)
        fig.suptitle(heading, fontsize=9, color=TEXT if title else TEXT_SECONDARY, x=0.01, ha="left")
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def _model_order(models):
    return [m for m in MODEL_ORDER if m in set(models)] + sorted(set(models) - set(MODEL_ORDER))


def _style(ax, grid_axis):
    ax.set_facecolor(SURFACE)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)


def h1_forest(contrast, path, subtitle=None):
    """The H1 contrast per model: count (N 20 to 150 at c = 0) and confusability (c 0 to 4), then their difference.

    `contrast` is h1_contrast.csv (columns model, role, quantity, ame, ci_lo, ci_hi); only each model's
    primary fit is drawn. Left panel: the two effects with 95% CIs. Right panel: count minus
    confusability with its 95% CI; left of zero means growing the list cost more than four near neighbors.
    """
    t = contrast[contrast["role"] == "primary"].set_index(["model", "quantity"])
    need = ("count_20_150", "confusability_c4", "difference")
    complete = [m for m in set(contrast["model"]) if all((m, q) in t.index for q in need)]
    models = _model_order(complete)[::-1]  # top to bottom in MODEL_ORDER; models without N = 20 are left out
    fits = contrast[contrast["role"] == "primary"].groupby("model")["fit"].first()
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.0, 1.2 + 0.75 * len(models)), sharey=True,
                                      gridspec_kw={"width_ratios": [1.3, 1]}, layout="constrained")
    fig.patch.set_facecolor(SURFACE)
    series = [("count_20_150", "count: N 20 → 150 at c = 0", C_COLORS[0], "o", 0.12),
              ("confusability_c4", "confusability: c 0 → 4", C_COLORS[1], "s", -0.12)]
    for q, label, color, marker, dy in series:
        for i, m in enumerate(models):
            r = t.loc[(m, q)]
            left.errorbar(r["ame"], i + dy, xerr=[[r["ame"] - r["ci_lo"]], [r["ci_hi"] - r["ame"]]], color=color,
                          marker=marker, markersize=6, markeredgecolor=SURFACE, markeredgewidth=1.5, elinewidth=2,
                          capsize=0, linestyle="none", label=label if i == 0 else None, zorder=3)
    for i, m in enumerate(models):
        r = t.loc[(m, "difference")]
        right.errorbar(r["ame"], i, xerr=[[r["ame"] - r["ci_lo"]], [r["ci_hi"] - r["ame"]]], color=TEXT, marker="D",
                       markersize=6, markeredgecolor=SURFACE, markeredgewidth=1.5, elinewidth=2, capsize=0,
                       linestyle="none", label="count − confusability" if i == 0 else None, zorder=3)
        right.annotate(f"{r['ame']:+.3f} [{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}]", (r["ame"], i),
                       xytext=(0, 7), textcoords="offset points", ha="center", va="bottom", fontsize=7,
                       color=TEXT_SECONDARY, zorder=4,
                       bbox={"boxstyle": "square,pad=0.1", "facecolor": SURFACE, "edgecolor": "none"})
    for ax in (left, right):
        _style(ax, "x")
        ax.axvline(0, color=TEXT_SECONDARY, linewidth=1, zorder=2)
        ax.xaxis.set_major_locator(MaxNLocator(5))
    left.set_yticks(range(len(models)))
    left.set_yticklabels([MODEL_TITLES.get(m, m) + ("" if fits.get(m) == "logit" else f" ({fits.get(m)})")
                          for m in models], fontsize=8, color=TEXT)
    left.set_ylim(-0.6, len(models) - 0.4)
    left.set_xlabel("Change in accuracy (probability scale, 95% CI)", fontsize=8, color=TEXT_SECONDARY)
    right.set_xlabel("Difference (95% CI); < 0: count costs more", fontsize=8, color=TEXT_SECONDARY)
    lo, hi = right.get_xlim()
    pad = 0.25 * (hi - lo)  # room for the centred value labels at either end
    right.set_xlim(min(lo, -pad) - pad, max(hi, pad) + pad)
    left.set_title("Full list: the two H1 effects", fontsize=9, color=TEXT)
    right.set_title("Their difference", fontsize=9, color=TEXT)
    handles = left.get_legend_handles_labels()[0] + right.get_legend_handles_labels()[0]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False, fontsize=8, labelcolor=TEXT)
    if subtitle:
        fig.suptitle(textwrap.fill(subtitle, 104), fontsize=9, color=TEXT_SECONDARY, x=0.01, ha="left")
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


H2_MISS, H2_SELECT = "#86b6ef", C_COLORS[1]  # blue step 250 (lightest that clears 2:1) and orange


def h2_error_bars(by_c, path, cs=(0, 4), subtitle=None):
    """EXPLORATORY. Retrieve-then-select errors for N above k, stacked: retrieval misses, then selection errors.

    `by_c` is h2_exploratory_by_c.csv (model, c, rts_errors, retrieval_misses, selection_errors,
    selection_share). One pair of bars per model, one bar per c in `cs`, each labelled with its
    selection share.
    """
    t = by_c[by_c["c"].isin(cs)].set_index(["model", "c"])
    models = _model_order(by_c["model"])
    fig, ax = plt.subplots(figsize=(max(5.0, 1.9 * len(models) + 1.5), 4.0), layout="constrained")
    fig.patch.set_facecolor(SURFACE)
    _style(ax, "y")
    width, ticks, labels = 0.36, [], []
    for i, m in enumerate(models):
        for j, c in enumerate(cs):
            if (m, c) not in t.index:
                continue
            r = t.loc[(m, c)]
            x = i + (j - (len(cs) - 1) / 2) * (width + 0.06)
            ax.bar(x, r["retrieval_misses"], width, color=H2_MISS, edgecolor=SURFACE, linewidth=2,
                   label="retrieval miss (gold not in the shortlist)" if (i, j) == (0, 0) else None)
            ax.bar(x, r["selection_errors"], width, bottom=r["retrieval_misses"], color=H2_SELECT, edgecolor=SURFACE,
                   linewidth=2, label="selection error (gold in the shortlist)" if (i, j) == (0, 0) else None)
            ax.annotate(f"{r['selection_share']:.0%}\nselection", (x, r["rts_errors"]), xytext=(0, 3),
                        textcoords="offset points", ha="center", va="bottom", fontsize=7, color=TEXT)
            ticks.append(x)
            labels.append(f"c = {c}")
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, fontsize=8, color=TEXT_SECONDARY)
    for i, m in enumerate(models):
        ax.annotate(MODEL_TITLES.get(m, m).split(" (")[0], (i, 0), xytext=(0, -26), textcoords="offset points",
                    xycoords=("data", "axes fraction"), ha="center", va="top", fontsize=8, color=TEXT)
    ax.set_ylim(0, t["rts_errors"].max() * 1.22)
    ax.set_ylabel("Retrieve-then-select errors, N = 20 to 150 (count)", fontsize=8, color=TEXT_SECONDARY)
    ax.set_title("Retrieve-then-select errors: retrieval misses vs. selection errors", fontsize=9, color=TEXT, loc="left")
    fig.legend(loc="outside lower center", ncol=2, frameon=False, fontsize=8, labelcolor=TEXT)
    if subtitle:
        fig.suptitle(textwrap.fill(subtitle, 90), fontsize=9, color=TEXT_SECONDARY, x=0.01, ha="left")
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)
