"""Figures for the report, drawn from cell tables (one row per model, method, N, c with a bootstrap interval)."""

import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, NullLocator  # noqa: E402

# Reference palette (dataviz skill, references/palette.md), categorical slots 1 to 3, light mode.
# The first three slots are documented as passing every pair under colour-vision deficiency, so c
# can use them as a fixed order: c = 0, 1, 4 always get the same colour. Aqua sits below 3:1
# contrast on the light surface, so every line also carries a direct label and a marker shape.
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


def _spread(ys, gap=0.075):
    """Nudge label heights apart so no two are closer than `gap`, keeping their order."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    out = list(ys)
    for a, b in zip(order, order[1:]):
        out[b] = max(out[b], out[a] + gap)
    return out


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
        labels = []  # (x, y, text) for the full-list lines, placed after spreading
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
            if method == "full_list":  # direct label at the right end (relief rule for low-contrast aqua)
                labels.append((max(ns) * 1.25, s["acc"].iloc[-1], f"c = {c}", C_COLORS.get(c, TEXT_SECONDARY)))
        for (lx, _, text, color), ly in zip(labels, _spread([y for _, y, _, _ in labels])):
            ax.annotate(text, (lx, ly), va="center", fontsize=8, color=TEXT,
                        bbox={"boxstyle": "round,pad=0.15", "facecolor": SURFACE, "edgecolor": color, "linewidth": 1})
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator(ns))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xticklabels([str(n) for n in ns])
        ax.set_xlim(min(ns) / 1.5, max(ns) * 2.2)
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
