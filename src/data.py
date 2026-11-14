"""Load MetaTool, compute query-description word overlap, and sample the dev and test queries."""

import json
import random
import re
from collections import Counter

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

STRATA = ("low", "mid", "high")


def load_tools(path):
    """Return {name: description} in file order; that order defines each tool's index."""
    with open(path) as f:
        tools = json.load(f)
    assert len(tools) == 199, f"expected 199 tools, found {len(tools)}"
    return tools


def load_queries(path, tools):
    """Load the single-tool queries, with a stable qid taken from the CSV row number.

    Query texts that appear with more than one label are dropped (their gold tool is
    ambiguous), and exact duplicate texts keep only their first row, so no text can
    land in both the dev and test sets.
    """
    df = pd.read_csv(path)
    assert set(df.Tool) <= set(tools), "every Tool label must be a key in plugin_des.json"
    df.insert(0, "qid", pd.Series([f"q{i:05d}" for i in range(len(df))]))
    df = df.rename(columns={"Query": "query", "Tool": "tool"})

    n_labels = df.groupby("query").tool.nunique()
    conflicting = list(n_labels[n_labels > 1].index)
    clean = df[~df["query"].isin(conflicting)].drop_duplicates("query", keep="first")
    stats = {
        "rows": len(df),
        "conflicting_texts": len(conflicting),
        "dropped_rows": len(df) - len(clean),
    }
    return clean.reset_index(drop=True), stats


def content_words(text):
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in ENGLISH_STOP_WORDS}


def overlap(query, description):
    """Jaccard overlap between the content words of a query and a tool description."""
    q, d = content_words(query), content_words(description)
    return len(q & d) / len(q | d) if q | d else 0.0


def assign_strata(overlaps):
    """Split overlap scores into low / mid / high.

    About a third of queries have zero overlap, so a value-based tertile cut is
    degenerate. Low is exactly zero overlap; the nonzero scores are split at their
    median into mid and high. Equal scores always land in the same stratum.
    """
    median = overlaps[overlaps > 0].median()
    return pd.Series(
        ["low" if o == 0 else "mid" if o <= median else "high" for o in overlaps],
        index=overlaps.index,
    )


def sample_queries(df, per_stratum, max_per_tool, seed):
    """Sample queries with a quota per stratum and a cap per gold tool.

    Rows are visited in a seeded random order and taken while their stratum's quota
    and their tool's cap allow. The result is interleaved round-robin across strata
    and numbered with `order`, so any prefix of the order stays balanced.
    """
    rows = list(df.index)
    random.Random(seed).shuffle(rows)
    picked = {s: [] for s in STRATA}
    per_tool = Counter()
    for i in rows:
        s, t = df.at[i, "stratum"], df.at[i, "tool"]
        if len(picked[s]) < per_stratum[s] and per_tool[t] < max_per_tool:
            picked[s].append(i)
            per_tool[t] += 1
    for s in STRATA:
        assert len(picked[s]) == per_stratum[s], f"stratum {s}: only {len(picked[s])} of {per_stratum[s]}"

    interleaved = []
    for k in range(max(per_stratum.values())):
        interleaved += [picked[s][k] for s in STRATA if k < len(picked[s])]
    out = df.loc[interleaved].reset_index(drop=True)
    out["order"] = range(len(out))
    return out
