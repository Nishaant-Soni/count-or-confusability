"""Error-analysis tables (task 19, implementation plan §11 item 7), read from committed results rows.

    pairs           every (gold, wrong pick) pair: how often, on how many queries, in which cells,
                    the pick's rank among the gold tool's bge neighbors, and how often it was one of
                    the near neighbors inserted into that list
    source          per (model, method, N, c): wrong answers split by what they picked (an inserted
                    near neighbor, a filler, a name outside the list, or no valid answer), with the
                    near-neighbor share next to the share expected if the wrong pick were uniform over
                    the distractors shown
    source_pooled   the same per (model, method, c), pooled over N
    position        full-list accuracy by the gold tool's position in the list (deciles of gold_pos / N)
    stratum         accuracy by query-description word-overlap stratum (low, mid, high)

Fillers never come from the gold tool's top TOP_EXCLUDE neighbors (src/lists.py), so a listed wrong
pick ranked 1 to TOP_EXCLUDE must be one of the c inserted near neighbors; anything else is counted
as `unexpected` and points to a bug in the lists or the scoring.

Accuracy intervals resample whole queries (all of a query's rows in a group move together), like
src/stats.py; the tables pool several rows per query, so they use their own bootstrap instead of
stats.cell_table, which keeps one row per query and condition. Each group draws from its own
generator, seeded from SEED and the group's key, so a group's interval never depends on which other
groups (another model, say) are in the table.
"""

import numpy as np
import pandas as pd

from src.lists import TOP_EXCLUDE, seed_of

N_BOOT = 1000
SEED = 0
STRATA = ("low", "mid", "high")
SOURCES = ("near_neighbor", "filler", "hallucinated", "invalid")


def neighbor_rank(neighbors, gold, pred):
    """1-based rank of `pred` among the gold tool's ranked neighbors, or None if it isn't one of them."""
    try:
        return neighbors[gold].index(pred) + 1
    except (KeyError, ValueError):
        return None


def shown_names(row, names):
    """The tools the prompt showed: the shortlist for retrieval methods, otherwise the full list."""
    shown = row["shortlist"] if isinstance(row["shortlist"], list) else row["candidates"]
    return [names[i] for i in shown]


def classify_errors(df, neighbors, names):
    """The wrong rows (outcome not `correct`), each with what it picked and the chance share for its prompt.

    source: near_neighbor (a listed pick ranked within c), filler (any other listed pick),
    hallucinated (a name not in the prompt), or invalid (no usable answer).
    chance_share: for listed picks, the share of the prompt's distractors that are inserted near
    neighbors, i.e. the near-neighbor share expected if the wrong pick were uniform over them.
    unexpected: a listed pick ranked 1 to TOP_EXCLUDE but above c, which the lists should never allow.
    """
    err = df[df["outcome"] != "correct"].copy()
    ranks, sources, chance, unexpected = [], [], [], []
    for _, r in err.iterrows():
        rank = neighbor_rank(neighbors, r["gold"], r["pred"]) if r["outcome"] == "wrong" else None
        c = int(r["c"])
        if r["outcome"] == "wrong":
            sources.append("near_neighbor" if rank is not None and rank <= c else "filler")
            shown = shown_names(r, names)
            near = sum(1 for t in shown if t != r["gold"] and (neighbor_rank(neighbors, r["gold"], t) or 999) <= c)
            chance.append(near / (len(shown) - 1))
            unexpected.append(rank is not None and c < rank <= TOP_EXCLUDE)
        else:
            sources.append(r["outcome"])
            chance.append(np.nan)
            unexpected.append(False)
        ranks.append(rank)
    err["pred_neighbor_rank"] = pd.array(ranks, dtype="Int64")
    err["source"] = sources
    err["chance_share"] = chance
    err["unexpected"] = unexpected
    return err


def grouped_accuracy(df, by, value="correct", n_boot=N_BOOT, seed=SEED):
    """Mean of `value` per group, with a 95% bootstrap interval that resamples queries within the group.

    Each group gets its own generator, seeded from `seed` and the group's key (a stable hash, not
    Python's per-process hash()), so adding or removing other groups never moves a group's interval.
    """
    rows = []
    for key, g in df.groupby(by, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        rng = np.random.default_rng([seed, seed_of(*key)])
        per_q = g.groupby("qid")[value].agg(["sum", "count"])
        s, n = per_q["sum"].to_numpy(float), per_q["count"].to_numpy(float)
        draws = rng.integers(0, len(s), size=(n_boot, len(s)))
        boot = s[draws].sum(axis=1) / n[draws].sum(axis=1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        rows.append({**dict(zip(by, key)), "acc": s.sum() / n.sum(), "ci_lo": lo, "ci_hi": hi,
                     "n_rows": int(n.sum()), "n_queries": len(s)})
    return pd.DataFrame(rows, columns=[*by, "acc", "ci_lo", "ci_hi", "n_rows", "n_queries"])


def source_table(df, err, by):
    """Wrong answers per group, split by source, with the near-neighbor share and its chance level."""
    total = df.groupby(by).size().rename("n_rows")
    counts = err.groupby(by)["source"].value_counts().unstack(fill_value=0).reindex(columns=SOURCES, fill_value=0)
    listed = err[err["source"].isin(("near_neighbor", "filler"))]
    chance = listed.groupby(by)["chance_share"].mean().rename("chance_share")
    out = pd.concat([total, counts, chance], axis=1).fillna({s: 0 for s in SOURCES}).reset_index()
    out[list(SOURCES)] = out[list(SOURCES)].astype(int)
    out["n_errors"] = out[list(SOURCES)].sum(axis=1)
    picks = out["near_neighbor"] + out["filler"]
    out["near_neighbor_share"] = (out["near_neighbor"] / picks).where(picks > 0)
    return out[[*by, "n_rows", "n_errors", *SOURCES, "near_neighbor_share", "chance_share"]]


def pairs_table(err, excluded_gold):
    """Every (model, method, gold, wrong pick) among listed picks, most frequent first."""
    wrong = err[err["outcome"] == "wrong"].copy()
    wrong["cell"] = "N" + wrong["N"].astype(int).astype(str) + " c" + wrong["c"].astype(int).astype(str)
    wrong["inserted"] = wrong["source"] == "near_neighbor"
    keys = ["model", "method", "gold", "pred"]
    out = (wrong.groupby(keys)
           .agg(n_errors=("qid", "size"), n_queries=("qid", "nunique"),
                cells=("cell", lambda s: ", ".join(sorted(set(s), key=lambda x: (int(x.split()[0][1:]), x)))),
                pred_neighbor_rank=("pred_neighbor_rank", "first"), inserted_share=("inserted", "mean"))
           .reset_index())
    out["pred_is_excluded_tool"] = out["pred"].isin(excluded_gold)
    return out.sort_values(["n_errors", "n_queries", "gold", "pred"], ascending=[False, False, True, True],
                           ignore_index=True)


def position_table(df, n_boot=N_BOOT, seed=SEED):
    """Full-list accuracy by position decile of the gold tool, per N, plus all N of 20 and above pooled."""
    fl = df[df["method"] == "full_list"].copy()
    fl["position_decile"] = (fl["gold_pos"].astype(int) * 10 // fl["N"].astype(int)).astype(int)
    per_n = grouped_accuracy(fl, ["model", "N", "position_decile"], n_boot=n_boot, seed=seed)
    per_n["N"] = per_n["N"].astype(int).astype(str)
    pooled = grouped_accuracy(fl[fl["N"].astype(int) >= 20], ["model", "position_decile"], n_boot=n_boot, seed=seed)
    pooled.insert(1, "N", "20+")
    return pd.concat([per_n, pooled], ignore_index=True)


def stratum_table(df, n_boot=N_BOOT, seed=SEED):
    """Accuracy by word-overlap stratum, per model, method and c, pooled over N."""
    out = grouped_accuracy(df, ["model", "method", "c", "stratum"], n_boot=n_boot, seed=seed)
    out["stratum"] = pd.Categorical(out["stratum"], categories=STRATA, ordered=True)
    return out.sort_values(["model", "method", "c", "stratum"], ignore_index=True)


def error_tables(df, neighbors, names, excluded_gold, n_boot=N_BOOT, seed=SEED):
    """All task-19 tables for one set of rows. Returns ({name: DataFrame}, number of unexpected picks)."""
    err = classify_errors(df, neighbors, names)
    tables = {
        "pairs": pairs_table(err, excluded_gold),
        "source": source_table(df, err, ["model", "method", "N", "c"]),
        "source_pooled": source_table(df, err, ["model", "method", "c"]),
        "position": position_table(df, n_boot, seed),
        "stratum": stratum_table(df, n_boot, seed),
    }
    return tables, int(err["unexpected"].sum())