"""Produce every table and figure from the committed results files.

    python scripts/05_analyze.py                         # cell accuracy, full set (cell_accuracy_full.csv)
    python scripts/05_analyze.py --checks                # week-1 go/no-go checks
    python scripts/05_analyze.py --main                  # main figure and H1 regression (headline set, test split)
    python scripts/05_analyze.py --main --exp pilot dev_check   # the same on dev runs, on purpose
    python scripts/05_analyze.py --h2                    # exploratory H2 tables (miss vs selection, oracle vs rts)
    python scripts/05_analyze.py --errors                # error-analysis tables (task 19), same rows as --main
    python scripts/05_analyze.py --make-audit nn_spotcheck
    python scripts/05_analyze.py --make-audit mini_audit   # add --force to overwrite an existing sheet

Reads results/*.jsonl.gz only (no API calls) and writes to results/summary/ and audits/.
Audit sheets are written as audits/<name>.csv; fill in a copy saved as audits/<name>_filled.csv.
"""

import argparse
import csv
import gzip
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.errors import TOP_EXCLUDE, error_tables  # noqa: E402
from src.figures import h1_forest, h2_error_bars, main_figure  # noqa: E402
from src.stats import H1_CONTRAST_MISSING, cell_table, h1_regression, h2_by_c, h2_split  # noqa: E402

PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
SUMMARY = RESULTS / "summary"
AUDITS = ROOT / "audits"
CHECK_SEED = 2  # same seed 01_prepare_data.py uses to print the spot-check sets
AUDIT_SEED = 0
MINI_AUDIT_EXPS = ("pilot", "dev_check")
MINI_AUDIT_SIZE = 30
MINI_AUDIT_THRESHOLD = 0.25  # plan §11: at most about a quarter valid alternatives
CHECK_EXPS = ("pilot", "dev_check")
COND_EXTRA = ["retriever", "k", "desc", "padded", "filler_seed", "simdef"]
PREREGISTERED = ROOT / "configs" / "preregistered.yaml"
# An item's identity without the experiment name: the same cell in two experiments (pilot and
# dev_check share 120 Qwen prompts) is one observation, not two.
CELL_KEY = ["qid", "model", "method", *COND_EXTRA, "N", "c"]
# The main conditions: dense k = 5 retrieval, original descriptions, unpadded, first filler draw, and
# bge neighbors (rows without a `simdef` field are bge; only abl_simdef rows say minilm).
MAIN_CONDITION = {"retriever": {"-", "dense"}, "k": {"-", "5"}, "desc": {"-", "original"},
                  "padded": {"-", "False"}, "filler_seed": {"-", "0"}, "simdef": {"-", "bge"}}
MAIN_METHODS = ("full_list", "retrieve_select", "oracle")


# ---------- loading ----------

def load_results(exps=None):
    """All rows from results/<exp>.jsonl.gz, with derived scoring columns."""
    frames = []
    for path in sorted(RESULTS.glob("*.jsonl.gz")):
        exp = path.name[: -len(".jsonl.gz")]
        if exps and exp not in exps:
            continue
        with gzip.open(path, "rt") as f:
            frames.append(pd.DataFrame([json.loads(line) for line in f]))
    if not frames:
        raise SystemExit("no results files found")
    df = pd.concat(frames, ignore_index=True)
    df = df[df["outcome"].notna()].copy()  # `random` rows have no outcome (analytic 1/N)
    # Lenient accuracy is the recorded outcome (bare names already scored by parse_output).
    df["correct"] = (df["outcome"] == "correct").astype(float)
    # Strict accuracy counts JSON replies only; before reply_format existed, every scored reply was JSON.
    fmt = df["reply_format"] if "reply_format" in df else pd.Series("json", index=df.index)
    df["reply_format"] = fmt.fillna("json")
    df["correct_strict"] = ((df["outcome"] == "correct") & (df["reply_format"] == "json")).astype(float)
    for o in ("invalid", "hallucinated"):
        df[o] = (df["outcome"] == o).astype(float)
    df["bare"] = (df["reply_format"] == "bare").astype(float)
    # Condition columns that are null for some methods; pivot tables drop null keys, so fill them.
    for col in COND_EXTRA:
        if col not in df:
            df[col] = None
        df[col] = [("-" if pd.isna(v) else int(v) if isinstance(v, float) and v.is_integer() else v)
                   for v in df[col].astype(object)]
    return df


def load_tools():
    with open(PROCESSED / "tools.json") as f:
        return json.load(f)


def load_excluded_gold():
    """Gold tools whose queries are left out of headline results (pre-registered Nov 24)."""
    with open(PREREGISTERED) as f:
        return set(yaml.safe_load(f)["excluded_gold_tools"])


def load_analysis_rules():
    """The H1 separation thresholds pre-registered in configs/preregistered.yaml (`analysis`)."""
    with open(PREREGISTERED) as f:
        rule = yaml.safe_load(f)["analysis"]["separation_rule"]
    return {"max_abs_coef": float(rule["max_abs_coef"]), "max_se": float(rule["max_se"])}


def query_splits():
    """{qid: "dev" or "test"} from the stored query files."""
    out = {}
    for split in ("dev", "test"):
        with open(PROCESSED / f"queries_{split}.jsonl") as f:
            out.update({json.loads(line)["qid"]: split for line in f})
    return out


def data_source(exps, qids):
    """'dev' or 'test' (or both) for a set of query ids, from the stored splits, plus the experiments."""
    splits = query_splits()
    found = sorted({splits[q] for q in qids if q in splits})
    return f"{' + '.join(found)}: {' + '.join(exps)}"


def main_input(df, exps_given):
    """The rows --main analyses, with a note on what was left out.

    Experiments with `fresh: true` (repeat_check) repeat main-run cells with new calls to measure
    run-to-run variation, so they are never pooled with the main runs. Without --exp, only the
    main_* and ladder_* experiments are used, and only their test-split queries, so dev runs
    (pilot, dev_check, methods_smoke) and ablations (whose cells can share the main runs' cell
    key, e.g. abl_simdef at N = 50) can't enter the headline figure or the H1 fit. --exp overrides
    the experiment default, for dev checks or a deliberate comparison.
    """
    with open(ROOT / "configs" / "experiments.yaml") as f:
        cfgs = yaml.safe_load(f)
    notes = []
    fresh = sorted(set(df["exp"]) & {e for e, c in cfgs.items() if c.get("fresh")})
    if fresh:
        df = df[~df["exp"].isin(fresh)]
        notes.append(f"left out {', '.join(fresh)} (fresh: true; a run-to-run check, not a main run)")
    if not exps_given:
        default = df["exp"].str.startswith(("main_", "ladder_"))
        others = sorted(set(df.loc[~default, "exp"]))
        df = df[default]
        if others:
            notes.append(f"left out {', '.join(others)} (only main_* and ladder_* by default; pass --exp to include)")
        splits = query_splits()
        is_test = df["qid"].map(splits).eq("test")
        dev_exps = sorted(set(df.loc[~is_test, "exp"]))
        df = df[is_test]
        if dev_exps:
            notes.append(f"left out dev-query rows from {', '.join(dev_exps)} (pass --exp to analyse dev runs)")
        if df.empty:
            raise SystemExit("no test-split results yet; pass --exp (for example --exp pilot dev_check) "
                             "to run --main on dev data")
    return df, notes


def dedupe_cells(df):
    """One row per cell across experiments; raises if two experiments disagree on a cell's outcome."""
    dup = df.duplicated(CELL_KEY, keep=False)
    conflicts = int((df[dup].groupby(CELL_KEY)["outcome"].nunique() > 1).sum())
    if conflicts:
        raise SystemExit(f"{conflicts} cells have different outcomes in different experiments")
    return df.drop_duplicates(CELL_KEY), int(dup.sum() - df[dup].drop_duplicates(CELL_KEY).shape[0])


def headline(df):
    """Rows whose gold tool is not in the pre-registered exclusion (configs/preregistered.yaml)."""
    return df[~df["gold"].isin(load_excluded_gold())]


def main_rows(df):
    """Rows in the main conditions only (see MAIN_CONDITION), for the main figure and H1."""
    keep = df["method"].isin(MAIN_METHODS)
    for col, allowed in MAIN_CONDITION.items():
        keep &= df[col].astype(str).isin(allowed)
    return df[keep]


# ---------- cell accuracy ----------

def cell_accuracy(df, cols=("exp", "model", "method", *COND_EXTRA, "N", "c")):
    """One row per condition: lenient and strict accuracy with 95% CIs, plus error rates."""
    cols = list(cols)
    acc = cell_table(df, "correct", cols)
    strict = cell_table(df, "correct_strict", cols).rename(
        columns={"acc": "acc_strict", "ci_lo": "strict_lo", "ci_hi": "strict_hi"}).drop(columns="n")
    rates = df.groupby(cols)[["invalid", "hallucinated", "bare"]].mean().reset_index()
    out = acc.merge(strict, on=cols).merge(rates, on=cols)
    return out.sort_values(cols).reset_index(drop=True)


def print_table(t):
    with pd.option_context("display.max_rows", 500, "display.width", 160, "display.float_format", "{:.3f}".format):
        print(t.to_string(index=False))


# ---------- main figure and H1 regression (task 18) ----------

def main_sets(df, exps_given):
    """The --main input rules applied: (full set, headline set, data-source label). Prints what was left out."""
    df, notes = main_input(df, exps_given)
    for note in notes:
        print(note)
    with open(ROOT / "configs" / "experiments.yaml") as f:
        order = list(yaml.safe_load(f))
    exps = sorted(df["exp"].unique(), key=lambda e: order.index(e) if e in order else len(order))
    df, dropped = dedupe_cells(df)
    full = main_rows(df)
    head = headline(full)
    source = data_source(exps, head["qid"].unique())
    print(f"Main conditions: {len(full)} rows ({dropped} duplicate rows across experiments dropped); "
          f"headline set {len(head)} rows, {head.qid.nunique()} queries "
          f"({full.qid.nunique() - head.qid.nunique()} excluded by configs/preregistered.yaml); {source}")
    return full, head, source


def main_analysis(df, exps_given=False):
    """Main figure and H1 on the headline set, plus H1 on the full set; writes main_* and h1_*[_full] to results/summary/."""
    full, head, source = main_sets(df, exps_given)
    SUMMARY.mkdir(parents=True, exist_ok=True)
    cells = cell_table(head, "correct", ["model", "method", "N", "c"])
    cells.to_csv(SUMMARY / "main_cells.csv", index=False, float_format="%.4f")
    main_figure(cells, SUMMARY / "main_figure.png",
                subtitle=f"{source}, {head.qid.nunique()} queries (headline set)")
    print_table(cells)
    print(f"wrote {_shown(SUMMARY / 'main_cells.csv')} and {_shown(SUMMARY / 'main_figure.png')}")

    rules = load_analysis_rules()
    print("\n==== H1, headline set ====")
    contrast = run_h1(head, "", rules, verbose=True)
    if contrast is not None and contrast["quantity"].eq("difference").any():  # needs N = 20; never extrapolated
        h1_forest(contrast, SUMMARY / "h1_forest.png",
                  subtitle=f"{head.qid.nunique()} {source.split(':')[0]} queries (headline set), "
                           "lenient scoring (fixed before the test runs)")
        print(f"wrote {_shown(SUMMARY / 'h1_forest.png')}")
    print("\n==== H1, full set (not headline) ====")
    run_h1(full, "_full", rules, verbose=False)
    strict_analysis(head, contrast, rules)


STRICT_NOTE = ("Strict accuracy counts JSON replies only; lenient (above) also scores an exact bare tool name.\n"
               "Lenient is the main number (IMPLEMENTATION_PLAN, bare-name fallback, Nov 20/23): Nano gives bare\n"
               "replies mainly on long prompts, so strict scoring mixes format adherence into the count effect.")


def strict_analysis(head, lenient, rules):
    """H1 on the headline set under strict accuracy, next to lenient; writes h1_*_strict, the side-by-side contrast,
    and main_cells_strict.csv (lenient and strict accuracy and reply-format rates per model, method, N, c)."""
    print("\n==== H1, headline set, strict accuracy (secondary) ====\n" + STRICT_NOTE)
    strict = run_h1(head.assign(correct=head["correct_strict"]), "_strict", rules, verbose=False)
    cells = cell_accuracy(head, ["model", "method", "N", "c"])
    cells.to_csv(SUMMARY / "main_cells_strict.csv", index=False, float_format="%.4f")
    if lenient is None or strict is None or not lenient["quantity"].eq("difference").any():  # needs N = 20
        print(f"wrote {_shown(SUMMARY / 'main_cells_strict.csv')}")
        return
    keep = ["count_20_150", "confusability_c4", "difference"]
    side = []
    for label, t in (("lenient", lenient), ("strict", strict)):
        t = t[(t["role"] == "primary") & t["quantity"].isin(keep)]
        side.append(t[["model", "quantity", "fit", "ame", "ci_lo", "ci_hi"]].rename(
            columns={c: f"{c}_{label}" for c in ("fit", "ame", "ci_lo", "ci_hi")}))
    both = side[0].merge(side[1], on=["model", "quantity"], how="outer")
    both["quantity"] = pd.Categorical(both["quantity"], keep)
    both = both.sort_values(["model", "quantity"]).reset_index(drop=True)
    both.to_csv(SUMMARY / "h1_contrast_lenient_vs_strict.csv", index=False, float_format="%.4f")
    show = both.assign(
        lenient=[f"{a:+.3f} [{lo:+.3f}, {hi:+.3f}]" for a, lo, hi in both[["ame_lenient", "ci_lo_lenient", "ci_hi_lenient"]].to_numpy()],
        strict=[f"{a:+.3f} [{lo:+.3f}, {hi:+.3f}]" for a, lo, hi in both[["ame_strict", "ci_lo_strict", "ci_hi_strict"]].to_numpy()])
    print("\nH1 contrast (full list, primary fit), lenient vs strict:")
    print(show[["model", "quantity", "lenient", "strict", "fit_strict"]].to_string(index=False))
    print(f"\nwrote {_shown(SUMMARY / 'h1_contrast_lenient_vs_strict.csv')} and {_shown(SUMMARY / 'main_cells_strict.csv')}")


H2_HEADER = ("==== H2, EXPLORATORY: not the pre-registered H2 analysis (task 30) ====\n"
             "Retrieve-then-select errors split into retrieval misses (gold not in the shortlist) and selection\n"
             "errors (gold in the shortlist); oracle minus retrieve-then-select on shared queries, with a paired\n"
             "bootstrap 95% CI and an exact McNemar test (only_oracle / only_rts = discordant queries).")


def h2_analysis(df, exps_given=False):
    """Exploratory H2 tables on the headline set (same input rules as --main); writes h2_exploratory*.csv."""
    _, head, source = main_sets(df, exps_given)
    print("\n" + H2_HEADER)
    split = h2_split(head)
    if split.empty:
        print("no retrieve-then-select rows in this data")
        return
    by_c = h2_by_c(split)
    SUMMARY.mkdir(parents=True, exist_ok=True)
    split.to_csv(SUMMARY / "h2_exploratory.csv", index=False, float_format="%.4f")
    by_c.to_csv(SUMMARY / "h2_exploratory_by_c.csv", index=False, float_format="%.4f")
    h2_error_bars(by_c, SUMMARY / "h2_exploratory_errors.png",
                  subtitle=f"{source}, {head.qid.nunique()} queries (headline set)")
    show = split.drop(columns=["n_paired"]).rename(columns={"retrieval_misses": "misses", "selection_errors": "selections",
                                                            "selection_share": "sel_share", "oracle_minus_rts": "orc-rts"})
    for model, t in show.groupby("model", sort=False):
        print(f"\n{model}:")
        print(t.drop(columns="model").to_string(index=False, float_format=lambda x: f"{x:.3f}", na_rep="-"))
    print("\nError split summed over N > 5 (at N <= 5 the shortlist is the whole list):")
    print(by_c.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    no_oracle = sorted(set(split.loc[split["n_paired"] == 0, "model"]))
    if no_oracle:
        print(f"no oracle runs for {', '.join(no_oracle)}: oracle columns are blank")
    print(f"\nEXPLORATORY ({source}); wrote {_shown(SUMMARY / 'h2_exploratory.csv')}, "
          f"{_shown(SUMMARY / 'h2_exploratory_by_c.csv')} and {_shown(SUMMARY / 'h2_exploratory_errors.png')}")


def _shown(path):
    """A path relative to the repo when it is inside it (it always is outside tests)."""
    try:
        return path.relative_to(ROOT)
    except ValueError:
        return path


def _fmt(e):
    return f"{e['ame']:+.3f} ({e['se']:.3f})"


def run_h1(data, suffix, rules, verbose):
    """Fit H1 per model; write h1_regression, h1_ame, h1_contrast and h1_cross_model CSVs with `suffix`.

    Returns the H1 contrast table (as written to h1_contrast), or None when no model has one.
    """
    coefs, ames, contrasts, results = [], [], [], {}
    for model, g in data.groupby("model"):
        r = results[model] = h1_regression(g, **rules)
        flag = "  FALLBACK (primary is the linear model)" if r["fell_back"] else ""
        print(f"\nH1, {model}: primary {r['primary']}{flag}  n={r['n']}, {r['clusters']} query clusters")
        if verbose:
            print(f"  {r['formula']}")
            if r["separation"]:
                print(f"  separation: {'; '.join(r['separation'])}")
            if r["boundary_cells"]:
                print("  cells at 0% or 100%: " + ", ".join(f"{m} N={n} c={c} ({v:.0%})" for m, n, c, v in r["boundary_cells"]))
        for fit in ("logit", "lpm"):
            if fit not in r["fits"]:
                if verbose:
                    print(f"  {fit}: not reported (separated)")
                continue
            role = "primary" if fit == r["primary"] else "robustness"
            f = r["fits"][fit]
            common = dict(model=model, fit=fit, role=role, fell_back=r["fell_back"], n=r["n"], clusters=r["clusters"])
            coefs.append(f["table"].assign(**common))
            ames.append(f["ame"].assign(**common))
            if f["contrast"]:
                contrasts.append(pd.DataFrame([{"quantity": k, **v} for k, v in f["contrast"].items()]).assign(**common))
            if verbose:
                wide = f["ame"].assign(cell=[_fmt(e) for _, e in f["ame"].iterrows()]).pivot(
                    index="effect", columns="method", values="cell")
                wide = wide[[m for m in ("full_list", "retrieve_select", "pooled") if m in wide.columns]].fillna("")
                print(f"  {fit} ({role}) average marginal effects, probability scale, AME (SE):")
                print("\n".join("    " + line for line in wide.to_string().splitlines()))
                k = f["contrast"] or {}
                if "count_20_150" in k:
                    print(f"  {fit} H1 contrast (full list): count N 20->150 at c = 0 {_fmt(k['count_20_150'])}, "
                          f"confusability c 0->4 {_fmt(k['confusability_c4'])}, difference "
                          f"{k['difference']['ame']:+.3f} (95% CI {k['difference']['ci_lo']:+.3f} to "
                          f"{k['difference']['ci_hi']:+.3f})")
                if f["contrast_note"]:
                    print(f"  {f['contrast_note']}")
                secondary = [f"{label} {_fmt(k[q])}" for q, label in
                             [("count_5_150", "count N 5->150 at c = 0"), ("per_doubling", "per doubling at c = 0")]
                             if q in k]
                if secondary:
                    print(f"  {fit} secondary (full list): " + ", ".join(secondary))
        if verbose:
            primary = r["fits"][r["primary"]]["table"]
            with pd.option_context("display.width", 160, "display.float_format", "{:.3f}".format):
                print(f"  {r['primary']} coefficients:")
                print(primary.to_string(index=False))

    # Cross-model comparison (H3): logistic AMEs, unless any model fell back, then linear AMEs for all.
    any_fallback = any(r["fell_back"] for r in results.values())
    use = "lpm" if any_fallback else "logit"
    why = ("a model fell back, so the linear-model AMEs are used for all models" if any_fallback
           else "no model fell back, so the logistic AMEs are used")
    rows = []
    for model, r in results.items():
        f = r["fits"][use]
        a = f["ame"].set_index(["effect", "method"])
        row = {"model": model, "fit": use, "fell_back": r["fell_back"]}
        for eff, col in [("log2N (per doubling of N)", "per_doubling_full_list"), ("c = 4 vs 0", "c4_full_list")]:
            if (eff, "full_list") in a.index:
                row[col], row[col + "_se"] = a.loc[(eff, "full_list"), "ame"], a.loc[(eff, "full_list"), "se"]
        for q, col in [("count_20_150", "count_20_150"), ("confusability_c4", "confusability_c4"),
                       ("difference", "difference"), ("count_5_150", "count_5_150"),
                       ("per_doubling", "per_doubling_full_list_c0")]:
            if f["contrast"] and q in f["contrast"]:
                row[col], row[col + "_se"] = f["contrast"][q]["ame"], f["contrast"][q]["se"]
        rows.append(row)
    cross = pd.DataFrame(rows)
    print(f"\nCross-model comparison: {why}.")
    with pd.option_context("display.width", 160, "display.float_format", "{:.3f}".format):
        print(cross.to_string(index=False))
    if not any("count_20_150" in (r["fits"][use]["contrast"] or {}) for r in results.values()):
        print(f"  {H1_CONTRAST_MISSING}" if any(r["fits"][use]["contrast_note"] == H1_CONTRAST_MISSING
                                                  for r in results.values()) else "  H1 contrast not available")

    lead = ["model", "fit", "role", "fell_back"]
    pd.concat(coefs)[lead + ["term", "coef", "se", "p", "ci_lo", "ci_hi", "n", "clusters"]].to_csv(
        SUMMARY / f"h1_regression{suffix}.csv", index=False, float_format="%.4f")
    pd.concat(ames)[lead + ["effect", "method", "ame", "se", "ci_lo", "ci_hi", "n", "clusters"]].to_csv(
        SUMMARY / f"h1_ame{suffix}.csv", index=False, float_format="%.4f")
    written = [f"h1_regression{suffix}.csv", f"h1_ame{suffix}.csv", f"h1_cross_model{suffix}.csv"]
    cross.to_csv(SUMMARY / f"h1_cross_model{suffix}.csv", index=False, float_format="%.4f")
    if contrasts:
        pd.concat(contrasts)[lead + ["quantity", "ame", "se", "ci_lo", "ci_hi", "n", "clusters"]].to_csv(
            SUMMARY / f"h1_contrast{suffix}.csv", index=False, float_format="%.4f")
        written.append(f"h1_contrast{suffix}.csv")
    print(f"\nwrote {', '.join(str(_shown(SUMMARY / w)) for w in written)}")
    return pd.concat(contrasts) if contrasts else None


# ---------- week-1 checks ----------

def checks(df):
    df = df[df.exp.isin(CHECK_EXPS)]
    print("Check 1: accuracy at N = 150, c = 0, full list (continue if below about 0.95)")
    sub = df[(df.method == "full_list") & (df.N == 150) & (df.c == 0)]
    for (exp, model), g in sub.groupby(["exp", "model"]):
        verdict = "OK" if g.correct.mean() < 0.95 else "NEAR CEILING"
        print(f"  {exp:<10} {model:<6} acc {g.correct.mean():.2f} (n={len(g)})  {verdict}")

    print("\nCheck 2: dense recall@5 on dev (continue if clearly below 1.00)")
    if "recall_at_k" in df and df["recall_at_k"].notna().any():
        # Recall is 1.00 by construction when the list is no longer than the shortlist.
        r = df[(df.retriever == "dense") & (df.k == 5) & (df.N > 5) & df.recall_at_k.notna()]
        r = r.drop_duplicates(["qid", "N", "c"])  # recall does not depend on the model
        for (N, c), g in r.groupby(["N", "c"]):
            verdict = "OK" if g.recall_at_k.mean() < 0.97 else "SATURATED"
            print(f"  N={N:<4} c={c}  recall@5 {g.recall_at_k.mean():.2f} (n={len(g)})  {verdict}")
    else:
        print("  no retrieval results yet (needs dev_check with retrieve_select)")

    print("\nCheck 3: mini-audit (continue if at most about a quarter are valid alternatives)")
    filled = AUDITS / "mini_audit_filled.csv"
    if filled.exists():
        for line in mini_audit_lines(pd.read_csv(filled), load_excluded_gold()):
            print(line)
    else:
        print(f"  not filled in yet (expected {filled.relative_to(ROOT)})")


def mini_audit_lines(a, excluded_gold):
    """Check 3's report: the original rule, three breakdowns, and the decision after the pre-registered exclusion.

    The original rule (plan §11) tightens the neighbor rule if more than about a quarter of the audited
    errors are valid alternatives. The team decided on Nov 24 to keep the rule and instead exclude the
    gold tools in configs/preregistered.yaml from headline results, so the decision line applies the
    same threshold to the errors that remain after that exclusion.
    """
    marked = a["valid_alternative"].astype(str).str.strip().str.lower()
    done = marked.isin(["yes", "no"])
    lines = [] if done.all() else [f"  {done.sum()}/{len(a)} labeled; shares below use the labeled rows only"]
    a, marked = a[done], marked[done]

    def share(mask):
        n, k = int(mask.sum()), int((marked[mask] == "yes").sum())
        return k, n, (k / n if n else float("nan"))

    def verdict(x):
        return "GO" if x <= MINI_AUDIT_THRESHOLD else "TIGHTEN"

    k, n, x = share(pd.Series(True, index=a.index))
    lines.append(f"  Original rule: {k}/{n} valid ({x:.0%}), would {verdict(x)}")
    rank = pd.to_numeric(a["pred_neighbor_rank"], errors="coerce")
    near = rank <= 4  # a prediction outside the top 4 (or missing) came from the fillers
    excluded = a["gold"].isin(excluded_gold)
    for label, mask in [("near-neighbor errors (pred_neighbor_rank <= 4)", near),
                        ("filler errors (pred_neighbor_rank > 4)", ~near),
                        ("excluding pre-registered gold tools", ~excluded)]:
        bk, bn, bx = share(mask)
        lines.append(f"    {label:<48} {bk}/{bn} valid" + (f" ({bx:.0%})" if bn else ""))
    k, n, x = share(~excluded)
    after = f"{k}/{n} valid ({x:.0%}) after exclusion."
    if verdict(x) == "GO":
        lines.append("  Decision (team, Nov 24): GO, with the gold tools in configs/preregistered.yaml excluded "
                     f"from headline results; {after}")
    else:
        lines.append("  Decision (team, Nov 24): TIGHTEN, even with the gold tools in configs/preregistered.yaml "
                     f"excluded from headline results; {after}")
    return lines


# ---------- audit sheets ----------

def make_nn_spotcheck():
    """The same 20 near-neighbor sets 01_prepare_data.py prints, as a sheet to fill in."""
    tools = load_tools()
    names = list(tools)
    with open(PROCESSED / "neighbors.json") as f:
        neighbors = json.load(f)
    sim = np.load(PROCESSED / "tool_sims.npy")
    idx = {n: i for i, n in enumerate(names)}
    rows = []
    for name in random.Random(CHECK_SEED).sample(names, 20):
        for rank, nb in enumerate(neighbors[name][:4], 1):
            rows.append({"tool": name, "tool_description": tools[name], "rank": rank, "neighbor": nb,
                         "similarity": round(float(sim[idx[name], idx[nb]]), 3),
                         "neighbor_description": tools[nb], "same_function": "", "notes": ""})
    return rows


def make_mini_audit(df):
    """Up to 30 distinct mistakes at c = 4 from the pilot and dev_check runs, with every model that made each."""
    tools = load_tools()
    names = list(tools)
    with open(PROCESSED / "neighbors.json") as f:
        neighbors = json.load(f)
    queries = {}
    for split in ("dev", "test"):
        with open(PROCESSED / f"queries_{split}.jsonl") as f:
            for line in f:
                q = json.loads(line)
                queries[q["qid"]] = q["query"]
    errs = df[(df.c == 4) & (df.outcome == "wrong") & df.exp.isin(MINI_AUDIT_EXPS)]
    if errs.empty:
        raise SystemExit("no errors at c = 4 in pilot or dev_check results")
    # One judgment per distinct mistake (query, wrong tool), listing every model and condition that made it.
    errs = errs.assign(cond=errs.method + "@N" + errs.N.astype(str))
    mistakes = (errs.groupby(["qid", "gold", "pred"])
                .agg(models=("model", lambda m: ",".join(sorted(set(m)))),
                     conditions=("cond", lambda c: ",".join(sorted(set(c)))),
                     n_rows=("model", "size"))
                .reset_index())
    sample = mistakes.sample(n=min(MINI_AUDIT_SIZE, len(mistakes)), random_state=AUDIT_SEED)
    rows = []
    for _, e in sample.iterrows():
        nn_rank = neighbors[e.gold].index(e.pred) + 1 if e.pred in neighbors[e.gold] else None
        rows.append({"qid": e.qid, "query": queries.get(e.qid, ""), "gold": e.gold,
                     "gold_description": tools[e.gold], "pred": e.pred,
                     "pred_description": tools.get(e.pred, ""), "pred_neighbor_rank": nn_rank,
                     "models": e.models, "conditions": e.conditions, "n_rows": e.n_rows,
                     "valid_alternative": "", "notes": ""})
    print(f"{len(mistakes)} distinct mistakes at c = 4 ({len(errs)} error rows); sampled {len(rows)}")
    return rows


def refuse_overwrite(name, force):
    """Stop before building a sheet that would replace one already on disk (it may be half filled in)."""
    path = AUDITS / f"{name}.csv"
    if path.exists() and not force:
        raise SystemExit(f"{path.relative_to(ROOT)} already exists; pass --force to overwrite it")


def write_sheet(name, rows):
    AUDITS.mkdir(exist_ok=True)
    path = AUDITS / f"{name}.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path.relative_to(ROOT)} ({len(rows)} rows); save the filled copy as audits/{name}_filled.csv")


# ---------- error analysis (task 19) ----------

def error_analysis(df, exps_given=False, out_dir=None):
    """Error-analysis tables (src/errors.py) on the --main rows: the headline set, plus full-set versions.

    Takes its rows from main_sets, the same input rules as --main and --h2 (main_* and ladder_*
    experiments on test-split queries, fresh runs left out, duplicate cells dropped, main conditions
    only), so the error tables and the H1 analysis always describe the same rows. Writes
    errors_<table>.csv and errors_<table>_full.csv.
    """
    out_dir = Path(out_dir) if out_dir else SUMMARY
    full, head, source = main_sets(df, exps_given)
    names = list(load_tools())
    with open(PROCESSED / "neighbors.json") as f:
        neighbors = json.load(f)
    excluded = load_excluded_gold()
    out_dir.mkdir(parents=True, exist_ok=True)
    for label, data, suffix in (("headline set", head, ""), ("full set (not headline)", full, "_full")):
        tables, unexpected = error_tables(data, neighbors, names, excluded)
        for name, t in tables.items():
            t.to_csv(out_dir / f"errors_{name}{suffix}.csv", index=False, float_format="%.4f")
        if unexpected:
            print(f"WARNING ({label}): {unexpected} wrong picks rank within the gold tool's top {TOP_EXCLUDE} "
                  "neighbors but above c; fillers never come from there, so check the lists")
        if suffix:
            continue
        print(f"\n==== Error analysis, {label}: {len(data)} rows, {data.qid.nunique()} queries; {source} ====")
        print("\nWrong answers by source, pooled over N (near_neighbor_share vs chance_share: "
              "do the inserted look-alikes attract errors?)")
        print_table(tables["source_pooled"])
        print("\nMost frequent confusions")
        print_table(tables["pairs"].head(10))
        print("\nAccuracy by word-overlap stratum")
        print_table(tables["stratum"])
        print("\nFull-list accuracy by gold position decile, N = 20 to 150 pooled")
        print_table(tables["position"][tables["position"]["N"] == "20+"])
    print(f"\nwrote errors_*.csv and errors_*_full.csv to {_shown(out_dir)}")


# ---------- main ----------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checks", action="store_true", help="week-1 go/no-go checks")
    ap.add_argument("--main", action="store_true", help="main figure and H1 regression on the headline set")
    ap.add_argument("--h2", action="store_true",
                    help="exploratory H2 tables on the headline set (the pre-registered H2 analysis is task 30)")
    ap.add_argument("--errors", action="store_true", help="error-analysis tables (task 19), on the --main rows")
    ap.add_argument("--make-audit", choices=["nn_spotcheck", "mini_audit"])
    ap.add_argument("--exp", nargs="*", help="limit to these experiments")
    ap.add_argument("--force", action="store_true", help="let --make-audit overwrite an existing sheet")
    args = ap.parse_args()

    if args.make_audit:
        refuse_overwrite(args.make_audit, args.force)
    if args.make_audit == "nn_spotcheck":
        write_sheet("nn_spotcheck", make_nn_spotcheck())
        return
    df = load_results(args.exp)
    if args.make_audit == "mini_audit":
        write_sheet("mini_audit", make_mini_audit(df))
        return
    if args.checks:
        checks(df)
        return
    if args.main:
        main_analysis(df, exps_given=bool(args.exp))
        return
    if args.h2:
        h2_analysis(df, exps_given=bool(args.exp))
        return
    if args.errors:
        error_analysis(df, exps_given=bool(args.exp))
        return

    SUMMARY.mkdir(parents=True, exist_ok=True)
    t = cell_accuracy(df)
    t.to_csv(SUMMARY / "cell_accuracy_full.csv", index=False, float_format="%.4f")
    print("full set (not headline)")
    print_table(t)
    print(f"\nwrote {(SUMMARY / 'cell_accuracy_full.csv').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
