"""Produce every table and figure from the committed results files.

    python scripts/05_analyze.py                         # cell accuracy, full set (cell_accuracy_full.csv)
    python scripts/05_analyze.py --checks                # week-1 go/no-go checks
    python scripts/05_analyze.py --main                  # main figure and H1 regression (headline set, test split)
    python scripts/05_analyze.py --main --exp pilot dev_check   # the same on dev runs, on purpose
    python scripts/05_analyze.py --h2                    # exploratory H2 tables (miss vs selection, oracle vs rts)
    python scripts/05_analyze.py --errors                # error-analysis tables (task 19), same rows as --main
    python scripts/05_analyze.py --part-a                # task 30 part A: all of the following, in order
    python scripts/05_analyze.py --covariates            #   pre-registered covariate refits (C(c) x query_margin_4, ...)
    python scripts/05_analyze.py --h2-prereg             #   H2: recall@k, error split, oracle McNemar (Holm), abl_retriever
    python scripts/05_analyze.py --h3                    #   H3: size ladder (Nano, Super, Ultra; Qwen alongside)
    python scripts/05_analyze.py --h4                    #   H4 and H4b from abl_desc (with reused main cells), leakage checks
    python scripts/05_analyze.py --h5                    #   H5 from abl_length vs unpadded N = 20 and 150
    python scripts/05_analyze.py --robustness            #   filler seed, abl_simdef, logistic vs linear
    python scripts/05_analyze.py --paired                #   plan §11.6: McNemar tests for the main figure (Holm)
    Each part A table that depends on the query set also gets a full-set copy, <name>_full.csv.
    python scripts/05_analyze.py --audit                 # task 30 part B: audit agreement, valid-alternative rates, rescored H1
    python scripts/05_analyze.py --make-audit nn_spotcheck
    python scripts/05_analyze.py --make-audit mini_audit   # add --force to overwrite an existing sheet
    python scripts/05_analyze.py --make-audit ambiguity    # task 29: 150 errors at c = 4, blind sheet plus key

Reads results/*.jsonl.gz only (no API calls) and writes to results/summary/ and audits/.
Audit sheets are written as audits/<name>.csv; fill in a copy saved as audits/<name>_filled.csv.
The ambiguity sheet is labelled by two raters, each in their own copy, audits/ambiguity_filled_<rater>.csv.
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
from src.figures import MODEL_ORDER, h1_forest, h2_error_bars, main_figure  # noqa: E402
from src.stats import H1_CONTRAST_MISSING, N_BOOT, cell_table, h1_regression, h2_by_c, h2_split  # noqa: E402
from src.task30 import (COVARIATES, STRATUM_CUT, _rng, ablation_rows, cells, covariate_refit, did_contrastive_examples,  # noqa: E402
                        filler_sim_refit, h2_recovery, h3_table, hallucinations_in_padding, holm, leakage_table,
                        paired, penalty_by_variant, per_query, query_covariates, recall_by_n, retriever_table)

PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
SUMMARY = RESULTS / "summary"
AUDITS = ROOT / "audits"
CHECK_SEED = 2  # same seed 01_prepare_data.py uses to print the spot-check sets
AUDIT_SEED = 0
MINI_AUDIT_EXPS = ("pilot", "dev_check")
MINI_AUDIT_SIZE = 30
MINI_AUDIT_THRESHOLD = 0.25  # plan §11: at most about a quarter valid alternatives
# Task 29 (ambiguity audit), the rule agreed on Dec 9-10: wrong full-list answers at c = 4 in the main
# runs, headline set, one item per distinct (qid, gold, pred) mistake; 30 items per N, drawn in N order,
# skipping mistakes already drawn at a smaller N.
AMBIGUITY_EXPS = ("main_full_qwen", "ladder_full", "ladder_ultra")
AMBIGUITY_NS = (5, 20, 50, 100, 150)
AMBIGUITY_PER_N = 30
PAIR = ["qid", "gold", "pred"]
# What raters see. Models, N and the neighbor rank go to the key file only, so labels are blind to them.
AMBIGUITY_SHEET_COLS = ["qid", "query", "gold", "gold_description", "pred", "pred_description",
                        "valid_alternative", "notes"]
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
                subtitle=f"{head.qid.nunique()} {source.split(':')[0]} queries (headline set)")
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
                  subtitle=f"{head.qid.nunique()} {source.split(':')[0]} queries (headline set)")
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


def ambiguity_errors(df):
    """The task 29 pool: wrong full-list answers at c = 4 in AMBIGUITY_EXPS, after the --main input rules.

    main_sets applies the same steps as --main (test split, deduplicated cells, main conditions, and the
    headline set without the pre-registered web-search gold tools). Answers that pick a web-search tool
    stay in, so their valid-alternative rate can be reported separately.
    """
    missing = sorted(set(AMBIGUITY_EXPS) - set(df["exp"]))
    if missing:
        raise SystemExit(f"no results for {', '.join(missing)}")
    _, head, _ = main_sets(df[df["exp"].isin(AMBIGUITY_EXPS)], exps_given=False)
    return head[(head["method"] == "full_list") & (head["c"] == 4) & (head["outcome"] == "wrong")]


def draw_ambiguity(errs, per_n=AMBIGUITY_PER_N, seed=AUDIT_SEED, ns=AMBIGUITY_NS):
    """Stratified by N with no repeats: per_n distinct mistakes at each N in ns, in order.

    A mistake already drawn at a smaller N is skipped, since the same mistake often recurs at several N.
    Each N's pool is sorted before sampling, so the draw depends only on the results and the seed.
    Returns the drawn (qid, gold, pred) pairs with the N they were drawn at (drawn_at_N).
    """
    taken, parts = set(), []
    for n in ns:
        pool = errs.loc[errs["N"] == n, PAIR].drop_duplicates().sort_values(PAIR)
        pool = pool[[p not in taken for p in pool.itertuples(index=False, name=None)]].reset_index(drop=True)
        if len(pool) < per_n:
            print(f"  only {len(pool)} new mistakes at N = {n} (wanted {per_n}); taking all of them")
        pick = pool.sample(n=min(per_n, len(pool)), random_state=seed)
        taken |= set(pick.itertuples(index=False, name=None))
        parts.append(pick.assign(drawn_at_N=n))
    return pd.concat(parts, ignore_index=True)


def make_ambiguity_audit(df):
    """Task 29: the blind rater sheet and its key, as two lists of rows in the same (shuffled) order."""
    tools = load_tools()
    with open(PROCESSED / "neighbors.json") as f:
        neighbors = json.load(f)
    queries = _load_queries().set_index("qid")["query"]
    web = load_excluded_gold()
    errs = ambiguity_errors(df)
    pool = errs.drop_duplicates(PAIR)
    drawn = draw_ambiguity(errs).sample(frac=1, random_state=AUDIT_SEED)  # shuffle, so N order is hidden
    # Every error row of a drawn mistake (any model, any N) is covered by its one label.
    made = (errs.groupby(PAIR)
            .agg(models=("model", lambda m: ",".join(sorted(set(m)))),
                 Ns=("N", lambda n: ",".join(str(v) for v in sorted(set(n)))),
                 n_rows=("model", "size"))
            .reset_index())
    drawn = drawn.merge(made, on=PAIR, how="left", validate="one_to_one")
    sheet, key = [], []
    for e in drawn.itertuples(index=False):
        sheet.append({"qid": e.qid, "query": queries.get(e.qid, ""), "gold": e.gold,
                      "gold_description": tools[e.gold], "pred": e.pred,
                      "pred_description": tools.get(e.pred, ""), "valid_alternative": "", "notes": ""})
        rank = neighbors[e.gold].index(e.pred) + 1 if e.pred in neighbors[e.gold] else None
        key.append({"qid": e.qid, "gold": e.gold, "pred": e.pred, "drawn_at_N": e.drawn_at_N, "Ns": e.Ns,
                    "models": e.models, "n_rows": e.n_rows, "pred_neighbor_rank": rank,
                    "pred_web_search": "yes" if e.pred in web else "no"})
    n_web = int(pool["pred"].isin(web).sum())
    print(f"{len(pool)} distinct mistakes at c = 4 ({len(errs)} error rows; {n_web} pick a web-search tool); "
          f"sampled {len(sheet)}: " + ", ".join(f"N = {n}: {(drawn.drawn_at_N == n).sum()}" for n in AMBIGUITY_NS))
    return sheet, key


def refuse_overwrite(name, force):
    """Stop before building a sheet that would replace one already on disk (it may be half filled in)."""
    path = AUDITS / f"{name}.csv"
    if path.exists() and not force:
        raise SystemExit(f"{path.relative_to(ROOT)} already exists; pass --force to overwrite it")


def write_sheet(name, rows, note=None):
    AUDITS.mkdir(exist_ok=True)
    path = AUDITS / f"{name}.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path.relative_to(ROOT)} ({len(rows)} rows); "
          + (note or f"save the filled copy as audits/{name}_filled.csv"))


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


# ---------- task 30, part A: covariates and H2 to H5 (the audit rescoring is part B) ----------

# Every part A table that depends on the query set has a full-set copy (<name>_full.csv) next to the headline
# one, as configs/preregistered.yaml requires ("a full-set table is reported alongside"). part_a_runs() runs each
# analysis once on the headline set and once on the full set; this flag tells the shared helpers which.
_SET = {"full": False}
SET_INDEPENDENT = {"covariates_per_query.csv", "h4_leakage.csv"}  # per query or per tool: no headline/full split


def _full():
    return _SET["full"]


def _set_rows(df):
    """The headline set, or every query when running the full-set pass."""
    return df if _full() else headline(df)


def _main_set(df, exps_given):
    """main_sets' (rows, source) for the current pass: the headline set, or the full set."""
    full, head, source = main_sets(df, exps_given)
    return (full if _full() else head), source


def _write(t, name, out_dir=None):
    """Write a part A table; in the full-set pass as <name>_full.csv (set-independent tables only once).

    Values within 5e-5 of zero are written as 0, so float noise can't print as -0.0000 on one machine
    and 0.0000 on another.
    """
    out_dir = Path(out_dir) if out_dir else SUMMARY
    if _full():
        if name in SET_INDEPENDENT:
            return None
        name = name.replace(".csv", "_full.csv")
    out_dir.mkdir(parents=True, exist_ok=True)
    t = t.copy()
    for col in t.select_dtypes(include="float").columns:
        t[col] = t[col].mask(t[col].abs() < 5e-5, 0.0)
    t.to_csv(out_dir / name, index=False, float_format="%.4f")
    return str(_shown(out_dir / name))


def _wrote(written):
    return ", ".join(w for w in written if w)


def _ci(m, lo, hi):
    return f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def _load_cfgs():
    with open(ROOT / "configs" / "experiments.yaml") as f:
        return yaml.safe_load(f)


def _load_queries():
    rows = []
    for split in ("dev", "test"):
        with open(PROCESSED / f"queries_{split}.jsonl") as f:
            rows += [json.loads(line) for line in f]
    return pd.DataFrame(rows)


def _h1_fits(head, rules):
    """The H1 regression per model on the given rows (the --main fits), keyed by model."""
    return {model: h1_regression(g, **rules) for model, g in head.groupby("model")}


def _ablation(df, exp, label):
    """An ablation's test-split rows (headline or full set) with its reused main cells; None (with a message) if it hasn't run."""
    if exp not in set(df["exp"]):
        print(f"{label}: no results/{exp}.jsonl.gz yet, so this analysis is skipped")
        return None
    rows, reused, missing = ablation_rows(df, exp, _load_cfgs(), PROCESSED)
    if missing:
        raise SystemExit(f"{exp}: {missing} of {reused} reused cells are missing from the referenced results "
                         "(reuse gap); complete those runs first")
    rows = rows[rows["qid"].map(query_splits()).eq("test")]
    head = _set_rows(rows)
    print(f"{label}: {exp}, {len(head)} rows ({reused} reused cells read from {', '.join(_load_cfgs()[exp].get('reuse', [])) or '-'}), "
          f"{head.qid.nunique()} queries ({'full' if _full() else 'headline'} set)")
    return head


def covariate_table():
    """The pre-registered confusability covariates for every dev and test query (configs/preregistered.yaml)."""
    tools = load_tools()
    with open(PROCESSED / "neighbors.json") as f:
        neighbors = json.load(f)
    with open(PROCESSED / "query_emb_ids.json") as f:
        query_ids = json.load(f)
    return query_covariates(_load_queries(), list(tools), neighbors, np.load(PROCESSED / "query_emb_bge.npy"),
                            query_ids, np.load(PROCESSED / "tool_emb_bge.npy"), np.load(PROCESSED / "tool_sims.npy"))


COVARIATE_SCALE_NOTE = (
    "The separation rule's |coef| > 10 threshold is scale-dependent: the margins span about -0.13 to 0.24 (SD 0.08),\n"
    "so a moderate per-SD effect has a raw-unit coefficient above 10 and the rule sends the primary fit to the\n"
    "linear model without any separation (the logistic fits converge with small SEs). The primary analysis applies\n"
    "the rule as pre-registered; the sensitivity analysis applies the same thresholds to the covariate standardized\n"
    "per SD over queries, a reparameterization that leaves the logistic fit and its probability-scale effects unchanged.")


def covariate_analysis(df, exps_given=False, out_dir=None):
    """The pre-registered covariate refits (task 30): C(c) x query_margin_4 (primary), query_margin_1, gold_neighbor_sim,
    plus plan §11.3's + max_filler_sim check for count. Same rows as --main (headline set).

    Primary: the separation rule exactly as pre-registered (raw covariate units). Sensitivity: the same rule with the
    covariate standardized per SD over queries (see COVARIATE_SCALE_NOTE). covariate_gaps.csv puts the two
    probability-scale gaps (c penalty at the covariate's 25th minus 75th percentile) side by side.
    """
    head, source = _main_set(df, exps_given)
    rules = load_analysis_rules()
    cov = covariate_table()
    data = head.merge(cov[["qid", *COVARIATES]], on="qid", how="left")
    if data[list(COVARIATES)].isna().any().any():
        raise SystemExit("some queries have no covariate values (missing embeddings)")
    terms, effects, filler, gaps = [], [], [], []
    print("\n==== Covariate refits (pre-registered; separate from the primary H1 model) ====")
    print(COVARIATE_SCALE_NOTE)
    for model, g in data.groupby("model"):
        for covariate in COVARIATES:
            role = {"query_margin_4": "primary", "query_margin_1": "sensitivity"}.get(covariate, "secondary")
            per_q = g.drop_duplicates("qid")[covariate]
            z = g.assign(**{covariate: (g[covariate] - per_q.mean()) / per_q.std()})
            fits = {"primary (rule as pre-registered)": (covariate_refit(g, covariate, rules), "raw"),
                    "sensitivity (rule per SD)": (covariate_refit(z, covariate, rules), "per SD")}
            gap_rows = {}
            for analysis, (r, units) in fits.items():
                common = dict(model=model, covariate=covariate, role=role, analysis=analysis, units=units,
                              fit=r["fit"], fell_back=r["fell_back"], n=r["n"], clusters=r["clusters"])
                terms.append(r["terms"].assign(**common))
                effects.append(r["effects"].assign(**common))
                gap_rows[analysis] = r["effects"][r["effects"]["at"] == "q25 minus q75"].set_index("effect").assign(fit=r["fit"])
            (pa, p), (sa, s) = gap_rows.items()
            for effect in p.index:
                gaps.append({"model": model, "covariate": covariate, "role": role, "effect": effect,
                             "primary_fit": p.loc[effect, "fit"], "primary_gap": p.loc[effect, "ame"],
                             "primary_lo": p.loc[effect, "ci_lo"], "primary_hi": p.loc[effect, "ci_hi"],
                             "sensitivity_fit": s.loc[effect, "fit"], "sensitivity_gap": s.loc[effect, "ame"],
                             "sensitivity_lo": s.loc[effect, "ci_lo"], "sensitivity_hi": s.loc[effect, "ci_hi"]})
        f = filler_sim_refit(g, rules)
        filler.append({"model": model, "n": f["n"], "clusters": f["clusters"], "dropped_rows": f["dropped"],
                       "fit": f["with"]["fit"], "per_doubling_c0_without": f["without"]["ame"],
                       "per_doubling_c0_without_se": f["without"]["se"], "per_doubling_c0_with": f["with"]["ame"],
                       "per_doubling_c0_with_se": f["with"]["se"], **{f"max_filler_sim_{k}": v for k, v in f["coef"].items()}})
    lead = ["model", "covariate", "role", "analysis", "units", "fit", "fell_back"]
    gaps = pd.DataFrame(gaps)
    t = pd.concat(terms)
    written = [
        _write(cov, "covariates_per_query.csv", out_dir),
        _write(t[lead + ["term", "coef", "se", "p", "ci_lo", "ci_hi", "n", "clusters"]], "covariate_terms.csv", out_dir),
        _write(pd.concat(effects)[lead + ["effect", "at", "covariate_value", "ame", "se", "ci_lo", "ci_hi", "n", "clusters"]],
               "covariate_effects.csv", out_dir),
        _write(gaps, "covariate_gaps.csv", out_dir),
        _write(pd.DataFrame(filler), "covariate_filler_sim.csv", out_dir)]
    print("\nc penalty at the covariate's 25th minus 75th percentile (probability scale; negative: larger penalty at "
          "smaller margins), primary vs sensitivity:")
    show = gaps.assign(primary=[_ci(*v) for v in gaps[["primary_gap", "primary_lo", "primary_hi"]].to_numpy()],
                       sensitivity=[_ci(*v) for v in gaps[["sensitivity_gap", "sensitivity_lo", "sensitivity_hi"]].to_numpy()])
    print_table(show[["model", "covariate", "effect", "primary_fit", "primary", "sensitivity_fit", "sensitivity"]])
    print("\nInteraction terms (prediction: positive C(c)[T.4]:query_margin_4; sensitivity coefficients are per SD):")
    print_table(t[t["term"].str.startswith("C(c)")][["model", "covariate", "analysis", "fit", "term", "coef", "se", "p"]])
    print("\nCount effect with and without max_filler_sim (plan §11.3; rows with no filler dropped from both fits):")
    print_table(pd.DataFrame(filler)[["model", "fit", "dropped_rows", "per_doubling_c0_without", "per_doubling_c0_with",
                                      "max_filler_sim_coef", "max_filler_sim_p"]])
    print(f"\n{source}; wrote {_wrote(written)}")


def h2_prereg_analysis(df, exps_given=False, out_dir=None):
    """H2 (task 30): recall@k by N, the miss/selection split with Holm-adjusted McNemar (oracle vs retrieve-then-select),
    how much of the count and confusability losses retrieval recovers, and abl_retriever's accuracy vs recall."""
    head, source = _main_set(df, exps_given)
    print("\n==== H2 (pre-registered analysis, task 30) ====")
    written = []
    rts = head[(head["method"] == "retrieve_select") & (head["retriever"] == "dense")]
    recall = recall_by_n(rts, ("h2_recall",))
    written.append(_write(recall, "h2_recall.csv", out_dir))
    print("\nDense recall@5 by N and c (one value per query and list; it does not depend on the model):")
    print_table(recall)

    split = h2_split(head)
    split["mcnemar_p_holm"] = holm(split["mcnemar_p"].astype(float))
    by_c = h2_by_c(split)
    written += [_write(split, "h2_split.csv", out_dir), _write(by_c, "h2_split_by_c.csv", out_dir)]
    show = split[split["n_paired"] > 0]
    if len(show):
        print("\nOracle minus retrieve-then-select (paired, exact McNemar; Holm over the "
              f"{show['mcnemar_p'].notna().sum()} tests in this table):")
        print_table(show[["model", "N", "c", "rts_acc", "oracle_acc", "oracle_minus_rts", "ci_lo", "ci_hi",
                          "only_oracle", "only_rts", "mcnemar_p", "mcnemar_p_holm"]])
    print("\nError split summed over N > 5 (at N <= 5 the shortlist is the whole list):")
    print_table(by_c)

    rules = load_analysis_rules()
    results = _h1_fits(head, rules)
    fits = {m: (r["fits"][r["primary"]]["fit"], r["fits"][r["primary"]]["logistic"]) for m, r in results.items()}
    recovery = h2_recovery(fits, {m: r["data"] for m, r in results.items()})
    written.append(_write(recovery, "h2_recovery.csv", out_dir))
    print("\nRecovery (primary H1 fit): each effect on full list and on retrieve-then-select, and rts minus full list "
          "(joint SE); recovered = 1 - rts/full list")
    print_table(recovery[["model", "fit", "quantity", "full_list", "retrieve_select", "rts_minus_full",
                          "rts_minus_full_lo", "rts_minus_full_hi", "recovered"]])

    abl = _ablation(df, "abl_retriever", "\nRetriever ablation")
    if abl is not None:
        t = retriever_table(abl, ("h2_retriever",))
        written.append(_write(t, "h2_retriever.csv", out_dir))
        print_table(t[["retriever", "k", "N", "c", "n", "acc", "recall_at_k", "acc_given_hit", "selection_share"]])
        r = np.corrcoef(t["recall_at_k"], t["acc"])[0, 1]
        print(f"correlation of accuracy with recall@k across the {len(t)} cells: {r:.3f}")
    print(f"\n{source}; wrote {_wrote(written)}")


def h3_analysis(df, exps_given=False, out_dir=None):
    """H3 (task 30): the per-doubling effect at c = 0 and the c = 4 penalty (full list) across Nano, Super, Ultra,
    with pairwise differences on joint SEs; Qwen alongside, not a size point."""
    head, source = _main_set(df, exps_given)
    print("\n==== H3 (task 30): size ladder, full list, primary H1 fits ====")
    per, pairs = h3_table(_h1_fits(head, load_analysis_rules()))
    written = [_write(per, "h3_models.csv", out_dir), _write(pairs, "h3_pairs.csv", out_dir)]
    print_table(per[["model", "fit", "size_point", "per_doubling_c0", "per_doubling_c0_lo", "per_doubling_c0_hi",
                     "c4_penalty", "c4_penalty_lo", "c4_penalty_hi"]])
    print("\nPairwise, smaller minus larger (negative per-doubling difference: the smaller model loses accuracy faster):")
    print_table(pairs)
    print(f"\n{source}; wrote {_wrote(written)}")


def _bge_embed_fn():
    """Embed texts as bge queries (with its retrieval instruction), offline; None if the model isn't cached here."""
    import os

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    try:
        from sentence_transformers import SentenceTransformer

        from src.embed import MODELS, query_texts
        model = SentenceTransformer(MODELS["bge"], local_files_only=True)
    except Exception as err:  # not downloaded on this machine
        print(f"bge model not available offline ({type(err).__name__}); the max_bge_sim column is left empty")
        return None
    return lambda texts: np.asarray(model.encode(query_texts(texts), normalize_embeddings=True, convert_to_numpy=True))


def h4b_variant_strata(d):
    """H4b by per-variant overlap strata (primary): the DiD with strata from the overlap of each query with the
    contrastive, then the examples, description of its gold tool, using the strata's own cut-point.

    Primary because the plans say H4b is reported "by query-to-description word overlap computed per variant"
    (implementation plan §11.4; added to both plans on Nov 24, before v1-frozen and before abl_desc ran on Dec 9):
    MetaTool's queries were generated from the original descriptions, and the examples text could paraphrase
    them. h4b_did.csv, with the stored original-description strata, is the secondary table."""
    from src.data import overlap
    from src.task30 import stratum_of, variant_strata
    q = _load_queries()
    stored = q["overlap"].map(stratum_of)
    if not (stored == q["stratum"]).all():
        raise SystemExit(f"STRATUM_CUT = {STRATUM_CUT:.5f} doesn't reproduce the stored strata of "
                         f"{int((stored != q['stratum']).sum())} queries")
    q = q[q["qid"].isin(set(d["qid"]))]
    out = []
    for variant in ("contrastive", "examples"):
        with open(PROCESSED / f"descriptions_{variant}.json") as f:
            strata = variant_strata(q, json.load(f), overlap)
        t = did_contrastive_examples(d.assign(stratum=d["qid"].map(strata)), ("h4b_did_variant", variant))
        out.append(t.assign(strata_from=variant))
    t = pd.concat(out, ignore_index=True)
    return t[["strata_from"] + [c for c in t.columns if c != "strata_from"]]


def h4_analysis(df, out_dir=None):
    """H4 and H4b (task 30), from abl_desc plus its reused original-description cells (main_full_qwen)."""
    print("\n==== H4 and H4b (task 30): description variants, Qwen, full list ====")
    d = _ablation(df, "abl_desc", "Description ablation")
    if d is None:
        return
    order = {k: i for i, k in enumerate(("terse", "original", "contrastive", "examples"))}
    acc = cells(d, ["desc", "N", "c"], ("h4_acc",))
    for value in ("hallucinated", "invalid"):
        acc[value] = d.groupby(["desc", "N", "c"])[value].mean().to_numpy()
    acc = acc.sort_values(["N", "c", "desc"], key=lambda s: s.map(order) if s.name == "desc" else s)
    pen = penalty_by_variant(d, ("h4_penalty",)).sort_values(["N", "desc"], key=lambda s: s.map(order) if s.name == "desc" else s)
    did = did_contrastive_examples(d, ("h4b_did",))
    did_v = h4b_variant_strata(d)
    hall = (d.groupby(["desc", "c"]).agg(rows=("hallucinated", "size"), hallucinated=("hallucinated", "sum"),
                                         rate=("hallucinated", "mean")).reset_index().astype({"hallucinated": int})
            .sort_values(["c", "desc"], key=lambda s: s.map(order) if s.name == "desc" else s))
    with open(PROCESSED / "descriptions_examples.json") as f:
        examples = json.load(f)
    with open(PROCESSED / "query_emb_ids.json") as f:
        query_ids = json.load(f)
    from src.data import overlap
    raw = ROOT / "data" / "raw" / "all_clean_data.csv"
    if raw.exists():
        match = pd.read_csv(raw)["Query"].astype(str).tolist()
        match_label = f"the {len(match)} MetaTool queries in data/raw/all_clean_data.csv"
    else:
        match = None
        match_label = (f"the {len(_load_queries())} dev and test queries (data/raw/all_clean_data.csv not found; "
                       "see the README for the pinned MetaTool commit)")
    leak = leakage_table(examples, _load_queries(), overlap, _bge_embed_fn(), np.load(PROCESSED / "query_emb_bge.npy"),
                         query_ids, match_queries=match)
    written = [_write(acc, "h4_accuracy.csv", out_dir), _write(pen, "h4_penalty.csv", out_dir),
               _write(did, "h4b_did.csv", out_dir), _write(did_v, "h4b_did_variant_strata.csv", out_dir),
               _write(hall, "h4_hallucination.csv", out_dir),
               _write(leak, "h4_leakage.csv", out_dir)]
    print("\nAccuracy by description variant:")
    print_table(acc)
    print("\nc = 4 penalty (c4 minus c0, paired) by variant, and minus the original's (H4: contrastive/examples above 0, terse below):")
    print_table(pen)
    print("\nH4b (primary): (contrastive - examples) at c = 4 minus at c = 0, per query (positive: boundaries help where "
          "their look-alikes are listed), with strata from each query's overlap with that variant's own description "
          "(same Jaccard and cut-points as the strata):")
    print_table(did_v)
    print("\nH4b secondary: pooled over N, with the original description's strata (the stored `stratum`):")
    print_table(did[did["N"] == "pooled"])
    print("\nHallucinated replies by variant and c (N = 20 and 100 pooled):")
    print_table(hall)
    has_q = leak[leak["n_queries"] > 0]
    print(f"\nLeakage: {int(leak['exact_matches'].sum())} of {int(leak['n_examples'].sum())} example requests exactly match "
          f"one of {match_label} (case and whitespace normalized); {int(leak['exact_matches_study'].sum())} match one of "
          f"the study's dev and test queries. Per tool with test or dev "
          f"queries ({len(has_q)}): max word overlap median {has_q['max_word_overlap'].median():.3f}, max "
          f"{has_q['max_word_overlap'].max():.3f}" + (f"; max bge similarity median {has_q['max_bge_sim'].median():.3f}, max "
                                                       f"{has_q['max_bge_sim'].max():.3f}" if has_q['max_bge_sim'].notna().any() else ""))
    print_table(has_q.sort_values("max_word_overlap", ascending=False).head(5)[
        ["tool", "max_word_overlap", "max_bge_sim", "closest_example", "closest_query"]])
    print(f"\nwrote {_wrote(written)}")


def h5_analysis(df, out_dir=None):
    """H5 (task 30): padded N = 20 (abl_length) against unpadded N = 20 and N = 150 (main_full_qwen), same queries."""
    print("\n==== H5 (task 30): prompt length control, Qwen, full list ====")
    padded = _ablation(df, "abl_length", "Length control")
    if padded is None:
        return
    main = _set_rows(df[(df["exp"] == "main_full_qwen") & df["N"].isin([20, 150]) & df["c"].isin([0, 4])])
    main = main[main["qid"].map(query_splits()).eq("test") & main["qid"].isin(set(padded["qid"]))]
    d = pd.concat([padded.assign(cond="padded_20"),
                   main.assign(cond=np.where(main["N"] == 20, "plain_20", "plain_150"))], ignore_index=True)
    acc = cells(d, ["cond", "c"], ("h5_acc",))
    acc["hallucinated"] = d.groupby(["cond", "c"])["hallucinated"].mean().to_numpy()
    tests = []
    for c in (0, 4):
        for a, b in (("padded_20", "plain_150"), ("padded_20", "plain_20")):
            tests.append({"c": c, "a": a, "b": b, **paired(d, {"cond": a, "c": c}, {"cond": b, "c": c}, ("h5", a, b, c))})
    tests = pd.DataFrame(tests)
    tests["mcnemar_p_holm"] = holm(tests["mcnemar_p"])
    share = []
    for c in (0, 4):
        q = {k: per_query(d, {"cond": k, "c": c}) for k in ("plain_20", "padded_20", "plain_150")}
        shared = q["plain_20"].index.intersection(q["padded_20"].index).intersection(q["plain_150"].index)
        m = np.column_stack([q[k][shared].to_numpy() for k in ("plain_20", "padded_20", "plain_150")])
        draws = _rng("h5_share", c).integers(0, len(m), size=(N_BOOT, len(m)))
        means = m[draws].mean(axis=1)
        ratio = (means[:, 0] - means[:, 1]) / (means[:, 0] - means[:, 2])
        point = (m[:, 0].mean() - m[:, 1].mean()) / (m[:, 0].mean() - m[:, 2].mean())
        lo, hi = np.nanpercentile(ratio, [2.5, 97.5])
        share.append({"c": c, "n": len(m), "length_share_of_count_effect": point, "ci_lo": lo, "ci_hi": hi})
    share = pd.DataFrame(share)
    pad_text = {}
    with open(PROCESSED / "padding.jsonl") as f:
        for line in f:
            p = json.loads(line)
            pad_text[p["pid"]] = p["text"]
    hall = hallucinations_in_padding(padded, pad_text)
    written = [_write(acc, "h5_accuracy.csv", out_dir), _write(tests, "h5_paired.csv", out_dir),
               _write(share, "h5_length_share.csv", out_dir), _write(hall, "h5_padding_hallucinations.csv", out_dir)]
    print_table(acc)
    print("\nPaired differences (a minus b), exact McNemar, Holm over these 4 tests:")
    print_table(tests[["c", "a", "b", "n", "acc_a", "acc_b", "diff", "ci_lo", "ci_hi", "only_a", "only_b", "mcnemar_p", "mcnemar_p_holm"]])
    print("\nShare of the N 20 -> 150 drop reproduced by padding N = 20 to N = 150's length ((plain20 - padded20) / (plain20 - plain150)):")
    print_table(share)
    print(f"\nHallucinated replies in padded prompts: {len(hall)}; predicted name found in that prompt's padding: "
          f"{int(hall['in_padding'].sum()) if len(hall) else 0}")
    if len(hall):
        print_table(hall)
    print(f"\nwrote {_wrote(written)}")


def robustness_analysis(df, exps_given=False, out_dir=None):
    """Robustness (task 30): filler seed (abl_seed vs main_full_qwen), similarity definition (abl_simdef vs the bge
    main runs on the same queries), and each model's logistic vs linear H1 contrast."""
    print("\n==== Robustness (task 30) ====")
    written = []
    test = df[df["qid"].map(query_splits()).eq("test")]
    seed = _set_rows(test[test["exp"].isin(["abl_seed", "main_full_qwen"]) & test["N"].isin([50, 150]) & test["c"].isin([0, 4])
                         & (test["method"] == "full_list")])
    if "abl_seed" in set(seed["exp"]):
        rows = []
        for (N, c), g in seed.groupby(["N", "c"]):
            p = paired(g, {"filler_seed": 1}, {"filler_seed": 0}, ("robust_seed", N, c))
            a, b = per_query(g, {"filler_seed": 1}), per_query(g, {"filler_seed": 0})
            shared = a.index.intersection(b.index)
            rows.append({"N": N, "c": c, **{k.replace("_a", "_seed1").replace("_b", "_seed0"): v for k, v in p.items()},
                         "agreement": float((a[shared] == b[shared]).mean())})
        t = pd.DataFrame(rows)
        written.append(_write(t, "robust_filler_seed.csv", out_dir))
        print("\nFiller seed: seed 1 (abl_seed) minus seed 0 (main_full_qwen), full list, paired by query:")
        print_table(t)
        pen = []
        for s in (0, 1):
            g = seed[seed["filler_seed"].astype(str) == str(s)]
            for N in (50, 150):
                p = paired(g, {"N": N, "c": 4}, {"N": N, "c": 0}, ("robust_seed_pen", s, N))
                pen.append({"filler_seed": s, "quantity": f"c = 4 penalty at N = {N}", "diff": p["diff"],
                            "ci_lo": p["ci_lo"], "ci_hi": p["ci_hi"], "n": p["n"]})
            p = paired(g, {"N": 150, "c": 0}, {"N": 50, "c": 0}, ("robust_seed_count", s))
            pen.append({"filler_seed": s, "quantity": "N 50 -> 150 at c = 0", "diff": p["diff"],
                        "ci_lo": p["ci_lo"], "ci_hi": p["ci_hi"], "n": p["n"]})
        pen = pd.DataFrame(pen)
        written.append(_write(pen, "robust_filler_seed_effects.csv", out_dir))
        print_table(pen)
    else:
        print("filler seed: no abl_seed results yet")

    simdef = test[test["exp"] == "abl_simdef"]
    if len(simdef):
        qids = set(simdef["qid"])
        bge = test[test["exp"].isin(["main_full_qwen", "main_rts_qwen"]) & test["qid"].isin(qids) & (test["N"] == 50)
                   & test["c"].isin(set(simdef["c"]))]
        both = _set_rows(pd.concat([simdef.assign(def_="minilm"), bge.assign(def_="bge")], ignore_index=True))
        rows, pens = [], []
        for (method, c), g in both.groupby(["method", "c"]):
            p = paired(g, {"def_": "minilm"}, {"def_": "bge"}, ("robust_simdef", method, c))
            row = {"method": method, "N": 50, "c": c, **{k.replace("_a", "_minilm").replace("_b", "_bge"): v for k, v in p.items()}}
            if method == "retrieve_select":
                for k in ("minilm", "bge"):
                    gk = g[g["def_"] == k].drop_duplicates("qid")
                    hit = gk["recall_at_k"].astype(float) == 1
                    wrong = ~gk["correct"].astype(bool)
                    row[f"recall_{k}"] = float(hit.mean())
                    row[f"selection_share_{k}"] = float((wrong & hit).sum() / wrong.sum()) if wrong.any() else np.nan
            rows.append(row)
        for (method, k), g in both.groupby(["method", "def_"]):
            for c in sorted(set(g["c"]) - {0}):
                p = paired(g, {"c": c}, {"c": 0}, ("robust_simdef_pen", method, k, c))
                pens.append({"method": method, "definition": k, "quantity": f"c = {c} vs 0 at N = 50", "diff": p["diff"],
                             "ci_lo": p["ci_lo"], "ci_hi": p["ci_hi"], "n": p["n"]})
        t, pens = pd.DataFrame(rows), pd.DataFrame(pens)
        written += [_write(t, "robust_simdef.csv", out_dir), _write(pens, "robust_simdef_penalty.csv", out_dir)]
        print(f"\nSimilarity definition: MiniLM neighbors (abl_simdef) minus bge (main runs), N = 50, the same "
              f"{both.qid.nunique()} headline queries; retrieval is bge in both:")
        print_table(t)
        print_table(pens)
    else:
        print("similarity definition: no abl_simdef results yet")

    head, source = _main_set(df, exps_given)
    rows = []
    for model, r in _h1_fits(head, load_analysis_rules()).items():
        fl = head[(head["model"] == model) & (head["method"] == "full_list")]
        raw = {"count_20_150": fl[(fl.N == 150) & (fl.c == 0)].correct.mean() - fl[(fl.N == 20) & (fl.c == 0)].correct.mean(),
               "confusability_c4": fl[fl.c == 4].correct.mean() - fl[fl.c == 0].correct.mean()}
        raw["difference"] = raw["count_20_150"] - raw["confusability_c4"]
        for q in ("count_20_150", "confusability_c4", "difference"):
            row = {"model": model, "quantity": q, "raw_cells": raw[q]}
            for fit in ("logit", "lpm"):
                k = (r["fits"].get(fit) or {}).get("contrast") or {}
                if q in k:
                    row.update({fit: k[q]["ame"], f"{fit}_lo": k[q]["ci_lo"], f"{fit}_hi": k[q]["ci_hi"]})
            row["logit_minus_lpm"] = row.get("logit", np.nan) - row.get("lpm", np.nan)
            rows.append(row)
    t = pd.DataFrame(rows)
    written.append(_write(t, "robust_logit_vs_lpm.csv", out_dir))
    print("\nH1 contrast, logistic vs linear fit, next to the raw cell differences (full list; raw count = acc(150, c0) - acc(20, c0)):")
    print_table(t)
    print(f"\n{source}; wrote {_wrote(written)}")


def paired_tests_analysis(df, exps_given=False, out_dir=None):
    """Implementation plan §11.6: exact McNemar tests for the main figure's comparisons on identical queries.

    Per model: c = 1 and c = 4 vs c = 0 at every N on full list, and retrieve-then-select vs full list at
    every (N, c). Holm correction within the figure, i.e. over every test in this table (all models).
    """
    rows_in, source = _main_set(df, exps_given)
    print("\n==== Paired tests for the main figure (plan §11.6): exact McNemar, Holm within the figure ====")
    rows = []
    for model, g in rows_in.groupby("model"):
        fl = g[g["method"] == "full_list"]
        for N in sorted(fl["N"].unique()):
            for c in sorted(set(fl["c"]) - {0}):
                p = paired(fl, {"N": N, "c": c}, {"N": N, "c": 0}, ("paired", model, "c", N, c))
                rows.append({"model": model, "comparison": f"c = {c} vs 0, full list", "N": N, "c": c, **p})
        for (N, c), gc in g.groupby(["N", "c"]):
            if {"full_list", "retrieve_select"} <= set(gc["method"]):
                p = paired(gc, {"method": "retrieve_select"}, {"method": "full_list"}, ("paired", model, "m", N, c))
                rows.append({"model": model, "comparison": "retrieve_select vs full_list", "N": N, "c": c, **p})
    t = pd.DataFrame(rows)
    t["mcnemar_p_holm"] = holm(t["mcnemar_p"])
    written = [_write(t, "paired_tests.csv", out_dir)]
    show = t.assign(diff_ci=[_ci(*v) for v in t[["diff", "ci_lo", "ci_hi"]].to_numpy()])
    print_table(show[["model", "comparison", "N", "c", "n", "acc_a", "acc_b", "diff_ci", "only_a", "only_b",
                      "mcnemar_p", "mcnemar_p_holm"]])
    print(f"{int((t['mcnemar_p_holm'] < 0.05).sum())} of {len(t)} tests have Holm-adjusted p < 0.05")
    print(f"\n{source}; wrote {_wrote(written)}")


def run_part_a(chosen):
    """Run each chosen part A analysis on the headline set (printed), then on the full set (written as *_full.csv)."""
    import contextlib
    import io

    for name, run in chosen:
        _SET["full"] = False
        run()
    print("\n==== Full-set copies (all queries, including the pre-registered exclusions) ====")
    for name, run in chosen:
        _SET["full"] = True
        log = io.StringIO()
        try:
            with contextlib.redirect_stdout(log):
                run()
        finally:
            _SET["full"] = False
        wrote = [line for line in log.getvalue().splitlines() if "wrote " in line]
        print(f"{name}: " + (wrote[-1].split("wrote ", 1)[1] if wrote else "nothing written"))


# ---------- task 30, part B: the ambiguity audit (task 29 labels) and the rescored H1 ----------

AUDIT_H1 = ("count_20_150", "confusability_c4", "difference")


def _read_sheet(path):
    # The filled sheets came from Excel and other editors: a byte-order mark and CRLF line endings are fine.
    return pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)


def ambiguity_items():
    """The 150 audited mistakes with each rater's and the final label (1 = valid alternative) and the key.

    Stops, listing the rows, if any rater or final label is not exactly `yes` or `no`, if a filled sheet's
    rows or text differ from audits/ambiguity.csv, or if ambiguity_final.csv breaks its own rule (agreed
    items carry the shared label; settled items are exactly the disagreements).
    """
    from src.task30 import bad_labels
    blank, key, final = (_read_sheet(AUDITS / f"{n}.csv") for n in ("ambiguity", "ambiguity_key", "ambiguity_final"))
    raters = {p.stem.removeprefix("ambiguity_filled_"): _read_sheet(p) for p in sorted(AUDITS.glob("ambiguity_filled_*.csv"))}
    problems = []
    if len(raters) != 2:
        problems.append(f"expected two rater sheets (audits/ambiguity_filled_<rater>.csv), found {sorted(raters)}")
    text = [c for c in blank.columns if c not in ("valid_alternative", "notes")]
    for name, d in raters.items():
        if list(d.columns) != list(blank.columns) or len(d) != len(blank) or not d[text].equals(blank[text]):
            problems.append(f"{name}: rows or text differ from audits/ambiguity.csv")
    for name, d in [*raters.items(), ("final", final)]:
        for r in bad_labels(d).itertuples():
            problems.append(f"{name}, row {r.row}: qid {r.qid}, pred {r.pred}: label {r.valid_alternative!r}")
    for name, d in (("key", key), ("final", final)):
        if not d[PAIR].reset_index(drop=True).equals(blank[PAIR]):
            problems.append(f"{name}: (qid, gold, pred) rows differ from audits/ambiguity.csv")
    if problems:
        raise SystemExit("ambiguity labels failed validation:\n  " + "\n  ".join(problems))
    names = list(raters)
    items = blank[PAIR].copy()
    for name in names:
        items[name] = (raters[name]["valid_alternative"] == "yes").astype(int).to_numpy()
    items["final"] = (final["valid_alternative"] == "yes").astype(int).to_numpy()
    agree = items[names[0]] == items[names[1]]
    wrong = (agree & (items["final"] != items[names[0]])) | (final["source"] != np.where(agree, "agreed", "settled"))
    if wrong.any():
        raise SystemExit("audits/ambiguity_final.csv breaks its rule on rows "
                         + ", ".join(str(i + 1) for i in np.flatnonzero(wrong)))
    for col in ("drawn_at_N", "models", "n_rows", "pred_web_search"):
        items[col] = key[col].to_numpy()
    items["drawn_at_N"] = items["drawn_at_N"].astype(int)
    items["n_rows"] = items["n_rows"].astype(int)
    return items, names


def _audit_label_sets(items, names):
    """The exclusion lists: final (primary), both raters yes (lower bound), either rater yes (upper bound),
    and each rater alone (sensitivity). Each is a set of valid (qid, gold, pred) triples."""
    a, b = (items[n] == 1 for n in names)
    trip = lambda mask: set(map(tuple, items.loc[mask, PAIR].to_numpy()))
    return {"final": trip(items["final"] == 1), "intersection": trip(a & b), "union": trip(a | b),
            names[0]: trip(a), names[1]: trip(b)}


def audit_analysis(df, exps_given=False, out_dir=None):
    """Task 30 part B: agreement, valid-alternative rates, and H1 rescored with the audit's exclusion lists.

    Rescoring counts a wrong answer as correct when its (qid, gold, pred) mistake is labelled a valid
    alternative. Primary scope: every row with that mistake (any model, N, c or method), since a pair judged
    valid is valid wherever it occurs; rescoring only the audited rows (full list, c = 4, the audited runs)
    would forgive a pick at c = 4 that still counts as an error elsewhere. That narrower scope is reported as
    a sensitivity analysis. Only the 150 audited mistakes can be rescored; the rest of the pool's distinct
    c = 4 mistakes stay errors, so the rescored results understate how many errors are valid alternatives.

    The audit sampled c = 4 errors only, so rescoring forgives look-alike errors but few errors in lists
    without look-alikes, which pulls the confusability effect toward zero by design. One more sensitivity
    run (from the #38 review) adds every wrong full-list pick of a pre-registered web-search tool, at every
    c, to the final labels' rescoring. The intersection and union bound the raters' disagreement on the
    audited mistakes only, not the errors that were never audited.
    """
    from src.task30 import cluster_boot, cohen_kappa, rescore
    print("\n==== Ambiguity audit (task 29 labels) and rescored H1 (task 30, part B) ====")
    items, names = ambiguity_items()
    pool = int(ambiguity_errors(df).drop_duplicates(PAIR).shape[0])  # distinct c = 4 mistakes the 150 were drawn from
    q = items["qid"].to_numpy()
    a, b = (items[n].to_numpy() for n in names)
    print(f"labels checked: {len(items)} mistakes from {items.qid.nunique()} queries; raters {names[0]} and "
          f"{names[1]}; every label exactly yes or no")
    print(f"audited {len(items)} of the {pool} distinct c = 4 "
          "mistakes in the pool; the rest stay errors, so rescoring understates the valid alternatives")

    # 1. Agreement from the raters' own labels (not the settled ones), CIs resampling whole queries.
    stats = {"raw_agreement": lambda i: float((a[i] == b[i]).mean()), "kappa": lambda i: cohen_kappa(a[i], b[i]),
             f"yes_rate_{names[0]}": lambda i: float(a[i].mean()), f"yes_rate_{names[1]}": lambda i: float(b[i].mean())}
    every = np.arange(len(items))
    agreement = pd.DataFrame([{"quantity": k, "value": f(every), **dict(zip(("ci_lo", "ci_hi"),
                               cluster_boot(q, f, ("audit_agreement", k)))), "n_items": len(items),
                               "n_queries": items.qid.nunique(), "agree": int((a == b).sum()),
                               "pool_mistakes": pool} for k, f in stats.items()])

    # 2. Valid-alternative rates under the final labels and each rater's, overall and by group.
    web = items["pred_web_search"] == "yes"
    groups = [("all", "all", np.ones(len(items), bool)), ("pick", "web-search tool", web.to_numpy()),
              ("pick", "other tool", (~web).to_numpy())]
    groups += [("drawn_at_N", str(n), (items["drawn_at_N"] == n).to_numpy()) for n in sorted(items["drawn_at_N"].unique())]
    models = sorted({m for ms in items["models"] for m in ms.split(",")}, key=lambda m: MODEL_ORDER.index(m)
                    if m in MODEL_ORDER else len(MODEL_ORDER))
    groups += [("model", m, items["models"].str.split(",").apply(lambda ms, m=m: m in ms).to_numpy()) for m in models]
    rate_rows = []
    for labels in ("final", *names):
        v = items[labels].to_numpy()
        for kind, group, mask in groups:
            idx = np.flatnonzero(mask)
            lo, hi = cluster_boot(q[idx], lambda i, idx=idx: float(v[idx][i].mean()), ("audit_rate", labels, kind, group))
            rate_rows.append({"labels": labels, "group_by": kind, "group": group, "n": len(idx),
                              "valid": int(v[idx].sum()), "rate": float(v[idx].mean()), "ci_lo": lo, "ci_hi": hi})
    rates = pd.DataFrame(rate_rows)

    # 3. H1 rescored: each exclusion list, under both readings of the plan's scope.
    _, head, source = main_sets(df, exps_given)
    rules = load_analysis_rules()
    audited = (head["exp"].isin(AMBIGUITY_EXPS) & (head["method"] == "full_list") & (head["c"] == 4)).to_numpy()
    scopes = {"same_mistake_any_row": None, "audited_rows": audited}  # primary first, then the sensitivity scope
    scope_role = {"same_mistake_any_row": "primary", "audited_rows": "sensitivity", "-": "-",
                  "any_row_plus_web_search_picks": "sensitivity"}
    sets = _audit_label_sets(items, names)
    runs = [("original", "-", head, 0, 0)]
    for labels, valid in sets.items():
        for scope, eligible in scopes.items():
            rows, changed = rescore(head, valid, eligible)
            runs.append((labels, scope, rows, len(valid), changed))
    # Sensitivity for the c = 4-only audit: final labels (any row) plus every wrong full-list pick of a
    # pre-registered web-search tool, at every c (the audit accepted 71% of the web-search picks it saw).
    web_tools = load_excluded_gold()
    web_pick = ((head["method"] == "full_list") & (head["outcome"] == "wrong") & head["pred"].isin(web_tools)
                & ~head["gold"].isin(web_tools)).to_numpy()
    audited_set = set(map(tuple, items[PAIR].to_numpy()))
    audited_pair = np.array([t in audited_set for t in zip(head["qid"], head["gold"], head["pred"])], dtype=bool)
    at_c0 = (head["c"] == 0).to_numpy()
    rows, _ = rescore(head, sets["final"])
    rows.loc[web_pick, "correct"] = 1.0
    runs.append(("final", "any_row_plus_web_search_picks", rows, len(sets["final"]), int(web_pick.sum())))
    h1_rows = []
    for labels, scope, rows, n_valid, changed in runs:
        for model, r in _h1_fits(rows, rules).items():
            con = r["fits"][r["primary"]]["contrast"] or {}
            row = {"labels": labels, "scope": scope, "scope_role": scope_role[scope], "valid_pairs": n_valid, "model": model, "fit": r["primary"],
                   "fell_back": r["fell_back"], "rows_rescored": int((rows.loc[rows["model"] == model, "correct"]
                                                                       != head.loc[head["model"] == model, "correct"]).sum())}
            for qty in AUDIT_H1:
                c = con.get(qty, {})
                row.update({qty: c.get("ame", np.nan), f"{qty}_se": c.get("se", np.nan),
                            f"{qty}_lo": c.get("ci_lo", np.nan), f"{qty}_hi": c.get("ci_hi", np.nan)})
            h1_rows.append(row)
    h1 = pd.DataFrame(h1_rows)
    order = {m: i for i, m in enumerate(MODEL_ORDER)}
    rank = {"model": order, "labels": {k: i for i, k in enumerate(["original", "final", "intersection", "union", *names])},
            "scope_role": {"-": 0, "primary": 1, "sensitivity": 2},
            "scope": {"-": 0, "same_mistake_any_row": 1, "audited_rows": 2, "any_row_plus_web_search_picks": 3}}
    h1 = h1.sort_values(["model", "scope_role", "scope", "labels"], key=lambda s: s.map(rank[s.name]), kind="stable")
    written = [_write(agreement, "audit_agreement.csv", out_dir), _write(rates, "audit_valid_rates.csv", out_dir),
               _write(h1, "audit_rescored_h1.csv", out_dir)]

    print("\nAgreement (the raters' own labels; 95% CIs resample whole queries):")
    print_table(agreement)
    print("\nValid-alternative rate:")
    show = rates.assign(rate_ci=[f"{r:.3f} [{lo:.3f}, {hi:.3f}]" for r, lo, hi in rates[["rate", "ci_lo", "ci_hi"]].to_numpy()])
    print_table(show.pivot_table(index=["group_by", "group"], columns="labels", values="rate_ci", aggfunc="first",
                                 sort=False).reset_index())
    print("\nH1 rescored: valid alternatives count as correct (full list; primary fit; AME [95% CI]). Primary scope: "
          "every row with the same mistake; sensitivity: the audited full-list c = 4 rows only.")
    fmt = lambda r, k: _ci(r[k], r[f"{k}_lo"], r[f"{k}_hi"])
    print_table(h1.assign(count=[fmt(r, "count_20_150") for _, r in h1.iterrows()],
                          confusability=[fmt(r, "confusability_c4") for _, r in h1.iterrows()],
                          diff=[fmt(r, "difference") for _, r in h1.iterrows()])
                [["model", "labels", "scope_role", "scope", "valid_pairs", "rows_rescored", "fit", "count", "confusability", "diff"]])
    print(f"\nWeb-search sensitivity: {int((web_pick & at_c0).sum())} wrong full-list web-search picks at c = 0, "
          f"{int((web_pick & at_c0 & audited_pair).sum())} of them covered by an audited pair; "
          f"{int(web_pick.sum())} at every c.")
    print("Caveat: the audit sampled c = 4 errors only, so rescoring forgives look-alike errors but few errors in "
          "lists without look-alikes,\nwhich pulls the confusability effect toward zero by design. The intersection "
          "and union bound the raters' disagreement on the\n"
          f"{len(items)} audited mistakes only, not the unaudited errors ({pool - len(items)} unaudited c = 4 mistakes, and errors at c = 0 and 1).")
    print(f"\n{source}; wrote {_wrote(written)}")


# ---------- main ----------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checks", action="store_true", help="week-1 go/no-go checks")
    ap.add_argument("--main", action="store_true", help="main figure and H1 regression on the headline set")
    ap.add_argument("--h2", action="store_true",
                    help="exploratory H2 tables on the headline set (the pre-registered H2 analysis is task 30)")
    ap.add_argument("--errors", action="store_true", help="error-analysis tables (task 19), on the --main rows")
    ap.add_argument("--covariates", action="store_true", help="pre-registered covariate refits (task 30)")
    ap.add_argument("--h2-prereg", action="store_true", help="the pre-registered H2 analysis (task 30)")
    ap.add_argument("--h3", action="store_true", help="H3: size ladder (task 30)")
    ap.add_argument("--h4", action="store_true", help="H4 and H4b: description variants (task 30; needs abl_desc)")
    ap.add_argument("--h5", action="store_true", help="H5: prompt length control (task 30; needs abl_length)")
    ap.add_argument("--robustness", action="store_true", help="filler seed, similarity definition, logit vs linear (task 30)")
    ap.add_argument("--paired", action="store_true", help="plan §11.6: McNemar tests for the main figure (task 30)")
    ap.add_argument("--part-a", action="store_true", help="every task 30 part A analysis above, in order")
    ap.add_argument("--audit", action="store_true",
                    help="task 30 part B: ambiguity-audit agreement, valid-alternative rates, rescored H1")
    ap.add_argument("--make-audit", choices=["nn_spotcheck", "mini_audit", "ambiguity"])
    ap.add_argument("--exp", nargs="*", help="limit to these experiments")
    ap.add_argument("--force", action="store_true", help="let --make-audit overwrite an existing sheet")
    args = ap.parse_args()

    if args.make_audit:
        refuse_overwrite(args.make_audit, args.force)
    if args.make_audit == "ambiguity":
        refuse_overwrite("ambiguity_key", args.force)
    if args.make_audit == "nn_spotcheck":
        write_sheet("nn_spotcheck", make_nn_spotcheck())
        return
    df = load_results(args.exp)
    if args.make_audit == "mini_audit":
        write_sheet("mini_audit", make_mini_audit(df))
        return
    if args.make_audit == "ambiguity":
        sheet, key = make_ambiguity_audit(df)
        write_sheet("ambiguity", sheet, "each rater fills their own copy, audits/ambiguity_filled_<rater>.csv")
        write_sheet("ambiguity_key", key, "models, N and neighbor rank for the analysis; raters don't open it")
        return
    if args.checks:
        checks(df)
        return
    if args.audit:
        audit_analysis(df, exps_given=bool(args.exp))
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
    part_a = [("covariates", lambda: covariate_analysis(df, bool(args.exp))),
              ("h2_prereg", lambda: h2_prereg_analysis(df, bool(args.exp))),
              ("h3", lambda: h3_analysis(df, bool(args.exp))),
              ("h4", lambda: h4_analysis(df)),
              ("h5", lambda: h5_analysis(df)),
              ("robustness", lambda: robustness_analysis(df, bool(args.exp))),
              ("paired", lambda: paired_tests_analysis(df, bool(args.exp)))]
    chosen = [(name, run) for name, run in part_a if args.part_a or getattr(args, name)]
    if chosen:
        run_part_a(chosen)
        return

    SUMMARY.mkdir(parents=True, exist_ok=True)
    t = cell_accuracy(df)
    t.to_csv(SUMMARY / "cell_accuracy_full.csv", index=False, float_format="%.4f")
    print("full set (not headline)")
    print_table(t)
    print(f"\nwrote {(SUMMARY / 'cell_accuracy_full.csv').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
