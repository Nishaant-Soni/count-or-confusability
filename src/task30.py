"""Part A of the pre-registered analysis: the covariate refits and the H2 to H5 analyses, plus robustness checks.

Everything here is computed from committed results and processed files, with no API calls.
Part B (rescoring with the ambiguity audit's exclusion list) is separate. Bootstraps resample
whole queries, as in src/stats.py, and each table seeds its own draws, so adding a model or a
condition to one table never changes another table's intervals.
"""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.lists import seed_of
from src.stats import N_BOOT, SEED, _Effects, coef_table, fit_with_rule, h1_data, h1_formula, mcnemar_exact

COVARIATES = ("query_margin_4", "query_margin_1", "gold_neighbor_sim")
NEMOTRON_SIZES = ("nano", "super", "ultra")  # H3's size points, smallest first; Qwen is reported alongside


# ---------- shared helpers ----------

def holm(pvalues):
    """Holm step-down adjusted p-values, in the input order (NaN stays NaN and is not counted)."""
    p = np.asarray(pvalues, dtype=float)
    out = np.full_like(p, np.nan)
    ok = np.flatnonzero(~np.isnan(p))
    order = ok[np.argsort(p[ok], kind="stable")]
    m, running = len(order), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        out[i] = running
    return out


def _rng(*key):
    """A generator seeded by the table's own key, so tables never share or shift each other's draws."""
    return np.random.default_rng([SEED, seed_of(*map(str, key))])


def boot_ci(per_query, key, n_boot=N_BOOT):
    """Mean of a per-query statistic with a 95% bootstrap interval over queries.

    `per_query` is a 1-D array (one value per query, NaN for queries without one) or a 2-D
    array whose columns are combined after resampling by `np.nanmean` per column.
    """
    v = np.asarray(per_query, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return np.nan, np.nan, np.nan, 0
    draws = _rng(*key).integers(0, len(v), size=(n_boot, len(v)))
    boot = v[draws].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(v.mean()), float(lo), float(hi), len(v)


def per_query(df, cond, value="correct"):
    """{qid: value} for the rows matching `cond` (a dict of column -> value), one row per query."""
    mask = np.ones(len(df), dtype=bool)
    for k, v in cond.items():
        mask &= (df[k].astype(str) == str(v)).to_numpy()
    return df[mask].groupby("qid")[value].first().astype(float)


def paired(df, cond_a, cond_b, key, value="correct", n_boot=N_BOOT):
    """a minus b on shared queries: mean, bootstrap CI, n, exact McNemar (only_a, only_b, p)."""
    a, b = per_query(df, cond_a, value), per_query(df, cond_b, value)
    shared = a.index.intersection(b.index)
    mean, lo, hi, n = boot_ci((a[shared] - b[shared]).to_numpy(), key, n_boot)
    only_a, only_b, p = mcnemar_exact(a[shared].astype(bool), b[shared].astype(bool))
    return {"acc_a": float(a[shared].mean()) if n else np.nan, "acc_b": float(b[shared].mean()) if n else np.nan,
            "diff": mean, "ci_lo": lo, "ci_hi": hi, "n": n, "only_a": only_a, "only_b": only_b, "mcnemar_p": p}


def cells(df, by, key, value="correct", n_boot=N_BOOT):
    """Mean of `value` per group of `by`, with a bootstrap CI over that group's queries (seeded per group)."""
    rows = []
    for k, g in df.groupby(by, sort=True):
        k = k if isinstance(k, tuple) else (k,)
        v = g.groupby("qid")[value].first()
        mean, lo, hi, n = boot_ci(v.to_numpy(), (*key, *k), n_boot)
        rows.append({**dict(zip(by, k)), value: mean, "ci_lo": lo, "ci_hi": hi, "n": n})
    return pd.DataFrame(rows)


def _norm(v):
    return "-" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v)


def ablation_rows(df, exp, cfgs, processed_dir):
    """An ablation's rows plus the cells it reuses from main experiments (reuse rule), and the reuse gap.

    Cells that apply_reuse left out of `exp` are read from the referenced experiments' rows (same
    cell key). Returns (rows, number of reused cells, number of reused cells missing from the data).
    """
    from src.methods import apply_reuse, cell_key, expand, load_queries

    cfg = cfgs[exp]
    items = expand(exp, cfg, load_queries(processed_dir, cfg["split"], cfg.get("limit")))
    kept, _ = apply_reuse(exp, cfg, items, cfgs, processed_dir)
    kept_keys = {cell_key(i) for i in kept}
    wanted = {tuple(_norm(v) for v in cell_key(i)) for i in items if cell_key(i) not in kept_keys}
    own = df[df["exp"] == exp]
    if not wanted:
        return own, 0, 0
    from src.results import KEY_FIELDS

    cols = list(KEY_FIELDS[1:])
    refs = df[df["exp"].isin(cfg.get("reuse", []))]
    ref_keys = [tuple(_norm(v) for v in row) for row in refs[cols].itertuples(index=False)]
    take = np.array([k in wanted for k in ref_keys], dtype=bool)
    reused = refs[take].drop_duplicates(cols)
    found = {tuple(_norm(v) for v in row) for row in reused[cols].itertuples(index=False)}
    return pd.concat([own, reused], ignore_index=True), len(wanted), len(wanted - found)


# ---------- joint covariance across separately fitted models ----------

def cluster_influence(fit, logistic, groups):
    """Per-cluster influence of the coefficients, scaled so that S.T @ S equals the fit's clustered covariance.

    For both the logistic GLM and OLS the influence of observation i is B x_i (y_i - mu_i), with B
    the fit's unscaled inverse Hessian; statsmodels' cluster covariance is the sum over clusters
    times G/(G-1) * (n-1)/(n-k). Returns (cluster labels, S) with one row of S per cluster.
    """
    from scipy.special import expit

    X, y = np.asarray(fit.model.exog), np.asarray(fit.model.endog)
    eta = X @ np.asarray(fit.params)
    mu = expit(eta) if logistic else eta
    infl = (X * (y - mu)[:, None]) @ np.asarray(fit.normalized_cov_params).T
    labels, codes = np.unique(np.asarray(groups), return_inverse=True)
    S = np.zeros((len(labels), X.shape[1]))
    np.add.at(S, codes, infl)
    n, k, G = X.shape[0], X.shape[1], len(labels)
    return labels, S * np.sqrt(G / (G - 1) * (n - 1) / (n - k))


def effect_influence(fit, logistic, d, rows, set1, set0, scale=1.0):
    """An average marginal effect (as in src.stats._Effects.contrast) and its per-query influence {qid: value}."""
    e = _Effects(fit, d, logistic)
    value, grad = e.contrast(rows, set1, set0, scale)
    labels, S = cluster_influence(fit, logistic, d["qid"].to_numpy())
    return value, pd.Series(S @ grad, index=labels)


def joint_difference(a, b):
    """(a - b) and its SE from two (value, per-query influence) pairs fitted on overlapping queries."""
    (va, ia), (vb, ib) = a, b
    ia, ib = ia.align(ib, fill_value=0.0)
    return va - vb, float(np.sqrt(((ia - ib) ** 2).sum()))


# ---------- confusability covariates (pre-registered refits) ----------

def query_covariates(queries, tools_order, neighbors, query_emb, query_ids, tool_emb, tool_sims):
    """query_margin_4, query_margin_1, and gold_neighbor_sim per query (configs/preregistered.yaml, `covariates`).

    `queries` has qid and tool (the gold); embeddings are normalized, so cos = dot product.
    """
    idx = {n: i for i, n in enumerate(tools_order)}
    qrow = {q: i for i, q in enumerate(query_ids)}
    rows = []
    for qid, gold in zip(queries["qid"], queries["tool"]):
        q = query_emb[qrow[qid]]
        g = idx[gold]
        nb = [idx[n] for n in neighbors[gold][:4]]
        to_gold = float(q @ tool_emb[g])
        to_nb = tool_emb[nb] @ q
        rows.append({"qid": qid, "gold": gold,
                     "query_margin_4": to_gold - float(to_nb.max()),
                     "query_margin_1": to_gold - float(to_nb[0]),
                     "gold_neighbor_sim": float(np.mean([tool_sims[g, j] for j in nb]))})
    return pd.DataFrame(rows)


def covariate_refit(df, covariate, rules, quantiles=(0.25, 0.5, 0.75)):
    """The H1 model with C(c) x `covariate` added, for one model's rows (a pre-registered refit).

    Returns a dict: the fit used (logit unless the separation rule sends it to the linear model),
    the C(c) x covariate interaction terms, and the c vs 0 effect on full list at the covariate's
    quartiles (every row set to full_list and to that covariate value, averaged), with the
    difference between the lowest and highest quartile and its delta-method SE.
    """
    d = h1_data(df)
    d = d[d[covariate].notna()]
    formula = f"{h1_formula(d)} + C(c) * {covariate}"
    logit, lpm, reasons = fit_with_rule(formula, d, **rules)
    fit, logistic = (lpm, False) if reasons else (logit, True)
    table = coef_table(fit)
    terms = table[table["term"].str.contains(f":{covariate}|^{covariate}$", regex=True)]
    e = _Effects(fit, d, logistic)
    qv = d.drop_duplicates("qid")[covariate].quantile(list(quantiles)).to_numpy()
    fl = d.assign(method="full_list") if "method" in d else d
    effects = []
    for c in sorted(d["c"].unique())[1:]:
        parts = []
        for q, v in zip(quantiles, qv):
            val, g = e.contrast(fl, {"c": c, covariate: v}, {"c": 0, covariate: v})
            parts.append((q, v, val, g))
            effects.append({"effect": f"c = {c} vs 0, full list", "at": f"q{int(q * 100)}", "covariate_value": v,
                            "ame": val, "se": e.se(g)})
        (_, _, v_lo, g_lo), (_, _, v_hi, g_hi) = parts[0], parts[-1]
        effects.append({"effect": f"c = {c} vs 0, full list", "at": "q25 minus q75", "covariate_value": np.nan,
                        "ame": v_lo - v_hi, "se": e.se(g_lo - g_hi)})
    eff = pd.DataFrame(effects)
    eff["ci_lo"], eff["ci_hi"] = eff["ame"] - 1.96 * eff["se"], eff["ame"] + 1.96 * eff["se"]
    return {"fit": "lpm" if reasons else "logit", "fell_back": bool(reasons), "separation": reasons,
            "formula": formula, "n": len(d), "clusters": d["qid"].nunique(), "terms": terms, "effects": eff}


def filler_sim_refit(df, rules):
    """The covariate check for count: the H1 model with + max_filler_sim, against the same rows without it.

    max_filler_sim is undefined where a list has no fillers (N = 5, c = 4), so both fits drop those
    rows. Returns the per-doubling effect on full list at c = 0 from each fit.
    """
    d = h1_data(df)
    d = d[d["max_filler_sim"].notna()].copy()
    out = {"n": len(d), "clusters": d["qid"].nunique(), "dropped": int(len(h1_data(df)) - len(d))}
    fl = d[d["method"] == "full_list"]
    h = 1e-4
    for label, formula in (("without", h1_formula(d)), ("with", f"{h1_formula(d)} + max_filler_sim")):
        logit, lpm, reasons = fit_with_rule(formula, d, **rules)
        fit, logistic = (lpm, False) if reasons else (logit, True)
        e = _Effects(fit, d, logistic)
        val, g = e.contrast(fl, {"log2N": fl["log2N"] + h, "c": 0}, {"log2N": fl["log2N"] - h, "c": 0}, 2 * h)
        out[label] = {"fit": "lpm" if reasons else "logit", "fell_back": bool(reasons), "ame": val, "se": e.se(g)}
        if label == "with":
            t = coef_table(fit).set_index("term").loc["max_filler_sim"]
            out["coef"] = {k: float(t[k]) for k in ("coef", "se", "p", "ci_lo", "ci_hi")}
    return out


# ---------- H2 ----------

def recall_by_n(d, key, n_boot=N_BOOT):
    """Dense recall@k per N and c from retrieve-then-select rows (recall does not depend on the model)."""
    r = d[(d["method"] == "retrieve_select") & d["recall_at_k"].notna()]
    per = r.groupby(["qid", "N", "c", "k"])["recall_at_k"].agg(["min", "max"])
    if (per["min"] != per["max"]).any():
        raise ValueError("recall_at_k differs between models for the same query and list")
    r = r.drop_duplicates(["qid", "N", "c", "k"])
    return cells(r, ["k", "N", "c"], key, "recall_at_k", n_boot)


def h2_recovery(fits, data):
    """Per model, from the primary H1 fit: count (N 20 -> 150 at c = 0) and c 0 -> 4 effects per method, and rts minus full list.

    H2's first claim: retrieval recovers most of the count-driven loss but little of the confusability
    loss. `recovered` is 1 - (rts effect / full-list effect).
    """
    rows = []
    for model, (fit, logistic) in fits.items():
        d = data[model]
        if not {"full_list", "retrieve_select"} <= set(d["method"]) or not {20, 150} <= set(d["N"].astype(int)):
            continue
        log2 = {n: np.log2(float(n)) for n in (20, 150)}
        for quantity, set1, set0 in (
                ("count_20_150", {"log2N": log2[150], "c": 0}, {"log2N": log2[20], "c": 0}),
                ("confusability_c4", {"c": 4}, {"c": 0})):
            effs = {}
            for m in ("full_list", "retrieve_select"):
                effs[m] = effect_influence(fit, logistic, d, d, {**set1, "method": m}, {**set0, "method": m})
            diff, se = joint_difference(effs["retrieve_select"], effs["full_list"])
            fl, rts = effs["full_list"][0], effs["retrieve_select"][0]
            rows.append({"model": model, "fit": "logit" if logistic else "lpm", "quantity": quantity,
                         "full_list": fl, "full_list_se": float(np.sqrt((effs["full_list"][1] ** 2).sum())),
                         "retrieve_select": rts,
                         "retrieve_select_se": float(np.sqrt((effs["retrieve_select"][1] ** 2).sum())),
                         "rts_minus_full": diff, "rts_minus_full_se": se,
                         "rts_minus_full_lo": diff - 1.96 * se, "rts_minus_full_hi": diff + 1.96 * se,
                         "recovered": 1 - rts / fl if fl else np.nan})
    return pd.DataFrame(rows)


def retriever_table(d, key, n_boot=N_BOOT):
    """abl_retriever: accuracy, recall@k, accuracy when the gold tool is shortlisted, and the error split per cell."""
    rows = []
    for (retriever, k, N, c), g in d.groupby(["retriever", "k", "N", "c"]):
        g = g.drop_duplicates("qid")
        hit = g["recall_at_k"].astype(float) == 1
        wrong = ~g["correct"].astype(bool)
        acc = boot_ci(g["correct"].to_numpy(), (*key, "acc", retriever, k, N, c), n_boot)
        rec = boot_ci(hit.astype(float).to_numpy(), (*key, "recall", retriever, k, N, c), n_boot)
        rows.append({"retriever": retriever, "k": k, "N": N, "c": c, "n": len(g),
                     "acc": acc[0], "acc_lo": acc[1], "acc_hi": acc[2],
                     "recall_at_k": rec[0], "recall_lo": rec[1], "recall_hi": rec[2],
                     "acc_given_hit": float(g.loc[hit, "correct"].mean()) if hit.any() else np.nan,
                     "errors": int(wrong.sum()), "retrieval_misses": int((wrong & ~hit).sum()),
                     "selection_errors": int((wrong & hit).sum())})
    t = pd.DataFrame(rows)
    t["selection_share"] = t["selection_errors"] / t["errors"].where(t["errors"] > 0)
    return t


# ---------- H3 ----------

def h3_table(results, sizes=NEMOTRON_SIZES):
    """Per model (primary H1 fits): per-doubling effect at c = 0 and the c = 4 vs 0 penalty, both on full list.

    Also pairwise differences between the Nemotron sizes, with SEs from the joint (query-clustered)
    influence of the two fits, since every model ran on the same queries. Returns (per model, pairs).
    """
    h = 1e-4
    per, infl = [], {}
    for model, r in results.items():
        name = r["primary"]
        fit, logistic, d = r["fits"][name]["fit"], r["fits"][name]["logistic"], r["data"]
        fl = d[d["method"] == "full_list"]
        slope = effect_influence(fit, logistic, d, fl, {"log2N": fl["log2N"] + h, "c": 0},
                                 {"log2N": fl["log2N"] - h, "c": 0}, 2 * h)
        pen = effect_influence(fit, logistic, d, d, {"method": "full_list", "c": 4}, {"method": "full_list", "c": 0})
        infl[model] = {"per_doubling_c0": slope, "c4_penalty": pen}
        row = {"model": model, "fit": name, "fell_back": r["fell_back"], "size_point": model in sizes}
        for q, (v, i) in infl[model].items():
            se = float(np.sqrt((i ** 2).sum()))
            row.update({q: v, f"{q}_se": se, f"{q}_lo": v - 1.96 * se, f"{q}_hi": v + 1.96 * se})
        per.append(row)
    pairs = []
    present = [m for m in sizes if m in infl]
    for i, a in enumerate(present):
        for b in present[i + 1:]:
            for q in ("per_doubling_c0", "c4_penalty"):
                diff, se = joint_difference(infl[a][q], infl[b][q])
                pairs.append({"smaller": a, "larger": b, "quantity": q, "smaller_minus_larger": diff, "se": se,
                              "ci_lo": diff - 1.96 * se, "ci_hi": diff + 1.96 * se})
    order = {m: i for i, m in enumerate((*sizes, "qwen"))}
    per = pd.DataFrame(per).sort_values("model", key=lambda s: s.map(lambda m: order.get(m, 99)))
    return per.reset_index(drop=True), pd.DataFrame(pairs)


# ---------- H4 and H4b ----------

def penalty_by_variant(d, key, n_boot=N_BOOT):
    """Per description and N: the c = 4 minus c = 0 accuracy difference (paired), and that penalty minus the original's."""
    rows = []
    for (desc, N), g in d.groupby(["desc", "N"]):
        pen = (per_query(g, {"c": 4}) - per_query(g, {"c": 0})).dropna()
        row = {"desc": desc, "N": N}
        m, lo, hi, n = boot_ci(pen.to_numpy(), (*key, "penalty", desc, N), n_boot)
        row.update(penalty=m, penalty_lo=lo, penalty_hi=hi, n=n)
        if desc != "original":
            o = d[(d["desc"] == "original") & (d["N"] == N)]
            pen_o = (per_query(o, {"c": 4}) - per_query(o, {"c": 0})).dropna()
            shared = pen.index.intersection(pen_o.index)
            m, lo, hi, n = boot_ci((pen[shared] - pen_o[shared]).to_numpy(), (*key, "vs_original", desc, N), n_boot)
            row.update(minus_original=m, minus_original_lo=lo, minus_original_hi=hi)
        rows.append(row)
    return pd.DataFrame(rows)


def did_contrastive_examples(d, key, n_boot=N_BOOT):
    """H4b: (contrastive - examples) at c = 4 minus the same at c = 0, per query, by N and pooled, overall and by stratum.

    Positive means the contrastive boundaries help more at c = 4, where the look-alikes they name are
    in the list, than at c = 0, the control. Pooled averages each query's two N values. The strata come from
    the rows' `stratum` column: the per-variant strata for the primary H4b table (variant_strata), the stored
    original-description strata for the secondary one.
    """
    def per_n(g):
        out = {}
        for N, gn in g.groupby("N"):
            val = {}
            for c in (0, 4):
                val[c] = per_query(gn, {"desc": "contrastive", "c": c}) - per_query(gn, {"desc": "examples", "c": c})
            out[N] = (val[4] - val[0]).dropna()
        return out

    rows = []
    strata = [("all", d)] + [(s, g) for s, g in d.groupby("stratum")]
    for stratum, g in strata:
        by_n = per_n(g)
        for label, v in list(by_n.items()) + [("pooled", pd.concat(by_n.values(), axis=1).mean(axis=1))]:
            m, lo, hi, n = boot_ci(v.to_numpy(), (*key, stratum, label), n_boot)
            rows.append({"stratum": stratum, "N": label, "did": m, "ci_lo": lo, "ci_hi": hi, "n": n})
    return pd.DataFrame(rows)


# The strata's mid/high cut: the median nonzero overlap over MetaTool's 20,539-query pool (scripts/01_prepare_data.py),
# which is 1/12. It is stored only implicitly in the queries' strata; h4_analysis checks it reproduces them.
STRATUM_CUT = 1 / 12


def stratum_of(o, cut=STRATUM_CUT):
    return "low" if o == 0 else "mid" if o <= cut + 1e-12 else "high"


def variant_strata(queries, descriptions, overlap_fn, cut=STRATUM_CUT):
    """H4b primary strata: each query's stratum from its overlap with the gold tool's description in one variant.

    `queries` has columns qid, query, tool; returns {qid: stratum} with the same cut-points as the strata.
    """
    return {r.qid: stratum_of(overlap_fn(r.query, descriptions[r.tool]), cut) for r in queries.itertuples()}


EXAMPLES_RE = re.compile(r"Example requests?:\s*(.*)$", re.S)


def example_requests(description):
    """The quoted example requests in an `examples` description ("...: Example requests: "a"; "b".")."""
    m = EXAMPLES_RE.search(description)
    return re.findall(r'"([^"]+)"', m.group(1)) if m else []


def _normq(text):
    return " ".join(text.lower().split())


def leakage_table(examples, queries, overlap_fn, embed_fn=None, query_emb=None, query_ids=None, match_queries=None):
    """Per tool: example requests that exactly match any query, and the closest example to the tool's own queries.

    `queries` has qid, query, tool (the gold): the study's queries, whose closest example is reported
    per tool. Exact matches are checked against `match_queries` (every MetaTool query, from
    all_clean_data.csv) when given, otherwise against `queries`. Word overlap uses `overlap_fn`
    (src.data.overlap, the Jaccard measure behind the strata). The bge similarity needs `embed_fn`
    (texts -> normalized embeddings, encoded like the stored queries) and the stored query embeddings;
    without them that column is empty.
    """
    study_q = {_normq(q) for q in queries["query"]}
    all_q = study_q if match_queries is None else {_normq(q) for q in match_queries}
    emb_row = {q: i for i, q in enumerate(query_ids)} if query_ids is not None else {}
    rows = []
    for tool, desc in examples.items():
        reqs = example_requests(desc)
        own = queries[queries["tool"] == tool]
        row = {"tool": tool, "n_examples": len(reqs), "n_queries": len(own),
               "exact_matches": sum(_normq(r) in all_q for r in reqs),
               "exact_matches_study": sum(_normq(r) in study_q for r in reqs),
               "max_word_overlap": np.nan, "max_bge_sim": np.nan, "closest_example": "", "closest_query": ""}
        if reqs and len(own):
            best = max(((overlap_fn(r, q), r, q) for r in reqs for q in own["query"]), key=lambda t: t[0])
            row.update(max_word_overlap=best[0], closest_example=best[1], closest_query=best[2])
            if embed_fn is not None:
                e = embed_fn(reqs)
                qe = query_emb[[emb_row[q] for q in own["qid"]]]
                row["max_bge_sim"] = float((e @ qe.T).max())
        rows.append(row)
    return pd.DataFrame(rows)


# ---------- H5 ----------

def _name_in(text, name):
    """True if a tool name appears in text as a whole word, ignoring case."""
    return re.search(rf"(?<![\w&]){re.escape(name.lower())}(?![\w&])", text.lower()) is not None


def hallucinations_in_padding(padded, padding_text):
    """For each hallucinated padded row: does the predicted name appear in that prompt's padding (pad_pids)?"""
    rows = []
    for _, r in padded[padded["outcome"] == "hallucinated"].iterrows():
        text = " ".join(padding_text[p] for p in r["pad_pids"])
        rows.append({"qid": r["qid"], "c": r["c"], "gold": r["gold"], "pred": r["pred"],
                     "in_padding": bool(r["pred"]) and _name_in(text, str(r["pred"]))})
    return pd.DataFrame(rows, columns=["qid", "c", "gold", "pred", "in_padding"])


# ---------- part B: the ambiguity-audit labels and rescoring ----------

AUDIT_LABELS = ("yes", "no")


def bad_labels(sheet, col="valid_alternative"):
    """Rows whose label is not exactly `yes` or `no` (no trimming, no case-folding): the validation rule for
    the filled audit sheets. Returns those rows, with their 1-based row number in the sheet."""
    bad = sheet[~sheet[col].isin(AUDIT_LABELS)]
    return bad.assign(row=bad.index + 1)


def cohen_kappa(a, b):
    """Cohen's kappa for two raters' labels on the same items (NaN if chance agreement is 1)."""
    a, b = np.asarray(a), np.asarray(b)
    po = float((a == b).mean())
    pe = sum(float((a == k).mean()) * float((b == k).mean()) for k in np.union1d(a, b))
    return (po - pe) / (1 - pe) if pe < 1 else np.nan


def cluster_boot(clusters, stat, key, n_boot=N_BOOT):
    """95% percentile interval of stat(idx) over bootstrap resamples of whole clusters.

    The audit's 150 items are distinct (query, gold, picked tool) mistakes from 92 queries, and one
    query's mistakes are not independent, so queries are resampled with all of their items.
    `stat` takes an integer index array into the items.
    """
    codes, uniq = pd.factorize(pd.Series(clusters))
    members = [np.flatnonzero(codes == i) for i in range(len(uniq))]
    rng = _rng(*key)
    vals = np.array([stat(np.concatenate([members[i] for i in rng.integers(0, len(uniq), len(uniq))]))
                     for _ in range(n_boot)])
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def rescore(rows, valid, eligible=None):
    """Count a wrong answer as correct when its (qid, gold, pred) is a labelled valid alternative.

    `valid` is a set of (qid, gold, pred) triples; `eligible` (a boolean mask aligned with `rows`, or None
    for every row) limits which rows may be rescored. Returns the rescored rows and how many changed.
    """
    trip = list(zip(rows["qid"], rows["gold"], rows["pred"]))
    hit = (rows["outcome"] == "wrong").to_numpy() & np.array([t in valid for t in trip], dtype=bool)
    if eligible is not None:
        hit &= np.asarray(eligible, dtype=bool)
    out = rows.copy()
    out.loc[hit, "correct"] = 1.0
    return out, int(hit.sum())
