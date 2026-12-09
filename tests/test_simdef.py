"""Tests for the similarity-definition ablation (abl_simdef): lists built from MiniLM, retrieval still bge."""

import importlib.util
import math
from pathlib import Path

import pandas as pd
import pytest
import yaml

from src.lists import TOP_EXCLUDE, load_list_inputs
from src.methods import Context, expand, load_queries, prepare

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
CFGS = yaml.safe_load(open(ROOT / "configs" / "experiments.yaml"))

spec = importlib.util.spec_from_file_location("run", ROOT / "scripts" / "04_run.py")
run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run)
spec = importlib.util.spec_from_file_location("analyze", ROOT / "scripts" / "05_analyze.py")
analyze = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analyze)


def items_for(name):
    cfg = CFGS[name]
    return expand(name, cfg, load_queries(PROCESSED, cfg["split"], cfg.get("limit")))


@pytest.fixture(scope="module")
def ctx():
    return Context(PROCESSED)


@pytest.fixture(scope="module")
def alt():
    _, neighbors, sim, idx = load_list_inputs(PROCESSED, alt=True)
    return neighbors, sim, idx


# ---------- the entry ----------

def test_abl_simdef_entry_matches_the_plan():
    items = items_for("abl_simdef")
    first_100 = [q["qid"] for q in load_queries(PROCESSED, "test", 100)]
    assert len(items) == 600  # 100 queries x (full list + dense k = 5 shortlist) x c in {0, 1, 4}
    assert {it["qid"] for it in items} == set(first_100)
    assert {(it["method"], it["N"], it["retriever"], it["k"]) for it in items} == {
        ("full_list", 50, None, None), ("retrieve_select", 50, "dense", 5)}
    assert {it["c"] for it in items} == {0, 1, 4}
    assert all(it["simdef"] == "minilm" and it["model"] == "qwen" and not it["padded"] for it in items)


def test_unknown_simdef_is_rejected():
    queries = load_queries(PROCESSED, "dev", 1)
    base = {"models": ["qwen"], "methods": ["full_list"], "split": "dev", "N": [20], "c": [0]}
    expand("t", {**base, "simdef": "bge"}, queries)  # valid
    with pytest.raises(ValueError):
        expand("t", {**base, "simdef": "MiniLM-L6"}, queries)


def test_only_ablation_items_carry_a_simdef_field():
    # so every existing results file keeps its exact bytes
    for name in ("main_full_qwen", "main_rts_qwen", "ladder_full", "ladder_ultra", "abl_length"):
        assert not any("simdef" in it for it in items_for(name)), name


# ---------- lists from MiniLM ----------

def test_minilm_lists_use_minilm_neighbors_exclusion_and_filler_similarity(ctx, alt):
    neighbors, sim, idx = alt
    items = [it for it in items_for("abl_simdef") if it["method"] == "full_list" and it["c"] == 4]
    differs = 0
    for it in items[:30]:
        prep = prepare(it, ctx)
        lst, gold = prep["candidates"], it["gold"]
        top = neighbors[gold][:TOP_EXCLUDE]
        assert set(top[:4]) <= set(lst)                         # the 4 MiniLM near neighbors are in the list
        fillers = [t for t in lst if t != gold and t not in top[:4]]
        assert not set(fillers) & set(top)                      # no filler from MiniLM's top 20
        assert math.isclose(prep["max_filler_sim"], max(float(sim[idx[gold], idx[f]]) for f in fillers))
        bge = prepare({k: v for k, v in it.items() if k != "simdef"}, ctx)
        differs += bge["candidates"] != lst
    assert differs > 0  # the two definitions give different lists for some queries


def test_retrieval_still_ranks_with_bge(ctx):
    it = next(i for i in items_for("abl_simdef") if i["method"] == "retrieve_select" and i["c"] == 4)
    prep = prepare(it, ctx)
    ranked = ctx.retriever.rank("dense", it["qid"], it["query"], prep["candidates"])
    assert set(prep["shortlist"]) == set(ranked[:5])
    assert prep["recall_at_k"] == (1.0 if it["gold"] in ranked[:5] else 0.0)


def test_minilm_files_list_tools_in_the_same_order(ctx):
    names, _, _, idx = load_list_inputs(PROCESSED, alt=True)
    assert names == ctx.names and idx == ctx.idx


# ---------- rows and analysis ----------

def test_only_minilm_rows_get_the_simdef_field(ctx):
    it = items_for("abl_simdef")[0]
    plain = {k: v for k, v in it.items() if k != "simdef"}
    assert run.make_row(it, prepare(it, ctx), ctx.idx)["simdef"] == "minilm"
    assert "simdef" not in run.make_row(plain, prepare(plain, ctx), ctx.idx)


def test_analysis_never_treats_minilm_rows_as_main_rows():
    rows = pd.DataFrame([
        {"exp": "main_full_qwen", "qid": "q1", "model": "qwen", "method": "full_list", "N": 50, "c": 0,
         "outcome": "correct", "gold": "A"},
        {"exp": "abl_simdef", "qid": "q1", "model": "qwen", "method": "full_list", "N": 50, "c": 0,
         "outcome": "wrong", "gold": "A", "simdef": "minilm"},
    ])
    for col in analyze.COND_EXTRA:  # as load_results fills them
        values = rows[col] if col in rows else pd.Series([None] * len(rows))
        rows[col] = ["-" if pd.isna(v) else v for v in values.astype(object)]
    kept = analyze.main_rows(rows)
    assert list(kept["exp"]) == ["main_full_qwen"]
    deduped, _ = analyze.dedupe_cells(rows)  # different cells, so no "different outcomes" stop
    assert len(deduped) == 2
