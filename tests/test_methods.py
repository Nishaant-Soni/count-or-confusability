import json
from collections import Counter
from pathlib import Path

import pytest

from src.lists import order_shortlist
from src.methods import METHODS, Context, expand, prepare
from src.results import item_key

PROCESSED = Path(__file__).resolve().parents[1] / "data" / "processed"
CFG = {"models": ["qwen", "nano"], "methods": list(METHODS), "retrievers": ["dense", "bm25"], "k": [3, 5],
       "N": [5, 150], "c": [0, 4]}


@pytest.fixture(scope="module")
def ctx():
    return Context(PROCESSED)


@pytest.fixture(scope="module")
def queries():
    with open(PROCESSED / "queries_dev.jsonl") as f:
        return [json.loads(line) for line in f][:5]


def test_expand_counts_and_unique_keys(queries):
    items = expand("t", CFG, queries)
    per_cell = 5 * 2 * 2  # queries x N x c
    counts = Counter(it["method"] for it in items)
    assert counts == {
        "full_list": per_cell * 2,             # x models
        "retrieve_select": per_cell * 2 * 2 * 2,  # x models x retrievers x k
        "oracle": per_cell * 2 * 2 * 2,
        "retriever_only": per_cell * 2,        # x retrievers
        "random": per_cell,
    }
    assert len({item_key(it) for it in items}) == len(items)


def test_expand_fills_only_the_fields_each_method_uses(queries):
    for it in expand("t", CFG, queries):
        m = it["method"]
        assert (it["model"] is not None) == (m in ("full_list", "retrieve_select", "oracle"))
        assert (it["retriever"] is not None) == (m in ("retrieve_select", "oracle", "retriever_only"))
        if m == "retriever_only":
            assert it["k"] == 1
        if m in ("full_list", "random"):
            assert it["k"] is None


def test_expand_defaults_and_unknown_method(queries):
    items = expand("t", {"models": ["qwen"], "methods": ["retrieve_select"], "N": [5], "c": [0]}, queries)
    assert {(it["retriever"], it["k"]) for it in items} == {("dense", 5)}
    with pytest.raises(ValueError):
        expand("t", {"models": ["qwen"], "methods": ["magic"], "N": [5], "c": [0]}, queries)


def test_full_list_matches_pilot_item_keys(queries):
    """full_list items keep the key fields the pilot used, so its results and cache stay valid."""
    it = expand("pilot", {"models": ["qwen"], "methods": ["full_list"], "N": [5], "c": [0]}, queries)[0]
    assert item_key(it) == ("pilot", it["qid"], "qwen", "full_list", 5, 0, None, None, "original", 0, False)


def test_prepare_per_method(ctx, queries):
    for it in expand("t", CFG, queries):
        p = prepare(it, ctx)
        m, gold = it["method"], it["gold"]
        assert len(p["candidates"]) == it["N"] and p["candidates"][p["gold_pos"]] == gold
        if m == "random":
            assert p["messages"] is None and p["p_correct"] == pytest.approx(1 / it["N"])
        elif m == "retriever_only":
            assert p["messages"] is None and p["pred"] in p["candidates"]
            assert p["outcome"] == ("correct" if p["pred"] == gold else "wrong")
            assert p["recall_at_k"] == (p["pred"] == gold)
        elif m == "full_list":
            assert p["shown"] == p["candidates"] and p["shortlist"] is None
            assert p["messages"][1]["content"].count("\n") >= it["N"]
        else:
            assert len(p["shortlist"]) == it["k"] and set(p["shortlist"]) <= set(p["candidates"])
            assert p["shortlist"] == order_shortlist(it["qid"], it["c"], it["N"], p["shortlist"])
            assert p["shown"] == p["shortlist"]
            assert all(f"\n{t}: " in "\n" + p["messages"][1]["content"] for t in p["shortlist"])
            if m == "oracle":
                assert gold in p["shortlist"]
            else:
                assert p["recall_at_k"] == (gold in p["shortlist"])


def test_shortlist_prompt_lists_only_the_shortlist(ctx, queries):
    it = expand("t", {"models": ["qwen"], "methods": ["retrieve_select"], "N": [150], "c": [4]}, queries)[0]
    p = prepare(it, ctx)
    tool_lines = p["messages"][1]["content"].split("\n\n")[0].split("\n")[1:]
    assert [line.split(": ")[0] for line in tool_lines] == p["shortlist"]


def test_oracle_and_retrieved_prompts_match_when_gold_is_retrieved(ctx, queries):
    cfg = {"models": ["qwen"], "methods": ["retrieve_select", "oracle"], "N": [5, 150], "c": [0, 4]}
    items = expand("t", cfg, queries)
    by_cell = {}
    for it in items:
        by_cell.setdefault((it["qid"], it["N"], it["c"]), {})[it["method"]] = prepare(it, ctx)
    matched = 0
    for cell in by_cell.values():
        if cell["retrieve_select"]["recall_at_k"]:
            assert cell["retrieve_select"]["messages"] == cell["oracle"]["messages"]
            matched += 1
    assert matched > 0
