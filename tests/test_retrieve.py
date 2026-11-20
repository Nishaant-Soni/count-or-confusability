import json
from pathlib import Path

import numpy as np
import pytest

from src.embed import BGE_QUERY_INSTRUCTION, query_texts
from src.lists import build_list, load_list_inputs
from src.retrieve import Retriever, oracle_shortlist, recall_at_k, tokenize

PROCESSED = Path(__file__).resolve().parents[1] / "data" / "processed"


@pytest.fixture(scope="module")
def retriever():
    return Retriever(PROCESSED)


@pytest.fixture(scope="module")
def dev_lists():
    names, neighbors, sim, idx = load_list_inputs(PROCESSED)
    with open(PROCESSED / "queries_dev.jsonl") as f:
        dev = [json.loads(line) for line in f]
    out = []
    for q in dev:
        for N in (5, 150):
            for c in (0, 4):
                lst, _, _ = build_list(q["qid"], q["tool"], N, c, neighbors, names, sim, idx)
                out.append((q, N, c, lst))
    return out


def test_tokenize_splits_names():
    assert tokenize("HouseRentingTool: Find a flat") == ["house", "renting", "tool", "find", "a", "flat"]
    assert tokenize("MixerBox_WebSearchG_web_search") == ["mixer", "box", "web", "search", "g", "web", "search"]
    assert tokenize("PDF&URLTool") == ["pdf", "urltool"]


def test_query_instruction_is_prefixed():
    assert query_texts(["find a coupon"]) == [BGE_QUERY_INSTRUCTION + "find a coupon"]


def test_stored_embeddings_cover_dev_and_test(retriever):
    qids = set()
    for split in ("dev", "test"):
        with open(PROCESSED / f"queries_{split}.jsonl") as f:
            qids |= {json.loads(line)["qid"] for line in f}
    assert qids == set(retriever.query_emb)
    assert retriever.tool_emb.shape == (199, 384)
    assert np.allclose(np.linalg.norm(retriever.tool_emb, axis=1), 1, atol=1e-3)


@pytest.mark.parametrize("kind", ["dense", "bm25"])
def test_rank_is_a_permutation_of_the_list(retriever, dev_lists, kind):
    for q, N, c, lst in dev_lists:
        ranked = retriever.rank(kind, q["qid"], q["query"], lst)
        assert sorted(ranked) == sorted(lst) and len(ranked) == N


def test_dense_matches_manual_dot_product(retriever, dev_lists):
    q, _, _, lst = dev_lists[1]
    manual = sorted(lst, key=lambda t: -float(retriever.tool_emb[retriever.idx[t]] @ retriever.query_emb[q["qid"]]))
    assert retriever.rank("dense", q["qid"], q["query"], lst) == manual


def test_ranking_depends_on_scores_not_list_order(retriever, dev_lists):
    for kind in ("dense", "bm25"):
        q, _, _, lst = dev_lists[2]
        assert retriever.rank(kind, q["qid"], q["query"], lst) == retriever.rank(kind, q["qid"], q["query"], lst[::-1])


def test_bm25_finds_a_tool_named_in_the_query(retriever):
    lst = ["Discount", "SEOTool", "HouseRentingTool", "diceroller", "web_scraper"]
    assert retriever.rank("bm25", "x", "I want to rent a house", lst)[0] == "HouseRentingTool"


def test_unknown_inputs_raise(retriever):
    with pytest.raises(KeyError):
        retriever.rank("dense", "q99999", "anything", ["Discount", "SEOTool"])
    with pytest.raises(ValueError):
        retriever.rank("tfidf", "x", "anything", ["Discount", "SEOTool"])


def test_oracle_prompt_equals_retrieved_prompt_when_gold_is_retrieved(retriever, dev_lists):
    """Cost rule 2: when the top 5 holds the gold tool, the oracle shortlist is the same set,
    so after order_shortlist the two prompts are identical and the cache serves the oracle call."""
    from src.lists import order_shortlist
    same = differ = 0
    for q, N, c, lst in dev_lists:
        ranked = retriever.rank("dense", q["qid"], q["query"], lst)
        rts = order_shortlist(q["qid"], c, N, ranked[:5])
        oracle = order_shortlist(q["qid"], c, N, oracle_shortlist(ranked, q["tool"], 5))
        if recall_at_k(ranked, q["tool"], 5):
            assert rts == oracle
            same += 1
        else:
            assert rts != oracle and q["tool"] in oracle and q["tool"] not in rts
            differ += 1
    assert same and differ, "dev lists should exercise both cases"


def test_recall_and_oracle_shortlist():
    ranked = ["a", "b", "gold", "c", "d", "e", "f"]
    assert not recall_at_k(ranked, "gold", 2) and recall_at_k(ranked, "gold", 3)
    assert oracle_shortlist(ranked, "gold", 5) == ["gold", "a", "b", "c", "d"]
    assert oracle_shortlist(["gold", "a", "b", "c", "d"], "gold", 5) == ["gold", "a", "b", "c", "d"]
    assert len(oracle_shortlist(ranked, "gold", 3)) == 3
