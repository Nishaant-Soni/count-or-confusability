from collections import Counter
from pathlib import Path

import pytest

from src.methods import Context, apply_reuse, cell_key, expand, load_queries, prepare

PROCESSED = Path(__file__).resolve().parents[1] / "data" / "processed"
TEST = {"split": "test", "limit": 20}
MAIN = {
    "main_rts": {**TEST, "models": ["qwen"], "methods": ["retrieve_select"], "N": [5, 20, 50, 100, 150], "c": [0, 1, 4]},
    "main_full": {**TEST, "models": ["qwen"], "methods": ["full_list"], "N": [5, 20, 50, 100, 150], "c": [0, 1, 4]},
}


def run_reuse(name, cfg, cfgs):
    items = expand(name, cfg, load_queries(PROCESSED, cfg["split"], cfg.get("limit")))
    return items, *apply_reuse(name, cfg, items, cfgs, PROCESSED)


def test_abl_retriever_leaves_out_exactly_dense_k5():
    abl = {**TEST, "models": ["qwen"], "methods": ["retrieve_select"], "retrievers": ["dense", "bm25"],
           "k": [3, 5, 10], "N": [50, 150], "c": [0, 4], "reuse": ["main_rts"]}
    items, kept, dropped = run_reuse("abl_retriever", abl, {**MAIN, "abl_retriever": abl})
    left_out = [it for it in items if it not in kept]
    assert {(it["retriever"], it["k"]) for it in left_out} == {("dense", 5)}
    assert len(left_out) == dropped["main_rts"] == 20 * 2 * 2  # queries x N x c
    assert Counter((it["retriever"], it["k"]) for it in kept) == {
        (r, k): 20 * 2 * 2 for r in ("dense", "bm25") for k in (3, 5, 10) if (r, k) != ("dense", 5)}


def test_abl_desc_leaves_out_exactly_the_original_descriptions():
    abl = {**TEST, "models": ["qwen"], "methods": ["full_list"], "descs": ["original", "terse", "contrastive", "examples"],
           "N": [20, 100], "c": [0, 4], "reuse": ["main_full"]}
    items, kept, dropped = run_reuse("abl_desc", abl, {**MAIN, "abl_desc": abl})
    assert {it["desc"] for it in kept} == {"terse", "contrastive", "examples"}
    assert dropped["main_full"] == 20 * 2 * 2 and len(kept) == 3 * 20 * 2 * 2


def test_only_overlapping_queries_are_left_out():
    abl = {"split": "test", "limit": 30, "models": ["qwen"], "methods": ["retrieve_select"], "N": [50], "c": [0],
           "reuse": ["main_rts"]}
    items, kept, dropped = run_reuse("abl", abl, {**MAIN, "abl": abl})
    assert dropped["main_rts"] == 20 and len(kept) == 10  # main covers the first 20 test queries only
    assert {it["qid"] for it in kept}.isdisjoint({it["qid"] for it in items[:20]})


def test_a_different_filler_seed_is_a_different_cell():
    abl = {**TEST, "models": ["qwen"], "methods": ["full_list"], "N": [50, 150], "c": [0, 4], "filler_seed": 1,
           "reuse": ["main_full"]}
    items, kept, dropped = run_reuse("abl_seed", abl, {**MAIN, "abl_seed": abl})
    assert dropped["main_full"] == 0 and kept == items


def test_no_reuse_field_keeps_everything():
    cfg = {**TEST, "models": ["qwen"], "methods": ["full_list"], "N": [5], "c": [0]}
    items, kept, dropped = run_reuse("x", cfg, {"x": cfg})
    assert kept == items and dropped == {}


def test_bad_reuse_references_raise():
    cfg = {**TEST, "models": ["qwen"], "methods": ["full_list"], "N": [5], "c": [0], "reuse": ["missing"]}
    with pytest.raises(ValueError):
        run_reuse("x", cfg, {"x": cfg})
    cfg = {**cfg, "reuse": ["x"]}
    with pytest.raises(ValueError):
        run_reuse("x", cfg, {"x": cfg})


def test_cell_key_ignores_only_the_experiment_name():
    q = load_queries(PROCESSED, "test", 1)
    a = expand("a", MAIN["main_full"], q)[0]
    b = expand("b", MAIN["main_full"], q)[0]
    assert cell_key(a) == cell_key(b) and a["exp"] != b["exp"]


def test_desc_variant_changes_only_the_prompt_text():
    ctx = Context(PROCESSED)
    ctx._descs["terse"] = {n: f"short {i}" for i, n in enumerate(ctx.tools)}
    q = load_queries(PROCESSED, "test", 1)
    cfg = {"models": ["qwen"], "methods": ["full_list", "retrieve_select"], "descs": ["original", "terse"],
           "N": [50], "c": [4]}
    by = {(it["method"], it["desc"]): prepare(it, ctx) for it in expand("x", cfg, q)}
    for method in ("full_list", "retrieve_select"):
        orig, terse = by[(method, "original")], by[(method, "terse")]
        assert orig["candidates"] == terse["candidates"] and orig["shown"] == terse["shown"]
        assert orig["messages"] != terse["messages"]
        assert all(f"{t}: short " in terse["messages"][1]["content"] for t in terse["shown"])


def test_missing_description_file_raises(tmp_path):
    ctx = Context(PROCESSED)
    ctx.processed_dir = tmp_path  # an empty folder, so the test still holds once the description variants are committed
    with pytest.raises(FileNotFoundError):
        ctx.descriptions("contrastive")


@pytest.mark.parametrize("desc", ["poetic", "detailed"])  # "detailed" was replaced by contrastive and examples
def test_unknown_desc_raises(desc):
    with pytest.raises(ValueError):
        expand("x", {"models": ["qwen"], "methods": ["full_list"], "descs": [desc], "N": [5], "c": [0]},
               load_queries(PROCESSED, "test", 1))


def test_reuse_gaps_reports_missing_and_absent_results(tmp_path):
    from src.methods import reuse_gaps
    from src.results import append_row, merge_and_compress

    abl = {**TEST, "models": ["qwen"], "methods": ["retrieve_select"], "retrievers": ["dense", "bm25"],
           "N": [50], "c": [0], "reuse": ["main_rts"]}
    items, kept, _ = run_reuse("abl", abl, {**MAIN, "abl": abl})
    left_out = [it for it in items if it not in kept]
    assert len(left_out) == 20

    # no results file for main_rts yet
    assert reuse_gaps(abl, left_out, tmp_path) == (20, ["main_rts"])

    # main_rts has results for 15 of the 20 reused cells (5 failed and await a retry)
    main_items = expand("main_rts", MAIN["main_rts"], load_queries(PROCESSED, "test", 20))
    reused_cells = {cell_key(it) for it in left_out}
    done = [it for it in main_items if cell_key(it) in reused_cells][:15]
    for it in done:
        append_row(tmp_path / "main_rts.jsonl", {k: v for k, v in it.items() if k != "query"})
    merge_and_compress(tmp_path / "main_rts.jsonl", tmp_path / "main_rts.jsonl.gz")
    assert reuse_gaps(abl, left_out, tmp_path) == (5, [])
