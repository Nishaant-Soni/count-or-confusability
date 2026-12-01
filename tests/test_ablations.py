"""Tests for task 20: the abl_desc and abl_length entries, and padded items in methods.py and 04_run.py."""

import importlib.util
from pathlib import Path

import pytest
import yaml

from src.methods import PAD_TARGET_N, Context, apply_reuse, expand, load_queries, prepare
from src.prompts import PAD_HEADER, build_messages, format_tools

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
CFGS = yaml.safe_load(open(ROOT / "configs" / "experiments.yaml"))

spec = importlib.util.spec_from_file_location("run", ROOT / "scripts" / "04_run.py")
run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run)

PAD_FIELDS = {"pad_pids", "pad_pos", "pad_base_tokens", "pad_target_tokens", "pad_tokens"}


def items_for(name):
    cfg = CFGS[name]
    return expand(name, cfg, load_queries(PROCESSED, cfg["split"], cfg.get("limit")))


@pytest.fixture(scope="module")
def ctx():
    return Context(PROCESSED)


# ---------- the entries ----------

def test_abl_desc_leaves_out_the_original_cells():
    items, dropped = apply_reuse("abl_desc", CFGS["abl_desc"], items_for("abl_desc"), CFGS, PROCESSED)
    assert dropped == {"main_full_qwen": 800}  # 200 queries x 2 N x 2 c with the original descriptions
    assert len(items) == 2400 and {it["desc"] for it in items} == {"terse", "contrastive", "examples"}
    assert not any(it["padded"] for it in items)


def test_abl_length_is_padded_full_list_at_n20():
    items = items_for("abl_length")
    assert len(items) == 400
    assert {(it["method"], it["N"], it["padded"], it["desc"]) for it in items} == {("full_list", 20, True, "original")}
    assert {it["c"] for it in items} == {0, 4}


def test_padded_needs_full_list_a_short_list_and_a_boolean():
    queries = load_queries(PROCESSED, "dev", 1)
    base = {"models": ["qwen"], "methods": ["full_list"], "split": "dev", "N": [20], "c": [0], "padded": True}
    expand("t", base, queries)  # valid
    for bad in ({"methods": ["retrieve_select"]}, {"N": [PAD_TARGET_N]}, {"padded": "yes"}):
        with pytest.raises(ValueError):
            expand("t", {**base, **bad}, queries)


def test_unpadded_entries_are_unchanged():
    assert not any(it["padded"] for it in items_for("main_full_qwen"))


# ---------- padded prompts ----------

def test_a_padded_item_matches_the_n150_length(ctx):
    item = items_for("abl_length")[1]  # c = 4
    prep = prepare(item, ctx)
    user = prep["messages"][1]["content"]
    assert PAD_HEADER in user and len(prep["shown"]) == 20 and prep["shown"] == prep["candidates"]
    pad = prep["padding"]
    assert 0.9 < pad["padded_tokens"] / pad["target_tokens"] < 1.1
    assert pad["base_tokens"] < pad["target_tokens"] and len(pad["pad_pids"]) > 0
    # the tool block is the same N = 20 block an unpadded prompt shows
    assert format_tools(prep["shown"], ctx.tools) in user


def test_the_same_item_unpadded_has_no_padding(ctx):
    item = {**items_for("abl_length")[1], "padded": False}
    prep = prepare(item, ctx)
    assert prep["padding"] is None
    assert prep["messages"] == build_messages(format_tools(prep["shown"], ctx.tools), item["query"])


# ---------- results rows ----------

def test_only_padded_rows_get_the_padding_fields(ctx):
    padded_item = items_for("abl_length")[0]
    plain_item = {**padded_item, "padded": False}
    padded_row = run.make_row(padded_item, prepare(padded_item, ctx), ctx.idx)
    plain_row = run.make_row(plain_item, prepare(plain_item, ctx), ctx.idx)
    assert not PAD_FIELDS & set(plain_row)  # every existing results file keeps its exact bytes
    assert set(padded_row) == set(plain_row) | PAD_FIELDS
    assert padded_row["pad_tokens"] == prepare(padded_item, ctx)["padding"]["padded_tokens"]
