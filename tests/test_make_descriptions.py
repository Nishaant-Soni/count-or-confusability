"""Tests for scripts/02_make_descriptions.py: the rules, the follow-ups, the cache, and the outputs."""

import csv
import importlib.util
import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.llm import LLM

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "02_make_descriptions.py"
spec = importlib.util.spec_from_file_location("make_descriptions", SCRIPT)
md = importlib.util.module_from_spec(spec)
spec.loader.exec_module(md)

TOOLS = {"Alpha": "Finds laws.", "Beta": "Searches space images.", "Gamma": "Books restaurants."}
NEIGHBORS = {"Alpha": ["Beta", "Gamma"], "Beta": ["Alpha", "Gamma"], "Gamma": ["Alpha", "Beta"]}
MODELS = {"rewriter": {"id": "vendor/rewriter", "in": 0.09, "out": 0.36, "rpm": 6000, "extra_body": {}}}


def text_of(n):
    return " ".join(["word"] * n)


def good(variant, near=("Beta",)):
    """A rewrite that follows every rule for its variant."""
    if variant == "terse":
        return "Finds relevant laws quickly."
    if variant == "contrastive":
        return f"Use this tool to find laws; for space images, use {near[0]} instead. " + text_of(25)
    return 'Finds laws. Example requests: "Find the law on X"; "Which law covers Y". ' + text_of(22)


class FakeLLM:
    """Stands in for llm.LLM: replies from a list, recording every prompt it was sent."""

    def __init__(self, replies, finish="stop"):
        self.replies, self.finish, self.prompts = list(replies), finish, []

    def generate(self, model_key, messages, max_tokens=20, est_prompt_tokens=0):
        assert model_key == "rewriter" and max_tokens == md.MAX_TOKENS
        self.prompts.append(messages)
        return {"text": self.replies.pop(0), "finish_reason": self.finish, "cached": False}


# ---------- the rules ----------

def test_clean_makes_one_line_with_straight_quotes():
    assert md.clean("  \u201cFinds laws.\u201d \n") == "Finds laws."
    assert md.clean('Finds laws.\nExample requests: "a"; "b"') == 'Finds laws. Example requests: "a"; "b"'
    assert md.clean(None) == ""


def test_terse_budget():
    assert md.problems("terse", text_of(15), ["Beta"]) == []
    assert "16 words" in md.problems("terse", text_of(16), ["Beta"])[0]
    assert md.problems("terse", "", ["Beta"]) == ["it is empty"]


def test_contrastive_needs_the_nearest_neighbor_exactly():
    assert md.problems("contrastive", good("contrastive"), ["Beta"]) == []
    for wrong in ("beta", "BetaTool"):  # wrong case, or part of a longer word
        text = good("contrastive").replace("Beta", wrong)
        assert md.problems("contrastive", text, ["Beta"]) == ['it must name Beta exactly as written, in "use Beta instead"']


def test_a_longer_name_or_a_plain_word_does_not_count_as_naming_the_neighbor():
    # PDF&URLTool contains URLTool, and a neighbor named "speak" is also an ordinary word
    assert not md.names_tool("for PDFs, use PDF&URLTool instead", "URLTool")
    assert md.names_tool("for domains, use URLTool instead", "URLTool", after="use")
    assert not md.names_tool("helps you speak English with a tutor", "speak", after="use")
    assert md.names_tool("for conversation practice, use speak instead", "speak", after="use")
    assert md.names_tool("for conversation practice, Use speak instead", "speak", after="use")


def test_contrastive_and_examples_share_the_word_budget():
    assert md.WORDS["contrastive"] == md.WORDS["examples"] == (30, 45)
    assert "it has 29 words" in md.problems("contrastive", "Use Beta. " + text_of(27), ["Beta"])[0]


def test_examples_need_two_or_three_quoted_requests():
    assert md.problems("examples", good("examples"), ["Beta"]) == []
    one = 'Finds laws. Example request: "Find the law on X". ' + text_of(25)
    assert md.problems("examples", one, ["Beta"]) == ["it has 1 example requests in double quotes, and it must have 2 or 3"]


# ---------- follow-ups ----------

def test_a_broken_rewrite_is_asked_for_again_with_the_problems():
    llm = FakeLLM([text_of(20), "Finds relevant laws quickly."])
    text, msgs, found, attempts = md.Rewriter(llm).rewrite("terse", md.first_messages("terse", "Alpha", TOOLS, NEIGHBORS), ["Beta"])
    assert (text, found, attempts) == ("Finds relevant laws quickly.", [], 2)
    follow_up = llm.prompts[1]
    assert follow_up[-2] == {"role": "assistant", "content": text_of(20)}
    assert "20 words" in follow_up[-1]["content"]


def test_gives_up_after_three_attempts():
    llm = FakeLLM([text_of(20)] * 3)
    _, _, found, attempts = md.Rewriter(llm).rewrite("terse", md.first_messages("terse", "Alpha", TOOLS, NEIGHBORS), ["Beta"])
    assert attempts == 3 and found and len(llm.prompts) == 3


def test_a_cut_off_reply_breaks_the_rules():
    llm = FakeLLM(["Finds laws."] * 3, finish="length")
    _, _, found, _ = md.Rewriter(llm).rewrite("terse", md.first_messages("terse", "Alpha", TOOLS, NEIGHBORS), ["Beta"])
    assert "it was cut off before the end" in found


def test_redo_asks_again_with_the_reviewer_note():
    replies = [good(v, NEIGHBORS[n]) for n in TOOLS for v in md.VARIANTS]
    replies.insert(1, "Finds laws, statutes, and court rulings.")  # the redo of Alpha's terse rewrite
    llm = FakeLLM(replies)
    variants, report = md.rewrite_all(list(TOOLS), TOOLS, NEIGHBORS, md.Rewriter(llm),
                                      {("Alpha", "terse"): "it drops the search function"})
    assert variants["terse"]["Alpha"] == "Finds laws, statutes, and court rulings."
    assert "it drops the search function" in llm.prompts[1][-1]["content"]
    assert report[0]["redone"] and report[0]["attempts"] == 2


def test_load_redo_rejects_unknown_tools(tmp_path):
    path = tmp_path / "redo.csv"
    path.write_text("tool,variant,note\nNope,terse,x\n")
    with pytest.raises(SystemExit):
        md.load_redo(path, TOOLS)
    assert md.load_redo(tmp_path / "missing.csv", TOOLS) == {}


# ---------- prompts never see queries ----------

def test_prompts_hold_only_descriptions_and_the_two_neighbors():
    msgs = md.first_messages("contrastive", "Alpha", TOOLS, NEIGHBORS)
    assert "Finds laws." in msgs[1]["content"] and "Beta" in msgs[1]["content"] and "Gamma" in msgs[1]["content"]
    for variant in ("terse", "examples"):  # no neighbor at all
        user = md.first_messages(variant, "Alpha", TOOLS, NEIGHBORS)[1]["content"]
        assert "Beta" not in user and "Gamma" not in user


def test_the_script_never_names_a_query_file():
    source = SCRIPT.read_text()
    for name in ("queries_", "all_clean_data", "query_emb"):
        assert name not in source


# ---------- the real cache ----------

def response(text):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text), finish_reason="stop")],
        usage=SimpleNamespace(prompt_tokens=200, completion_tokens=40,
                              completion_tokens_details=SimpleNamespace(reasoning_tokens=0)),
        model="vendor/rewriter", model_extra={"provider": "P"})


def test_a_rerun_is_served_from_the_cache_and_gives_the_same_outputs(tmp_path):
    replies = [response(good(v, NEIGHBORS[n])) for n in TOOLS for v in md.VARIANTS]
    client = SimpleNamespace(calls=0)

    def create(**kwargs):
        client.calls += 1
        return replies.pop(0)
    client.chat = SimpleNamespace(completions=SimpleNamespace(create=create))

    def make_llm():
        return LLM(cache_path=tmp_path / "c.sqlite", log_path=tmp_path / "log.jsonl", models=MODELS,
                   client=client, sleep=lambda s: None)

    first, _ = md.rewrite_all(list(TOOLS), TOOLS, NEIGHBORS, md.Rewriter(make_llm()), {})
    calls_after_first = client.calls
    rewriter = md.Rewriter(make_llm())
    second, _ = md.rewrite_all(list(TOOLS), TOOLS, NEIGHBORS, rewriter, {})
    assert calls_after_first == 9 and client.calls == 9 and rewriter.new_calls == 0
    assert first == second


# ---------- outputs ----------

def variants_for(tools):
    return {v: {n: good(v, NEIGHBORS[n]) for n in tools} for v in md.VARIANTS}


def test_outputs_cover_every_tool_and_the_sheet_has_its_columns(tmp_path):
    files = md.outputs(tmp_path / "p", tmp_path / "a", TOOLS, NEIGHBORS, variants_for(TOOLS))
    for v in md.VARIANTS:
        data = json.loads(files[tmp_path / "p" / f"descriptions_{v}.json"])
        assert list(data) == list(TOOLS)
    rows = list(csv.DictReader(io.StringIO(files[tmp_path / "a" / "rewrites_spotcheck.csv"])))
    assert list(rows[0]) == md.SHEET_COLUMNS and len(rows) == len(TOOLS)
    assert all(r[c] == "" for r in rows for c in md.RATING_COLUMNS)
    assert all(text.endswith("\n") for text in files.values())


def test_save_keeps_a_different_existing_file_unless_forced(tmp_path):
    path = tmp_path / "d.json"
    assert md.save(path, "a\n", force=False) == "written"
    assert md.save(path, "a\n", force=False) == "unchanged"
    assert md.save(path, "b\n", force=False) == "kept" and path.read_text() == "a\n"
    assert md.save(path, "b\n", force=True) == "written" and path.read_text() == "b\n"