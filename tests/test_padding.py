"""Tests for the prompt-length control: src/padding.py, the padded template, and 03_make_padding.py's paragraph rules."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from src.padding import choose_padding, message_tokens, padded_prompt, padding_pool
from src.prompts import PAD_HEADER, build_messages, build_padded_messages

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "03_make_padding.py"
spec = importlib.util.spec_from_file_location("make_padding", SCRIPT)
mp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mp)


def words(text):
    return len(text.split())


# ---------- the template ----------

def test_no_paragraphs_gives_exactly_the_normal_prompt():
    assert build_padded_messages("a: tool A", "find A") == build_messages("a: tool A", "find A")


def test_padding_sits_under_headers_around_the_tool_block():
    user = build_padded_messages("a: tool A", "find A", ["P1", "P2"], ["P3"])[1]["content"]
    assert user.index(PAD_HEADER) < user.index("P1") < user.index("Available tools:") < user.index("P3")
    assert user.count(PAD_HEADER) == 2
    assert user.endswith('User request: find A\n\nReply with {"tool": "<name>"}, using one tool name exactly as written above.')


# ---------- the filter ----------

def test_pool_skips_exactly_the_most_similar_share():
    rng = np.random.default_rng(0)
    emb = rng.normal(size=(20, 8))
    q = rng.normal(size=8)
    pool = padding_pool(q, emb, share=0.10)
    top2 = set(np.argsort(-(emb @ q))[:2].tolist())
    assert len(pool) == 18 and not top2 & set(pool) and pool == sorted(pool)


# ---------- choosing paragraphs ----------

def test_padding_comes_within_half_a_paragraph_of_the_need():
    before, after, pos = choose_padding("q1", 0, list(range(50)), [100] * 50, need=1040)
    total = 100 * len(before + after)
    assert abs(total - 1040) <= 50 and len(before) == pos


def test_every_c_shares_one_paragraph_order():
    b0, a0, _ = choose_padding("q1", 0, list(range(50)), [100] * 50, need=1000)
    b4, a4, _ = choose_padding("q1", 4, list(range(50)), [100] * 50, need=1000)
    assert b0 + a0 == b4 + a4  # same paragraphs in the same order; only the tool block's position may differ


def test_choices_are_deterministic_and_stay_in_the_pool():
    pool = [i for i in range(50) if i % 5]  # every fifth paragraph was skipped by the filter
    first = choose_padding("q7", 4, pool, [80] * 50, need=900)
    assert first == choose_padding("q7", 4, pool, [80] * 50, need=900)
    assert set(first[0] + first[1]) <= set(pool)


def test_padded_prompt_matches_the_long_prompt_length():
    names = [f"tool{i}" for i in range(150)]
    descriptions = {n: "does one specific thing for users" for n in names}
    texts = [" ".join(["filler"] * 100) for _ in range(60)]
    pad = SimpleNamespace(pids=[f"p{i:04d}" for i in range(60)], texts=texts, titles=["t"] * 60,
                          emb=np.eye(60, 8), count=words, tokens=[words(t + "\n\n") for t in texts],
                          header_tokens=words(PAD_HEADER + "\n"))
    messages, info = padded_prompt("q1", 4, "find a thing", np.ones(8) / np.sqrt(8), names[:20], names,
                                   descriptions, pad)
    assert info["target_tokens"] == message_tokens(build_messages("\n".join(f"{n}: {descriptions[n]}" for n in names),
                                                                  "find a thing"), words)
    assert abs(info["padded_tokens"] - info["target_tokens"]) <= 60  # within about half a paragraph
    assert info["padded_tokens"] == message_tokens(messages, words)


# ---------- 03_make_padding.py: paragraph rules ----------

def test_article_paragraph_takes_the_first_usable_one():
    short, good, braces = "A heading", " ".join(["word"] * 80), "{{Infobox}} " + " ".join(["word"] * 80)
    assert mp.article_paragraph(f"{short}\n{braces}\n\n{good}\n{good} more") == good
    assert mp.article_paragraph(" ".join(["word"] * 200)) is None  # too long
    assert mp.article_paragraph("") is None


def test_collect_takes_one_paragraph_per_article_and_stops_at_the_target():
    good = " ".join(["word"] * 80)
    articles = [{"title": f"T{i}", "url": f"u{i}", "text": good if i % 2 else "stub"} for i in range(40)]
    saved = mp.N_PARAGRAPHS
    try:
        mp.N_PARAGRAPHS = 5
        rows, read = mp.collect(iter(articles))
    finally:
        mp.N_PARAGRAPHS = saved
    assert [r["title"] for r in rows] == ["T1", "T3", "T5", "T7", "T9"] and read == 10
    assert [r["pid"] for r in rows] == ["p0000", "p0001", "p0002", "p0003", "p0004"]
