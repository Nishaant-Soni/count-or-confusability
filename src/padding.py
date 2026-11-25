"""Padded prompts for the prompt-length control (H5, implementation plan §7).

A padded prompt is the N = 20 prompt for (query, c) plus Wikipedia paragraphs, added until
its length matches the same query's N = 150 prompt for the same c. Lengths are counted with
tiktoken cl100k_base as a model-agnostic proxy; the API's prompt_tokens are logged per call.

Each query skips the share of paragraphs most similar to it (PAD_SHARE, compared with the
stored bge embeddings), so the padding never carries a hint about the request. A
per-query share is used instead of a fixed cutoff because bge scores for unrelated text are
often well above 0.3, and a fixed threshold could reject most paragraphs.
"""

import json
import math
import random
from pathlib import Path

import numpy as np

from src.lists import seed_of
from src.prompts import PAD_HEADER, build_messages, build_padded_messages, format_tools

PAD_SHARE = 0.10  # frozen after the dev-set preview (task 7); noted in the README


def message_tokens(messages, count):
    """Prompt length as 04_run.py estimates it: the token count of every message's content."""
    return sum(count(m["content"]) for m in messages)


class Padding:
    """The paragraph pool from padding.jsonl and its bge embeddings, plus each paragraph's token count."""

    def __init__(self, processed_dir, count):
        processed_dir = Path(processed_dir)
        with open(processed_dir / "padding.jsonl") as f:
            rows = [json.loads(line) for line in f]
        self.pids = [r["pid"] for r in rows]
        self.texts = [r["text"] for r in rows]
        self.titles = [r["title"] for r in rows]
        self.emb = np.load(processed_dir / "padding_emb_bge.npy")
        if len(self.emb) != len(rows):
            raise ValueError(f"padding_emb_bge.npy has {len(self.emb)} rows for {len(rows)} paragraphs; "
                             "rerun scripts/03_make_padding.py")
        self.count = count
        self.tokens = [count(t + "\n\n") for t in self.texts]  # a paragraph plus its separator
        self.header_tokens = count(PAD_HEADER + "\n")


def padding_pool(query_vec, pad_emb, share=PAD_SHARE):
    """Indices of the paragraphs a query may use: every paragraph except the `share` most similar to it.

    Similarity is the dot product of normalized bge embeddings (the query embedding carries
    bge's retrieval instruction). Ties are broken by paragraph order, so the pool is exact.
    """
    sims = pad_emb @ query_vec
    n_skip = math.ceil(share * len(sims))
    skipped = set(np.argsort(-sims, kind="stable")[:n_skip].tolist())
    return [i for i in range(len(sims)) if i not in skipped]


def choose_padding(qid, c, pool, para_tokens, need):
    """Paragraph indices for one padded prompt, split around the tool block.

    One paragraph order per query, shared by every c (like the fillers), taken in order while
    adding the next paragraph brings the total closer to `need` tokens. The tool block goes at
    a paragraph boundary drawn from seed_of(qid, c, "pad_pos"). Returns (before, after, pos).
    """
    order = list(pool)
    random.Random(seed_of(qid, "padding")).shuffle(order)
    chosen, total = [], 0
    for i in order:
        if total + para_tokens[i] / 2 >= need:  # the next one would overshoot by more than it closes
            break
        chosen.append(i)
        total += para_tokens[i]
    pos = random.Random(seed_of(qid, c, "pad_pos")).randrange(len(chosen) + 1)
    return chosen[:pos], chosen[pos:], pos


def padded_prompt(qid, c, query, query_vec, short_list, long_list, descriptions, pad, share=PAD_SHARE):
    """Messages for the padded N = 20 prompt, and what to log about it.

    short_list is the N = 20 list and long_list the N = 150 list for the same (query, c);
    the padding brings the short prompt up to the long prompt's length.
    """
    short_block = format_tools(short_list, descriptions)
    base = message_tokens(build_messages(short_block, query), pad.count)
    target = message_tokens(build_messages(format_tools(long_list, descriptions), query), pad.count)
    need = target - base - 2 * pad.header_tokens  # room for up to two headers
    pool = padding_pool(query_vec, pad.emb, share)
    before, after, pos = choose_padding(qid, c, pool, pad.tokens, need)
    messages = build_padded_messages(short_block, query, [pad.texts[i] for i in before], [pad.texts[i] for i in after])
    tokens = message_tokens(messages, pad.count)
    info = {"pad_pids": [pad.pids[i] for i in before + after], "pad_pos": pos,
            "base_tokens": base, "target_tokens": target, "padded_tokens": tokens}
    return messages, info
