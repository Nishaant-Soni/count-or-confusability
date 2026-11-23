"""BM25 and dense retrieval over a candidate list."""

import json
import re
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

RETRIEVERS = ("dense", "bm25")


def tokenize(text):
    """Lowercase alphanumeric tokens, with camelCase and snake_case names split into words."""
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    return re.findall(r"[a-z0-9]+", text.lower())


class Retriever:
    """Ranks the tools of one candidate list for a query; retrieval never sees tools outside the list.

    Dense scores use the bge embeddings stored by 01_prepare_data.py (queries carry bge's
    retrieval instruction), so every machine produces the same ranking. BM25 is built over
    the `name: description` strings of the candidate list itself. Ties go to the tool listed
    earlier in tools.json.
    """

    def __init__(self, processed_dir):
        processed_dir = Path(processed_dir)
        with open(processed_dir / "tools.json") as f:
            self.tools = json.load(f)
        self.idx = {n: i for i, n in enumerate(self.tools)}
        self.tool_emb = np.load(processed_dir / "tool_emb_bge.npy")
        with open(processed_dir / "query_emb_ids.json") as f:
            qids = json.load(f)
        self.query_emb = dict(zip(qids, np.load(processed_dir / "query_emb_bge.npy")))
        self.tool_tokens = {n: tokenize(f"{n}: {d}") for n, d in self.tools.items()}

    def scores(self, retriever, qid, query, candidates):
        if retriever == "dense":
            if qid not in self.query_emb:
                raise KeyError(f"no stored embedding for {qid}; rerun scripts/01_prepare_data.py")
            rows = [self.idx[t] for t in candidates]
            return self.tool_emb[rows] @ self.query_emb[qid]
        if retriever == "bm25":
            bm25 = BM25Okapi([self.tool_tokens[t] for t in candidates])
            return bm25.get_scores(tokenize(query))
        raise ValueError(f"unknown retriever {retriever!r}; expected one of {RETRIEVERS}")

    def rank(self, retriever, qid, query, candidates):
        """All candidates, best first."""
        scores = self.scores(retriever, qid, query, candidates)
        order = sorted(range(len(candidates)), key=lambda i: (-float(scores[i]), self.idx[candidates[i]]))
        return [candidates[i] for i in order]


def recall_at_k(ranked, gold, k):
    return gold in ranked[:k]


def oracle_shortlist(ranked, gold, k=5):
    """The gold tool plus the k - 1 highest-ranked other tools (unordered; see lists.order_shortlist)."""
    return [gold] + [t for t in ranked if t != gold][: k - 1]
