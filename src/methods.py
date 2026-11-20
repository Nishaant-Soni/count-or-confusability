"""Expand experiment entries into items, and prepare each item for its selection method."""

import json
from pathlib import Path

from src.lists import build_list, load_list_inputs, order_shortlist
from src.prompts import build_messages, format_tools
from src.retrieve import Retriever, oracle_shortlist, recall_at_k

LLM_METHODS = ("full_list", "retrieve_select", "oracle")
NO_CALL_METHODS = ("retriever_only", "random")
METHODS = LLM_METHODS + NO_CALL_METHODS


def expand(name, cfg, queries):
    """One item per (query, method, N, c, and the method's own settings), carrying every key field.

    full_list needs a model; retrieve_select and oracle need a model, a retriever, and k;
    retriever_only needs a retriever (k = 1); random needs neither. `retrievers` defaults to
    [dense] and `k` to [5].
    """
    unknown = set(cfg["methods"]) - set(METHODS)
    if unknown:
        raise ValueError(f"unknown methods: {sorted(unknown)}; expected some of {METHODS}")
    retrievers, ks = cfg.get("retrievers", ["dense"]), cfg.get("k", [5])
    items = []
    for q in queries:
        for method in cfg["methods"]:
            for N in cfg["N"]:
                for c in cfg["c"]:
                    base = {
                        "exp": name, "qid": q["qid"], "model": None, "method": method, "N": N, "c": c,
                        "k": None, "retriever": None, "desc": "original",
                        "filler_seed": cfg.get("filler_seed", 0), "padded": False,
                        "query": q["query"], "gold": q["tool"], "stratum": q["stratum"],
                    }
                    if method == "full_list":
                        items += [{**base, "model": m} for m in cfg["models"]]
                    elif method in ("retrieve_select", "oracle"):
                        items += [{**base, "model": m, "retriever": r, "k": k}
                                  for m in cfg["models"] for r in retrievers for k in ks]
                    elif method == "retriever_only":
                        items += [{**base, "retriever": r, "k": 1} for r in retrievers]
                    else:
                        items.append(base)
    return items


class Context:
    """Everything prepare() needs, loaded once per run."""

    def __init__(self, processed_dir):
        processed_dir = Path(processed_dir)
        with open(processed_dir / "tools.json") as f:
            self.tools = json.load(f)
        self.names, self.neighbors, self.sim, self.idx = load_list_inputs(processed_dir)
        self.retriever = Retriever(processed_dir)


def prepare(item, ctx):
    """Build the candidate list and, per method, the prompt or the no-call prediction.

    Returns a dict with:
      candidates  the N tools in list order
      shown       the tools in the prompt (the list, or the ordered shortlist); None without a call
      messages    the prompt; None for retriever_only and random
      shortlist, recall_at_k, gold_pos, max_filler_sim
      pred, outcome, p_correct  filled in here only for the no-call methods
    """
    lst, gold_pos, mfs = build_list(item["qid"], item["gold"], item["N"], item["c"], ctx.neighbors,
                                    ctx.names, ctx.sim, ctx.idx, filler_seed=item["filler_seed"])
    out = {"candidates": lst, "gold_pos": gold_pos, "max_filler_sim": mfs, "shown": None, "messages": None,
           "shortlist": None, "recall_at_k": None, "pred": None, "outcome": None, "p_correct": None}
    method = item["method"]

    if method == "random":
        out["p_correct"] = 1 / item["N"]
        return out
    if method == "full_list":
        out["shown"] = lst
        out["messages"] = build_messages(format_tools(lst, ctx.tools), item["query"])
        return out

    ranked = ctx.retriever.rank(item["retriever"], item["qid"], item["query"], lst)
    out["recall_at_k"] = recall_at_k(ranked, item["gold"], item["k"])
    if method == "retriever_only":
        out["pred"] = ranked[0]
        out["outcome"] = "correct" if ranked[0] == item["gold"] else "wrong"
        return out

    chosen = ranked[: item["k"]] if method == "retrieve_select" else oracle_shortlist(ranked, item["gold"], item["k"])
    shown = order_shortlist(item["qid"], item["c"], item["N"], chosen)
    out.update(shown=shown, shortlist=shown, messages=build_messages(format_tools(shown, ctx.tools), item["query"]))
    return out
