"""Expand experiment entries into items, and prepare each item for its selection method."""

import json
from pathlib import Path

from src.lists import build_list, load_list_inputs, order_shortlist
from src.padding import Padding, padded_prompt
from src.prompts import build_messages, format_tools
from src.results import item_key, read_rows
from src.retrieve import Retriever, oracle_shortlist, recall_at_k

LLM_METHODS = ("full_list", "retrieve_select", "oracle")
NO_CALL_METHODS = ("retriever_only", "random")
METHODS = LLM_METHODS + NO_CALL_METHODS
# contrastive and examples replaced "detailed" (professor's feedback; team agreed Nov 24): length-matched,
# one adds a boundary against the tool's nearest neighbors, the other adds example requests
DESCS = ("original", "terse", "contrastive", "examples")
PAD_TARGET_N = 150  # a padded prompt matches the length of the same query's N = 150 prompt (plan §7, H5)
# Embedding model behind the near neighbors, the top-20 filler exclusion, and max_filler_sim. bge is the
# main definition; minilm (neighbors_alt.json, tool_sims_alt.npy) is the similarity-definition ablation
# (abl_simdef). Retrieval always uses bge, so abl_simdef tests the shared-embedding issue for H2.
SIMDEFS = ("bge", "minilm")


def load_queries(processed_dir, split, limit=None):
    """The split's queries in their stored order; limit takes the first n (balanced across strata)."""
    with open(Path(processed_dir) / f"queries_{split}.jsonl") as f:
        rows = sorted((json.loads(line) for line in f), key=lambda r: r["order"])
    return rows[:limit] if limit else rows


def expand(name, cfg, queries):
    """One item per (query, method, N, c, and the method's own settings), carrying every key field.

    full_list needs a model; retrieve_select and oracle need a model, a retriever, and k;
    retriever_only needs a retriever (k = 1); random needs neither. `retrievers` defaults to
    [dense], `k` to [5], and `descs` (the description variant shown in the prompt) to [original].
    `padded: true` (full_list only, N below PAD_TARGET_N) pads each prompt with Wikipedia paragraphs
    to the length of the same query's N = PAD_TARGET_N prompt (abl_length, H5).
    `simdef: minilm` builds the lists from the MiniLM neighbors and similarities instead of bge
    (abl_simdef). Only non-default items carry a `simdef` field, so every other results file keeps
    its exact bytes.
    """
    unknown = set(cfg["methods"]) - set(METHODS)
    if unknown:
        raise ValueError(f"unknown methods: {sorted(unknown)}; expected some of {METHODS}")
    descs = cfg.get("descs", ["original"])
    if set(descs) - set(DESCS):
        raise ValueError(f"unknown descs: {sorted(set(descs) - set(DESCS))}; expected some of {DESCS}")
    padded = cfg.get("padded", False)
    if not isinstance(padded, bool):
        raise ValueError(f"padded must be true or false, not {padded!r}")
    if padded and set(cfg["methods"]) != {"full_list"}:
        raise ValueError("padded applies to full_list only: the length control pads the full-list prompt")
    if padded and max(cfg["N"]) >= PAD_TARGET_N:
        raise ValueError(f"padded needs every N below {PAD_TARGET_N}, the length it pads to")
    simdef = cfg.get("simdef", "bge")
    if simdef not in SIMDEFS:
        raise ValueError(f"unknown simdef: {simdef!r}; expected one of {SIMDEFS}")
    retrievers, ks = cfg.get("retrievers", ["dense"]), cfg.get("k", [5])
    items = []
    for q in queries:
        for method in cfg["methods"]:
            for desc in descs:
                for N in cfg["N"]:
                    for c in cfg["c"]:
                        base = {
                            "exp": name, "qid": q["qid"], "model": None, "method": method, "N": N, "c": c,
                            "k": None, "retriever": None, "desc": desc,
                            "filler_seed": cfg.get("filler_seed", 0), "padded": padded,
                            "query": q["query"], "gold": q["tool"], "stratum": q["stratum"],
                        }
                        if simdef != "bge":  # only the ablation's items carry the field
                            base["simdef"] = simdef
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


def cell_key(item):
    """The item key without the experiment name: the same cell in two experiments has the same cell key."""
    return item_key(item)[1:]


def apply_reuse(name, cfg, items, all_cfgs, processed_dir):
    """Reuse rule (cost rule 3): drop items whose cell another experiment already covers.

    `reuse` in an entry lists main experiments (for example [main_rts_qwen]); every item whose
    cell key matches one of theirs is left out here, and the analysis reads that cell from the
    main experiment's results. Returns (kept items, {experiment: number of cells dropped}).
    """
    dropped = {}
    for ref in cfg.get("reuse", []):
        if ref not in all_cfgs:
            raise ValueError(f"{name} reuses {ref!r}, which is not in experiments.yaml")
        if ref == name:
            raise ValueError(f"{name} cannot reuse itself")
        ref_cfg = all_cfgs[ref]
        covered = {cell_key(it) for it in expand(ref, ref_cfg, load_queries(processed_dir, ref_cfg["split"],
                                                                             ref_cfg.get("limit")))}
        before = len(items)
        items = [it for it in items if cell_key(it) not in covered]
        dropped[ref] = before - len(items)
    return items, dropped


def reuse_gaps(cfg, dropped_items, results_dir):
    """Reused cells that the referenced experiments' results don't hold yet.

    apply_reuse decides from the main experiments' configs, so a cell is left out even if the
    main run hasn't happened or one of its items failed and awaits a retry. Returns
    (number of left-out cells missing from every referenced results file, refs with no results).
    """
    results_dir = Path(results_dir)
    present, absent = set(), []
    for ref in cfg.get("reuse", []):
        rows = read_rows(results_dir / f"{ref}.jsonl", results_dir / f"{ref}.jsonl.gz")
        if not rows:
            absent.append(ref)
        present |= {cell_key(r) for r in rows.values()}
    return sum(cell_key(it) not in present for it in dropped_items), absent


class Context:
    """Everything prepare() needs, loaded once per run."""

    def __init__(self, processed_dir):
        self.processed_dir = Path(processed_dir)
        with open(self.processed_dir / "tools.json") as f:
            self.tools = json.load(f)
        self.names, self.neighbors, self.sim, self.idx = load_list_inputs(self.processed_dir)
        self.retriever = Retriever(self.processed_dir)
        self._descs = {"original": self.tools}
        self._padding = None
        self._lists = {"bge": (self.neighbors, self.sim)}

    def lists(self, simdef="bge"):
        """(neighbors, sim) for building candidate lists; the MiniLM files are loaded the first time they're needed.

        Both files come from the same embedding model, and the tool order (names, idx) is the same
        for both, so candidate indices in the results mean the same tools.
        """
        if simdef not in self._lists:
            if simdef != "minilm":
                raise ValueError(f"unknown simdef: {simdef!r}; expected one of {SIMDEFS}")
            names, neighbors, sim, idx = load_list_inputs(self.processed_dir, alt=True)
            if names != self.names or idx != self.idx:
                raise ValueError("the MiniLM files list the tools in a different order from tools.json")
            self._lists[simdef] = (neighbors, sim)
        return self._lists[simdef]

    def descriptions(self, desc):
        """Tool descriptions shown in the prompt; variants come from 02_make_descriptions.py."""
        if desc not in self._descs:
            path = self.processed_dir / f"descriptions_{desc}.json"
            if not path.exists():
                raise FileNotFoundError(f"{path.name} is missing; run scripts/02_make_descriptions.py")
            with open(path) as f:
                self._descs[desc] = json.load(f)
        return self._descs[desc]

    def padding(self):
        """The Wikipedia paragraph pool from 03_make_padding.py, loaded the first time a padded item needs it.

        Lengths are counted with tiktoken cl100k_base, the same encoding as the cost estimate.
        """
        if self._padding is None:
            import tiktoken

            enc = tiktoken.get_encoding("cl100k_base")
            self._padding = Padding(self.processed_dir, lambda text: len(enc.encode(text)))
        return self._padding


def prepare(item, ctx):
    """Build the candidate list and, per method, the prompt or the no-call prediction.

    The list and the retrieval ranking always come from the original descriptions; `desc`
    only changes the description text shown in the prompt (implementation plan §6). The list's
    near neighbors, filler exclusion, and max_filler_sim come from the item's `simdef` (bge unless
    the item says minilm); retrieval always ranks with bge.

    Returns a dict with:
      candidates  the N tools in list order
      shown       the tools in the prompt (the list, or the ordered shortlist); None without a call
      messages    the prompt; None for retriever_only and random
      shortlist, recall_at_k, gold_pos, max_filler_sim
      pred, outcome, p_correct  filled in here only for the no-call methods
      padding     for padded items: pad_pids, pad_pos, and the base, target, and padded token counts
    """
    neighbors, sim = ctx.lists(item.get("simdef", "bge"))
    lst, gold_pos, mfs = build_list(item["qid"], item["gold"], item["N"], item["c"], neighbors,
                                    ctx.names, sim, ctx.idx, filler_seed=item["filler_seed"])
    out = {"candidates": lst, "gold_pos": gold_pos, "max_filler_sim": mfs, "shown": None, "messages": None,
           "shortlist": None, "recall_at_k": None, "pred": None, "outcome": None, "p_correct": None,
           "padding": None}
    method = item["method"]
    descriptions = ctx.descriptions(item["desc"]) if method in LLM_METHODS else None

    if method == "random":
        out["p_correct"] = 1 / item["N"]
        return out
    if method == "full_list":
        out["shown"] = lst
        if item.get("padded"):
            # The target is the same query's N = 150 list at the same c and filler seed (plan §7)
            long_list, _, _ = build_list(item["qid"], item["gold"], PAD_TARGET_N, item["c"], neighbors,
                                         ctx.names, sim, ctx.idx, filler_seed=item["filler_seed"])
            out["messages"], out["padding"] = padded_prompt(
                item["qid"], item["c"], item["query"], ctx.retriever.query_emb[item["qid"]],
                lst, long_list, descriptions, ctx.padding())
        else:
            out["messages"] = build_messages(format_tools(lst, descriptions), item["query"])
        return out

    ranked = ctx.retriever.rank(item["retriever"], item["qid"], item["query"], lst)
    out["recall_at_k"] = recall_at_k(ranked, item["gold"], item["k"])
    if method == "retriever_only":
        out["pred"] = ranked[0]
        out["outcome"] = "correct" if ranked[0] == item["gold"] else "wrong"
        return out

    chosen = ranked[: item["k"]] if method == "retrieve_select" else oracle_shortlist(ranked, item["gold"], item["k"])
    shown = order_shortlist(item["qid"], item["c"], item["N"], chosen)
    out.update(shown=shown, shortlist=shown, messages=build_messages(format_tools(shown, descriptions), item["query"]))
    return out
