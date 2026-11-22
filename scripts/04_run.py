"""Run one experiment from configs/experiments.yaml: python scripts/04_run.py --exp <name>."""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import tiktoken
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.lists import build_list, load_list_inputs  # noqa: E402
from src.llm import LLM, BudgetExceeded, cost_usd, load_models  # noqa: E402
from src.prompts import build_messages, format_tools, parse_output  # noqa: E402
from src.results import append_row, item_key, merge_and_compress, read_rows  # noqa: E402

PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
METHODS = {"full_list"}
QWEN_TOKEN_RATIO = 1.1  # Qwen counted 5 to 15% more prompt tokens than cl100k (Nov 14)


def load_queries(split, limit):
    with open(PROCESSED / f"queries_{split}.jsonl") as f:
        rows = sorted((json.loads(line) for line in f), key=lambda r: r["order"])
    return rows[:limit] if limit else rows


def expand(name, cfg, queries):
    """One item per (query, model, method, N, c), with every field of the item key."""
    unknown = set(cfg["methods"]) - METHODS
    if unknown:
        raise SystemExit(f"methods not implemented yet: {sorted(unknown)}")
    items = []
    for q in queries:
        for model in cfg["models"]:
            for method in cfg["methods"]:
                for N in cfg["N"]:
                    for c in cfg["c"]:
                        items.append({
                            "exp": name, "qid": q["qid"], "model": model, "method": method,
                            "N": N, "c": c, "k": None, "retriever": None, "desc": "original",
                            "filler_seed": cfg.get("filler_seed", 0), "padded": False,
                            "query": q["query"], "gold": q["tool"], "stratum": q["stratum"],
                        })
    return items


def prepare(item, tools, list_inputs):
    names, neighbors, sim, idx = list_inputs
    lst, gold_pos, mfs = build_list(item["qid"], item["gold"], item["N"], item["c"], neighbors, names, sim, idx,
                                    filler_seed=item["filler_seed"])
    messages = build_messages(format_tools(lst, tools), item["query"])
    return lst, gold_pos, mfs, messages


def summarize(rows):
    cells = defaultdict(Counter)
    for r in rows:
        cells[(r["model"], r["method"], r["N"], r["c"])][r["outcome"]] += 1
    print(f"\n{'model':<8}{'method':<11}{'N':>5}{'c':>3}{'n':>5}{'acc':>7}{'wrong':>7}{'halluc':>8}{'invalid':>9}")
    for (model, method, N, c), ct in sorted(cells.items()):
        n = sum(ct.values())
        print(f"{model:<8}{method:<11}{N:>5}{c:>3}{n:>5}{ct['correct'] / n:>7.2f}{ct['wrong']:>7}"
              f"{ct['hallucinated']:>8}{ct['invalid']:>9}")
    providers = Counter(r.get("provider") for r in rows)
    completion = [r["completion_tokens"] for r in rows if r.get("completion_tokens") is not None]
    print(f"providers: {dict(providers)}")
    if completion:
        print(f"completion tokens: mean {sum(completion) / len(completion):.1f}, max {max(completion)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--yes", action="store_true", help="run after printing the cost estimate")
    ap.add_argument("--fresh", action="store_true", help="separate cache keys (run-to-run check)")
    args = ap.parse_args()

    with open(ROOT / "configs" / "experiments.yaml") as f:
        cfg = yaml.safe_load(f)[args.exp]
    models = load_models()
    with open(PROCESSED / "tools.json") as f:
        tools = json.load(f)
    list_inputs = load_list_inputs(PROCESSED)
    idx = list_inputs[3]

    # 1. Expand and skip completed items
    RESULTS.mkdir(exist_ok=True)
    plain, gz = RESULTS / f"{args.exp}.jsonl", RESULTS / f"{args.exp}.jsonl.gz"
    done = read_rows(plain, gz)
    items = [it for it in expand(args.exp, cfg, load_queries(cfg["split"], cfg.get("limit"))) if item_key(it) not in done]
    print(f"{args.exp}: {len(done)} items done, {len(items)} remaining")

    # 2. Estimate cost (tiktoken count, scaled to Qwen's tokenizer)
    enc = tiktoken.get_encoding("cl100k_base")
    prepared = []
    est = 0.0
    for it in items:
        lst, gold_pos, mfs, messages = prepare(it, tools, list_inputs)
        tokens = int(sum(len(enc.encode(m["content"])) for m in messages) * QWEN_TOKEN_RATIO)
        prepared.append((it, lst, gold_pos, mfs, messages, tokens))
        est += cost_usd(models[it["model"]], tokens, 20)
    print(f"estimated cost: ${est:.4f} (cap ${cfg['budget_usd']}, cached items cost nothing)")

    # 3. Wait for --yes
    if not args.yes:
        print("dry run: add --yes to run")
        return

    # 4. Run, appending each result to the plain file
    llm = LLM(budget_usd=cfg["budget_usd"])
    failed = 0
    try:
        for i, (it, lst, gold_pos, mfs, messages, tokens) in enumerate(prepared, 1):
            try:
                out = llm.generate(it["model"], messages, tag="fresh" if args.fresh else "", est_prompt_tokens=tokens)
            except BudgetExceeded:
                raise
            except Exception as err:  # logged by llm.py; the item is retried on the next run
                failed += 1
                print(f"  failed {it['qid']} N={it['N']} c={it['c']}: {err}")
                continue
            pred, outcome = parse_output(out["text"], lst, it["gold"])
            row = {k: v for k, v in it.items() if k != "query"}
            row.update({
                "gold_pos": gold_pos, "candidates": [idx[t] for t in lst], "shortlist": None,
                "pred": pred, "outcome": outcome, "recall_at_k": None, "max_filler_sim": mfs,
                "prompt_tokens": out["prompt_tokens"], "completion_tokens": out["completion_tokens"],
                "reasoning_tokens": out.get("reasoning_tokens"), "provider": out.get("provider"),
                "finish_reason": out.get("finish_reason"),
            })
            append_row(plain, row)
            if i % 20 == 0 or i == len(prepared):
                print(f"  {i}/{len(prepared)} done, spent ${llm.spent_usd:.4f}")
    except BudgetExceeded as err:
        print(f"stopped: {err}")

    # 5. Merge and compress
    n = merge_and_compress(plain, gz)
    print(f"spent ${llm.spent_usd:.4f}; {failed} failed; {n} rows in {gz.relative_to(ROOT)}")
    summarize(read_rows(plain, gz).values())


if __name__ == "__main__":
    main()
