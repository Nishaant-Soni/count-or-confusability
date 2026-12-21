"""Run one experiment from configs/experiments.yaml: python scripts/04_run.py --exp <name>."""

import argparse
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import tiktoken
import yaml
from openai import RateLimitError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.llm import (  # noqa: E402
    LLM, BudgetExceeded, RateLimitStop, cost_usd, load_models, model_manifest, run_status,
)
from src.methods import Context, apply_reuse, expand, load_queries, prepare, reuse_gaps  # noqa: E402
from src.prompts import parse_output  # noqa: E402
from src.results import (  # noqa: E402
    append_manifest, append_row, item_key, merge_and_compress, read_rows, update_last_manifest,
)

PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
DAILY_CAP_MARKER = "free-models-per-day"  # OpenRouter's 429 text once the day's free requests are used up
QWEN_TOKEN_RATIO = 1.1  # Qwen counted 5 to 15% more prompt tokens than cl100k (Nov 14)


def make_row(item, prep, idx, out=None):
    """One results row: the item key and fields, the list, and the prediction."""
    row = {k: v for k, v in item.items() if k != "query"}
    row.update({
        "gold_pos": prep["gold_pos"],
        "candidates": [idx[t] for t in prep["candidates"]],
        "shortlist": [idx[t] for t in prep["shortlist"]] if prep["shortlist"] else None,
        "pred": prep["pred"], "outcome": prep["outcome"], "p_correct": prep["p_correct"],
        "recall_at_k": prep["recall_at_k"], "max_filler_sim": prep["max_filler_sim"],
        "text": None, "reply_format": None,
        "prompt_tokens": None, "completion_tokens": None, "reasoning_tokens": None,
        "provider": None, "finish_reason": None,
    })
    if prep.get("padding"):  # padded items only, so every other results file keeps its exact bytes
        pad = prep["padding"]
        row.update({
            "pad_pids": pad["pad_pids"], "pad_pos": pad["pad_pos"], "pad_base_tokens": pad["base_tokens"],
            "pad_target_tokens": pad["target_tokens"], "pad_tokens": pad["padded_tokens"],
        })
    if out is not None:
        pred, outcome, reply_format = parse_output(out["text"], prep["shown"], item["gold"])
        row.update({
            "pred": pred, "outcome": outcome, "text": out["text"], "reply_format": reply_format,
            "prompt_tokens": out["prompt_tokens"], "completion_tokens": out["completion_tokens"],
            "reasoning_tokens": out.get("reasoning_tokens"), "provider": out.get("provider"),
            "finish_reason": out.get("finish_reason"),
        })
    return row


def summarize(rows):
    cells = defaultdict(list)
    for r in rows:
        cells[(r["model"] or "-", r["method"], r["retriever"] or "-", r["k"] or "-", r["N"], r["c"])].append(r)
    print(f"\n{'model':<8}{'method':<16}{'retr':<7}{'k':>3}{'N':>5}{'c':>3}{'n':>5}{'acc':>7}{'strict':>8}"
          f"{'wrong':>7}{'halluc':>8}{'invalid':>9}{'bare':>6}{'R@k':>6}")
    for (model, method, retr, k, N, c), rs in sorted(cells.items(), key=lambda kv: tuple(map(str, kv[0]))):
        ct = Counter(r["outcome"] for r in rs)
        acc = (sum(r["p_correct"] for r in rs) if method == "random" else ct["correct"]) / len(rs)
        # strict accuracy counts only JSON replies; it differs from acc only when some replies were bare
        bare = sum(r.get("reply_format") == "bare" for r in rs)
        strict = acc - sum(r["outcome"] == "correct" and r.get("reply_format") == "bare" for r in rs) / len(rs)
        recall = [r["recall_at_k"] for r in rs if r["recall_at_k"] is not None]
        rk = f"{sum(recall) / len(recall):.2f}" if recall else "-"
        print(f"{model:<8}{method:<16}{retr:<7}{k:>3}{N:>5}{c:>3}{len(rs):>5}{acc:>7.2f}{strict:>8.2f}"
              f"{ct['wrong']:>7}{ct['hallucinated']:>8}{ct['invalid']:>9}{bare:>6}{rk:>6}")
    called = [r for r in rows if r.get("completion_tokens") is not None]
    if called:
        print(f"providers: {dict(Counter((r['model'], r['provider']) for r in called))}")
        comp = [r["completion_tokens"] for r in called]
        reas = Counter(r["reasoning_tokens"] for r in called)
        print(f"completion tokens: mean {sum(comp) / len(comp):.1f}, max {max(comp)}; reasoning tokens: {dict(reas)}")
    padded = [r for r in rows if r.get("pad_target_tokens")]
    if padded:  # cl100k counts; the API's prompt_tokens are in each row for the per-model ratio (H5 analysis)
        ratio = [r["pad_tokens"] / r["pad_target_tokens"] for r in padded]
        print(f"padded prompts: {len(padded)}; length vs. the same query's N = 150 prompt (cl100k): "
              f"mean {sum(ratio) / len(ratio):.3f}, range {min(ratio):.3f} to {max(ratio):.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--yes", action="store_true", help="run after printing the cost estimate")
    ap.add_argument("--fresh", action="store_true", help="separate cache keys (run-to-run check)")
    ap.add_argument("--max-rate-limit-streak", type=int, default=10,
                    help="stop after this many items in a row fail with rate-limit errors (the daily "
                         "free-request cap); 0 disables the stop")
    args = ap.parse_args()
    if args.max_rate_limit_streak < 0:
        ap.error("--max-rate-limit-streak must be 0 (disabled) or positive")

    with open(ROOT / "configs" / "experiments.yaml") as f:
        all_cfgs = yaml.safe_load(f)
    cfg = all_cfgs[args.exp]
    models = load_models()
    ctx = Context(PROCESSED)
    tag = "fresh" if args.fresh or cfg.get("fresh") else ""
    if tag:
        print("fresh: separate cache keys, so every call is made anew (run-to-run check)")

    # 1. Expand, leave out cells another experiment covers (reuse rule), and skip completed items
    RESULTS.mkdir(exist_ok=True)
    plain, gz = RESULTS / f"{args.exp}.jsonl", RESULTS / f"{args.exp}.jsonl.gz"
    done = read_rows(plain, gz)
    expanded = expand(args.exp, cfg, load_queries(PROCESSED, cfg["split"], cfg.get("limit")))
    items, reused = apply_reuse(args.exp, cfg, expanded, all_cfgs, PROCESSED)
    for ref, n in reused.items():
        print(f"reuse: {n} cells left out, read from {ref}")
    if reused:
        kept = {item_key(it) for it in items}
        missing, absent = reuse_gaps(cfg, [it for it in expanded if item_key(it) not in kept], RESULTS)
        if absent:
            print(f"WARNING: no results yet for {absent}; run it before analysing {args.exp}")
        if missing:
            print(f"WARNING: {missing} reused cells are not in the referenced results yet (not run, or failed "
                  f"and awaiting a retry); complete those runs before analysing {args.exp}")
    items = [it for it in items if item_key(it) not in done]
    print(f"{args.exp}: {len(done)} items done, {len(items)} remaining")

    # 2. Estimate cost (tiktoken count, scaled to Qwen's tokenizer); no-call methods cost nothing
    enc = tiktoken.get_encoding("cl100k_base")
    prepared, est = [], 0.0
    for it in items:
        prep = prepare(it, ctx)
        tokens = 0
        if prep["messages"]:
            tokens = int(sum(len(enc.encode(m["content"])) for m in prep["messages"]) * QWEN_TOKEN_RATIO)
            est += cost_usd(models[it["model"]], tokens, 20)
        prepared.append((it, prep, tokens))
    n_calls = sum(1 for _, p, _ in prepared if p["messages"])
    print(f"{n_calls} model calls, {len(prepared) - n_calls} without a call; "
          f"estimated cost ${est:.4f} (cap ${cfg['budget_usd']}, cached calls cost nothing)")

    # 3. Wait for --yes
    if not args.yes:
        print("dry run: add --yes to run")
        return

    # 4. Run, appending each result to the plain file
    llm = LLM(budget_usd=cfg["budget_usd"]) if n_calls else None
    # The manifest records OpenRouter's listing for each pinned provider (responses only echo the
    # model ID). It is written at the first real call, so fully cached runs never touch the
    # network, and updated in `finally`, so a run that is interrupted or crashes keeps its record.
    manifest_path = RESULTS / f"{args.exp}.manifest.json"
    called_models = sorted({it["model"] for it, p, _ in prepared if p["messages"]})
    manifest = None
    error = None  # whatever ended the run early; run_status turns it into the manifest status
    failed = new_calls = 0
    # Items in a row whose call still failed with a rate-limit error after all retries. Any
    # successful call (cache hits included) resets it; other failures leave it unchanged.
    rate_limit_streak = 0
    try:
        for i, (it, prep, tokens) in enumerate(prepared, 1):
            out = None
            if prep["messages"]:
                assert llm is not None  # created whenever any item needs a call
                try:
                    out = llm.generate(it["model"], prep["messages"], tag=tag, est_prompt_tokens=tokens)
                except BudgetExceeded:
                    raise
                except RateLimitError as err:  # retried by llm.py first; the item is retried on the next run
                    failed += 1
                    rate_limit_streak += 1
                    print(f"  failed {it['model']} {it['method']} {it['qid']} N={it['N']} c={it['c']}: {err}")
                    if args.max_rate_limit_streak and DAILY_CAP_MARKER in str(err):
                        raise RateLimitStop(f"Free-request cap reached: OpenRouter reported {DAILY_CAP_MARKER}. "
                                            "Rerun tomorrow; finished items are saved.")
                    if args.max_rate_limit_streak and rate_limit_streak >= args.max_rate_limit_streak:
                        raise RateLimitStop(f"Free-request cap likely reached: {rate_limit_streak} items in a row "
                                            "failed with rate-limit errors. Rerun tomorrow; finished items are saved.")
                    continue
                except Exception as err:  # logged by llm.py; the item is retried on the next run
                    failed += 1
                    print(f"  failed {it['model']} {it['method']} {it['qid']} N={it['N']} c={it['c']}: {err}")
                    continue
                rate_limit_streak = 0
                if not out["cached"]:
                    new_calls += 1
                    if manifest is None:
                        manifest = {"started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                    "status": "running", "new_calls": 0, "spent_usd": 0,
                                    "models": [model_manifest(models[m]) for m in called_models]}
                        append_manifest(manifest_path, manifest)
            append_row(plain, make_row(it, prep, ctx.idx, out))
            if i % 50 == 0 or i == len(prepared):
                print(f"  {i}/{len(prepared)} done, spent ${llm.spent_usd if llm else 0:.4f}")
    except (BudgetExceeded, RateLimitStop) as err:  # stop cleanly; the merge step still runs
        error = err
        print(f"stopped: {err}")
    except BaseException as err:  # Ctrl-C or a crash: record it in the manifest, then re-raise
        error = err
        raise
    finally:
        if manifest is not None:
            status = run_status(error)
            manifest.update(status=status, new_calls=new_calls, spent_usd=round(llm.spent_usd, 6) if llm else 0,
                            ended=datetime.now(timezone.utc).isoformat(timespec="seconds"))
            update_last_manifest(manifest_path, manifest)
            print(f"manifest: {new_calls} new calls logged in results/{args.exp}.manifest.json ({status})")

    # 5. Merge and compress
    n = merge_and_compress(plain, gz)
    print(f"spent ${llm.spent_usd if llm else 0:.4f}; {failed} failed; {n} rows in {gz.relative_to(ROOT)}")
    summarize(read_rows(plain, gz).values())


if __name__ == "__main__":
    main()
