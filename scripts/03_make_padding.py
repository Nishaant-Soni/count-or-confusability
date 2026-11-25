"""Stream Wikipedia paragraphs for the prompt-length control (H5), embed them, and preview padded prompts.

    python scripts/03_make_padding.py               # writes padding.jsonl and padding_emb_bge.npy if missing
    python scripts/03_make_padding.py --preview 5   # shows the filter and padded prompts for the first 5 dev queries

Paragraphs come from wikimedia/wikipedia (config 20231101.en, CC BY-SA 3.0 and GFDL), read with
streaming=True after a seeded shuffle buffer, so the full split is never downloaded. Each
article gives at most one paragraph: its first of 60 to 150 words without braces or table
pipes. Each paragraph keeps its article's title and URL for attribution.

Existing outputs are kept, not overwritten, as in 01_prepare_data.py: the committed
padding.jsonl is the pool every machine uses. Embeddings are built from the paragraphs on
disk. Pass --force to stream and embed again.

--preview reads dev queries only (never test), so calibrating the filter never looks at test
data. For each query it shows the paragraphs the filter skips and the most similar ones it
keeps; if a kept paragraph is on the request's topic, raise PAD_SHARE in src/padding.py. It
also writes each full padded prompt to audits/padding_preview.txt for reading.
"""

import argparse
import json
import re
import sys
from itertools import islice
from pathlib import Path

import numpy as np
import tiktoken

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.embed import MODELS, embed  # noqa: E402
from src.lists import build_list, load_list_inputs  # noqa: E402
from src.padding import PAD_SHARE, Padding, padded_prompt, padding_pool  # noqa: E402

PROCESSED = ROOT / "data" / "processed"
AUDITS = ROOT / "audits"
DATASET, CONFIG = "wikimedia/wikipedia", "20231101.en"
PAD_SEED = 0
SHUFFLE_BUFFER = 10_000
N_PARAGRAPHS = 2_000  # one per article, so about 2,000 articles (plan §7)
MAX_ARTICLES = 20_000  # safety stop if too few articles have a usable paragraph
MIN_WORDS, MAX_WORDS = 60, 150
PREVIEW_C = (0, 4)


def article_paragraph(text):
    """An article's first paragraph of MIN_WORDS to MAX_WORDS words, without braces or table pipes, or None."""
    for line in re.split(r"\n+", text or ""):
        line = " ".join(line.split())
        if MIN_WORDS <= len(line.split()) <= MAX_WORDS and not set(line) & set("{}|"):
            return line
    return None


def collect(articles):
    """One paragraph per article until N_PARAGRAPHS; returns (rows, articles read)."""
    rows, read = [], 0
    for article in islice(articles, MAX_ARTICLES):
        read += 1
        para = article_paragraph(article["text"])
        if para:
            rows.append({"pid": f"p{len(rows):04d}", "title": article["title"], "url": article["url"], "text": para})
            if len(rows) == N_PARAGRAPHS:
                break
    return rows, read


def stream_articles():
    from datasets import load_dataset  # imported here: only needed when streaming

    ds = load_dataset(DATASET, CONFIG, split="train", streaming=True)
    return ds.shuffle(seed=PAD_SEED, buffer_size=SHUFFLE_BUFFER)


def write_jsonl(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def make_outputs(force):
    """padding.jsonl, then padding_emb_bge.npy built from the paragraphs on disk."""
    pad_path, emb_path = PROCESSED / "padding.jsonl", PROCESSED / "padding_emb_bge.npy"
    if pad_path.exists() and not force:
        rows = read_jsonl(pad_path)
        print(f"Kept {pad_path.name} ({len(rows)} paragraphs; pass --force to stream again)")
    else:
        rows, read = collect(stream_articles())
        if len(rows) < N_PARAGRAPHS:
            sys.exit(f"only {len(rows)} usable paragraphs in {read} articles; nothing written")
        write_jsonl(pad_path, rows)
        print(f"Written {pad_path.name}: {len(rows)} paragraphs from {read} articles")

    emb = np.load(emb_path) if emb_path.exists() and not force else None
    if emb is not None and len(emb) == len(rows):
        print(f"Kept {emb_path.name}")
    else:
        if emb is not None:
            print(f"{emb_path.name} has {len(emb)} rows for {len(rows)} paragraphs; rebuilding it")
        emb = embed([r["text"] for r in rows], MODELS["bge"]).astype(np.float32)  # passages: no query instruction
        np.save(emb_path, emb)
        print(f"Written {emb_path.name}")
    return rows


def preview(n_queries, count):
    """The filter and a padded prompt at each c for the first n dev queries (dev only, never test)."""
    with open(PROCESSED / "tools.json") as f:
        tools = json.load(f)
    names, neighbors, sim, idx = load_list_inputs(PROCESSED)
    with open(PROCESSED / "query_emb_ids.json") as f:
        qvec = dict(zip(json.load(f), np.load(PROCESSED / "query_emb_bge.npy")))
    queries = sorted(read_jsonl(PROCESSED / "queries_dev.jsonl"), key=lambda q: q["order"])[:n_queries]
    pad = Padding(PROCESSED, count)
    full, ratios = [], []
    for q in queries:
        sims = pad.emb @ qvec[q["qid"]]
        kept = padding_pool(qvec[q["qid"]], pad.emb)
        skipped = sorted(set(range(len(sims))) - set(kept), key=lambda i: -sims[i])
        nearest_kept = sorted(kept, key=lambda i: -sims[i])[:3]
        print(f"\n{q['qid']} ({q['tool']}): {q['query']}")
        print(f"  skipped {len(skipped)} paragraphs (similarity {sims[skipped[-1]]:.2f} to {sims[skipped[0]]:.2f}); "
              "most similar skipped:")
        for i in skipped[:3]:
            print(f"    {sims[i]:.2f}  {pad.titles[i]}")
        print("  most similar KEPT (should be off-topic for this request):")
        for i in nearest_kept:
            print(f"    {sims[i]:.2f}  {pad.titles[i]}: {' '.join(pad.texts[i].split()[:18])} ...")
        for c in PREVIEW_C:
            short, _, _ = build_list(q["qid"], q["tool"], 20, c, neighbors, names, sim, idx)
            long, _, _ = build_list(q["qid"], q["tool"], 150, c, neighbors, names, sim, idx)
            messages, info = padded_prompt(q["qid"], c, q["query"], qvec[q["qid"]], short, long, tools, pad)
            ratio = info["padded_tokens"] / info["target_tokens"]
            ratios.append(ratio)
            print(f"  c={c}: N=20 prompt {info['base_tokens']} tokens, N=150 prompt {info['target_tokens']}, "
                  f"padded {info['padded_tokens']} ({ratio:.3f}); {len(info['pad_pids'])} paragraphs, "
                  f"tool block after paragraph {info['pad_pos']}")
            full.append(f"===== {q['qid']}, c = {c} =====\n" + "\n\n".join(m["content"] for m in messages))
    out = AUDITS / "padding_preview.txt"
    AUDITS.mkdir(exist_ok=True)
    out.write_text("\n\n".join(full) + "\n")
    print(f"\npadded/target length ratio: {min(ratios):.3f} to {max(ratios):.3f}; "
          f"filter skips the top {PAD_SHARE:.0%} per query")
    print(f"full padded prompts written to {out.relative_to(ROOT)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="stream and embed again, replacing existing outputs")
    ap.add_argument("--preview", type=int, metavar="N", help="preview the filter and padded prompts for N dev queries")
    args = ap.parse_args()

    rows = make_outputs(args.force)
    enc = tiktoken.get_encoding("cl100k_base")
    count = lambda text: len(enc.encode(text))  # noqa: E731
    lengths = [len(r["text"].split()) for r in rows]
    tokens = [count(r["text"]) for r in rows]
    print(f"Paragraphs: {len(rows)}; words mean {sum(lengths) / len(lengths):.0f} ({min(lengths)} to {max(lengths)}); "
          f"tokens mean {sum(tokens) / len(tokens):.0f}")
    if args.preview:
        preview(args.preview, count)


if __name__ == "__main__":
    main()
