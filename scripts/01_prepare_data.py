"""Build tools.json, the dev and test query splits, and the neighbor files.

Existing outputs are kept, not overwritten: re-embedding on another machine or library
version can shift similarities slightly, which changes neighbor ranks, candidate lists,
shortlists, prompts, and cache keys. The script still recomputes every output and reports
any that differ from the committed file. Pass --force to rewrite them all.
"""

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import STRATA, assign_strata, load_queries, load_tools, overlap, sample_queries  # noqa: E402
from src.embed import MODELS, embed, query_texts, rank_neighbors, similarity_matrix, tool_texts  # noqa: E402

RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"

DEV_SEED, TEST_SEED, CHECK_SEED = 0, 1, 2
DEV_PER_STRATUM = {"low": 14, "mid": 13, "high": 13}  # 40 queries
TEST_PER_STRATUM = {s: 100 for s in STRATA}  # 300 queries
FIELDS = ["qid", "query", "tool", "overlap", "stratum", "order"]


def write_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)


def write_jsonl(path, df):
    df[FIELDS].to_json(path, orient="records", lines=True, force_ascii=False)


class Outputs:
    """Writes each output only if it is missing (or with --force), and records drift otherwise."""

    def __init__(self, force):
        self.force = force
        self.written, self.kept, self.drifted = [], [], []

    def save(self, name, value, writer, same):
        path = OUT / name
        if path.exists() and not self.force:
            self.kept.append(name)
            if not same(path, value):
                self.drifted.append(name)
            return
        writer(path, value)
        self.written.append(name)

    def json(self, name, obj):
        def same(path, value):
            with open(path) as f:
                return json.load(f) == json.loads(json.dumps(value))
        self.save(name, obj, write_json, same)

    def jsonl(self, name, df):
        def same(path, value):
            with open(path) as f:
                return [json.loads(line) for line in f] == json.loads(value[FIELDS].to_json(orient="records"))
        self.save(name, df, write_jsonl, same)

    def npy(self, name, arr):
        self.save(name, arr, np.save, lambda path, value: np.array_equal(np.load(path), value))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="rewrite outputs that already exist")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    out = Outputs(args.force)

    # 1. Tools
    tools = load_tools(RAW / "plugin_des.json")
    names = list(tools)
    out.json("tools.json", tools)

    # 2. Queries, 3. word overlap and strata
    queries, load_stats = load_queries(RAW / "all_clean_data.csv", tools)
    queries["overlap"] = [overlap(q, tools[t]) for q, t in zip(queries["query"], queries.tool)]
    queries["stratum"] = assign_strata(queries.overlap)

    # 4. Dev set, then 5. test set from the remaining queries
    dev = sample_queries(queries, DEV_PER_STRATUM, max_per_tool=1, seed=DEV_SEED)
    remaining = queries[~queries.qid.isin(dev.qid)]
    test = sample_queries(remaining, TEST_PER_STRATUM, max_per_tool=2, seed=TEST_SEED)
    out.jsonl("queries_dev.jsonl", dev)
    out.jsonl("queries_test.jsonl", test)

    # 6. Embeddings and neighbors
    for key, suffix in (("bge", ""), ("minilm", "_alt")):
        sim = similarity_matrix(tools, MODELS[key])
        out.npy(f"tool_sims{suffix}.npy", sim)
        out.json(f"neighbors{suffix}.json", rank_neighbors(names, sim))

    # 7. Retrieval embeddings (bge), stored so every machine gets identical shortlists
    out.npy("tool_emb_bge.npy", embed(tool_texts(tools), MODELS["bge"]).astype(np.float32))
    qrows = pd.concat([dev, test])
    out.npy("query_emb_bge.npy", embed(query_texts(qrows["query"]), MODELS["bge"]).astype(np.float32))
    out.json("query_emb_ids.json", list(qrows.qid))

    print(f"Written: {out.written or 'none'}")
    print(f"Kept (already existed; pass --force to rewrite): {out.kept or 'none'}")
    if out.drifted:
        print(f"WARNING: this machine's recomputation differs from the committed file for {out.drifted}. "
              "The committed files were kept, so experiments are unaffected; do not pass --force unless "
              "the team agrees to change them.")

    # Checks
    print(f"Tools: {len(tools)}")
    print(
        f"Queries: {load_stats['rows']} rows; dropped {load_stats['dropped_rows']} "
        f"({load_stats['conflicting_texts']} texts with conflicting labels, plus exact duplicates); "
        f"{len(queries)} kept"
    )
    print("All queries per stratum:", queries.stratum.value_counts().reindex(STRATA).to_dict())
    print(f"Median nonzero overlap (mid/high cut): {queries.overlap[queries.overlap > 0].median():.3f}")
    for label, df in (("dev", dev), ("test", test), ("test_200", test[test.order < 200])):
        counts = df.stratum.value_counts().reindex(STRATA).to_dict()
        print(f"{label}: {len(df)} queries, per stratum {counts}, max per tool {df.tool.value_counts().max()}")
    assert not set(dev["query"]) & set(test["query"]), "dev and test share a query text"

    # The spot-check reads the files on disk, since those are what the experiments use
    idx = {n: i for i, n in enumerate(names)}
    sim = np.load(OUT / "tool_sims.npy")
    with open(OUT / "neighbors.json") as f:
        neighbors = json.load(f)
    print("\n20 random near-neighbor sets (bge, top 4) for the week-1 spot-check:")
    for name in random.Random(CHECK_SEED).sample(names, 20):
        top = ", ".join(f"{n} ({sim[idx[name], idx[n]]:.2f})" for n in neighbors[name][:4])
        print(f"  {name}: {top}")


if __name__ == "__main__":
    main()
