"""Build tools.json, the dev and test query splits, and the neighbor files."""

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


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    # 1. Tools
    tools = load_tools(RAW / "plugin_des.json")
    names = list(tools)
    write_json(OUT / "tools.json", tools)

    # 2. Queries, 3. word overlap and strata
    queries, load_stats = load_queries(RAW / "all_clean_data.csv", tools)
    queries["overlap"] = [overlap(q, tools[t]) for q, t in zip(queries["query"], queries.tool)]
    queries["stratum"] = assign_strata(queries.overlap)

    # 4. Dev set, then 5. test set from the remaining queries
    dev = sample_queries(queries, DEV_PER_STRATUM, max_per_tool=1, seed=DEV_SEED)
    remaining = queries[~queries.qid.isin(dev.qid)]
    test = sample_queries(remaining, TEST_PER_STRATUM, max_per_tool=2, seed=TEST_SEED)
    write_jsonl(OUT / "queries_dev.jsonl", dev)
    write_jsonl(OUT / "queries_test.jsonl", test)

    # 6. Embeddings and neighbors
    sims = {}
    for key, suffix in (("bge", ""), ("minilm", "_alt")):
        sims[key] = similarity_matrix(tools, MODELS[key])
        np.save(OUT / f"tool_sims{suffix}.npy", sims[key])
        write_json(OUT / f"neighbors{suffix}.json", rank_neighbors(names, sims[key]))

    # 7. Retrieval embeddings (bge), stored so every machine gets identical shortlists
    np.save(OUT / "tool_emb_bge.npy", embed(tool_texts(tools), MODELS["bge"]).astype(np.float32))
    qrows = pd.concat([dev, test])
    np.save(OUT / "query_emb_bge.npy", embed(query_texts(qrows["query"]), MODELS["bge"]).astype(np.float32))
    write_json(OUT / "query_emb_ids.json", list(qrows.qid))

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

    idx = {n: i for i, n in enumerate(names)}
    neighbors = rank_neighbors(names, sims["bge"])
    print("\n20 random near-neighbor sets (bge, top 4) for the week-1 spot-check:")
    for name in random.Random(CHECK_SEED).sample(names, 20):
        top = ", ".join(f"{n} ({sims['bge'][idx[name], idx[n]]:.2f})" for n in neighbors[name][:4])
        print(f"  {name}: {top}")


if __name__ == "__main__":
    main()
