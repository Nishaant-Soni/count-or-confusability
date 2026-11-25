"""Build tools.json, the dev and test query splits, and the neighbor files.

Existing outputs are kept, not overwritten: re-embedding on another machine or library
version can shift similarities slightly, which changes neighbor ranks, candidate lists,
shortlists, prompts, and cache keys. The script still recomputes every output and reports
any that differ from the committed file. Pass --force to rewrite them all.

Each step builds on the files actually on disk, not on this machine's recomputation, so a
missing file that gets regenerated always matches the files that were kept (for example,
neighbors are ranked from the committed similarities, and query embeddings follow the
committed query files).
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
FLOAT_TOL = 1e-4  # .npy differences below this are float noise, not a real change


def write_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)


def write_jsonl(path, df):
    df[FIELDS].to_json(path, orient="records", lines=True, force_ascii=False)


def read_json(path):
    with open(path) as f:
        return json.load(f)


def read_jsonl(path):
    with open(path) as f:
        return pd.DataFrame([json.loads(line) for line in f])


def records(df):
    return json.loads(df[FIELDS].to_json(orient="records"))


class Outputs:
    """Writes each output only if it is missing (or with --force), and records drift otherwise.

    Every method returns the version that is on disk afterwards: the committed file when it
    was kept, or the new value when it was written. Later steps build on that return value,
    so a regenerated file always matches the kept ones. `recomputed` (default: the value
    passed in) is what this machine would produce; a kept file that differs from it is drift.

    drift maps a file name to (level, detail): level "alarm" for a real change, "noise" for
    .npy differences below FLOAT_TOL, which change nothing downstream.
    """

    def __init__(self, out_dir, force):
        self.out_dir = Path(out_dir)
        self.force = force
        self.written, self.kept, self.drift = [], [], {}

    def _save(self, name, value, write, read, compare, recomputed):
        path = self.out_dir / name
        if path.exists() and not self.force:
            on_disk = read(path)
            self.kept.append(name)
            status = compare(on_disk, value if recomputed is None else recomputed)
            if status:
                self.drift[name] = status
            return on_disk
        write(path, value)
        self.written.append(name)
        return value

    def json(self, name, obj, recomputed=None):
        def compare(on_disk, other):
            return None if on_disk == json.loads(json.dumps(other)) else ("alarm", "content differs")
        return self._save(name, obj, write_json, read_json, compare, recomputed)

    def jsonl(self, name, df, recomputed=None):
        def compare(on_disk, other):
            return None if records(on_disk) == records(other) else ("alarm", "content differs")
        return self._save(name, df, write_jsonl, read_jsonl, compare, recomputed)

    def npy(self, name, arr, recomputed=None):
        def compare(on_disk, other):
            if on_disk.shape != other.shape:
                return ("alarm", f"shape {on_disk.shape} vs {other.shape}")
            diff = float(np.max(np.abs(on_disk.astype(np.float64) - other.astype(np.float64)))) if on_disk.size else 0.0
            if diff == 0:
                return None
            return ("alarm" if diff > FLOAT_TOL else "noise", f"max |diff| = {diff:.2e}")
        return self._save(name, arr, np.save, np.load, compare, recomputed)


def row_count_alarms(tool_emb, n_tools, query_emb, ids):
    """Each embedding row must belong to exactly one tool or query id; a mismatch is an alarm."""
    alarms = {}
    if tool_emb.shape[0] != n_tools:
        alarms["tool_emb_bge.npy"] = ("alarm", f"{tool_emb.shape[0]} rows for {n_tools} tools")
    if query_emb.shape[0] != len(ids):
        alarms["query_emb_bge.npy"] = ("alarm", f"{query_emb.shape[0]} rows for {len(ids)} query ids")
    return alarms


def noise_note(name):
    """What float noise in this file does and doesn't mean: ranks are only checked for the similarities."""
    if name.startswith("tool_sims"):
        return "neighbor ranks are checked separately (neighbors*.json)"
    return "committed file kept"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="rewrite outputs that already exist")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    out = Outputs(OUT, args.force)

    # 1. Tools (later steps use the version on disk)
    tools = out.json("tools.json", load_tools(RAW / "plugin_des.json"))
    names = list(tools)

    # 2. Queries, 3. word overlap and strata
    queries, load_stats = load_queries(RAW / "all_clean_data.csv", tools)
    queries["overlap"] = [overlap(q, tools[t]) for q, t in zip(queries["query"], queries.tool)]
    queries["stratum"] = assign_strata(queries.overlap)

    # 4. Dev set, then 5. test set from the remaining queries
    dev = sample_queries(queries, DEV_PER_STRATUM, max_per_tool=1, seed=DEV_SEED)
    remaining = queries[~queries.qid.isin(dev.qid)]
    test = sample_queries(remaining, TEST_PER_STRATUM, max_per_tool=2, seed=TEST_SEED)
    dev = out.jsonl("queries_dev.jsonl", dev)
    test = out.jsonl("queries_test.jsonl", test)

    # 6. Embeddings and neighbors. Neighbors are written from the similarities on disk, so a
    # regenerated neighbors file matches committed similarities; drift is judged against this
    # machine's own similarities, which is what would change the candidate lists.
    for key, suffix in (("bge", ""), ("minilm", "_alt")):
        recomputed_sim = similarity_matrix(tools, MODELS[key])
        sim = out.npy(f"tool_sims{suffix}.npy", recomputed_sim)
        out.json(f"neighbors{suffix}.json", rank_neighbors(names, sim),
                 recomputed=rank_neighbors(names, recomputed_sim))

    # 7. Retrieval embeddings (bge), stored so every machine gets identical shortlists. Query
    # embeddings follow the query files on disk, in their order, and the id file must match.
    tool_emb = out.npy("tool_emb_bge.npy", embed(tool_texts(tools), MODELS["bge"]).astype(np.float32))
    qrows = pd.concat([dev, test])
    query_emb = out.npy("query_emb_bge.npy", embed(query_texts(qrows["query"]), MODELS["bge"]).astype(np.float32))
    ids = out.json("query_emb_ids.json", list(qrows.qid))
    if ids != list(qrows.qid):
        out.drift["query_emb_ids.json"] = ("alarm", "does not match the committed query files' order")
    out.drift.update(row_count_alarms(tool_emb, len(names), query_emb, ids))

    print(f"Written: {out.written or 'none'}")
    print(f"Kept (already existed; pass --force to rewrite): {out.kept or 'none'}")
    alarms = {n: d for n, (level, d) in out.drift.items() if level == "alarm"}
    noise = {n: d for n, (level, d) in out.drift.items() if level == "noise"}
    if noise:
        print(f"Float noise only (below {FLOAT_TOL:g}):")
        for name, detail in noise.items():
            print(f"  {name}: {detail}; {noise_note(name)}")
    if alarms:
        print(f"WARNING: committed files differ from this machine's recomputation or from each other: {alarms}. "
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
    for label, df in (("dev (on disk)", dev), ("test (on disk)", test), ("test_200", test[test.order < 200])):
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
