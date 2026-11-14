"""Nested candidate lists, gold positions, and padded prompts."""

import hashlib
import json
import random
from pathlib import Path

import numpy as np

TOP_EXCLUDE = 20  # the gold tool's most similar tools never appear as fillers


def seed_of(*parts):
    """Stable seed from an item's identity. Never use built-in hash(): it changes per process."""
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def load_list_inputs(processed_dir, alt=False):
    """Tool names, neighbor rankings, similarity matrix, and name -> index map.

    alt=True loads the MiniLM files for the similarity-definition ablation, so the
    neighbors and the similarities always come from the same embedding model.
    """
    processed_dir = Path(processed_dir)
    suffix = "_alt" if alt else ""
    with open(processed_dir / "tools.json") as f:
        names = list(json.load(f))
    with open(processed_dir / f"neighbors{suffix}.json") as f:
        neighbors = json.load(f)
    sim = np.load(processed_dir / f"tool_sims{suffix}.npy")
    idx = {n: i for i, n in enumerate(names)}
    return names, neighbors, sim, idx


def build_list(qid, gold, N, c, neighbors, names, sim, idx, filler_seed=0):
    """Candidate list of N tools for one query, with c near-neighbor distractors.

    One filler order per query is shared by every c and N, so fillers are nested across N
    and the c = 4 fillers are a subset of the c = 0 fillers at the same N. The gold position
    depends only on (qid, N), so it is the same for every c.

    Returns (items, gold_pos, max_filler_sim); max_filler_sim is NaN when there are no fillers.
    """
    top = neighbors[gold][:TOP_EXCLUDE]
    near = top[:c]
    excluded = set(top)
    pool = sorted(t for t in names if t != gold and t not in excluded)
    n_fillers = N - 1 - c
    if not 0 <= n_fillers <= len(pool):
        raise ValueError(f"N={N}, c={c} needs {n_fillers} fillers; {len(pool)} available")

    random.Random(seed_of(qid, "filler", filler_seed)).shuffle(pool)  # same order for every c and N
    fillers = pool[:n_fillers]
    distractors = near + fillers
    random.Random(seed_of(qid, c, N, "order")).shuffle(distractors)
    gold_pos = random.Random(seed_of(qid, N, "gold_pos")).randrange(N)  # same for every c
    items = distractors[:gold_pos] + [gold] + distractors[gold_pos:]
    mfs = max((float(sim[idx[gold], idx[f]]) for f in fillers), default=float("nan"))
    return items, gold_pos, mfs


def order_shortlist(qid, c, N, tools):
    """Order a shortlist so it depends only on the set of tools, not on how it was found.

    An oracle shortlist with the same tools as the retrieved one then gives an identical
    prompt, which the cache serves for free.
    """
    items = sorted(tools)
    random.Random(seed_of(qid, c, N, "shortlist")).shuffle(items)
    return items
