"""The pre-registered analysis choices stay exactly as agreed (configs/preregistered.yaml)."""

import json
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"


def prereg():
    with open(ROOT / "configs" / "preregistered.yaml") as f:
        return yaml.safe_load(f)


def load_queries(split):
    with open(PROCESSED / f"queries_{split}.jsonl") as f:
        return [json.loads(line) for line in f]


def test_exclusion_is_the_agreed_six_tools():
    assert sorted(prereg()["excluded_gold_tools"]) == sorted([
        "web_requests", "internetSearch", "MixerBox_WebSearchG_web_search",
        "metaphor_search_api", "total_query_meta_search_engine", "jini",
    ])


def test_every_excluded_tool_is_in_the_catalog():
    with open(PROCESSED / "tools.json") as f:
        tools = json.load(f)
    assert set(prereg()["excluded_gold_tools"]) <= set(tools)


def test_affected_queries():
    excluded = set(prereg()["excluded_gold_tools"])
    test = [q for q in load_queries("test") if q["tool"] in excluded]
    assert sum(q["order"] < 200 for q in test) == 5   # test_200
    assert len(test) == 10                             # test_300
    assert sum(q["tool"] in excluded for q in load_queries("dev")) == 3


def test_covariates_are_the_agreed_three():
    cov = prereg()["covariates"]
    assert {k: v["role"] for k, v in cov.items()} == {
        "query_margin_4": "primary", "query_margin_1": "sensitivity", "gold_neighbor_sim": "secondary"}


def test_covariates_are_computable_for_every_query():
    """Every covariate can be computed from committed files alone, for every dev and test query."""
    with open(PROCESSED / "tools.json") as f:
        idx = {n: i for i, n in enumerate(json.load(f))}
    with open(PROCESSED / "neighbors.json") as f:
        neighbors = json.load(f)
    with open(PROCESSED / "query_emb_ids.json") as f:
        qpos = {q: i for i, q in enumerate(json.load(f))}
    q_emb, t_emb = np.load(PROCESSED / "query_emb_bge.npy"), np.load(PROCESSED / "tool_emb_bge.npy")
    sim = np.load(PROCESSED / "tool_sims.npy")

    queries = load_queries("dev") + load_queries("test")
    for q in queries:
        qv = q_emb[qpos[q["qid"]]]
        gold = qv @ t_emb[idx[q["tool"]]]
        top4 = [idx[n] for n in neighbors[q["tool"]][:4]]
        margin_4 = gold - max(qv @ t_emb[j] for j in top4)
        margin_1 = gold - qv @ t_emb[top4[0]]
        gns = float(np.mean(sim[idx[q["tool"]], top4]))
        assert np.isfinite([margin_4, margin_1, gns]).all()
        assert margin_4 <= margin_1 + 1e-6   # the top-4 maximum is at least the top-1 value


def test_analysis_rules_are_recorded():
    a = prereg()["analysis"]
    assert "clustered by query" in a["primary"]["standard_errors"]
    rule = a["separation_rule"]
    assert rule["max_abs_coef"] == 10 and rule["max_se"] == 50
    assert a["primary"]["covariates"].startswith("None.")


def test_covariates_are_separate_refits_not_part_of_the_primary_model():
    for name, cov in prereg()["covariates"].items():
        assert "separate refit in task 30" in cov["test"], name


def test_h1_contrast_and_cross_model_rule_are_recorded():
    a = prereg()["analysis"]
    assert "N = 150 minus at N = 20" in a["h1_contrast"]["headline"]
    assert "never extrapolated" in a["h1_contrast"]["headline"]
    assert "N = 5 to 150" in a["h1_contrast"]["secondary"] and "per-doubling" in a["h1_contrast"]["secondary"]
    assert "c set to 0 for every row" in " ".join(a["h1_contrast"]["headline"].split())
    assert "main_* and ladder_*" in a["input"]
    assert "If any model falls back, the cross-model comparison uses the linear-model AMEs for all models." \
        in " ".join(a["cross_model_comparison"].split())
