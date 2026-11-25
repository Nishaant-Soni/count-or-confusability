"""The pre-registered gold-tool exclusion stays exactly as agreed (configs/excluded_gold_tools.yaml)."""

import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"


def excluded():
    with open(ROOT / "configs" / "excluded_gold_tools.yaml") as f:
        return yaml.safe_load(f)["excluded_gold_tools"]


def test_list_is_the_agreed_six_tools():
    assert sorted(excluded()) == sorted([
        "web_requests", "internetSearch", "MixerBox_WebSearchG_web_search",
        "metaphor_search_api", "total_query_meta_search_engine", "jini",
    ])


def test_every_excluded_tool_is_in_the_catalog():
    with open(PROCESSED / "tools.json") as f:
        tools = json.load(f)
    assert set(excluded()) <= set(tools)


def test_affected_test_queries():
    with open(PROCESSED / "queries_test.jsonl") as f:
        test = [json.loads(line) for line in f]
    hit = [q for q in test if q["tool"] in set(excluded())]
    assert sum(q["order"] < 200 for q in hit) == 5   # test_200
    assert len(hit) == 10                             # test_300
