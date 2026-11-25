"""Tests for the Outputs guard in scripts/01_prepare_data.py: keep, drift, noise, --force, and build-on-disk."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "01_prepare_data.py"
spec = importlib.util.spec_from_file_location("prepare_data", SCRIPT)
assert spec is not None and spec.loader is not None
prep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prep)


def queries(qids):
    return pd.DataFrame([{"qid": q, "query": f"text {q}", "tool": "T", "overlap": 0.0, "stratum": "low", "order": i}
                         for i, q in enumerate(qids)])


def test_missing_file_is_written_and_returned(tmp_path):
    out = prep.Outputs(tmp_path, force=False)
    assert out.json("a.json", {"x": 1}) == {"x": 1}
    assert out.written == ["a.json"] and out.kept == [] and out.drift == {}
    assert json.loads((tmp_path / "a.json").read_text()) == {"x": 1}


def test_existing_file_is_kept_and_its_disk_version_returned(tmp_path):
    prep.write_json(tmp_path / "a.json", {"x": 1})
    out = prep.Outputs(tmp_path, force=False)
    assert out.json("a.json", {"x": 1}) == {"x": 1}
    assert out.kept == ["a.json"] and out.written == [] and out.drift == {}


def test_changed_json_is_kept_flagged_and_disk_wins(tmp_path):
    prep.write_json(tmp_path / "a.json", {"x": 1})
    out = prep.Outputs(tmp_path, force=False)
    assert out.json("a.json", {"x": 2}) == {"x": 1}          # later steps build on the committed file
    assert out.drift["a.json"][0] == "alarm"
    assert json.loads((tmp_path / "a.json").read_text()) == {"x": 1}


def test_jsonl_round_trip_and_drift(tmp_path):
    prep.write_jsonl(tmp_path / "q.jsonl", queries(["q1", "q2"]))
    out = prep.Outputs(tmp_path, force=False)
    kept = out.jsonl("q.jsonl", queries(["q1", "q2"]))
    assert list(kept.qid) == ["q1", "q2"] and "q.jsonl" not in out.drift
    kept = prep.Outputs(tmp_path, force=False)
    kept.jsonl("q.jsonl", queries(["q2", "q1"]))
    assert kept.drift["q.jsonl"][0] == "alarm"


def test_npy_float_noise_is_not_an_alarm(tmp_path):
    arr = np.linspace(0, 1, 12, dtype=np.float32).reshape(3, 4)
    np.save(tmp_path / "s.npy", arr)
    out = prep.Outputs(tmp_path, force=False)
    out.npy("s.npy", arr + 1e-7)
    assert out.drift["s.npy"][0] == "noise" and "max |diff|" in out.drift["s.npy"][1]
    out = prep.Outputs(tmp_path, force=False)
    out.npy("s.npy", arr + 0.01)
    assert out.drift["s.npy"][0] == "alarm"
    out = prep.Outputs(tmp_path, force=False)
    out.npy("s.npy", arr.copy())
    assert "s.npy" not in out.drift


def test_force_rewrites_existing_files(tmp_path):
    prep.write_json(tmp_path / "a.json", {"x": 1})
    out = prep.Outputs(tmp_path, force=True)
    assert out.json("a.json", {"x": 2}) == {"x": 2}
    assert out.written == ["a.json"] and out.drift == {}
    assert json.loads((tmp_path / "a.json").read_text()) == {"x": 2}


def test_drift_is_judged_against_recomputed_not_the_written_value(tmp_path):
    # neighbors: written from the committed sims, but compared with this machine's own recomputation
    prep.write_json(tmp_path / "n.json", {"A": ["B", "C"]})
    out = prep.Outputs(tmp_path, force=False)
    out.json("n.json", {"A": ["B", "C"]}, recomputed={"A": ["C", "B"]})
    assert out.drift["n.json"][0] == "alarm"


def test_regenerated_file_follows_the_kept_upstream_file(tmp_path):
    """Point 1 of the PR #7 review: a deleted downstream file is rebuilt from what is on disk."""
    committed_sim = np.array([[1.0, 0.9, 0.1], [0.9, 1.0, 0.2], [0.1, 0.2, 1.0]], dtype=np.float32)
    np.save(tmp_path / "tool_sims.npy", committed_sim)          # kept; neighbors.json deleted
    drifted_sim = np.array([[1.0, 0.1, 0.9], [0.1, 1.0, 0.2], [0.9, 0.2, 1.0]], dtype=np.float32)
    names = ["A", "B", "C"]

    out = prep.Outputs(tmp_path, force=False)
    sim = out.npy("tool_sims.npy", drifted_sim)
    out.json("neighbors.json", prep.rank_neighbors(names, sim), recomputed=prep.rank_neighbors(names, drifted_sim))

    written = json.loads((tmp_path / "neighbors.json").read_text())
    assert written == prep.rank_neighbors(names, committed_sim)  # matches the kept sims, not the drifted ones
    assert written["A"][0] == "B"
    assert out.drift["tool_sims.npy"][0] == "alarm"               # and the drift itself is still reported


def test_row_count_alarms_flag_embeddings_that_do_not_match_their_ids():
    tool_emb, query_emb = np.zeros((3, 4)), np.zeros((5, 4))
    assert prep.row_count_alarms(tool_emb, 3, query_emb, ["q1", "q2", "q3", "q4", "q5"]) == {}
    alarms = prep.row_count_alarms(tool_emb, 4, query_emb, ["q1", "q2"])   # e.g. ids rebuilt, embeddings kept
    assert alarms["tool_emb_bge.npy"] == ("alarm", "3 rows for 4 tools")
    assert alarms["query_emb_bge.npy"] == ("alarm", "5 rows for 2 query ids")


def test_noise_note_only_claims_rank_checks_for_the_similarities():
    assert "neighbor ranks" in prep.noise_note("tool_sims.npy")
    assert "neighbor ranks" in prep.noise_note("tool_sims_alt.npy")
    assert prep.noise_note("query_emb_bge.npy") == "committed file kept"
    assert prep.noise_note("tool_emb_bge.npy") == "committed file kept"
