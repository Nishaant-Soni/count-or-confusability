import gzip
import json

from src.results import append_row, item_key, merge_and_compress, read_rows


def row(qid, N=5, c=0, outcome="correct"):
    return {"exp": "t", "qid": qid, "model": "qwen", "method": "full_list", "N": N, "c": c, "k": None,
            "retriever": None, "desc": "original", "filler_seed": 0, "padded": False, "outcome": outcome}


def test_half_written_last_line_is_dropped(tmp_path):
    plain, gz = tmp_path / "r.jsonl", tmp_path / "r.jsonl.gz"
    append_row(plain, row("q1"))
    with open(plain, "a") as f:
        f.write('{"exp": "t", "qid": "q2", "mod')
    rows = read_rows(plain, gz)
    assert [k[1] for k in rows] == ["q1"]


def test_items_in_either_file_are_skipped(tmp_path):
    plain, gz = tmp_path / "r.jsonl", tmp_path / "r.jsonl.gz"
    append_row(plain, row("q1"))
    merge_and_compress(plain, gz)
    append_row(plain, row("q2"))
    done = read_rows(plain, gz)
    assert item_key(row("q1")) in done and item_key(row("q2")) in done
    assert item_key(row("q3")) not in done


def test_merge_keeps_one_row_per_key_from_plain_file(tmp_path):
    plain, gz = tmp_path / "r.jsonl", tmp_path / "r.jsonl.gz"
    append_row(plain, row("q1", outcome="wrong"))
    append_row(plain, row("q2"))
    merge_and_compress(plain, gz)
    append_row(plain, row("q1", outcome="correct"))
    assert merge_and_compress(plain, gz) == 2
    assert not plain.exists()
    with gzip.open(gz, "rt") as f:
        rows = [json.loads(line) for line in f]
    assert {r["qid"]: r["outcome"] for r in rows} == {"q1": "correct", "q2": "correct"}


def test_merge_is_byte_identical_regardless_of_order(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    for d, order in ((a, ["q1", "q2", "q3"]), (b, ["q3", "q1", "q2"])):
        for q in order:
            append_row(d / "r.jsonl", row(q))
        merge_and_compress(d / "r.jsonl", d / "r.jsonl.gz")
    assert (a / "r.jsonl.gz").read_bytes() == (b / "r.jsonl.gz").read_bytes()


def test_nan_is_stored_as_null(tmp_path):
    plain = tmp_path / "r.jsonl"
    append_row(plain, {**row("q1"), "max_filler_sim": float("nan")})
    assert json.loads(plain.read_text())["max_filler_sim"] is None


def test_append_manifest_keeps_runs_in_order(tmp_path):
    from src.results import append_manifest
    path = tmp_path / "exp.manifest.json"
    append_manifest(path, {"started": "t1", "new_calls": 5})
    append_manifest(path, {"started": "t2", "new_calls": 3})
    assert [r["started"] for r in json.loads(path.read_text())] == ["t1", "t2"]


def test_update_last_manifest_replaces_only_the_current_run(tmp_path):
    from src.results import append_manifest, update_last_manifest
    path = tmp_path / "exp.manifest.json"
    append_manifest(path, {"started": "t1", "status": "complete", "new_calls": 5})
    append_manifest(path, {"started": "t2", "status": "running", "new_calls": 0})
    update_last_manifest(path, {"started": "t2", "status": "interrupted", "new_calls": 3})
    runs = json.loads(path.read_text())
    assert runs == [{"started": "t1", "status": "complete", "new_calls": 5},
                    {"started": "t2", "status": "interrupted", "new_calls": 3}]
