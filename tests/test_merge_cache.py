"""Tests for scripts/06_merge_cache.py: rows are added, never overwritten, and conflicts are counted."""

import importlib.util
import json
import sqlite3
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "merge_cache.py"
spec = importlib.util.spec_from_file_location("merge_cache", SCRIPT)
merge_cache = importlib.util.module_from_spec(spec)
spec.loader.exec_module(merge_cache)


def make_cache(path, rows):
    """rows: {key: (text, timestamp)}"""
    con = sqlite3.connect(path)
    con.execute(merge_cache.SCHEMA)
    con.executemany(
        "INSERT INTO responses VALUES (?, ?)",
        [(k, json.dumps({"text": t, "timestamp": ts})) for k, (t, ts) in rows.items()],
    )
    con.commit()
    con.close()


def read_cache(path):
    con = sqlite3.connect(path)
    rows = {k: json.loads(r) for k, r in con.execute("SELECT key, response FROM responses")}
    con.close()
    return rows


@pytest.fixture
def caches(tmp_path):
    target, source = tmp_path / "shared.sqlite", tmp_path / "responses_P3.sqlite"
    make_cache(target, {"a": ("x", "t1"), "b": ("y", "t1"), "c": ("z", "t1")})
    make_cache(source, {
        "b": ("y", "t2"),          # same answer, different timestamp: duplicate
        "c": ("CHANGED", "t2"),    # different answer: conflict
        "d": ("new", "t2"),        # missing from target: added
        "e": ("new", "t2"),
    })
    return source, target


def test_adds_missing_rows_and_counts(caches):
    source, target = caches
    stats = merge_cache.merge(source, target)
    assert (stats["added"], stats["duplicates"], stats["conflicts"]) == (2, 1, 1)
    assert stats["written"] == 2 and stats["target_rows"] == 5
    assert stats["conflict_keys"] == ["c"]


def test_never_overwrites_existing_rows(caches):
    source, target = caches
    merge_cache.merge(source, target)
    rows = read_cache(target)
    assert rows["b"]["timestamp"] == "t1"   # target's copy kept
    assert rows["c"]["text"] == "z"         # conflict: target's answer kept
    assert rows["d"]["text"] == "new"


def test_second_merge_adds_nothing(caches):
    source, target = caches
    merge_cache.merge(source, target)
    stats = merge_cache.merge(source, target)
    assert stats["written"] == 0 and stats["target_rows"] == 5


def test_dry_run_writes_nothing(caches):
    source, target = caches
    stats = merge_cache.merge(source, target, dry_run=True)
    assert stats["added"] == 2 and stats["written"] == 0
    assert len(read_cache(target)) == 3


def test_empty_target_is_created(tmp_path, caches):
    source, _ = caches
    new_target = tmp_path / "fresh.sqlite"
    stats = merge_cache.merge(source, new_target)
    assert stats["added"] == 4 and len(read_cache(new_target)) == 4


def test_rejects_same_file_and_non_cache(tmp_path, caches):
    source, _ = caches
    with pytest.raises(ValueError):
        merge_cache.merge(source, source)
    other = tmp_path / "other.sqlite"
    sqlite3.connect(other).execute("CREATE TABLE something (x)").connection.close()
    with pytest.raises(ValueError):
        merge_cache.merge(other, tmp_path / "t.sqlite")