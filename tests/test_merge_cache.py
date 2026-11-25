"""Tests for scripts/merge_cache.py: rows are added, never overwritten, and conflicts are counted."""

import hashlib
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


def make_other_sqlite(path):
    """A SQLite file that is not a response cache."""
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE something (x)")
    con.execute("INSERT INTO something VALUES (1)")
    con.commit()
    con.close()


def read_cache(path):
    con = sqlite3.connect(path)
    rows = {k: json.loads(r) for k, r in con.execute("SELECT key, response FROM responses")}
    con.close()
    return rows


def tables(path):
    con = sqlite3.connect(path)
    names = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    con.close()
    return names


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


def test_source_is_never_changed(caches):
    source, target = caches
    before = hashlib.sha256(source.read_bytes()).hexdigest()
    merge_cache.merge(source, target)
    assert hashlib.sha256(source.read_bytes()).hexdigest() == before


def test_dry_run_writes_nothing(caches):
    source, target = caches
    stats = merge_cache.merge(source, target, dry_run=True)
    assert stats["added"] == 2 and stats["written"] == 0
    assert len(read_cache(target)) == 3


def test_dry_run_never_creates_missing_target(tmp_path, caches):
    source, _ = caches
    typo = tmp_path / "typo.sqlite"
    stats = merge_cache.merge(source, typo, dry_run=True)
    assert stats["added"] == 4 and stats["target_rows"] == 0
    assert not typo.exists()


def test_real_merge_creates_missing_target(tmp_path, caches):
    source, _ = caches
    new_target = tmp_path / "fresh.sqlite"
    stats = merge_cache.merge(source, new_target)
    assert stats["added"] == 4 and len(read_cache(new_target)) == 4


def test_rejects_existing_non_cache_target(tmp_path, caches):
    source, _ = caches
    other = tmp_path / "other.sqlite"
    make_other_sqlite(other)
    with pytest.raises(ValueError):
        merge_cache.merge(source, other)
    assert tables(other) == {"something"}   # no responses table added


def test_rejects_non_cache_source_without_touching_target(tmp_path):
    other = tmp_path / "other.sqlite"
    make_other_sqlite(other)
    target = tmp_path / "t.sqlite"
    with pytest.raises(ValueError):
        merge_cache.merge(other, target)
    assert not target.exists()


def test_rejects_non_sqlite_file_and_same_file(tmp_path, caches):
    source, _ = caches
    text_file = tmp_path / "notes.txt"
    text_file.write_text("not a database")
    with pytest.raises(ValueError):
        merge_cache.merge(source, text_file)
    assert text_file.read_text() == "not a database"
    with pytest.raises(ValueError):
        merge_cache.merge(source, source)
