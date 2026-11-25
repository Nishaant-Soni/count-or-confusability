"""Merge another response cache into this repo's cache, never overwriting existing rows.

Used for the cache rule in the README: P1 and P3 upload their caches as
responses_P1.sqlite / responses_P3.sqlite, and P2 merges them into the shared copy.

Usage:
    python scripts/merge_cache.py responses_P3.sqlite                  # into cache/responses.sqlite
    python scripts/merge_cache.py responses_P3.sqlite --into other.sqlite
    python scripts/merge_cache.py responses_P3.sqlite --dry-run        # counts only, writes nothing

Copy both files out of OneDrive first. Sync tools can corrupt a SQLite file during writes.
"""

import argparse
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TARGET = ROOT / "cache" / "responses.sqlite"
SCHEMA = "CREATE TABLE IF NOT EXISTS responses (key TEXT PRIMARY KEY, response TEXT)"

# A key present in both caches is a duplicate when the model's answer text matches, even if
# the timestamp or latency differ (two people made the same call). It is a conflict when the
# answer text itself differs; the target's row is kept either way, but conflicts are reported.
COUNT_SHARED = """
    SELECT
        SUM(json_extract(s.response, '$.text') IS json_extract(m.response, '$.text')),
        SUM(json_extract(s.response, '$.text') IS NOT json_extract(m.response, '$.text'))
    FROM src.responses AS s JOIN main.responses AS m ON s.key = m.key
"""
LIST_CONFLICTS = """
    SELECT s.key FROM src.responses AS s JOIN main.responses AS m ON s.key = m.key
    WHERE json_extract(s.response, '$.text') IS NOT json_extract(m.response, '$.text')
    LIMIT 5
"""


def check_cache(path, role):
    """Raise ValueError unless `path` is a SQLite file with a `responses` table.

    Opened read-only, so checking never creates or changes the file.
    """
    try:
        con = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)
        try:
            tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        finally:
            con.close()
    except sqlite3.DatabaseError as e:
        raise ValueError(f"{role} {path} is not a SQLite file ({e})") from None
    if "responses" not in tables:
        raise ValueError(f"{role} {path} has no 'responses' table, so it is not a response cache")


def merge(source, target, dry_run=False):
    """Copy the rows of `source` whose keys are missing from `target`.

    Both files are checked before anything is opened for writing. A dry run writes nothing
    and never creates a missing target; a real merge creates a missing target as an empty
    cache. Returns {"source_rows", "added", "duplicates", "conflicts", "target_rows",
    "conflict_keys", "written"}.
    """
    source, target = Path(source).resolve(), Path(target).resolve()
    if source == target:
        raise ValueError("source and target are the same file")
    if not source.exists():
        raise FileNotFoundError(source)
    check_cache(source, "source")
    target_exists = target.exists()
    if target_exists:
        check_cache(target, "target")  # never add a responses table to some other SQLite file

    if not target_exists and dry_run:
        con = sqlite3.connect(":memory:", uri=True)  # stands in for the missing target; no file is created
    elif dry_run:
        con = sqlite3.connect(f"{target.as_uri()}?mode=ro", uri=True)
    else:
        con = sqlite3.connect(target.as_uri(), uri=True)
    try:
        if not target_exists:
            con.execute(SCHEMA)  # a new target starts as an empty cache
        con.execute("ATTACH DATABASE ? AS src", (f"{source.as_uri()}?mode=ro",))  # source is only read

        source_rows = con.execute("SELECT COUNT(*) FROM src.responses").fetchone()[0]
        duplicates, conflicts = (n or 0 for n in con.execute(COUNT_SHARED).fetchone())
        conflict_keys = [r[0] for r in con.execute(LIST_CONFLICTS)]

        before = con.execute("SELECT COUNT(*) FROM main.responses").fetchone()[0]
        if not dry_run:
            with con:  # one transaction: either every new row lands or none does
                con.execute("INSERT OR IGNORE INTO main.responses SELECT key, response FROM src.responses")
        after = con.execute("SELECT COUNT(*) FROM main.responses").fetchone()[0]
    finally:
        con.close()

    return {
        "source_rows": source_rows,
        "added": source_rows - duplicates - conflicts,  # what would be (or was) added
        "duplicates": duplicates,
        "conflicts": conflicts,
        "target_rows": after,
        "conflict_keys": conflict_keys,
        "written": after - before,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", help="cache to copy rows from, e.g. responses_P3.sqlite")
    parser.add_argument("--into", default=DEFAULT_TARGET, help=f"cache to merge into (default: {DEFAULT_TARGET})")
    parser.add_argument("--dry-run", action="store_true", help="print the counts without writing anything")
    args = parser.parse_args()

    for path in (args.source, args.into):
        if "onedrive" in str(Path(path).resolve()).lower():
            sys.exit(f"Refusing to work on {path}: copy it out of OneDrive first (see the README cache rule).")

    try:
        stats = merge(args.source, args.into, dry_run=args.dry_run)
    except (ValueError, FileNotFoundError) as e:
        sys.exit(f"Not merged: {e}")
    verb = "Would add" if args.dry_run else "Added"
    print(f"Source rows: {stats['source_rows']}")
    print(f"{verb}: {stats['added']}")
    print(f"Already present, same answer: {stats['duplicates']}")
    print(f"Already present, different answer (kept the existing row): {stats['conflicts']}")
    for key in stats["conflict_keys"]:
        print(f"  conflict key: {key}")
    print(f"Target rows {'(unchanged)' if args.dry_run else 'now'}: {stats['target_rows']}")
    if stats["conflicts"]:
        print("Conflicts mean the same call returned different text at temperature 0. Mention them to the team.")


if __name__ == "__main__":
    main()
