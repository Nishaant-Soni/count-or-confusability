"""Results files: resume from completed items, append while running, merge and compress at the end."""

import gzip
import json
import math
import os
from pathlib import Path

KEY_FIELDS = ("exp", "qid", "model", "method", "N", "c", "k", "retriever", "desc", "filler_seed", "padded")


def item_key(row):
    return tuple(row.get(f) for f in KEY_FIELDS)


def _clean(value):
    """NaN is not valid JSON, so store it as null."""
    return None if isinstance(value, float) and math.isnan(value) else value


def read_rows(plain_path, gz_path):
    """Rows from the compressed file, then the plain file; a plain row wins on a shared key.

    A last line in the plain file that does not parse (a crash mid-write) is dropped.
    """
    rows = {}
    if Path(gz_path).exists():
        with gzip.open(gz_path, "rt") as f:
            for line in f:
                row = json.loads(line)
                rows[item_key(row)] = row
    if Path(plain_path).exists():
        with open(plain_path) as f:
            lines = f.read().splitlines()
        for i, line in enumerate(lines):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                if i == len(lines) - 1:
                    break
                raise
            rows[item_key(row)] = row
    return rows


def append_manifest(path, entry):
    """Add one run's entry to results/<exp>.manifest.json, a list kept in run order."""
    path = Path(path)
    runs = json.loads(path.read_text()) if path.exists() else []
    runs.append(entry)
    path.write_text(json.dumps(runs, indent=1) + "\n")


def update_last_manifest(path, entry):
    """Replace the last entry, the current run's, written by append_manifest at its first real call."""
    path = Path(path)
    runs = json.loads(path.read_text())
    runs[-1] = entry
    path.write_text(json.dumps(runs, indent=1) + "\n")


def append_row(plain_path, row):
    with open(plain_path, "a") as f:
        f.write(json.dumps({k: _clean(v) for k, v in row.items()}) + "\n")
        f.flush()


def merge_and_compress(plain_path, gz_path):
    """Merge both files (one row per key), write a new .gz atomically, delete the plain file.

    Rows are sorted by key and the gzip timestamp is fixed, so the same results always give
    a byte-identical file.
    """
    rows = read_rows(plain_path, gz_path)
    tmp = Path(str(gz_path) + ".tmp")
    with open(tmp, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as f:
        for key in sorted(rows, key=lambda k: tuple("" if v is None else str(v) for v in k)):
            f.write((json.dumps(rows[key]) + "\n").encode())
    os.replace(tmp, gz_path)
    if Path(plain_path).exists():
        os.remove(plain_path)
    return len(rows)
