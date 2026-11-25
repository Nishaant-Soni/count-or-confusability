"""How scripts/04_run.py ends a run early, and what the manifest records for it.

Covers the rate-limit stop (a clean stop at the daily free-request cap), Ctrl-C, and crashes.

Drives the real 04_run.main() and the real LLM retry logic, with a fake OpenAI client and a small
experiment (40 dev queries at N = 5, c = 0, so 40 items in a fixed order). Each item makes up to
MAX_ATTEMPTS calls, so an item that "fails with a rate-limit error" is MAX_ATTEMPTS 429s in a row.
"""

import gzip
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx2 as httpx
import pytest
import yaml
from openai import BadRequestError, RateLimitError

from src.llm import LLM, MAX_ATTEMPTS

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("run04", REPO / "scripts" / "04_run.py")
run04 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run04)

EXP = {"rl_test": {"models": ["qwen"], "methods": ["full_list"], "split": "dev", "limit": 40,
                   "N": [5], "c": [0], "budget_usd": 1.0}}
N_ITEMS = 40
STOP_MESSAGE = "Free-request cap likely reached"


def ok():
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content='{"tool": "x"}'), finish_reason="stop")],
        usage=SimpleNamespace(prompt_tokens=100, completion_tokens=6,
                              completion_tokens_details=SimpleNamespace(reasoning_tokens=0)),
        model="qwen/qwen3.8-flash", model_extra={"provider": "Alibaba"},
    )


def rate_limited(message="Rate limit exceeded: free-models-per-min."):
    req = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    return RateLimitError(message, response=httpx.Response(429, request=req), body=None)


def daily_cap():
    return rate_limited("Rate limit exceeded: free-models-per-day. Add 10 credits to unlock 1000 free model "
                        "requests per day")


def ctrl_c():
    return KeyboardInterrupt()


def bad_request():
    req = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    return BadRequestError("bad request", response=httpx.Response(400, request=req), body=None)


RL_ITEM = [rate_limited] * MAX_ATTEMPTS   # one item that still fails after every retry
BAD_ITEM = [bad_request]                  # not retried, so one attempt per item
OK_ITEM = [ok]
DAILY_CAP_ITEM = [daily_cap] * MAX_ATTEMPTS


class FakeClient:
    """Plays a script of attempt outcomes; once it runs out, `after` is used for every attempt."""

    def __init__(self, script, after=ok):
        self.script, self.after, self.attempts = list(script), after, 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.attempts += 1
        out = (self.script.pop(0) if self.script else self.after)()
        if isinstance(out, BaseException):
            raise out
        return out


def setup(tmp_path, monkeypatch, client, *flags):
    """Point 04_run.py at a temp root with the rl_test entry, the fake client, and a stub manifest lookup."""
    root = tmp_path / "root"
    (root / "configs").mkdir(parents=True, exist_ok=True)
    (root / "configs" / "experiments.yaml").write_text(yaml.safe_dump(EXP))
    results = root / "results"
    monkeypatch.setattr(run04, "ROOT", root)
    monkeypatch.setattr(run04, "RESULTS", results)
    monkeypatch.setattr(run04, "model_manifest", lambda model: {"id": model["id"]})
    monkeypatch.setattr(run04, "LLM", lambda budget_usd=None: LLM(
        budget_usd=budget_usd, cache_path=tmp_path / "cache.sqlite", log_path=tmp_path / "calls.jsonl",
        client=client, sleep=lambda s: None))
    monkeypatch.setattr(sys, "argv", ["04_run.py", "--exp", "rl_test", "--yes", *flags])
    return results


def manifest_runs(results):
    manifest = results / "rl_test.manifest.json"
    return json.loads(manifest.read_text()) if manifest.exists() else []


def run(tmp_path, monkeypatch, capsys, client, *flags):
    """One 04_run.py --yes run of rl_test; returns (printed output, manifest runs, rows in the .gz)."""
    results = setup(tmp_path, monkeypatch, client, *flags)
    run04.main()
    printed = capsys.readouterr().out
    runs = manifest_runs(results)
    gz = results / "rl_test.jsonl.gz"
    with gzip.open(gz, "rt") as f:
        rows = [json.loads(line) for line in f]
    assert not (results / "rl_test.jsonl").exists()   # the merge step ran
    return printed, runs, rows


def test_stops_after_exactly_ten_rate_limited_items(tmp_path, monkeypatch, capsys):
    client = FakeClient(OK_ITEM * 2 + RL_ITEM * 10)
    printed, runs, rows = run(tmp_path, monkeypatch, capsys, client)
    assert client.attempts == 2 + 10 * MAX_ATTEMPTS       # nothing tried after the 10th failed item
    assert "Free-request cap likely reached: 10 items in a row failed with rate-limit errors. " \
           "Rerun tomorrow; finished items are saved." in printed
    assert len(rows) == 2                                  # finished items merged into the .gz
    assert len(runs) == 1 and runs[0]["status"] == "stopped at rate limit" and runs[0]["new_calls"] == 2


def test_nine_in_a_row_does_not_stop(tmp_path, monkeypatch, capsys):
    client = FakeClient(OK_ITEM + RL_ITEM * 9)
    printed, runs, rows = run(tmp_path, monkeypatch, capsys, client)
    assert STOP_MESSAGE not in printed
    assert len(rows) == N_ITEMS - 9 and runs[0]["status"] == "complete"


def test_a_success_in_between_resets_the_count(tmp_path, monkeypatch, capsys):
    client = FakeClient(OK_ITEM + RL_ITEM * 9 + OK_ITEM + RL_ITEM * 9)
    printed, runs, rows = run(tmp_path, monkeypatch, capsys, client)
    assert STOP_MESSAGE not in printed
    assert len(rows) == N_ITEMS - 18 and runs[0]["status"] == "complete"


def test_a_cache_hit_resets_the_count(tmp_path, monkeypatch, capsys):
    # First run caches items 10 and 20 only (items 1-9 and 11-19 fail, then everything after
    # item 20 is rate limited, which stops the run at item 30).
    first = FakeClient(RL_ITEM * 9 + OK_ITEM + RL_ITEM * 9 + OK_ITEM, after=rate_limited)
    _, _, rows = run(tmp_path, monkeypatch, capsys, first)
    assert len(rows) == 2
    # Start over from the cache: every real call is rate limited, but items 10 and 20 are cache
    # hits, so the streak never reaches 10 before item 30.
    (tmp_path / "root" / "results" / "rl_test.jsonl.gz").unlink()
    second = FakeClient([], after=rate_limited)
    printed, runs, rows = run(tmp_path, monkeypatch, capsys, second)
    assert len(rows) == 2
    assert "Free-request cap likely reached: 10 items in a row" in printed
    assert second.attempts == 9 * MAX_ATTEMPTS + 9 * MAX_ATTEMPTS + 10 * MAX_ATTEMPTS   # stopped at item 30


def test_other_errors_neither_count_nor_reset(tmp_path, monkeypatch, capsys):
    # 12 non-rate-limit failures in a row never trigger the stop...
    client = FakeClient(OK_ITEM + BAD_ITEM * 12)
    printed, runs, rows = run(tmp_path, monkeypatch, capsys, client)
    assert STOP_MESSAGE not in printed and runs[0]["status"] == "complete"
    assert len(rows) == N_ITEMS - 12


def test_other_errors_do_not_reset_the_count(tmp_path, monkeypatch, capsys):
    # ...and between rate-limited items they don't reset the streak: 5 + 5 still stops at 10.
    client = FakeClient(OK_ITEM + RL_ITEM * 5 + BAD_ITEM * 3 + RL_ITEM * 5)
    printed, runs, _ = run(tmp_path, monkeypatch, capsys, client)
    assert "Free-request cap likely reached: 10 items in a row" in printed
    assert runs[0]["status"] == "stopped at rate limit"


def test_a_rate_limit_that_succeeds_on_retry_does_not_count(tmp_path, monkeypatch, capsys):
    # Every item is rate limited twice, then succeeds on the third attempt.
    client = FakeClient([rate_limited, rate_limited, ok] * N_ITEMS)
    printed, runs, rows = run(tmp_path, monkeypatch, capsys, client)
    assert STOP_MESSAGE not in printed
    assert len(rows) == N_ITEMS and runs[0]["status"] == "complete"


def test_zero_disables_the_stop(tmp_path, monkeypatch, capsys):
    client = FakeClient(OK_ITEM + RL_ITEM * 12)
    printed, runs, rows = run(tmp_path, monkeypatch, capsys, client, "--max-rate-limit-streak", "0")
    assert STOP_MESSAGE not in printed
    assert len(rows) == N_ITEMS - 12 and runs[0]["status"] == "complete"


def test_negative_streak_is_rejected(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["04_run.py", "--exp", "pilot", "--max-rate-limit-streak", "-1"])
    with pytest.raises(SystemExit):
        run04.main()


def test_daily_cap_message_stops_at_the_first_failed_item(tmp_path, monkeypatch, capsys):
    client = FakeClient(OK_ITEM * 2 + DAILY_CAP_ITEM)
    printed, runs, rows = run(tmp_path, monkeypatch, capsys, client)
    assert client.attempts == 2 + MAX_ATTEMPTS               # no streak needed
    assert "Free-request cap reached: OpenRouter reported free-models-per-day. " \
           "Rerun tomorrow; finished items are saved." in printed
    assert len(rows) == 2 and runs[0]["status"] == "stopped at rate limit" and runs[0]["new_calls"] == 2


def test_zero_also_disables_the_daily_cap_stop(tmp_path, monkeypatch, capsys):
    client = FakeClient(OK_ITEM + DAILY_CAP_ITEM * 3)
    printed, runs, rows = run(tmp_path, monkeypatch, capsys, client, "--max-rate-limit-streak", "0")
    assert "Free-request cap" not in printed
    assert len(rows) == N_ITEMS - 3 and runs[0]["status"] == "complete"


# ---- Interruptions and crashes (the manifest keeps its record; the plain results file is kept) ----

def test_ctrl_c_after_three_calls_is_recorded_as_interrupted(tmp_path, monkeypatch, capsys):
    client = FakeClient(OK_ITEM * 3 + [ctrl_c])
    results = setup(tmp_path, monkeypatch, client)
    with pytest.raises(KeyboardInterrupt):
        run04.main()
    (entry,) = manifest_runs(results)
    assert entry["status"] == "interrupted" and entry["new_calls"] == 3
    assert len((results / "rl_test.jsonl").read_text().splitlines()) == 3   # resumes from here next run


def test_crash_after_three_calls_is_recorded_as_crashed(tmp_path, monkeypatch, capsys):
    # A RuntimeError from the model call itself is a failed item (caught and retried next run), so the
    # crash is raised outside the per-item handler: writing the third result fails (e.g. disk full).
    client = FakeClient([])
    results = setup(tmp_path, monkeypatch, client)
    real_append = run04.append_row

    def append_row(path, row):
        if client.attempts == 3:
            raise RuntimeError("disk full")
        real_append(path, row)

    monkeypatch.setattr(run04, "append_row", append_row)
    with pytest.raises(RuntimeError, match="disk full"):
        run04.main()
    (entry,) = manifest_runs(results)
    assert entry["status"] == "crashed: RuntimeError" and entry["new_calls"] == 3
    assert len((results / "rl_test.jsonl").read_text().splitlines()) == 2   # the third call is cached, not saved
