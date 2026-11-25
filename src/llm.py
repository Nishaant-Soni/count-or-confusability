"""OpenRouter client with the response cache, logging, retries, rate limits, and cost guard."""

import hashlib
import json
import os
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml
from dotenv import load_dotenv
from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI, RateLimitError

ROOT = Path(__file__).resolve().parents[1]
MAX_ATTEMPTS = 5


class BudgetExceeded(RuntimeError):
    pass


class RateLimitStop(RuntimeError):
    """Raised by 04_run.py when the daily free-request cap is likely reached; the run stops cleanly."""


def run_status(error):
    """The manifest status for a run, from whatever ended it early (None if it finished).

    A run that is hard-killed never reaches this, so its entry keeps the status "running"
    with counts that are not final.
    """
    if error is None:
        return "complete"
    if isinstance(error, BudgetExceeded):
        return "stopped at budget cap"
    if isinstance(error, RateLimitStop):
        return "stopped at rate limit"
    if isinstance(error, KeyboardInterrupt):
        return "interrupted"
    return f"crashed: {type(error).__name__}"


class EmptyResponse(RuntimeError):
    pass


def pinned_endpoints(endpoints, provider):
    """The endpoints of one provider from an OpenRouter endpoints listing, as manifest entries.

    Responses only echo the requested model ID, so the snapshot has to come from OpenRouter's
    listing (the endpoint's `name`, e.g. "Alibaba | deepseek/deepseek-v4.1-flash-20260910").
    That is OpenRouter's label for the endpoint, not something a response confirms.
    """
    return [{
        "provider": e.get("provider_name"),
        "snapshot": (e.get("name") or "").split("|")[-1].strip(),
        "tag": e.get("tag"),
        "quantization": e.get("quantization"),
        "price_in": float((e.get("pricing") or {}).get("prompt", 0)) * 1e6,
        "price_out": float((e.get("pricing") or {}).get("completion", 0)) * 1e6,
    } for e in endpoints if e.get("provider_name") == provider]


def model_manifest(model):
    """What OpenRouter lists right now for a model's pinned provider (for results/<exp>.manifest.json)."""
    import ssl
    import urllib.request

    import certifi  # python.org builds on macOS ship without system CA certificates

    provider = ((model.get("extra_body") or {}).get("provider") or {}).get("order", [None])[0]
    entry = {"id": model["id"], "pinned_provider": provider}
    url = f"https://openrouter.ai/api/v1/models/{model['id']}/endpoints"
    try:
        with urllib.request.urlopen(url, timeout=20, context=ssl.create_default_context(cafile=certifi.where())) as r:
            endpoints = json.load(r)["data"]["endpoints"]
        entry["endpoints"] = pinned_endpoints(endpoints, provider)
    except Exception as err:  # the manifest is a log; never block a run on it
        entry["error"] = f"{type(err).__name__}: {err}"
    return entry


def load_models(path=ROOT / "configs" / "models.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def cost_usd(model, prompt_tokens, completion_tokens):
    return (prompt_tokens * model["in"] + completion_tokens * model["out"]) / 1e6


def _retryable(err):
    if isinstance(err, (RateLimitError, APIConnectionError, APITimeoutError, EmptyResponse)):
        return True
    return isinstance(err, APIStatusError) and err.status_code >= 500


class LLM:
    """Every model call goes through LLM.generate().

    Responses are cached in SQLite, keyed on (model ID, messages, parameters, tag), so no
    call is paid for twice. Each uncached call is rate-limited per model, retried on
    transient errors, logged to a JSONL file, and counted against the spending cap.
    """

    def __init__(self, budget_usd=None, cache_path=ROOT / "cache" / "responses.sqlite",
                 log_path=ROOT / "cache" / "calls.jsonl", models=None, client=None, sleep=time.sleep):
        self.models = models or load_models()
        self.budget_usd = budget_usd
        self.spent_usd = 0.0
        self.log_path = Path(log_path)
        self.sleep = sleep
        if client is None:
            load_dotenv(ROOT / ".env")
            client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"])
        self.client = client
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(cache_path, check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS responses (key TEXT PRIMARY KEY, response TEXT)")
        self.lock = threading.Lock()
        self.last_call = {}

    @staticmethod
    def cache_key(model_id, messages, params, tag=""):
        blob = json.dumps({"model": model_id, "messages": messages, "params": params, "tag": tag}, sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()

    def generate(self, model_key, messages, max_tokens=20, tag="", est_prompt_tokens=0):
        """Returns a dict with text, provider, token counts, and `cached`.

        tag="fresh" gives the call separate cache keys (the run-to-run check).
        est_prompt_tokens lets the cost guard stop before a call that would pass the cap.
        """
        model = self.models[model_key]
        params = {"temperature": 0, "max_tokens": max_tokens, "extra_body": model.get("extra_body") or {}}
        key = self.cache_key(model["id"], messages, params, tag)
        with self.lock:
            hit = self.db.execute("SELECT response FROM responses WHERE key = ?", (key,)).fetchone()
        if hit:
            return {**json.loads(hit[0]), "cached": True}

        self._check_budget(model, est_prompt_tokens, max_tokens)
        row = self._call(model, messages, params)
        with self.lock:
            self.spent_usd += cost_usd(model, row["prompt_tokens"], row["completion_tokens"])
            self.db.execute("INSERT OR REPLACE INTO responses VALUES (?, ?)", (key, json.dumps(row)))
            self.db.commit()
        return {**row, "cached": False}

    def _check_budget(self, model, est_prompt_tokens, max_tokens):
        if self.budget_usd is None:
            return
        upcoming = cost_usd(model, est_prompt_tokens, max_tokens)
        if self.spent_usd + upcoming > self.budget_usd:
            raise BudgetExceeded(f"spent ${self.spent_usd:.4f}; next call would pass the ${self.budget_usd} cap")

    def _rate_limit(self, model):
        gap = 60.0 / model["rpm"]
        with self.lock:
            wait = self.last_call.get(model["id"], 0) + gap - time.monotonic()
            self.last_call[model["id"]] = time.monotonic() + max(wait, 0)
        if wait > 0:
            self.sleep(wait)

    def _call(self, model, messages, params):
        for attempt in range(MAX_ATTEMPTS):
            self._rate_limit(model)
            start = time.monotonic()
            try:
                resp = self.client.chat.completions.create(
                    model=model["id"], messages=messages, temperature=params["temperature"],
                    max_tokens=params["max_tokens"], extra_body=params["extra_body"],
                )
                if not resp.choices or resp.usage is None:
                    raise EmptyResponse("response has no choices or no usage")
            except Exception as err:
                self._log({"model": model["id"], "attempt": attempt, "error": f"{type(err).__name__}: {err}"})
                if not _retryable(err) or attempt == MAX_ATTEMPTS - 1:
                    raise
                self.sleep(2 ** attempt)
                continue
            details = getattr(resp.usage, "completion_tokens_details", None)
            row = {
                "text": resp.choices[0].message.content,
                "finish_reason": resp.choices[0].finish_reason,
                "model": model["id"],
                "model_returned": resp.model,
                "provider": (resp.model_extra or {}).get("provider"),
                "prompt_tokens": resp.usage.prompt_tokens,
                "completion_tokens": resp.usage.completion_tokens,
                "reasoning_tokens": getattr(details, "reasoning_tokens", None) if details else None,
                "latency": round(time.monotonic() - start, 3),
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "retries": attempt,
            }
            self._log(row)
            return row
        raise RuntimeError("unreachable: the last attempt either returns or raises")

    def _log(self, row):
        with self.lock:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, "a") as f:
                f.write(json.dumps(row) + "\n")
