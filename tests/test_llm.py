from types import SimpleNamespace

import httpx2 as httpx
import pytest
from openai import APIConnectionError, BadRequestError

from src.llm import LLM, BudgetExceeded

MODELS = {"m": {"id": "vendor/model", "in": 1.0, "out": 2.0, "rpm": 6000,
                "extra_body": {"reasoning": {"effort": "none"}, "provider": {"order": ["P"], "allow_fallbacks": False}}}}
MSGS = [{"role": "user", "content": "hi"}]


def response(text='{"tool": "a"}', prompt=1000, completion=6):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text), finish_reason="stop")],
        usage=SimpleNamespace(prompt_tokens=prompt, completion_tokens=completion,
                              completion_tokens_details=SimpleNamespace(reasoning_tokens=0)),
        model="vendor/model-2026", model_extra={"provider": "P"},
    )


class FakeClient:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.calls.append(kwargs)
        out = self.outcomes.pop(0)
        if isinstance(out, Exception):
            raise out
        return out


def make(tmp_path, outcomes, budget=None):
    client = FakeClient(outcomes)
    llm = LLM(budget_usd=budget, cache_path=tmp_path / "c.sqlite", log_path=tmp_path / "log.jsonl",
              models=MODELS, client=client, sleep=lambda s: None)
    return llm, client


def conn_error():
    return APIConnectionError(request=httpx.Request("POST", "https://x"))


def test_cache_hit_makes_no_second_call(tmp_path):
    llm, client = make(tmp_path, [response()])
    first = llm.generate("m", MSGS)
    second = llm.generate("m", MSGS)
    assert len(client.calls) == 1
    assert first["cached"] is False and second["cached"] is True
    assert second["text"] == first["text"]


def test_cache_survives_a_new_instance(tmp_path):
    llm, _ = make(tmp_path, [response()])
    llm.generate("m", MSGS)
    llm2, client2 = make(tmp_path, [])
    assert llm2.generate("m", MSGS)["cached"] is True
    assert client2.calls == []


def test_fresh_tag_uses_separate_cache_keys(tmp_path):
    llm, client = make(tmp_path, [response(), response()])
    llm.generate("m", MSGS)
    assert llm.generate("m", MSGS, tag="fresh")["cached"] is False
    assert llm.generate("m", MSGS, tag="fresh")["cached"] is True
    assert len(client.calls) == 2


def test_extra_body_and_fixed_params_are_sent(tmp_path):
    llm, client = make(tmp_path, [response()])
    row = llm.generate("m", MSGS)
    call = client.calls[0]
    assert call["extra_body"] == MODELS["m"]["extra_body"]
    assert call["temperature"] == 0 and call["max_tokens"] == 20 and call["model"] == "vendor/model"
    assert row["provider"] == "P" and row["reasoning_tokens"] == 0


def test_transient_errors_are_retried_and_logged(tmp_path):
    llm, client = make(tmp_path, [conn_error(), conn_error(), response()])
    row = llm.generate("m", MSGS)
    assert row["retries"] == 2 and len(client.calls) == 3
    assert len((tmp_path / "log.jsonl").read_text().splitlines()) == 3


def test_empty_response_is_retried(tmp_path):
    empty = SimpleNamespace(choices=[], usage=None, model="x", model_extra={})
    llm, client = make(tmp_path, [empty, response()])
    assert llm.generate("m", MSGS)["retries"] == 1


def test_gives_up_after_five_attempts(tmp_path):
    llm, client = make(tmp_path, [conn_error() for _ in range(5)])
    with pytest.raises(APIConnectionError):
        llm.generate("m", MSGS)
    assert len(client.calls) == 5


def test_client_errors_are_not_retried(tmp_path):
    bad = BadRequestError("bad", response=httpx.Response(400, request=httpx.Request("POST", "https://x")), body=None)
    llm, client = make(tmp_path, [bad])
    with pytest.raises(BadRequestError):
        llm.generate("m", MSGS)
    assert len(client.calls) == 1


def test_budget_stops_before_passing_cap(tmp_path):
    # each call: 1000 prompt tokens at $1/M + 6 completion at $2/M = $0.001012
    llm, client = make(tmp_path, [response(), response(), response()], budget=0.0025)
    llm.generate("m", [{"role": "user", "content": "1"}], est_prompt_tokens=1000)
    llm.generate("m", [{"role": "user", "content": "2"}], est_prompt_tokens=1000)
    with pytest.raises(BudgetExceeded):
        llm.generate("m", [{"role": "user", "content": "3"}], est_prompt_tokens=1000)
    assert len(client.calls) == 2
    assert llm.spent_usd == pytest.approx(2 * 0.001012)


def test_cached_calls_cost_nothing(tmp_path):
    llm, _ = make(tmp_path, [response()], budget=1.0)
    llm.generate("m", MSGS)
    spent = llm.spent_usd
    llm.generate("m", MSGS)
    assert llm.spent_usd == spent


def test_pinned_endpoints_reads_the_served_snapshot():
    from src.llm import pinned_endpoints
    listing = [
        {"provider_name": "Alibaba", "name": "Alibaba | deepseek/deepseek-v4.1-flash-20260910",
         "tag": "alibaba", "quantization": "unknown", "pricing": {"prompt": "0.00000009", "completion": "0.00000036"}},
        {"provider_name": "Venice", "name": "Venice | deepseek/deepseek-v4.1-flash-20260910",
         "tag": "venice", "quantization": "fp8", "pricing": {"prompt": "0.0000015", "completion": "0.000006"}},
    ]
    (entry,) = pinned_endpoints(listing, "Alibaba")
    assert entry["snapshot"] == "deepseek/deepseek-v4.1-flash-20260910"
    assert entry["price_in"] == pytest.approx(0.09) and entry["price_out"] == pytest.approx(0.36)
    assert pinned_endpoints(listing, "Nebius") == []


def test_run_status_tells_interruptions_from_crashes():
    from src.llm import run_status
    assert run_status(None) == "complete"
    assert run_status(BudgetExceeded("cap")) == "stopped at budget cap"
    assert run_status(KeyboardInterrupt()) == "interrupted"
    assert run_status(OSError("disk full")) == "crashed: OSError"
    assert run_status(KeyError("x")) == "crashed: KeyError"


def test_run_status_for_a_rate_limit_stop():
    from src.llm import RateLimitStop, run_status
    assert run_status(RateLimitStop("cap")) == "stopped at rate limit"
