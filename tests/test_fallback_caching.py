"""E7: FallbackClient (sırayla dene) ve CachingClient (disk önbelleği) testleri."""

import pytest

from kredilens.adapters.caching_client import CachingClient
from kredilens.adapters.fallback_client import FallbackClient
from kredilens.agent.ports import LLMClient, LLMResponse, LLMUnavailable, ToolCall
from tests.fakes import FakeClient, say

MSGS = [{"role": "user", "content": "selam"}]


class DownClient:
    """Hep ulaşılamayan LLM."""

    def __init__(self) -> None:
        self.calls = 0

    def generate(self, messages, tools):
        self.calls += 1
        raise LLMUnavailable("503")


class BuggyClient:
    """Bizim kodumuzda hata: saklanmamalı."""

    def generate(self, messages, tools):
        raise KeyError("bug")


def test_fallback_uses_first_working_client():
    first, second = FakeClient([say("bir")]), FakeClient([say("iki")])
    fb = FallbackClient([first, second])
    assert fb.generate(MSGS, []).text == "bir"
    assert fb.last_used is first
    assert second.calls == []


def test_fallback_moves_on_only_when_unavailable():
    down, backup = DownClient(), FakeClient([say("yedek")])
    fb = FallbackClient([down, backup])
    assert fb.generate(MSGS, []).text == "yedek"
    assert fb.last_used is backup and down.calls == 1


def test_fallback_does_not_hide_bugs():
    with pytest.raises(KeyError):
        FallbackClient([BuggyClient(), FakeClient([say("x")])]).generate(MSGS, [])


def test_fallback_all_down_raises_unavailable():
    with pytest.raises(LLMUnavailable):
        FallbackClient([DownClient(), DownClient()]).generate(MSGS, [])


def test_wrappers_satisfy_port(tmp_path):
    assert isinstance(FallbackClient([]), LLMClient)
    assert isinstance(CachingClient(FakeClient([]), tmp_path, namespace="m"), LLMClient)


def test_cache_second_call_skips_inner(tmp_path):
    inner = FakeClient([LLMResponse(text=None, tool_calls=[ToolCall("get_risk_score", {})])])
    cache = CachingClient(inner, tmp_path, namespace="gemini-x")
    first = cache.generate(MSGS, [{"name": "t"}])
    second = cache.generate(MSGS, [{"name": "t"}])
    assert len(inner.calls) == 1
    assert second == first
    assert second.tool_calls[0].name == "get_risk_score"


def test_cache_survives_restart(tmp_path):
    CachingClient(FakeClient([say("kayıtlı")]), tmp_path, namespace="m").generate(MSGS, [])
    fresh_inner = FakeClient([])
    assert CachingClient(fresh_inner, tmp_path, namespace="m").generate(MSGS, []).text == "kayıtlı"
    assert fresh_inner.calls == []


def test_cache_key_depends_on_messages_tools_and_model(tmp_path):
    inner = FakeClient([say("a"), say("b"), say("c"), say("d")])
    CachingClient(inner, tmp_path, namespace="m1").generate(MSGS, [])
    CachingClient(inner, tmp_path, namespace="m1").generate([{"role": "user", "content": "x"}], [])
    CachingClient(inner, tmp_path, namespace="m1").generate(MSGS, [{"name": "t"}])
    CachingClient(inner, tmp_path, namespace="m2").generate(MSGS, [])
    assert len(inner.calls) == 4


def test_cache_does_not_store_failures(tmp_path):
    down = DownClient()
    cache = CachingClient(down, tmp_path, namespace="m")
    for _ in range(2):
        with pytest.raises(LLMUnavailable):
            cache.generate(MSGS, [])
    assert down.calls == 2
