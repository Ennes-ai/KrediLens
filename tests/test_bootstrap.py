"""E7: bootstrap (composition root) testleri: doğru fişler doğru sırayla takılıyor mu?"""

import dataclasses
from pathlib import Path

import pytest

from kredilens import bootstrap
from kredilens.adapters.caching_client import CachingClient
from kredilens.adapters.fallback_client import FallbackClient
from kredilens.adapters.gemini_client import GeminiClient
from kredilens.adapters.model_store import save_bundle
from kredilens.adapters.offline_client import OfflineClient
from kredilens.config import Settings

FIXTURE_KB = Path(__file__).parent / "fixtures" / "kb"


def settings(tmp_path, **overrides) -> Settings:
    base = Settings(
        gemini_api_key=None,
        gemini_model="gemini-test",
        llm_provider="offline",
        key_source="yok",
        model_path=tmp_path / "model.pkl",
        kb_dir=FIXTURE_KB,
        cache_dir=tmp_path / "cache",
    )
    return dataclasses.replace(base, **overrides)


def test_no_key_gives_offline_only(tmp_path):
    assert isinstance(bootstrap.build_llm(settings(tmp_path)), OfflineClient)


def test_provider_offline_wins_even_with_key(tmp_path):
    s = settings(tmp_path, gemini_api_key="k", llm_provider="offline")
    assert isinstance(bootstrap.build_llm(s), OfflineClient)


def test_gemini_chain_is_cached_gemini_then_offline(tmp_path):
    llm = bootstrap.build_llm(settings(tmp_path, gemini_api_key="k", llm_provider="gemini"))
    assert isinstance(llm, FallbackClient)
    first, second = llm.clients
    assert isinstance(first, CachingClient) and isinstance(first.inner, GeminiClient)
    assert first.inner.model == "gemini-test" and first.namespace == "gemini-test"
    assert first.cache_dir == tmp_path / "cache"
    assert isinstance(second, OfflineClient)


def test_missing_model_fails_fast(tmp_path):
    with pytest.raises(FileNotFoundError, match="train.py"):
        bootstrap.load_resources(settings(tmp_path))


def test_missing_kb_fails_fast(tmp_path, toy_bundle):
    s = settings(tmp_path, kb_dir=tmp_path / "kb")
    save_bundle(toy_bundle, s.model_path)
    with pytest.raises(FileNotFoundError, match="kb"):
        bootstrap.load_resources(s)


def test_build_agent_end_to_end_offline(tmp_path, toy_bundle, risky_applicant):
    s = settings(tmp_path)
    save_bundle(toy_bundle, s.model_path)
    agent = bootstrap.build_agent(s, risky_applicant)
    reply = agent.ask("Neden riskliyim, ne yapabilirim?")
    assert reply.verified and reply.mode == "offline"


def test_build_agent_reuses_given_resources_and_llm(tmp_path, toy_bundle, risky_applicant):
    s = settings(tmp_path)
    save_bundle(toy_bundle, s.model_path)
    resources = bootstrap.load_resources(s)
    llm = OfflineClient()
    agent = bootstrap.build_agent(s, risky_applicant, resources=resources, llm=llm)
    assert agent.llm is llm
    assert agent.toolbox.bundle is resources.bundle
