"""E1 sözleşme testleri: domain tipleri, portlar ve config."""

import dataclasses

import pytest

from kredilens import config
from kredilens.agent.ports import LLMClient, LLMResponse, LLMUnavailable, Retriever, ToolCall
from kredilens.domain import AgentReply, Applicant, CFResult, Chunk, RiskResult


def make_applicant() -> Applicant:
    return Applicant(
        person_age=23,
        person_income=30000.0,
        person_home_ownership="RENT",
        person_emp_length=1.0,
        loan_intent="PERSONAL",
        loan_amnt=12000.0,
        cb_person_default_on_file="N",
        cb_person_cred_hist_length=2,
    )


def test_applicant_fields_match_dataset_columns():
    names = {f.name for f in dataclasses.fields(Applicant)}
    assert names == {
        "person_age",
        "person_income",
        "person_home_ownership",
        "person_emp_length",
        "loan_intent",
        "loan_amnt",
        "cb_person_default_on_file",
        "cb_person_cred_hist_length",
    }
    assert not names & set(config.LEAKY_COLUMNS)


def test_applicant_is_immutable():
    a = make_applicant()
    with pytest.raises(dataclasses.FrozenInstanceError):
        a.loan_amnt = 1.0  # type: ignore[misc]


def test_applicant_replace_creates_new_scenario():
    a = make_applicant()
    b = dataclasses.replace(a, loan_amnt=7400.0)
    assert a.loan_amnt == 12000.0
    assert b.loan_amnt == 7400.0


def test_applicant_rejects_unknown_category():
    with pytest.raises(ValueError, match="person_home_ownership"):
        dataclasses.replace(make_applicant(), person_home_ownership="CASTLE")


def test_applicant_rejects_negative_amount():
    with pytest.raises(ValueError, match="loan_amnt"):
        dataclasses.replace(make_applicant(), loan_amnt=-5.0)


def test_result_types_hold_values():
    risk = RiskResult(
        probability=0.62, threshold=0.4, is_risky=True, top_factors=[("loan_amnt", 0.8)]
    )
    cf = CFResult(
        needed=True,
        feasible=True,
        p_before=0.62,
        p_after=0.39,
        changes=[
            {
                "field": "loan_amnt",
                "label": "Kredi tutarı",
                "from": 12000.0,
                "to": 7400.0,
                "unit": "$",
            }
        ],
        fixed=["person_income"],
    )
    chunk = Chunk(id="borc_gelir_orani", title="Borç/gelir", source="veri sözlüğü", text="...")
    reply = AgentReply(text="Merhaba", trace=[], verified=True, mode="gemini")
    assert risk.is_risky and cf.p_after < cf.p_before
    assert chunk.score == 0.0
    assert reply.mode == "gemini"


def test_llm_response_defaults_to_no_tool_calls():
    r = LLMResponse(text="tamam")
    assert r.tool_calls == []
    assert ToolCall(name="get_risk_score", args={}).name == "get_risk_score"


def test_llm_unavailable_is_an_exception():
    assert issubclass(LLMUnavailable, Exception)


def test_ports_are_satisfied_structurally():
    class EchoClient:
        def generate(self, messages: list[dict], tools: list[dict]) -> LLMResponse:
            return LLMResponse(text=messages[-1]["content"])

    class EmptyRetriever:
        def search(self, query: str, k: int = 3) -> list[Chunk]:
            return []

    assert isinstance(EchoClient(), LLMClient)
    assert isinstance(EmptyRetriever(), Retriever)


def test_config_constants():
    assert config.MAX_TOOL_CALLS == 5
    assert config.RAG_MIN_SCORE == 0.17
    assert config.CF_EPS == 0.05
    assert config.SEED == 42
    assert config.RETRY_DELAYS == (1, 2, 4)
    assert config.LLM_TIMEOUT_S == 20
    assert config.LEAKY_COLUMNS == ("loan_grade", "loan_int_rate", "loan_percent_income")


def test_settings_without_key_falls_back_to_offline(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    s = config.load_settings(env_file=None)
    assert s.gemini_api_key is None
    assert s.llm_provider == "offline"


def test_settings_reads_key_and_model(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-x")
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    s = config.load_settings(env_file=None)
    assert (s.gemini_api_key, s.gemini_model, s.llm_provider) == ("test-key", "gemini-x", "gemini")
    assert "test-key" not in repr(s)


def test_env_file_overrides_system_env(monkeypatch, tmp_path):
    monkeypatch.setenv("GEMINI_API_KEY", "old-system-key")
    env = tmp_path / ".env"
    env.write_text("GEMINI_API_KEY=project-key\n", encoding="utf-8")
    s = config.load_settings(env_file=env)
    assert s.gemini_api_key == "project-key"
    assert s.key_source == ".env"
