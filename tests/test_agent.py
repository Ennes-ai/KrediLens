"""E6: ajan döngüsü testleri (FakeClient ile, internetsiz)."""

import pytest

from kredilens import config
from kredilens.agent.agent import Agent
from kredilens.agent.ports import LLMResponse
from kredilens.agent.templates import fmt_number, render_answer
from kredilens.agent.tools import Toolbox
from kredilens.agent.validator import validate
from kredilens.domain import Chunk
from tests.fakes import FakeClient, FakeRetriever, say, tool

CHUNK = Chunk(
    id="borc_gelir_orani",
    title="Borç/Gelir Oranı",
    source="veri sözlüğü",
    text="Borç/Gelir Oranı\nOran %40 üstündeyse risk belirgin artar. İkinci cümle.",
    score=0.5,
)


@pytest.fixture
def toolbox(toy_bundle, risky_applicant) -> Toolbox:
    return Toolbox(toy_bundle, FakeRetriever([CHUNK]), risky_applicant)


def risk_text(toolbox: Toolbox) -> str:
    return f"Riskin %{fmt_number(toolbox.get_risk_score()['risk_percent'])}."


# --- Şablon ---


def test_fmt_number_uses_turkish_separators():
    assert fmt_number(9637.0) == "9.637"
    assert fmt_number(56.1) == "56,1"
    assert fmt_number(1250000.0) == "1.250.000"


def test_template_from_full_trace_passes_validator(toolbox):
    trace = [
        {"tool": n, "args": a, "result": toolbox.call(n, a)}
        for n, a in [
            ("get_risk_score", {}),
            ("compute_changes", {}),
            ("try_scenario", {"changes": {"loan_amnt": 5000}}),
            ("search_knowledge", {"query": "borç"}),
        ]
    ]
    text = render_answer(trace)
    assert "[kaynak: borc_gelir_orani]" in text
    ok, issues = validate(text, [t["result"] for t in trace] + [toolbox.context()], "")
    assert ok, issues


def test_template_for_empty_trace_is_honest():
    assert "güvenilir" in render_answer([])


# --- Döngü ---


def test_happy_path_tool_then_verified_answer(toolbox):
    fake = FakeClient([tool("get_risk_score"), say(risk_text(toolbox))])
    reply = Agent(toolbox, fake).ask("Neden riskliyim?")
    assert reply.verified and reply.mode == "gemini"
    assert [t["tool"] for t in reply.trace] == ["get_risk_score"]
    assert len(fake.calls) == 2
    last = fake.calls[1]["messages"][-1]
    assert last["role"] == "tool" and last["content"]["tool"] == "get_risk_score"


def test_system_prompt_has_rules_and_applicant(toolbox, risky_applicant):
    fake = FakeClient([say("Merhaba.")])
    Agent(toolbox, fake).ask("selam")
    system = fake.calls[0]["messages"][0]
    assert system["role"] == "system"
    assert "araç" in system["content"] and "[kaynak:" in system["content"]
    assert fmt_number(risky_applicant.loan_amnt) in system["content"]


def test_hallucination_repaired_once(toolbox):
    fake = FakeClient([tool("get_risk_score"), say("Riskin %42,7."), say(risk_text(toolbox))])
    reply = Agent(toolbox, fake).ask("Riskim ne?")
    assert reply.verified
    repair = fake.calls[2]["messages"][-1]
    assert repair["role"] == "user" and "42,7" in repair["content"]


def test_hallucination_twice_falls_back_to_template(toolbox):
    fake = FakeClient([tool("get_risk_score"), say("Riskin %42,7."), say("Riskin %41,3.")])
    reply = Agent(toolbox, fake).ask("Riskim ne?")
    assert len(fake.calls) == 3
    assert not reply.verified and reply.mode == "template"
    assert "insan kontrolü" in reply.text
    assert risk_text(toolbox).split()[-1].rstrip(".") in reply.text  # gerçek risk yüzdesi


def test_bad_tool_args_return_error_and_llm_recovers(toolbox):
    fake = FakeClient(
        [
            tool("compute_changes", fixed_fields=["maas"]),
            tool("compute_changes", fixed_fields=["person_income"]),
            say("Gelir sabitken hesapladım."),
        ]
    )
    reply = Agent(toolbox, fake).ask("Gelirimi artıramam")
    assert "error" in reply.trace[0]["result"]
    assert "error" not in reply.trace[1]["result"]
    assert reply.verified


def test_tool_budget_forces_text_answer(toolbox):
    fake = FakeClient([tool("get_risk_score")] * config.MAX_TOOL_CALLS + [say(risk_text(toolbox))])
    reply = Agent(toolbox, fake).ask("?")
    assert len(reply.trace) == config.MAX_TOOL_CALLS
    assert fake.calls[-1]["tools"] == []
    assert reply.verified


def test_tool_call_after_budget_gives_template(toolbox):
    fake = FakeClient([tool("get_risk_score")] * (config.MAX_TOOL_CALLS + 1))
    reply = Agent(toolbox, fake).ask("?")
    assert reply.mode == "template"
    assert len(fake.calls) == config.MAX_TOOL_CALLS + 1


def test_empty_answer_is_not_accepted(toolbox):
    fake = FakeClient([say(""), say("")])
    reply = Agent(toolbox, fake).ask("?")
    assert not reply.verified


def test_out_of_scope_refusal_passes(toolbox):
    fake = FakeClient([say("Bu konuda yardımcı olamam; kredi başvurunla ilgili sorabilirsin.")])
    reply = Agent(toolbox, fake).ask("Futbol maçı kaç bitti?")
    assert reply.verified and reply.trace == []


def test_history_is_trimmed(toolbox):
    history = [{"role": "user", "content": f"eski {i}"} for i in range(10)]
    fake = FakeClient([say("Tamam.")])
    Agent(toolbox, fake).ask("yeni", history=history)
    sent = fake.calls[0]["messages"]
    assert len(sent) == 1 + config.HISTORY_TURNS + 1
    assert sent[-1]["content"] == "yeni"


def test_offline_source_sets_mode(toolbox):
    fake = FakeClient([LLMResponse(text="Merhaba.", source="offline")])
    assert Agent(toolbox, fake).ask("selam").mode == "offline"


def test_tool_call_signature_is_sent_back(toolbox):
    """Gemini 3 'thought signature' ister: ajan imzayı bir sonraki isteğe taşımalı."""
    from kredilens.agent.ports import ToolCall

    first = LLMResponse(text=None, tool_calls=[ToolCall("get_risk_score", {}, signature="c2ln")])
    fake = FakeClient([first, say(risk_text(toolbox))])
    Agent(toolbox, fake).ask("?")
    assistant = fake.calls[1]["messages"][-2]
    assert assistant["tool_calls"][0]["signature"] == "c2ln"
