"""E7: OfflineClient (kural tabanlı B planı) testleri, gerçek Agent ile uçtan uca."""

import pytest

from kredilens.adapters.offline_client import OfflineClient, plan_tools
from kredilens.agent.agent import Agent
from kredilens.agent.ports import LLMClient
from kredilens.agent.tools import Toolbox
from kredilens.domain import Chunk
from tests.fakes import FakeRetriever

CHUNK = Chunk(
    id="borc_gelir_orani",
    title="Borç/Gelir Oranı",
    source="veri sözlüğü",
    text="Borç/Gelir Oranı\nOran yükseldikçe risk artar.",
    score=0.5,
)


@pytest.fixture
def agent(toy_bundle, risky_applicant) -> Agent:
    return Agent(Toolbox(toy_bundle, FakeRetriever([CHUNK]), risky_applicant), OfflineClient())


def names(calls) -> list[str]:
    return [c.name for c in calls]


def test_satisfies_port():
    assert isinstance(OfflineClient(), LLMClient)


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Neden riskliyim?", ["get_risk_score"]),
        ("Riskimi nasıl düşürürüm?", ["get_risk_score", "compute_changes"]),
        ("Ne yapabilirim?", ["get_risk_score", "compute_changes"]),
        ("Borç gelir oranı nedir?", ["search_knowledge"]),
        ("Futbol maçı kaç bitti?", []),
    ],
)
def test_routing(question, expected):
    assert names(plan_tools(question)) == expected


@pytest.mark.parametrize(
    ("question", "fixed"),
    [
        ("Gelirimi artıramam, ne yapabilirim?", ["person_income"]),
        ("Tutarı düşüremem ve gelirimi artıramam", ["loan_amnt", "person_income"]),
        ("Kredi tutarını değiştiremem, nasıl düşürürüm?", ["loan_amnt"]),
        ("Gelirimi artırarak ne yapabilirim?", []),
    ],
)
def test_detects_fixed_fields(question, fixed):
    calls = {c.name: c.args for c in plan_tools(question)}
    assert sorted(calls["compute_changes"]["fixed_fields"]) == sorted(fixed)


def test_end_to_end_risky_question_is_verified(agent):
    reply = agent.ask("Neden riskliyim, ne yapabilirim?")
    assert reply.verified and reply.mode == "offline"
    assert [t["tool"] for t in reply.trace] == ["get_risk_score", "compute_changes"]
    assert "%" in reply.text


def test_end_to_end_fixed_income(agent):
    reply = agent.ask("Gelirimi artıramam, ne yapabilirim?")
    assert reply.trace[-1]["args"] == {"fixed_fields": ["person_income"]}
    assert "Yıllık gelir:" not in reply.text


def test_end_to_end_knowledge_cites_source(agent):
    reply = agent.ask("Borç gelir oranı nedir?")
    assert reply.verified
    assert "[kaynak: borc_gelir_orani]" in reply.text


def test_end_to_end_out_of_scope_refuses(agent):
    reply = agent.ask("Futbol maçı kaç bitti?")
    assert reply.verified and reply.trace == []
    assert "yardımcı olamam" in reply.text


def test_answers_with_text_when_no_tools_allowed():
    resp = OfflineClient().generate([{"role": "user", "content": "Neden riskliyim?"}], tools=[])
    assert resp.text and not resp.tool_calls and resp.source == "offline"
