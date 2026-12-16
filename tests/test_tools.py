"""E6: Toolbox testleri: 4 araç, argüman kontrolü ve hata JSON'u."""

import json

import pytest

from kredilens.agent.ports import Retriever
from kredilens.agent.tools import Toolbox
from kredilens.domain import Chunk
from tests.fakes import FakeRetriever

CHUNK = Chunk(
    id="borc_gelir_orani",
    title="Borç/Gelir Oranı",
    source="veri sözlüğü",
    text="Borç/Gelir Oranı\nOran yükseldikçe risk artar.",
    score=0.52,
)


@pytest.fixture
def toolbox(toy_bundle, risky_applicant) -> Toolbox:
    return Toolbox(toy_bundle, FakeRetriever([CHUNK]), risky_applicant)


def test_fake_retriever_satisfies_port():
    assert isinstance(FakeRetriever([]), Retriever)


def test_declarations_cover_four_tools_with_schemas(toolbox):
    decls = toolbox.declarations()
    assert [d["name"] for d in decls] == [
        "get_risk_score",
        "compute_changes",
        "try_scenario",
        "search_knowledge",
    ]
    for d in decls:
        assert d["description"]
        assert d["parameters"]["type"] == "object"


def test_get_risk_score_reports_percent_and_turkish_factors(toolbox, toy_bundle, risky_applicant):
    out = toolbox.call("get_risk_score", {})
    p = toy_bundle.score(risky_applicant).probability
    assert out["tool"] == "get_risk_score"
    assert out["risk_percent"] == pytest.approx(round(p * 100, 1))
    assert out["is_risky"] is True
    assert all(f["label"] and f["feature"] for f in out["top_factors"])
    json.dumps(out)  # LLM'e gidecek: JSON'a çevrilebilmeli


def test_compute_changes_includes_differences(toolbox):
    out = toolbox.call("compute_changes", {"fixed_fields": ["person_income"]})
    assert out["needed"] and out["fixed"] == ["person_income"]
    assert out["risk_change_points"] == pytest.approx(
        out["risk_after_percent"] - out["risk_before_percent"], abs=0.11
    )
    for c in out["changes"]:
        assert c["change"] == pytest.approx(c["to"] - c["from"])
        assert c["field"] != "person_income"
    json.dumps(out)


def test_compute_changes_unknown_field_returns_error_json(toolbox):
    out = toolbox.call("compute_changes", {"fixed_fields": ["maas"]})
    assert "error" in out
    assert "person_income" in out["valid_fields"]


def test_try_scenario_reports_new_risk(toolbox):
    out = toolbox.call("try_scenario", {"changes": {"loan_amnt": 5000}})
    assert out["risk_after_percent"] < out["risk_before_percent"]
    assert out["changes"] == [
        {"field": "loan_amnt", "from": 14000.0, "to": 5000.0, "change": -9000.0}
    ]


@pytest.mark.parametrize(
    "args",
    [
        {"changes": {"person_age": 30}},
        {"changes": {"loan_amnt": -5}},
        {"changes": {"loan_amnt": "çok"}},
        {"changes": {}},
        {},
    ],
)
def test_try_scenario_bad_input_returns_error_json(toolbox, args):
    out = toolbox.call("try_scenario", args)
    assert "error" in out


def test_search_knowledge_returns_ids_and_sources(toolbox):
    out = toolbox.call("search_knowledge", {"query": "borç gelir oranı"})
    assert out["results"][0]["id"] == "borc_gelir_orani"
    assert out["results"][0]["source"] == "veri sözlüğü"


def test_search_knowledge_empty_says_not_found(toy_bundle, risky_applicant):
    out = Toolbox(toy_bundle, FakeRetriever([]), risky_applicant).call(
        "search_knowledge", {"query": "futbol"}
    )
    assert out["results"] == []
    assert "bulunamadı" in out["note"]


def test_unknown_tool_and_unexpected_args_return_error_json(toolbox):
    assert "error" in toolbox.call("hack_bank", {})
    assert "error" in toolbox.call("get_risk_score", {"x": 1})
    assert "error" in toolbox.call("search_knowledge", {})


def test_context_exposes_applicant_numbers(toolbox, risky_applicant):
    assert toolbox.context()["applicant"]["loan_amnt"] == risky_applicant.loan_amnt


def test_numeric_factor_labels_say_direction(toolbox):
    """'Yıllık gelir' riski artırıyor demek yanıltıcı; 'Yıllık gelir (düşük)' denmeli."""
    numeric = {
        "log_income",
        "log_loan_amnt",
        "person_emp_length",
        "cb_person_cred_hist_length",
        "person_age",
    }
    factors = toolbox.call("get_risk_score", {})["top_factors"]
    assert any(f["feature"] in numeric for f in factors)
    for f in factors:
        if f["feature"] in numeric:
            assert f["label"].endswith(("(düşük)", "(yüksek)"))
