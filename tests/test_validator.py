"""E6: doğrulayıcı testleri: LLM sayı uyduramaz, kaynak uyduramaz, söz veremez."""

import pytest

from kredilens.agent.validator import extract_numbers, validate

RISK = {"tool": "get_risk_score", "risk_percent": 56.1, "probability": 0.561}
CHANGES = {
    "tool": "compute_changes",
    "risk_before_percent": 56.1,
    "risk_after_percent": 37.0,
    "changes": [{"field": "loan_amnt", "from": 12000.0, "to": 9637.0, "change": -2363.0}],
}
KB = {
    "tool": "search_knowledge",
    "results": [{"id": "borc_gelir_orani", "text": "Oran %40 üstü riskli"}],
}


def candidates(text: str) -> list[set[float]]:
    return [set(c) for c in extract_numbers(text)]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("tutarı 6.200$ yap", 6200.0),
        ("12.000 → 9.637", 9637.0),
        ("olasılık 0,32", 0.32),
        ("risk %32", 32.0),
        ("risk %32", 0.32),
        ("risk 32%", 32.0),
        ("1.250.000 TL", 1250000.0),
        ("1,5 yıl", 1.5),
        ("0.561", 0.561),
    ],
)
def test_extract_turkish_numbers(text, expected):
    assert any(expected in c for c in candidates(text))


def test_list_markers_and_source_ids_are_ignored():
    text = "1. Tutarı düşür\n2) Geliri artır\n[kaynak: madde_2_hak]"
    assert candidates(text) == []


def test_accepts_numbers_from_tools_with_rounding():
    ok, issues = validate("Riskin %56, tutarı 9.637$ yaparsan %37'ye iner.", [RISK, CHANGES], "")
    assert ok, issues


def test_accepts_rounded_money():
    assert validate("Tutarı yaklaşık 9.600$ yap.", [CHANGES], "")[0]


def test_accepts_differences_provided_by_tools():
    assert validate("Tutarı 2.363$ azaltman yeterli.", [CHANGES], "")[0]


def test_accepts_numbers_from_user_message():
    assert validate("15.000$ gelirle ...", [RISK], "gelirim 15.000 olsa?")[0]


def test_catches_invented_number():
    ok, issues = validate("Riskin %71", [RISK], "")
    assert not ok
    assert any("71" in i for i in issues)


def test_catches_invented_money():
    assert not validate("Tutarı 5.000$ yap.", [CHANGES], "")[0]


def test_requires_source_when_knowledge_used():
    ok, issues = validate("Borç/gelir oranı yüksekse risk artar.", [KB], "")
    assert not ok
    assert any("kaynak" in i for i in issues)


def test_accepts_correct_source_and_numbers_inside_kb_text():
    assert validate("Oran %40 üstüyse risk artar [kaynak: borc_gelir_orani].", [KB], "")[0]


def test_catches_fake_source():
    ok, issues = validate("Bilgi [kaynak: uydurma_belge].", [KB], "")
    assert not ok
    assert any("uydurma_belge" in i for i in issues)


def test_catches_source_without_search():
    assert not validate("Bilgi [kaynak: borc_gelir_orani].", [RISK], "")[0]


@pytest.mark.parametrize("phrase", ["KESİN ONAY alırsın", "Kredin garanti", "kesinlikle onaylanır"])
def test_catches_banned_promises(phrase):
    ok, issues = validate(phrase, [RISK], "")
    assert not ok
    assert issues


def test_plain_refusal_passes():
    assert validate("Bu konuda yardımcı olamam; kredi başvurunla ilgili sorabilirsin.", [], "")[0]
