"""OfflineClient: Gemini yokken çalışan kural tabanlı B planı.

Bir LLM gibi davranır (aynı port): ilk turda sorudaki anahtar kelimelere göre
araç çağrıları ister, araç sonuçları gelince cevabı şablondan kurar. Dil anlama
yeteneği sınırlıdır ama hiç uydurmaz ve internetsiz çalışır.
"""

import re

from kredilens.agent.ports import LLMResponse, ToolCall
from kredilens.agent.templates import render_answer
from kredilens.core.rag import normalize_tr

SOURCE = "offline"
REFUSAL = (
    "Bu konuda yardımcı olamam. Kredi başvurunla ilgili sorabilirsin: riskin neden yüksek, "
    "neyi değiştirebilirsin ya da bir kredi kavramının anlamı."
)
FIELD_WORDS = {
    "loan_amnt": ("tutar", "miktar"),
    "person_income": ("gelir", "maaş"),
    "person_emp_length": ("çalışma süre", "iş süre"),
    "cb_person_cred_hist_length": ("kredi geçmiş",),
}
WHY_WORDS = ("neden", "niye", "risk", "skor", "puan")
ACTION_WORDS = ("ne yap", "nasıl düşür", "düşürürüm", "öneri", "iyileştir", "onay")
KNOWLEDGE_WORDS = ("nedir", "ne demek", "anlamı", "nasıl hesaplan")

_CLAUSE_SPLIT = re.compile(r"[,.;!?]| ve | ama | fakat ")
_NEGATIVE_VERB = re.compile(r"\w+(?:amam|emem|ayamam|eyemem|mıyorum|miyorum)\b")


def _fixed_fields(question: str) -> list[str]:
    """Olumsuz fiil geçen cümleciklerdeki alanlar: "gelirimi artıramam" → person_income."""
    fixed = []
    for clause in _CLAUSE_SPLIT.split(question):
        if not _NEGATIVE_VERB.search(clause):
            continue
        fixed += [f for f, words in FIELD_WORDS.items() if any(w in clause for w in words)]
    return list(dict.fromkeys(fixed))  # sırayı koruyarak tekrarları at


def plan_tools(question: str) -> list[ToolCall]:
    """Sorudan hangi araçların çağrılacağını kurallarla çıkarır."""
    q = normalize_tr(question)
    fixed = _fixed_fields(q)
    wants_action = bool(fixed) or any(w in q for w in ACTION_WORDS)
    wants_why = any(w in q for w in WHY_WORDS)

    if any(w in q for w in KNOWLEDGE_WORDS) and not wants_action:
        return [ToolCall("search_knowledge", {"query": question})]
    calls = []
    if wants_why or wants_action:
        calls.append(ToolCall("get_risk_score", {}))
    if wants_action:
        calls.append(ToolCall("compute_changes", {"fixed_fields": fixed}))
    return calls


class OfflineClient:
    """Kural tabanlı LLM yerine geçen istemci."""

    def generate(self, messages: list[dict], tools: list[dict]) -> LLMResponse:
        """İlk turda araç ister; araç sonuçları geldiyse ya da araç yasaksa metin döner."""
        last_user = max(i for i, m in enumerate(messages) if m["role"] == "user")
        results = [
            {"tool": m["name"], "args": {}, "result": m["content"]}
            for m in messages[last_user + 1 :]
            if m["role"] == "tool"
        ]
        if results or not tools:
            return LLMResponse(text=render_answer(results), source=SOURCE)
        calls = plan_tools(messages[last_user]["content"])
        if not calls:
            return LLMResponse(text=REFUSAL, source=SOURCE)
        return LLMResponse(text=None, tool_calls=calls, source=SOURCE)
