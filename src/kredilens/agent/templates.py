"""Şablon cevap: araç sonuçlarından kodla üretilen, her sayısı doğru metin.

İki yerde kullanılır: doğrulayıcı LLM cevabını iki kez reddederse (Agent) ve
Gemini'ye ulaşılamadığında (OfflineClient, B planı).
"""

import re

from kredilens import config

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def fmt_number(value: float) -> str:
    """Türkçe sayı biçimi: binlik nokta, ondalık virgül (9637 → "9.637", 56.1 → "56,1")."""
    text = f"{value:,.2f}".replace(",", "§").replace(".", ",").replace("§", ".")
    return text.rstrip("0").rstrip(",")


def _value(amount: float, unit: str) -> str:
    return f"{fmt_number(amount)}$" if unit == "$" else f"{fmt_number(amount)} {unit}"


def _last(trace: list[dict], name: str) -> dict | None:
    for step in reversed(trace):
        if step["tool"] == name and "error" not in step["result"]:
            return step["result"]
    return None


def render_answer(trace: list[dict]) -> str:
    """Araç izinden sade Türkçe cevap kurar."""
    parts: list[str] = []

    risk = _last(trace, "get_risk_score")
    if risk:
        line = (
            f"Tahmini temerrüt riskin %{fmt_number(risk['risk_percent'])} "
            f"(eşik %{fmt_number(risk['threshold_percent'])})."
        )
        if risk["top_factors"]:
            line += (
                " Riski en çok artıran etkenler: "
                + ", ".join(f["label"] for f in risk["top_factors"])
                + "."
            )
        parts.append(line)

    cf = _last(trace, "compute_changes")
    if cf and not cf["needed"]:
        parts.append("Riskin zaten eşiğin altında; değişiklik gerekmiyor.")
    elif cf:
        steps = "\n".join(
            f"- {c['label']}: {_value(c['from'], c['unit'])} → {_value(c['to'], c['unit'])}"
            for c in cf["changes"]
        )
        after = f"%{fmt_number(cf['risk_after_percent'])}"
        if cf["feasible"]:
            parts.append(f"Riskini {after} seviyesine indirmek için en küçük değişiklik:\n{steps}")
        else:
            parts.append(
                "Değiştirilebilir alanlar tek başına riski eşiğin altına indirmeye yetmiyor."
                + (f" Sınırlar içinde en iyi durumda risk {after} olur:\n{steps}" if steps else "")
            )

    scenario = _last(trace, "try_scenario")
    if scenario:
        parts.append(
            f"Bu senaryoda riskin %{fmt_number(scenario['risk_before_percent'])} → "
            f"%{fmt_number(scenario['risk_after_percent'])} olur."
        )

    kb = _last(trace, "search_knowledge")
    if kb and kb["results"]:
        top = kb["results"][0]
        body = top["text"].split("\n", 1)[-1]
        snippet = ""
        for sentence in _SENTENCE_END.split(body):
            if snippet and len(snippet) + len(sentence) > config.KB_SNIPPET_CHARS:
                break
            snippet = f"{snippet} {sentence}".strip()
        parts.append(f"{top['title']}: {snippet} [kaynak: {top['id']}]")

    if not parts:
        return "Bu soruya güvenilir bir cevap üretemedim."
    return "\n\n".join(parts)
