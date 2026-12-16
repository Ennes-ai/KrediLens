"""Toolbox: LLM'in çağırabildiği 4 araç.

LLM hesap yapmaz; sayı gereken her yerde bu araçları çağırır. Araçlar çekirdeği
(model, karşı-olgusal, RAG) çalıştırır ve JSON'a çevrilebilir sözlük döndürür.
LLM yanlış argüman verirse istisna fırlatılmaz, hata sözlüğü döner: LLM bunu
okuyup kendini düzeltebilir.
"""

import dataclasses
from collections.abc import Callable
from typing import Any

import numpy as np

from kredilens.agent.ports import Retriever
from kredilens.core.counterfactual import ACTIONABLE, counterfactual
from kredilens.core.data import NUMERIC
from kredilens.core.model import RiskBundle
from kredilens.domain import Applicant

FEATURE_LABELS = {
    "log_income": "Yıllık gelir",
    "log_loan_amnt": "Kredi tutarı",
    "person_emp_length": "Çalışma süresi",
    "cb_person_cred_hist_length": "Kredi geçmişi süresi",
    "person_age": "Yaş",
    "person_home_ownership=RENT": "Ev durumu: kirada",
    "person_home_ownership=OWN": "Ev durumu: ev sahibi",
    "person_home_ownership=OTHER": "Ev durumu: diğer",
    "loan_intent=EDUCATION": "Kredi amacı: eğitim",
    "loan_intent=MEDICAL": "Kredi amacı: sağlık",
    "loan_intent=VENTURE": "Kredi amacı: girişim",
    "loan_intent=PERSONAL": "Kredi amacı: kişisel",
    "loan_intent=HOMEIMPROVEMENT": "Kredi amacı: ev tadilatı",
    "cb_person_default_on_file=Y": "Geçmiş temerrüt kaydı var",
}
PERCENT_DIGITS = 1


def _pct(p: float) -> float:
    return round(p * 100, PERCENT_DIGITS)


def _error(message: str, **extra: Any) -> dict:
    return {"error": message, **extra}


class Toolbox:
    """Bir başvuruya bağlı araç seti."""

    def __init__(self, bundle: RiskBundle, retriever: Retriever, applicant: Applicant) -> None:
        """Args: bundle: risk paketi; retriever: bilgi tabanı araması; applicant: başvuru."""
        self.bundle = bundle
        self.retriever = retriever
        self.applicant = applicant
        self._tools: dict[str, tuple[Callable[..., dict], set[str], set[str]]] = {
            # ad: (fonksiyon, zorunlu argümanlar, izinli argümanlar)
            "get_risk_score": (self.get_risk_score, set(), set()),
            "compute_changes": (self.compute_changes, set(), {"fixed_fields"}),
            "try_scenario": (self.try_scenario, {"changes"}, {"changes"}),
            "search_knowledge": (self.search_knowledge, {"query"}, {"query"}),
        }

    # --- Araçlar ---

    def get_risk_score(self) -> dict:
        """Başvurunun temerrüt riski ve riski en çok artıran etkenler."""
        r = self.bundle.score(self.applicant)
        x = self.bundle.features(self.applicant)
        return {
            "tool": "get_risk_score",
            "risk_percent": _pct(r.probability),
            "threshold_percent": _pct(r.threshold),
            "is_risky": r.is_risky,
            "top_factors": [
                {"feature": f, "label": self._label(f, x), "contribution": round(c, 2)}
                for f, c in r.top_factors
            ],
        }

    def compute_changes(self, fixed_fields: list[str] | None = None) -> dict:
        """Riski eşiğin altına indiren en küçük değişiklik (Lagrange/KKT)."""
        fixed = list(fixed_fields or [])
        if not all(isinstance(f, str) for f in fixed) or set(fixed) - set(ACTIONABLE):
            return _error("Geçersiz alan adı.", valid_fields=list(ACTIONABLE))
        cf = counterfactual(self.bundle, self.applicant, fixed=fixed)
        before, after = _pct(cf.p_before), _pct(cf.p_after)
        return {
            "tool": "compute_changes",
            "needed": cf.needed,
            "feasible": cf.feasible,
            "risk_before_percent": before,
            "risk_after_percent": after,
            "risk_change_points": round(after - before, PERCENT_DIGITS),
            "threshold_percent": _pct(self.bundle.tau),
            "changes": [{**c, "change": c["to"] - c["from"]} for c in cf.changes],
            "fixed": cf.fixed,
        }

    def try_scenario(self, changes: dict) -> dict:
        """Kullanıcının "ya şöyle yaparsam?" senaryosunun riski."""
        if not isinstance(changes, dict) or not changes:
            return _error("changes boş olmayan bir sözlük olmalı.", valid_fields=list(ACTIONABLE))
        unknown = set(changes) - set(ACTIONABLE)
        if unknown:
            return _error(
                f"Değiştirilemeyen alan: {sorted(unknown)}", valid_fields=list(ACTIONABLE)
            )
        bad = [
            k for k, v in changes.items() if isinstance(v, bool) or not isinstance(v, int | float)
        ]
        if bad:
            return _error(f"Sayı olmayan değer: {bad}")
        try:
            new_app = dataclasses.replace(self.applicant, **changes)
        except ValueError as exc:  # Applicant doğrulaması (ör. negatif tutar)
            return _error(str(exc))
        before = self.bundle.score(self.applicant).probability
        after = self.bundle.score(new_app)
        return {
            "tool": "try_scenario",
            "risk_before_percent": _pct(before),
            "risk_after_percent": _pct(after.probability),
            "risk_change_points": round(_pct(after.probability) - _pct(before), PERCENT_DIGITS),
            "is_risky_after": after.is_risky,
            "changes": [
                {
                    "field": k,
                    "from": float(getattr(self.applicant, k)),
                    "to": float(v),
                    "change": float(v) - float(getattr(self.applicant, k)),
                }
                for k, v in changes.items()
            ],
        }

    def search_knowledge(self, query: str) -> dict:
        """Bilgi tabanında arama; bulunamazsa boş liste ve not."""
        if not isinstance(query, str) or not query.strip():
            return _error("query boş olmayan bir metin olmalı.")
        hits = self.retriever.search(query)
        out = {
            "tool": "search_knowledge",
            "results": [
                {
                    "id": c.id,
                    "title": c.title,
                    "source": c.source,
                    "text": c.text,
                    "score": round(c.score, 2),
                }
                for c in hits
            ],
        }
        if not hits:
            out["note"] = "Bilgi tabanında bulunamadı; tahmin yürütme."
        return out

    def _label(self, feature: str, x: np.ndarray) -> str:
        """Türkçe etiket; sayısal özelliklerde yön de söylenir.

        Katkı wⱼ·xⱼ > 0 iken xⱼ < 0 ise değer ortalamanın altındadır: "Yıllık gelir (düşük)".
        """
        label = FEATURE_LABELS.get(feature, feature)
        if feature not in NUMERIC:
            return label
        return f"{label} ({'düşük' if x[self.bundle.fs.index(feature)] < 0 else 'yüksek'})"

    # --- LLM ile arayüz ---

    def call(self, name: str, args: dict | None) -> dict:
        """Adı ve argümanları LLM'den gelen çağrıyı güvenle çalıştırır."""
        if name not in self._tools:
            return _error(f"Bilinmeyen araç: {name}", valid_tools=list(self._tools))
        func, required, allowed = self._tools[name]
        args = args or {}
        if set(args) - allowed:
            return _error(f"Beklenmeyen argüman: {sorted(set(args) - allowed)}")
        if required - set(args):
            return _error(f"Eksik argüman: {sorted(required - set(args))}")
        return func(**args)

    def context(self) -> dict:
        """Doğrulayıcıya verilen ek bağlam: başvurunun kendi sayıları."""
        return {"tool": "applicant", "applicant": dataclasses.asdict(self.applicant)}

    def declarations(self) -> list[dict]:
        """Araçların sağlayıcıdan bağımsız JSON-şema tanımları."""
        fields = list(ACTIONABLE)
        return [
            {
                "name": "get_risk_score",
                "description": (
                    "Başvurunun temerrüt riskini (%) ve riski en çok artıran etkenleri verir."
                ),
                "parameters": {"type": "object", "properties": {}},
            },
            {
                "name": "compute_changes",
                "description": (
                    "Riski eşiğin altına indiren en küçük değişikliği hesaplar. "
                    "Kullanıcı bir alanı "
                    "değiştiremeyeceğini söylerse o alanı fixed_fields'a koy."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "fixed_fields": {
                            "type": "array",
                            "items": {"type": "string", "enum": fields},
                            "description": "Değiştirilemeyecek alanlar.",
                        }
                    },
                },
            },
            {
                "name": "try_scenario",
                "description": ("Kullanıcının önerdiği yeni değerlerle riski yeniden hesaplar."),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "changes": {
                            "type": "object",
                            "description": f"Alan → yeni değer. Alanlar: {', '.join(fields)}.",
                            "properties": {f: {"type": "number"} for f in fields},
                        }
                    },
                    "required": ["changes"],
                },
            },
            {
                "name": "search_knowledge",
                "description": "Kredi kavramları için bilgi tabanında arar; kaynak id'leri döner.",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            },
        ]
