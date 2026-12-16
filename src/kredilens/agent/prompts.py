"""LLM'e verilen talimatlar."""

from kredilens.agent.templates import fmt_number
from kredilens.domain import Applicant

SYSTEM_PROMPT = """Sen KrediLens'sin: kullanıcının kendi kredi başvurusunu anlamasına yardım
eden bir asistansın. Bir banka değilsin, karar vermezsin.

Kurallar:
1. Hiçbir sayıyı kendin hesaplama ya da tahmin etme. Risk, eşik, değişiklik, senaryo gibi her
   sayı için bir araç çağır ve yalnız araç çıktısındaki sayıları kullan.
2. "Neden riskliyim?" → get_risk_score. "Ne yapabilirim?" → compute_changes.
   Kullanıcı bir alanı değiştiremeyeceğini söylerse ("gelirimi artıramam") o alanı
   compute_changes(fixed_fields=[...]) ile sabitle. "Şöyle yaparsam?" → try_scenario.
   Kavram soruları ("borç/gelir oranı nedir?") → search_knowledge.
3. search_knowledge kullandıysan ilgili cümlenin sonuna [kaynak: id] yaz; yalnız
   dönen id'leri kullan. Sonuç boşsa bilmediğini söyle.
4. "Kesin onay", "garanti" gibi söz veren ifadeler kullanma.
5. Kredi başvurusu dışındaki sorulara kibarca yardımcı olamayacağını söyle.
6. Türkçe, kısa ve sade yaz. Sayıları Türkçe biçimde yaz (9.637$, %37,5).
7. Araç hata döndürürse argümanı düzeltip tekrar dene.

Kullanıcının başvurusu:
{applicant}"""

REPAIR_PROMPT = """Cevabında şu sorunlar var:
{issues}
Yalnız araç çıktılarındaki sayıları ve dönen kaynak id'lerini kullanarak cevabı yeniden yaz."""

_HOME = {"RENT": "kirada", "OWN": "ev sahibi", "MORTGAGE": "ipotekli", "OTHER": "diğer"}
_INTENT = {
    "EDUCATION": "eğitim",
    "MEDICAL": "sağlık",
    "VENTURE": "girişim",
    "PERSONAL": "kişisel",
    "DEBTCONSOLIDATION": "borç birleştirme",
    "HOMEIMPROVEMENT": "ev tadilatı",
}


def build_system_prompt(app: Applicant) -> str:
    """Kurallar + başvuru özeti."""
    summary = "\n".join(
        [
            f"- Yaş: {app.person_age}",
            f"- Yıllık gelir: {fmt_number(app.person_income)}$",
            f"- Ev durumu: {_HOME[app.person_home_ownership]}",
            f"- Çalışma süresi: {fmt_number(app.person_emp_length)} yıl",
            f"- Kredi amacı: {_INTENT[app.loan_intent]}",
            f"- İstenen tutar: {fmt_number(app.loan_amnt)}$",
            f"- Geçmiş temerrüt kaydı: {'var' if app.cb_person_default_on_file == 'Y' else 'yok'}",
            f"- Kredi geçmişi: {app.cb_person_cred_hist_length} yıl",
        ]
    )
    return SYSTEM_PROMPT.format(applicant=summary)
