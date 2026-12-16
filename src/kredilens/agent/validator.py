"""Doğrulayıcı: LLM'in cevabını kullanıcıya gitmeden önce denetler.

Üç kural:
1. Cevaptaki her sayı bir araç çıktısında ya da kullanıcının mesajında olmalı
   ("LLM sayı üretmez"). Yuvarlamaya izin verilir.
2. `search_knowledge` kullanıldıysa cevap `[kaynak: id]` vermeli ve id gerçekten
   dönen sonuçlardan biri olmalı. Arama yapılmadan kaynak gösterilemez.
3. Söz veren ifadeler ("kesin onay", "garanti") yasaktır: bu araç banka değildir.
"""

import re

from kredilens import config
from kredilens.core.rag import normalize_tr

BANNED_PHRASES = ("kesin onay", "kesinlikle onay", "garanti", "onaylanacaksın", "%100 onay")

_SOURCE = re.compile(r"\[kaynak:\s*([^\]]+)\]", re.IGNORECASE)
_LIST_MARKER = re.compile(r"^\s*\d+[.)]\s", re.MULTILINE)
_NUMBER = re.compile(r"(?<![\w.,])(%\s?)?(\d+(?:[.,]\d+)*)(\s?%)?(?!\w)")
_THOUSANDS_GROUP = 3


def extract_numbers(text: str) -> list[set[float]]:
    """Metindeki her sayıyı olası değerlerinin kümesine çevirir.

    Türkçe ve İngilizce biçim karışabildiği için tek bir okuma seçmek yerine
    tüm makul okumalar aday olur: "6.200" → {6200, 6.2}, "%32" → {32, 0.32}.
    Madde numaraları ("1.", "2)") ve kaynak etiketleri sayı sayılmaz.
    """
    text = _SOURCE.sub(" ", text)
    text = _LIST_MARKER.sub(" ", text)
    result = []
    for match in _NUMBER.finditer(text):
        values = _readings(match.group(2))
        if match.group(1) or match.group(3):
            values |= {v / 100 for v in values}
        result.append(values)
    return result


def _readings(token: str) -> set[float]:
    """Ayraçlı bir sayının olası okumaları."""
    if "." in token and "," in token:  # ikisi birden: sondaki ondalık ayracıdır
        decimal = "." if token.rfind(".") > token.rfind(",") else ","
        thousands = "," if decimal == "." else "."
        return {float(token.replace(thousands, "").replace(decimal, "."))}
    for sep in (".", ","):
        parts = token.split(sep)
        if len(parts) == 1:
            continue
        grouped = all(len(p) == _THOUSANDS_GROUP for p in parts[1:])
        if len(parts) > 2:  # 1.250.000 → yalnız binlik olabilir
            return {float("".join(parts))} if grouped else set()
        readings = {float(f"{parts[0]}.{parts[1]}")}
        if grouped:
            readings.add(float(parts[0] + parts[1]))
        return readings
    return {float(token)}


def _allowed_numbers(value: object) -> list[float]:
    """Araç çıktılarındaki tüm sayılar (iç içe sözlük/listeler ve metinler dahil)."""
    if isinstance(value, bool):
        return []
    if isinstance(value, int | float):
        return [float(value)]
    if isinstance(value, str):
        return [v for cands in extract_numbers(value) for v in cands]
    if isinstance(value, dict):
        return [n for v in value.values() for n in _allowed_numbers(v)]
    if isinstance(value, list | tuple):
        return [n for v in value for n in _allowed_numbers(v)]
    return []


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= max(config.VALIDATOR_REL_TOL * abs(b), config.VALIDATOR_ABS_TOL)


def validate(answer: str, tool_outputs: list[dict], user_msg: str) -> tuple[bool, list[str]]:
    """Cevabı üç kurala göre denetler.

    Args:
        answer: LLM'in kullanıcıya vermek istediği metin.
        tool_outputs: Bu turdaki araç çıktıları (ve başvuru bilgisi).
        user_msg: Kullanıcının mesajı (orada geçen sayılar serbesttir).

    Returns:
        (geçti_mi, sorunlar). Sorunlar Türkçe ve LLM'e düzeltme için geri gönderilir.
    """
    issues: list[str] = []

    # Metindeki sayıların işareti yoktur ("2.363$ azalt"), bu yüzden mutlak değerle kıyaslanır.
    allowed = [abs(n) for n in _allowed_numbers(tool_outputs) + _allowed_numbers(user_msg)]
    for match, values in zip(
        _NUMBER.finditer(_clean(answer)), extract_numbers(answer), strict=True
    ):
        if not any(_close(v, a) for v in values for a in allowed):
            issues.append(f"'{match.group(0).strip()}' sayısı hiçbir araç çıktısında yok.")

    returned_ids = {
        r["id"]
        for out in tool_outputs
        if out.get("tool") == "search_knowledge"
        for r in out.get("results", [])
    }
    cited = {i.strip() for group in _SOURCE.findall(answer) for i in group.split(",")}
    for fake in sorted(cited - returned_ids):
        issues.append(f"[kaynak: {fake}] bilgi tabanı aramasında dönmedi.")
    if returned_ids and not cited:
        issues.append("Bilgi tabanı kullanıldı ama [kaynak: id] gösterilmedi.")

    lowered = normalize_tr(answer)
    issues += [f"Yasak ifade: '{p}'." for p in BANNED_PHRASES if p in lowered]
    return not issues, issues


def _clean(text: str) -> str:
    """`extract_numbers` ile aynı ön temizlik (eşleşmeleri hizalamak için)."""
    return _LIST_MARKER.sub(" ", _SOURCE.sub(" ", text))
