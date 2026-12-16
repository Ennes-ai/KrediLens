"""Bilgi tabanını (kb/*.md) okur ve aranabilir parçalara (chunk) böler.

RAG = Retrieval-Augmented Generation: LLM cevap yazmadan önce ilgili belge
parçaları bulunup ona verilir; LLM kendi hafızasından değil bu parçalardan
konuşur ve hangi parçayı kullandığını `[kaynak: id]` ile belirtir.
"""

import re
from pathlib import Path

from kredilens.domain import Chunk

_SOURCE_LINE = re.compile(r"^kaynak:\s*(.+)$", re.IGNORECASE | re.MULTILINE)
_SECTION = re.compile(r"^## ", re.MULTILINE)


def normalize_tr(text: str) -> str:
    """Türkçe uyumlu küçük harf: "I" → "ı", "İ" → "i".

    Python'un `lower()`'ı "I"yı "i" yapar, "İ"yi de "i" + birleşik nokta yapar;
    ikisi de Türkçe için yanlıştır ve aramayı bozar.
    """
    return text.replace("I", "ı").replace("İ", "i").lower()


def load_chunks(kb_dir: Path) -> list[Chunk]:
    """`kb_dir` içindeki her .md dosyasını `##` bölümlerine göre parçalar.

    Her parçaya belgenin başlığı da eklenir ki "Borç/Gelir Oranı > Nedir?" gibi
    kısa bölümler de başlıktaki kelimelerle bulunabilsin.

    Raises:
        FileNotFoundError: Klasör yoksa ya da içinde .md yoksa (fail fast).
        ValueError: Bir belgede `kaynak:` satırı yoksa (kaynaksız bilgi kabul edilmez).
    """
    if not kb_dir.is_dir():
        raise FileNotFoundError(f"Bilgi tabanı klasörü yok: {kb_dir} (kb/ altına .md ekleyin)")
    files = sorted(kb_dir.glob("*.md"))
    if not files:
        raise FileNotFoundError(f"{kb_dir} içinde hiç .md belge yok")
    return [chunk for path in files for chunk in _parse(path)]


def _parse(path: Path) -> list[Chunk]:
    raw = path.read_text(encoding="utf-8")
    source_match = _SOURCE_LINE.search(raw)
    if not source_match:
        raise ValueError(f"{path.name}: 'kaynak:' satırı eksik")
    source = source_match.group(1).strip()

    lines = raw.strip().splitlines()
    title = lines[0].lstrip("#").strip() if lines and lines[0].startswith("# ") else path.stem
    body = _SOURCE_LINE.sub("", "\n".join(lines[1:])).strip()

    sections = [s.strip() for s in _SECTION.split(body) if s.strip()]
    return [
        Chunk(id=path.stem, title=title, source=source, text=f"{title}\n{section}")
        for section in sections
    ]
