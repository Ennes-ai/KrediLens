# Stil Rehberi ve Kod Kültürü

Temel: [PEP 8](https://peps.python.org/pep-0008/). Kuralları ezberlemiyoruz, **ruff** otomatik uygular.

## 1. Dil kararı

| Ne | Dil | Örnek |
|---|---|---|
| Değişken, fonksiyon, sınıf, dosya, araç adı, JSON anahtarı | **İngilizce** | `compute_changes`, `risk_percent` |
| Yorum, docstring, commit açıklaması | **Türkçe** | `# KKT: sınırı aşan değişkeni sabitle` |
| Kullanıcıya görünen metin (UI, ajan cevabı, hata mesajı) | **Türkçe** | `"Bu konuda kaynağım yok."` |

Karışık isim yasak: `risk_skoru` + `fit_newton` gibi.

Ajan araçları: `get_risk_score()`, `compute_changes(fixed_fields)`, `try_scenario(changes)`, `search_knowledge(query)`.

## 2. İsimlendirme

| Ne | Stil | Örnek |
|---|---|---|
| Değişken, fonksiyon, metot | `snake_case` | `risk_score`, `fit_newton()` |
| Sınıf | `PascalCase` | `GeminiClient`, `CFResult` |
| Sabit | `UPPER_SNAKE_CASE` | `MAX_TOOL_CALLS = 5` |
| Modül | kısa `snake_case` | `fallback_client.py` |
| İstisna: matris | tek büyük harf (matematik geleneği) | `X` (özellik matrisi), `H` (Hessian), `W` (ağırlık matrisi) |
| Modül içi / özel | `_` ile başlar | `_call_api()` |
| Boolean | soru gibi | `is_risky`, `has_source`, `needed` |
| Matematik değişkenleri | formüldeki adı, docstring'de açıklanır | `w`, `b`, `X`, `delta`, `lam`, `tau` |

camelCase yok (o JS/Java/C# stili).

## 3. if kültürü

```python
# Erken dön (guard clause): iç içe if yerine istisnaları başta ele al
def counterfactual(bundle: RiskBundle, app: Applicant) -> CFResult:
    if risk(app) < bundle.tau:
        return CFResult(needed=False, ...)
    if not free_fields:
        return CFResult(feasible=False, ...)
    ...  # asıl iş sola yaslı

# Doğruluk ve None
if changes:              # liste boş değilse  (len(changes) > 0 değil)
if result is None:       # None için her zaman "is"
if is_risky:             # (== True değil)

# Karmaşık koşula isim ver
too_far = abs(delta) > MAX_DELTA
wrong_direction = delta * direction < 0
if too_far or wrong_direction:
    ...
```

## 4. Fonksiyonlar

- Tek iş, kısa (≈30 satır). Adı ne yaptığını söyler.
- **Tip ipucu zorunlu** (parametre ve dönüş): `def validate(answer: str, outputs: list[dict]) -> tuple[bool, list[str]]:`
- Herkese açık her fonksiyonda **Google stili docstring** (Türkçe):

```python
def min_norm_to_hyperplane(w: np.ndarray, d: float, W: np.ndarray | None = None) -> np.ndarray:
    """Hiperdüzleme olan en kısa (W-ağırlıklı) yolu Lagrange ile bulur.

    min ½·ΔᵀWΔ  kısıt: wᵀΔ = d  →  Δ = d·W⁻¹w / (wᵀW⁻¹w)

    Args:
        w: Düzlemin normal vektörü (modelin ağırlıkları).
        d: Hedefe kalan uzaklık, d = hedef − (wᵀx + b).
        W: Değişim zorluğu matrisi; None ise birim matris.

    Returns:
        En küçük değişiklik vektörü Δ.
    """
```

- Sihirli sayı yok: `if score < 0.15` değil, `if score < config.RAG_MIN_SCORE`.
- Değiştirilebilir varsayılan argüman yok: `def f(x=[])` değil, `def f(x: list | None = None)`.
- Sınıf bağımlılığını kendisi yaratmaz, parametre olarak alır (dependency injection).

## 5. Python alışkanlıkları

| Yerine | Bunu kullan |
|---|---|
| `"Risk: " + str(p)` | `f"Risk: {p:.0%}"` |
| `os.path.join(a, b)` | `Path(a) / b` |
| `for i in range(len(xs))` | `for i, x in enumerate(xs)` |
| veri taşıyan `dict` | `@dataclass` |
| `open` ... `close` | `with open(...) as f:` |
| `print` ile hata ayıklama | `logging.getLogger(__name__)` |
| `except Exception:` | belirli hata türü (`except LLMUnavailable:`) |
| `"İ".lower()` | `tr_lower()` yardımcısı (Türkçe İ/ı) |

## 6. Dosya düzeni

```python
"""Modülün tek cümlelik amacı (Türkçe)."""

from __future__ import annotations  # 1) standart kütüphane

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np  # 2) üçüncü parti

from kredilens import config  # 3) kendi modüllerimiz
from kredilens.domain import CFResult
```

Sıra: modül docstring → import'lar → sabitler → sınıflar/fonksiyonlar. Import'lar her zaman mutlak (`from kredilens...`).

## 7. Testler

- Dosya: `tests/test_<modul>.py`; isim cümle gibi: `test_validator_catches_invented_number`.
- Yapı: Hazırla → Çalıştır → Kontrol et (Arrange / Act / Assert), aralarında boş satır.
- Matematik: bilinen bir sonuçla (ödev testi) ya da sayısal türevle karşılaştır.
- İnternet yok: `FakeClient`, `FakeRetriever`.
- Float karşılaştırma: `np.allclose` / `pytest.approx`, `==` değil.

## 8. Git

- Dal: `feat/<konu>`, `fix/<konu>`, `docs/<konu>`
- Commit (Conventional Commits, açıklama Türkçe): `feat: KKT aktif küme çözücüsü eklendi`, `fix: Türkçe binlik ayraç ayrıştırma`, `test: ...`, `docs: ...`, `refactor: ...`
- PR açmadan önce: `uv run ruff check . ; uv run ruff format . ; uv run pytest`

## 9. Araç ayarları (`pyproject.toml`)

```toml
[tool.ruff]
line-length = 100
target-version = "py313"

[tool.ruff.lint]
select = ["E", "F", "W", "I", "N", "UP", "B", "SIM", "D"]   # pycodestyle, pyflakes, import sırası, isimlendirme, modernleştirme, bug kalıpları, sadeleştirme, docstring
ignore = ["D100", "D104"]

[tool.ruff.lint.pydocstyle]
convention = "google"
```
