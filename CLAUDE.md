# KrediLens

Kredi başvurusu öz-değerlendirme asistanı (ders projesi, teslim 19 Aralık 2026-Yarına 18 aralık 2026 yetiştirmemiz lazım). Riski elle yazılmış lojistik regresyon hesaplar, "en küçük iyileştirmeyi" Lagrange/KKT çözer, Gemini ajanı bu araçları çağırıp doğrulanmış Türkçe cevap verir. Ekip: Enes (çekirdek + ajan), Doğukan (arayüz + kb + değerlendirme).

## Önce oku
- `docs/mimari.md`: katmanlar, portlar, hata yönetimi (kaynak doğru budur)
- `docs/stil_rehberi.md`: isimlendirme ve kod kültürü
- `docs/is_bolumu.md`: kim hangi dosyaya dokunur

## Komutlar
```powershell
uv sync                              # bağımlılıklar
uv run pytest                        # tüm testler (internetsiz çalışmalı)
uv run python scripts/train.py       # modeli eğit → artifacts/model.pkl
uv run streamlit run app.py          # arayüz
uv run python eval/run_eval.py       # 20 senaryo → docs/test_raporu.md
uv run ruff check . ; uv run ruff format .   # lint + biçim
```

## Değişmez kurallar
1. **LLM sayı üretmez.** Her sayı bir araçtan gelir; `agent/validator.py` bunu denetler. Bu kuralı gevşeten değişiklik yapma.
2. **Bağımlılık içe doğru.** `core/` yalnız numpy/pandas/sklearn import eder; `agent/` dış kütüphane (google-genai, streamlit) import etmez; dış dünya yalnız `adapters/` içinde.
3. **Fişleri yalnız `bootstrap.py` takar.** Sınıflar bağımlılığını kendisi yaratmaz, parametre olarak alır.
4. **Yalnız `LLMUnavailable` yakalanır**, `except Exception` yok. Adaptörler dış hataları `LLMUnavailable`'a çevirir.
5. **Testler internete ve Gemini'ye gitmez**; `tests/` içinde `FakeClient` / `FakeRetriever` kullanılır.
6. **Sabit sayı koda gömülmez**; `config.py`'ye gider (`MAX_TOOL_CALLS`, `RAG_MIN_SCORE`, `CF_EPS`, `SEED` ...).
7. **Modelden çıkarılan sütunlar:** `loan_grade`, `loan_int_rate`, `loan_percent_income` (sızıntı). Geri ekleme.
8. **Sırlar:** `.env` commit edilmez (repo public). Anahtar yalnız ortam değişkeninden okunur.

## Stil (özet, tamamı docs/stil_rehberi.md)
- İsimler İngilizce (`snake_case` fonksiyon, `PascalCase` sınıf, `UPPER_SNAKE` sabit); yorum ve docstring Türkçe (Google stili); kullanıcıya görünen metin Türkçe.
- Tip ipucu zorunlu, erken dönüş (guard clause), sihirli sayı yok, `except Exception` yok.

## Akış
- Test önce yazılır (TDD), sonra kod. Matematik fonksiyonlarında bilinen bir sonuçla test et (ör. ödev: `min_norm_to_hyperplane([2,1,-1], 5) == (5/3, 5/6, -5/6)`).
- Her görev kendi dalında (`feat/...`), PR ile `main`'e. Commit: Conventional Commits (`feat:`, `fix:`, `test:`, `docs:`, `refactor:`).
- Kullanıcıya görünen her metin Türkçe; AI cevaplarının altında "AI üretimidir, banka kararı değildir."
- Enes öğrenerek yazıyor: yeni bir kalıp ya da matematik kullanıldığında kısa açıklama ve adını ver.
