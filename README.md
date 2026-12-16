# KrediLens

**Kredi başvurusu öz-değerlendirme asistanı** (ders projesi, MVP).

Kullanıcı başvuru bilgilerini girer; KrediLens:

1. **Riski hesaplar:** elle yazılmış (numpy) lojistik regresyon, gradyan inişi ve Newton ile eğitildi. Test AUC 0,81.
2. **Nedenini gösterir:** riski en çok artıran etkenler (wⱼ·xⱼ katkıları).
3. **En küçük iyileştirmeyi bulur:** riski eşiğin altına indiren en kısa değişiklik, Lagrange çarpanları + KKT kısıtlarıyla kapalı formda ("Gelirimi artıramam" denirse o alan sabitlenir).
4. **Türkçe sohbet eder:** Gemini ajanı 4 aracı çağırır (risk, öneri, senaryo, bilgi tabanı araması); cevaptaki **her sayı bir araçtan gelmek zorunda**, doğrulayıcı bunu denetler.

> AI üretimidir, banka kararı değildir.

## Çalıştırma

```powershell
uv sync                                   # bağımlılıklar
uv run python scripts/train.py            # modeli eğit → artifacts/model.pkl
uv run streamlit run app.py               # arayüz → http://localhost:8501
```

Gemini için proje kökünde `.env` dosyası (`.env.example`'a bak):

```
GEMINI_API_KEY=...
GEMINI_MODEL=gemini-3.5-flash-lite
```

Anahtar yoksa ya da Gemini erişilemezse uygulama **çevrimdışı moda** geçer (kural tabanlı yönlendirme + şablon cevap); yine çalışır.

## Arayüz

| Sekme | İçerik |
|---|---|
| 📊 Analiz | Risk göstergesi, etken grafiği, "Ne yapabilirim?" önerisi (kilitlenebilir alanlarla), karar düzlemi grafiği, "Ya şöyle olursa?" kaydırıcıları |
| 💬 Sohbet | Gemini ajanı; her cevapta mod rozeti, doğrulama durumu ve araç izi |
| 🧠 Model | AUC/doğruluk/eşik, GD ve Newton kayıp eğrileri, ağaç modelleriyle kıyas |

## Değerlendirme

```powershell
uv run python eval/run_eval.py            # 20 senaryo, Gemini → docs/test_raporu.md
uv run python eval/run_eval.py --offline  # internetsiz → docs/test_raporu_cevrimdisi.md
uv run pytest                             # birim testleri (internetsiz)
```

## Mimari

Katmanlı (ports & adapters): `core/` saf matematik (numpy/sklearn), `agent/` ajan mantığı (dış kütüphane yok), `adapters/` dış dünya (Gemini, TF-IDF, disk), `bootstrap.py` hepsini bağlar. Ayrıntı: [`docs/mimari.md`](docs/mimari.md).

Veri: Kaggle *Credit Risk Dataset* (32.382 kayıt temizlendikten sonra; ABD, dolar). Sızıntı yapan `loan_grade`, `loan_int_rate`, `loan_percent_income` sütunları modelden çıkarıldı.

Ekip: Enes (çekirdek + ajan + arayüz MVP), Doğukan (bilgi tabanı denetimi, değerlendirme, sunum).
