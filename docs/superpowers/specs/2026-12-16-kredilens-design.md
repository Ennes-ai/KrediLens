# KrediLens — Tasarım Dokümanı

**Tarih:** 16 Aralık 2026 · **Ekip:** Enes, Doğukan · **Teslim:** 19 Aralık 2026 (hedef: yarın)

## Niyet (neden)
Ders projesi şablonu (Öğrenci Proje Çerçevesi) ML / LLM-RAG / matematiksel model-optimizasyon bileşenleri, halüsinasyon kontrolü ve ölçülebilir başarı istiyor. Optimizasyon dersinde gördüğümüz gradyan, Hessian, Lagrange, KKT ve Taylor'ı **zorlama olmadan** kullanan bir ürün yapıyoruz. Aynı zamanda Enes için öğretici olsun: her matematik parçası kodda görünür ve elle yazılmış olsun.

**Problem:** Kredi başvurusu riskli çıkan genç bir kullanıcı "reddedildi" bilgisini alır ama *neyi ne kadar değiştirirse* riskinin düşeceğini bilmez. ChatGPT'ye sorarsa sayısal dayanağı olmayan genel tavsiye alır.

**Çözüm:** Riski ML modeli hesaplar, "en küçük değişikliği" Lagrange/KKT çözer, Gemini ajanı bu araçları çağırıp Türkçe anlatır, doğrulayıcı her sayıyı ve kaynağı kontrol eder.

## Hedefler / Hedef dışı / Anti-hedefler
- **Hedef:** Başvuru bilgisi → risk olasılığı → minimum değişiklik önerisi → kaynaklı Türkçe açıklama; sohbetle "gelirimi artıramam" gibi kısıtlar verilebilsin.
- **Hedef dışı:** Gerçek banka kararı, kredi notu (Findeks) entegrasyonu, kullanıcı hesabı, kalıcı veri saklama.
- **Anti-hedef:** LLM'in kendi kafasından sayı ya da finansal tavsiye uydurması. Yaş gibi değiştirilemez özellikleri "değiştir" diye önermek. "Kesin onay alırsın" demek.

## Kısıtlar
- ~12 saat, 2 kişi. Python 3.13, uv. Gemini API (anahtar ortamda var), ücretsiz kota olabilir.
- Veri: Kaggle `credit_risk_dataset.csv` (~32.5 bin satır), kişisel veri yok.
- Etik: Çıktılar "AI üretimidir, banka kararı değildir" etiketli.

## Yaklaşımlar (değerlendirilen)
1. **KrediLens (seçildi):** Matematik problemin kendisi (karşı-olgusal açıklama = noktanın hiperdüzleme uzaklığı = ödevdeki 2x+y−z=5 sorusu).
2. ChurnGuard (Telco + bütçe su-doldurma KKT): kampanya etkisi k veride yok, varsayıma dayanır.
3. OptiKart/DersKart (ders notu → kart + zaman planı): hikâye güçlü ama w, k tahmin; RAG kart doğrulaması 12 saate sıkışır.
Ajan + RAG zorunlu değildi; Enes öğretici ve "afilli" olduğu için ekledi.

## Mimari
```
Kullanıcı (form + sohbet) → Gemini ajanı (function calling, ≤5 araç çağrısı, temperature 0)
   araçlar: get_risk_score | compute_changes | try_scenario | search_knowledge (RAG)
   → Doğrulayıcı (sayı + kaynak kontrolü) → Streamlit ekranı
B planı: anahtar yok / kota dolu / doğrulama başarısız → kural tabanlı yönlendirici + şablon metin
```

### 1. Veri ve özellikler (`data.py`)
- Temizlik: yaş > 100, çalışma süresi > 60 aykırıları atılır; eksik `person_emp_length` medyan ile doldurulur.
- **Çıkarılan sütunlar:** `loan_grade`, `loan_int_rate` (bankanın riske göre atadığı değerler; başvuru öncesi kullanıcı bilmez → sızıntı), `loan_percent_income` (log gelir ve log tutar zaten doğrusal olarak log-oranı taşır).
- Sayısal: `log_income`, `log_loan_amnt`, `person_emp_length`, `cb_person_cred_hist_length`, `person_age`; standartlaştırılır (z-skor).
- Kategorik one-hot: `person_home_ownership`, `loan_intent`, `cb_person_default_on_file`.
- Bölme: %70 eğitim / %15 doğrulama / %15 test, stratified, seed=42.

### 2. Risk modeli (`model.py`) — elle yazılmış lojistik regresyon
- Kayıp: ortalama log-loss + (λ/2)‖w‖² (bias cezasız). λ doğrulama setinde seçilir.
- `fit_gd`: gradyan inişi, η = 1/L kuralıyla (L = Hessian'ın en büyük özdeğerinin üst sınırı ¼‖X‖²/n + λ); kayıp geçmişi kaydedilir.
- `fit_newton`: x ← x − H⁻¹∇f, H = XᵀSX/n + λI; kayıp geçmişi kaydedilir.
- sklearn `LogisticRegression` ile katsayı karşılaştırması (konvekslik → aynı çözüm).
- Eşik τ: doğrulamada F1'i en büyük yapan olasılık; risk "yüksek" = p ≥ τ.
- Metrikler: AUC, F1, accuracy, recall (test setinde).

### 3. Değişiklik hesabı (`counterfactual.py`) — Lagrange + KKT
- Değiştirilebilir değişkenler ve yön kısıtları (standartlaştırılmış uzayda):
  - `log_loan_amnt`: Δ ≤ 0 (tutar azaltılabilir), alt sınır tutarın %20'si
  - `log_income`: Δ ≥ 0, üst sınır +%50
  - `person_emp_length`: Δ ≥ 0, üst sınır +5 yıl
  - `cb_person_cred_hist_length`: Δ ≥ 0, üst sınır +5 yıl
  - Yaş, ev durumu, amaç, geçmiş temerrüt: sabit.
  - Kullanıcı ek alanları sabitleyebilir (ör. "gelirimi artıramam").
- Problem: min ½ ΔᵀWΔ, kısıt wᵀ(x+Δ)+b = logit(τ) − ε (ε küçük güvenlik payı), artı kutu kısıtları.
- Kapalı form (eşitlik): Δ = d·W⁻¹w / (wᵀW⁻¹w), d = hedef − (wᵀx+b).
- KKT/aktif küme: yön ya da sınır ihlal eden değişken sınırına sabitlenir, kalanlarla yeniden çözülür; serbest değişken kalmazsa "tek başına yetmez" (uygun çözüm yok) döner.
- W: varsayılan birim (standart uzayda "1 standart sapma" eşit zorluk); kullanıcı zorluk ağırlıklarını değiştirebilir.
- Çıktı orijinal birimlerde: "tutar 10.000$ → 6.200$" gibi; doğrulama: x+Δ modelden geçirilip p < τ olduğu kontrol edilir.

### 4. RAG (`rag.py`)
- Bilgi tabanı: `kb/*.md`, 15–20 kısa Türkçe doküman (veri sözlüğü, borç/gelir oranı, kredi geçmişi, temerrüt kaydı, tüketici hakları, modelin sınırları, etik). Her dokümanın başlığı ve kaynak bağlantısı var.
- Parçalama: başlık bazlı, ~500 karakter.
- Erişim: karakter n-gram TF-IDF + kosinüs (çevrimdışı, kota harcamaz, Türkçe eklerine dayanıklı). Top-3.
- Eşik: en iyi benzerlik < 0.17 ise "kaynak yok" döner.

### 5. Ajan (`agent.py`, `tools.py`)
- google-genai function calling, model `GEMINI_MODEL` (varsayılan gemini-3.5-flash-lite), temperature 0.
- Sistem talimatı: sayıları yalnızca araç çıktılarından al, bilgi sorularında `search_knowledge` kullan ve `[kaynak: id]` yaz, tıbbi/hukuki/kesin finansal hüküm verme.
- Döngü: en fazla 5 araç çağrısı; araç sonuçları iz (trace) olarak saklanır ve ekranda gösterilir.

### 6. Doğrulayıcı (`validator.py`)
- Cevaptaki tüm sayılar çıkarılır; her biri araç çıktılarında ya da kullanıcı mesajında (yuvarlama toleransıyla) bulunmalı.
- `search_knowledge` kullanıldıysa cevapta geçerli bir `[kaynak: ...]` olmalı.
- Başarısızsa: bir kez "düzelt" talimatıyla yeniden denenir; yine başarısızsa şablon cevap + "insan kontrolü önerilir" rozeti.

### 7. Arayüz (`app.py`, Streamlit)
- Kenar çubuğu: başvuru formu. Sekmeler: **Sohbet** (ajan + araç izi), **Analiz** (risk göstergesi, değişiklik tablosu, 2B karar sınırı grafiği: nokta, düzlem, en kısa yol), **Model** (GD vs Newton kayıp eğrileri, metrikler, sklearn karşılaştırması).
- Her AI cevabında "AI üretimidir, banka kararı değildir" etiketi.

### 8. Test ve değerlendirme
- `tests/`: ödev doğrulaması (W=I, w=(2,1,−1), d=5 → (5/3, 5/6, −5/6)), KKT işaret kısıtları, GD ≈ Newton ≈ sklearn, doğrulayıcı uydurma sayıyı yakalıyor, RAG doğru dokümanı getiriyor.
- `eval/scenarios.json`: 20 senaryo (riskli başvurular + bilgi soruları + kısıtlı sorular + kapsam dışı sorular).
- `eval/run_eval.py` → `docs/test_raporu.md`: model AUC/F1 (hedef AUC ≥ 0.80), karşı-olgusal kararı değiştirme oranı (hedef %100), ajan sayı doğruluğu (hedef ≥ %90), RAG kaynak doğruluğu, kapsam dışı reddetme.

## Teslim edilecekler
Çalışan prototip, GitHub deposu + README, 10 bölümlük öneri formu (`docs/oneri_formu.md`), test raporu, sunum taslağı.

## Kurucuya bırakılanlar
Kod içi isimlendirme, grafik stilleri, KB doküman metinleri (kaynaklı olmak şartıyla).
