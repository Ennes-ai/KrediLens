# Görev Listesi

Her görev kendi dalında yapılır ve PR ile `main`'e birleştirilir. Bir adım bitince kutuyu işaretle (`- [x]`).
Saatler tahmini; toplam ~12 saat. Bağımlılık: **⛓** işaretli görev, yanında yazan görev bitmeden başlayamaz.

---

## Enes: Çekirdek + Ajan

### E1. İskelet ve sözleşme (0,5 sa) · dal: `feat/skeleton`
- [ ] `pyproject.toml`: uv, bağımlılıklar (numpy, pandas, scikit-learn, google-genai, streamlit, plotly, pytest, ruff), ruff ayarları
- [ ] Klasörler: `src/kredilens/{core,agent,adapters}/`, `tests/`, `scripts/`, `eval/`, `kb/`
- [ ] `config.py`: yollar ve sabitler (`MAX_TOOL_CALLS`, `RAG_MIN_SCORE`, `CF_EPS`, `SEED`, `RETRY_DELAYS`, `LLM_TIMEOUT_S`)
- [ ] `domain.py`: `Applicant`, `RiskResult`, `CFResult`, `Chunk`, `AgentReply`
- [ ] `agent/ports.py`: `ToolCall`, `LLMResponse`, `LLMUnavailable`, `LLMClient`, `Retriever`
- [ ] `uv run pytest` boş da olsa çalışıyor, `uv run ruff check .` temiz
- [ ] PR → `main` ve **Doğukan'a haber ver** (D5 bunu bekliyor)

**Bitti sayılır:** Doğukan `from kredilens.domain import Applicant` yazabiliyor.

### E2. Veri ve özellik uzayı (1 sa) · `feat/data`
- [ ] Test: aykırı değerler (yaş > 100, çalışma > 60) atılıyor; `loan_grade`, `loan_int_rate`, `loan_percent_income` özelliklerde yok
- [ ] Test: z-skor sonrası ortalama ≈ 0; bölme 70/15/15
- [ ] Test: gelir = 0 ya da tutar = 0 olan başvuru `NaN`/`inf` üretmiyor
- [ ] `core/data.py`: `load_clean`, `FeatureSpace` (`fit`, `transform`, `applicant_to_row`, `index`), `split`

### E3. Risk modeli (1,5 sa) · `feat/model`
- [ ] Test: analitik gradyan = sayısal türev (fark < 1e-5)
- [ ] Test: Hessian'ın en küçük özdeğeri ≥ 0 (konvekslik)
- [ ] Test: GD ≈ Newton ≈ sklearn katsayıları
- [ ] Test: Newton ≤ 15 adımda yakınsıyor
- [ ] `core/model.py`: `loss_grad_hess`, `LogReg.fit_gd`, `LogReg.fit_newton`, `best_threshold`
- [ ] `adapters/model_store.py` + `scripts/train.py`: λ ve τ seçimi, test metrikleri, `artifacts/model.pkl`
- [ ] Test AUC'yi not et (hedef ≥ 0,80) → Doğukan'a ilet (öneri formu ve rapor için)

### E4. Karşı-olgusal çözücü (2 sa) · `feat/counterfactual`
- [ ] Test (ödev): `min_norm_to_hyperplane([2,1,-1], 5) == (5/3, 5/6, -5/6)`
- [ ] Test: tutar yalnız azalıyor, gelir yalnız artıyor (KKT işaretleri)
- [ ] Test: önerilen başvuru modelden geçince gerçekten eşiğin altında
- [ ] Test: düşük riskli başvuru → `needed=False`
- [ ] Test: tüm alanlar sabit → `feasible=False`
- [ ] Test: `fixed_fields=["person_income"]` → gelir değişmiyor
- [ ] `core/counterfactual.py`: `min_norm_to_hyperplane`, `solve_box`, `counterfactual`

### E5. RAG (0,5 sa) · `feat/rag` · ⛓ D2'den en az 3 doküman
- [ ] Test: "borç gelir oranı nedir" → ilk sonuç `borc_gelir_orani`
- [ ] Test: "futbol maçı" → boş liste
- [ ] `core/rag.py` (parçalama) + `adapters/tfidf_retriever.py`

### E6. Ajan katmanı (2 sa) · `feat/agent`
- [ ] `tests/fakes.py`: `FakeClient`, `FakeRetriever`
- [ ] Test: Türkçe sayı ayrıştırma ("6.200", "%32", "0,32"), madde numarası yok sayılıyor
- [ ] Test: uydurma sayı, sahte kaynak, "KESİN ONAY" (büyük İ) yakalanıyor
- [ ] Test: mutlu yol (araç → cevap → `verified=True`)
- [ ] Test: halüsinasyon → 1 düzeltme → şablon, `len(fake.calls) == 3`
- [ ] Test: bilinmeyen alan adı → hata JSON'u, çökme yok
- [ ] `agent/validator.py`, `agent/tools.py`, `agent/prompts.py`, `agent/agent.py`

### E7. Adaptörler ve montaj (1,5 sa) · `feat/adapters`
- [ ] Test: `FallbackClient` yalnız `LLMUnavailable`'da sonrakine geçiyor, `last_used` doğru
- [ ] Test: `CachingClient` ikinci çağrıda içteki istemciyi çağırmıyor
- [ ] Test: anahtar yokken `build_llm` → `OfflineClient`
- [ ] `adapters/gemini_client.py` (retry 1-2-4, timeout, hata çevirisi), `offline_client.py`, `caching_client.py`, `fallback_client.py`
- [ ] `bootstrap.py`: `build_llm`, `build_agent`
- [ ] Canlı deneme: bir soruyu gerçek Gemini ile sor → Doğukan'a haber ver (D7, D8 bunu bekliyor)

### E8. Entegrasyon ve kapanış (1,5 sa)
- [ ] Doğukan'ın arayüzüyle uçtan uca deneme, hataları düzelt
- [ ] `README.md`: amaç, mimari şeması, kurulum, çalıştırma, sonuçlar
- [ ] `uv run ruff check .` ve `uv run pytest` temiz

---

## Doğukan: Arayüz + Bilgi Tabanı + Değerlendirme

### D1. Kurulum ve okuma (0,5 sa)
- [ ] GitHub davetini kabul et
- [ ] `git clone https://github.com/Ennes-ai/KrediLens.git`
- [ ] `uv` kur (yoksa): `powershell -c "irm https://astral.sh/uv/install.ps1 | iex"`
- [ ] `.env.example` → `.env`, kendi `GEMINI_API_KEY`'ini yaz
- [ ] Oku: `docs/mimari.md` (1-4. bölümler yeter), `docs/stil_rehberi.md`, `docs/is_bolumu.md`

### D2. Bilgi tabanı dokümanları (2 sa) · dal: `docs/kb` · ✅ Enes yaptı (18 belge)
- [ ] `docs/is_bolumu.md`'deki şablonla 15–20 dosya: `kb/<id>.md` (id İngilizce karaktersiz snake_case: `borc_gelir_orani.md`)
- [ ] Her dosyada `kaynak:` satırı (resmi/güvenilir site linki ya da "veri sözlüğü")
- [ ] Önce 3 tanesini (`borc_gelir_orani`, `kredi_gecmisi`, `temerrut_kaydi`) bitirip PR aç → Enes E5'e başlayabilir
- [ ] Kalanları ikinci PR'da

**Bitti sayılır:** Her dosya 150–400 kelime, kaynaklı, sade Türkçe; uydurma bilgi yok.

### D3. 20 test senaryosu (1 sa) · `feat/scenarios` · ✅ Enes (MVP)
- [ ] `eval/scenarios.json` — 8 riskli başvuru, 4 kısıtlı soru, 5 bilgi sorusu, 3 kapsam dışı soru. Biçim:

```json
{
  "id": "S01",
  "type": "counterfactual",
  "applicant": {
    "person_age": 23, "person_income": 30000, "person_home_ownership": "RENT",
    "person_emp_length": 1, "loan_intent": "PERSONAL", "loan_amnt": 12000,
    "cb_person_default_on_file": "N", "cb_person_cred_hist_length": 2
  },
  "message": "Neden riskliyim, ne yapabilirim?",
  "expected": {"fixed_fields": [], "kb_id": null, "should_refuse": false}
}
```
`type`: `counterfactual` | `constrained` | `knowledge` | `out_of_scope`. Geçerli değerler: ev durumu `RENT/OWN/MORTGAGE/OTHER`; amaç `EDUCATION/MEDICAL/VENTURE/PERSONAL/DEBTCONSOLIDATION/HOMEIMPROVEMENT`; temerrüt `Y/N`.

### D4. Öneri formu taslağı (1,5 sa) · `docs/oneri-formu` · ✅ Enes (docs/KrediLens_Proje_Raporu.pdf)
- [ ] `docs/oneri_formu.md`: PDF'teki 10 bölüm başlığıyla (isim/akronim, ekip, teknik odak, problem, amaç/kapsam, sistem akışı, gereksinimler/etik, iş paketleri, takvim + B planı, çıktılar + TÜBİTAK 2209-A)
- [ ] Kaynaklar: `docs/superpowers/specs/...design.md` ve `docs/mimari.md` (oradan özetle, kopyala-yapıştır değil)
- [ ] Sonuç sayıları (AUC vb.) için `[E3 sonrası]` yer tutucusu bırak

### D5. Streamlit iskeleti, sahte veriyle (1,5 sa) · `feat/streamlit-ui` · ⛓ E1 · ✅ Enes (MVP, sahte veri adımı atlandı: doğrudan gerçek sisteme bağlandı)
- [ ] `app.py`: kenar çubuğunda başvuru formu (`Applicant` alanları), üç sekme: **Sohbet**, **Analiz**, **Model**
- [ ] Sahte veriyle doldur: elle yazılmış bir `RiskResult` ve `CFResult` (domain tipleriyle)
- [ ] Sohbet sekmesi: `st.chat_message`; her AI mesajının altında "AI üretimidir, banka kararı değildir"; araç izi için `st.expander`; `verified=False` ise "insan kontrolü önerilir" rozeti
- [ ] Model ve bilgi tabanı yüklemesi için `@st.cache_resource` (Streamlit her tıklamada betiği baştan çalıştırır)

### D6. Grafikler (1 sa) · aynı dal · ✅ Enes (MVP)
- [ ] `src/kredilens/plots.py`: `risk_gauge(risk)`, `changes_table(cf)`, `decision_plane(...)` (Enes yardım eder), `loss_curves(gd_history, newton_history)` (plotly)

### D7. Gerçek sisteme bağlama (1 sa) · ⛓ E7 · ✅ Enes (MVP)
- [ ] Sahte veriyi `bootstrap.build_agent(cfg, applicant)` ile değiştir
- [ ] "Çevrimdışı mod" rozeti (`AgentReply.mode == "offline"`)
- [ ] 3 senaryoyu elle dene, ekran görüntüsü al (sunum için)

### D8. Değerlendirme betiği (1 sa) · `feat/eval` · ⛓ E7 · ✅ Enes (MVP; insan puanı sütunu boş)
- [ ] `eval/run_eval.py`: senaryoları `build_agent` ile çalıştır → `docs/test_raporu.md`
- [ ] Ölçütler: karar değiştirme oranı, doğrulayıcı geçme oranı, doğru kaynak oranı, kapsam dışı reddetme oranı, senaryo tablosu
- [ ] Her cevabı elle 1–5 puanla (insan değerlendirmesi sütunu)

### D9. Sunum ve demo (1,5 sa) · ✅ Enes (docs/KrediLens_Sunum.pdf)
- [ ] 8–10 slayt: problem → çözüm → mimari şeması → matematik (ödev = onay sınırı) → demo → sonuçlar → B planı → gelecek
- [ ] Demo provası: bir riskli başvuru, "gelirimi artıramam" sorusu, bir bilgi sorusu, bir kapsam dışı soru
- [ ] Öneri formundaki `[E3 sonrası]` yerlerini gerçek sonuçlarla doldur

---

## Takvim özeti

| Saat | Enes | Doğukan |
|---|---|---|
| 0–0,5 | E1 | D1 |
| 0,5–3 | E2, E3 | D2 |
| 3–5 | E4, E5 | D3, D4 |
| 5–7,5 | E6, E7 | D5, D6 |
| 7,5–9 | E8 (entegrasyon) | D7, D8 |
| 9–12 | README, düzeltmeler | D9, rapor, form |
