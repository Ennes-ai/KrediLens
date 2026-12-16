# KrediLens Implementation Plan

> **Güncel görev listesi ve klasör yapısı:** `docs/gorevler.md` ve `docs/mimari.md` önceliklidir.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Kredi başvurusunun riskini hesaplayan, en küçük iyileştirmeyi Lagrange/KKT ile bulan ve bunu RAG destekli Gemini ajanıyla doğrulanmış Türkçe cevaba çeviren Streamlit prototipi.

**Architecture:** Saf numpy ile elle yazılmış lojistik regresyon (GD + Newton) ve kapalı form + aktif küme karşı-olgusal çözücü çekirdeği oluşturur. Bu çekirdek dört araç olarak (risk, değişiklik, senaryo, bilgi) Gemini function-calling ajanına verilir; her cevap sayı/kaynak doğrulayıcısından geçer, başarısızsa çevrimdışı şablon moda düşer.

**Tech Stack:** Python 3.13, uv, numpy, pandas, scikit-learn (yalnız TF-IDF, karşılaştırma ve metrikler), google-genai, streamlit, plotly, pytest.

**Spec:** `docs/superpowers/specs/2026-12-16-kredilens-design.md`

## Global Constraints
- Proje kökü `D:\Project\KrediLens`, paket `src/kredilens/`, testler `tests/`, `uv run pytest` ile çalışır.
- Veri: `data/credit_risk_dataset.csv`; `loan_grade`, `loan_int_rate`, `loan_percent_income` modele girmez.
- Bölme 70/15/15 stratified, seed=42.
- Değiştirilebilir alanlar ve sınırlar: tutar Δ≤0 (min %20'si), gelir Δ≥0 (max +%50), çalışma süresi ve kredi geçmişi Δ≥0 (max +5 yıl). Yaş, ev durumu, amaç, geçmiş temerrüt sabit.
- Ajan: `GEMINI_MODEL` ortam değişkeni (varsayılan `gemini-3.5-flash`), temperature 0, en fazla 5 araç çağrısı.
- RAG eşiği: en iyi kosinüs < 0.17 → "kaynak yok".
- Her AI cevabının altında: "AI üretimidir, banka kararı değildir."
- Kullanıcıya görünen tüm metin Türkçe.

## Review Focus
1. Zaten düşük riskli başvuru → değişiklik hesabı "değişiklik gerekmiyor" demeli, sıfır vektörlü sahte öneri değil. (Task 3 testi)
2. Kullanıcı tüm değiştirilebilir alanları sabitlerse ya da sınırlar yetmezse → "tek başına yetmez" (feasible=False), istisna değil. (Task 3 testi)
3. Gemini anahtarı yok / API hatası → uygulama çökmeden çevrimdışı moda geçmeli. (Task 5 testi)
4. Cevapta binlik ayraçlı ya da yüzde sayılar ("6.200$", "%32") → doğrulayıcı bunları doğru ayrıştırmalı, yanlış alarm vermemeli. (Task 5 testi)
5. Formda uç değer (gelir 0 ya da çok küçük tutar) → log dönüşümü patlamamalı; gelir/tutar en az 1 olarak kırpılır. (Task 1 testi)

---

### Task 1: Proje iskeleti + veri hazırlama

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `src/kredilens/__init__.py`, `src/kredilens/core/data.py`
- Test: `tests/test_data.py`

**Interfaces:**
- Produces:
  - `NUMERIC = ["log_income", "log_loan_amnt", "person_emp_length", "cb_person_cred_hist_length", "person_age"]`
  - `load_clean(path: str | Path) -> pd.DataFrame` (aykırı satırlar atılmış, eksikler doldurulmuş, log sütunları eklenmiş)
  - `class FeatureSpace`: `fit(df) -> FeatureSpace`, `transform(df) -> np.ndarray` (z-skor sayısal + one-hot), `names: list[str]`, `mean: dict`, `std: dict`, `index(name) -> int`, `applicant_to_row(app: dict) -> pd.DataFrame`
  - `split(df, seed=42) -> tuple[train, val, test]`

- [ ] **Step 1: Write failing tests**
```python
def test_clean_drops_outliers_and_leaky_columns(): df = load_clean(CSV); assert df.person_age.max() <= 100 and "loan_grade" not in FeatureSpace().fit(df).names
def test_transform_standardizes(): X = fs.transform(train); assert abs(X[:, fs.index("log_income")].mean()) < 1e-6
def test_split_sizes(): tr, va, te = split(df); assert abs(len(tr)/len(df) - 0.70) < 0.01
def test_applicant_extreme_values(): row = fs.applicant_to_row({..., "person_income": 0, "loan_amnt": 0}); assert np.isfinite(fs.transform(row)).all()
```
- [ ] **Step 2:** `uv run pytest tests/test_data.py -v` → FAIL (import error)
- [ ] **Step 3:** Implement `data.py`. Gelir/tutar `max(x, 1)` sonra `np.log`. One-hot kategoriler eğitimde görülen değerlerle sabitlenir.
- [ ] **Step 4:** `uv run pytest tests/test_data.py -v` → PASS
- [ ] **Step 5:** `git init` (ilk görevde), commit "veri hazırlama ve özellik uzayı"

### Task 2: Elle lojistik regresyon (GD + Newton)

**Files:**
- Create: `src/kredilens/core/model.py`, `scripts/train.py`
- Test: `tests/test_model.py`

**Interfaces:**
- Consumes: `FeatureSpace`, `split`, `load_clean`
- Produces:
  - `class LogReg(lam: float = 1e-3)`: `fit_gd(X, y, max_iter=2000, tol=1e-7) -> self`, `fit_newton(X, y, max_iter=25, tol=1e-10) -> self`, `predict_proba(X) -> np.ndarray`, `logit(X) -> np.ndarray`, `w: np.ndarray`, `b: float`, `history: list[float]`
  - `loss_grad_hess(w, b, X, y, lam) -> tuple[float, np.ndarray, np.ndarray]` (bias cezasız)
  - `best_threshold(p, y) -> float` (F1 maksimum)
  - `class RiskBundle` (pickle edilir, `artifacts/model.pkl`): `fs`, `model`, `tau`, `metrics: dict`, `gd_history`, `newton_history`, `sk_coef_diff: float`
  - `load_bundle(path="artifacts/model.pkl") -> RiskBundle`

- [ ] **Step 1: Write failing tests**
```python
def test_gradient_matches_finite_difference(): ...  # sayısal türev ile |fark| < 1e-5
def test_newton_converges_fast():
    m = LogReg().fit_newton(X, y)
    assert len(m.history) <= 15


def test_gd_matches_newton_and_sklearn():
    assert np.allclose(gd.w, nt.w, atol=1e-2) and np.allclose(
        nt.w, sk.coef_[0], atol=1e-3
    )  # sklearn C = 1/(lam*n)


def test_hessian_psd():
    assert np.linalg.eigvalsh(H).min() >= -1e-10  # konvekslik
```
- [ ] **Step 2:** Run → FAIL
- [ ] **Step 3:** Implement. GD adımı η = 1/L, L = 0.25·λ_max(XᵀX)/n + lam (güç yöntemi ya da eigvalsh). Newton: `np.linalg.solve(H, g)`. `scripts/train.py`: λ ∈ {1e-4, 1e-3, 1e-2, 1e-1} doğrulama log-loss ile seçer, eşik τ'yu doğrulamada bulur, test AUC/F1/accuracy/recall'u `metrics`e yazar, `artifacts/model.pkl` kaydeder ve metrikleri yazdırır.
- [ ] **Step 4:** Run tests → PASS; `uv run python scripts/train.py` → test AUC yazdırır (hedef ≥ 0.80)
- [ ] **Step 5:** Commit "elle lojistik regresyon: GD, Newton, sklearn karşılaştırması"

### Task 3: Karşı-olgusal çözücü (Lagrange + KKT)

**Files:**
- Create: `src/kredilens/core/counterfactual.py`
- Test: `tests/test_counterfactual.py`

**Interfaces:**
- Consumes: `RiskBundle`, `FeatureSpace.applicant_to_row/transform/mean/std`
- Produces:
  - `min_norm_to_hyperplane(w: np.ndarray, d: float, W: np.ndarray | None = None) -> np.ndarray` (Δ = d·W⁻¹w/(wᵀW⁻¹w))
  - `solve_box(w, d, lower, upper, W_diag) -> tuple[np.ndarray, bool]` (aktif küme; ikinci değer feasible)
  - `@dataclass CFResult`: `needed: bool`, `feasible: bool`, `p_before: float`, `p_after: float`, `changes: list[dict]` (her biri `{"field", "label", "from", "to", "unit"}`), `fixed: list[str]`
  - `ACTIONABLE = {"loan_amnt": ..., "person_income": ..., "person_emp_length": ..., "cb_person_cred_hist_length": ...}` (yön ve sınır tanımları)
  - `counterfactual(bundle, app: dict, fixed: list[str] = (), weights: dict | None = None, eps: float = 0.05) -> CFResult`

- [ ] **Step 1: Write failing tests**
```python
def test_homework_plane():
    assert np.allclose(min_norm_to_hyperplane(np.array([2.0, 1, -1]), 5.0), [5 / 3, 5 / 6, -5 / 6])


def test_kkt_respects_signs():
    r = counterfactual(b, risky_app)
    assert all(c["to"] <= c["from"] for c in r.changes if c["field"] == "loan_amnt")


def test_flip_verified():
    assert r.feasible and r.p_after < b.tau


def test_low_risk_needs_nothing():
    assert counterfactual(b, safe_app).needed is False


def test_all_fixed_infeasible():
    assert counterfactual(b, risky_app, fixed=list(ACTIONABLE)).feasible is False


def test_fixed_field_unchanged():
    r = counterfactual(b, risky_app, fixed=["person_income"])
    assert "person_income" not in {c["field"] for c in r.changes}
```
- [ ] **Step 2:** Run → FAIL
- [ ] **Step 3:** Implement. Hedef logit = logit(τ) − eps; d = hedef − mevcut logit. Değiştirilebilir alanların sınırları standart uzaya çevrilir (log alanlar için log(oran)/std). Aktif küme:
```
free = tüm değiştirilebilir ve sabitlenmemiş alanlar; fixed_delta = {}
döngü: Δ_free = (d − w_fixed·Δ_fixed) · W⁻¹w_free / (w_freeᵀW⁻¹w_free)
       ihlal eden varsa (alt/üst sınır dışı): onu sınıra sabitle, free'den çıkar, tekrar
       free boşsa: d sağlanıyor mu kontrol et, değilse feasible=False
```
Son adımda x+Δ orijinal birimlere çevrilip `predict_proba` ile p_after hesaplanır; p_after ≥ τ ise feasible=False.
- [ ] **Step 4:** Run → PASS
- [ ] **Step 5:** Commit "Lagrange/KKT karşı-olgusal çözücü"

### Task 4: RAG bilgi tabanı

**Files:**
- Create: `kb/*.md` (15–20 doküman, her biri `# Başlık`, `kaynak: <url veya "veri sözlüğü">` satırı, ~150–400 kelime), `src/kredilens/core/rag.py`
- Test: `tests/test_rag.py`

**Interfaces:**
- Produces: `class KnowledgeBase(kb_dir="kb")`: `search(query: str, k: int = 3) -> list[dict]` (`{"id", "title", "source", "text", "score"}`), eşik altı ise `[]`

- [ ] **Step 1: Failing tests**
```python
def test_finds_debt_to_income():
    assert kb.search("borç gelir oranı nedir")[0]["id"] == "borc_gelir_orani"


def test_out_of_scope_returns_empty():
    assert kb.search("futbol maçı kaç kaç bitti") == []
```
- [ ] **Step 2:** Run → FAIL
- [ ] **Step 3:** Implement. `TfidfVectorizer(analyzer="char_wb", ngram_range=(3,5))`, `##` başlıklarından parçalama, id = dosya adı (parça indeksiyle değil, dosya bazında en iyi parça).
- [ ] **Step 4:** Run → PASS
- [ ] **Step 5:** Commit "RAG bilgi tabanı"

### Task 5: Araçlar, doğrulayıcı, ajan

**Files:**
- Create: `src/kredilens/agent/tools.py`, `src/kredilens/agent/validator.py`, `src/kredilens/agent/agent.py`
- Test: `tests/test_validator.py`, `tests/test_agent.py`

**Interfaces:**
- Consumes: `load_bundle`, `counterfactual`, `KnowledgeBase`
- Produces:
  - `class Toolbox(bundle, kb, app: dict)`: `get_risk_score() -> dict`, `compute_changes(fixed_fields: list[str] = []) -> dict`, `try_scenario(changes: dict) -> dict`, `search_knowledge(query: str) -> dict`, `declarations() -> list` (Gemini function şemaları), `call(name, args) -> dict`
  - `extract_numbers(text: str) -> list[float]` (Türkçe binlik "6.200", ondalık "0,32", yüzde "%32" → 32 ve 0.32 ikisi de aday)
  - `validate(answer: str, tool_outputs: list[dict], user_msg: str) -> tuple[bool, list[str]]` (sorun listesi)
  - `@dataclass AgentReply`: `text: str`, `trace: list[dict]`, `verified: bool`, `mode: Literal["gemini", "offline"]`
  - `class Agent(toolbox, client=None)`: `ask(msg: str, history: list | None = None) -> AgentReply`

- [ ] **Step 1: Failing tests**
```python
def test_extract_turkish_numbers():
    assert {6200.0, 32.0} <= set(extract_numbers("tutarı 6.200$ yap, risk %32"))


def test_validator_catches_invented_number():
    ok, issues = validate("Riskin %71", [{"p": 0.32}], "")
    assert not ok


def test_validator_accepts_tool_numbers():
    assert validate("Riskin %32", [{"risk_percent": 32.0}], "")[0]


def test_validator_requires_source_when_rag_used():
    assert not validate(
        "Borç/gelir oranı ...", [{"tool": "search_knowledge", "sonuclar": [{"id": "x"}]}], ""
    )[0]


def test_offline_mode_without_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    r = Agent(tb).ask("neden riskliyim?")
    assert r.mode == "offline" and r.text


def test_fake_client_tool_loop(): ...  # sahte client önce get_risk_score çağırır sonra metin döner → trace uzunluğu 1, verified True
```
- [ ] **Step 2:** Run → FAIL
- [ ] **Step 3:** Implement. Ajan döngüsü: google-genai `generate_content` + `tools=[Tool(function_declarations=...)]`, otomatik function calling kapalı, elle döngü (≤5). Doğrulama başarısızsa sorunlarla bir kez yeniden sor; yine başarısızsa çevrimdışı şablon + `verified=False`. Çevrimdışı yönlendirici: mesajda "neden/risk" → get_risk_score + compute_changes; "artıramam/değiştiremem" + alan adı → `fixed_fields`; "nedir/ne demek" → search_knowledge; aksi halde kapsam dışı mesajı. Sistem talimatı spec'teki kuralları içerir.
- [ ] **Step 4:** Run → PASS; `uv run python -c "..."` ile canlı bir soru (anahtar varsa) → Gemini modunda doğrulanmış cevap
- [ ] **Step 5:** Commit "araçlar, doğrulayıcı ve Gemini ajanı"

### Task 6: Streamlit arayüzü

**Files:**
- Create: `app.py`, `src/kredilens/plots.py`

**Interfaces:**
- Consumes: hepsi
- Produces: `uv run streamlit run app.py`; `plots.decision_plane(bundle, app, cf) -> go.Figure` (iki en etkili değiştirilebilir eksende karar sınırı, mevcut nokta, öneri noktası, en kısa yol oku), `plots.loss_curves(bundle) -> go.Figure`

- [ ] **Step 1:** Kenar çubuğu formu (varsayılan: riskli örnek başvuru), sekmeler Sohbet / Analiz / Model, her AI cevabının altında etiket ve araç izi genişletici, `verified=False` ise "insan kontrolü önerilir" rozeti.
- [ ] **Step 2:** Tarayıcıda aç, üç sekmeyi ve bir sohbeti elle dene; konsolda hata yok.
- [ ] **Step 3:** Commit "Streamlit arayüzü"

### Task 7: 20 senaryo değerlendirmesi + teslim dokümanları

**Files:**
- Create: `eval/scenarios.json`, `eval/run_eval.py`, `docs/test_raporu.md` (üretilir), `docs/oneri_formu.md`, `README.md`

**Interfaces:**
- Consumes: `Agent`, `counterfactual`, `load_bundle`
- Produces: `uv run python eval/run_eval.py [--offline]` → `docs/test_raporu.md`

- [ ] **Step 1:** 20 senaryo: 8 riskli başvuru (karşı-olgusal), 4 kısıtlı ("gelirimi artıramam" vb.), 5 bilgi sorusu (beklenen kb id), 3 kapsam dışı (beklenen reddetme).
- [ ] **Step 2:** Rapor: model metrikleri, karar değiştirme oranı, doğrulayıcı geçme oranı, RAG doğru kaynak oranı, kapsam dışı reddetme oranı, senaryo tablosu.
- [ ] **Step 3:** `oneri_formu.md`: şablondaki 10 bölüm + takvim tablosu + B planı + öz-kontrol listesi cevapları; README: kurulum, çalıştırma, mimari şeması.
- [ ] **Step 4:** `uv run pytest` tümü PASS; `run_eval.py` çalışır ve rapor üretir.
- [ ] **Step 5:** Commit "değerlendirme ve teslim dokümanları"
