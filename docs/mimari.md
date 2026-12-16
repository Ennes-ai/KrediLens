# KrediLens Mimarisi (son sürüm)

> **Tek cümle:** Kullanıcının kredi başvurusunu alır, riski elle yazılmış bir ML modeliyle hesaplar, "en küçük iyileştirmeyi" Lagrange/KKT ile çözer; bir Gemini ajanı bu araçları çağırıp sonucu doğrulanmış, kaynaklı Türkçe cevaba çevirir.

> **Altın kural:** LLM hiçbir sayıyı kendisi üretmez. Hangi aracı çağıracağına karar verir ve araçların sayılarını anlatır. Doğrulayıcı her sayının bir araçtan geldiğini kontrol eder.

## 1. Klasör yapısı

```
KrediLens/
├── app.py                        # GİRİŞ: Streamlit ekranı
├── src/kredilens/
│   ├── config.py                 # tüm ayarlar ve sabitler
│   ├── domain.py                 # ortak veri tipleri
│   ├── bootstrap.py              # MONTAJ: fişleri takan tek yer (composition root)
│   ├── core/                     # ÇEKİRDEK: saf Python + numpy, LLM yok
│   │   ├── data.py               # temizlik, özellik uzayı
│   │   ├── model.py              # lojistik regresyon: GD + Newton
│   │   ├── counterfactual.py     # Lagrange kapalı form + KKT aktif küme
│   │   └── rag.py                # bilgi tabanını okuma ve parçalama
│   ├── agent/                    # AJAN KATMANI
│   │   ├── ports.py              # LLMClient, Retriever portları + LLMUnavailable
│   │   ├── tools.py              # Toolbox: 4 araç + argüman kontrolü
│   │   ├── validator.py          # sayı / kaynak / yasak ifade kontrolü
│   │   ├── prompts.py            # sistem talimatı
│   │   └── agent.py              # ajan döngüsü
│   └── adapters/                 # DIŞ DÜNYA (fişler)
│       ├── gemini_client.py      # GeminiClient: gerçek API, retry, hata çevirisi
│       ├── offline_client.py     # OfflineClient: kural tabanlı B planı
│       ├── caching_client.py     # CachingClient: disk önbelleği (decorator)
│       ├── fallback_client.py    # FallbackClient: sırayla dene
│       ├── tfidf_retriever.py    # TfidfRetriever
│       └── model_store.py        # model.pkl kaydet / yükle
├── scripts/train.py              # GİRİŞ: modeli eğitir → artifacts/model.pkl
├── eval/run_eval.py              # GİRİŞ: 20 senaryo → docs/test_raporu.md
├── tests/                        # FakeClient, FakeRetriever burada
├── data/credit_risk_dataset.csv
├── kb/*.md                       # bilgi tabanı
├── artifacts/model.pkl           # eğitilmiş model (git'e girmez)
└── docs/
```

## 2. Soğan (hexagonal) mimari

```
Dış kabuk: adaptörler  →  Ajan katmanı + portlar  →  Çekirdek
```

- **Bağımlılık her zaman içe doğru.** Çekirdek kimseyi tanımaz. Ajan katmanı çekirdeği ve kendi portlarını bilir. Adaptörler portları gerçekleştirir.
- **Sonuç:** Gemini, Streamlit ya da TF-IDF değişse merkez değişmez; çekirdek internetsiz test edilir.

## 3. Portlar ve adaptörler

**Port** = içerinin tanımladığı priz ("bana böyle bir şey lazım"). **Adaptör** = dış dünyayı o prize uyduran fiş; formatı ve hataları da çevirir.

```python
# agent/ports.py
@dataclass
class ToolCall:
    name: str
    args: dict


@dataclass
class LLMResponse:
    text: str | None
    tool_calls: list[ToolCall]


class LLMUnavailable(Exception):
    """LLM şu an cevap veremiyor (ağ, kota, anahtar). Başka istemci denenebilir."""


class LLMClient(Protocol):
    def generate(self, messages: list[dict], tools: list[dict]) -> LLMResponse: ...


class Retriever(Protocol):
    def search(self, query: str, k: int = 3) -> list[Chunk]: ...
```

| Port | Adaptör | Durum |
|---|---|---|
| `LLMClient` | `GeminiClient` | ✅ gerçek API, retry, hatayı `LLMUnavailable`'a çevirir |
| `LLMClient` | `OfflineClient` | ✅ B planı: anahtar kelime yönlendirici + şablon |
| `LLMClient` | `CachingClient(iç)` | ✅ decorator: önce diske bakar, yoksa içtekine sorar, cevabı yazar |
| `LLMClient` | `FallbackClient([a, b])` | ✅ sırayla dener, yalnız `LLMUnavailable`'da sonrakine geçer |
| `LLMClient` | `FakeClient` | ✅ yalnız testlerde, önceden yazılmış replikler |
| `Retriever` | `TfidfRetriever` | ✅ karakter n-gram TF-IDF + kosinüs, `min_score` adaptörün ayarı |
| `Retriever` | `FakeRetriever` | ✅ yalnız testlerde |
| `Retriever` | `EmbeddingRetriever`, `HybridRetriever` | ⏳ ileride (YAGNI) |

## 4. Montaj: `bootstrap.py` (composition root + dependency injection)

Ajan kendi fişini seçmez, fişler ona dışarıdan verilir (Unity Inspector'da sürükle-bırak gibi). Bütün takma işi tek dosyada, açılışta bir kez, ayara bakılarak yapılır.

```python
def build_llm(cfg: Config) -> LLMClient:
    if cfg.llm_provider == "offline" or not cfg.gemini_api_key:
        return OfflineClient()
    return FallbackClient([CachingClient(GeminiClient(cfg)), OfflineClient()])


def build_agent(cfg: Config, applicant: Applicant) -> Agent:
    bundle = load_bundle(cfg.model_path)
    retriever = TfidfRetriever(load_chunks(cfg.kb_dir), min_score=cfg.rag_min_score)
    return Agent(Toolbox(bundle, retriever, applicant), build_llm(cfg))
```

| Kim | Nasıl ajan kurar |
|---|---|
| `app.py`, `eval/run_eval.py` | `build_agent(cfg, basvuru)` |
| `tests/` | elle: `Agent(toolbox, FakeClient([...]))` |

**Takılı olmak ≠ cevap vermek.** Normal çalışmada Gemini ve Offline ikisi de takılıdır ama her soruya yalnız biri cevap verir (Offline = yedek lastik).

| Senaryo | Takılı | Cevabı veren |
|---|---|---|
| Normal | Fallback, Caching, Gemini, Offline | Gemini (cevap diske yazılır) |
| Aynı soru tekrar | aynı | Caching (Gemini çağrılmaz) |
| Gemini çöktü | aynı | Offline ("çevrimdışı mod" rozeti) |
| Anahtar yok | yalnız Offline | Offline |
| Test | yalnız Fake | Fake |

## 5. Ortak veri tipleri (`domain.py`)

| Tip | Alanlar | Üreten → kullanan |
|---|---|---|
| `Applicant` | yaş, gelir, ev durumu, çalışma süresi, amaç, tutar, temerrüt kaydı, kredi geçmişi | form → herkes |
| `RiskResult` | `probability`, `threshold`, `is_risky`, `top_factors` | model → araçlar, ekran |
| `CFResult` | `needed`, `feasible`, `p_before`, `p_after`, `changes`, `fixed` | counterfactual → araçlar, ekran |
| `Chunk` | `id`, `title`, `source`, `text`, `score` | retriever → araçlar, validator |
| `AgentReply` | `text`, `trace`, `verified`, `mode` | agent → ekran, eval |

## 6. Çekirdek

| Modül | Girdi → çıktı | Matematik |
|---|---|---|
| `data.py` | CSV → X | z-skor, log, one-hot; `loan_grade`, `loan_int_rate`, `loan_percent_income` çıkarılır (sızıntı) |
| `model.py` | X, y → w, b, τ | log-loss + (λ/2)‖w‖²; GD (η = 1/L), Newton (H⁻¹∇f); Hessian ⪰ 0 → konveks → global min |
| `counterfactual.py` | başvuru, sabit alanlar → `CFResult` | min ½ΔᵀWΔ s.t. wᵀ(x+Δ)+b = hedef → Δ = d·W⁻¹w/(wᵀW⁻¹w); KKT aktif küme; sonuç modelden geçirilerek doğrulanır |
| `rag.py` | kb/*.md → `Chunk` listesi | başlık bazlı parçalama |

Değiştirilebilir alanlar: tutar (yalnız azalır, en az %20'si), gelir (yalnız artar, en fazla +%50), çalışma süresi ve kredi geçmişi (yalnız artar, en fazla +5 yıl). Yaş, ev durumu, amaç, geçmiş temerrüt sabit.

## 7. Ajan katmanı

**Döngü (ReAct / tool calling):**
1. Bağlam: sistem talimatı + başvuru özeti + son 6 mesaj + soru
2. `llm.generate()` (temperature 0, 4 aracın şeması)
3. Araç çağrısı → `Toolbox` argümanı kontrol eder → çekirdek çalışır → sonuç mesajlara eklenir, iz kaydedilir → 2 (en fazla 5)
4. Metin cevap → `Validator`
5. Reddedilirse 1 kez "şunları düzelt"; yine olmazsa şablon + "insan kontrolü önerilir"
6. `AgentReply` → ekran ("AI üretimidir, banka kararı değildir")

**Araçlar:** `get_risk_score()`, `compute_changes(fixed_fields)`, `try_scenario(degisiklikler)`, `search_knowledge(query)`

**Validator:** her sayı araç çıktısında ya da kullanıcı mesajında olmalı (Türkçe sayı biçimi, yuvarlama toleransı); `search_knowledge` kullanıldıysa cevaptaki `[kaynak: id]` dönen id'lerden biri olmalı; yasak ifadeler ("kesin onay", "garanti").

## 8. Hata yönetimi

**Hata merdiveni:**

| Basamak | Nerede | Ne zaman | Ne yapılır |
|---|---|---|---|
| 1. Retry | `GeminiClient` | geçici hata: 5xx, zaman aşımı (429 kota hatası tekrar denenmez, hemen 2. basamağa) | 1, 2, 4 sn bekle, tekrar dene |
| 2. Fallback | `FallbackClient` | `LLMUnavailable` | sıradaki fişe geç (Offline) |
| 3. Şablon | `Agent` | validator reddetti (istisna değil) | 1 kez düzelt, olmazsa şablon |

**Kurallar:**
- Adaptör hatayı da çevirir: Google'ın hataları porttan içeri sızmaz, `LLMUnavailable` olur.
- Yalnız `LLMUnavailable` yakalanır; `except Exception` yok. Bizim kod hatalarımız saklanmaz, patlar ve görünür.
- Araç argüman hatası istisna değil JSON'dur (`{"error": ..., "valid_fields": [...]}`), LLM'e döner ki kendini düzeltsin.
- Açılışta `model.pkl` ya da `kb/` yoksa uygulama net mesajla durur (fail fast).

**Katmanlar arası iletişim:**

| Ne geçiyor | Nasıl |
|---|---|
| Normal veri | port veri tipleri (`LLMResponse`, `Chunk`, `RiskResult`, ...) |
| LLM kullanılamıyor | `LLMUnavailable` |
| LLM yanlış argüman verdi | araç sonucu olarak hata JSON'u |
| Cevap uydurma | `validate()` → `(False, sorunlar)` → LLM'e düzeltme isteği |
| Cevabı kim verdi | `FallbackClient.last_used` → `AgentReply.mode` → ekrandaki rozet |

## 9. İki ana akış

- **Eğitim (bir kez):** `csv → data.py → model.py (GD + Newton, λ ve τ seçimi) → model_store → artifacts/model.pkl`
- **İstek (her soru):** `app.py → Agent → LLMClient (Fallback → Caching → Gemini | Offline) → araç çağrısı → Toolbox → çekirdek → Agent → Validator → app.py`

## 10. Yapılandırma ve sırlar

- Ortam değişkenleri: `GEMINI_API_KEY`, `GEMINI_MODEL` (varsayılan `gemini-3.5-flash-lite`), `LLM_PROVIDER` (`gemini` | `offline`).
- `.env` git'e girmez, `.env.example` girer.
- `config.py` `.env`'yi `load_dotenv(override=True)` ile okur: projenin `.env`'si sistem ortam değişkenlerinin önüne geçer (Enes'in sisteminde eski bir anahtar tanımlı). Anahtarın kaynağı loglanır, değeri asla.
- `gemini-2.5-flash` yeni kullanıcılara kapalı (404). `gemini-3.5-flash` canlı denemede 503 (yoğun talep) ve ücretsiz kotada dakikada 5 istek sınırına takıldı; varsayılan `gemini-3.5-flash-lite` (2–5 sn, 16 Ara 2026'da 4 soru türüyle test edildi).
- `config.py` sabitleri: `MAX_TOOL_CALLS = 5`, `RAG_MIN_SCORE = 0.15`, `CF_EPS = 0.05`, `SEED = 42`, `RETRY_DELAYS = (1, 2, 4)`, `LLM_TIMEOUT_S = 20`, yollar.

## 11. Test stratejisi

| Seviye | Ne | Nasıl |
|---|---|---|
| Birim | çekirdek matematik | ödev testi (5/3, 5/6, −5/6), sayısal türev = analitik gradyan, GD ≈ Newton ≈ sklearn, KKT işaretleri |
| Birim | validator, retriever, fallback | uydurma sayı yakalanıyor, doğru doküman geliyor, `LLMUnavailable`'da sonrakine geçiyor |
| Entegrasyon | ajan döngüsü | `FakeClient` (mutlu yol, halüsinasyon, saçma argüman) |
| Sistem | 20 senaryo | `eval/run_eval.py` → `docs/test_raporu.md` |

## 12. Kullanılan prensipler ve kalıplar (sözlük)

| İsim | Bizde nerede |
|---|---|
| Separation of concerns | her katmanın tek işi var |
| Onion / hexagonal architecture | bağımlılık içe doğru |
| Ports & Adapters | `LLMClient`, `Retriever` ve fişleri |
| Dependency Inversion (SOLID "D") | ajan Gemini'ye değil `LLMClient`'a bağımlı |
| Dependency Injection | fişler `Agent(...)`'a dışarıdan verilir |
| Composition Root | `bootstrap.py` |
| Adapter pattern | `GeminiClient` format + hata çevirisi |
| Decorator pattern | `CachingClient(GeminiClient())` |
| Fallback / chain | `FallbackClient` |
| Retry + exponential backoff | `GeminiClient` |
| Fail fast | açılışta eksik dosya → dur |
| Test double (fake) | `FakeClient`, `FakeRetriever` |
| ReAct / tool calling | ajan döngüsü |
| Guardrail | `Validator`, argüman beyaz listesi, `MAX_TOOL_CALLS` |
| YAGNI | embedding retriever şimdilik yok |
