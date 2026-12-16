# İş Bölümü

## Roller (öneri formunun 2. bölümü için)

| Üye | Rol | Bir cümleyle sorumluluk |
|---|---|---|
| **Enes** | ML / Matematiksel Model ve Ajan Akışı | Risk modelini (GD + Newton), Lagrange/KKT karşı-olgusal çözücüyü, Gemini ajanını, doğrulayıcıyı ve testlerini geliştirir. |
| **Doğukan** | Arayüz, Bilgi Tabanı ve Test/Doğrulama | Streamlit arayüzünü, RAG bilgi tabanı dokümanlarını, 20 senaryoluk değerlendirmeyi, öneri formunu ve sunumu hazırlar. |

## Kim hangi dosyalara dokunur (çakışma olmasın)

| Enes | Doğukan | Ortak (önce Enes yazar, sonra ikisi de okur) |
|---|---|---|
| `src/kredilens/core/*` | `app.py` | `src/kredilens/domain.py` (veri tipleri = sözleşme) |
| `src/kredilens/agent/*` | `src/kredilens/plots.py` | `src/kredilens/config.py` |
| `src/kredilens/adapters/*` | `kb/*.md` | `README.md` |
| `src/kredilens/bootstrap.py` | `eval/scenarios.json`, `eval/run_eval.py` | |
| `scripts/train.py`, `tests/*` | `docs/oneri_formu.md`, sunum | |

## Sıra ve bağımlılıklar

Doğukan'ın ilk işleri koda bağlı değil; Enes'in çekirdeği bitince arayüze geçer.

| Saat | Enes | Doğukan |
|---|---|---|
| 0–0,5 | `domain.py` + `config.py` + proje iskeleti → `main` | Kurulum (aşağıda), `docs/mimari.md`'yi oku |
| 0,5–3 | Görev 1–2: veri + model (GD, Newton) | `kb/*.md`: 15–20 kaynaklı doküman |
| 3–5 | Görev 3: counterfactual (Lagrange + KKT) | `eval/scenarios.json` (20 senaryo) + öneri formu taslağı |
| 5–7,5 | Görev 4–5: RAG + ajan + validator + adaptörler | Görev 6: Streamlit (önce `domain.py` tipleriyle sahte veriyle, sonra gerçeğe bağla) |
| 7,5–9 | Entegrasyon, hata düzeltme | Arayüz + `run_eval.py` |
| 9–10 | Değerlendirmeyi çalıştır, rapor | Rapordaki sonuçları öneri formuna işle |
| 10–12 | README, kod temizliği | Sunum, demo provası |

## Doğukan için kurulum

```powershell
git clone https://github.com/Ennes-ai/KrediLens.git
cd KrediLens
copy .env.example .env      # içine kendi GEMINI_API_KEY'ini yaz
uv sync                      # bağımlılıkları kurar (iskelet gelince)
```

Veri: Kaggle "Credit Risk Dataset" (laotse) → `data/credit_risk_dataset.csv`

## Çalışma kuralları

1. `main`'e doğrudan push yok. Her iş kendi dalında: `git switch -c feat/streamlit-ui`
2. Küçük ve sık commit: `feat: risk göstergesi eklendi` (Conventional Commits)
3. İş bitince Pull Request aç, diğeri bakıp onaylasın, sonra birleştir.
4. Başlamadan önce `git pull`, PR açmadan önce `uv run pytest`.
5. `domain.py`'yi değiştirmek gerekirse önce haber ver; ikimizin sözleşmesi o.
6. `.env` ve API anahtarı asla commit edilmez (repo public).

## Doğukan için `kb/` doküman şablonu

```markdown
# Borç/Gelir Oranı
kaynak: https://... (ya da "veri sözlüğü")

## Nedir?
2–4 cümle, sade Türkçe.

## Kredi riskini nasıl etkiler?
2–4 cümle.

## Nasıl iyileştirilir?
2–4 madde.
```

Konu önerileri: borç/gelir oranı, kredi tutarı, kredi geçmişi süresi, geçmiş temerrüt kaydı, çalışma süresi, ev sahipliği durumu, kredi amacı türleri, faiz ve kredi notu (genel), kredi notu nasıl yükselir, tüketici kredisi hakları, cayma hakkı, erken ödeme, modelin sınırları, bu araç ne değildir (banka kararı değil), etik ve veri gizliliği.
