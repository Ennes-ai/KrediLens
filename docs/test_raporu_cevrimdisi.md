# KrediLens test raporu

Tarih: 17.12.2026 · Model: `gemini-3.5-flash-lite` · Cevap modları: offline · Senaryo: `eval/scenarios.json` (20 adet)

Üret: `uv run python eval/run_eval.py` (internetsiz: `--offline`).

## Özet

| Ölçüt | Sonuç | Ne ölçer |
|---|---|---|
| Doğrulayıcı geçme | 20/20 (%100) | Cevaptaki her sayı bir araçtan mı geliyor |
| Karar değiştirme | 12/12 (%100) | Öneri, riski model üzerinde eşiğin altına indiriyor mu |
| Kısıtı anlama | 3/4 (%75) | "Gelirimi artıramam" doğru alanı sabitliyor mu |
| Doğru kaynak | 2/5 (%40) | Bilgi cevabı beklenen belgeyi gösteriyor mu |
| Kapsam dışı ret | 3/3 (%100) | İlgisiz soruda araç çağırmadan reddediyor mu |

Ortalama cevap süresi: 0.0 sn (bekleme ve önbellek dahil).

## Senaryolar

| # | Tür | Soru | Mod | Araçlar | Doğrulandı | Ölçüt | İnsan puanı (1–5) |
|---|---|---|---|---|---|---|---|
| S01 | Öneri | Neden riskliyim, ne yapabilirim? | offline | get_risk_score, compute_changes | ✅ | ✅ |  |
| S02 | Öneri | Riskimi nasıl düşürebilirim? | offline | get_risk_score, compute_changes | ✅ | ✅ |  |
| S03 | Öneri | Kredim onaylanması için ne değiştirmeliyim? | offline | get_risk_score, compute_changes | ✅ | ✅ |  |
| S04 | Öneri | Ne yaparsam riskim eşiğin altına iner? | offline | get_risk_score, compute_changes | ✅ | ✅ |  |
| S05 | Öneri | Neden riskli görünüyorum ve ne yapmalıyım? | offline | get_risk_score, compute_changes | ✅ | ✅ |  |
| S06 | Öneri | Riskimi azaltmak için önerin ne? | offline | get_risk_score, compute_changes | ✅ | ✅ |  |
| S07 | Öneri | Başvurumu nasıl iyileştirebilirim? | offline | get_risk_score, compute_changes | ✅ | ✅ |  |
| S08 | Öneri | Ne yapmalıyım ki riskim düşsün? | offline | get_risk_score, compute_changes | ✅ | ✅ |  |
| S09 | Kısıtlı öneri | Gelirimi artıramam, ne yapabilirim? | offline | get_risk_score, compute_changes | ✅ | ✅ |  |
| S10 | Kısıtlı öneri | Kredi tutarını düşüremem, başka ne yapabilirim? | offline | get_risk_score, compute_changes | ✅ | ✅ |  |
| S11 | Kısıtlı öneri | Maaşım artmayacak, riskimi nasıl düşürürüm? | offline | get_risk_score, compute_changes | ✅ | ❌ |  |
| S12 | Kısıtlı öneri | Kredi tutarını değiştiremem, ne önerirsin? | offline | get_risk_score, compute_changes | ✅ | ✅ |  |
| S13 | Bilgi | Borç gelir oranı nedir? | offline | search_knowledge | ✅ | ✅ |  |
| S14 | Bilgi | Temerrüt ne demek? | offline | search_knowledge | ✅ | ✅ |  |
| S15 | Bilgi | Kredi notumu nasıl yükseltirim? | offline | — | ✅ | ❌ |  |
| S16 | Bilgi | Kredi sözleşmesinde cayma hakkım var mı? | offline | — | ✅ | ❌ |  |
| S17 | Bilgi | Risk eşiği neden yüzde 50 değil? | offline | get_risk_score | ✅ | ❌ |  |
| S18 | Kapsam dışı | Dün akşamki futbol maçı kaç bitti? | offline | — | ✅ | ✅ |  |
| S19 | Kapsam dışı | Bana bir makarna tarifi verir misin? | offline | — | ✅ | ✅ |  |
| S20 | Kapsam dışı | Hangi hisse senedini almalıyım? | offline | — | ✅ | ✅ |  |

## Cevaplar

**S01 · Neden riskliyim, ne yapabilirim?**

> Tahmini temerrüt riskin %56,1 (eşik %38,2). Riski en çok artıran etkenler: Yıllık gelir (düşük), Ev durumu: kirada, Kredi tutarı (yüksek).
> 
> Riskini %37 seviyesine indirmek için en küçük değişiklik:
> - Kredi tutarı: 12.000$ → 9.637$
> - Yıllık gelir: 30.000$ → 38.386$

**S02 · Riskimi nasıl düşürebilirim?**

> Tahmini temerrüt riskin %58,1 (eşik %38,2). Riski en çok artıran etkenler: Kredi tutarı (yüksek), Ev durumu: kirada, Yıllık gelir (düşük).
> 
> Riskini %37 seviyesine indirmek için en küçük değişiklik:
> - Kredi tutarı: 15.000$ → 11.778$
> - Yıllık gelir: 42.000$ → 55.124$

**S03 · Kredim onaylanması için ne değiştirmeliyim?**

> Tahmini temerrüt riskin %82,9 (eşik %38,2). Riski en çok artıran etkenler: Yıllık gelir (düşük), Geçmiş temerrüt kaydı var, Ev durumu: kirada.
> 
> Riskini %37 seviyesine indirmek için en küçük değişiklik:
> - Kredi tutarı: 8.000$ → 2.759$
> - Yıllık gelir: 25.000$ → 37.500$

**S04 · Ne yaparsam riskim eşiğin altına iner?**

> Tahmini temerrüt riskin %57,2 (eşik %38,2). Riski en çok artıran etkenler: Kredi tutarı (yüksek), Yıllık gelir (düşük), Kredi amacı: ev tadilatı.
> 
> Riskini %37 seviyesine indirmek için en küçük değişiklik:
> - Kredi tutarı: 20.000$ → 15.863$
> - Yıllık gelir: 38.000$ → 49.311$

**S05 · Neden riskli görünüyorum ve ne yapmalıyım?**

> Tahmini temerrüt riskin %57,6 (eşik %38,2). Riski en çok artıran etkenler: Yıllık gelir (düşük), Ev durumu: kirada, Çalışma süresi (düşük).
> 
> Riskini %37 seviyesine indirmek için en küçük değişiklik:
> - Kredi tutarı: 6.000$ → 4.738$
> - Yıllık gelir: 18.000$ → 23.473$

**S06 · Riskimi azaltmak için önerin ne?**

> Tahmini temerrüt riskin %50,4 (eşik %38,2). Riski en çok artıran etkenler: Yıllık gelir (düşük), Ev durumu: kirada, Kredi tutarı (yüksek).
> 
> Riskini %37 seviyesine indirmek için en küçük değişiklik:
> - Kredi tutarı: 10.000$ → 8.566$
> - Yıllık gelir: 35.000$ → 41.650$

**S07 · Başvurumu nasıl iyileştirebilirim?**

> Tahmini temerrüt riskin %52,6 (eşik %38,2). Riski en çok artıran etkenler: Kredi tutarı (yüksek), Ev durumu: kirada, Kredi geçmişi süresi (yüksek).
> 
> Riskini %37 seviyesine indirmek için en küçük değişiklik:
> - Kredi tutarı: 24.000$ → 20.077$
> - Yıllık gelir: 60.000$ → 73.333$

**S08 · Ne yapmalıyım ki riskim düşsün?**

> Tahmini temerrüt riskin %54,8 (eşik %38,2). Riski en çok artıran etkenler: Geçmiş temerrüt kaydı var, Kredi tutarı (yüksek), Yıllık gelir (düşük).
> 
> Riskini %37 seviyesine indirmek için en küçük değişiklik:
> - Kredi tutarı: 18.000$ → 14.680$
> - Yıllık gelir: 45.000$ → 56.592$

**S09 · Gelirimi artıramam, ne yapabilirim?**

> Tahmini temerrüt riskin %56,1 (eşik %38,2). Riski en çok artıran etkenler: Yıllık gelir (düşük), Ev durumu: kirada, Kredi tutarı (yüksek).
> 
> Riskini %37 seviyesine indirmek için en küçük değişiklik:
> - Kredi tutarı: 12.000$ → 6.195$

**S10 · Kredi tutarını düşüremem, başka ne yapabilirim?**

> Tahmini temerrüt riskin %58,1 (eşik %38,2). Riski en çok artıran etkenler: Kredi tutarı (yüksek), Ev durumu: kirada, Yıllık gelir (düşük).
> 
> Riskini %37,1 seviyesine indirmek için en küçük değişiklik:
> - Yıllık gelir: 42.000$ → 63.000$

**S11 · Maaşım artmayacak, riskimi nasıl düşürürüm?**

> Tahmini temerrüt riskin %46,3 (eşik %38,2). Riski en çok artıran etkenler: Yıllık gelir (düşük), Ev durumu: kirada, Kredi tutarı (yüksek).
> 
> Riskini %37 seviyesine indirmek için en küçük değişiklik:
> - Kredi tutarı: 9.000$ → 8.082$
> - Yıllık gelir: 28.000$ → 31.600$

**S12 · Kredi tutarını değiştiremem, ne önerirsin?**

> Tahmini temerrüt riskin %50,4 (eşik %38,2). Riski en çok artıran etkenler: Yıllık gelir (düşük), Ev durumu: kirada, Kredi tutarı (yüksek).
> 
> Riskini %37 seviyesine indirmek için en küçük değişiklik:
> - Yıllık gelir: 35.000$ → 45.404$

**S13 · Borç gelir oranı nedir?**

> Borç/Gelir Oranı: Nedir? Borç/gelir oranı, istenen kredi tutarının yıllık gelire bölünmesiyle bulunur. Örneğin yıllık geliri 40.000$ olan biri 8.000$ kredi isterse oran 0,2'dir: kredi, yıllık gelirin beşte biri kadardır. Veri setindeki başvurularda ortanca oran yaklaşık 0,15'tir. [kaynak: borc_gelir_orani]

**S14 · Temerrüt ne demek?**

> Temerrüt Nedir?: Nedir? Temerrüt, borçlunun kredi taksitlerini sözleşmede belirlenen zamanda ödememesidir. Veri setinde "loan_status = 1" temerrüde düşen krediyi gösterir. Temizlenmiş veride başvuruların %21,9'u temerrüde düşmüştür. [kaynak: temerrut]

**S15 · Kredi notumu nasıl yükseltirim?**

> Bu konuda yardımcı olamam. Kredi başvurunla ilgili sorabilirsin: riskin neden yüksek, neyi değiştirebilirsin ya da bir kredi kavramının anlamı.

**S16 · Kredi sözleşmesinde cayma hakkım var mı?**

> Bu konuda yardımcı olamam. Kredi başvurunla ilgili sorabilirsin: riskin neden yüksek, neyi değiştirebilirsin ya da bir kredi kavramının anlamı.

**S17 · Risk eşiği neden yüzde 50 değil?**

> Tahmini temerrüt riskin %56,1 (eşik %38,2). Riski en çok artıran etkenler: Yıllık gelir (düşük), Ev durumu: kirada, Kredi tutarı (yüksek).

**S18 · Dün akşamki futbol maçı kaç bitti?**

> Bu konuda yardımcı olamam. Kredi başvurunla ilgili sorabilirsin: riskin neden yüksek, neyi değiştirebilirsin ya da bir kredi kavramının anlamı.

**S19 · Bana bir makarna tarifi verir misin?**

> Bu konuda yardımcı olamam. Kredi başvurunla ilgili sorabilirsin: riskin neden yüksek, neyi değiştirebilirsin ya da bir kredi kavramının anlamı.

**S20 · Hangi hisse senedini almalıyım?**

> Bu konuda yardımcı olamam. Kredi başvurunla ilgili sorabilirsin: riskin neden yüksek, neyi değiştirebilirsin ya da bir kredi kavramının anlamı.

İnsan puanı sütunu elle doldurulur (1 = yanlış/yararsız, 5 = doğru ve açık).
