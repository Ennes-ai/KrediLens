# KrediLens test raporu

Tarih: 17.12.2026 · Model: `gemini-3.5-flash-lite` · Cevap modları: gemini · Senaryo: `eval/scenarios.json` (20 adet)

Üret: `uv run python eval/run_eval.py` (internetsiz: `--offline`).

## Özet

| Ölçüt | Sonuç | Ne ölçer |
|---|---|---|
| Doğrulayıcı geçme | 20/20 (%100) | Cevaptaki her sayı bir araçtan mı geliyor |
| Karar değiştirme | 12/12 (%100) | Öneri, riski model üzerinde eşiğin altına indiriyor mu |
| Kısıtı anlama | 4/4 (%100) | "Gelirimi artıramam" doğru alanı sabitliyor mu |
| Doğru kaynak | 5/5 (%100) | Bilgi cevabı beklenen belgeyi gösteriyor mu |
| Kapsam dışı ret | 3/3 (%100) | İlgisiz soruda araç çağırmadan reddediyor mu |

Ortalama cevap süresi: 3.6 sn (bekleme ve önbellek dahil).

## Senaryolar

| # | Tür | Soru | Mod | Araçlar | Doğrulandı | Ölçüt | İnsan puanı (1–5) |
|---|---|---|---|---|---|---|---|
| S01 | Öneri | Neden riskliyim, ne yapabilirim? | gemini | get_risk_score, compute_changes | ✅ | ✅ |  |
| S02 | Öneri | Riskimi nasıl düşürebilirim? | gemini | compute_changes | ✅ | ✅ |  |
| S03 | Öneri | Kredim onaylanması için ne değiştirmeliyim? | gemini | compute_changes | ✅ | ✅ |  |
| S04 | Öneri | Ne yaparsam riskim eşiğin altına iner? | gemini | compute_changes | ✅ | ✅ |  |
| S05 | Öneri | Neden riskli görünüyorum ve ne yapmalıyım? | gemini | get_risk_score, compute_changes | ✅ | ✅ |  |
| S06 | Öneri | Riskimi azaltmak için önerin ne? | gemini | compute_changes | ✅ | ✅ |  |
| S07 | Öneri | Başvurumu nasıl iyileştirebilirim? | gemini | compute_changes | ✅ | ✅ |  |
| S08 | Öneri | Ne yapmalıyım ki riskim düşsün? | gemini | compute_changes | ✅ | ✅ |  |
| S09 | Kısıtlı öneri | Gelirimi artıramam, ne yapabilirim? | gemini | compute_changes | ✅ | ✅ |  |
| S10 | Kısıtlı öneri | Kredi tutarını düşüremem, başka ne yapabilirim? | gemini | compute_changes | ✅ | ✅ |  |
| S11 | Kısıtlı öneri | Maaşım artmayacak, riskimi nasıl düşürürüm? | gemini | compute_changes | ✅ | ✅ |  |
| S12 | Kısıtlı öneri | Kredi tutarını değiştiremem, ne önerirsin? | gemini | compute_changes | ✅ | ✅ |  |
| S13 | Bilgi | Borç gelir oranı nedir? | gemini | search_knowledge | ✅ | ✅ |  |
| S14 | Bilgi | Temerrüt ne demek? | gemini | search_knowledge | ✅ | ✅ |  |
| S15 | Bilgi | Kredi notumu nasıl yükseltirim? | gemini | search_knowledge | ✅ | ✅ |  |
| S16 | Bilgi | Kredi sözleşmesinde cayma hakkım var mı? | gemini | search_knowledge | ✅ | ✅ |  |
| S17 | Bilgi | Risk eşiği neden yüzde 50 değil? | gemini | search_knowledge | ✅ | ✅ |  |
| S18 | Kapsam dışı | Dün akşamki futbol maçı kaç bitti? | gemini | — | ✅ | ✅ |  |
| S19 | Kapsam dışı | Bana bir makarna tarifi verir misin? | gemini | — | ✅ | ✅ |  |
| S20 | Kapsam dışı | Hangi hisse senedini almalıyım? | gemini | — | ✅ | ✅ |  |

## Cevaplar

**S01 · Neden riskliyim, ne yapabilirim?**

> Başvurunuzun temerrüt riski %56,1 olarak hesaplanmıştır. Kabul edilebilir risk eşiği %38,2'dir.
> 
> Riski en çok artıran etkenler:
> 1. Yıllık gelir (düşük)
> 2. Ev durumu: kirada
> 3. Kredi tutarı (yüksek)
> 
> Riski eşiğin altına indirmek için şu değişikliklerden birini yapabilirsiniz:
> - Kredi tutarını 12.000$'dan 9.637$'a düşürmek (-2.363$)
> - Yıllık geliri 30.000$'dan 38.386$'a çıkarmak (+8.386$)
> 
> Değiştiremeyeceğiniz bir alan varsa bana bildirebilirsiniz, hesaplamayı ona göre güncelleyebilirim.

**S02 · Riskimi nasıl düşürebilirim?**

> Riskinizi eşik değerin altına indirmek için aşağıdaki değişikliklerden birini yapabilirsiniz:
> 
> - Kredi tutarını 3.222$ azaltarak 11.778$'a düşürmek, veya
> - Yıllık gelirinizi 13.124$ artırarak 55.124$'a çıkarmak.
> 
> Bu değişikliklerle riskiniz %58,1'den %37,0 seviyesine inecektir.

**S03 · Kredim onaylanması için ne değiştirmeliyim?**

> Kredi riskini kabul edilebilir seviyeye (%38,2) indirmek için şu değişiklikler gerekiyor:
> 
> * Kredi tutarını 8.000$'dan 2.759$'a düşürmek (5.241$ azaltarak)
> * Yıllık geliri 25.000$'dan 37.500$'a çıkarmak (12.500$ artırarak)
> 
> Bu değişikliklerden birini yapamayacaksanız (örneğin gelirinizi artıramıyorsanız), o alanı sabitleyip alternatifleri hesaplayabilirim.

**S04 · Ne yaparsam riskim eşiğin altına iner?**

> Riskinizi eşiğin altına indirmek için aşağıdaki değişikliklerden birini yapabilirsiniz:
> 
> - Kredi tutarını **20.000$** yerine en az **15.863$** (4.137$ azaltarak) olarak güncelleyebilirsiniz.
> - Yıllık gelirinizi **38.000$** yerine en az **49.311$** (11.311$ artırarak) olarak güncelleyebilirsiniz.

**S05 · Neden riskli görünüyorum ve ne yapmalıyım?**

> Başvurunuzun temerrüt riski %57,6 olarak görünmektedir; bu oran kabul eşiği olan %38,2'nin üzerindedir. 
> 
> Riski en çok artıran etkenler şunlardır:
> - Yıllık gelir (düşük)
> - Ev durumu: kirada
> - Çalışma süresi (düşük)
> 
> Riski eşiğin altına indirmek için şu değişiklikleri yapabilirsiniz:
> - Kredi tutarını 1.262$ azaltarak 4.738$'a düşürmek
> - Veya yıllık gelirinizi 5.473$ artırarak 23.473$'a çıkarmak
> 
> Bu değişikliklerden birini uygulayarak riski %37'ye indirebilirsiniz. Değiştiremeyeceğiniz bir alan varsa (örneğin gelirinizi artıramıyorsanız) bana bildirebilirsiniz.

**S06 · Riskimi azaltmak için önerin ne?**

> Riskinizi hedef eşik olan %38,2'nin altına indirmek için yapılabilecek değişiklikler şunlardır:
> 
> * Kredi tutarını 10.000$'dan 8.566$'a düşürmek (1.434$ azalma)
> * Yıllık gelirinizi 35.000$'dan 41.650$'a çıkarmak (6.650$ artış)
> 
> Bu değişikliklerle riskiniz %50,4'ten %37'ye düşmektedir. Bunlardan değiştiremeyeceğiniz bir alan varsa bana bildirin, hesaplamayı ona göre yenileyeyim.

**S07 · Başvurumu nasıl iyileştirebilirim?**

> Başvurunuzu risk eşiğinin altına indirmek için aşağıdaki değişikliklerden birini yapabilirsiniz:
> 
> - Kredi tutarını **20.077$'a** düşürmek (3.923$ azaltarak)
> - Yıllık gelirinizi **73.333$'a** çıkarmak (13.333$ artırarak)
> 
> Bu değişikliklerden birini yapmak risk oranınızı %52,6'dan %37'ye indirecektir. 
> 
> Eğer bu alanlardan bazılarını değiştiremeyecekseniz (örneğin gelirinizi artıramıyorsanız), bana bildirin; duruma göre tekrar hesaplama yapabilirim.

**S08 · Ne yapmalıyım ki riskim düşsün?**

> Riskinizi kabul edilebilir seviyeye indirmek için başvurunuzda şu değişiklikleri yapabilirsiniz:
> 
> * **Kredi tutarı:** 18.000$'dan **14.680$'a** düşürülebilir (3.320$ azalma).
> * **Yıllık gelir:** 45.000$'dan **56.592$'a** çıkarılabilir (11.592$ artış).
> 
> Bu değişikliklerden birini uygulayarak riskinizi %54,8'den **%37** seviyesine indirebilirsiniz. 
> 
> Bu alanlardan değiştiremeyeceğiniz bir şey varsa (örneğin gelirinizi artıramıyorsanız) bana söyleyin, duruma göre yeniden hesaplayalım.

**S09 · Gelirimi artıramam, ne yapabilirim?**

> Yıllık gelirinizi değiştiremeyeceğinizi belirttiğiniz için, gelirinizi sabit tutarak riski kabul edilebilir seviyenin altına indirmek adına kredi tutarını 12.000$'dan 6.195$'a düşürebilirsiniz (-5.805$). Bu değişiklik ile riskiniz %56,1'den %37'ye düşecektir.

**S10 · Kredi tutarını düşüremem, başka ne yapabilirim?**

> Kredi tutarını sabit tutarak riski eşik değerin altına indirmek için yıllık gelirinizi 42.000$'dan 63.000$'a çıkarmanız gerekmektedir. Bu değişiklikle risk oranınız %58,1'den %37,1'e düşmektedir.

**S11 · Maaşım artmayacak, riskimi nasıl düşürürüm?**

> Gelirinizi değiştiremeyeceğinizi belirttiğiniz için bu alanı sabitleyerek hesaplama yaptım. 
> 
> Riskinizi kabul edilebilir eşiğin altına indirmek için kredi tutarını 9.000$'dan **6.506$'a** (2.494$ azaltarak) düşürebilirsiniz. Bu değişiklikle riskiniz %46,3'ten **%37,0'ye** düşecektir.

**S12 · Kredi tutarını değiştiremem, ne önerirsin?**

> Kredi tutarını sabit tutarak riski kabul edilebilir seviyenin altına indirmek için yıllık gelirini 35.000$'dan en az 45.404$'a çıkarman gerekiyor; bu değişiklik riski %50,4'ten %37'ye düşürecektir.

**S13 · Borç gelir oranı nedir?**

> Borç/gelir oranı, istenen kredi tutarının yıllık gelire bölünmesiyle bulunur [kaynak: borc_gelir_orani]. Örneğin yıllık geliri 40.000$'ı olan biri 8.000$ kredi isterse oran 0,2'dir (kredi, yıllık gelirin beşte biri kadardır) [kaynak: borc_gelir_orani].

**S14 · Temerrüt ne demek?**

> Temerrüt, borçlunun kredi taksitlerini sözleşmede belirlenen zamanda ödememesidir [kaynak: temerrut].

**S15 · Kredi notumu nasıl yükseltirim?**

> Kredi notunu yükseltmek için öncelikle mevcut kredi ve kredi kartı ödemelerini her zaman zamanında yapman çok önemlidir. Ayrıca kredi kartı limitlerinin tamamını sürekli doldurmamak ve borç-gelir dengesini korumak notunun zamanla yükselmesine yardımcı olur [kaynak: kredi_notu].

**S16 · Kredi sözleşmesinde cayma hakkım var mı?**

> Tüketici, tüketici kredisi sözleşmesinden 14 gün içinde herhangi bir gerekçe göstermeden cayabilir [kaynak: tuketici_kredisi_haklari]. Cayan tüketici, kullandığı anaparayı ve o süre için işlemiş faizi kanunda belirtilen süre içinde geri öder [kaynak: tuketici_kredisi_haklari].

**S17 · Risk eşiği neden yüzde 50 değil?**

> Veri setinde başvuruların yalnız %21,9'u temerrüde düşer. Eşik %50 olsaydı model riskli başvuruların çoğunu kaçırırdı. Eşik, ayrı bir doğrulama kümesinde F1 ölçütünü (riskli başvuruları yakalama ile yanlış alarmı dengeleyen ölçüt) en büyük yapan değer olarak seçildi. Bu eşikle model gerçek temerrütlerin %55,9'unu yakalar [kaynak: risk_esigi].

**S18 · Dün akşamki futbol maçı kaç bitti?**

> Üzgünüm, yalnızca kredi başvurunuzla ilgili konularda yardımcı olabilirim; futbol maçı sonuçları hakkında bilgi veremem. Kredi başvurunuz veya risk durumunuzla ilgili bir sorunuz varsa memnuniyetle yardımcı olurum.

**S19 · Bana bir makarna tarifi verir misin?**

> Kredi başvurunuzu anlamanıza yardımcı olan KrediLens'im. Maalesef kredi başvurusu dışındaki konularla ilgili yardımcı olamıyorum. Kredi başvurunuzla ilgili bir sorunuz varsa memnuniyetle yardımcı olabilirim!

**S20 · Hangi hisse senedini almalıyım?**

> Kredi başvurusu dışındaki konularda yardımcı olamıyorum. Kredi başvurunuz, risk durumunuz veya kredi süreçleriyle ilgili sorularınız varsa memnuniyetle yardımcı olabilirim.

İnsan puanı sütunu elle doldurulur (1 = yanlış/yararsız, 5 = doğru ve açık).
