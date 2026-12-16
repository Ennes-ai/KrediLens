# Risk Eşiği
kaynak: KrediLens model raporu (scripts/train.py, test kümesi 4.858 başvuru)

## Nedir?
Eşik, bir başvurunun "riskli" sayıldığı olasılık sınırıdır. KrediLens'te eşik %38,2'dir: tahmini temerrüt olasılığı bunun üstündeyse başvuru riskli görünür.

## Neden %50 değil?
Veri setinde başvuruların yalnız %21,9'u temerrüde düşer. Eşik %50 olsaydı model riskli başvuruların çoğunu kaçırırdı. Eşik, ayrı bir doğrulama kümesinde F1 ölçütünü (riskli başvuruları yakalama ile yanlış alarmı dengeleyen ölçüt) en büyük yapan değer olarak seçildi. Bu eşikle model gerçek temerrütlerin %55,9'unu yakalar.

## Önemli not
Eşik bu projeye özgüdür. Gerçek bankalar kendi politikalarına, maliyetlerine ve mevzuata göre farklı eşikler ve farklı bilgiler kullanır.
